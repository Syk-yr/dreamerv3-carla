
import os
import json
from pathlib import Path
import random
import numpy as np
import torch
from utils.dataset import save_episodes,convert,add_to_cache,erase_over_episodes,unpack_binary_image

def count_steps(folder):
    return sum(int(str(n).split("-")[-1][:-4]) - 1 for n in folder.glob("*.npz"))

class TimeRecording:
    def __init__(self, comment):
        self._comment = comment

    def __enter__(self):
        self._st = torch.cuda.Event(enable_timing=True)
        self._nd = torch.cuda.Event(enable_timing=True)
        self._st.record()

    def __exit__(self, *args):
        self._nd.record()
        torch.cuda.synchronize()
        print(self._comment, self._st.elapsed_time(self._nd) / 1000)


def simulate(
    agent,
    envs,
    cache,
    directory,
    logger,
    is_eval=False,
    limit=None,
    steps=0,
    episodes=0,
    state=None,
    reset_pool=None,
    prefill=False,
    pack_binary_bev=False,
):
    # initialize or unpack simulation state
    if state is None:
        step, episode = 0, 0
        done = np.ones(len(envs), bool)
        length = np.zeros(len(envs), np.int32)
        obs = [None] * len(envs)
        agent_state = None
        reward = [0] * len(envs)
    else:
        step, episode, done, length, obs, agent_state, reward = state
    episode_ids = [None if finished else env.id for env, finished in zip(envs, done)]
    while (steps and step < steps) or (episodes and episode < episodes):
        # reset envs if necessary
        if done.any():
            indices = [index for index, d in enumerate(done) if d]
            results = []
            for i in indices:
                if reset_pool is not None:
                    future = envs[i].reset(global_step=logger.step)
                    if reset_pool and obs[i] is not None:
                        # Replace only a finished slot. The freshly submitted
                        # reset runs concurrently with the next rollout.
                        reset_pool.append((envs[i], future))
                        envs[i], future = reset_pool.popleft()
                    results.append(future)
                else:
                    results.append(envs[i].reset())
            results = [r() for r in results]
            for index, result in zip(indices, results):
                t = result.copy()
                t = {k: convert(v) for k, v in t.items()}
                # action will be added to transition in add_to_cache
                t["reward"] = 0.0
                t["discount"] = 1.0
                # initial state should be added to cache
                episode_ids[index] = envs[index].id
                if reset_pool is not None:
                    t["sim_time"] = 0.
                    t["is_demo"] = False
                add_to_cache(cache, episode_ids[index], t, pack_binary_bev=pack_binary_bev)
                # replace obs with done by initial state
                obs[index] = result
        # step agents
        obs = {k: np.stack([o[k] for o in obs]) for k in obs[0] if "log_" not in k}
        action, agent_state = agent(obs, done, agent_state,training=not is_eval)
        if isinstance(action, dict):
            action = [
                {k: np.array(action[k][i].detach().cpu()) for k in action}
                for i in range(len(envs))
            ]
        else:
            action = np.array(action)
        assert len(action) == len(envs)
        # step envs
        # Inspect the class to avoid an RPC via Parallel.__getattr__.
        pending = [
            e.step_train(a, logger.step) if not is_eval and hasattr(type(e), "step_train")
            else e.step(a) for e, a in zip(envs, action)
        ]
        results = [call() for call in pending]
        if not is_eval and getattr(agent, "temporal_exploration", None) is not None:
            agent.temporal_exploration.observe(p[3] if p is not None else {} for p in results)
        # A lost action still counts as an attempt. Reset the affected slot
        # without inventing a reward, terminal label or completed episode.
        obs = [p[0] if p is not None else None for p in results]
        reward = [p[1] if p is not None else None for p in results]
        completed = np.array([p is not None and p[2] for p in results], dtype=bool)
        done = completed.copy()
        episode += int(completed.sum())
        length += 1
        step += len(envs)
        length *= 1 - done
        # add to cache
        for i, (a, result, episode_id) in enumerate(zip(action, results, episode_ids)):
            if result is None:
                cache.pop(episode_id)
                done[i] = True
                length[i] = 0
                print(f"[collector] Discarded interrupted episode {episode_id}", flush=True)
                continue
            o, r, d, info = result
            o = {k: convert(v) for k, v in o.items()}
            transition = o.copy()
            if isinstance(a, dict):
                transition.update(a)
            else:
                transition["action"] = a
            transition["reward"] = r
            transition["discount"] = info.get("discount", np.array(1 - float(d)))
            transition["success"] = info.get("success", 0.0)
            if "b2d_raw" in info:
                transition["b2d_raw"] = info["b2d_raw"]
            if reset_pool is not None:
                transition["sim_time"] = info["sim_time"]
                transition["is_demo"] = prefill
            add_to_cache(cache, episode_id, transition, pack_binary_bev=pack_binary_bev)
            if is_eval and d:
                cache[episode_id]['done_info'] = info

        if prefill:
            logger.step += len(envs)
        if completed.any():
            indices = np.flatnonzero(completed)
            # logging for done episode
            for i in indices:
                ep_id = episode_ids[i]
                finished = cache[ep_id]
                save_episodes(directory, {ep_id: finished})
                ep_length = len(finished["reward"]) - 1
                score = float(np.sum(finished["reward"]))
                success = float(finished["success"][-1])
                info = results[i][3]
                if "b2d_route_id" in info:
                    end = info["terminal_debug"]["end_info"]
                    events = info["episode_event"]
                    demo = int(np.sum(finished.get("is_demo", 0)))
                    record = dict(step=int(logger.step), episode_id=ep_id, length=ep_length,
                                  controller="pid" if demo == ep_length else "mixed" if demo else "hr",
                                  route=info["b2d_route_id"], scenario=info["b2d_scenario_type"],
                                  actors=info["b2d_scene_actors"], length_m=info["b2d_route_length_m"],
                                  rc=float(end["route_completion_ratio"]), outcome=end["outcome"],
                                  reward=score, sim_time=float(info["sim_time"]),
                                  collisions=int(np.sum(finished['collision'])),
                                  red=len(events["red_light"]), stop=len(events["stop_infraction"]),
                                  outside=len(events["outside_lane"]), wrong_lane=len(events["wrong_lane"]))
                    with (Path(directory).parent / ("eval_episodes.jsonl" if is_eval else "episodes.jsonl")).open("a") as f:
                        f.write(json.dumps(record, allow_nan=False) + "\n")
                    logger.scalar("route_completion", record["rc"])
                if logger.full_log:
                    if "image" in finished:
                        video = unpack_binary_image(finished["image"], int(finished["_image_channels"])) if "_image_channels" in finished else finished["image"]
                # record logs given from environments
                    for key in list(finished.keys()):
                        if "log_" in key:
                            logger.scalar(
                                key, float(np.array(finished[key]).sum())
                            )
                            # log items won't be used later
                            finished.pop(key)

                if not is_eval:
                    step_in_dataset = erase_over_episodes(cache, limit)
                    logger.scalar(f"train_return", score)
                    logger.scalar(f"train_success", success)
                    logger.scalar(f"dataset_size", step_in_dataset)
                    logger.scalar(f"train_length", ep_length)
                    logger.scalar(f"train_episodes", len(cache))
                    logger.write(step=logger.step)
                else:
                    if not "eval_lengths" in locals():
                        eval_lengths = []
                        eval_scores = []
                        eval_successes = []
                        eval_done = False
                    # start counting scores for evaluation
                    eval_scores.append(score)
                    eval_lengths.append(ep_length)
                    eval_successes.append(success)

                    score = sum(eval_scores) / len(eval_scores)
                    avg_length = sum(eval_lengths) / len(eval_lengths)
                    success = sum(eval_successes) / len(eval_successes)
                    if "video" in locals():
                        logger.video(f"eval_policy", np.array(video)[None])

                    if len(eval_scores) >= episodes and not eval_done:
                        logger.scalar(f"eval_return", score)
                        logger.scalar(f"eval_success", success)
                        logger.scalar(f"eval_length", avg_length)
                        logger.scalar(f"eval_episodes", len(eval_scores))
                        logger.write(step=logger.step)
                        eval_done = True
    if is_eval:
        # keep only last item for saving memory. this cache is used for video_pred later
        while len(cache) > 1:
            # FIFO
            cache.popitem(last=False)
    return (step - steps, episode - episodes, done, length, obs, agent_state, reward)


def args_type(default):
    def parse_string(x):
        if default is None:
            return x
        if isinstance(default, bool):
            return bool(["False", "True"].index(x))
        if isinstance(default, int):
            return float(x) if ("e" in x or "." in x) else int(x)
        if isinstance(default, (list, tuple)):
            return tuple(args_type(default[0])(y) for y in x.split(","))
        return type(default)(x)

    def parse_object(x):
        if isinstance(default, (list, tuple)):
            return tuple(x)
        return x

    return lambda x: parse_string(x) if isinstance(x, str) else parse_object(x)


class Every:
    def __init__(self, every):
        self._every = every
        self._last = None

    def __call__(self, step):
        if not self._every:
            return 0
        if self._last is None:
            self._last = step
            return 1
        count = int((step - self._last) / self._every)
        self._last += self._every * count
        return count


class Once:
    def __init__(self):
        self._once = True

    def __call__(self):
        if self._once:
            self._once = False
            return True
        return False


class Until:
    def __init__(self, until):
        self._until = until

    def __call__(self, step):
        if not self._until:
            return True
        return step < self._until


def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def enable_deterministic_run():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
