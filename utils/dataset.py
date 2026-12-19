import pathlib
import re
import numpy as np
import os
import collections
import io

from utils.risk import annotate_episode, score_from_distance
from utils.b2d import label_episode

def convert(value, precision=32):
    value = np.array(value)
    if np.issubdtype(value.dtype, np.floating):
        dtype = {16: np.float16, 32: np.float32, 64: np.float64}[precision]
    elif np.issubdtype(value.dtype, np.signedinteger):
        dtype = {16: np.int16, 32: np.int32, 64: np.int64}[precision]
    elif np.issubdtype(value.dtype, np.uint8):
        dtype = np.uint8
    elif np.issubdtype(value.dtype, bool):
        dtype = bool
    else:
        raise NotImplementedError(value.dtype)
    return value.astype(dtype)

def add_to_cache(cache, id, transition):
    if id not in cache:
        cache[id] = dict()
        for key, val in transition.items():
            cache[id][key] = [convert(val)]
    else:
        for key, val in transition.items():
            if key not in cache[id]:
                # fill missing data(action, etc.) at second time
                cache[id][key] = [convert(0 * val)]
                cache[id][key].append(convert(val))
            else:
                cache[id][key].append(convert(val))


def erase_over_episodes(cache, dataset_size):
    step_in_dataset = 0
    for key, ep in reversed(sorted(cache.items(), key=lambda x: x[0])):
        if (
            not dataset_size
            or step_in_dataset + (len(ep["reward"]) - 1) <= dataset_size
        ):
            step_in_dataset += len(ep["reward"]) - 1
        else:
            # Never discard an in-flight episode on another CARLA worker.
            if bool(ep.get("is_last", [True])[-1]):
                del cache[key]
    return step_in_dataset

def sample_episodes(episodes, length, seed=0, risk_event_fraction=0.0,
                    risk_event_threshold=0.4, terminal_fraction=0.0):
    if not 0 <= risk_event_fraction <= 1 or not 0 < risk_event_threshold <= 1:
        raise ValueError("Invalid risk replay mixture or score threshold.")
    if not 0 <= terminal_fraction <= 1 - risk_event_fraction:
        raise ValueError("Terminal and risk replay fractions must sum to at most one.")
    np_random = np.random.RandomState(seed)
    while True:
        size = 0
        ret = None
        # Live episodes do not yet have retrospective collision targets.
        ready = [ep for ep in episodes.values()
                 if len(ep["reward"]) >= 2 and bool(ep.get("is_last", [True])[-1])]
        if not ready:
            raise ValueError("Replay needs at least one completed episode before training.")
        p = np.array([len(ep["reward"]) for ep in ready], dtype=np.float64)
        p = p / np.sum(p)
        event_windows = []
        draw = np_random.rand() if risk_event_fraction or terminal_fraction else 1.
        # Uniformly pick an episode end for the termination branch. Sampling
        # uniformly by frame would overweight long waits at lights.
        terminal_window = draw < terminal_fraction
        if terminal_fraction <= draw < terminal_fraction + risk_event_fraction:
            for ep in ready:
                annotate_episode(ep)
                if "risk" in ep:
                    event = np.flatnonzero((ep["risk_valid"] > 0) &
                                           (score_from_distance(ep["risk"]) >= risk_event_threshold))
                    if event.size:
                        event_windows.append((ep, event))
        while size < length:
            if not ret and terminal_window:
                episode = ready[np_random.randint(len(ready))]
                start = max(0, len(episode["reward"]) - length)
            elif not ret and event_windows:
                counts = np.array([len(events) for _, events in event_windows], dtype=float)
                episode, events = event_windows[np_random.choice(len(event_windows), p=counts/counts.sum())]
                anchor = int(np_random.choice(events))
                start = max(0, anchor - int(np_random.randint(length)))
                start = min(start, len(episode["reward"]) - 2)
            else:
                episode = ready[np_random.choice(len(ready), p=p)]
                start = int(np_random.randint(0, len(episode["reward"]) - 1))
            # episodes loaded from disk may predate `risk_dist`; annotate once
            # (in place) instead of recomputing per training step
            annotate_episode(episode)
            total = len(next(iter(episode.values())))
            # make sure at least one transition included
            if total < 2:
                continue
            if not ret:
                index = start
                ret = {
                    k: np.asarray(v[index : min(index + length, total)]).copy()
                    for k, v in episode.items()
                    if "log_" not in k and k != "b2d_raw"
                }
                if "is_first" in ret:
                    ret["is_first"][0] = True
            else:
                # 'is_first' comes after 'is_last'
                index = 0
                possible = length - size
                ret = {
                    k: np.append(
                        ret[k], v[index : min(index + possible, total)], axis=0
                    )
                    for k, v in episode.items()
                    if "log_" not in k and k != "b2d_raw"
                }
                if "is_first" in ret:
                    ret["is_first"][size] = True
            size = len(next(iter(ret.values())))
        yield ret

def load_episodes(directory, limit=None, reverse=True):
    directory = pathlib.Path(directory).expanduser()
    episodes = collections.OrderedDict()
    total = 0
    if not directory.exists():
        print(f"[load_episodes] Directory does not exist: {directory}, start from empty.")
        return episodes
    
    if reverse:
        for filename in reversed(sorted(directory.glob("*.npz"))):
            try:
                with filename.open("rb") as f:
                    episode = np.load(f)
                    episode = {k: episode[k] for k in episode.keys()}
            except Exception as e:
                print(f"Could not load episode: {e}")
                continue
            # extract only filename without extension
            episodes[str(os.path.splitext(os.path.basename(filename))[0])] = episode
            total += len(episode["reward"]) - 1
            if limit and total >= limit:
                break
    else:
        for filename in sorted(directory.glob("*.npz")):
            try:
                with filename.open("rb") as f:
                    episode = np.load(f)
                    episode = {k: episode[k] for k in episode.keys()}
            except Exception as e:
                print(f"Could not load episode: {e}")
                continue
            episodes[str(filename)] = episode
            total += len(episode["reward"]) - 1
            if limit and total >= limit:
                break
    return episodes


def save_episodes(directory, episodes):
    directory = pathlib.Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    for filename, episode in episodes.items():
        # one pass over the finished episode: the only place where the whole
        # future is known, so this is where `risk_dist` is built
        annotate_episode(episode)
        if "b2d_raw" in episode:
            episode["b2d"] = label_episode(episode)
        for key, values in episode.items():
            if isinstance(values, list):
                episode[key] = np.asarray(values)
        length = len(episode["reward"])
        filename = directory / f"{filename}-{length}.npz"
        with io.BytesIO() as f1:
            np.savez_compressed(f1, **episode)
            f1.seek(0)
            partial = filename.with_suffix(".partial")
            with partial.open("wb") as f2:
                f2.write(f1.getbuffer())
            partial.replace(filename)
    return True


def from_generator(generator, batch_size):
    while True:
        batch = []
        for _ in range(batch_size):
            batch.append(next(generator))
        data = {}
        for key in batch[0].keys():
            data[key] = []
            for i in range(batch_size):
                data[key].append(batch[i][key])
            data[key] = np.stack(data[key], 0)
        yield data

def make_dataset(episodes, config):
    if getattr(config, "b2d_scale", 0) > 0:
        if any(ep["is_last"][-1] and "b2d" not in ep for ep in episodes.values()):
            raise ValueError("B2D labels are missing. Use a separate B2D replay directory.")
    generator = sample_episodes(
        episodes, config.batch_length, seed=config.seed,
        risk_event_fraction=getattr(config, "risk_event_fraction", 0.0),
        risk_event_threshold=getattr(config, "risk_event_threshold", 0.4),
        terminal_fraction=getattr(config, "terminal_fraction", 0.0),
    )
    dataset = from_generator(generator, config.batch_size)
    return dataset
