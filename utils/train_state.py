"""Checkpoint the training state separately from the inference weights."""
import torch


def _atomic_save(obj, path):
    temp = path.with_suffix(".incomplete")
    torch.save(obj, temp)
    temp.replace(path)


def _optimizers(agent):
    task = agent._task_behavior
    return agent._wm._model_opt, task._actor_opt, task._value_opt


def save_training(agent, logdir):
    task = agent._task_behavior
    state = dict(step=int(agent._step), updates=int(agent._update_count),
                 actor_updates=int(getattr(task, "_updates", 0)),
                 optimizers=[(o._opt.state_dict(), o._scaler.state_dict()) for o in _optimizers(agent)],
                 cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                 ema=task.reward_ema.values if hasattr(task, "reward_ema") else None)
    weights = agent.state_dict()
    _atomic_save(weights, logdir / f"{agent._step}.pt")
    _atomic_save(state, logdir / "training_state.pt")
    _atomic_save(weights, logdir / "latest.pt")
    print(f"[checkpoint] step={agent._step} updates={agent._update_count} actor_updates={state['actor_updates']}")


def restore_training(agent, state):
    task = agent._task_behavior
    if state["step"] != agent._step:
        raise ValueError("Mismatched model and optimizer checkpoint steps")
    for opt, (params, scaler) in zip(_optimizers(agent), state["optimizers"]):
        opt._opt.load_state_dict(params)
        opt._scaler.load_state_dict(scaler)
    if state["ema"] is not None:
        task.reward_ema.values.copy_(state["ema"])
    agent._update_count = state["updates"]
    task._updates = state["actor_updates"]
    agent._should_pretrain()  # the loaded learner has finished pretraining
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda_rng"])
