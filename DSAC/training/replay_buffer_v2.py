import numpy as np
import sys
import torch
from DSAC_v2.utils.common_utils import set_seed

__all__ = ["ReplayBufferV2"]


def combined_shape(length: int, shape=None):
    if shape is None:
        return (length,)
    return (length, shape) if np.isscalar(shape) else (length, *shape)


class ReplayBufferV2:
    """
    Implementation of replay buffer with uniform sampling probability.
    Uses list-based storage to save memory for large observations.
    """

    def __init__(self, index=0, **kwargs):
        set_seed(kwargs["trainer"], kwargs["seed"], index + 100)
        self.obsv_dim = kwargs["obsv_dim"]
        self.act_dim = kwargs["action_dim"]
        self.max_size = kwargs["buffer_max_size"]
        # Use lists instead of pre-allocated arrays to save memory
        # Only allocate memory as data is added
        self.buf = {
            "obs": [None] * self.max_size,
            "obs2": [None] * self.max_size,
            "act": [None] * self.max_size,
            "rew": [None] * self.max_size,
            "done": [None] * self.max_size,
            "logp": [None] * self.max_size,
        }
        self.additional_info = kwargs["additional_info"]
        for k in self.additional_info.keys():
            self.buf[k] = [None] * self.max_size
            self.buf["next_" + k] = [None] * self.max_size
        self.ptr, self.size = 0, 0

    def __len__(self):
        return self.size

    def __get_RAM__(self):
        # Estimate memory usage based on actual stored data
        if self.size == 0:
            return 0
        # Calculate approximate memory for stored samples
        total_bytes = 0
        for k, v in self.buf.items():
            if v[0] is not None:
                if isinstance(v[0], np.ndarray):
                    total_bytes += v[0].nbytes * self.size
                else:
                    total_bytes += sys.getsizeof(v[0]) * self.size
        return total_bytes / (1024 * 1024)  # Return in MB

    def store(
        self,
        obs: np.ndarray,
        info: dict,
        act: np.ndarray,
        rew: float,
        next_obs: np.ndarray,
        done: bool,
        logp: np.ndarray,
        next_info: dict,
    ):
        # Store copies to avoid reference issues
        self.buf["obs"][self.ptr] = obs.copy() if isinstance(obs, np.ndarray) else obs
        self.buf["obs2"][self.ptr] = next_obs.copy() if isinstance(next_obs, np.ndarray) else next_obs
        self.buf["act"][self.ptr] = act.copy() if isinstance(act, np.ndarray) else act
        self.buf["rew"][self.ptr] = rew
        self.buf["done"][self.ptr] = done
        self.buf["logp"][self.ptr] = logp.copy() if isinstance(logp, np.ndarray) else logp
        for k in self.additional_info.keys():
            val = info.get(k)
            if val is not None:
                self.buf[k][self.ptr] = val.copy() if isinstance(val, np.ndarray) else val
            val_next = next_info.get(k)
            if val_next is not None:
                self.buf["next_" + k][self.ptr] = val_next.copy() if isinstance(val_next, np.ndarray) else val_next
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def add_batch(self, samples: list):
        for sample in samples:
            self.store(*sample)

    def sample_batch(self, batch_size: int):
        idxs = np.random.randint(0, self.size, size=batch_size)
        batch = {}
        for k, v_list in self.buf.items():
            # Extract samples from list
            samples = [v_list[i] for i in idxs]
            # Convert to numpy array efficiently
            if all(isinstance(s, np.ndarray) for s in samples):
                # Stack numpy arrays along first dimension
                batch[k] = np.stack(samples, axis=0)
            else:
                # For scalar values or mixed types, convert to numpy array
                batch[k] = np.array(samples, dtype=np.float32)
        # Convert to torch tensors
        return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in batch.items()}
