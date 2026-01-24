import numpy as np
import sys
import torch
from DSAC.utils.common_utils import set_seed

__all__ = ["ReplayBufferV3"]


def combined_shape(length: int, shape=None):
    if shape is None:
        return (length,)
    return (length, shape) if np.isscalar(shape) else (length, *shape)


class ReplayBufferV3:
    """
    Implementation of replay buffer with uniform sampling probability.
    """

    def __init__(self, index=0, **kwargs):
        set_seed(kwargs["trainer"], kwargs["seed"], index + 100)
        self.obsv_dim = kwargs["obsv_dim"]
        self.act_dim = kwargs["action_dim"]
        self.max_size = kwargs["buffer_max_size"]
        self.buf = {
            "image": np.zeros(
                (self.max_size, 128,128,3), dtype=np.uint8
            ),
            "image2": np.zeros(
                (self.max_size, 128,128,3), dtype=np.uint8
            ),
            # "state": np.zeros(
            #     (self.max_size, 6), dtype=np.float32
            # ),
            # "state2": np.zeros(
            #     (self.max_size, 6), dtype=np.float32
            # ),
            "act": np.zeros(
                combined_shape(self.max_size, self.act_dim), dtype=np.float32
            ),
            "rew": np.zeros(self.max_size, dtype=np.float32),
            "done": np.zeros(self.max_size, dtype=np.float32),
            # "logp": np.zeros(self.max_size, dtype=np.float32),
        }
        self.additional_info = kwargs["additional_info"]
        for k, v in self.additional_info.items():
            self.buf[k] = np.zeros(
                combined_shape(self.max_size, v["shape"]), dtype=v["dtype"]
            )
            self.buf["next_" + k] = np.zeros(
                combined_shape(self.max_size, v["shape"]), dtype=v["dtype"]
            )
        self.ptr, self.size, = (
            0,
            0,
        )

    def __len__(self):
        return self.size

    def __get_RAM__(self):
        return int(sys.getsizeof(self.buf)) * self.size / (self.max_size * 1000000)

    def store(
        self,
        image: np.ndarray,
        # state: np.ndarray,
        next_image: np.ndarray,
        # next_state: np.ndarray,
        # info: dict,
        act: np.ndarray,
        rew: float,
        done: bool,
        # logp: np.ndarray,
        # next_info: dict,
    ):
        self.buf["image"][self.ptr] = image
        # self.buf["state"][self.ptr] = state
        self.buf["image2"][self.ptr] = next_image
        # self.buf["state2"][self.ptr] = next_state
        self.buf["act"][self.ptr] = act
        self.buf["rew"][self.ptr] = rew
        self.buf["done"][self.ptr] = done
        # self.buf["logp"][self.ptr] = logp
        # for k in self.additional_info.keys():
        #     self.buf[k][self.ptr] = info[k]
        #     self.buf["next_" + k][self.ptr] = next_info[k]
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def add_batch(self, samples: list):
        for sample in samples:
            self.store(*sample)

    def sample_batch(self, batch_size: int):
        idxs = np.random.randint(0, self.size-1, size=batch_size)
        batch = {}
        for k, v in self.buf.items():
            # if k in ['image', 'state']:
            #     batch[f'{k}2'] = v[idxs+1]
            batch[k] = v[idxs]
        return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in batch.items()}
