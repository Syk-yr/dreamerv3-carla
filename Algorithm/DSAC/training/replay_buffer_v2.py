import numpy as np
import sys
import torch
from Algorithm.DSAC.utils.common_utils import set_seed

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
        self.max_size = kwargs["buffer_max_size"]
        self.obsv_dim = kwargs["obsv_dim"]
        self.act_dim = kwargs["action_dim"]
        self.device = torch.device('cuda:1') # 建议作为参数传入，不要硬编码

        # === 核心配置 ===
        self.block_size = 4096  # 每个块的大小
        self.blocks = []        # 存储块的列表
        self.ptr, self.size = 0, 0
        
        # 预计算形状
        self.obs_shape = self.obsv_dim if isinstance(self.obsv_dim, tuple) else (self.obsv_dim,)
        self.additional_info = kwargs["additional_info"]

    def _create_new_block(self):
        """创建一个紧凑的 Numpy 内存块"""
        block = {
            # 关键：图像使用 uint8 存储，节省 4倍 内存
            "image": np.zeros((self.block_size, 15,192,192), dtype=np.uint8),
            "state": np.zeros((self.block_size, 6), dtype=np.float32),
            "act": np.zeros((self.block_size, self.act_dim), dtype=np.float32),
            "rew": np.zeros((self.block_size, 1), dtype=np.float32),
            "done": np.zeros((self.block_size, 1), dtype=np.float32),
        }

        for k in self.additional_info:
            block[k] = np.zeros((self.block_size, 1), dtype=np.float32)
        return block
    def add_batch(self, samples: list):
        for sample in samples:
            self.store(*sample)

    def store(self, image, state, info, act, rew, done, next_info):
        # 计算落入哪个块
        block_idx = self.ptr // self.block_size
        inner_idx = self.ptr % self.block_size

        if block_idx >= len(self.blocks):
            self.blocks.append(self._create_new_block())

        b = self.blocks[block_idx]
        
        # Numpy 索引赋值极快
        b["image"][inner_idx] = image # 自动转 uint8
        b["state"][inner_idx] = state
        b["act"][inner_idx] = act
        b["rew"][inner_idx] = rew
        b["done"][inner_idx] = done
    
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample_batch(self, batch_size):
        # 生成全局索引
        idxs = np.random.randint(0, self.size - 1, size=batch_size) # 注意这里是 size-1，防止 next_idxs 越界
        
        # 计算块索引和内部索引
        block_idxs = idxs // self.block_size
        inner_idxs = idxs % self.block_size
        
        batch = {}
        # 将 image 单独拿出来处理，其他标量保持 float32
        # 注意：不再在这里转 float()
        
        # === 1. 处理当前时刻数据 ===
        # 预分配 numpy 内存
        data_map = {
            "image": np.empty((batch_size, 15, 192, 192), dtype=np.uint8), # 保持 uint8
            "state": np.empty((batch_size, 6), dtype=np.float32),
            "act":   np.empty((batch_size, self.act_dim), dtype=np.float32),
            "rew":   np.empty((batch_size, 1), dtype=np.float32),
            "done":  np.empty((batch_size, 1), dtype=np.float32)
        }
        
        # 填充数据 (Python 循环依然是瓶颈，但暂时为了逻辑清晰保留)
        # 如果 block_size 较大，建议按 block 批量处理以加速，但目前先解决 OOM
        for i, (b_id, i_id) in enumerate(zip(block_idxs, inner_idxs)):
            # 这里直接读取 block，速度很快
            block = self.blocks[b_id]
            data_map["image"][i] = block["image"][i_id]
            data_map["state"][i] = block["state"][i_id]
            data_map["act"][i]   = block["act"][i_id]
            data_map["rew"][i]   = block["rew"][i_id]
            data_map["done"][i]  = block["done"][i_id]

        # 转 Tensor 并移至 GPU
        for k, v in data_map.items():
            # 关键修改：直接 .to(device)，如果是 uint8 就让它是 uint8，不要 .float()
            # non_blocking=True 可以稍微加速 CPU->GPU 传输
            batch[k] = torch.from_numpy(v).to(self.device, non_blocking=True)

        # === 2. 处理下一时刻数据 (Next State) ===
        next_idxs = (idxs + 1) % self.max_size # 修正为 max_size 防止回环索引错误
        next_block_idxs = next_idxs // self.block_size
        next_inner_idxs = next_idxs % self.block_size
        
        next_image = np.empty((batch_size, 15, 192, 192), dtype=np.uint8)
        next_state = np.empty((batch_size, 6), dtype=np.float32)
        
        for i, (b_id, i_id) in enumerate(zip(next_block_idxs, next_inner_idxs)):
            # 防止刚好还在扩容中（极少数边界情况），做个保护
            if b_id < len(self.blocks):
                next_image[i] = self.blocks[b_id]["image"][i_id]
                next_state[i] = self.blocks[b_id]["state"][i_id]
            else:
                # 这种情况通常发生在刚开始训练且 size 很小时，或者 idxs 选取有问题
                # 简单处理：复制当前状态作为 fallback
                next_image[i] = data_map["image"][i]
                next_state[i] = data_map["state"][i]

        batch["image2"] = torch.from_numpy(next_image).to(self.device, non_blocking=True) # 保持 uint8
        batch["state2"] = torch.from_numpy(next_state).to(self.device, non_blocking=True)
        
        return batch
