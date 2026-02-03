import numpy as np



import torch
from einops import rearrange

import pickle


class ReplayBuffer():
    def __init__(self, obs_shape, action_shape,num_envs, max_length=int(1E6), warmup_length=50000, store_on_gpu=False,device='cuda') -> None:
        self.store_on_gpu = store_on_gpu
        self.env_max_length = max_length // num_envs
        self.batch_length = 64 
        if store_on_gpu:
            self.obs_buffer = torch.empty((max_length//num_envs, num_envs, *obs_shape), dtype=torch.uint8, device=device, requires_grad=False)
            self.action_buffer = torch.empty((max_length//num_envs, num_envs, action_shape), dtype=torch.float32, device=device, requires_grad=False)
            self.reward_buffer = torch.empty((max_length//num_envs, num_envs), dtype=torch.float32, device=device, requires_grad=False)
            self.termination_buffer = torch.empty((max_length//num_envs, num_envs), dtype=torch.float32, device=device, requires_grad=False)
            self.valid_mask = torch.zeros((self.env_max_length, num_envs), dtype=torch.bool, device=device)
        else:
            self.obs_buffer = np.empty((max_length//num_envs, num_envs, *obs_shape), dtype=np.uint8)
            self.action_buffer = np.empty((max_length//num_envs, num_envs, action_shape), dtype=np.float32)
            self.reward_buffer = np.empty((max_length//num_envs, num_envs), dtype=np.float32)
            self.termination_buffer = np.empty((max_length//num_envs, num_envs), dtype=np.float32)
            self.valid_mask = np.empty((self.env_max_length, num_envs), dtype=np.bool_)

        self.length = 0
        self.num_envs = num_envs
        self.last_pointer = -1
        self.max_length = max_length
        self.warmup_length = warmup_length
        self.external_buffer_length = None
        self.device = device


    def load_trajectory(self, path):
        buffer = pickle.load(open(path, "rb"))
        if self.store_on_gpu:
            self.external_buffer = {name: torch.from_numpy(buffer[name]).to(self.device) for name in buffer}
        else:
            self.external_buffer = buffer
        self.external_buffer_length = self.external_buffer["obs"].shape[0]

    def sample_external(self, batch_size, batch_length, to_device="cuda"):
        indexes = np.random.randint(0, self.external_buffer_length+1-batch_length, size=batch_size)
        if self.store_on_gpu:
            obs = torch.stack([self.external_buffer["obs"][idx:idx+batch_length] for idx in indexes])
            action = torch.stack([self.external_buffer["action"][idx:idx+batch_length] for idx in indexes])
            reward = torch.stack([self.external_buffer["reward"][idx:idx+batch_length] for idx in indexes])
            termination = torch.stack([self.external_buffer["done"][idx:idx+batch_length] for idx in indexes])
        else:
            obs = np.stack([self.external_buffer["obs"][idx:idx+batch_length] for idx in indexes])
            action = np.stack([self.external_buffer["action"][idx:idx+batch_length] for idx in indexes])
            reward = np.stack([self.external_buffer["reward"][idx:idx+batch_length] for idx in indexes])
            termination = np.stack([self.external_buffer["done"][idx:idx+batch_length] for idx in indexes])
        return obs, action, reward, termination

    def ready(self):
        return self.length * self.num_envs > self.warmup_length

    @torch.no_grad()
    def sample(self, batch_size, external_batch_size, batch_length, to_device="cuda"):
        if self.store_on_gpu:
            obs, action, reward, termination = [], [], [], []
            if batch_size > 0:
                for i in range(self.num_envs):
                    indexes = np.random.randint(0, self.length+1-batch_length, size=batch_size//self.num_envs)
                    obs.append(torch.stack([self.obs_buffer[idx:idx+batch_length, i] for idx in indexes]))
                    action.append(torch.stack([self.action_buffer[idx:idx+batch_length, i] for idx in indexes]))
                    reward.append(torch.stack([self.reward_buffer[idx:idx+batch_length, i] for idx in indexes]))
                    termination.append(torch.stack([self.termination_buffer[idx:idx+batch_length, i] for idx in indexes]))

            if self.external_buffer_length is not None and external_batch_size > 0:
                external_obs, external_action, external_reward, external_termination = self.sample_external(
                    external_batch_size, batch_length, to_device)
                obs.append(external_obs)
                action.append(external_action)
                reward.append(external_reward)
                termination.append(external_termination)

            obs = torch.cat(obs, dim=0).float() / 255
            obs = rearrange(obs, "B T H W C -> B T C H W")
            action = torch.cat(action, dim=0)
            reward = torch.cat(reward, dim=0)
            termination = torch.cat(termination, dim=0)
        else:
            obs, action, reward, termination = [], [], [], []
            if batch_size > 0:
                for i in range(self.num_envs):
                    indexes = np.random.randint(0, self.length+1-batch_length, size=batch_size//self.num_envs)
                    obs.append(np.stack([self.obs_buffer[idx:idx+batch_length, i] for idx in indexes]))
                    action.append(np.stack([self.action_buffer[idx:idx+batch_length, i] for idx in indexes]))
                    reward.append(np.stack([self.reward_buffer[idx:idx+batch_length, i] for idx in indexes]))
                    termination.append(np.stack([self.termination_buffer[idx:idx+batch_length, i] for idx in indexes]))

            if self.external_buffer_length is not None and external_batch_size > 0:
                external_obs, external_action, external_reward, external_termination = self.sample_external(
                    external_batch_size, batch_length, to_device)
                obs.append(external_obs)
                action.append(external_action)
                reward.append(external_reward)
                termination.append(external_termination)

            obs = torch.from_numpy(np.concatenate(obs, axis=0)).float().cuda() / 255
            obs = rearrange(obs, "B T H W C -> B T C H W")
            action = torch.from_numpy(np.concatenate(action, axis=0)).cuda()
            reward = torch.from_numpy(np.concatenate(reward, axis=0)).cuda()
            termination = torch.from_numpy(np.concatenate(termination, axis=0)).cuda()

        return obs.cuda(), action.cuda(), reward.cuda(), termination.cuda()

    def append(self, obs, action, reward, termination):
        # obs/nex_obs: torch Tensor
        # action/reward/termination: int or float or bool
        self.last_pointer = (self.last_pointer + 1) % (self.max_length//self.num_envs)
        ptr = self.last_pointer
        L = self.batch_length
        if self.store_on_gpu:
            self.obs_buffer[ptr] = torch.as_tensor(obs, device=self.device)
            self.action_buffer[ptr] = torch.as_tensor(action, device=self.device)
            self.reward_buffer[ptr] = torch.as_tensor(reward, device=self.device)
            self.termination_buffer[ptr] = torch.as_tensor(termination, device=self.device) # termination: 1.0 为 Done
            
            # === [新增] 维护 Valid Mask (核心加速逻辑) ===
            
            # 步骤 A: 物理边界检查
            # 如果当前点太靠近 Buffer 尾部，无法容纳长度 L，直接标记无效
            # 注意：Ring Buffer 尾部不能直接跨到头部（除非你实现了逻辑拼接，通常不拼）
            if ptr > self.env_max_length - L:
                self.valid_mask[ptr] = False
            else:
                # 暂时认为是 True，下面会检查 Termination
                self.valid_mask[ptr] = True

            # 步骤 B: 局部回溯更新 (Backtracking Update)
            # 我们刚才在 ptr 处写入了新的 Termination 状态。
            # 这会影响到从 [ptr - L + 1] 到 [ptr] 这段区间作为“起点”的有效性。
            # 因为如果这些点作为起点，它们的序列会经过 ptr。
            
            # 计算回溯范围（注意处理 Ring Buffer 环绕，虽然 append 是线性的，但 mask 索引需处理）
            start_back = max(0, ptr - L + 1)
            
            # 取出这段区间内的 Termination 情况
            # shape: [LookBackLen, NumEnvs]
            term_window = self.termination_buffer[start_back : ptr + 1] 
            
            # 这里的逻辑是：如果 window 内存在 Done，那么这些起点的有效性可能受损
            # 但为了简单和极速，我们使用更暴力的更新：
            # 对于 index i in [start_back, ptr]:
            #   如果 termination_buffer[i : i+L-1] 中有任何一个是 True，则 valid_mask[i] = False
            #   注意：允许序列的最后一个点 (i+L-1) 是 Done，但不允许中间是 Done。
            
            # 向量化检查：利用 unfold 滑动窗口检查
            # 我们只需要重新计算 [start_back] 到 [ptr] 这一小段的 Mask
            # 这一段长度最多只有 Batch_Length (16或64)，非常快
            
            check_range_start = start_back
            check_range_end = ptr # inclusive
            
            # 遍历每一个受影响的时间步进行检查（由于 L 很小，循环几十次非常快）
            # 或者使用 torch.any 优化
            for t in range(check_range_start, check_range_end + 1):
                # 序列区间: [t, t + L]
                # 有效性规则: termination[t : t + L - 1] 必须全是 0
                # (即序列中间不能断，终点可以是断点)
                seq_end = t + L
                if seq_end > self.env_max_length:
                    self.valid_mask[t] = False
                    continue
                
                # 检查中间是否有 Done (0.5 是阈值)
                has_break = torch.any(self.termination_buffer[t : seq_end - 1] > 0.5, dim=0)
                
                # 更新 mask: 如果有中断，则 False；否则 True
                # 注意：这里直接赋值，自动处理 batch 维度的 mask
                self.valid_mask[t] = ~has_break

        # 更新总长度
        if self.length < self.env_max_length:
            self.length += 1


    def __len__(self):
        return self.length * self.num_envs

    @torch.no_grad()
    def sample_2(self, batch_size, external_batch_size, batch_length, to_device="cuda"):
        def get_safe_indices(env_idx, num_samples):
            valid_indices = []
            while len(valid_indices) < num_samples:
                candidates = np.random.randint(0, self.length + 1 - batch_length, size=num_samples * 2)
                
                for start_idx in candidates:
                    end_idx = start_idx + batch_length
                    
                    # 获取这段区间的 termination 信号
                    if self.store_on_gpu:
                        term_segment = self.termination_buffer[start_idx : end_idx - 1, env_idx]
                        if torch.any(term_segment > 0.5): # 假设 1.0 是 Done
                            continue
                    else:
                        term_segment = self.termination_buffer[start_idx : end_idx - 1, env_idx]
                        if np.any(term_segment > 0.5):
                            continue
                    
                    valid_indices.append(start_idx)
                    if len(valid_indices) == num_samples:
                        break
            return np.array(valid_indices)

        # === 开始采样逻辑 ===
        if self.store_on_gpu:
            obs, action, reward, termination = [], [], [], []
            if batch_size > 0:
                samples_per_env = batch_size // self.num_envs
                for i in range(self.num_envs):
                    # [修改点] 使用安全索引采样
                    indexes = get_safe_indices(i, samples_per_env)
                    
                    obs.append(torch.stack([self.obs_buffer[idx:idx+batch_length, i] for idx in indexes]))
                    action.append(torch.stack([self.action_buffer[idx:idx+batch_length, i] for idx in indexes]))
                    reward.append(torch.stack([self.reward_buffer[idx:idx+batch_length, i] for idx in indexes]))
                    termination.append(torch.stack([self.termination_buffer[idx:idx+batch_length, i] for idx in indexes]))

            # External buffer 逻辑通常假设是 demo 数据，如果是 expert demo，
            # 也要确保 demo 数据的存储格式支持这种检查，或者 demo 数据本身就是切分好的 episode。
            # 这里暂时保持原样，假设 external buffer 是干净的。
            if self.external_buffer_length is not None and external_batch_size > 0:
                external_obs, external_action, external_reward, external_termination = self.sample_external(
                    external_batch_size, batch_length, to_device)
                obs.append(external_obs)
                action.append(external_action)
                reward.append(external_reward)
                termination.append(external_termination)

            obs = torch.cat(obs, dim=0).float() / 255
            obs = rearrange(obs, "B T H W C -> B T C H W")
            action = torch.cat(action, dim=0)
            reward = torch.cat(reward, dim=0)
            termination = torch.cat(termination, dim=0)
            
        else:
            # CPU numpy 版本的逻辑同上
            obs, action, reward, termination = [], [], [], []
            if batch_size > 0:
                samples_per_env = batch_size // self.num_envs
                for i in range(self.num_envs):
                    # [修改点] 使用安全索引采样
                    indexes = get_safe_indices(i, samples_per_env)
                    
                    obs.append(np.stack([self.obs_buffer[idx:idx+batch_length, i] for idx in indexes]))
                    action.append(np.stack([self.action_buffer[idx:idx+batch_length, i] for idx in indexes]))
                    reward.append(np.stack([self.reward_buffer[idx:idx+batch_length, i] for idx in indexes]))
                    termination.append(np.stack([self.termination_buffer[idx:idx+batch_length, i] for idx in indexes]))

            # ... External buffer 逻辑 ...
            if self.external_buffer_length is not None and external_batch_size > 0:

                pass

            obs = torch.from_numpy(np.concatenate(obs, axis=0)).float().cuda() / 255
            obs = rearrange(obs, "B T H W C -> B T C H W")
            action = torch.from_numpy(np.concatenate(action, axis=0)).cuda()
            reward = torch.from_numpy(np.concatenate(reward, axis=0)).cuda()
            termination = torch.from_numpy(np.concatenate(termination, axis=0)).cuda()

        return obs.cuda(), action.cuda(), reward.cuda(), termination.cuda()
    
    def sample_3(self, batch_size, external_batch_size, batch_length, to_device="cuda"):
        # 确保 batch_length 一致
        assert batch_length == self.batch_length, "Sample length changed! Re-init buffer recommended."
        
        obs, action, reward, termination = [], [], [], []
        
        if self.store_on_gpu:
            # === [新增] 极速采样逻辑 ===
            
            # 1. 获取所有有效的索引坐标
            # valid_mask shape: [MaxLen, NumEnvs]
            # indices shape: [N_Valid, 2] -> (time_idx, env_idx)
            valid_indices_flat = torch.nonzero(self.valid_mask)
            
            if valid_indices_flat.shape[0] < batch_size:
                print("Warning: Not enough valid segments in buffer!")
                # Fallback: 允许重复采样
                sample_idxs = torch.randint(0, valid_indices_flat.shape[0], (batch_size,), device=self.device)
            else:
                # 2. 随机选择 BatchSize 个索引
                sample_idxs = torch.randint(0, valid_indices_flat.shape[0], (batch_size,), device=self.device)
            
            selected_coords = valid_indices_flat[sample_idxs] # [Batch, 2]
            
            time_idxs = selected_coords[:, 0] # [Batch]
            env_idxs = selected_coords[:, 1]  # [Batch]
            
            # 3. 收集数据 (Batch Indexing)
            # 我们需要取出 [Batch, T, ...] 的数据
            # 由于 PyTorch 高级索引不支持 [Batch] : [Batch]+L 这种切片，
            # 我们需要构造 gather map 或者简单的循环 unfold
            
            # 构造 gather indices: [Batch, Length]
            # range_tensor: [0, 1, ..., L-1]
            range_tensor = torch.arange(batch_length, device=self.device).unsqueeze(0) 
            # batch_time_idxs: [Batch, Length] -> [[t0, t0+1...], [t1, t1+1...]]
            batch_time_idxs = time_idxs.unsqueeze(1) + range_tensor
            
            # 使用 gather 或者直接索引
            # obs_buffer: [MaxLen, NumEnvs, C, H, W]
            # 我们需要先选出对应的 env，再选 time
            
            # 展平 Buffer 以便使用 1D 索引 (如果内存布局允许)
            # 或者使用 loop (如果 batch_length 小，loop 16 次 append 比高级索引省显存且速度不慢)
            
            # 方案 A: 循环 slice (简单，省显存)
            batch_obs = []
            batch_act = []
            batch_rew = []
            batch_term = []
            
            # 为了并行，我们不 loop batch，而是 loop time (只有 16 次)
            for t in range(batch_length):
                curr_t = time_idxs + t
                # Advanced Indexing: buffer[curr_t, env_idxs]
                batch_obs.append(self.obs_buffer[curr_t, env_idxs])
                batch_act.append(self.action_buffer[curr_t, env_idxs])
                batch_rew.append(self.reward_buffer[curr_t, env_idxs])
                batch_term.append(self.termination_buffer[curr_t, env_idxs])
            
            # Stack: [Length, Batch, ...] -> [Batch, Length, ...]
            obs = torch.stack(batch_obs, dim=1).float() / 255
            action = torch.stack(batch_act, dim=1)
            reward = torch.stack(batch_rew, dim=1)
            termination = torch.stack(batch_term, dim=1)
            
            # 如果需要 Channel First
            obs = rearrange(obs, "B T H W C -> B T C H W")
            
        return obs.cuda(), action.cuda(), reward.cuda(), termination.cuda()