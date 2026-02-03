import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat, rearrange

from sub_models.attention_blocks import get_vector_mask
from sub_models.attention_blocks import PositionalEncoding1D, AttentionBlock, AttentionBlockKVCache,get_subsequent_mask_with_batch_length


class StochasticTransformer(nn.Module):
    def __init__(self, stoch_dim, action_dim, feat_dim, num_layers, num_heads, max_length, dropout,if_dis=True):
        super().__init__()
        self.action_dim = action_dim
        self.if_dis = if_dis

        # mix image_embedding and action
        self.stem = nn.Sequential(
            nn.Linear(stoch_dim+action_dim, feat_dim, bias=False),
            nn.LayerNorm(feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, feat_dim, bias=False),
            nn.LayerNorm(feat_dim)
        )
        self.position_encoding = PositionalEncoding1D(max_length=max_length, embed_dim=feat_dim)
        self.layer_stack = nn.ModuleList([
            AttentionBlock(feat_dim=feat_dim, hidden_dim=feat_dim*2, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)
        ])
        self.layer_norm = nn.LayerNorm(feat_dim, eps=1e-6)  # TODO: check if this is necessary

        self.head = nn.Linear(feat_dim, stoch_dim)

    def forward(self, samples, action, mask):
        if self.if_dis:
            action = F.one_hot(action.long(), self.action_dim).float()
        feats = self.stem(torch.cat([samples, action], dim=-1))
        feats = self.position_encoding(feats)
        feats = self.layer_norm(feats)

        for enc_layer in self.layer_stack:
            feats, attn = enc_layer(feats, mask)

        feat = self.head(feats)
        return feat


class StochasticTransformerKVCache(nn.Module):
    def __init__(self, stoch_dim, action_dim, feat_dim, num_layers, num_heads, max_length, dropout,if_dis=True):
        super().__init__()
        self.action_dim = action_dim
        self.feat_dim = feat_dim
        self.if_dis = if_dis

        # mix image_embedding and action
        self.stem = nn.Sequential(
            nn.Linear(stoch_dim+action_dim, feat_dim, bias=False),
            nn.LayerNorm(feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, feat_dim, bias=False),
            nn.LayerNorm(feat_dim)
        )
        self.position_encoding = PositionalEncoding1D(max_length=max_length, embed_dim=feat_dim)
        self.layer_stack = nn.ModuleList([
            AttentionBlockKVCache(feat_dim=feat_dim, hidden_dim=feat_dim*2, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)
        ])
        self.layer_norm = nn.LayerNorm(feat_dim, eps=1e-6)  # TODO: check if this is necessary

    def forward(self, samples, action, mask):
        '''
        Normal forward pass
        '''
        if self.if_dis:
            action = F.one_hot(action.long(), self.action_dim).float()
        feats = self.stem(torch.cat([samples, action], dim=-1))
        feats = self.position_encoding(feats)
        feats = self.layer_norm(feats)

        for layer in self.layer_stack:
            feats, attn = layer(feats, feats, feats, mask)

        return feats

    def reset_kv_cache_list(self, batch_size, dtype):
        '''
        Reset self.kv_cache_list
        '''
        self.kv_cache_list = []
        for layer in self.layer_stack:
            self.kv_cache_list.append(torch.zeros(size=(batch_size, 0, self.feat_dim), dtype=dtype, device="cuda"))

    def forward_with_kv_cache(self, samples, action):
        '''
        Forward pass with kv_cache, cache stored in self.kv_cache_list
        '''
        assert samples.shape[1] == 1
        mask = get_vector_mask(self.kv_cache_list[0].shape[1]+1, samples.device)
        if self.if_dis:
            action = F.one_hot(action.long(), self.action_dim).float()
        feats = self.stem(torch.cat([samples, action], dim=-1))
        feats = self.position_encoding.forward_with_position(feats, position=self.kv_cache_list[0].shape[1])
        feats = self.layer_norm(feats)

        for idx, layer in enumerate(self.layer_stack):
            self.kv_cache_list[idx] = torch.cat([self.kv_cache_list[idx], feats], dim=1)
            feats, attn = layer(feats, self.kv_cache_list[idx], self.kv_cache_list[idx], mask)

        return feats
    
    def forward_prefill(self, samples, action):
        '''
        Context 阶段专用：并行计算所有历史帧，并一次性填充 KV Cache。
        Input: 
            samples: [B, L, D] (例如 L=16)
            action:  [B, L, 1]
        Output:
            feats:   [B, L, D]
        '''
        batch_size, seq_len, _ = samples.shape
        
        # 1. 创建因果 Mask (下三角矩阵)，确保第 i 帧只能看 0~i 帧
        # 使用你代码里已有的 get_subsequent_mask_with_batch_length
        mask = get_subsequent_mask_with_batch_length(seq_len, samples.device)

        # 2. Embedding 处理
        if self.if_dis:
            action = F.one_hot(action.long(), self.action_dim).float()
        # 拼接 latent 和 action
        feats = self.stem(torch.cat([samples, action], dim=-1))
        
        # 3. 位置编码
        # 注意：这里调用标准的 forward，一次性给 0~L-1 加位置编码
        feats = self.position_encoding(feats) 
        feats = self.layer_norm(feats)

        # 4. Layer 循环与 Cache 填充
        for idx, layer in enumerate(self.layer_stack):
            # [关键] 直接将当前层完整的序列特征存入 Cache
            # 此时 feats 是 [B, L, D]，直接赋值，不需要 cat
            self.kv_cache_list[idx] = feats 

            # 标准 Self-Attention (Q=K=V=feats)
            # mask 是 [L, L] 的矩阵
            feats, attn = layer(feats, feats, feats, mask)

        return feats