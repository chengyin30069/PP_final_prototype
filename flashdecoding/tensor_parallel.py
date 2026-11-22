"""Inference-only TP for the pinned HF architectures. KV heads stay rank-local."""
import copy

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


def shard_slice(size, rank, world_size):
    if size % world_size:
        raise ValueError(f'Cannot shard dimension {size} evenly across {world_size} ranks')
    width = size // world_size
    return slice(rank * width, (rank + 1) * width)


def parameter(tensor):
    return nn.Parameter(tensor.detach().contiguous().clone(), requires_grad=False)


def column_shard(layer, rows):
    sharded = copy.copy(layer)
    sharded._parameters = layer._parameters.copy()
    sharded.weight = parameter(layer.weight[rows])
    sharded.out_features = sharded.weight.shape[0]
    if layer.bias is not None:
        sharded.bias = parameter(layer.bias[rows])
    return sharded


class RowParallelLinear(nn.Module):
    def __init__(self, layer, columns):
        super().__init__()
        self.weight = parameter(layer.weight[:, columns])
        self.bias = layer.bias

    def forward(self, x):
        result = F.linear(x, self.weight)
        dist.all_reduce(result)
        if self.bias is not None:
            result.add_(self.bias)
        return result


def shard_mlp(mlp, rank, size):
    channels = shard_slice(mlp.gate_proj.out_features, rank, size)
    mlp.gate_proj = column_shard(mlp.gate_proj, channels)
    mlp.up_proj = column_shard(mlp.up_proj, channels)
    mlp.down_proj = RowParallelLinear(mlp.down_proj, channels)


def shard_attention(attn, config, rank, size):
    q_heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    shard_slice(q_heads, rank, size)
    shard_slice(kv_heads, rank, size)
    if q_heads % kv_heads:
        raise ValueError('Q heads must form complete GQA groups')
    q_columns = shard_slice(q_heads * attn.head_dim, rank, size)
    kv_rows = shard_slice(kv_heads * attn.head_dim, rank, size)
    # Qwen3.5 packs each head's query and gate together.
    q_rows = shard_slice(attn.q_proj.out_features, rank, size)
    attn.q_proj = column_shard(attn.q_proj, q_rows)
    attn.k_proj = column_shard(attn.k_proj, kv_rows)
    attn.v_proj = column_shard(attn.v_proj, kv_rows)
    attn.o_proj = RowParallelLinear(attn.o_proj, q_columns)
    if hasattr(attn, 'num_heads'):
        attn.num_heads = q_heads // size
        attn.num_key_value_heads = kv_heads // size
    if config.model_type == 'qwen2':
        attn.hidden_size = q_heads // size * attn.head_dim


def shard_delta_net(attn, rank, size):
    k_heads = shard_slice(attn.num_k_heads, rank, size)
    v_heads = shard_slice(attn.num_v_heads, rank, size)
    keys = shard_slice(attn.key_dim, rank, size)
    values = shard_slice(attn.value_dim, rank, size)
    # Q, K and V are stored as three separate blocks in both the projection
    # and the depthwise convolution. Shard each block before concatenating.
    channels = torch.cat([
        torch.arange(offset + local.start, offset + local.stop)
        for offset, local in [(0, keys), (attn.key_dim, keys), (2 * attn.key_dim, values)]
    ]).to(attn.in_proj_qkv.weight.device)
    attn.in_proj_qkv = column_shard(attn.in_proj_qkv, channels)
    attn.conv1d.weight = parameter(attn.conv1d.weight[channels])
    attn.conv_dim = channels.numel()
    attn.conv1d.in_channels = attn.conv_dim
    attn.conv1d.out_channels = attn.conv_dim
    attn.conv1d.groups = attn.conv_dim
    attn.in_proj_z = column_shard(attn.in_proj_z, values)
    attn.in_proj_b = column_shard(attn.in_proj_b, v_heads)
    attn.in_proj_a = column_shard(attn.in_proj_a, v_heads)
    attn.A_log = parameter(attn.A_log[v_heads])
    attn.dt_bias = parameter(attn.dt_bias[v_heads])
    attn.out_proj = RowParallelLinear(attn.out_proj, values)
    attn.num_k_heads = k_heads.stop - k_heads.start
    attn.num_v_heads = v_heads.stop - v_heads.start
    attn.key_dim = keys.stop - keys.start
    attn.value_dim = values.stop - values.start


def shard_model(model):
    """Shard in place before moving weights to CUDA. Keep global HF config."""
    config = model.config
    if config.model_type not in {'qwen2', 'llama', 'qwen3_5_text'} or getattr(config, 'use_sliding_window', False):
        raise ValueError('TP requires a supported Qwen2, Llama or Qwen3.5 text model')
    rank, size = dist.get_rank(), dist.get_world_size()
    if size != 2:
        raise ValueError('This benchmark requires two tensor-parallel ranks')
    for layer in model.model.layers:
        if getattr(layer, 'layer_type', None) == 'linear_attention':
            shard_delta_net(layer.linear_attn, rank, size)
        else:
            shard_attention(layer.self_attn, config, rank, size)
        shard_mlp(layer.mlp, rank, size)
    return model
