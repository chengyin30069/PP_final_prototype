"""full_sweep.py + preallocated KV (team benchmark unmodified). --splits codes; everything below 4000 is exactly full_sweep.py, i.e. torch.cat:
4000+N  shared-read kernel, preallocated KV written in place
5001    HF's SDPA on repeated KV, preallocated KV written in place
6000+N  main's kernel (stride instead of S, nothing else changed), preallocated KV written in place
The first decode step copies the prefill KV once into a buffer with ROOM spare tokens (that copy is inside the measured decode time); the prefill KV itself is never mutated."""
import os, runpy, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import full_sweep                                    # patches Workspace for main / first version / shared-read
import flashdecoding.llm as L, flashdecoding.ops as ops
from flashdecoding.build import load_extension
from mainstride import MainStride
from shared_read import SharedRead
ROOM = 320


def check(q, *kvs):                                  # same kind of per-call checks as api.validate, minus KV contiguity
    if any(not isinstance(x, torch.Tensor) or x.ndim != 4 or x.dtype != torch.float16 or x.device != q.device or x.requires_grad for x in (q, *kvs)): raise ValueError('bad tensors')
    if q.shape[2] != 1 or not q.is_contiguous() or q.shape[1] % kvs[0].shape[1] or any(x.shape[0] != q.shape[0] or x.shape[3] != q.shape[3] for x in kvs): raise ValueError('bad shapes')
    load_extension(); ops._CALLS += 1


@torch.library.custom_op('sharedread::pre', mutates_args=(), device_types='cuda')
def pre_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n: int) -> torch.Tensor:
    check(q, k, v)
    return (SharedRead(q, k, v, n - 4000) if n < 5000 else MainStride(q, k, v, n - 6000)).run()


def grow(k, new):
    B, H, S, D = k.shape
    if k.stride(1) < (S + 1) * D:                    # no spare room: one full copy into a larger buffer (first decode step)
        b = k.new_empty((B, H, S + ROOM, D)); b[:, :, :S].copy_(k); k = b[:, :, :S]
    k = k.as_strided((B, H, S + 1, D), k.stride(), k.storage_offset()); k[:, :, S:].copy_(new)
    return k


W0 = full_sweep.api.Workspace                       # kernel-only phase of the benchmark: time the plain kernel for these entries
full_sweep.api.Workspace = full_sweep.fb.Workspace = lambda q, k, v, n: W0(q, k, v, 2064 if n >= 4000 else n)
old = L.layer_step


def layer_step(hidden, cos, sin, k, v, layer, backend, n_split):
    if n_split < 4000: return old(hidden, cos, sin, k, v, layer, backend, n_split)
    residual = hidden; x = layer.input_layernorm(hidden); attn = layer.self_attn; batch, length, _ = x.shape
    q = attn.q_proj(x).view(batch, length, attn.num_heads, attn.head_dim).transpose(1, 2)
    nk = attn.k_proj(x).view(batch, length, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
    nv = attn.v_proj(x).view(batch, length, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
    q, nk = L.apply_rotary_pos_emb(q, nk, cos, sin)
    k, v = grow(k, nk), grow(v, nv)
    if n_split == 5001:
        ops._CALLS += 1; g = attn.num_key_value_groups
        out = F.scaled_dot_product_attention(q, L.repeat_kv(k, g), L.repeat_kv(v, g), dropout_p=0.0, is_causal=False)
    else: out = pre_op(q.contiguous(), k, v, n_split)
    out = out.transpose(1, 2).contiguous().reshape(batch, length, -1)
    hidden = residual + attn.o_proj(out)
    hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return hidden, k, v


L.layer_step = layer_step
if __name__ == '__main__':
    sys.argv = ['benchmarks/bench_tensor_parallel.py', *sys.argv[1:]]
    runpy.run_path('benchmarks/bench_tensor_parallel.py', run_name='__main__')
