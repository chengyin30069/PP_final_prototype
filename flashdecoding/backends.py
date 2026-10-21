"""Locked kernel-only baselines, with GQA conversion included in timing."""
import math
import torch
import torch.nn.functional as F
from .api import Workspace
from .reference import attention_reference

METHODS=['custom_unsplit','custom_split','eager_fp16','sdpa_math','sdpa_efficient','flashattention2']


def repeat_kv(x, hq):
    return x.repeat_interleave(hq//x.shape[1],dim=1)


def eager_attention(q,k,v):
    k,v=repeat_kv(k,q.shape[1]),repeat_kv(v,q.shape[1])
    # Model-style eager: FP16 GEMMs and FP32 softmax, distinct from FP32 oracle.
    scores=(q@k.transpose(-1,-2))/math.sqrt(q.shape[-1])
    return (scores.float().softmax(dim=-1).to(q.dtype)@v)


def forced_sdpa(q,k,v,kind):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    backend={'sdpa_math':SDPBackend.MATH,'sdpa_efficient':SDPBackend.EFFICIENT_ATTENTION}[kind]
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q,repeat_kv(k,q.shape[1]),repeat_kv(v,q.shape[1]),
                                             dropout_p=0.0,is_causal=False)


def make_method(method,q,k,v,n_split):
    if method=='flashattention2':
        raise NotImplementedError('Official FlashAttention-2 does not support T4 sm_75; not installed')
    if method.startswith('custom_'):
        ws=Workspace(q,k,v,1 if method=='custom_unsplit' else n_split)
        return ws.run,ws
    if method=='eager_fp16':
        return lambda:eager_attention(q,k,v),None
    if method in ('sdpa_math','sdpa_efficient'):
        return lambda:forced_sdpa(q,k,v,method),None
    raise ValueError(method)


def verify_backend(fn,method):
    # Outside timing: inspect actual dispatched CUDA/ATen operators.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn(); torch.cuda.synchronize()
    names=sorted({event.key for event in prof.key_averages()})
    required={'sdpa_math':'aten::_scaled_dot_product_attention_math',
              'sdpa_efficient':'aten::_scaled_dot_product_efficient_attention'}
    if method in required and not any(required[method] in n for n in names):
        raise RuntimeError(f'Backend proof missing: {required[method]}')
    if method.startswith('custom_') and not any('attention_kernel' in n or 'attention_runtime_kernel' in n for n in names):
        raise RuntimeError('Custom CUDA kernel missing from profiler')
    return names
