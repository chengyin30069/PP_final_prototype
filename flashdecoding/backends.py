"""Locked kernel-only baselines, with GQA conversion included in timing."""
from contextlib import contextmanager
from functools import partial
import math
import torch
import torch.nn.functional as F
from .api import Workspace
from .reference import attention_reference

METHODS=['custom_unsplit','custom_split','eager_fp16','sdpa_math','sdpa_efficient','flashattention2']
DECODE_BACKENDS = ('eager_fp16', 'sdpa_math', 'sdpa_efficient', 'sdpa_flash')
TORCH_SDPA = F.scaled_dot_product_attention


def repeat_kv(x, hq):
    return x.repeat_interleave(hq//x.shape[1],dim=1)


def eager_attention(q,k,v):
    k,v=repeat_kv(k,q.shape[1]),repeat_kv(v,q.shape[1])
    # Model-style eager: FP16 GEMMs and FP32 softmax, distinct from FP32 oracle.
    scores=(q@k.transpose(-1,-2))/math.sqrt(q.shape[-1])
    return (scores.float().softmax(dim=-1).to(q.dtype)@v)


def select_decode_attention(method, q, k, v, *, attn_mask=None, dropout_p=0.0,
                            is_causal=False, scale=None, enable_gqa=False):
    """Alternative attention on an unpadded, one-token HF decode call."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if q.shape[-2] != 1 or is_causal or dropout_p:
        raise ValueError('Backend comparison requires unmasked, one-token inference')
    if method in ('eager_fp16', 'sdpa_efficient') and enable_gqa:
        k, v = repeat_kv(k, q.shape[1]), repeat_kv(v, q.shape[1])
        enable_gqa = False
    if method == 'eager_fp16':
        scale = q.shape[-1] ** -0.5 if scale is None else scale
        scores = (q @ k.transpose(-1, -2)) * scale
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attn_mask, float('-inf'))
            else:
                scores = scores + attn_mask
        return scores.float().softmax(dim=-1).to(q.dtype) @ v

    backend = {'sdpa_math': SDPBackend.MATH, 'sdpa_efficient': SDPBackend.EFFICIENT_ATTENTION,
               'sdpa_flash': SDPBackend.FLASH_ATTENTION}[method]
    # Each decode query is at the end of its unpadded cache. An all-visible
    # mask is redundant and Flash SDPA only accepts the implicit form.
    if method == 'sdpa_flash':
        attn_mask = None
    with sdpa_kernel(backend):
        return TORCH_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=0.0,
                          is_causal=False, scale=scale, enable_gqa=enable_gqa)


@contextmanager
def use_hf_decode_backend(method):
    """Switch the decode call alone; prefill uses the unmodified HF path."""
    original = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = partial(select_decode_attention, method)
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original


def forced_sdpa(q,k,v,kind):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    backend={'sdpa_math':SDPBackend.MATH,'sdpa_efficient':SDPBackend.EFFICIENT_ATTENTION}[kind]
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q,repeat_kv(k,q.shape[1]),repeat_kv(v,q.shape[1]),
                                             dropout_p=0.0,is_causal=False)


def make_method(method,q,k,v,n_split,*,shared_read=False):
    if method=='flashattention2':
        capability = torch.cuda.get_device_capability(q.device)
        if capability < (8, 0):
            raise NotImplementedError('Official FlashAttention-2 requires compute capability >= 8.0')
        raise NotImplementedError('Official FlashAttention-2 baseline is not configured; eager and forced SDPA baselines are available')
    if method.startswith('custom_'):
        ws=Workspace(q,k,v,1 if method=='custom_unsplit' else n_split,shared_read=shared_read)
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
