import operator
import torch
from .build import load_extension
from .ops import decode


def validate(q, k, v, n_split):
    if isinstance(n_split, bool):
        raise ValueError('n_split must be a positive integer')
    n = operator.index(n_split)
    if n < 1:
        raise ValueError('n_split must be positive')
    if any(not isinstance(x, torch.Tensor) for x in (q, k, v)):
        raise TypeError('Q/K/V must be tensors')
    if any(x.ndim != 4 for x in (q, k, v)):
        raise ValueError('Q/K/V must have rank 4')
    if q.shape[2] != 1:
        raise ValueError('Only Lq=1 is supported')
    if any(d < 1 for x in (q, k, v) for d in x.shape):
        raise ValueError('Dimensions must be positive')
    if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3]:
        raise ValueError('Inconsistent Q/K/V shapes')
    if q.shape[1] % k.shape[1]:
        raise ValueError('Hq must be divisible by Hkv')
    if any(x.device != q.device for x in (k, v)):
        raise ValueError('Q/K/V devices must match')
    if any(x.dtype != torch.float16 for x in (q, k, v)):
        raise ValueError('Q/K/V must be FP16')
    packed_kv_rows = q.shape[-1] == 256 and k.stride()[-2:] == v.stride()[-2:] == (256, 1)
    if not q.is_contiguous() or not (packed_kv_rows or (k.is_contiguous() and v.is_contiguous())):
        raise ValueError('Q/K/V must be contiguous, except D=256 KV with packed sequence and head dimensions')
    if any(x.requires_grad for x in (q, k, v)):
        raise ValueError('Inference only; backward is unsupported')
    if q.device.type != 'cuda':
        raise ValueError('Q/K/V must be CUDA tensors')
    if torch.cuda.get_device_capability(q.device) < (7, 5):
        raise ValueError('Requires compute capability >= 7.5')
    return min(n, k.shape[2])


class Workspace:
    """Internal reusable storage for CUDA Event steady-state measurements."""
    def __init__(self, q, k, v, n_split, *, shared_read=False):
        self.n = validate(q, k, v, n_split)
        self.q, self.k, self.v = q, k, v
        self.out = torch.empty_like(q)
        self.ext = load_extension()
        self.split_out = self.ext.split_out if shared_read else self.ext._per_head_split_out
        self.scratch_bytes = 0
        if self.n > 1:
            shape = (q.shape[0], q.shape[1], self.n)
            self.m = torch.empty(shape, device=q.device, dtype=torch.float32)
            self.l = torch.empty_like(self.m)
            self.p = torch.empty((*shape, q.shape[-1]), device=q.device, dtype=torch.float32)
            self.scratch_bytes = (self.m.numel() + self.l.numel() + self.p.numel()) * 4

    def stage1(self):
        if self.n == 1:
            self.ext.unsplit_out(self.q, self.k, self.v, self.out)
        else:
            self.split_out(self.q, self.k, self.v, self.m, self.l, self.p, self.n)

    def stage2(self):
        if self.n > 1:
            self.ext.merge_out(self.m, self.l, self.p, self.out)

    def run(self):
        self.stage1()
        self.stage2()
        return self.out


def flash_decode(q, k, v, n_split=1):
    """Compute softmax(QKᵀ/√D)V; inputs contiguous CUDA FP16, Lq=1.

    D=256 also accepts KV views with packed sequence and embedding dimensions.
    Supports GQA, any positive D, S>=1. n_split is clamped to S. No mask,
    projections, RoPE, autograd or implicit attention fallback is performed.
    """
    if not torch.compiler.is_compiling():
        validate(q, k, v, n_split)
    return decode(q, k, v, n_split)
