"""Functional dispatcher CUDA op with a FakeTensor implementation.

The registered body calls the same C++/CUDA extension as Workspace. Inductor
sees an opaque operator, not a substitute attention implementation.
"""
import torch

_CALLS = 0

@torch.library.custom_op('flashdecoding::decode', mutates_args=(), device_types='cuda')
def decode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n_split: int, shared_read: bool = False) -> torch.Tensor:
    from .api import Workspace
    global _CALLS
    _CALLS += 1
    return Workspace(q, k, v, n_split, shared_read=shared_read).run()


@decode.register_fake
def _decode_fake(q, k, v, n_split, shared_read=False):
    torch._check(q.ndim == 4 and k.ndim == 4 and v.ndim == 4)
    torch._check(q.shape[2] == 1)
    torch._check(q.shape[-1] > 0)
    torch._check(n_split > 0)
    torch._check(q.shape[0] == k.shape[0])
    torch._check(q.shape[-1] == k.shape[-1])
    torch._check(k.shape == v.shape)
    torch._check(q.shape[1] % k.shape[1] == 0)
    return torch.empty_like(q)


def call_count():
    return _CALLS
