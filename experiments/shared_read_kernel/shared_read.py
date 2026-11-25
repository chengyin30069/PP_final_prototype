import os, torch
from torch.utils.cpp_extension import load
from first_version import FirstVersion, ext as ext1
H = os.path.dirname(os.path.abspath(__file__)); B = os.path.expanduser('~/.cache/shared_read_kernel'); os.makedirs(B, exist_ok=True)
ext = load('fd_shared_read', [H + '/shared_read_bind.cpp', H + '/shared_read.cu'], extra_cflags=['-O3'], extra_cuda_cflags=['-O3'], build_directory=B, verbose=False)


class SharedRead(FirstVersion):
    """Shared-read kernel. K/V may be a slice buf[:, :, :S] of a larger preallocated (B, Hkv, Smax, D) buffer; Q must be contiguous."""
    def stage1(s): ext.split(s.q, s.k, s.v, s.m, s.l, s.p, s.n)
    def stage2(s): (ext if s.n <= 1024 else ext1).merge(s.m, s.l, s.p, s.out)
    def run(s):
        s.stage1(); s.stage2()
        return s.out


def shared_read_decode(q, k, v, n_split=64):
    """q (B,Hq,1,D) contiguous, k/v (B,Hkv,S,D) contiguous or a slice of a preallocated buffer; FP16 CUDA. Returns (B,Hq,1,D)."""
    if any(x.dtype != torch.float16 or x.device.type != 'cuda' for x in (q, k, v)): raise ValueError('Q/K/V must be FP16 CUDA tensors')
    if q.ndim != 4 or q.shape[2] != 1 or not q.is_contiguous() or k.shape != v.shape or k.shape[0] != q.shape[0] or k.shape[3] != q.shape[3] or q.shape[1] % k.shape[1]:
        raise ValueError('bad Q/K/V shapes')
    return SharedRead(q, k, v, n_split).run()
