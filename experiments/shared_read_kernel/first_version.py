import os, torch
from torch.utils.cpp_extension import load
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', '..', 'csrc')
B = os.path.expanduser('~/.cache/shared_read_first_version'); os.makedirs(B, exist_ok=True)
ext = load('fd_first_version', [H + '/first_version_bind.cpp', H + '/first_version.cu', R + '/attention_merge.cu'], extra_include_paths=[R],
           extra_cflags=['-O3'], extra_cuda_cflags=['-O3'], build_directory=B, verbose=False)


class FirstVersion:
    """First shared-read kernel, kept for comparison."""
    def __init__(s, q, k, v, n):
        s.q, s.k, s.v = q, k, v
        s.n = min(n, k.shape[2]); sh = (q.shape[0], q.shape[1], s.n)
        s.m = torch.empty(sh, device=q.device); s.l = torch.empty_like(s.m)
        s.p = torch.empty((*sh, q.shape[-1]), device=q.device); s.out = torch.empty_like(q)

    def run(s):
        ext.gqa_split(s.q, s.k, s.v, s.m, s.l, s.p, s.n)
        ext.merge(s.m, s.l, s.p, s.out)
        return s.out
