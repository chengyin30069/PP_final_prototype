"""FP8 (e4m3) KV cache for Danny's shared-read kernel.
Storage per KV row (one token, one KV head): D bytes of e4m3 + one FP32 scale = amax(|row|) / 448.
Reads per row: D + 4 bytes instead of 2D (FP16) -> 48% fewer bytes for D=128, 47% for D=64."""
import os, sys, torch
H = os.path.dirname(os.path.abspath(__file__)); CORE = os.path.join(H, '..', 'shared_read_kernel')
sys.path.insert(0, CORE); sys.path.insert(0, os.path.join(H, '..', '..'))
from torch.utils.cpp_extension import load
from shared_read import ext as sr_ext          # same merge kernel (Stage-1 outputs are identical in layout)
from first_version import ext as fv_ext
B = os.path.expanduser('~/.cache/fp8_kv_build'); os.makedirs(B, exist_ok=True)
ext = load('fp8_kv', [H + '/fp8_bind.cpp', H + '/fp8_kv.cu'], extra_cflags=['-O3'], extra_cuda_cflags=['-O3'], build_directory=B, verbose=False)
E4M3_MAX = 448.0


def quantize(x):
    """x (..., D) FP16/FP32 -> (e4m3 bytes as uint8 (..., D), FP32 scale (...)). Per-row absmax scaling."""
    xf = x.float()
    scale = xf.abs().amax(-1).clamp_min(1e-12) / E4M3_MAX
    q = (xf / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)
    return q, scale


def dequantize(q, scale):
    return q.view(torch.float8_e4m3fn).float() * scale.unsqueeze(-1)


class FP8Decode:
    """q (B,Hq,1,D) FP16 contiguous; k8,v8 uint8 (B,Hkv,S,D) (slices of a larger buffer allowed); ks,vs FP32 (B,Hkv,S)."""
    def __init__(s, q, k8, v8, ks, vs, n):
        s.q, s.k8, s.v8, s.ks, s.vs = q, k8, v8, ks, vs
        s.n = max(1, min(n, k8.shape[2])); sh = (q.shape[0], q.shape[1], s.n)
        s.m = torch.empty(sh, device=q.device); s.l = torch.empty_like(s.m)
        s.p = torch.empty((*sh, q.shape[-1]), device=q.device); s.out = torch.empty_like(q)

    def run(s):
        ext.split(s.q, s.k8, s.v8, s.ks, s.vs, s.m, s.l, s.p, s.n)
        (sr_ext if s.n <= 1024 else fv_ext).merge(s.m, s.l, s.p, s.out)
        return s.out
