"""Approximate attention with PCA-rotated 64-channel coarse keys (see ucf4.cu)."""
import os, torch
from torch.utils.cpp_extension import load
from ucf import STEP, encode
H = os.path.dirname(os.path.abspath(__file__)); B_ = os.path.expanduser('~/gqa_proto_build_ucf4'); os.makedirs(B_, exist_ok=True)
ext = load('fducf4', [H + '/bind_ucf4.cpp', H + '/ucf4.cu'], extra_cflags=['-O3'], extra_cuda_cflags=['-O3'], build_directory=B_, verbose=False)


def pca(k, dims=64):
    """per-KV-head PCA basis of the keys (the first 8 tokens are outliers and left out): (Hkv, D, dims), columns by variance."""
    x = k[0, :, 8:].float(); x = x - x.mean(1, keepdim=True); C = torch.einsum('hsd,hse->hde', x, x) / x.shape[1]
    return torch.linalg.eigh(C)[1].flip(-1)[..., :dims].contiguous()


def rotate(k, R):
    return torch.einsum('hsd,hdc->hsc', k[0].float(), R)[None]


def stats4(kr, bits):
    x = kr[0, :, 8:]; return x.mean(1), (x.std(1) + 1e-6) * STEP[bits]


class UCF4:
    """q/k/v as in UCF (128 channels, exact); R from pca(k); kr = rotate(k, R), (1,Hkv,S,64)."""
    def __init__(s, q, k, v, R, kr, bits=2, budget=1024, sink=64, n=64, parts=16, seed=1):
        B, Hq, _, D = q.shape; Hkv, S = k.shape[1:3]; G = Hq // Hkv; X = B * Hkv; dev = q.device; assert B == 1
        s.q, s.k, s.v, s.bits, s.budget, s.sink, s.n, s.parts, s.S, s.seed = q, k, v, bits, float(budget), sink, n, parts, S, seed
        mu, sig = stats4(kr, bits); s.rt = R.transpose(1, 2).contiguous(); s.code = encode(kr, mu[None], sig[None], bits); s.sig = sig * (64 / 128) ** .5
        s.qr = torch.empty((X * G, 64), device=dev, dtype=torch.float16); s.q64 = s.qr.view(B, Hkv * G, 1, 64)
        cap = int(min(budget, S)) + 2 * sink + n + 64
        s.sc = torch.empty((X, S, G), device=dev, dtype=torch.float16); s.ms = torch.empty((X, n, G), device=dev); s.ls = torch.empty_like(s.ms)
        s.cnt = torch.empty(X, device=dev, dtype=torch.int32); s.list = torch.empty((X, cap), device=dev, dtype=torch.int32); s.lpi = torch.empty((X, cap), device=dev)
        sh = (B, Hq, parts); s.m = torch.empty(sh, device=dev); s.l = torch.empty_like(s.m); s.p = torch.empty((*sh, D), device=dev); s.out = torch.empty_like(q)

    def run(s):
        ext.qrot(s.q, s.rt, s.qr)
        ext.scan(s.q64, s.code, s.sig, s.sc, s.ms, s.ls, s.cnt, s.S, s.n, s.bits, s.sink)
        ext.select(s.sc, s.ms, s.ls, s.list, s.lpi, s.cnt, s.S, s.n, s.budget, s.sink, s.seed)
        ext.gather(s.q, s.k, s.v, s.list, s.lpi, s.cnt, s.m, s.l, s.p, s.parts)
        ext.merge(s.m, s.l, s.p, s.out)
        return s.out
