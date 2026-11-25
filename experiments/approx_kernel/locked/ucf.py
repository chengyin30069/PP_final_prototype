"""Coarse-to-fine attention with an importance-sampled tail (see ucf.cu). Keys get a small 2- or 4-bit copy; the FP16 KV cache is untouched."""
import os, torch
from torch.utils.cpp_extension import load
H = os.path.dirname(os.path.abspath(__file__)); B_ = os.path.expanduser('~/gqa_proto_build_ucf'); os.makedirs(B_, exist_ok=True)
ext = load('fducf', [H + '/bind_ucf.cpp', H + '/ucf.cu'], extra_cflags=['-O3'], extra_cuda_cflags=['-O3'], build_directory=B_, verbose=False)
from proto2 import ext as ext2
STEP = {2: .9957, 4: .3352}


def stats(k, bits):
    """Per-channel mean and step of K (fixed once, from the prompt; the first 8 tokens are outliers and left out)."""
    x = k[:, :, 8:].float(); mu = x.mean(2); return mu, (x.std(2) + 1e-6) * STEP[bits]


def encode(k, mu, sig, bits):
    """(B,Hkv,S,D) FP16 -> (B,Hkv,S,D*bits/32) int32 words of packed codes."""
    hi = 2 ** (bits - 1); B, Hkv, S, D = k.shape; per = 32 // bits
    c = (((k.float() - mu[:, :, None]) / sig[:, :, None]).floor().clamp(-hi, hi - 1) + hi).to(torch.int64).view(B, Hkv, S, D // per, per)
    w = (c << (torch.arange(per, device=k.device) * bits)).sum(-1)
    return torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)


class UCF:
    def __init__(s, q, k, v, code, sig, bits=2, budget=1024, sink=64, n=64, parts=16, cap=None, seed=1):
        B, Hq, _, D = q.shape; Hkv, S = k.shape[1:3]; G = Hq // Hkv; X = B * Hkv; dev = q.device
        s.q, s.k, s.v, s.code, s.sig, s.bits, s.budget, s.sink, s.n, s.parts, s.S, s.seed = q, k, v, code, sig, bits, float(budget), sink, n, parts, S, seed
        cap = cap or int(budget) + 2 * sink + n + 64
        s.sc = torch.empty((X, S, G), device=dev, dtype=torch.float16); s.ms = torch.empty((X, n, G), device=dev); s.ls = torch.empty_like(s.ms)
        s.cnt = torch.empty(X, device=dev, dtype=torch.int32); s.list = torch.empty((X, cap), device=dev, dtype=torch.int32); s.lpi = torch.empty((X, cap), device=dev)
        sh = (B, Hq, parts); s.m = torch.empty(sh, device=dev); s.l = torch.empty_like(s.m); s.p = torch.empty((*sh, D), device=dev); s.out = torch.empty_like(q)

    def stages(s):
        return dict(scan=lambda: ext.scan(s.q, s.code, s.sig, s.sc, s.ms, s.ls, s.cnt, s.S, s.n, s.bits, s.sink), select=lambda: ext.select(s.sc, s.ms, s.ls, s.list, s.lpi, s.cnt, s.S, s.n, s.budget, s.sink, s.seed),
                    gather=lambda: ext.gather(s.q, s.k, s.v, s.list, s.lpi, s.cnt, s.m, s.l, s.p, s.parts), merge=lambda: ext2.merge(s.m, s.l, s.p, s.out))

    def run(s):
        ext.scan(s.q, s.code, s.sig, s.sc, s.ms, s.ls, s.cnt, s.S, s.n, s.bits, s.sink)
        ext.select(s.sc, s.ms, s.ls, s.list, s.lpi, s.cnt, s.S, s.n, s.budget, s.sink, s.seed)
        ext.gather(s.q, s.k, s.v, s.list, s.lpi, s.cnt, s.m, s.l, s.p, s.parts)
        ext2.merge(s.m, s.l, s.p, s.out)
        return s.out


def ucf_methods(q, k, v):
    W = {}
    for bits, budgets in ((2, (1024, 4096)), (4, (1024, 4096))):
        mu, sig = stats(k, bits); code = encode(k, mu, sig, bits)
        for m in budgets:
            W[f'ours {bits}-bit m={m}'] = UCF(q, k, v, code, sig, bits, m, n=64 if q.shape[0] > 1 or bits == 2 else 128, parts=16 if m <= 1024 else 32).run
    return W
