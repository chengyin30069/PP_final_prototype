"""Approximate attention as a decoder: preallocated K/V, PCA basis fixed at prefill, codes of the keys updated in batches of 64 (the last 64..127 tokens are always read exactly and need no code)."""
import os, torch
from torch.utils.cpp_extension import load
H = os.path.dirname(os.path.abspath(__file__)); B_ = os.path.expanduser('~/.cache/approx_kernel'); os.makedirs(B_, exist_ok=True)
ext = load('fd_approx', [H + '/approx_bind.cpp', H + '/approx.cu'], extra_cflags=['-O3'], extra_cuda_cflags=['-O3'], build_directory=B_, verbose=False)
HEAD, TAIL, BATCH = 64, 64, 64
STEP = {2: .9957, 4: .3352}                                   # step of the uniform quantizer in units of the channel's standard deviation


def encode(k, mu, sig, bits):
    """(B,Hkv,S,d) -> (B,Hkv,S,d*bits/32) int32 words of packed codes; mu, sig: (B,Hkv,d)"""
    hi = 2 ** (bits - 1); B, Hkv, S, d = k.shape; per = 32 // bits
    c = (((k.float() - mu[:, :, None]) / sig[:, :, None]).floor().clamp(-hi, hi - 1) + hi).to(torch.int64).view(B, Hkv, S, d // per, per)
    w = (c << (torch.arange(per, device=k.device) * bits)).sum(-1)
    return torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)




def pca(k, dims=64):
    """per-KV-head PCA basis of the keys (first 8 tokens left out): (Hkv, D, dims), columns by variance."""
    x = k[0, :, 8:].float(); x = x - x.mean(1, keepdim=True); C = torch.einsum('hsd,hse->hde', x, x) / x.shape[1]
    return torch.linalg.eigh(C)[1].flip(-1)[..., :dims].contiguous()


def stats(kr, bits):
    x = kr[0, :, 8:]; return x.mean(1), (x.std(1) + 1e-6) * STEP[bits]


class Decoder:
    """K/V are preallocated (1, Hkv, Smax, 128) FP16 buffers. prefill(S) prepares the codes of the first S tokens; then append one token at a time and call step(q)."""
    def __init__(s, k, v, Hq, bits=2, parts=16, seed=1):
        B, s.Hkv, s.Smax, D = k.shape; s.G = Hq // s.Hkv; dev = k.device; assert B == 1 and D == 128
        s.k, s.v, s.bits, s.parts, s.seed, s.D = k, v, bits, parts, seed, D; X = s.Hkv; W = 64 * bits // 32
        s.code = torch.zeros((1, X, s.Smax, W), dtype=torch.int32, device=dev); s.S = s.n_enc = 0
        s.sc = torch.empty((X, s.Smax, s.G), device=dev, dtype=torch.float16); s.cnt = torch.empty(X, device=dev, dtype=torch.int32)
        s.ms = s.ls = None; s.qr = torch.empty((X * s.G, 64), device=dev, dtype=torch.float16); s.q64 = s.qr.view(1, Hq, 1, 64); s.out = torch.empty((1, Hq, 1, D), device=dev, dtype=torch.float16); s.setup = {}

    def prefill(s, S):
        kk = s.k[:, :, :S]; s.R = pca(kk); s.rt = s.R.transpose(1, 2).contiguous(); kr = torch.einsum('hsd,hdc->hsc', kk[0].float(), s.R)[None]
        mu, sg = stats(kr, s.bits); s.mu, s.sg = mu.contiguous(), sg.contiguous(); s.sig = s.sg * (64 / 128) ** .5
        s.code[:, :, :S] = encode(kr, mu[None], sg[None], s.bits); s.S = S; s.n_enc = S

    def _bufs(s, N, m, tail):
        if s.setup.get('key') != (N, m, s.parts):
            cap = int(m) + HEAD + 2 * BATCH + TAIL + N + 64
            s.ms = torch.empty((s.Hkv, N, s.G), device=s.k.device); s.ls = torch.empty_like(s.ms); s.list = torch.empty((s.Hkv, cap), device=s.k.device, dtype=torch.int32); s.lpi = torch.empty((s.Hkv, cap), device=s.k.device)
            sh = (1, s.Hkv * s.G, s.parts); s.m = torch.empty(sh, device=s.k.device); s.l = torch.empty_like(s.m); s.p = torch.empty((*sh, s.D), device=s.k.device); s.setup = dict(key=(N, m, s.parts))

    def update(s):
        """encode the 64 keys that have just left the always-read tail window, when there are enough of them (amortized: one call every 64 tokens)"""
        if s.S - s.n_enc >= BATCH + TAIL:
            ext.append(s.k, s.rt, s.mu, s.sg, s.code, s.n_enc, BATCH, s.bits); s.n_enc += BATCH

    def tail(s): return max(TAIL, s.S - s.n_enc)

    def step(s, q, m=None, N=None):
        """one decode-attention step over the s.S tokens in the buffers; q (1,Hq,1,128) FP16"""
        s.update(); t = s.tail(); m = m or max(512, s.S // 64); N = N or max(16, s.S // 1024); s._bufs(N, m, t)
        ext.qrot(q, s.rt, s.qr)
        ext.scan(s.q64, s.code, s.sig, s.sc, s.ms, s.ls, s.cnt, s.S, N, s.bits, HEAD, t)
        ext.select(s.sc, s.ms, s.ls, s.list, s.lpi, s.cnt, s.S, N, float(m), HEAD, t, s.seed)
        ext.gather(q, s.k[:, :, :s.S], s.v[:, :, :s.S], s.list, s.lpi, s.cnt, s.m, s.l, s.p, s.parts)
        ext.merge(s.m, s.l, s.p, s.out)
        return s.out
