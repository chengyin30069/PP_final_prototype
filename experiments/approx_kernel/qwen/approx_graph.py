"""Approximate attention for all layers of a model, ready for CUDA Graph: the length, the tail window and the code update are read from GPU memory.
Per layer: PCA basis, mean/scale and the 2-bit codes of the keys. Scratch buffers are shared by the layers (they run one after another)."""
import os, torch
from torch.utils.cpp_extension import load
H = os.path.dirname(os.path.abspath(__file__)); B_ = os.path.expanduser('~/.cache/approx_graph'); os.makedirs(B_, exist_ok=True)
ext = load('fd_approx_graph', [H + '/approx_graph_bind.cpp', H + '/approx_graph.cu'], extra_cflags=['-O3'], extra_cuda_cflags=['-O3'], build_directory=B_, verbose=False)
HEAD, TAIL, BATCH = 64, 64, 64
STEP = {2: .9957, 4: .3352}
NONE = torch.empty(0, dtype=torch.int32)


def pca(k, dims=64):
    x = k[0, :, 8:].float(); x = x - x.mean(1, keepdim=True); C = torch.einsum('hsd,hse->hde', x, x) / x.shape[1]
    return torch.linalg.eigh(C)[1].flip(-1)[..., :dims].contiguous()


class ApproxLayers:
    """buf: list of (k, v) preallocated (1, Hkv, Smax, 128) FP16 buffers, one per layer. m, N, P fixed for one recording."""
    def __init__(s, buf, Hq, m, N, P=16, bits=2, seed=1):
        k0 = buf[0][0]; B, s.Hkv, s.Smax, D = k0.shape; assert B == 1 and D == 128; dev = k0.device
        s.buf, s.Hq, s.G, s.m, s.N, s.P, s.bits, s.seed = buf, Hq, Hq // s.Hkv, float(m), N, P, bits, seed; X, W = s.Hkv, 64 * bits // 32
        s.code = [torch.zeros((1, X, s.Smax, W), dtype=torch.int32, device=dev) for _ in buf]
        s.rt = [None] * len(buf); s.mu = [None] * len(buf); s.sg = [None] * len(buf); s.sig = [None] * len(buf)
        s.meta = torch.zeros(8, dtype=torch.int32, device=dev)
        s.sc = torch.empty((X, s.Smax, s.G), device=dev, dtype=torch.float16); s.cnt = torch.empty(X, device=dev, dtype=torch.int32)
        s.ms = torch.empty((X, N, s.G), device=dev); s.ls = torch.empty_like(s.ms)
        cap = int(m) + HEAD + 2 * BATCH + TAIL + N + 64
        s.list = torch.empty((X, cap), device=dev, dtype=torch.int32); s.lpi = torch.empty((X, cap), device=dev)
        sh = (1, Hq, P); s.pm = torch.empty(sh, device=dev); s.pl = torch.empty_like(s.pm); s.pp = torch.empty((*sh, D), device=dev)
        s.qr = torch.empty((X * s.G, 64), device=dev, dtype=torch.float16); s.q64 = s.qr.view(1, Hq, 1, 64); s.out = torch.empty((1, Hq, 1, D), device=dev, dtype=torch.float16)
        s.none = NONE.to(dev)

    def prepare(s, S0):
        """after the prefill K/V of S0 tokens are in the buffers: basis, statistics and codes of every layer; the next decode token is at position S0"""
        for i, (k, _) in enumerate(s.buf):
            R = pca(k[:, :, :S0]); s.rt[i] = R.transpose(1, 2).contiguous()
            kr = torch.einsum('hsd,hdc->hsc', k[0, :, :S0].float(), R)[:, 8:]; mu, sd = kr.mean(1), (kr.std(1) + 1e-6) * STEP[s.bits]
            s.mu[i], s.sg[i] = mu.contiguous(), sd.contiguous(); s.sig[i] = s.sg[i] * (64 / 128) ** .5
            ext.append(k, s.rt[i], s.mu[i], s.sg[i], s.code[i], 0, S0, s.bits, s.none)
        s.reset(S0)

    def reset(s, n_enc):
        s.meta.zero_(); s.meta[4] = n_enc

    def book(s, pos):                                 # once per step, before the first layer
        ext.book(pos, s.meta, BATCH, TAIL)

    def attn(s, i, q):
        k, v = s.buf[i]
        ext.append(k, s.rt[i], s.mu[i], s.sg[i], s.code[i], 0, BATCH, s.bits, s.meta)
        ext.qrot(q, s.rt[i], s.qr)
        ext.scan(s.q64, s.code[i], s.sig[i], s.sc, s.ms, s.ls, s.cnt, 0, s.N, s.bits, HEAD, 0, s.meta)
        ext.select(s.sc, s.ms, s.ls, s.list, s.lpi, s.cnt, 0, s.N, s.m, HEAD, 0, s.seed, s.meta)
        ext.gather(q, k, v, s.list, s.lpi, s.cnt, s.pm, s.pl, s.pp, s.P)
        ext.merge(s.pm, s.pl, s.pp, s.out)
        return s.out
