"""Correctness of the shared-read kernel: peaked/flat/extreme attention, tails, odd S, N>S; relative error vs FP64 oracle next to main and the first version.
Every case is run on contiguous K/V and again on a slice of a larger buffer whose unused tail is NaN (preallocated KV): results must be bit-identical."""
import os, sys, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..')); sys.path.insert(0, H)
from flashdecoding.backends import make_method
from first_version import FirstVersion
from shared_read import SharedRead, shared_read_decode
dev = 'cuda'


def oracle(q, k, v):
    g = q.shape[1] // k.shape[1]
    K = k.repeat_interleave(g, 1).double(); V = v.repeat_interleave(g, 1).double()
    return torch.softmax(q.double() @ K.transpose(-1, -2) / q.shape[-1] ** .5, -1) @ V


def padded(x, extra):
    b = torch.full((x.shape[0], x.shape[1], x.shape[2] + extra, x.shape[3]), float('nan'), device=dev, dtype=x.dtype)
    b[:, :, :x.shape[2]] = x
    return b[:, :, :x.shape[2]]


worst = {'main': 0., 'first_version': 0., 'shared_read': 0.}; n_cases = 0; bad = []; strided = 0
import time; T0 = time.time()
for Hq, Hkv, d in ((12, 2, 128), (32, 8, 64), (8, 2, 128), (8, 8, 128), (8, 8, 64)):
    print(Hq, Hkv, d, 'start', round(time.time() - T0, 1), 's', flush=True)
    for B in (1, 4):
        for S in (1, 2, 31, 32, 33, 127, 1000, 4097, 16384):
            for scale in (0.1, 1.0, 6.0):      # flat .. very peaked
                for N in (2, 3, 64, 256, 1000):
                    torch.manual_seed(n_cases)
                    mk = lambda h, s, c=1.0: (torch.randn(B, h, s, d, device=dev) * c).half()
                    q, k, v = mk(Hq, 1, scale), mk(Hkv, S), mk(Hkv, S)
                    if S > 10: k[:, :, S // 2] = q[:, ::Hq // Hkv, 0] * (1 / max(scale, 1))   # plant a strong match
                    n = min(N, S); ref = oracle(q, k, v); norm = ref.norm(); e = {}
                    e['main'] = float((make_method('custom_split', q, k, v, n)[0]().double() - ref).norm() / norm)
                    for t, c in (('first_version', FirstVersion), ('shared_read', SharedRead)):
                        g = c(q, k, v, n)
                        for x in (g.out, g.p, g.m, g.l): x.fill_(float('nan'))
                        o = g.run().clone(); e[t] = float((o.double() - ref).norm() / norm)
                        if t == 'shared_read':
                            g2 = c(q, padded(k, 77), padded(v, 200), n); strided += 1
                            for x in (g2.out, g2.p, g2.m, g2.l): x.fill_(float('nan'))
                            if not (torch.equal(g2.run(), o) and torch.equal(shared_read_decode(q, g2.k, g2.v, n), o)): bad.append(('strided', t, Hq, Hkv, d, B, S, scale, N))
                    for t, x in e.items(): worst[t] = max(worst[t], x)
                    n_cases += 1
                    if not e['shared_read'] < 2e-3: bad.append((Hq, Hkv, d, B, S, scale, N, e))
print('cases', n_cases, 'strided runs', strided, 'worst relative error', worst, 'bad', len(bad), bad[:5])
