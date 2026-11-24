"""Correctness: peaked/flat/extreme attention, tails, odd S, N>S; relative error vs FP64 oracle, next to the team's kernel."""
import os, sys, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..')); sys.path.insert(0, H)
from flashdecoding.backends import make_method
from proto import GQA
dev = 'cuda'


def oracle(q, k, v):
    g = q.shape[1] // k.shape[1]
    K = k.repeat_interleave(g, 1).double(); V = v.repeat_interleave(g, 1).double()
    return torch.softmax(q.double() @ K.transpose(-1, -2) / q.shape[-1] ** .5, -1) @ V


worst = {'team': 0., 'gqa': 0.}; n_cases = 0; bad = []
for Hq, Hkv, d in ((12, 2, 128), (32, 8, 64), (8, 2, 128), (8, 8, 128), (8, 8, 64)):
    for B in (1, 4):
        for S in (1, 2, 31, 32, 33, 127, 1000, 4097, 16384):
            for scale in (0.1, 1.0, 6.0):      # flat .. very peaked
                for N in (2, 3, 64, 256, 1000):
                    torch.manual_seed(n_cases)
                    mk = lambda h, s, c=1.0: (torch.randn(B, h, s, d, device=dev) * c).half()
                    q, k, v = mk(Hq, 1, scale), mk(Hkv, S), mk(Hkv, S)
                    if S > 10: k[:, :, S // 2] = q[:, ::Hq // Hkv, 0] * (1 / max(scale, 1))   # plant a strong match
                    n = min(N, S)
                    ref = oracle(q, k, v); norm = ref.norm()
                    g = GQA(q, k, v, n); g.out.fill_(float('nan')); g.p.fill_(float('nan')); g.m.fill_(float('nan')); g.l.fill_(float('nan'))
                    e = float((g.run().double() - ref).norm() / norm)
                    t = float((make_method('custom_split', q, k, v, n)[0]().double() - ref).norm() / norm)
                    worst['gqa'] = max(worst['gqa'], e); worst['team'] = max(worst['team'], t); n_cases += 1
                    if not e < 2e-3: bad.append((Hq, Hkv, d, B, S, scale, N, e, t))
print('cases', n_cases, 'worst relative error', worst, 'bad', len(bad), bad[:5])
