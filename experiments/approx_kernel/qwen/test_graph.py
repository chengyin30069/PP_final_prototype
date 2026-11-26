"""The CUDA Graph version must match the packaged Decoder (approx.py) within the Decoder's own run-to-run difference (order of the atomic list), eagerly and when one recorded graph is replayed for every step.
Qwen2.5-1.5B shapes (2 KV heads, 12 query heads), synthetic low-rank keys."""
import sys, os
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(1, os.path.dirname(H))
import torch
from approx_graph import ApproxLayers
from approx import Decoder


def mix32(a):
    M = 0xffffffff; a &= M; a ^= a >> 16; a = (a * 0x85ebca6b) & M; a ^= a >> 13; a = (a * 0xc2b2ae35) & M; a ^= a >> 16; return a


def eff(seed, S): return seed ^ mix32((S * 2654435761) & 0xffffffff)


def rel(a, b): return float((a.float() - b.float()).norm() / b.float().norm())


def make(Smax, X=2, seed=0):
    torch.manual_seed(seed); W = torch.randn(1, X, 128, 48, device='cuda'); lat = torch.randn(1, X, Smax, 48, device='cuda')
    k = ((lat @ W.transpose(-1, -2)) * .4 + .25 * torch.randn(1, X, Smax, 128, device='cuda') + 2.0 * torch.randn(1, X, 1, 128, device='cuda')).half(); v = torch.randn(1, X, Smax, 128, device='cuda').half(); return k, v


with torch.inference_mode():
    S0, T, Hq, m, N = 4000, 300, 12, 1024, 32
    k, v = make(8192); d = Decoder(k, v, Hq, 2); d.prefill(S0)
    A = ApproxLayers([(k, v)], Hq, m, N); A.prepare(S0)
    print('codes of the prompt identical:', bool((A.code[0][:, :, :S0] == d.code[:, :, :S0]).all()), ' basis identical:', bool((A.rt[0] == d.rt).all()), ' sig identical:', bool((A.sig[0] == d.sig).all()), flush=True)
    torch.manual_seed(5); qs = [(torch.randn(1, Hq, 1, 128, device='cuda') * 1.5).half() for _ in range(T)]
    same, enc, ref, rself, rab, selfsame = 0, 0, [], 0., 0., 0
    for t in range(T):                                   # eager, step by step
        S = S0 + 1 + t; A.book(torch.tensor([S - 1], device='cuda')); a = A.attn(0, qs[t]).clone()
        d.S = S; d.seed = eff(1, S); b = d.step(qs[t], m=m, N=N).clone(); ref.append(b)
        b2 = d.step(qs[t], m=m, N=N).clone(); selfsame += bool(torch.equal(b, b2)); rself = max(rself, rel(b2, b)); rab = max(rab, rel(a, b))
        same += bool(torch.equal(a, b)); enc += int(A.meta[4]) == d.n_enc
    print(f'the packaged Decoder run twice on the same step: bit-identical in {selfsame}/{T}, max relative difference {rself:.1e} (order of the atomic list)', flush=True)
    print(f'eager: max relative difference to the Decoder {rab:.1e}; outputs bit-identical in {same}/{T} steps, number of encoded tokens equal in {enc}/{T}; final n_enc {int(A.meta[4])} vs {d.n_enc}, tail {int(A.meta[1])} vs {d.tail()}', flush=True)
    A.reset(S0); pos = torch.tensor([S0], device='cuda'); q = qs[0].clone()
    for _ in range(2): A.book(pos); A.attn(0, q)          # warm up (S0+1 only: no code update)
    A.reset(S0); torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): A.book(pos); out = A.attn(0, q)
    A.reset(S0); same, rg = 0, 0.
    for t in range(T):
        pos.fill_(S0 + t); q.copy_(qs[t]); g.replay(); same += bool(torch.equal(out, ref[t])); rg = max(rg, rel(out, ref[t]))
    torch.cuda.synchronize(); print(f'one recorded graph replayed for {T} steps: max relative difference {rg:.1e}, bit-identical in {same}/{T}; final n_enc {int(A.meta[4])}', flush=True)
