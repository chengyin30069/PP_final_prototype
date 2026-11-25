"""Incremental code update: bit equality with the full encoding, error of a decode loop, and what one update costs (8B shapes, synthetic low-rank keys)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, statistics as st
from approx import Decoder, ext, pca, stats, encode, HEAD, TAIL, BATCH
BUF = torch.zeros(64 << 20, dtype=torch.float32, device='cuda')


def us(f, reps=20):
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev: BUF.amax(); a.record(); f(); b.record()
    torch.cuda.synchronize(); return sum(a.elapsed_time(b) for a, b in ev) * 1000 / reps


def make(S, Smax, seed=0):
    torch.manual_seed(seed); W = torch.randn(1, 8, 128, 48, device='cuda'); lat = torch.randn(1, 8, Smax, 48, device='cuda')
    k = ((lat @ W.transpose(-1, -2)) * .4 + .25 * torch.randn(1, 8, Smax, 128, device='cuda')).half(); v = torch.randn(1, 8, Smax, 128, device='cuda').half(); return k, v


def exact(q, k, v):
    s = torch.matmul(q[0].view(8, 4, 128).float(), k[0].float().transpose(-1, -2)) / 128 ** .5; return torch.matmul(torch.softmax(s, -1), v[0].float()).view(1, 32, 1, 128)


def rel(a, b): return float((a.float() - b).norm() / b.norm())


with torch.inference_mode():
    for bits in (2, 4):                                                                                     # 1. codes of the appended rows against the plain encoding of the rotated rows
        k, v = make(3000, 4096); d = Decoder(k, v, 32, bits); d.prefill(3000); d.S = 3000 + 400; full = encode(torch.einsum('hsd,hdc->hsc', k[0, :, :3400].float(), d.R)[None], d.mu[None], d.sg[None], bits)
        d.n_enc = 3000; ext.append(d.k, d.rt, d.mu, d.sg, d.code, 3000, 256, bits); a = d.code[0, :, 3000:3256].cpu(); b = full[0, :, 3000:3256].cpu(); eq = float((a == b).float().mean())
        bits_eq = 1 - float((((a ^ b) & 0xffffffff) != 0).float().mean()); print(f'{bits}-bit: words identical to the reference encoding {eq * 100:.4f} % ({bits_eq:.6f})', flush=True)
    k, v = make(4096, 8192); d = Decoder(k, v, 32, 2); d.prefill(4000); err, errs = [], []                  # 2. decode loop
    torch.manual_seed(5)
    for t in range(300):
        d.S += 1; q = (torch.randn(1, 32, 1, 128, device='cuda') * 1.5).half(); out = d.step(q, m=1024, N=32); ref = exact(q, k[:, :, :d.S], v[:, :, :d.S]); err.append(rel(out, ref)); errs.append(d.tail())
    print(f'decode loop 300 steps from S=4000: error mean {sum(err) / len(err):.3f}  min {min(err):.3f} max {max(err):.3f}; tail window in {min(errs)}..{max(errs)}, n_enc {d.n_enc}, S {d.S}', flush=True)
    # 3. timing
    for S in (32768, 65536):
        k, v = make(S, S + 256); m, N = max(512, S // 64), max(16, S // 1024); d = Decoder(k, v, 32, 2); d.prefill(S); q = (torch.randn(1, 32, 1, 128, device='cuda') * 1.5).half()
        for _ in range(20): d.step(q, m=m, N=N)
        base = st.median([us(lambda: d.step(q, m=m, N=N)) for _ in range(7)])                               # n_enc=S: tail=64 as at prefill
        r = {}
        for extra in (0, 63):                                                                                 # tail 64 / 127
            d.S = S; d.n_enc = S - TAIL - extra
            r[extra] = st.median([us(lambda: d.step(q, m=m, N=N)) for _ in range(7)])
        d.S = S; d.n_enc = S - TAIL - BATCH                                                                    # 4. the batch update alone (64 rows)
        ap = st.median([us(lambda: ext.append(d.k, d.rt, d.mu, d.sg, d.code, S - TAIL - BATCH, BATCH, 2)) for _ in range(7)])
        one = st.median([us(lambda: ext.append(d.k, d.rt, d.mu, d.sg, d.code, S - 100, 1, 2)) for _ in range(7)])
        print(f'S={S}: step (codes complete) {base:.1f} us; tail 64 {r[0]:.1f}, tail 127 {r[63]:.1f} us; batch update of 64 rows {ap:.1f} us (per step {ap / 64:.2f} us); one row alone {one:.1f} us  -> amortized step about {(r[0] + r[63]) / 2 + ap / 64:.1f} us', flush=True)
