"""Kernel only (split + merge), one interleaved run: HF default SDPA, main, first version, shared-read. Cold L2. Writes kernel.csv (GPU microseconds per call)."""
import csv, os, sys, statistics as st, torch, torch.nn.functional as F
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..')); sys.path.insert(0, H)
from flashdecoding.backends import make_method
from first_version import FirstVersion
from shared_read import SharedRead
OUT = sys.argv[1] if len(sys.argv) > 1 else 'kernel.csv'; rows = []; torch.manual_seed(0)


BUF = torch.zeros(64 << 20, dtype=torch.float32, device='cuda')   # 256 MB


def us(f, reps=30):
    """Mean time of one call with a cold L2: read 256 MB before every timed call (same idea as the team's --flush-l2).
    In a model every layer has its own KV, so the KV is never in L2 when its layer runs."""
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        BUF.amax(); a.record(); f(); b.record()
    torch.cuda.synchronize()
    return sum(a.elapsed_time(b) for a, b in ev) * 1000 / reps


for name, B, Hq, Hkv, d, Ss in (('qwen25', 1, 12, 2, 128, (2048, 8192, 16384, 32768, 65536)), ('qwen25', 4, 12, 2, 128, (2048, 8192, 16384, 32768)),
                                ('llama32', 1, 32, 8, 64, (2048, 8192, 16384, 32768, 65536)), ('llama32', 4, 32, 8, 64, (2048, 8192, 16384, 32768))):
    for S in Ss:
        mk = lambda h, s: torch.randn(B, h, s, d, device='cuda', dtype=torch.float16)
        q, k, v = mk(Hq, 1), mk(Hkv, S), mk(Hkv, S); g = Hq // Hkv
        kr, vr = k.repeat_interleave(g, 1).contiguous(), v.repeat_interleave(g, 1).contiguous()
        W = {('HF', 0): lambda: F.scaled_dot_product_attention(q, kr, vr)}
        for n in (64, 128): W['main', n] = make_method('custom_split', q, k, v, n)[0]
        for n in (32, 64, 128, 256): W['first_version', n] = FirstVersion(q, k, v, n).run
        for n in (32, 64, 128): W['shared_read', n] = SharedRead(q, k, v, n).run
        r = {}
        with torch.inference_mode():
            for f in W.values():
                for _ in range(20): f()
            for _ in range(9):
                for m, f in W.items(): r.setdefault(m, []).append(us(f))
        for (m, n), x in r.items(): rows.append(dict(model=name, batch_size=B, seq_len=S, method=m, n_split=n, us_median=round(st.median(x), 1), us_min=round(min(x), 1), us_max=round(max(x), 1), rounds=len(x)))
        b = lambda m: min(st.median(x) for (a, _), x in r.items() if a == m)
        print(f'{name} B={B} S={S}: HF {b("HF"):.0f} main {b("main"):.0f} first version {b("first_version"):.0f} shared-read {b("shared_read"):.0f} (N=64 {st.median(r["shared_read", 64]):.0f}) us', flush=True)
        del q, k, v, kr, vr, W; torch.cuda.empty_cache()
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
print('wrote', OUT)
