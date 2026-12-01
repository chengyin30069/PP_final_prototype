"""Does auto_n.py pick a good N? Kernel only, cold L2. usage: python auto_n_eval.py <output folder>
The selector only sees its own calibration points (S = 256, 2048, 16384). It is judged on lengths that were NOT used for calibration, on several batch sizes and on model
shapes including ones we never tuned for, against the exhaustive best N of the same run (every candidate N is measured) and against fixed N."""
import csv, math, os, statistics as st, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..')); sys.path.insert(0, H)
import torch
from flashdecoding.backends import make_method
from shared_read import SharedRead
from auto_n import AutoN, CAND, Timer
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); torch.manual_seed(0); timer = Timer()
MAKE = {'main': lambda q, k, v, n: make_method('custom_split', q, k, v, n)[0], 'shared_read': lambda q, k, v, n: SharedRead(q, k, v, n).run}
SHAPES = (('qwen25', 12, 2, 128), ('llama32', 32, 8, 64), ('llama31_8b_shape', 32, 8, 128))        # the last shape was never used for tuning anything
LENS = (128, 192, 384, 768, 1024, 1536, 3072, 6144, 8192, 12288, 24576, 32768, 49152, 65536)
rows, cal = [], []
with torch.inference_mode():
    for name, Hq, Hkv, D in SHAPES:
        for B in (1, 2, 4, 8):
            sel = {}
            for kern, make in MAKE.items():
                a = AutoN(make, B, Hq, Hkv, D, blocks=B * (Hq if kern == 'main' else Hkv), timer=timer); sel[kern] = a; t = time.perf_counter()
                for S in LENS: a.pick(S)
                us_pick = (time.perf_counter() - t) / len(LENS) * 1e6
                cal.append(dict(shape=name, batch_size=B, kernel=kern, t0_us=a.th[0], block_us_per_token=a.th[1], saturated_us_per_token=a.th[2], merge_us_per_split=a.th[3], p=a.th[4], slots=a.th[5], blocks_per_split=a.th[6], rms_log_error=a.fit_error, measure_ms=a.measure_ms, fit_ms=a.fit_ms, pick_us=us_pick))
                print(f'{name} B={B} {kern}: t0 {a.th[0]:.1f} us, block {a.th[1]*1000:.2f} ns/token, saturated {a.th[2]*1000:.2f} ns/token, merge {a.th[3]:.3f} us/split, p {a.th[4]:.1f}, K {a.th[5] if a.th[5] < 1e9 else "none"}, fit error {a.fit_error*100:.1f}%, calibration {a.measure_ms:.0f} + {a.fit_ms:.0f} ms', flush=True)
            for S in LENS:
                if 2 * B * Hkv * S * D * 2 > 5.0e9: continue
                mk = lambda h, n: torch.randn(B, h, n, D, device='cuda', dtype=torch.float16); q, k, v = mk(Hq, 1), mk(Hkv, S), mk(Hkv, S)
                for kern, make in MAKE.items():
                    W = {n: make(q, k, v, n) for n in CAND if n <= S}; r = {}
                    for f in W.values(): f(); f()
                    for _ in range(5):
                        for n, f in W.items(): r.setdefault(n, []).append(timer(f, 10))
                    t = {n: st.median(x) for n, x in r.items()}; best = min(t, key=t.get); pick = sel[kern].pick(S); fx = lambda n: t[min(n, max(t))]
                    rows.append(dict(shape=name, batch_size=B, seq_len=S, kernel=kern, best_n=best, auto_n=pick, best_us=round(t[best], 2), auto_us=round(t[pick], 2), fixed16_us=round(fx(16), 2), fixed64_us=round(fx(64), 2), fixed128_us=round(fx(128), 2),
                                     **{f'us_n{n}': round(t[n], 2) if n in t else '' for n in CAND}))
                del q, k, v, W; torch.cuda.empty_cache()
def save(n, x):
    with open(f'{OUT}/{n}', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(x[0]), lineterminator='\n'); w.writeheader(); w.writerows(x)
save('auto_n.csv', rows); save('auto_n_calibration.csv', cal)
gm = lambda x: math.exp(sum(math.log(v) for v in x) / len(x))
for kern in MAKE:
    for lab, f in (('S < 4K', lambda r: r['seq_len'] < 4096), ('S >= 4K', lambda r: r['seq_len'] >= 4096), ('new shape (Llama-3.1-8B)', lambda r: r['shape'] == 'llama31_8b_shape'), ('all', lambda r: True)):
        x = [r for r in rows if r['kernel'] == kern and f(r)]
        print(f'{kern:12s} {lab:24s} ({len(x)} cases) slower than the exhaustive best N: ' + ' | '.join(f'{c} mean {100*(gm([r[k]/r["best_us"] for r in x])-1):.1f}% worst {100*(max(r[k]/r["best_us"] for r in x)-1):.0f}%' for c, k in (('auto', 'auto_us'), ('N=16', 'fixed16_us'), ('N=64', 'fixed64_us'), ('N=128', 'fixed128_us'))))
print('wrote', OUT)
