"""Kernel time, cold L2 (256 MB read before every timed call), FP16 shared-read vs FP8, interleaved. Writes CSV."""
import csv, os, sys, statistics as st, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from fp8 import FP8Decode, quantize
from shared_read import SharedRead
OUT = sys.argv[1] if len(sys.argv) > 1 else 'fp8_kernel.csv'
BUF = torch.zeros(64 << 20, dtype=torch.float32, device='cuda')
props = torch.cuda.get_device_properties(0); print(props.name, props.multi_processor_count, 'SMs')


def us(f, reps=30):
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        BUF.amax(); a.record(); f(); b.record()
    torch.cuda.synchronize()
    return sum(a.elapsed_time(b) for a, b in ev) * 1000 / reps


rows = []; torch.manual_seed(0)
for name, Bs, Hq, Hkv, d in (('qwen25', (1, 4), 12, 2, 128), ('llama32', (1, 4), 32, 8, 64)):
    for B in Bs:
        for S in (8192, 16384, 32768, 65536):
            q = torch.randn(B, Hq, 1, d, device='cuda').half()
            k = torch.randn(B, Hkv, S, d, device='cuda').half(); v = torch.randn(B, Hkv, S, d, device='cuda').half()
            k8, ks = quantize(k); v8, vs = quantize(v)
            W = {}
            for n in (32, 64, 128):
                W['fp16', n] = SharedRead(q, k, v, n).run
                W['fp8', n] = FP8Decode(q, k8, v8, ks, vs, n).run
            r = {}
            with torch.inference_mode():
                for f in W.values():
                    for _ in range(20): f()
                for _ in range(9):
                    for key, f in W.items(): r.setdefault(key, []).append(us(f))
            kv16 = 2 * B * Hkv * S * d * 2; kv8 = 2 * B * Hkv * S * (d + 4)
            for (m, n), x in r.items():
                t = st.median(x); byt = kv16 if m == 'fp16' else kv8
                rows.append(dict(gpu=props.name, model=name, batch_size=B, seq_len=S, method=m, n_split=n, us_median=round(t, 1), us_min=round(min(x), 1), us_max=round(max(x), 1), kv_bytes=byt, gb_per_s=round(byt / t / 1e3, 1)))
            b16 = min(st.median(x) for (m, _), x in r.items() if m == 'fp16'); b8 = min(st.median(x) for (m, _), x in r.items() if m == 'fp8')
            print(f'{name} B={B} S={S}: FP16 {b16:.0f} us ({kv16/b16/1e3:.0f} GB/s)  FP8 {b8:.0f} us ({kv8/b8/1e3:.0f} GB/s)  speedup {b16/b8:.2f}x', flush=True)
            del q, k, v, k8, v8, W; torch.cuda.empty_cache()
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
print('wrote', OUT)
