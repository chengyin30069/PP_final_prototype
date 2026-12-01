"""Reference point: PyTorch's built-in Flash SDPA with the query heads that share one KV head folded into the query-length axis (one reshape, no custom kernel).
Kernel only, cold L2, interleaved rounds. usage: python compare_pytorch.py <output.csv>. The built-in Flash backend needs sm80 or newer, so this does not run on a T4."""
import csv, os, sys, statistics as st, torch, torch.nn.functional as F
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..')); sys.path.insert(0, H)
from torch.nn.attention import sdpa_kernel, SDPBackend
from flashdecoding.backends import make_method
from shared_read import SharedRead
OUT = sys.argv[1] if len(sys.argv) > 1 else 'pytorch_flash.csv'; rows = []; torch.manual_seed(0)
BUF = torch.zeros(64 << 20, dtype=torch.float32, device='cuda')


def us(f, reps=30):
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        BUF.amax(); a.record(); f(); b.record()
    torch.cuda.synchronize()
    return sum(a.elapsed_time(b) for a, b in ev) * 1000 / reps


with torch.inference_mode():
    for name, B, Hq, Hkv, d, Ss in (('qwen25', 1, 12, 2, 128, (2048, 8192, 16384, 32768, 65536)), ('qwen25', 4, 12, 2, 128, (2048, 8192, 16384, 32768)),
                                    ('llama32', 1, 32, 8, 64, (2048, 8192, 16384, 32768, 65536)), ('llama32', 4, 32, 8, 64, (2048, 8192, 16384, 32768))):
        for S in Ss:
            mk = lambda h, s: torch.randn(B, h, s, d, device='cuda', dtype=torch.float16)
            q, k, v = mk(Hq, 1), mk(Hkv, S), mk(Hkv, S); g = Hq // Hkv

            def folded():
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION): return F.scaled_dot_product_attention(q.reshape(B, Hkv, g, d), k, v).reshape(B, Hq, 1, d)
            W = {'main': make_method('custom_split', q, k, v, 64)[0], 'pytorch_flash_folded': folded, 'shared_read': SharedRead(q, k, v, 64).run}; r = {}
            for f in W.values():
                for _ in range(20): f()
            for _ in range(9):
                for m, f in W.items(): r.setdefault(m, []).append(us(f))
            floor = 2 * B * Hkv * S * d * 2 / 896e9 * 1e6
            for m, x in r.items(): rows.append(dict(model=name, batch_size=B, seq_len=S, method=m, us_median=round(st.median(x), 1), us_min=round(min(x), 1), us_max=round(max(x), 1), kv_read_once_us=round(floor, 1), rounds=len(x)))
            print(f'{name} B={B} S={S}: ' + ' '.join(f'{m} {st.median(x):.0f} [{min(x):.0f}-{max(x):.0f}]' for m, x in r.items()) + f' us | KV read once {floor:.0f} us', flush=True)
            del q, k, v, W; torch.cuda.empty_cache()
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
print('wrote', OUT)
