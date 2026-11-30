"""Correctness of the FP8 kernel on the 4090.
(1) Kernel vs an FP64 oracle on the DEQUANTIZED K/V: must match as tightly as the FP16 kernel does (tests the kernel).
(2) Same output vs FP64 on the ORIGINAL FP16 K/V: the quantization error itself (tests the format).
K/V/scales are slices of larger buffers whose unused tail is NaN, so any out-of-range read poisons the output.
(3) The CUDA Graph launcher (whole buffers, length S read from GPU memory) must give bit-identical output to (1)."""
import os, sys, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from fp8 import FP8Decode, quantize, dequantize, ext, sr_ext, fv_ext
from shared_read import SharedRead


def oracle(q, k, v):
    g = q.shape[1] // k.shape[1]
    K = k.double().repeat_interleave(g, 1); V = v.double().repeat_interleave(g, 1)
    return torch.softmax(q.double() @ K.transpose(-1, -2) / q.shape[-1] ** .5, -1) @ V


worst = dict(kernel=0., quant=0., fp16=0.); bad = []; cases = 0; dyn_bad = 0
for Hq, Hkv, d in ((12, 2, 128), (32, 8, 64), (8, 2, 128), (8, 8, 128)):
    for B in (1, 4):
        for S in (1, 33, 1000, 4097, 16384):
            for pad in (0, 300):
                for N in (2, 64, 256):
                    torch.manual_seed(cases); dev = 'cuda'
                    q = torch.randn(B, Hq, 1, d, device=dev).half()
                    k = torch.randn(B, Hkv, S, d, device=dev).half(); v = torch.randn(B, Hkv, S, d, device=dev).half()
                    k[..., :4] *= 8   # a few outlier channels, as real keys have
                    k8, ks = quantize(k); v8, vs = quantize(v)
                    bk = torch.full((B, Hkv, S + pad, d), 0x7F, dtype=torch.uint8, device=dev); bv = bk.clone()   # 0x7F = e4m3 NaN
                    bks = torch.full((B, Hkv, S + pad), float('nan'), device=dev); bvs = bks.clone()
                    bk[:, :, :S] = k8; bv[:, :, :S] = v8; bks[:, :, :S] = ks; bvs[:, :, :S] = vs
                    out = FP8Decode(q, bk[:, :, :S], bv[:, :, :S], bks[:, :, :S], bvs[:, :, :S], N).run().double()
                    n = max(1, min(N, S)); m = torch.empty((B, Hq, n), device=dev); l = torch.empty_like(m); p = torch.empty((B, Hq, n, d), device=dev); o2 = torch.empty_like(q)
                    ext.split_dyn(q, bk, bv, bks, bvs, torch.tensor([S], dtype=torch.int32, device=dev), m, l, p, n); (sr_ext if n <= 1024 else fv_ext).merge(m, l, p, o2)
                    if not torch.equal(o2.double(), out): dyn_bad += 1
                    ref_deq = oracle(q, dequantize(k8, ks), dequantize(v8, vs)); ref = oracle(q, k, v)
                    fp16 = SharedRead(q, k, v, min(N, S)).run().double()
                    e1 = float((out - ref_deq).norm() / ref_deq.norm()); e2 = float((out - ref).norm() / ref.norm()); e3 = float((fp16 - ref).norm() / ref.norm())
                    worst['kernel'] = max(worst['kernel'], e1); worst['quant'] = max(worst['quant'], e2); worst['fp16'] = max(worst['fp16'], e3)
                    cases += 1
                    if not e1 < 2e-3: bad.append((Hq, Hkv, d, B, S, pad, N, round(e1, 5), round(e2, 4)))
print('dynamic-length launcher: mismatches', dyn_bad)
print('cases', cases, 'worst relative error', {k: f'{x:.2e}' for k, x in worst.items()}, 'bad', len(bad) + dyn_bad, bad[:5])
