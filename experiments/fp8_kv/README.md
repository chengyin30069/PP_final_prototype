# FP8 (e4m3) KV cache for the shared-read kernel

The FP16 shared-read kernel already reads the KV cache at 80–90 % of peak bandwidth, so the remaining way to go faster is to read fewer bytes.
This folder stores K and V as FP8 e4m3: each row (one token, one KV head) keeps `d` bytes plus one FP32 scale `max|x| / 448`,
`d + 4` bytes instead of `2d` (48 % fewer for `d = 128`).

Only the load path of `../shared_read_kernel/shared_read.cu` changes: each lane loads 4 bytes (4 values) instead of 8, converts them with
the hardware instruction (`cvt.rn.f16x2.e4m3x2`, sm89+), and multiplies the dot product and the value weight by the row scale.
Thread mapping, online softmax, reduction and merge are the shared-read kernel's (its `merge` is reused).

**Centered keys.** Plain per-row FP8 breaks Qwen2.5: its `k_proj` bias keeps a few key channels near 320 for every token
(largest |K| 323–341, Llama-3.2: 36). Between 256 and 448 the e4m3 step is 32, so those channels get up to ±16 of rounding noise
that differs per token and swamps the logits. Subtracting each channel's mean `mu` over the prompt before quantizing fixes it:
`q·mu` is the same for every cached token, so softmax is unchanged (SageAttention smooths K the same way). The kernel is unchanged;
`mu` is subtracted when a row is written (`attn_fp8s` in `e2e.py`).

Tested on an RTX 4090 (RunPod, 450 W), shared-read-kernel branch at `4735ab9`, torch 2.5.1, CUDA 12.6.

## Files

| File | What |
| --- | --- |
| `fp8_kv.cu`, `fp8_bind.cpp` | the kernel; `split` takes K/V slices, `split_dyn` whole buffers with the length in GPU memory (CUDA Graph) |
| `fp8.py` | builds the extension; `quantize`, `dequantize`, `FP8Decode` |
| `check.py` | 240 cases vs. an FP64 oracle on the dequantized K/V, NaN-filled buffer tails; `split_dyn` must equal `split` bit for bit |
| `bench.py` | cold-L2 kernel time, FP16 shared-read vs. FP8, N in {32, 64, 128} |
| `e2e.py` | whole model (Qwen2.5-1.5B, Llama-3.2-1B), B = 1/4, 8K/32K/64K, 64 decode steps with CUDA Graph: fp16 / fp8 / fp8s (centered keys) vs. exact attention |
| `lb2_fp8.py` | LongBench v2 with Llama-3.1-8B, Danny's `approx_kernel/longbench_v2/lb2_bench.py` protocol, methods exact / fp16 / fp8 |
| `prefill_microbatch.patch` | optional: `RZ_PREFILL_MB=1` forces one-sequence prefill in `benchmarks/bench_tensor_parallel.py` (needed for 64K, B=4 graph runs on 24 GB) |

## Run (repo root)

```
python experiments/fp8_kv/check.py
python experiments/fp8_kv/bench.py fp8_kernel.csv
python experiments/fp8_kv/e2e.py <manifest folder> e2e.csv        # folder holds qwen25_longbench.jsonl, llama32_longbench.jsonl
python experiments/fp8_kv/lb2_fp8.py lb2 test && python experiments/fp8_kv/lb2_fp8.py lb2 all && python experiments/fp8_kv/lb2_fp8.py lb2 report
```

## Results (RTX 4090)

Kernel, FP8 ÷ FP16 shared-read (`results/kernel/`):

| | 8K | 16K | 32K | 64K |
| --- | --- | --- | --- | --- |
| Qwen2.5 B=1 | 1.21× | 1.33× | 1.50× | 1.59× |
| Qwen2.5 B=4 | 1.57× | 1.70× | 1.80× | 1.86× |
| Llama-3.2 B=1 | 1.43× | 1.58× | 1.68× | 1.78× |
| Llama-3.2 B=4 | 1.69× | 1.76× | 1.83× | 1.83× |

Whole model, 64 teacher-forced steps (`results/e2e/`). Speed = FP16 step ÷ FP8 step (centered); top-1 = steps whose top-1 token equals exact's.
FP16 shared-read: 100 % top-1, KL ≤ 2e-5.

| Model | Case | Speed | Top-1 plain / centered | KL plain / centered |
| --- | --- | --- | --- | --- |
| Qwen2.5 | 64K B=1 | 1.00× | 52 % / 100 % | 1.5 / 4.8e-3 |
| Qwen2.5 | 32K B=4 | 1.16× | 63 % / 99 % | 1.3 / 4.4e-3 |
| Qwen2.5 | 64K B=4 | 1.30× | 61 % / 97 % | 1.1 / 5.5e-3 |
| Llama-3.2 | 64K B=1 | 1.14× | 98 % / 97 % | 6.8e-3 / 4.9e-3 |
| Llama-3.2 | 32K B=4 | 1.25× | 98 % / 98 % | 2.7e-3 / 4.8e-3 |
| Llama-3.2 | 64K B=4 | 1.40× | 99 % / 98 % | 4.7e-3 / 4.7e-3 |

At 8K or B=1 the step is 0.92–1.14×: quantizing each new token adds small kernels to a step whose attention is short.

LongBench v2, Llama-3.1-8B, 503 questions (`results/longbench_v2/`): exact 31.4 %, FP16 kernel 31.4 % (1 answer differs),
FP8 31.6 % (17 differ; paired 95 % bootstrap interval of the difference −0.8 to +1.2 points). Exact matches Danny's 5070 Ti run.

Limits: free-running greedy text departs from exact after 28–64 tokens at 64K; LongBench quantizes the cache only for the answer step;
on sm75/sm86 (T4, 3090 Ti) the conversion compiles to software emulation about twice as long.
