# Results (generated; do not edit by hand)

Computed by `experiments/summary/make_figures.py --lang en` from the result files in the repo. RTX 5070 Ti (16 GB, WSL2), FP16.

## 1. Qwen2.5-1.5B whole-model decoding speed (tokens/s, B=1; the team baseline is HF default)

| Length | HF default | main | main + prealloc KV + Graph | Shared-read + prealloc KV + Graph | Approximate + prealloc KV + Graph | Exact ÷ HF | Approx. ÷ HF | Approx. ÷ main | Upper bound if attention took no time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | 36.9 | 51.0 | 82.8 | 143.1 | 158.6 | 3.88× | 4.30× | 3.11× | 181 |
| 64K | 21.9 | 38.3 | 55.4 | 122.2 | 152.6 | 5.57× | 6.96× | 3.99× | 182 |

The approximate kernel was measured in a separate run (`approx_kernel/qwen/results/run/`); the exact shared-read kernel gave 144.7 / 122.8 tok/s in that run, matching 143.1 / 122.2 in the table above. Approximate kernel quality: same next token 375/384 (32K) and 371/384 (64K); KL 0.009 and 0.014.

## 2. Whole-model decoding speed vs. context length (tokens/s, B=1)

| Model | Length | HF default | main | main + prealloc KV + Graph | Shared-read + prealloc KV + Graph | ÷ HF | ÷ main | ÷ main + Graph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | 128 | 71.9 | 65.1 | 170.1 | 174.3 | 2.42× | 2.68× | 1.03× |
| Qwen2.5-1.5B | 256 | 67.9 | 63.6 | 159.1 | 164.2 | 2.42× | 2.58× | 1.03× |
| Qwen2.5-1.5B | 512 | 69.5 | 66.4 | 158.3 | 162.5 | 2.34× | 2.45× | 1.03× |
| Qwen2.5-1.5B | 1K | 66.4 | 70.6 | 158.0 | 173.2 | 2.61× | 2.45× | 1.10× |
| Qwen2.5-1.5B | 2K | 66.3 | 72.2 | 159.4 | 170.4 | 2.57× | 2.36× | 1.07× |
| Qwen2.5-1.5B | 4K | 62.5 | 79.4 | 151.0 | 169.4 | 2.71× | 2.13× | 1.12× |
| Qwen2.5-1.5B | 8K | 53.1 | 78.1 | 136.0 | 166.0 | 3.13× | 2.12× | 1.22× |
| Qwen2.5-1.5B | 16K | 46.3 | 62.0 | 112.6 | 157.8 | 3.41× | 2.54× | 1.40× |
| Qwen2.5-1.5B | 32K | 36.9 | 51.0 | 82.8 | 143.1 | 3.88× | 2.81× | 1.73× |
| Qwen2.5-1.5B | 64K | 21.9 | 38.3 | 55.4 | 122.2 | 5.57× | 3.19× | 2.21× |
| Llama-3.2-1B | 128 | 102.5 | 101.4 | 237.1 | 245.5 | 2.39× | 2.42× | 1.04× |
| Llama-3.2-1B | 256 | 120.7 | 125.5 | 243.1 | 252.9 | 2.09× | 2.02× | 1.04× |
| Llama-3.2-1B | 512 | 110.6 | 110.7 | 240.4 | 252.4 | 2.28× | 2.28× | 1.05× |
| Llama-3.2-1B | 1K | 118.3 | 126.6 | 234.6 | 252.1 | 2.13× | 1.99× | 1.07× |
| Llama-3.2-1B | 2K | 110.4 | 109.1 | 211.2 | 245.4 | 2.22× | 2.25× | 1.16× |
| Llama-3.2-1B | 4K | 100.5 | 102.2 | 186.4 | 242.0 | 2.41× | 2.37× | 1.30× |
| Llama-3.2-1B | 8K | 74.9 | 93.3 | 159.8 | 233.9 | 3.12× | 2.51× | 1.46× |
| Llama-3.2-1B | 16K | 67.6 | 81.4 | 118.8 | 215.6 | 3.19× | 2.65× | 1.81× |
| Llama-3.2-1B | 32K | 48.2 | 59.7 | 78.9 | 189.4 | 3.93× | 3.17× | 2.40× |
| Llama-3.2-1B | 64K | 27.3 | 34.4 | 47.5 | 151.1 | 5.54× | 4.40× | 3.18× |

## 3. Attention kernel time (µs, one layer, N=64, L2 flushed before timing)

| Case | main | PyTorch built-in Flash | Shared-read kernel | Floor: read KV once (896 GB/s) | Shared-read speedup over main | Bandwidth reached by shared-read |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B, 64K, B=1 | 457 | 100 | 94 | 75 | 4.9× | 80% |
| Llama-3.2-1B, 64K, B=1 | 1288 | 181 | 169 | 150 | 7.6× | 89% |
| Qwen2.5-1.5B, 32K, B=4 | 902 | 175 | 173 | 150 | 5.2× | 87% |
| Llama-3.2-1B, 32K, B=4 | 2170 | 335 | 333 | 300 | 6.5× | 90% |

## 4. Ablation: slowdown when one technique is removed (64K, B=1, N=64)

| Change | Qwen2.5-1.5B | Llama-3.2-1B |
|---|---:|---:|
| 1 row of loads in flight (not 4) | 2.17× | 1.03× |
| Each head reads its own KV | 1.68× | 1.12× |
| Plain reduction (not halving/doubling) | 1.33× | 1.02× |
| 2-byte loads (not 8-byte) | 1.13× | 1.02× |
| First-version merge | 1.04× | 1.06× |
| Block-wide barriers added back | 1.01× | 1.01× |

## 5. Llama-3.1-8B: approximate kernel vs. FFD and S²ANTA (one decode step, sum over 32 attention layers)

| Length | Method | Kernel time (ms) | Approximate kernel speedup | KL (lower is better) | Same next token |
|---|---|---:|---:|---:|---:|
| 32K | Approximate kernel | 1.36 | — | 3.9e-03 | 100/104 |
| 32K | FFD δ=5 | 1.76 | 1.29× | 1.3e-01 | 88/104 |
| 32K | FFD δ=7 | 1.92 | 1.41× | 4.3e-02 | 97/104 |
| 32K | S²ANTA-flash S=2048 | 4.08 | 3.00× | 8.0e-03 | 101/104 |
| 32K | S²ANTA-prop S=128 | 4.33 | 3.17× | 6.0e-03 | 100/104 |
| 32K | PyTorch Flash (exact) | 5.54 | 4.07× | 5.5e-06 | 104/104 |
| 64K | Approximate kernel | 1.96 | — | 5.9e-03 | 102/104 |
| 64K | FFD δ=5 | 2.82 | 1.44× | 9.5e-02 | 93/104 |
| 64K | FFD δ=7 | 3.10 | 1.58× | 5.8e-02 | 99/104 |
| 64K | S²ANTA-flash S=2048 | 7.29 | 3.73× | 2.2e-02 | 99/104 |
| 64K | S²ANTA-prop S=128 | 7.59 | 3.88× | 7.9e-03 | 102/104 |
| 64K | PyTorch Flash (exact) | 10.76 | 5.50× | 4.3e-06 | 104/104 |

## 6. LongBench v2 (503 questions, Llama-3.1-8B-Instruct)

| Method | Answers different from exact | Accuracy |
|---|---:|---:|
| PyTorch Flash (exact) | — | 31.4% |
| Approximate kernel | 11 | 31.4% |
| FFD δ=7 | 16 | 31.8% |
| FFD δ=5 | 29 | 31.2% |
| S²ANTA-flash S=2048 | 31 | 31.6% |
| S²ANTA-prop S=128 | 32 | 31.0% |

The full locked verdict is in `experiments/approx_kernel/longbench_v2/results/verdict.txt`.
