# 共用讀取 kernel（GQA shared-read）v2

**狀態：** 原型，還沒接進 `flashdecoding/`，main 的程式完全沒改。v2 的完整掃描已跑完。

## 改了什麼

Qwen2.5 有 12 個 query head、2 個 KV head，所以 6 個 query head 共用同一份 KV（Llama-3.2 是 4 個）。
main 的 kernel 讓每個 query head 各讀一次，同一份 KV 被讀 6 次。

- **v1：** 一個 thread block 同時算共用同一份 KV 的所有 head，KV 只讀一次。
- **v2：** 同樣的想法，重寫 kernel，讓它盡量吃滿顯存頻寬：
  1. 每個 thread 一次讀 8 bytes（v1 是 2 bytes），一次送出好幾列 token，不會一直等記憶體。
  2. 每一小組 lane（一列 token 的寬度）自己做 online softmax，token 迴圈裡沒有整個 block 的同步（v1 每 32 個 token 同步 3 次）。
  3. 組內加總用 recursive halving / doubling（跟 MPI Allreduce 同一種做法），減少 shuffle 次數。
  4. merge 也改成平行：128 個 thread 一起算權重，一次送出 8 筆讀取（原本由一個 thread 依序算權重）。
- N 固定用 64：只看 kernel 時間，8K 以上最多比試過的最快 N（32、64、128）慢 3%，2K 最多慢 13%。

共用讀取的想法參考 [FlashInfer](https://arxiv.org/abs/2501.01005) 附錄 A 的 Head Group Fusion，不是我們原創。

## 可以直接吃預先配置的 KV

`proto2.shared_read_decode(q, k, v, n_split=64)` 的 K/V 可以是大塊 buffer 的切片 `buf[:, :, :S]`，不用 `.contiguous()`。
`check.py` 每一組都另外用切片輸入測過，結果逐位元相同。

## kernel 時間（µs，一層，split + merge，RTX 5070 Ti）

每次量之前都先清快取（做法跟 `--flush-l2` 一樣），因為模型裡每一層的 KV 都不同。
HF、main、v1 各取試過的 N 裡最快的，v2 固定 N=64。最右欄是用 896 GB/s 把 KV 讀一遍至少要花的時間。

| 模型 | B | 長度 | HF 預設 | main | v1 | v2 | v2 比 main | v2 比 v1 | 讀一遍 KV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5 | 1 | 8K | 75 | 68 | 47 | 19 | 3.5 倍 | 2.4 倍 | 9 |
| Qwen2.5 | 1 | 64K | 498 | 450 | 171 | 94 | 4.8 倍 | 1.8 倍 | 75 |
| Qwen2.5 | 4 | 8K | 261 | 231 | 86 | 51 | 4.5 倍 | 1.7 倍 | 37 |
| Qwen2.5 | 4 | 32K | 1007 | 883 | 290 | 172 | 5.1 倍 | 1.7 倍 | 150 |
| Llama-3.2 | 1 | 8K | 95 | 151 | 57 | 30 | 5.0 倍 | 1.9 倍 | 19 |
| Llama-3.2 | 1 | 64K | 655 | 1078 | 308 | 168 | 6.4 倍 | 1.8 倍 | 150 |
| Llama-3.2 | 4 | 8K | 400 | 544 | 153 | 92 | 5.9 倍 | 1.7 倍 | 75 |
| Llama-3.2 | 4 | 32K | 1553 | 2114 | 562 | 330 | 6.4 倍 | 1.7 倍 | 300 |

## 整個模型（tokens/s，RTX 5070 Ti）

HF、main、v1、v2 在同一輪量，用的是沒改過的 `benchmarks/bench_tensor_parallel.py`。3 篇文章 × 3 次取中位數，各取試過的 N 裡最快的。
試過的 N：B=1 main 64、128，v1 256，v2 64、128；B=4 main 64，v1 64（Qwen2.5）、32（Llama-3.2），v2 32、64。

| 模型 | B | 長度 | HF 預設 | main | v1 | v2 | v2 ÷ main | v2 ÷ v1 | 備註 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5 | 1 | 8K | 52.3 | 71.3（N=128） | 71.2（N=256） | 66.1（N=64） | 0.93 倍 | 0.93 倍 | 跟 main 範圍重疊、跟 v1 範圍重疊 |
| Qwen2.5 | 1 | 16K | 45.6 | 59.3（N=64） | 63.6（N=256） | 72.7（N=128） | 1.23 倍 | 1.14 倍 | 跟 main 範圍重疊、跟 v1 範圍重疊 |
| Qwen2.5 | 1 | 32K | 36.2 | 54.2（N=64） | 59.1（N=256） | 63.4（N=64） | 1.17 倍 | 1.07 倍 | 跟 main 範圍重疊、跟 v1 範圍重疊 |
| Qwen2.5 | 1 | 64K | 22.1 | 37.9（N=128） | 45.9（N=256） | 53.8（N=128） | 1.42 倍 | 1.17 倍 | 跟 v1 範圍重疊 |
| Llama-3.2 | 1 | 8K | 83.4 | 104.3（N=64） | 109.1（N=256） | 122.4（N=128） | 1.17 倍 | 1.12 倍 | 跟 main 範圍重疊、跟 v1 範圍重疊 |
| Llama-3.2 | 1 | 16K | 74.4 | 87.2（N=64） | 99.9（N=256） | 106.7（N=128） | 1.22 倍 | 1.07 倍 | 跟 main 範圍重疊、跟 v1 範圍重疊 |
| Llama-3.2 | 1 | 32K | 48.3 | 60.1（N=128） | 80.5（N=256） | 93.4（N=128） | 1.55 倍 | 1.16 倍 | 跟 v1 範圍重疊 |
| Llama-3.2 | 1 | 64K | 27.3 | 34.4（N=128） | 61.6（N=256） | 71.4（N=128） | 2.07 倍 | 1.16 倍 |  |
| Qwen2.5 | 4 | 8K | 142.3 | 196.0（N=64） | 217.3（N=64） | 234.4（N=64） | 1.20 倍 | 1.08 倍 | 跟 main 範圍重疊、跟 v1 範圍重疊 |
| Qwen2.5 | 4 | 16K | 86.6 | 156.0（N=64） | 194.7（N=64） | 215.5（N=64） | 1.38 倍 | 1.11 倍 | 跟 v1 範圍重疊 |
| Qwen2.5 | 4 | 32K | 47.6 | 90.6（N=64） | 145.5（N=64） | 167.7（N=32） | 1.85 倍 | 1.15 倍 |  |
| Llama-3.2 | 4 | 8K | 179.3 | 233.5（N=64） | 319.0（N=32） | 334.2（N=32） | 1.43 倍 | 1.05 倍 | 跟 v1 範圍重疊 |
| Llama-3.2 | 4 | 16K | 103.4 | 136.2（N=64） | 221.7（N=32） | 269.8（N=32） | 1.98 倍 | 1.22 倍 |  |
| Llama-3.2 | 4 | 32K | 55.6 | 76.8（N=64） | 136.0（N=32） | 170.9（N=32） | 2.23 倍 | 1.26 倍 |  |

比 8K 短的長度，v2 和 main 的範圍全部重疊，看不出差別。短 context 的時間主要不在 attention kernel。

## 圖

`figures/3–6` 用我們的 `plot_tensor_parallel.py` 格式，粉紅色是 v2。粉紅色和其他線是不同輪量的，短 context 的線會上下跳，倍數請看上面同一輪的表。

![summary](figures/1_summary.png)
![time per token](figures/2_time_per_token.png)
![qwen b1](figures/3_qwen25_B1_team_format.png)
![llama b1](figures/4_llama32_B1_team_format.png)
![qwen b4](figures/5_qwen25_B4_team_format.png)
![llama b4](figures/6_llama32_B4_team_format.png)

## 檔案

| 檔案 | 內容 |
|---|---|
| `gqa2.cu`、`bind2.cpp`、`proto2.py` | v2 |
| `gqa.cu`、`bind.cpp`、`proto.py` | v1 |
| `check.py` | 正確性測試，對照 FP64 |
| `bench_kernel.py` | 只量 kernel |
| `full_sweep.py` | 包住 `bench_tensor_parallel.py`，讓 `--splits` 可以選 v1、v2 |
| `results/` | 每次量測的 CSV |

## 怎麼跑（在 repo 根目錄）

```bash
python experiments/shared_read_kernel/check.py
python experiments/shared_read_kernel/bench_kernel.py kernel.csv

CUDA_VISIBLE_DEVICES=0 python experiments/shared_read_kernel/full_sweep.py --single-gpu --batch-sizes 1 --model qwen25 \
  --manifest <manifest 目錄>/qwen25_longbench.jsonl \
  --seq-lens 128 256 512 1024 2048 4096 8192 16384 32768 65536 \
  --samples 3 --long-samples 3 --samples-64k 3 --trials 3 \
  --splits 64 128 1256 2064 --outdir results/runs/shared_read_qwen25_b1
```

`--splits`：小於 1000 是 main 的 kernel；1000–1999 是 v1（1256 就是 N=256）；2000 以上是 v2（2064 就是 N=64）。

## 限制

- 只在 RTX 5070 Ti 測過，T4、3090 Ti、4090 還沒跑。
- 只支援 head 維度 64 和 128，Qwen3.5 還不能用。
- 64K、B=4 在 16 GB 顯存會 OOM，所以沒有量。
- 正確性：1,350 組隨機輸入對照 FP64，最大相對誤差 2.6e-4，跟 main 一樣。真實模型 B=1（2K、8K、32K、64K）和 B=4（2K、8K）各生成 64 個 token，選的字和 HF 全部一樣。
- v1 比 PyTorch 內建 Flash SDPA 的摺疊寫法慢 1.5–1.8 倍；v2 沒有重跑這個對照。
- 這裡的程式已經在 RTX 5070 Ti 重新編譯測試：`check.py` 1,350 組全過，`full_sweep.py` 短試跑正常。
