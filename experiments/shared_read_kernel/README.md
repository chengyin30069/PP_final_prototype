# 共用讀取 kernel（GQA shared-read）v2

**狀態：** 原型，還沒接進 `flashdecoding/`，main 的程式完全沒改。v2 的完整掃描、預先配置 KV 的完整掃描都已跑完。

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

## 預先配置 KV（不再每步 `torch.cat`）

目前每產生一個字，`torch.cat` 都會把整條 KV 重抄一次。預先配置是先留好空位（多 320 個 token），每步只寫新的一個 token。
第一步會把 prefill 的 KV 抄進大 buffer 一次，這個時間算在內；prefill 的 KV 本身不會被改。

下表同一輪量，3 篇文章 × 3 次取中位數（tokens/s，RTX 5070 Ti）。main 取 N=64、128 較快的（B=4 只測 64），v2 固定 N=64。
HF、main、v2 都各量「cat」和「預先配置」，所以「÷ main 預先配置」那欄是 kernel 自己的差距。

| 模型 | B | 長度 | HF cat | HF 預先配置 | main cat | main 預先配置 | v2 cat | v2 預先配置 | ÷ main cat | ÷ main 預先配置 | ÷ v2 cat | 備註 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5 | 1 | 8K | 51.1 | 55.6 | 66.1 | 65.8 | 67.6 | 71.6 | 1.08 倍 | 1.09 倍 | 1.06 倍 | 跟 main cat 範圍重疊、跟 main 預先配置範圍重疊、跟 v2 cat 範圍重疊 |
| Qwen2.5 | 1 | 16K | 45.2 | 45.4 | 59.1 | 55.1 | 61.6 | 63.5 | 1.07 倍 | 1.15 倍 | 1.03 倍 | 跟 main cat 範圍重疊、跟 main 預先配置範圍重疊、跟 v2 cat 範圍重疊 |
| Qwen2.5 | 1 | 32K | 36.3 | 37.6 | 48.4 | 51.0 | 55.5 | 63.1 | 1.31 倍 | 1.24 倍 | 1.14 倍 | 跟 main cat 範圍重疊、跟 main 預先配置範圍重疊、跟 v2 cat 範圍重疊 |
| Qwen2.5 | 1 | 64K | 21.7 | 23.4 | 37.4 | 43.8 | 47.7 | 50.9 | 1.36 倍 | 1.16 倍 | 1.07 倍 | 跟 v2 cat 範圍重疊 |
| Llama-3.2 | 1 | 8K | 82.4 | 82.4 | 95.1 | 87.9 | 105.7 | 103.7 | 1.09 倍 | 1.18 倍 | 0.98 倍 | 跟 main cat 範圍重疊、跟 main 預先配置範圍重疊、跟 v2 cat 範圍重疊 |
| Llama-3.2 | 1 | 16K | 68.6 | 71.0 | 83.3 | 79.8 | 90.8 | 100.3 | 1.20 倍 | 1.26 倍 | 1.11 倍 | 跟 main cat 範圍重疊、跟 v2 cat 範圍重疊 |
| Llama-3.2 | 1 | 32K | 47.3 | 52.5 | 59.6 | 64.7 | 79.1 | 98.6 | 1.66 倍 | 1.52 倍 | 1.25 倍 | 跟 v2 cat 範圍重疊 |
| Llama-3.2 | 1 | 64K | 27.4 | 31.6 | 34.4 | 42.5 | 70.7 | 89.0 | 2.59 倍 | 2.09 倍 | 1.26 倍 |  |
| Qwen2.5 | 4 | 8K | 141.6 | 146.6 | 191.8 | 182.1 | 205.4 | 220.8 | 1.15 倍 | 1.21 倍 | 1.07 倍 | 跟 main cat 範圍重疊、跟 main 預先配置範圍重疊、跟 v2 cat 範圍重疊 |
| Qwen2.5 | 4 | 16K | 86.0 | 92.5 | 155.9 | 172.8 | 177.4 | 221.1 | 1.42 倍 | 1.28 倍 | 1.25 倍 | 跟 v2 cat 範圍重疊 |
| Qwen2.5 | 4 | 32K | 46.9 | 52.4 | 90.2 | 112.4 | 160.3 | 193.1 | 2.14 倍 | 1.72 倍 | 1.20 倍 |  |
| Llama-3.2 | 4 | 8K | 176.2 | 198.0 | 226.4 | 252.3 | 296.1 | 358.7 | 1.58 倍 | 1.42 倍 | 1.21 倍 | 跟 v2 cat 範圍重疊 |
| Llama-3.2 | 4 | 16K | 103.4 | 119.8 | 135.5 | 166.7 | 267.5 | 343.1 | 2.53 倍 | 2.06 倍 | 1.28 倍 |  |
| Llama-3.2 | 4 | 32K | 55.5 | 65.7 | 76.7 | 98.4 | 169.2 | 309.3 | 4.03 倍 | 3.14 倍 | 1.83 倍 |  |

![prealloc kv](figures/7_prealloc_kv.png)

**採用前要先討論：** `flashdecoding/llm.py` 寫明不用 static cache，`quality.py` 的 `fork_cache` 也假設 KV 不會被原地改。真要用的話，HF 基準也要一起換成預先配置，比較才公平。
試過另一種「分段 KV」（前段不動，只 cat 短尾巴），短測 10 組沒有一組明顯比預先配置快，所以沒有放進來。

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
| `kv_sweep.py`、`mainstride.py` | 預先配置 KV 的量測；`mainstride.py` 是 main 的 kernel，只把「S」換成 buffer 的長度 |
| `llm_check.py` | 真實模型：每種 KV 寫法選的字要和 HF 一樣 |
| `results/` | 每次量測的 CSV（`kv_*` 是預先配置 KV） |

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
`kv_sweep.py` 用法相同，另外多了：4000 以上是 v2＋預先配置（4064）；5001 是 HF＋預先配置；6000 以上是 main＋預先配置（6064）。

## 限制

- 只在 RTX 5070 Ti 測過，T4、3090 Ti、4090 還沒跑。
- 只支援 head 維度 64 和 128，Qwen3.5 還不能用。
- 64K、B=4 在 16 GB 顯存會 OOM，所以沒有量。
- 正確性：1,350 組隨機輸入對照 FP64，最大相對誤差 2.6e-4，跟 main 一樣。真實模型 B=1（2K、8K、32K、64K）和 B=4（2K、8K）各生成 64 個 token，選的字和 HF 全部一樣。
- v1 比 PyTorch 內建 Flash SDPA 的摺疊寫法慢 1.5–1.8 倍；v2 沒有重跑這個對照。
- 預先配置 KV 的正確性：`llm_check.py` 兩個模型、B=1（2K 生成 400 個 token，會用完 320 個空位、重新長大一次；32K、64K 各 64 個）和 B=4（2K、8K 各 64 個），v2 cat、v2 預先配置、HF 預先配置、main 預先配置選的字都和 HF 全部一樣；HF 預先配置的 logits 逐位元相同。
- B=1 的 tokens/s 範圍很寬：CPU 送指令的時間佔比大，量的時候電腦也有人在用。看備註欄有沒有「範圍重疊」。
- 這裡的程式已經在 RTX 5070 Ti 清掉快取重新編譯測試：`check.py` 1,350 組全過，`full_sweep.py`、`kv_sweep.py` 短試跑正常；`results/kv_*` 就是用這裡的 `kv_sweep.py` 量的。
