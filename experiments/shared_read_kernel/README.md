# 共用讀取 kernel（GQA shared-read）

**狀態：** 原型，還沒接進 `flashdecoding/`，main 的程式完全沒改。B=1、B=4 都已跑完。

## 改了什麼

Qwen2.5 有 12 個 query head、2 個 KV head，所以 6 個 query head 共用同一份 KV（Llama-3.2 是 4 個）。
main 的 kernel 讓每個 query head 各讀一次，同一份 KV 被讀 6 次。
這個 kernel 讓一個 thread block 同時算這 6 個 head，KV 只讀一次。切 N 段再 merge 的做法沒有變，merge 直接用 `csrc/attention_merge.cu`。

做法參考 [FlashInfer](https://arxiv.org/abs/2501.01005) 附錄 A 的 Head Group Fusion，想法不是我們原創。

## 結果（tokens/s，RTX 5070 Ti）

HF、main、新 kernel 在同一輪量，用的是沒改過的 `benchmarks/bench_tensor_parallel.py`。3 篇文章 × 3 次取中位數，各取試過的 N 裡最快的。試過的 N：B=1 main 64、128，新 kernel 64、256；B=4 main 64，新 kernel 32、64。

| 模型 | B | 長度 | HF 預設 | main 的 kernel | 新 kernel | 新 ÷ main | 備註 |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5 | 1 | 8K | 57.4 | 74.1（N=128） | 77.2（N=256） | 1.04 倍 | 範圍重疊，不能算有差 |
| Qwen2.5 | 1 | 16K | 47.1 | 59.9（N=128） | 76.0（N=256） | 1.27 倍 | 範圍重疊，不能算有差 |
| Qwen2.5 | 1 | 32K | 39.1 | 55.0（N=128） | 64.4（N=256） | 1.17 倍 | 範圍重疊，不能算有差 |
| Qwen2.5 | 1 | 64K | 23.1 | 40.0（N=128） | 49.1（N=256） | 1.23 倍 |  |
| Llama-3.2 | 1 | 8K | 88.9 | 111.1（N=64） | 113.6（N=64） | 1.02 倍 | 範圍重疊，不能算有差 |
| Llama-3.2 | 1 | 16K | 79.0 | 92.4（N=128） | 100.9（N=64） | 1.09 倍 | 範圍重疊，不能算有差 |
| Llama-3.2 | 1 | 32K | 51.0 | 63.5（N=128） | 86.4（N=64） | 1.36 倍 |  |
| Llama-3.2 | 1 | 64K | 28.8 | 36.4（N=128） | 65.0（N=256） | 1.79 倍 |  |
| Qwen2.5 | 4 | 8K | 148.5 | 212.5（N=64） | 236.6（N=64） | 1.11 倍 | 範圍重疊，不能算有差 |
| Qwen2.5 | 4 | 16K | 90.8 | 163.7（N=64） | 189.1（N=64） | 1.15 倍 |  |
| Qwen2.5 | 4 | 32K | 50.1 | 95.3（N=64） | 152.5（N=64） | 1.60 倍 |  |
| Llama-3.2 | 4 | 8K | 188.4 | 243.4（N=64） | 332.8（N=32） | 1.37 倍 |  |
| Llama-3.2 | 4 | 16K | 108.8 | 143.0（N=64） | 249.8（N=64） | 1.75 倍 |  |
| Llama-3.2 | 4 | 32K | 58.4 | 80.9（N=64） | 155.1（N=64） | 1.92 倍 |  |

比 8K 短的長度，B=1 和 B=4 的範圍全部重疊，看不出差別（數字在 `results/`）。其中 Llama B=1 的 512、1K 新 kernel 中位數低 17–18%，範圍也重疊，應該是 CPU 端的波動，還沒確認。

## 圖

`figures/3–6` 用我們的 `plot_tensor_parallel.py` 格式，粉紅色是新 kernel。粉紅色和其他線是不同輪量的，短 context 的線會上下跳，倍數請看上面同一輪的表。

`figures/2` 只用來看各段比例：它是另一支程式量的（當時還沒加輸入檢查），總時間比正式跑分長 5–20%（例如 Qwen2.5 main 圖上 29.9 ms，跑分是 25.4 ms），所以「GPU 沒在算」可能高估。

![summary](figures/1_summary.png)
![time per token](figures/2_time_per_token.png)
![qwen b1](figures/3_qwen25_B1_team_format.png)
![llama b1](figures/4_llama32_B1_team_format.png)
![qwen b4](figures/5_qwen25_B4_team_format.png)
![llama b4](figures/6_llama32_B4_team_format.png)

## 檔案

| 檔案 | 內容 |
|---|---|
| `gqa.cu` | 新 kernel |
| `bind.cpp`、`proto.py` | 編譯與 Python 介面 |
| `check.py` | 正確性測試，對照 FP64 |
| `full_sweep.py` | 包住 `bench_tensor_parallel.py`，讓 `--splits` 可以選新 kernel |
| `results/` | 每次量測的 CSV |

## 怎麼跑（在 repo 根目錄）

```bash
python experiments/shared_read_kernel/check.py

CUDA_VISIBLE_DEVICES=0 python experiments/shared_read_kernel/full_sweep.py --single-gpu --batch-sizes 1 --model qwen25 \
  --manifest <manifest 目錄>/qwen25_longbench.jsonl \
  --seq-lens 128 256 512 1024 2048 4096 8192 16384 32768 65536 \
  --samples 3 --long-samples 3 --samples-64k 3 --trials 3 \
  --splits 64 128 1064 1256 --outdir results/runs/shared_read_qwen25_b1
```

`--splits` 小於 1000 是 main 的 kernel；1000 以上是新 kernel，N 等於數字減 1000（1256 就是 N=256）。

## 限制

- 只在 RTX 5070 Ti 測過，T4、3090 Ti、4090 還沒跑。
- 只支援 head 維度 64 和 128，Qwen3.5 還不能用。
- 64K、B=4 在 16 GB 顯存會 OOM，所以沒有量。
- 正確性：1,350 組隨機輸入對照 FP64，最大相對誤差 2.6e-4。真實模型 2K、8K、32K 各生成 64 個 token，選的字和 HF 全部一樣。
- PyTorch 內建的 Flash SDPA 如果把共用 head 摺在一起算，kernel 比這個快 1.5–1.8 倍（T4 不能用）。
- 這裡的程式已經在 RTX 5070 Ti 重新編譯測試：`check.py` 1,350 組全過，`full_sweep.py` 短試跑正常。
