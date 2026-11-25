# 共用讀取 kernel（shared-read）

**狀態：** 原型，還沒接進 `flashdecoding/`，main 的程式完全沒改。

**重點（RTX 5070 Ti，長 context 指 64K B=1 和 32K B=4）：**

- 只看 kernel，比 main 快 4.8–6.4 倍；整個模型的 tokens/s 是 main 的 1.4–2.2 倍。
- 加上預先配置 KV，整個模型是 main 的 1.4–4.0 倍。
- 再加上 CUDA Graph，是 main 的 3.2–5.6 倍（main 也一樣加時，2.2–4.1 倍）。
- 跟 PyTorch 內建 Flash（改寫輸入）比，長 context 差不多（快 1–7%），因為兩邊都已經碰到顯存頻寬。

## 名稱

| 名稱 | 是什麼 | 檔案 |
|---|---|---|
| main | 組裡原本的 Flash-Decoding kernel | `csrc/`、`flashdecoding/` |
| **共用讀取 kernel** | 這個資料夾的主角 | `shared_read.cu`、`shared_read_bind.cpp`、`shared_read.py` |
| 共用讀取初版 | 最早的版本，留著當對照 | `first_version.cu`、`first_version_bind.cpp`、`first_version.py` |
| 預先配置 KV | 不再每步 `torch.cat`，原地寫入 | `kv_sweep.py`、`mainstride.py` |
| CUDA Graph | 把一整步錄起來，每個字只送一次指令 | `graph_sweep.py`、`graph_check.py`、`graph_decode_bench.py` |
| PyTorch 內建 Flash（改寫輸入） | 把共用同一份 KV 的 query head 併成 query 長度，只要一行 reshape | `compare_pytorch.py` |

> 之前的 README 和圖把「共用讀取初版」叫 v1、「共用讀取 kernel」叫 v2，現在全部換成上面的名字，檔名也一起改了。`--splits` 的代碼不變。

## 做了什麼

Qwen2.5 有 12 個 query head、2 個 KV head，6 個 query head 共用同一份 KV（Llama-3.2 是 4 個）。共用讀取 kernel 用一個 thread block 同時算這一組 head，並做了這些事：

1. 每一小組 thread 同時送出 4 列 token 的讀取，不會一直等記憶體。
2. 組內加總用 recursive halving / doubling（跟 MPI Allreduce 同一種做法），減少 shuffle。
3. 每個 thread 一次讀 8 bytes。
4. token 迴圈裡沒有整個 block 的同步；合併也平行做。

共用讀取的想法參考 [FlashInfer](https://arxiv.org/abs/2501.01005) 附錄 A 的 Head Group Fusion，不是我們原創。

## 哪些做法真的有用（拆解實驗）

每次只拿掉一項，其他完全不變。數字是「拿掉後變慢幾倍」，Qwen2.5 / Llama-3.2，1.00 代表沒差。

| 拿掉的做法 | 單一 block（64K，N=1） | 實際使用（64K，B=1，N=64） | 實際使用（32K，B=4，N=64） |
|---|---:|---:|---:|
| 同時送出 4 列 token 的讀取，改成一次 1 列 | 3.46 / 2.98 | 2.17 / 1.03 | 1.38 / 1.03 |
| recursive halving / doubling 加總，改回一般加總 | 1.73 / 1.38 | 1.33 / 1.02 | 1.07 / 1.00 |
| 一次讀 8 bytes，改回 2 bytes | 1.47 / 0.89 | 1.13 / 1.02 | 1.04 / 1.00 |
| 沒有整個 block 的同步，加回初版的同步次數 | 1.20 / 1.16 | 1.01 / 1.01 | 1.00 / 1.00 |
| 平行合併，改回初版的合併 | 1.03 / 1.00 | 1.04 / 1.06 | 1.02 / 1.03 |
| 共用讀取，改成每個 head 各讀各的 | 0.85 / 0.89 | 1.68 / 1.12 | 1.32 / 1.08 |

- 最重要的是「同時送出多筆讀取」和「像 MPI 的加總」。
- 長 context 已經碰到顯存頻寬，所以在 Llama-3.2 單獨拿掉任何一項都看不太出來。
- 少做同步在實際使用時幾乎沒差（1.00–1.01 倍）。

![ablation](figures/8_ablation.png)

### 更正：main 為什麼慢

之前說 main 慢是因為「同一份 KV 被讀 6 次」。拆解後發現這不是主因：把共用讀取拿掉，只慢 8–68%（推測重複的讀取多半被 L2 快取接住）。
主因是 main 的每個 block 太慢：N=1 時是共用讀取 kernel 的 8–17 倍時間。下圖可以看到 main 隨 N 增加幾乎線性變快，直到 70 個 SM 排滿；共用讀取 kernel 則很快碰到「把 KV 讀一遍」的下限。

![scaling](figures/9_scaling.png)

## 跟 PyTorch 內建 Flash 比

只看 kernel（µs，一層，N=64），每次量之前都清 L2。最右欄是用 896 GB/s 把 KV 讀一遍至少要花的時間。

| 模型 | B | 長度 | main | PyTorch 內建 Flash（改寫輸入） | 共用讀取 kernel | PyTorch ÷ 共用讀取 | 備註 | 讀一遍 KV |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Qwen2.5 | 1 | 8K | 76 | 31 | 20 | 1.58 倍 |  | 9 |
| Qwen2.5 | 1 | 16K | 124 | 41 | 31 | 1.31 倍 |  | 19 |
| Qwen2.5 | 1 | 64K | 457 | 100 | 94 | 1.06 倍 | 範圍重疊 | 75 |
| Qwen2.5 | 4 | 8K | 230 | 55 | 51 | 1.07 倍 | 範圍重疊 | 37 |
| Qwen2.5 | 4 | 32K | 902 | 175 | 173 | 1.01 倍 | 範圍重疊 | 150 |
| Llama-3.2 | 1 | 8K | 170 | 37 | 30 | 1.21 倍 | 範圍重疊 | 19 |
| Llama-3.2 | 1 | 16K | 327 | 57 | 50 | 1.14 倍 | 範圍重疊 | 37 |
| Llama-3.2 | 1 | 64K | 1288 | 181 | 169 | 1.07 倍 | 範圍重疊 | 150 |
| Llama-3.2 | 4 | 8K | 549 | 95 | 91 | 1.04 倍 | 範圍重疊 | 75 |
| Llama-3.2 | 4 | 32K | 2170 | 335 | 333 | 1.01 倍 | 範圍重疊 | 300 |

為什麼不直接用 PyTorch：

- [課程專案頁](https://nycu-sslab.github.io/PP-f26/project/)要求不要用已經內建平行化的函式庫當設計；`pp_final_spec.md` 也要求核心自己用 CUDA C++ 寫，現成方法只當對照。
- PyTorch 內建 Flash 要 sm80 以上（[原始碼](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp#L225)），T4 是 sm75，不能用。
- 它是很好的對照組：長 context 時我們已經跟它一樣快。

## kernel 時間（µs，一層，split + merge）

HF、main、初版各取試過的 N 裡最快的，共用讀取 kernel 固定 N=64。

| 模型 | B | 長度 | HF 預設 | main | 共用讀取初版 | 共用讀取 kernel | 比 main | 讀一遍 KV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5 | 1 | 8K | 75 | 68 | 47 | 19 | 3.5 倍 | 9 |
| Qwen2.5 | 1 | 64K | 498 | 450 | 171 | 94 | 4.8 倍 | 75 |
| Qwen2.5 | 4 | 8K | 261 | 231 | 86 | 51 | 4.5 倍 | 37 |
| Qwen2.5 | 4 | 32K | 1007 | 883 | 290 | 172 | 5.1 倍 | 150 |
| Llama-3.2 | 1 | 8K | 95 | 151 | 57 | 30 | 5.0 倍 | 19 |
| Llama-3.2 | 1 | 64K | 655 | 1078 | 308 | 168 | 6.4 倍 | 150 |
| Llama-3.2 | 4 | 8K | 400 | 544 | 153 | 92 | 5.9 倍 | 75 |
| Llama-3.2 | 4 | 32K | 1553 | 2114 | 562 | 330 | 6.4 倍 | 300 |

## 整個模型（tokens/s，`torch.cat`）

同一輪量，用沒改過的 `benchmarks/bench_tensor_parallel.py`。3 篇文章 × 3 次取中位數，各取試過的 N 裡最快的。比 8K 短的長度，共用讀取 kernel 和 main 的範圍全部重疊。

| 模型 | B | 長度 | HF 預設 | main | 共用讀取初版 | 共用讀取 kernel | ÷ main | 備註 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5 | 1 | 8K | 52.3 | 71.3（N=128） | 71.2（N=256） | 66.1（N=64） | 0.93 倍 | 跟 main 範圍重疊 |
| Qwen2.5 | 1 | 16K | 45.6 | 59.3（N=64） | 63.6（N=256） | 72.7（N=128） | 1.23 倍 | 跟 main 範圍重疊 |
| Qwen2.5 | 1 | 32K | 36.2 | 54.2（N=64） | 59.1（N=256） | 63.4（N=64） | 1.17 倍 | 跟 main 範圍重疊 |
| Qwen2.5 | 1 | 64K | 22.1 | 37.9（N=128） | 45.9（N=256） | 53.8（N=128） | 1.42 倍 |  |
| Llama-3.2 | 1 | 8K | 83.4 | 104.3（N=64） | 109.1（N=256） | 122.4（N=128） | 1.17 倍 | 跟 main 範圍重疊 |
| Llama-3.2 | 1 | 16K | 74.4 | 87.2（N=64） | 99.9（N=256） | 106.7（N=128） | 1.22 倍 | 跟 main 範圍重疊 |
| Llama-3.2 | 1 | 32K | 48.3 | 60.1（N=128） | 80.5（N=256） | 93.4（N=128） | 1.55 倍 |  |
| Llama-3.2 | 1 | 64K | 27.3 | 34.4（N=128） | 61.6（N=256） | 71.4（N=128） | 2.07 倍 |  |
| Qwen2.5 | 4 | 8K | 142.3 | 196.0（N=64） | 217.3（N=64） | 234.4（N=64） | 1.20 倍 | 跟 main 範圍重疊 |
| Qwen2.5 | 4 | 16K | 86.6 | 156.0（N=64） | 194.7（N=64） | 215.5（N=64） | 1.38 倍 |  |
| Qwen2.5 | 4 | 32K | 47.6 | 90.6（N=64） | 145.5（N=64） | 167.7（N=32） | 1.85 倍 |  |
| Llama-3.2 | 4 | 8K | 179.3 | 233.5（N=64） | 319.0（N=32） | 334.2（N=32） | 1.43 倍 |  |
| Llama-3.2 | 4 | 16K | 103.4 | 136.2（N=64） | 221.7（N=32） | 269.8（N=32） | 1.98 倍 |  |
| Llama-3.2 | 4 | 32K | 55.6 | 76.8（N=64） | 136.0（N=32） | 170.9（N=32） | 2.23 倍 |  |

![summary](figures/1_summary.png)
![time per token](figures/2_time_per_token.png)

## 預先配置 KV（不再每步 `torch.cat`）

目前每產生一個字，`torch.cat` 都會把整條 KV 重抄一次。預先配置是先留好空位（多 320 個 token），每步只寫新的一個 token。
第一步會把 prefill 的 KV 抄進大 buffer 一次，這個時間算在內；prefill 的 KV 本身不會被改。
同一輪量，3 篇文章 × 3 次取中位數（tokens/s）。main 取 N=64、128 較快的（B=4 只測 64），共用讀取 kernel 固定 N=64。「÷ main 預先配置」是 kernel 自己的差距。

| 模型 | B | 長度 | HF cat | HF 預先配置 | main cat | main 預先配置 | 共用讀取 cat | 共用讀取＋預先配置 | ÷ main cat | ÷ main 預先配置 | 備註（範圍） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5 | 1 | 8K | 51.1 | 55.6 | 66.1 | 65.8 | 67.6 | 71.6 | 1.08 倍 | 1.09 倍 | 跟 main cat 重疊、跟 main 預先配置重疊、跟共用讀取 cat 重疊 |
| Qwen2.5 | 1 | 16K | 45.2 | 45.4 | 59.1 | 55.1 | 61.6 | 63.5 | 1.07 倍 | 1.15 倍 | 跟 main cat 重疊、跟 main 預先配置重疊、跟共用讀取 cat 重疊 |
| Qwen2.5 | 1 | 32K | 36.3 | 37.6 | 48.4 | 51.0 | 55.5 | 63.1 | 1.31 倍 | 1.24 倍 | 跟 main cat 重疊、跟 main 預先配置重疊、跟共用讀取 cat 重疊 |
| Qwen2.5 | 1 | 64K | 21.7 | 23.4 | 37.4 | 43.8 | 47.7 | 50.9 | 1.36 倍 | 1.16 倍 | 跟共用讀取 cat 重疊 |
| Llama-3.2 | 1 | 8K | 82.4 | 82.4 | 95.1 | 87.9 | 105.7 | 103.7 | 1.09 倍 | 1.18 倍 | 跟 main cat 重疊、跟 main 預先配置重疊、跟共用讀取 cat 重疊 |
| Llama-3.2 | 1 | 16K | 68.6 | 71.0 | 83.3 | 79.8 | 90.8 | 100.3 | 1.20 倍 | 1.26 倍 | 跟 main cat 重疊、跟共用讀取 cat 重疊 |
| Llama-3.2 | 1 | 32K | 47.3 | 52.5 | 59.6 | 64.7 | 79.1 | 98.6 | 1.66 倍 | 1.52 倍 | 跟共用讀取 cat 重疊 |
| Llama-3.2 | 1 | 64K | 27.4 | 31.6 | 34.4 | 42.5 | 70.7 | 89.0 | 2.59 倍 | 2.09 倍 |  |
| Qwen2.5 | 4 | 8K | 141.6 | 146.6 | 191.8 | 182.1 | 205.4 | 220.8 | 1.15 倍 | 1.21 倍 | 跟 main cat 重疊、跟 main 預先配置重疊、跟共用讀取 cat 重疊 |
| Qwen2.5 | 4 | 16K | 86.0 | 92.5 | 155.9 | 172.8 | 177.4 | 221.1 | 1.42 倍 | 1.28 倍 | 跟共用讀取 cat 重疊 |
| Qwen2.5 | 4 | 32K | 46.9 | 52.4 | 90.2 | 112.4 | 160.3 | 193.1 | 2.14 倍 | 1.72 倍 |  |
| Llama-3.2 | 4 | 8K | 176.2 | 198.0 | 226.4 | 252.3 | 296.1 | 358.7 | 1.58 倍 | 1.42 倍 | 跟共用讀取 cat 重疊 |
| Llama-3.2 | 4 | 16K | 103.4 | 119.8 | 135.5 | 166.7 | 267.5 | 343.1 | 2.53 倍 | 2.06 倍 |  |
| Llama-3.2 | 4 | 32K | 55.5 | 65.7 | 76.7 | 98.4 | 169.2 | 309.3 | 4.03 倍 | 3.14 倍 |  |

![prealloc kv](figures/7_prealloc_kv.png)

**採用前要先討論：** `flashdecoding/llm.py` 寫明不用 static cache，`quality.py` 的 `fork_cache` 也假設 KV 不會被原地改。真要用的話，HF 基準也要一起換成預先配置，比較才公平。

## CUDA Graph（把一整步錄起來重播）

預先配置 KV 之後，時間主要花在 CPU 一個一個送指令（GPU 在等）。CUDA Graph 把「產生一個字」的整步（embedding、所有層、lm_head）錄一次，之後每個字只送一次。
錄好的圖裡不能寫死長度，所以 kernel 改成從 GPU 記憶體讀目前長度 S，KV 變長不用重錄，也不用補空白。PyTorch 內建 Flash 的長度是參數，會寫死在圖裡。

錄製在 benchmark 不計時的暖身階段做；把 prefill 的 KV 抄進固定 buffer 的時間算在內。main 也做了一樣的改法（只改讀 S 的方式）來比；HF 沒有做 Graph。

**還沒比的對手：** transformers 內建的 StaticCache（以及它搭配 `torch.compile`，內部也會用 CUDA Graph）還在量，所以先不要拿這裡的倍數說「贏 HF 的最佳設定」。
另外這台是 WSL2，送指令可能比原生 Linux 慢，CUDA Graph 在其他機器上的效果要另外測。

| 模型 | B | 長度 | HF cat | main cat | main 預先配置 | main＋預先配置＋Graph | 共用讀取＋預先配置 | 共用讀取＋預先配置＋Graph | ÷ main cat | ÷ main＋Graph | ÷ 沒有 Graph | 備註（範圍） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5 | 1 | 8K | 53.1 | 78.1 | 65.4 | 136.0（N=64） | 67.5 | 166.0 | 2.12 倍 | 1.22 倍 | 2.46 倍 |  |
| Qwen2.5 | 1 | 16K | 46.3 | 62.0 | 56.7 | 112.6（N=64） | 71.7 | 157.8 | 2.54 倍 | 1.40 倍 | 2.20 倍 |  |
| Qwen2.5 | 1 | 32K | 36.9 | 51.0 | 56.4 | 82.8（N=128） | 65.2 | 143.1 | 2.81 倍 | 1.73 倍 | 2.20 倍 |  |
| Qwen2.5 | 1 | 64K | 21.9 | 38.3 | 44.3 | 55.4（N=64） | 60.6 | 122.2 | 3.19 倍 | 2.21 倍 | 2.02 倍 |  |
| Llama-3.2 | 1 | 8K | 74.9 | 93.3 | 94.4 | 159.8（N=128） | 107.8 | 233.9 | 2.51 倍 | 1.46 倍 | 2.17 倍 |  |
| Llama-3.2 | 1 | 16K | 67.6 | 81.4 | 79.5 | 118.8（N=128） | 98.0 | 215.6 | 2.65 倍 | 1.81 倍 | 2.20 倍 |  |
| Llama-3.2 | 1 | 32K | 48.2 | 59.7 | 66.0 | 78.9（N=128） | 104.9 | 189.4 | 3.17 倍 | 2.40 倍 | 1.81 倍 |  |
| Llama-3.2 | 1 | 64K | 27.3 | 34.4 | 42.5 | 47.5（N=128） | 90.1 | 151.1 | 4.40 倍 | 3.18 倍 | 1.68 倍 |  |
| Qwen2.5 | 4 | 8K | 140.8 | 206.9 | 197.1 | 320.7（N=64） | 254.0 | 541.9 | 2.62 倍 | 1.69 倍 | 2.13 倍 |  |
| Qwen2.5 | 4 | 16K | 86.3 | 154.5 | 171.8 | 217.1（N=64） | 227.1 | 473.6 | 3.07 倍 | 2.18 倍 | 2.09 倍 |  |
| Llama-3.2 | 4 | 8K | 172.1 | 229.0 | 250.8 | 297.5（N=64） | 339.4 | 716.9 | 3.13 倍 | 2.41 倍 | 2.11 倍 |  |
| Llama-3.2 | 4 | 16K | 102.0 | 135.2 | 166.5 | 186.9（N=64） | 352.0 | 581.4 | 4.30 倍 | 3.11 倍 | 1.65 倍 |  |
| Qwen2.5 | 4 | 32K* | 46.9 | 90.2 | 112.3 | 129.0（N=64） | 226.8 | 365.4 | 4.05 倍 | 2.83 倍 | 1.61 倍 |  |
| Llama-3.2 | 4 | 32K* | 55.5 | 76.7 | 98.8 | 106.2（N=64） | 321.7 | 433.0 | 5.64 倍 | 4.08 倍 | 1.35 倍 |  |

3 篇文章 × 3 次取中位數（tokens/s）。main 取 N=64、128 較快的（B=4 只測 64），共用讀取 kernel 固定 N=64。
\* B=4 32K：固定 buffer 加上 benchmark 的 prefill 會超過 16 GB，所以用 `graph_decode_bench.py`（計時方式相同，prefill 直接寫進固定 buffer）量 5 次；HF cat 和 main cat 取自先前的完整掃描。

- 長 context（64K B=1、32K B=4）是 main 的 3.2–5.6 倍；main 也加上預先配置和 Graph 時，還是 2.2–4.1 倍，這部分是 kernel 自己的差距。
- 用了 Graph，每次量測的範圍（最大減最小）中位數從 29% 縮到 4.2%。
- 正確性：`graph_check.py` 兩個模型、B=1（2K、32K、64K）和 B=4（2K、8K），選的字和 HF 全部一樣，重播第二次也一樣。

![cuda graph](figures/10_cuda_graph.png)
![cuda graph lengths](figures/11_cuda_graph_lengths.png)

## 組裡格式的圖

`figures/3–6` 用我們的 `plot_tensor_parallel.py` 格式，粉紅色是共用讀取 kernel。粉紅色和其他線是不同輪量的，倍數請看上面同一輪的表。

![qwen b1](figures/3_qwen25_B1_team_format.png)
![llama b1](figures/4_llama32_B1_team_format.png)
![qwen b4](figures/5_qwen25_B4_team_format.png)
![llama b4](figures/6_llama32_B4_team_format.png)

## 怎麼跑（在 repo 根目錄）

```bash
python experiments/shared_read_kernel/check.py                          # 正確性，對照 FP64
python experiments/shared_read_kernel/llm_check.py <manifest 目錄>      # 真實模型選的字要和 HF 一樣
python experiments/shared_read_kernel/bench_kernel.py kernel.csv        # 只量 kernel
python experiments/shared_read_kernel/compare_pytorch.py pytorch.csv    # 對照 PyTorch 內建 Flash（T4 不能跑）
python experiments/shared_read_kernel/ablation.py ablation_results      # 拆解實驗和擴展性
python experiments/shared_read_kernel/graph_check.py <manifest 目錄>    # CUDA Graph 選的字要和 HF 一樣

CUDA_VISIBLE_DEVICES=0 python experiments/shared_read_kernel/full_sweep.py --single-gpu --batch-sizes 1 --model qwen25 \
  --manifest <manifest 目錄>/qwen25_longbench.jsonl \
  --seq-lens 128 256 512 1024 2048 4096 8192 16384 32768 65536 \
  --samples 3 --long-samples 3 --samples-64k 3 --trials 3 \
  --splits 64 128 1256 2064 --outdir results/runs/shared_read_qwen25_b1
```

`--splits`：小於 1000 是 main；1000–1999 是共用讀取初版（1256 就是 N=256）；2000 以上是共用讀取 kernel（2064 就是 N=64）。
`kv_sweep.py` 用法相同，另外多了：4000 以上是共用讀取＋預先配置（4064）；5001 是 HF＋預先配置；6000 以上是 main＋預先配置（6064）。
`graph_sweep.py` 用法也相同，再多：7000 以上是共用讀取＋預先配置＋Graph（7064）；8000 以上是 main＋預先配置＋Graph（8064）。

在程式裡直接用：`from shared_read import shared_read_decode`，K/V 可以是大塊 buffer 的切片 `buf[:, :, :S]`，不用 `.contiguous()`。

## 限制

- 只在 RTX 5070 Ti 測過，T4、3090 Ti、4090 還沒跑。
- 只支援 head 維度 64 和 128，Qwen3.5 還不能用。
- 64K、B=4 在 16 GB 顯存會 OOM，所以沒有量。
- 正確性：`check.py` 1,350 組隨機輸入對照 FP64，最大相對誤差 2.6e-4，跟 main 一樣；每組另外用切片輸入測過，結果逐位元相同。`llm_check.py` 兩個模型、B=1（2K 生成 400 個 token；32K、64K 各 64 個）和 B=4（2K、8K 各 64 個），所有寫法選的字都和 HF 一樣。
- 改名後從零重新編譯測試：`check.py`、`kv_sweep.py` 短試跑、`llm_check.py` 兩次完整跑都正常。另有一次 `llm_check.py` 在沒改過的 HF 步驟出現 `CUDA error: unknown error`，之後重跑沒有再發生，原因不明。
- B=1 的 tokens/s 範圍很寬：CPU 送指令的時間佔比大，量的時候電腦也有人在用。
