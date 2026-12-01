# 結果整理

English overview: [../README.md](../README.md)（英文圖在 [`figures_en/`](figures_en/)）

這個資料夾只整理結果，不跑量測。`make_figures.py` 讀 `experiments/` 底下已經有的結果檔，畫出下面 6 張圖，並把圖裡的數字和倍數寫成 [`figures/summary.md`](figures/summary.md)。

```
python experiments/summary/make_figures.py             # 在 repo 根目錄跑；需要 matplotlib 和中文字型（Noto Sans CJK TC 或 Microsoft JhengHei）
python experiments/summary/make_figures.py --lang en   # 英文版，輸出到 figures_en/
```

- 倍數的分母是組裡的 baseline：**HF 預設**（Hugging Face 原始的 SDPA 呼叫）。
- 藍色是共用讀取 kernel，橘色是近似 kernel，其他方法都是灰色。
- 全部在一張 RTX 5070 Ti（16 GB，WSL2）上量，FP16。做法、正確性和限制請看 [`../shared_read_kernel/README.md`](../shared_read_kernel/README.md) 和 [`../approx_kernel/README.md`](../approx_kernel/README.md)。

## 重點

| | 結果 |
|---|---|
| 整個模型，精確（共用讀取 kernel＋預先配置 KV＋CUDA Graph） | HF 的 2.1–5.6 倍（B=1，128～64K；64K 是 5.5–5.6 倍），選的字跟 HF 完全一樣 |
| 整個模型，近似 kernel（Qwen2.5-1.5B，B=1） | HF 的 4.3 倍（32K）、7.0 倍（64K） |
| attention kernel | 長 context 用到顯存頻寬的 80–90%，跟 PyTorch 內建 Flash 差不多 |
| 近似 kernel 對 FFD、S²ANTA（Llama-3.1-8B，kernel 時間） | 比 FFD 快 1.3–1.6 倍，比 S²ANTA 快 3.0–3.9 倍 |
| LongBench v2（503 題） | 近似 kernel 只有 11 題答案跟精確版不同（FFD 16–29 題，S²ANTA 31–32 題）；答對率 31.4%，跟精確版一樣 |

## 圖

### 1. Qwen2.5-1.5B 整個模型的解碼速度

![](figures/1_speed_qwen.png)

近似 kernel 是另一輪量測；同一輪的精確共用讀取 kernel 是 145／123 tok/s，跟圖裡的 143／122 對得上。

### 2. 整個模型的解碼速度和 context 長度

![](figures/2_speed_vs_length.png)

### 3. attention kernel 時間和「把 KV 讀一遍」的下限

![](figures/3_kernel_bandwidth.png)

### 4. 拆解實驗：拿掉一項做法後慢幾倍

![](figures/4_ablation.png)

### 5. 近似 kernel 跟 FFD、S²ANTA 比

![](figures/5_approx_vs_papers.png)

這張用的是描述性的那一輪（跟 S²ANTA 的比較沒有事先鎖定）。跟 FFD 的速度和 KL 另外有事先鎖定的確認，結果一樣（見 `../approx_kernel/README.md`）。

### 6. LongBench v2

![](figures/6_longbench_v2.png)
