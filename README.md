# Flash-Decoding T4

單張 Tesla T4 的 CUDA Flash-Decoding 實驗。只支援三個固定版本的模型，測速資料只使用 LongBench v2；所有模型從頭量測，不依賴歷史 run 或合併舊 CSV。

| 入口 | 模型 | 預設 GPU | Python 環境 |
|---|---|---:|---|
| `scripts/run_qwen25_1p5b.sh` | Qwen2.5-1.5B-Instruct | 0 | `.venv` |
| `scripts/run_qwen35_2b.sh` | Qwen3.5-2B | 1 | `.venv-qwen35` |
| `scripts/run_llama32_1b.sh` | Llama-3.2-1B base | 0 | `.venv` |

在 repository 根目錄執行：

```bash
bash scripts/run_qwen25_1p5b.sh --outdir results/runs/qwen25
bash scripts/run_qwen35_2b.sh --outdir results/runs/qwen35
bash scripts/run_llama32_1b.sh --outdir results/runs/llama32
```

腳本會在環境不存在時建立環境。系統需先有 NVIDIA driver、CUDA Toolkit、C++ compiler 及 `uv`；預設 `CUDA_HOME=/usr/local/cuda-12.2`，可由環境變數覆寫。Llama checkpoint 需先取得 Hugging Face 存取權並設定憑證。Qwen3.5 使用 `requirements/qwen35.txt` 的新版 transformers，其餘使用 `uv.lock`。

預設只跑測速，**不準備品質資料、不跑 PPL／MMLU**。若需要測速後接品質評估，明確加上 `--with-quality`。品質結果在 `quality/{ppl,mmlu}/`，保留逐筆 checkpoint 與 A/B/C/D 分數。

## 唯一測速流程

1. 環境與 CUDA extension 檢查、開發測試。
2. 從固定版本 LongBench v2 選取 25 篇文章，文章本文在三個 tokenizer 下都超過 65,536 tokens。三個模型、所有長度使用同一批官方文章 ID；不補長、不拼接文件，數量不足直接失敗。
3. 最長 context 的 A/B/C/D 預檢，再擷取真實 post-RoPE QKV。
4. Split sweep：N=1、2、4、8、16、32、64、128，保留 latency、paired speedup、optimal split 圖。
5. Backend 比較：custom unsplit／split、eager FP16、強制 SDPA math／efficient；FA2 在 T4 明確記 unavailable。
6. LLM 的 A/B/C/D teacher-forced decode 與 E2E，以及配對速度和交互作用分析。

Context 長度固定為 128、256、512、1024、2048、4096、8192、16384、32768、65536。預設生成 128 tokens、5 trials；split/backend warmup=50、repeats=200。每篇文章先彙總 trial median，再按共同配對文章等權彙總，沒有 subset 分組、平衡或補充圖。

Qwen2.5 的原生位置上限是 32K；64K 測速預設明確允許 native RoPE extrapolation，並在 raw/snapshot 記錄超界政策，不修改 RoPE 或模型設定。這是速度實驗，不代表長 context 品質。可用 `--no-allow-position-extension` 關閉；超界會在預檢失敗。測速關閉數值 gate，核心 correctness 開發測試仍保留。

## 產物

每次 run 的速度圖片只寫進以下兩個目錄：

```text
results/runs/<run>/
  figures/
    backend/       # split sweep 三圖 + backend 比較
    llm/           # decode、throughput、prefill、TTFT、E2E、2×2、speedup、interaction
  raw/             # split.csv、backends.csv、llm.csv、預檢 CSV、env.json
  summary/         # 彙總、逐文章、配對集合及 interaction CSV/JSON
  manifests/       # token IDs、文章選取紀錄、QKV index
  snapshots/       # 真實 QKV
  logs/            # 階段 log 與進度 JSON
  run.json         # 設定、source/output hash、階段狀態、coverage
```

缺少量測、OOM、compiler failure 都會保留原因並讓 run 失敗；不把失敗計為零延遲。圖上的 N/A 表示沒有可用量測。

## 執行選項

三個入口共用同一組參數：

```bash
# 指定 GPU；減少文章和 trial，但仍保留完整 128～64K 矩陣
bash scripts/run_qwen35_2b.sh --gpu 0 --profile quick --outdir results/runs/qwen35_quick

# 相同程式與設定下接續既有 run；會核對來源與產物 hash
bash scripts/run_qwen25_1p5b.sh --outdir results/runs/qwen25 --resume

# 明確加跑 PPL／MMLU
bash scripts/run_llama32_1b.sh --with-quality --outdir results/runs/llama32_quality

# 自訂 split sweep 候選，必須包含 N=1
bash scripts/run_qwen25_1p5b.sh --splits 1 4 16 64 --outdir results/runs/qwen25_splits
```

`--samples`、`--trials`、`--generated-tokens`、`--n-split` 可覆寫量測設定，`--seq-lens` 可從上述矩陣選擇長度。`--profile smoke` 降低文章數、生成步數和重複次數。`--skip-tests` 可略過開發測試；`--no-progress`、`--progress-interval` 控制顯示。所有參數見 `bash scripts/run_qwen25_1p5b.sh --help`。

離線重畫只需要 CSV：

```bash
.venv/bin/python scripts/summarize_methods.py --kind split --input results/runs/qwen25/raw/split.csv --out results/runs/qwen25/summary/split.csv --overwrite
.venv/bin/python scripts/plot_split_sweep.py --input results/runs/qwen25/summary/split.csv --outdir results/runs/qwen25/figures/backend --overwrite
.venv/bin/python scripts/plot_method_interaction.py --input results/runs/qwen25/summary/backends.csv --outdir results/runs/qwen25/figures/backend --overwrite
.venv/bin/python scripts/plot_method_interaction.py --input results/runs/qwen25/summary/llm.csv --outdir results/runs/qwen25/figures/llm --overwrite
```

## 開發

```bash
uv sync --locked
uv run pytest -q
```

CUDA correctness、compile、shape 與模型數值測試仍保留；無 CUDA 時相關測試會 skip。`docs/`、`pp_final_spec.md` 為歷史實驗／設計紀錄，現行執行方式以本文件為準。歷史 `data/` 與 `results/` 不會被新流程讀取或刪除。
