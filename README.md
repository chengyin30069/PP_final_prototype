# Flash-Decoding：RTX 3090 Ti / T4

支援單張 RTX 3090 Ti 或 Tesla T4 的 CUDA Flash-Decoding 實驗。只支援三個固定版本的模型，測速資料只使用 LongBench v2；所有模型從頭量測，不依賴歷史 run 或合併舊 CSV。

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

腳本會在環境不存在時建立環境。系統需先有 NVIDIA driver、CUDA Toolkit、C++ compiler 及 `uv`；未設定 `CUDA_HOME` 時，優先選用與 PyTorch cu121 相符的 `/usr/local/cuda-12.1`，其次從 `nvcc` 路徑偵測，最後使用 `/usr/local/cuda`；可由環境變數覆寫。CUDA extension 依目前選取 GPU 的 compute capability 編譯（3090 Ti 為 `8.6`，T4 為 `7.5`），也可透過 `TORCH_CUDA_ARCH_LIST` 明確指定。Llama checkpoint 需先取得 Hugging Face 存取權並設定憑證。Qwen3.5 使用 `requirements/qwen35.txt` 的新版 transformers，其餘使用 `uv.lock`。

預設只跑測速，**不準備品質資料、不跑 PPL／MMLU**。若需要測速後接品質評估，明確加上 `--with-quality`。品質結果在 `quality/{ppl,mmlu}/`，保留逐筆 checkpoint 與 A/B/C/D 分數。

在 RTX 3090 Ti 上可先驗證短 context：

```bash
bash scripts/run_qwen35_2b.sh --gpu 0 --profile smoke --seq-lens 128 512 --outdir results/runs/3090ti_smoke
```

正式量測可移除 `--profile smoke --seq-lens 128 512`，使用完整 128～64K 矩陣。長 context 仍會執行顯存預檢，實際可用長度取決於模型與當下剩餘顯存。

## 唯一測速流程

1. 環境與 CUDA extension 檢查、開發測試。
2. 從固定版本 LongBench v2 挑選文章，本文在三個 tokenizer 下都超過 65,536 tokens。完整模式下，128～8K 每個長度最多跑 25 篇，16K 和 32K 各 3 篇，64K 跑 1 篇。同長度的三個模型與各測法共用同一批官方文章 ID，長文本使用同一排序的前幾篇。
3. 最長 context 的 A/B/C/D 預檢，再擷取真實 post-RoPE QKV。
4. Split sweep：N=1、2、4、8、16、32、64，保留 latency、paired speedup、optimal split 圖。
5. Backend 比較：custom unsplit／split、eager FP16、強制 SDPA math／efficient；官方 FA2 baseline 尚未配置，記為 unavailable；T4 額外註明架構不支援。
6. LLM 的 A/B/C/D teacher-forced decode 與 E2E，以及配對速度和交互作用分析。

Context 長度固定為 128、256、512、1024、2048、4096、8192、16384、32768、65536。預設生成 128 tokens、5 trials；split/backend warmup=50、repeats=200。單卡 backend 比較與 LLM A/B/C/D 中的 Split-KV 預設使用 N=64。每篇文章先彙總 trial median，再按共同配對文章等權彙總，沒有 subset 分組、平衡或補充圖。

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

`--samples`、`--trials`、`--generated-tokens`、`--n-split` 可覆寫量測設定，`--long-samples` 和 `--samples-64k` 可分別調整 16K／32K 和 64K 的篇數上限。`--seq-lens` 可從上述矩陣選擇長度。`--profile smoke` 降低文章數、生成步數和重複次數。`--skip-tests` 可略過開發測試；`--no-progress`、`--progress-interval` 控制顯示。所有參數見 `bash scripts/run_qwen25_1p5b.sh --help`。

離線重畫只需要 CSV：

```bash
.venv/bin/python scripts/summarize_methods.py --kind split --input results/runs/qwen25/raw/split.csv --out results/runs/qwen25/summary/split.csv --overwrite
.venv/bin/python scripts/plot_split_sweep.py --input results/runs/qwen25/summary/split.csv --outdir results/runs/qwen25/figures/backend --overwrite
.venv/bin/python scripts/plot_method_interaction.py --input results/runs/qwen25/summary/backends.csv --outdir results/runs/qwen25/figures/backend --overwrite
.venv/bin/python scripts/plot_method_interaction.py --input results/runs/qwen25/summary/llm.csv --outdir results/runs/qwen25/figures/llm --overwrite
```

## 單卡 N × prompt length × batch size 掃描

用下列腳本在一張卡上依序跑 Qwen2.5、Qwen3.5、Llama。128 到 64K 的十個長度各跑 3 篇，backend 和 LLM 都掃 N=2、4、8、16、32、64，以及 B=1 和 B=4。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_single_gpu_sweep.sh \
  --manifest-dir results/runs/tp_all_3_cLo1wk
```

可以重用雙卡的 manifest，這個指令會載入完整模型做單卡 benchmark。`--manifest-dir` 省略時會產生新 manifest。Baseline 是 Hugging Face 原始 SDPA 呼叫，由 PyTorch 預設規則選 kernel。其他比較包含 eager FP16、強制 SDPA math／efficient，以及 Ampere 以上 GPU 的 PyTorch SDPA Flash。Backend 測實際 post-RoPE QKV，LLM 比較使用相同 prompt、prefill 和固定的 teacher-forced token 序列。PPL／MMLU 預設不執行。

每個長度的三篇文章記為 A、B、C。B=1 個別量測，B=4 用 ABCA、BCAB、CABC 三個 batch，讓三篇各出現四次。CSV 保存實際組合、batch size、總 decode TPS 與每條序列 TPS。若原生 B=4 prefill 超過顯存，同一長度的各方法使用相同的 2+2 或 1+1+1+1 prefill，把 cache 合併後以 B=4 decode。E2E 的計時含分批 prefill 和合併，CSV 用 `prefill_batch_size` 標記實際做法。

結果放在新的 `results/runs/single_gpu_sweep_*`。各模型輸出分 batch 的 CSV 彙整，`figures/batch_1/` 和 `figures/batch_4/` 包含延遲、TPS、相對預設 SDPA 的加速比和 N × 長度熱圖。根目錄的 `figures/llm_tps_overview.png` 彙整三個模型與兩種 batch size。可加 `--smoke` 使用小模型與本地生成的 tokens 跑短測。

### Shared-read GQA 配對量測

Shared-read 在三個模型的 GQA 形狀下，讓同一個 CTA 共用 K/V 載入，並為每個 query head 保留獨立的 softmax 狀態。Split-KV 預設使用逐 head。`--compare-per-head` 開啟 shared-read，並在同一輪量測同 N 的逐 head 對照。`speedup_vs_per_head` 與 `shared_read_vs_per_head.png` 都由同一 prompt 的配對結果計算。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_single_gpu_sweep.sh \
  --decode-cpu 6 --manifest-dir results/runs/tp_all_3_cLo1wk -- \
  --compare-per-head --hf-and-custom-only --splits 2 4 8 16 32 64 128 256
```

### 只重跑 Qwen3.5-2B

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/rerun_qwen35_single_gpu_sweep.sh --decode-cpu 6
```

腳本沿用 `results/runs/single_gpu_sweep_vNJF6t` 的 Qwen3.5 LongBench manifest，並驗證 SHA-256。預設重跑 128 到 64K、B=1/4、N=2/4/8/16/32/64。Qwen2.5 與 Llama3.2 沿用原本的 CSV 和量測設定。新目錄包含三個模型的重繪圖、`figures/llm_tps_overview.png`、`provenance.json` 和 GPU 遙測。4K 附近可先做短測：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/rerun_qwen35_single_gpu_sweep.sh \
  --decode-cpu 6 --outdir results/runs/qwen35_4k_check -- \
  --seq-lens 2048 4096 8192 --batch-sizes 4 --hf-and-custom-only \
  --splits 64 --trials 3 --generated-tokens 64
```

新 Qwen3.5 結果中，HF 與自製 decode 共用 GPU 端的 DeltaNet recurrent fallback，並在 prefill 結束時預留 decode KV 空間。預留成本計入 prefill 和 E2E。`llm.csv` 的 `started_unix` 可對照 GPU 遙測，`run.json` 記錄 CPU affinity 與 cache 設定。可用 `--cpu-list` 將 benchmark 綁定到指定 CPU 核心。

`--decode-cpu` 只在單卡 kernel benchmark 與模型 decode 期間綁定提交執行緒，prefill 沿用程序原本的 CPU affinity。CPU 6 是本機 GPU 0 profiling 驗證過的核心，核心編號可依主機調整。兩份原始 CSV 的 `submission_cpu` 記錄所用核心。Affinity 切換時間排除於 decode TPS，計入 TTFT 與 E2E 的 wall time。

Qwen3.5 的 D=256 新版 CUDA Stage 1 使用每分塊單一 CTA。用原本儲存的 post-RoPE QKV 重做同程序對照：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/bench_d256.py \
  --snapshot-index results/runs/qwen35/manifests/qkv.jsonl \
  --outdir results/runs/qwen35_d256_verify
```

## 雙卡 tensor parallel

雙卡入口用 NCCL 啟動兩個 process。每張 GPU 持有一半的 attention heads 與 KV heads，兩張卡各自對本地 KV 的 token 軸切 N 塊。Attention 輸出與 MLP 的 down projection 各做一次 all-reduce。Qwen3.5 的 DeltaNet heads、卷積狀態與 recurrent state 也按 rank 切分。Embedding、norm 與 LM head 在兩張卡各保留一份。

用下列腳本依序跑 Qwen2.5、Qwen3.5 和 Llama。128 到 64K 的每個長度各跑 3 篇，backend 和 LLM 都掃 N=2、4、8、16、32、64。PPL／MMLU 不會執行。

```bash
bash scripts/run_tp_split_sweep.sh --manifest-dir results/runs/tp_all_3_cLo1wk
```

`--manifest-dir` 指向包含三份 `<model>_longbench.jsonl` 的目錄。省略時腳本會準備新 manifest。可用 `CUDA_VISIBLE_DEVICES` 選卡，預設是 `0,1`。結果會存入新的 `results/runs/tp_split_sweep_*`，包含三個模型的 CSV、圖與 TPS 總覽。

用下面指令在兩張卡上跑短測試。它會以小型本地模型核對 TP logits 與未切分模型，並確認每個 N 都正確執行自製 kernel。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
  .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 \
  benchmarks/bench_tensor_parallel.py --model qwen25 --smoke \
  --outdir results/runs/tp_qwen25_smoke
```

正式量測可直接使用對應模型的 `manifests/longbench.jsonl`。以下範例測四個長度，16K、32K 各最多 3 篇、64K 最多 1 篇。Qwen3.5 請改用 `.venv-qwen35/bin/python` 搭配 `--model qwen35`，Llama 使用 `.venv/bin/python` 搭配 `--model llama32`。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
  .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 \
  benchmarks/bench_tensor_parallel.py --model qwen25 \
  --manifest results/runs/qwen25/manifests/longbench.jsonl \
  --seq-lens 8192 16384 32768 65536 --samples 5 --outdir results/runs/tp_qwen25_long
```

若還沒有 manifest，可單獨準備資料：

```bash
.venv/bin/python scripts/prepare_longbench.py \
  --model Qwen/Qwen2.5-1.5B-Instruct --tokenizer-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --seq-lens 8192 16384 32768 65536 --samples 5 --out results/runs/tp_inputs/qwen25.jsonl
```

將雙卡指令的 `--manifest` 指向這個新檔即可。

- `backends.csv` 比較各個 N 與 Hugging Face 原本的 SDPA 呼叫。以擷取到的 tensor 和參數重播 SDPA，由 PyTorch 依預設規則選 kernel。時間取兩卡本地 attention 的 CUDA event 平均值中較慢的一卡。
- `llm.csv` 用固定的 teacher-forced token 序列比較自製 Split-KV 路徑和同一個 TP 模型的 Hugging Face 原始 forward。測量 batch=1 的 prefill、TTFT、decode TPS、E2E，計入 NCCL 通訊。
- `backends_summary.csv` 和 `llm_summary.csv` 按長度與 N 彙整。新結果的 `speedup_vs_official` 以 HF 預設 SDPA 為分母。CSV 以 `hf_sdpa_default` 標記 baseline，`n_split=0` 代表不適用；自製 N=1 不納入量測。`--splits`、`--trials`、`--generated-tokens`、`--samples`、`--long-samples`、`--samples-64k` 可覆寫。
- 測速完成後會自動畫出 `figures/backend/latency_and_speedup.png`、`figures/llm/throughput_and_speedup.png` 和 `figures/llm/latency.png`。LLM 延遲圖包含 prefill、TTFT 與 E2E。

已有 CSV 可離線重畫，也可以一次輸入多個模型的結果目錄，另外產生 TPS 總覽：

```bash
.venv/bin/python scripts/plot_tensor_parallel.py results/runs/tp_qwen25_long
# 多模型可在結果目錄清單後加上 --overview path/to/llm_tps_overview.png
```

要排查兩張卡的使用率落差，可待正式測速結束後，用同一份 manifest 對 1K 跑逐卡診斷：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
  NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM \
  .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 \
  benchmarks/bench_tensor_parallel.py --model qwen25 \
  --manifest results/runs/tp_all_3_cLo1wk/qwen25_longbench.jsonl \
  --seq-lens 1024 --samples 1 --splits 64 --trials 1 --generated-tokens 4 \
  --profile-ranks --outdir results/runs/tp_rank_diagnosis
```

`rank_profiles/rank0.json` 和 `rank1.json` 會各自記錄本地 Q／KV heads、custom decode 次數，以及 Split-KV attention、merge 和 NCCL 的 CUDA kernel 時間。完整 Chrome trace 可用 Perfetto 開啟。這段 profiling 在正式計時外執行。各類 CUDA 時間為事件加總，可能互相重疊。

## 開發

```bash
uv sync --locked
uv run pytest -q
```

CUDA correctness、compile、shape 與模型數值測試仍保留；Qwen2 舊版 cache 整合測試只在 `.venv` 的 transformers 4 執行，`.venv-qwen35` 使用獨立 Qwen3.5 整合測試；無 CUDA 時相關測試會 skip。`docs/`、`pp_final_spec.md` 為歷史實驗／設計紀錄，現行執行方式以本文件為準。歷史 `data/` 與 `results/` 不會被新流程讀取或刪除。
