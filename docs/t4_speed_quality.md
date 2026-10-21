# T4 測速與模型品質實驗

此設定依使用者後續確認取代原本實驗中的數值 Gate：正式流程測量速度，再獨立比較 A/B/C/D 的 perplexity／MMLU accuracy。原始 spec、過去 Gate 診斷及舊 run 的資料保留為歷史紀錄。

## 從頭執行

在具備 NVIDIA driver、CUDA Toolkit／nvcc、C++ compiler 與 uv 的單張 T4 環境，於 repo 根目錄執行：

```bash
bash scripts/run_t4_metrics.sh --profile full --gpu 0 \
  --outdir results/runs/t4_speed_quality
```

若目前 shell 的 PATH 沒有 nvcc，本機 Toolkit 需明確指定為 CUDA 12.2。以下僅設定程序環境，可接續停在 environment 的原 run，不改系統安裝：

```bash
CUDA_HOME=/usr/local/cuda-12.2 \
PATH="/usr/local/cuda-12.2/bin:$PATH" \
bash scripts/run_t4_metrics.sh --profile full --gpu 0 \
  --outdir results/runs/t4_speed_quality --resume
```

腳本使用 lockfile 建立環境、編譯 extension、執行測試、準備固定資料、capture、全部速度實驗、分析與圖表，最後執行品質評估。預設進度條顯示目前階段、完成量、耗時與估計 ETA。完整新實驗請使用新目錄，不能接續 source fingerprint 不同的舊 full run。

```bash
# 同一份程式、設定、GPU，接續中斷的實驗
bash scripts/run_t4_metrics.sh --profile full --gpu 0 \
  --outdir results/runs/t4_speed_quality --resume
```

成功階段先驗證 artifact hashes 再沿用；品質評估依 window／題目／variant checkpoint 接續，包含最後一行寫到一半的 JSON 恢復。PPL 最多重算中斷的該 window／variant，MMLU 最多重算中斷的該題／variant。速度量測維持階段級續跑。

## 正式設定

| 項目 | 設定 |
|---|---|
| GPU／模型 | 單張 Tesla T4，Qwen2.5-1.5B-Instruct FP16，固定 revision |
| A／B／C／D | SDPA eager／custom eager／SDPA compile／custom compile；custom 固定 N=16 |
| 共用部分 | 相同權重、tokenizer、SDPA efficient prefill、DynamicCache 語意 |
| Context sweep | 128、256、512、1024、2048、4096、8192、16384、32768 |
| LongBench | qasper、hotpotqa、multi_news、gov_report、narrativeqa，各 S／子集最多五筆，五次 trial |
| 模型測速 | 共同參考 token 序列，固定 128 步 teacher-forced decode；原 metrics 保留 |
| 測速數值 Gate | capture、kernel、backend、LLM 均停用；不因數值差異排除 timing |
| PPL | 完整 WikiText-2 raw test，context=2048、stride=512，共 299077 個計分 token／variant |
| MMLU | 完整 57 科 test，共 14042 題／variant，5-shot，各科 dev 原順序五筆示範 |
| MMLU scoring | 四個答案 continuation 的總 log-likelihood 取最高；整體按題數加權，另報各科 accuracy |

測速 metrics 包含 kernel total／stage latency、prefill、TTFT、decode latency／throughput、E2E GPU Event／wall time、顯存、配對 speedup、最佳 Split 與 interaction。B/D 的真實 CUDA kernel 執行、compile 圖與 backend 路徑仍會驗證，沒有用 SDPA 代替自製 kernel。

五子集等量的正式圖規則保持不變，另外保存各子集補充圖。Kernel 32768 掃描保留；E2E 的 S 表示第一步 attended KV 長度，32768 再生成 128 步超過模型位置上限，因此明確 skipped。FA2 在 T4 仍 unavailable。

PPL 的每個計分位置都走該 variant 的 decode，第一個不可預測 token 不計分，所有其他 corpus tokens 恰好計分一次；未計分 prefix 使用官方 prefill。最後以總 NLL／總計分 token 數計算 PPL。MMLU 的最後一個 prompt token 也走該 variant 的 decode，而非四種設定都只測到共同的 prefill。固定 prompt 不套 chat template；四組使用相同問題、示範與答案 tokenization。

完整 PPL 四變體合計約 120 萬個 decode steps，加上 MMLU 與測速，可能比先前七小時更久。Quick／smoke 可先確認整合，但品質圖會標示 SUBSET，不能當完整評估。

## 輸出

- `run.json`：協定、source/config fingerprint、各階段 exit code 與 hashes、速度 coverage、品質結果。
- `raw/`、`summary/`、`figures/`：既有速度資料及圖，另有 `summary/quality.csv` 與 `figures/quality/`。
- `quality/ppl/`：逐 window checkpoint、各 variant NLL／token count／PPL、backend 證據。
- `quality/mmlu/`：逐題四選項 likelihood／預測／正解、整體 accuracy、`subjects.csv` 各科分數。

沒有執行數值驗證的速度列會記錄 `numerical_checks=disabled`、`valid=false`；成功且可彙總的量測另記 `measurement_eligible=true`。品質不同不導致失敗；執行異常、無法算出有限的評估分數、缺少必要產物或未完成評估仍保留非零回傳。

## 已完成驗證

- 242 項測試通過，包含 strided PPL 的 causal target 對齊／token 加權、真實小型 Qwen likelihood 對照、MMLU 多 token continuation、cache 分支、未完成分數不發布、checkpoint 尾端恢復，以及無 Gate 的統計／繪圖。
- 真實 T4 的整套 smoke：`results/runs/t4_speed_quality_smoke_v2`，28 階段全部完成，exit 0；測試另行執行，因此這次 smoke 加了 `--skip-tests`。
- 相同 run 的 `--resume --no-progress` 成功驗證並沿用全部 28 個階段，exit 0。
- 實際中斷恢復測試：在 PPL checkpoint 副本保留 A/B，加入未完成的最後一行，再以 `--resume` 恢復；只重算 C/D，A/B 紀錄完全相同，最終分數與未中斷版本一致。紀錄在 `results/runs/t4_quality_validation/ppl_partial_resume/resume_validation.json`。
- 原本 Gate 失敗的 S=1024／128 步真實樣本，現在 A/B/C/D 皆完成一個測速 trial，status=ok；原始失敗紀錄未改寫。
- 對固定完整 MMLU 的 14042 題進行 5-shot prompt 大小預檢：最大 UTF-8 byte 長度 14461，全部可放入此模型的 32768 位置上限。

這些是整合驗證，不是完整 WikiText-2／MMLU 的正式分數；本次沒有代跑完整長時間實驗。完整協定與資料 revisions 見 README「品質評估協定」。

## 兩張 T4 分別跑兩個模型

在相同 repo 的兩個終端分別執行：

```bash
# GPU 0：只跑 Qwen2.5-1.5B-Instruct 的 A/B/C/D PPL 與 MMLU
bash scripts/run_qwen25_quality.sh

# GPU 1：Qwen3.5-4B 128～16384 測速，再跑 A/B/C/D PPL 與 MMLU
bash scripts/run_qwen35_metrics.sh
```

兩者預設都是正式完整資料：WikiText-2 raw 完整 test、context=2048、stride=512；原版 MMLU 完整 57 科 test、5-shot、選項 log-likelihood。固定 split=16，速度實驗不啟用數值 Gate。進度、ETA 和 log 會保留；初次 CUDA extension／Inductor 編譯時可能暫停在同一進度。

輸出分別在 `results/runs/qwen25_quality_gpu0/` 與 `results/runs/qwen35_speed_quality_gpu1/`。前者總表是 `quality.csv`，後者是 `summary/quality.csv`；逐科 accuracy 在各自 `mmlu/subjects.csv` 或 `quality/mmlu/subjects.csv`。加上 `--resume` 可從原輸出續跑；來源程式、協定、模型版本和輸入須相同，不要覆寫舊實驗或在續跑途中改程式。要另開實驗可傳 `--outdir <新目錄>`。

Qwen3.5 使用同 repo 的 `.venv-qwen35`、Transformers 5.3.0、PyTorch 2.5.1+cu121；不更動 Qwen2.5 的 `.venv` 或 uv.lock，不建立其他 repo。入口會在環境不存在時自動執行 `scripts/setup_qwen35_env.sh`，也可先單獨執行安裝。兩個入口自動設定 CUDA 12.2 和各自的編譯 cache。

Qwen3.5 權重固定在 `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`，僅載入官方 checkpoint 的文字模型權重；不跑圖片或 thinking/chat template，維持同一標準 MMLU 文字 prompt。該模型有 24 層 GatedDeltaNet 和 8 層 full attention（D=256）；B/D 只將這 8 層的單 token attention 換成自製 CUDA。Q/K norm、partial RoPE、output gate 及 24 層 linear attention 均保留，C/D 編譯所有 decoder layer 與最後 norm/LM head。metadata 記錄替換層索引及 backend proof；不能解讀成 32 層全都使用 Flash Decoding。

在 PyTorch 2.5/T4 上，HF 5.3 的原生 `enable_gqa` 分派沒有 efficient SDPA kernel，因此使用相同權重的顯式 KV head repeat，固定 efficient SDPA backend；不降級成 math attention。GatedDeltaNet 使用官方 PyTorch 實作，兩類變體相同，未額外安裝 FLA 或 causal-conv1d。完整 pipeline 的一般 tests 階段明確標記略過，因其為 HF 4.46 的 Qwen2 環境測試；Qwen3.5 專用測試可另跑：

```bash
CUDA_VISIBLE_DEVICES=1 CUDA_HOME=/usr/local/cuda-12.2 \
TORCH_EXTENSIONS_DIR="$PWD/.cache/qwen35/extensions" \
PATH="$PWD/.venv-qwen35/bin:/usr/local/cuda-12.2/bin:$PATH" \
.venv-qwen35/bin/python -m pytest -q tests/test_qwen35.py
```

Qwen3.5 的 linear attention 在 decoder 區域內使用函式式 state 輸入／輸出，避免 Dynamo 對 cache list 索引寫入的限制。PyTorch 2.5 Inductor 對 grouped conv1d 的輸出 stride 預測有誤，因此卷積透過 `flashdecoding::qwen35_conv` opaque op 呼叫原 PyTorch conv1d；A/B/C/D 共用相同卷積與 DeltaNet 計算，C/D 其餘區域仍 fullgraph 編譯，沒有 compile 失敗後偷偷切回 eager。Qwen3.5 的 Inductor layout optimization 設為 false，會寫入 compile report。

Qwen3.5-4B 正式測速已依使用者決定排除 S=32768，涵蓋 128/256/512/1024/2048/4096/8192/16384。原因是原生 PyTorch DeltaNet prefill 在 32K 實測 OOM（約 14.4 GiB）；16K 真實模型擷取成功。不改成分塊 prefill，PPL/MMLU 仍使用原完整協定。完整流程 smoke（S=512、兩筆文件、縮小品質資料）35/35 階段成功，exit=0；Qwen2.5 回歸 329 passed、1 skipped（Qwen3.5 專用測試在舊環境略過），Qwen3.5 專用測試 2 passed。Qwen2.5 品質腳本與完成 checkpoint 續跑均 exit=0。
