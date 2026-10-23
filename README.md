# Flash-Decoding T4 prototype

依照 [pp_final_spec.md](pp_final_spec.md) 實作的單卡 CUDA C++17 prototype。範圍為 Phase 0–5：Unsplit、Split-KV + stable merge、LongBench 真實 Qwen QKV、方法比較、torch.compile、Qwen teacher-forced decode/E2E、因子分析及離線繪圖。依後續確認的實驗設定，正式測速移除數值 Gate，最後以 A/B/C/D 評估 WikiText-2 perplexity 與 MMLU accuracy。Phase 6 的 RTX 3060 Ti 移植仍為 **planned**。

正式輸入來自 LongBench v1，但本專案不評估 LongBench 任務分數。Synthetic 資料只用於 correctness 與 shape profiling。

## 從全新 T4 環境開始

在 repository 根目錄執行。系統需具備 NVIDIA driver、CUDA Toolkit（含 nvcc）、C++ compiler；uv 不會安裝 driver。已實測的主機組合為 Tesla T4、driver 535.230.02、Toolkit 12.2、Python 3.11.17、PyTorch 2.5.1+cu121、transformers 4.46.3。Toolkit/runtime 的次版本差異已透過實際編譯與執行驗證，並非假定相容。

```bash
# 若尚未安裝 uv，使用官方 installer
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
nvidia-smi
nvcc --version
uv sync --locked
# 本機已驗證的 Toolkit；依實際安裝位置設定，僅影響目前 shell／子程序
export CUDA_HOME=/usr/local/cuda-12.2
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0
export TORCH_CUDA_ARCH_LIST=7.5
uv run python -m flashdecoding.env_check --build
uv run pytest -q tests/
```

專案固定 Python 3.11，uv 可自動下載相應 Python。PyTorch 來自 explicit named cu121 index，其他依賴來自 PyPI。若新的主機 driver／Toolkit 不相容，應先確認環境再修改依賴並重新驗證 lockfile；不要升級共享主機 driver。CPU-only 主機可以執行資料準備與分析，但不能宣稱 CUDA gate 通過。

CUDA extension 唯一入口是 `flashdecoding.build.load_extension()`，使用 PyTorch 受控 JIT cache（預設 `~/.cache/torch_extensions/`）；預設 `MAX_JOBS=2`、架構 7.5、`-O3 -std=c++17 -lineinfo`，不使用 fast-math。需要查看編譯輸出時設定 `FLASHDECODING_BUILD_VERBOSE=1`。Import 本套件不會觸發編譯。

## API

```python
import torch
from flashdecoding import flash_decode

q = torch.randn(1, 12, 1, 128, device='cuda', dtype=torch.float16)
k = torch.randn(1, 2, 1025, 128, device='cuda', dtype=torch.float16)
v = torch.randn_like(k)
out = flash_decode(q, k, v, n_split=8)
```

輸入／輸出是 contiguous FP16，累積與 partial m/l/p 為 FP32。支援 GQA、任意正整數 head dimension D（含非 32 倍數）、S>=1、非整除尾塊；effective N=min(requested N,S)。D=64/128 保留原特化路徑，其餘 D 使用 runtime 維度分塊 CUDA 路徑，不設人工維度清單；實際大小仍受 GPU 記憶體與 CUDA grid／整數索引限制。一般路徑的不同輸出維度塊會重算 attention weights，效能須另行量測。分區邊界為 `floor(S*i/N)`，因此沒有空分區。effective N=1 只執行一次 attention kernel；其餘執行 partial 與 stable merge 兩個 kernel，均使用目前 CUDA stream。

實作採四個 warp 計算 32-token tile 的 dot products，再以 online softmax 更新 FP32 accumulator；merge 使用最大值與分母修正。沒有呼叫第三方 Attention 作為自製 kernel fallback。形狀、dtype、裝置、stride、requires_grad 等不支援輸入會報錯；CUDA kernel 使用 32-bit sequence/grid 索引和 64-bit tensor offsets，超過索引上限會拒絕。不支援 mask、Lq>1、RoPE/projection、backward 或 training。

## T4 synthetic quick sweep

```bash
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=7.5 uv run python benchmarks/bench_kernel.py \
  --device cuda:0 --preset synthetic_quick --input-source synthetic_test \
  --out results/raw/t4_synthetic_quick.csv
```

預設掃描 S=256,512,1024,2048,4096,8192,16384，N=1,2,4,8,16,32,64，warmup=50、repeats=200、trials=5。每份 QKV 先做保守顯存估算及 correctness，output/scratch 預先配置，CUDA Event 包住完整必要 kernel sequence。各 trial 隨機排列 N；raw CSV 保存獨立 trial、順序、stage/total latency、誤差、VRAM 與試次開始前的 GPU telemetry。Stage 計時另行重複，不能直接當成 total 的精確分解。

YAML 是 defaults；可用 `--seq-lens`、`--splits`、`--batch`、`--heads-q`、`--heads-kv`、`--head-dim`、`--seed`、`--warmup`、`--repeats`、`--trials` 明確覆寫。例如短 smoke：

```bash
CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/bench_kernel.py \
  --device cuda:0 --preset synthetic_quick --input-source synthetic_test \
  --seq-lens 129 --splits 1 2 4 8 16 --warmup 5 --repeats 20 --trials 2 \
  --out results/raw/t4_smoke.csv
```

## LongBench 真實 workload

準備程式直接讀官方 data.zip 的 JSONL，不執行 dataset remote code，因此不需要 datasets loader。以下版本為本次實際使用的 resolved commits，可固定重建：

```bash
uv run python scripts/prepare_longbench.py \
  --dataset longbench-v1 --dataset-repo zai-org/LongBench \
  --dataset-revision 5e628be450b7e67fb7ae6e201bd6d8f7056f7672 \
  --subsets qasper multi_news \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --tokenizer-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --seed 42 --samples-per-subset 3 --seq-lens 512 2048 4096 8192 \
  --out data/manifests/longbench_v1_qwen25_1p5b.jsonl

CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=7.5 uv run python scripts/capture_longbench_qkv.py \
  --manifest data/manifests/longbench_v1_qwen25_1p5b.jsonl \
  --model-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --device cuda:0 --layer middle --out-index data/manifests/qkv_snapshots.jsonl

CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=7.5 uv run python benchmarks/bench_kernel.py \
  --device cuda:0 --preset longbench_quick --input-source longbench_qkv \
  --snapshot-index data/manifests/qkv_snapshots.jsonl \
  --out results/raw/t4_longbench_quick.csv
```

Manifest 直接包含固定 token IDs、官方 sample ID、資產 SHA256、token hash、resolved revision 與樣本 cohort。不包含 chat template；使用明確標註的本地 `local-v1` template：`Context:\n{context}\n\nInput:\n{input}\n\nResponse:`，與官方 task prompt 不同。Qwen tokenizer 不額外加入 special tokens，超長輸入採 retain_tail，禁止 padding 或 repeat 補長。

每個 prompt 以 S−1 個 token prefill，再將最後一個真實 prompt token 傳入一次 decode。只有完成 capture 後才填 observed_kv_tokens；必須等於目標 S。模型使用強制的 SDPA efficient backend，於指定 layer 的 SDPA 呼叫邊界擷取 post-RoPE Q/K/V，還原 GQA 重複前的 KV，並與實際 DynamicCache 完整核對。每份 snapshot 通過 SDPA/oracle、自製 N=1/N=8 gate，另檢查 hidden/logits 為有限值。此檢查並非模型 E2E 替換後的 logits 等價測試；後者屬 planned。

Capture 也會估算 resident model 以外的 cache／暫存需求；預估超過可用顯存的 90% 會明確標示 preflight skipped，實際執行仍可能遇到另行記錄的 OOM。這是保守估算，不是實測峰值。

Snapshot 儲存位置預設 `data/snapshots`；index 包含絕對路徑、檔案及各 activation hash。移動主機時可從固定 manifest/model revision 重跑 capture。Benchmark 會檢查 hash、實際 S 與設定 shape，任何不符皆保留失敗列。0.5B smoke 可在 prepare/capture 同時改模型，benchmark 顯式加入 `--heads-q 14 --heads-kv 2 --head-dim 64`。

## 正式長度矩陣

完成 quick 後，可以改用另一份 manifest/index，在 prepare 中指定 `--seq-lens 128 256 512 1024 2048 4096 8192 16384 32768 --samples-per-subset 5`，再重跑 capture；benchmark 使用 `--preset longbench_full` 和該 index。其 N 候選另含 128。子集可用 `--subsets qasper hotpotqa multi_news gov_report narrativeqa` 指定。

樣本不足會保留 `insufficient_samples` 記錄；capture 的 OOM 與失敗會保留 index 列並以非零 exit code 告知，benchmark 仍會將這些 case 展開成 raw status 列。沒有 snapshot 的 requested S 也會留下 skipped rows。完整 16K/32K 真實資料統計是後續擴充，不能以 quick 覆蓋宣稱完成。

## CPU-only 離線分析與圖表

```bash
CUDA_VISIBLE_DEVICES='' uv run python scripts/summarize.py \
  --input results/raw/t4_longbench_quick.csv \
  --out results/summary/t4_longbench_quick_summary.csv
CUDA_VISIBLE_DEVICES='' uv run python scripts/plot_context_sweep.py \
  --input results/summary/t4_longbench_quick_summary.csv --outdir results/figures
```

Synthetic CSV 亦使用同樣流程，換成對應檔名即可。輸出包括 sample-level CSV、aggregate CSV、cohort JSON、Latency／Speedup／Optimal Split 三種 PNG；所有圖皆從 CSV 重建。Latency 陰影是跨樣本 p10–p90；trial p10/p90/IQR 另存 CSV。只有一個 synthetic sample 時，跨樣本區間自然為零，不能當成沒有 trial 波動。

分析納入成功的量測列：舊資料使用 correctness validity；新實驗以 `numerical_checks=disabled`、`measurement_eligible=true` 明確標記沒有執行數值 Gate 的成功測速，不會冒稱 `valid=true`。先做 per-sample trial median，再計算配對 speedup，最後跨樣本等權彙總。正式曲線採所有 N 共有的固定 sample cohort；各子集取同樣數量，若執行失敗造成不均再依原定 cohort_rank 取平衡集合。額外樣本保留在 `_samples.csv`，以 `in_aggregate_cohort` 區分；排除原因與集合見 `.cohorts.json` 和 raw status。缺少官方 sample ID 或必要 revision 的 LongBench 列不可進入正式圖。

最佳 Split 同時輸出：嚴格 argmin（相同值選較少 N）與延遲在最小值 2% 內的最少 N。2% 是使用者確認的實務選擇門檻，並非統計顯著性。Speedup 圖的 oracle-best 是先挑各 sample 最佳值再彙總的事後上界；Optimal Split 圖是各 N 跨樣本 median 的最佳值，兩者不等同線上 selector。

任何分析 group 都保留 GPU、shape、model、source、measurement mode、kernel version/hash 等 provenance，避免混合不同 kernel 或 sample 集合。`env.json` 另含 lockfile/config/source hashes、toolchain、GPU UUID 與 telemetry。

所有主要 CLI 的既存輸出預設拒絕覆蓋；只有明確加 `--overwrite` 才會覆寫。CSV、manifest、activation 與圖等產物預設 Git-ignored；最新實測記錄見 [T4 Phase 4–5](docs/t4_phase45.md)；先前 MVP 記錄見 [docs/experiment_notes.md](docs/experiment_notes.md)。

## 一支腳本跑完 T4 測速、perplexity 與 MMLU

正式設定、產物與本次驗證記錄見 [T4 測速與品質實驗](docs/t4_speed_quality.md)。

若 environment log 顯示找不到 `nvcc`，先確認 Toolkit 位置；這台 T4 主機使用 `/usr/local/cuda-12.2`。可在命令前加 `CUDA_HOME=/usr/local/cuda-12.2 PATH="/usr/local/cuda-12.2/bin:$PATH"`，僅設定該程序及子程序，不修改系統 CUDA 或 shell 設定。先前停在 environment 階段的 run 可使用原目錄加 `--resume`；資料與程式未變時不必開新目錄。

在 repo 根目錄執行：

```bash
# 完整正式實驗：128～32768 測速，接完整 WikiText-2 PPL 與 57 科 MMLU
bash scripts/run_t4_metrics.sh --profile full --outdir results/runs/t4_speed_quality

# 縮小測速與品質資料量：供檢查流程，不代表完整評估
bash scripts/run_t4_metrics.sh --profile quick --outdir results/runs/t4_speed_quality_quick

# 最短整合測試：測速＋32 個 PPL targets＋2 題 5-shot MMLU，皆跑 A/B/C/D
bash scripts/run_t4_metrics.sh --profile smoke --outdir results/runs/t4_speed_quality_smoke

# 中斷後驗證 source/config/GPU identity 及既有輸出 hashes，再接續
bash scripts/run_t4_metrics.sh --profile full --outdir results/runs/t4_speed_quality --resume
```

預設是 **full**；完整模型矩陣可能需要數小時，實際時間依 GPU、樣本可用性與編譯快取而變。Quick/smoke 仍執行所有 metric 類別，但不是 full 長度／樣本覆蓋。可透過 `--gpu 1` 選另一張實體 T4，子程序只會看見這張卡，使用 `cuda:0`。`--seq-lens`、`--subsets`、`--samples-per-subset`、`--generated-tokens`、`--trials`、`--n-split` 可明確覆寫設定；使用其他模型時也需指定該模型可用的 `--model-revision`。`--skip-tests` 是顯式略過測試，會寫入 run.json；預設會執行完整測試。

腳本依序執行 locked uv sync、環境與 extension build、pytest、固定 LongBench 與品質評估資料、真實 capture、synthetic 與 dataset-backed Split sweep、eager/SDPA/custom method benchmark、Qwen A–D/H0–H3、速度分析與圖表，最後執行 A/B/C/D 的 perplexity、MMLU 及品質比較圖。測速維持 kernel total/stage latency、throughput、prefill、TTFT、decode/E2E、wall time、顯存、speedup 與 interaction metrics。

Capture、kernel/backend 與模型測速都不執行數值 Gate，不會因 hidden/logits 差異排除樣本；品質以最後的 PPL／MMLU 分數呈現。獨立開發測試仍保留，可用 `--skip-tests` 顯式略過。資料來源／hash、shape、實際 backend 與 compile 路徑仍會核對。輸出集中在指定 run directory：

- `run.json`：完整命令、階段 exit code、耗時、GPU identity、source/config fingerprint、每個 artifact hash、各方法 status coverage 與 non-ok case 原因。
- `logs/`：每個階段的 stdout/stderr，以及量測階段的 `.progress.json`。
- `manifests/`、`snapshots/`：該次實驗固定 token IDs、真實 QKV 及 index。
- `raw/`：tests.xml、synthetic/split/backends/llm CSV 與各自 env.json。
- `summary/`：sample-level、aggregate、cohort、interaction sample/trial/aggregate CSV。
- `figures/`：原三圖、heatmap/stage/coverage、method latency、decode throughput、prefill/TTFT/E2E、2×2 bar、combined speedup 與 interaction ratio。
- `quality/ppl/`、`quality/mmlu/`：逐 window／逐題的 A/B/C/D `items.jsonl` checkpoint、summary JSON/CSV、固定評估協定與 backend 證據；MMLU 另有 `subjects.csv`。
- `summary/quality.csv`、`figures/quality/`：四變體 PPL、整體 accuracy、計分數量與完整／子集範圍；圖包含 PPL、MMLU 與各科 accuracy heatmap。

預設顯示階段編號、進度條、完成數／總數、耗時、估計 ETA，以及目前的 context length／方法／trial。互動終端原地更新；重新導向到檔案時預設每 10 秒寫一行，可用 `--progress-interval 30` 調整，或 `--no-progress` 關閉 runner 的進度顯示。ETA 依目前階段已完成工作的平均時間估算，編譯、context 長度與方法成本不同時會波動；尚無可估計工作量的階段顯示 `--:--`。量測進度更新都在 GPU 計時區間外。

正式主圖保留五子集等量與配對規則；缺少任何子集的長 context 仍標記 N/A。另輸出 `split_by_subset`、`backends_by_subset`、`llm_by_subset` 的 summary 與 figures，以明確標記的單一子集補充圖呈現可用長 context 資料。Kernel 的長度掃描涵蓋 32768；模型 E2E 以 S 為第一步 KV 長度，S=32768 再生成 128 步會超過模型位置上限，明確 skipped，不改變橫軸定義。

既有 run directory 預設拒絕覆寫。`--resume` 只接受相同 source/config/GPU identity，並逐一驗證 output hash；成功階段直接沿用，失敗或不完整階段才重跑。若要改設定或程式碼，使用新目錄。`--stage-timeout-seconds` 可指定階段時間上限；預設不設限。中斷／timeout 會終止該階段的子程序群。

品質評估還有逐筆 checkpoint：已完成的 window／題目／variant 會直接沿用，未完成的一筆才重算；可恢復最後一行未寫完的 JSON。若品質評估未完成，整體 PPL／accuracy 保持空值並標記 incomplete，不能當成完整分數。模型測速沿用既有階段級 resume。舊 full run 的 source fingerprint 與這版不同，這次完整新實驗請使用新目錄。

顯存不足、缺少真實長樣本、模型 position limit 與 FA2 不支援皆保留明確 skipped/unavailable。預期的 case skip 只有在產物列數完整且沒有 failed 時，才能視為階段執行完畢；缺少檔案、品質評估失敗或程式異常會讓最終命令回傳非零。即使某個量測階段失敗，仍盡可能跑完其他階段並保存診斷，不能把 script 完成等同所有方法皆可用。`phase5_factorial_observed` 與 coverage 揭露是否取得真正四格資料。

`run.json` 保存 `quality_results`、數值檢查已關閉的設定及所有階段結果；舊版的 `validation_failed_stages` 欄位保留供歷史診斷。

## 品質評估協定

**Full PPL：** `Salesforce/wikitext` 的 `wikitext-2-raw-v1/test`，revision `b08601e04326c79dfdd32d625aee71d232d685c3`。原文以兩個換行串接、不加 BOS；固定 Qwen tokenizer 產生 299078 tokens。採 context=2048、stride=512 的 window，每個可預測 target 恰好計分一次，共 299077 個／variant。每個 window 重設 cache／position；未計分的 prefix 使用共同官方 SDPA prefill，所有計分 token 逐步走各自 A/B/C/D decode。FP32 cross entropy 的 NLL 以 FP64 累加，最後算 `exp(total_nll / total_scored_tokens)`，不是平均各 window 的 PPL。四變體共用相同 corpus 和計分位置。

**Full MMLU：** `cais/mmlu` revision `c30699e8356da336a370243923dbaf21066bb9fe`，57 科完整 test 共 14042 題／variant。每科使用該科 dev split 原順序的 5 筆示範，不使用 test 答案作示範；固定一般文字 prompt，不套 chat template。官方 SDPA prefill prompt 最後一個 token 之前的內容，最後 token 經各自 decode 路徑計算 ` A`／` B`／` C`／` D` 的 continuation log-likelihood，取最高者，若 continuation 有多 token 則逐步計算完整總 log-likelihood。整體 accuracy 按題數加權，另保存每科 correct/count/accuracy 和每題四選項分數。

品質評估四路徑為 A=SDPA eager、B=固定 N 自製 eager、C=SDPA compile、D=固定 N 自製 compile，皆沿用相同權重、FP16、tokenizer 與 SDPA prefill；B/D 會驗證每個計分 decode step 的每層都有執行自製 CUDA op。品質分數不作數值 Gate，也不因與 A 不同而排除。

`--ppl-context`／`--ppl-stride` 可覆寫協定；`--ppl-max-scored-tokens 0` 與 `--mmlu-limit-per-subject 0` 表示完整資料。Quick 預設只計分 1024 個 PPL targets、每科 2 題 MMLU；smoke 為 32 個 targets、兩科各 1 題，品質圖明確標 SUBSET。`--mmlu-subjects` 可明確限制科目，`--mmlu-shots` 可設 0 或 5。完整 PPL 有約 120 萬個跨四變體逐步 decode，加上 MMLU 與原本測速，耗時可能超過先前七小時；請保留同一 source/config 以使用 resume。

評估方法參考 [Hugging Face strided perplexity](https://huggingface.co/docs/transformers/perplexity) 與 [MMLU 原始評估格式](https://github.com/hendrycks/test/blob/master/evaluate.py)。本實作明確固定 dev 示範順序與 tokenize 設定，不宣稱與任意 lm-evaluation-harness 設定逐位相同。

## 重建既有實驗的圖表與診斷

已有完整 raw CSV 時，可在 CPU 重建分析，無須重跑數小時的 GPU 實驗：

```bash
CUDA_VISIBLE_DEVICES='' uv run python scripts/rebuild_t4_results.py \
  --run results/runs/t4_full --outdir results/runs/t4_full_rebuilt
```

輸出目錄需與原 run 分開且尚不存在；明確加 `--overwrite` 可重建既有的分析目錄。此腳本保存原始 run、CSV 與 manifest，並比較輸入 SHA256；新目錄包含正式圖、各子集補充圖、`DIAGNOSIS.md` 與 `audit.json`。重建 exit 0 代表分析成功；原實驗的數值失敗保留在 audit 的 `measurement_validation_passed`，不會改成通過。更新程式後舊 run 的 source fingerprint 不同，請用此工具重建分析；新的 GPU 實驗使用新 run directory。

## 舊 Gate 診斷工具（不在新實驗流程執行）

Gate 同時檢查每 token 的 hidden／logits 相對 L2 ≤0.005 與 cosine ≥0.9999；任一項超標即失敗。CSV 的 `model_gate_failed_metrics` 指出失敗指標，`model_gate_reduction_dtype` 記錄統計使用的 FP64。FP64 僅用於計時區間外的誤差統計，不改模型或 attention 精度；舊 CSV 的 FP32 cosine 不會在離線重建時被重新計算或升級成通過。

以下工具可重現一筆失敗，保存逐 token 指標，並在最差 token 對每一層使用完全相同的 hidden、cache、RoPE 比較 A–D，以及自製 N=1/N=16、SDPA 與 FP64 attention oracle。選配的 FP64-attention 模型只是診斷對照，其餘運算及 prefill 仍為 FP16；它不是完整 FP64 模型，也不提供性能結果。

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/diagnose_model_numerics.py \
  --manifest results/runs/t4_full/manifests/longbench.jsonl \
  --sample-key 65ab0ad34623bf9daa313046463e357a18f594623ffbbb17728dcf733945429c \
  --seq-len 1024 --steps 128 --attention-oracle --save-tensors \
  --out results/runs/t4_numerical_diagnosis/report.json
```

產物包含 JSON 診斷與選配 CPU tensor 檔；診斷工具 exit 0 僅表示診斷完成，`all_variants_pass_model_gate` 才記錄此樣本是否全部通過。原有 gate 門檻與失敗狀態保留。已完成的單樣本分析見 [模型數值診斷](docs/model_numerics.md)。

## Phase 4：方法與 compile 接入

```bash
CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/bench_backends.py \
  --snapshot-index data/manifests/qkv_snapshots.jsonl --n-split 16 \
  --out results/raw/t4_backends.csv
uv run python scripts/summarize_methods.py --kind kernel \
  --input results/raw/t4_backends.csv --out results/summary/t4_backends.csv
uv run python scripts/plot_method_interaction.py \
  --input results/summary/t4_backends.csv --outdir results/figures/backends
```

比較 custom Unsplit、固定 N Split、model-style FP16 eager attention、強制 SDPA math／efficient；官方 FA2 留 unavailable。FP32 oracle 是獨立數值參考。GQA repeat/layout conversion 都在 method 計時內。Custom output/scratch 重用；eager/SDPA 的公開 API 會分配 output，因此記錄此 allocation 差異。SDPA 使用官方 backend context 強制選擇，並以 profiler 觀察實際 dispatched operator；custom 路徑也驗證實際 CUDA kernel。

`flashdecoding::decode` 使用 PyTorch dispatcher 註冊 functional CUDA op，附 FakeTensor implementation；底層仍呼叫同一 CUDA C++ extension。公開 `flash_decode` 可被 fullgraph compile 捕捉，沒有隱藏 SDPA fallback。編譯只會最佳化不透明 op 周邊；不會重新編譯其 CUDA body。

## Phase 5：Qwen 與合法組合

```bash
CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/bench_llm.py \
  --manifest data/manifests/longbench_v1_qwen25_1p5b.jsonl \
  --variants A B C D H0 H1 H2 H3 --n-split 16 \
  --generated-tokens 128 --warmup 2 --repeats 1 --trials 5 \
  --out results/raw/t4_llm.csv
uv run python scripts/summarize_methods.py --kind llm \
  --input results/raw/t4_llm.csv --out results/summary/t4_llm.csv
uv run python scripts/plot_method_interaction.py \
  --input results/summary/t4_llm.csv --outdir results/figures/llm
```

依使用者確認，A/H0、B/H1、C/H2、D/H3 是同一配置的別名，raw 每次獨立測量只記一列，`aliases` 與 `measurement_id` 揭露對應，不將它們當成兩組獨立證據。A/C decode 都用強制 SDPA efficient，B/D 都用相同固定 N 的自製 op。四組 prefill 全部是相同官方 Qwen SDPA efficient 路徑。

Compile scope 為 decode 的 **decoder layer + final norm/LM head 區域編譯**，`fullgraph=True,dynamic=True`，不使用 CUDA Graph；Inductor 設定 `emulate_precision_casts=True`，要求保留中間 FP16 轉型，但不保證逐位相同。Prefill、embedding 和 rotary table 計算保持 eager。區域函式可跨各層重用編譯圖，避免整個模型一次編譯的成本；各層 projection、post-RoPE Q/K、GQA、MLP、residual 與 norm 都是真實模型權重。四組使用相同 functional DynamicCache append 與全部 layout conversion；cache 長度真的成長，沒有用 padding/static KV 代替。

先以官方 Qwen 取得參考 greedy 序列，量測時四組以相同 token 序列 teacher-force 固定步數，關閉 EOS 提前停止；每步仍計算整個模型、LM head、argmax。這是 **teacher-forced model-only E2E**，包含 S−1 prefill 與 G 次 decode；排除 tokenization、輸入 H2D 及最後結果 CPU copies，不是自由生成或任務分數。首次 decode 的 KV 長度為 S，最後為 S+G−1；超出模型 position limit 明確 skipped。每份 env 保存參考 input/output token IDs 與 hash。

GPU Events 報 prefill、decode、ms/token、tokens/s、TTFT（prefill 加第一步 decode）、E2E；另報同步 wall E2E。新完整實驗以 `--skip-numerical-checks` 執行：仍計算每步 hidden、LM head 與 argmax，但不保留整段 hidden/logits 給數值 Gate，避免額外診斷顯存與 CPU 比對成本。

獨立診斷 CLI 未加 `--skip-numerical-checks` 時仍可重現舊的 attention/model Gate；正式 runner 會替 capture、kernel/backend、LLM 測速加入此旗標。單元測試中的 kernel correctness 保留為開發測試，實驗品質改由 PPL／MMLU 報告。

每個 compiled region 禁止 graph break 後 fallback。保存 FX node targets、自製 op node 數、實際 op call 數、profiler CUDA kernel 證據、graph count、額外 specialization 與穩態 trial 重編譯。初始 cache layout 與 grow 後 layout 可能產生不同 specialization，需在 warmup 完成；若 timed trial 仍重編譯，該 trial 標 unavailable。`compile_recompiles=max(graph_count−2,0)` 表示第一個 layer/head region 之外的額外 specialization，並非 runtime fallback 次數。

Cold-start 欄位只在第一次 generation 觸發新 graph 編譯時記錄該次 wall time（含正常推論與結果複製）；沒有新編譯時為 0。另保存所有 case 的 first-generation wall time、累積 backend compile milliseconds。Cold-start 是一次觀察，雖然列在各 trial 的 metadata，不可當成多次獨立 cold-start 測量。

Interaction 分別用 decode ms/token 與 E2E 計算 `(T_B*T_C)/(T_A*T_D)`；先對每 sample 彙總 trial median 再配對，跨樣本維持子集平衡與共同 cohort。保存 single/combined speedup、independence expectation、interaction ratio、三種絕對時間節省、sample 與 trial dispersion。未取得完整 A–D 時不產生虛構 interaction，圖中顯示 N/A。未做統計顯著性或 held-out selector 宣稱。

參考：[PyTorch custom op 與 FakeTensor](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html)、[uv PyTorch index 設定](https://docs.astral.sh/uv/guides/integration/pytorch/)、[Flash-Decoding](https://pytorch.org/blog/flash-decoding/)、[官方 LongBench 資料](https://huggingface.co/datasets/zai-org/LongBench)、[Qwen2.5 模型](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)。

長 context 的已量測結果總覽會寫入每次 run 的 `RESULTS.md`，圖位於 `figures/{split,backends,llm}_available/`。這些總覽在各 S 使用「當下有完整配對量測的子集等量取樣」，逐點標示樣本數及子集數；子集組成可以隨 S 改變，因此不可當成同一批文件的 scaling 實驗。`summary/*_available.csv` 與 cohort JSON 保留子集身分及選取樣本。原五子集等量的 `summary/{split,backends,llm}.csv` 和各子集補充圖仍保留，沒有補造缺少的長文件。

已跑完或中止的實驗，可只用 CPU 重建上述總覽，原始 CSV、manifests 和 logs 不變，也不重跑 GPU 實驗：

```bash
uv run python scripts/rebuild_t4_results.py \
  --run results/runs/t4_speed_quality \
  --outdir results/runs/t4_speed_quality_fixed
```

若目的目錄已存在，先檢查裡面的 `RESULTS.md`；要重新產生才加入 `--overwrite`。這項修復只重建已有量測，未執行完的模型／品質測試仍會保持未完成。

舊實驗入口（保留以重現歷史設定）：

```bash
bash scripts/run_qwen25_quality.sh   # GPU 0：只跑 Qwen2.5-1.5B PPL/MMLU
bash scripts/run_qwen35_metrics.sh   # GPU 1：Qwen3.5-4B 128～16K 測速 + PPL/MMLU
```

兩者預設 full test、A/B/C/D、N=16；中斷後在同一命令加 `--resume`。輸出分別在 `results/runs/qwen25_quality_gpu0/` 和 `results/runs/qwen35_speed_quality_gpu1/`。Qwen3.5 的新版 HF 環境位於同 repo 的 `.venv-qwen35`，不更動原 `.venv`；B/D 替換 8 層 full attention，保留 24 層 linear attention。完整設定與編譯邊界見 [測速與品質協定](docs/t4_speed_quality.md)。

## 新實驗：固定使用超過 32K token 的文章

各開一個終端：

```bash
bash scripts/run_qwen25_long32k_speed.sh             # GPU 0：1.5B，128～32K 測速
bash scripts/run_qwen35_2b_long32k_speed_quality.sh   # GPU 1：2B，128～32K 測速＋完整 PPL/MMLU
```

這兩支入口改用 LongBench v2：固定 25 篇在兩個 tokenizer 下都超過 32,768 token 的文章，
所有長度與兩個模型共用文章 ID，不再受五個舊來源是否都有長文章影響。
輸出使用全新目錄，不讀舊測速 CSV；最長長度先做 A/B/C/D 執行檢查。
Qwen2.5 的 32K＋128 步依確認明確標記為原生 RoPE 超界測速。
完整資料選取、metrics、品質協定與續跑方式見 [新長文章測速說明](docs/long32k_runs.md)。

## 64K 測速：沿用 Qwen 舊結果，加測 Llama

```bash
bash scripts/run_qwen35_2b_64k_speed.sh   # GPU 1：只補 64K，合併既有 128～32K
bash scripts/run_llama32_1b_64k_speed.sh  # GPU 0：官方 Llama 3.2 1B base，128～64K
```

兩支都只測速。使用舊 25 篇中兩種 tokenizer 下皆超過 64K 的同一批 22 篇文章，
Qwen 的短 context 原始 trials 直接沿用，重新依這 22 篇彙總；原始實驗目錄保持唯讀。
合併後表格、完整 metrics、圖表及來源稽核的位置見 [64K 操作說明](docs/long64k_runs.md)。
