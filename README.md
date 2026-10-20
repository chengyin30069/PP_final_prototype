# Flash-Decoding T4 prototype

依照 [pp_final_spec.md](pp_final_spec.md) 實作的單卡 CUDA C++17 prototype。範圍為 Phase 0–5：Unsplit、Split-KV + stable merge、數值測試、LongBench 真實 Qwen QKV、方法比較、torch.compile、Qwen teacher-forced decode/E2E、因子分析及離線繪圖。Phase 6 的 RTX 3060 Ti 移植仍為 **planned**。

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

輸入／輸出是 contiguous FP16，累積與 partial m/l/p 為 FP32。支援 GQA、D=64/128、S>=1、非整除尾塊；effective N=min(requested N,S)。分區邊界為 `floor(S*i/N)`，因此沒有空分區。effective N=1 只執行一次 attention kernel；其餘執行 partial 與 stable merge 兩個 kernel，均使用目前 CUDA stream。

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

分析只納入已通過 correctness 的有效列，先做 per-sample trial median，再計算配對 speedup，最後跨樣本等權彙總。正式曲線採所有 N 共有的固定 sample cohort；各子集取同樣數量，若失敗造成不均再依原定 cohort_rank 取平衡集合。額外樣本保留在 `_samples.csv`，以 `in_aggregate_cohort` 區分；排除原因與集合見 `.cohorts.json` 和 raw status。缺少官方 sample ID 或必要 revision 的 LongBench 列不可進入正式圖。

最佳 Split 同時輸出：嚴格 argmin（相同值選較少 N）與延遲在最小值 2% 內的最少 N。2% 是使用者確認的實務選擇門檻，並非統計顯著性。Speedup 圖的 oracle-best 是先挑各 sample 最佳值再彙總的事後上界；Optimal Split 圖是各 N 跨樣本 median 的最佳值，兩者不等同線上 selector。

任何分析 group 都保留 GPU、shape、model、source、measurement mode、kernel version/hash 等 provenance，避免混合不同 kernel 或 sample 集合。`env.json` 另含 lockfile/config/source hashes、toolchain、GPU UUID 與 telemetry。

所有主要 CLI 的既存輸出預設拒絕覆蓋；只有明確加 `--overwrite` 才會覆寫。CSV、manifest、activation 與圖等產物預設 Git-ignored；最新實測記錄見 [T4 Phase 4–5](docs/t4_phase45.md)；先前 MVP 記錄見 [docs/experiment_notes.md](docs/experiment_notes.md)。

## 一支腳本跑完 T4 metrics

在 repo 根目錄執行：

```bash
# 完整矩陣：九個 S、五個 LongBench 子集、各五筆、128 decode steps、五次 trial
bash scripts/run_t4_metrics.sh --profile full --outdir results/runs/t4_full

# 相同 metric 類別，縮成四個 S、兩個子集各一筆、128 decode steps、三次 trial
bash scripts/run_t4_metrics.sh --profile quick --outdir results/runs/t4_quick

# 最短整合測試：S=512、兩筆樣本、四步 decode、兩次 trial
bash scripts/run_t4_metrics.sh --profile smoke --outdir results/runs/t4_smoke

# 中斷後驗證 source/config/GPU identity 及既有輸出 hashes，再接續
bash scripts/run_t4_metrics.sh --profile full --outdir results/runs/t4_full --resume
```

預設是 **full**；完整模型矩陣可能需要數小時，實際時間依 GPU、樣本可用性與編譯快取而變。Quick/smoke 仍執行所有 metric 類別，但不是 full 長度／樣本覆蓋。可透過 `--gpu 1` 選另一張實體 T4，子程序只會看見這張卡，使用 `cuda:0`。`--seq-lens`、`--subsets`、`--samples-per-subset`、`--generated-tokens`、`--trials`、`--n-split` 可明確覆寫設定；使用其他模型時也需指定該模型可用的 `--model-revision`。`--skip-tests` 是顯式略過測試，會寫入 run.json；預設會執行完整測試。

腳本依序執行 locked uv sync、環境與 extension build、pytest、固定 LongBench manifest、真實 capture、synthetic 與 dataset-backed Split sweep、eager/SDPA/custom method benchmark、Qwen A–D/H0–H3、所有分析及圖表。輸出集中在指定 run directory：

- `run.json`：完整命令、階段 exit code、耗時、GPU identity、source/config fingerprint、每個 artifact hash、各方法 status coverage 與 non-ok case 原因。
- `logs/`：每個階段的 stdout/stderr；長階段每 30 秒顯示進度。
- `manifests/`、`snapshots/`：該次實驗固定 token IDs、真實 QKV 及 index。
- `raw/`：tests.xml、synthetic/split/backends/llm CSV 與各自 env.json。
- `summary/`：sample-level、aggregate、cohort、interaction sample/trial/aggregate CSV。
- `figures/`：原三圖、heatmap/stage/coverage、method latency、decode throughput、prefill/TTFT/E2E、2×2 bar、combined speedup 與 interaction ratio。

既有 run directory 預設拒絕覆寫。`--resume` 只接受相同 source/config/GPU identity，並逐一驗證 output hash；成功階段直接沿用，失敗或不完整階段才重跑。若要改設定或程式碼，使用新目錄。`--stage-timeout-seconds` 可指定階段時間上限；預設不設限。中斷／timeout 會終止該階段的子程序群。

顯存不足、缺少真實長樣本、模型 position limit 與 FA2 不支援皆保留明確 skipped/unavailable。預期的 case skip 只有在產物列數完整且沒有 failed 時，才能視為階段執行完畢；數值失敗、缺少檔案或程式異常會讓最終命令回傳非零。即使某個量測階段失敗，仍盡可能跑完其他階段並保存診斷，不能把 script 完成等同所有方法皆可用。`phase5_factorial_observed` 與 coverage 揭露是否取得真正四格資料。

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

Compile scope 為 decode 的 **decoder layer + final norm/LM head 區域編譯**，`fullgraph=True,dynamic=True`，不使用 CUDA Graph；Inductor 設定 `emulate_precision_casts=True`，保留 eager 的中間 FP16 轉型點以控制模型數值誤差。Prefill、embedding 和 rotary table 計算保持 eager。區域函式可跨各層重用編譯圖，避免整個模型一次編譯的成本；各層 projection、post-RoPE Q/K、GQA、MLP、residual 與 norm 都是真實模型權重。四組使用相同 functional DynamicCache append 與全部 layout conversion；cache 長度真的成長，沒有用 padding/static KV 代替。

先以官方 Qwen 取得參考 greedy 序列，量測時四組以相同 token 序列 teacher-force 固定步數，關閉 EOS 提前停止；每步仍計算整個模型、LM head、argmax。這是 **teacher-forced model-only E2E**，包含 S−1 prefill 與 G 次 decode；排除 tokenization、輸入 H2D 及最後結果 CPU copies，不是自由生成或任務分數。首次 decode 的 KV 長度為 S，最後為 S+G−1；超出模型 position limit 明確 skipped。每份 env 保存參考 input/output token IDs 與 hash。

GPU Events 報 prefill、decode、ms/token、tokens/s、TTFT（prefill 加第一步 decode）、E2E；另報同步 wall E2E。為逐步驗證，量測過程保留 hidden/logits 至整段 decode 結束，再於計時外和官方模型比對，這些驗證輸出的保留會增加峰值顯存。

Attention gate 維持 `atol=rtol=0.02`。使用者另外確認模型 sanity gate：每 token 的 hidden **及** logits 相對 L2 誤差最大值 ≤0.005，cosine 最小值 ≥0.9999，且不得有非有限值。保留 max/mean absolute error、相對 L2、cosine 及 argmax 一致率；argmax 不作額外通過條件。CLI 可用 `--model-nrmse-tol` 與 `--model-cosine-min` 明確調整，raw 記錄門檻，不混合不同政策。

每個 compiled region 禁止 graph break 後 fallback。保存 FX node targets、自製 op node 數、實際 op call 數、profiler CUDA kernel 證據、graph count、額外 specialization 與穩態 trial 重編譯。初始 cache layout 與 grow 後 layout 可能產生不同 specialization，需在 warmup 完成；若 timed trial 仍重編譯，該 trial 標 unavailable。`compile_recompiles=max(graph_count−2,0)` 表示第一個 layer/head region 之外的額外 specialization，並非 runtime fallback 次數。

Cold-start 欄位只在第一次 generation 觸發新 graph 編譯時記錄該次 wall time（含正常推論與結果複製）；沒有新編譯時為 0。另保存所有 case 的 first-generation wall time、累積 backend compile milliseconds。Cold-start 是一次觀察，雖然列在各 trial 的 metadata，不可當成多次獨立 cold-start 測量。

Interaction 分別用 decode ms/token 與 E2E 計算 `(T_B*T_C)/(T_A*T_D)`；先對每 sample 彙總 trial median 再配對，跨樣本維持子集平衡與共同 cohort。保存 single/combined speedup、independence expectation、interaction ratio、三種絕對時間節省、sample 與 trial dispersion。未取得完整 A–D 時不產生虛構 interaction，圖中顯示 N/A。未做統計顯著性或 held-out selector 宣稱。

參考：[PyTorch custom op 與 FakeTensor](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html)、[uv PyTorch index 設定](https://docs.astral.sh/uv/guides/integration/pytorch/)、[Flash-Decoding](https://pytorch.org/blog/flash-decoding/)、[官方 LongBench 資料](https://huggingface.co/datasets/zai-org/LongBench)、[Qwen2.5 模型](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)。
