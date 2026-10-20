# Flash-Decoding T4 prototype

依照 [pp_final_spec.md](pp_final_spec.md) 實作的單卡 CUDA C++17 prototype。範圍為 Phase 0–3B MVP：Unsplit、Split-KV + stable merge、數值測試、synthetic sweep、LongBench 真實 Qwen QKV capture、配對分析及離線繪圖。Phase 4–6 的方法比較、torch.compile、模型生成 E2E 與 RTX 3060 Ti 移植均為 **planned**，目前沒有完成宣稱或替代 stub。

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

所有主要 CLI 的既存輸出預設拒絕覆蓋；只有明確加 `--overwrite` 才會覆寫。CSV、manifest、activation 與圖等產物預設 Git-ignored；實際驗證記錄見 [docs/experiment_notes.md](docs/experiment_notes.md)。

## 後續方法組合（planned）

Phase 4 會加入 eager/SDPA 替代 baseline、dispatcher/FakeTensor registration 與 torch.compile 實測；Phase 5 才加入 A/B/C/D 因子比較、SDPA prefill + custom decode hybrid、固定步數 Qwen E2E。這些 CLI 尚未實作，因此目前不提供會誤導為可執行的命令。官方 FA2 不列為 T4 MVP 必測，3060 Ti 最後才處理。

參考：[uv PyTorch index 設定](https://docs.astral.sh/uv/guides/integration/pytorch/)、[Flash-Decoding](https://pytorch.org/blog/flash-decoding/)、[官方 LongBench 資料](https://huggingface.co/datasets/zai-org/LongBench)、[Qwen2.5 模型](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)。
