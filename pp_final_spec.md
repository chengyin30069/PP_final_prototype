# Flash-Decoding：Context Length × KV Split 最佳化及方法組合效能實驗

> **文件定位：** 提供 Codex 直接照規格開發、測試、產出資料與繪圖的**單人 Prototype 實作標準**；不是多人分工、課程報告或研究成果宣稱。  
> **版本：** v1.2（2026-10-20）  
> **優先執行環境：** **單張 NVIDIA Tesla T4（Turing，`sm_75`，16 GB 標稱 VRAM）**，先在此設備完成所有核心功能、benchmark 與初步方法組合實驗；**RTX 3060 Ti（Ampere，`sm_86`，8 GB）一律留待後續移植／交叉驗證**。  
> **開發堆疊：** **uv** 管理 Python 專案／虛擬環境／lockfile；Python 3.11 + PyTorch；自行實作 CUDA C++17 Kernel；Python 做資料處理、correctness、benchmark、繪圖。  
> **主資料來源：** **LongBench v1** 的正式測試輸入。只使用它提供可重現的真實 Prompt／Context 工作負載；**不執行 LongBench 原始任務準確率評分，也不能把本專案結果稱作 LongBench accuracy/score**。  
> **狀態：** 待實作。本文件提及的最佳 Split、相對加速、加速是否疊加均是**待驗證問題**。

## 0. 給 Codex 的執行規則與驗收標準

1. **嚴格 T4-first：** 所有開發、編譯、debug、correctness、Context Length sweep、LongBench 樣本與 Performance Benchmark 先在單張 T4 完成。不要先針對 3060 Ti 調校，也不要依賴 Ampere-only Instruction。兩張 T4 先不做多 GPU 平行運算；使用 `CUDA_VISIBLE_DEVICES=0` 或實際可用的一張卡。
2. **使用 uv：** 所有 Python 依賴統一由 `pyproject.toml` + `uv.lock` 維護；所有指令使用 `uv sync`／`uv run`。不得以 `pip install`、conda 或 `requirements.txt` 當成正式環境管理流程。系統 NVIDIA driver／CUDA Toolkit（含 `nvcc`）仍為外部系統依賴，不要假裝 uv 自動安裝 GPU driver。
3. **自製 Kernel 的核心必須使用 CUDA C++：** 不能將 PyTorch SDPA、Triton Attention 或第三方 FlashAttention 包裝後稱為自製。現成方法只能作為獨立對照，或在語義正確、相容時組合使用。
4. **先正確再優化：** 先實作 Unsplit → Split + stable merge → Context/Split sweep → LongBench 實際樣本 benchmark → 現成方法及組合實驗 → LLM 整體推論 → 最後才安排 3060 Ti。
5. **資料來源分層且不可混淆：** 開發／單元測試可用 deterministic synthetic QKV；**正式結論**優先用 LongBench Prompt 並由真實 Qwen 前向傳播擷取 Q/K/V。若該長度無法產生真實 activations，可做 synthetic-shaped 補充掃描，但在 CSV/圖表明確標籤，不能偽稱 dataset-backed result。
6. **真實 benchmark 仍須數值正確：** 無須評估模型任務正確率，但必須驗證自製 Attention 結果與數值 oracle 一致；端到端模型整合時也應執行 logits／hidden states sanity checks。不同浮點運算次序可能造成微小數值差異，不可直接宣稱位元完全相同。
7. **公平比較與可重現：** 每個 case 保存可追蹤之原始試次、參數、資料集樣本 ID、Tensor 來源、環境版本及是否成功，不能填假數據、安靜 fallback 或把不支援項目算成 0。
8. **真正做「疊加」實驗：** 至少測試 `Split-KV × torch.compile` 四組成對配置，並分析 interaction；FlashAttention、SDPA 與自製 Split-KV 若是**互斥的同一段 Attention 實作**，不得把兩者加速比相乘宣稱同時使用，需用有效的 hybrid／替換設計再實測。
9. **Prototype 範圍：** 不實作 distributed training、Tensor Parallel、Multi-GPU inference，也**不納入 Quantization**。後者完全移出本版工作項目、對照表、驗收條件與依賴。
10. README 必須包含從一台全新 T4 環境開始的 uv setup、CUDA extension build、Dataset 準備、T4 快速 sweep、正式 sweep、圖表、方法組合與 smoke test 指令。未完成階段只標示 planned；不要產生虛假 stub 當作完成品。

### 0.1 MVP（第一個可交付原型）

- [ ] T4 上使用 `uv sync --locked` 建立可重現環境，`uv run ...` 可以編譯及匯入 CUDA extension。
- [ ] `flash_decode(q,k,v,n_split=N)` 正確支援 `N=1` 的單 kernel baseline，以及 `N>=2` 的 Split + stable merge；FP16 input，FP32 accumulate；支援 GQA、`D=64/128` 和任意尾塊。
- [ ] Q/K/V 相同時，全部有效 Split 通過 PyTorch FP32 oracle 的誤差檢查。
- [ ] T4 自動掃描 `S × N_split`，至少包括 `S=256...16384` 和 `N=1,2,4,8,16,32,64`，輸出 raw CSV、summary CSV、Latency/Speedup/Optimal Split 三種圖。
- [ ] `scripts/prepare_longbench.py` 可取得真實 LongBench v1 樣本、使用 Qwen tokenizer 做 Context Length 分桶，輸出**固定 manifest**，包含原始樣本 ID、prompt hash、token 數、修剪資訊與 dataset revision。
- [ ] 至少一組真實 LongBench Prompt 能完成 T4 前向傳播與 Q/K/V 擷取，並用這組 Q/K/V 成功執行多個 Split benchmark；優先覆蓋 512/2048/4096/8192，超長序列允許依 GPU 能力標 `skipped`。
- [ ] 任何一張圖都可從已儲存資料離線重建，作圖程序不依賴 GPU。

**MVP 完成後再做：** LongBench 全長度工作負載的樣本統計、現成 Attention 後端、`torch.compile` 四格因子實驗、Qwen decode-only/E2E、3060 Ti。

---

## 1. 研究目標、問題與假設

在 autoregressive decoding 中，一次通常只有一個 Query Token (`Lq=1`)，但會讀取長度 `S` 的 KV cache。如果按 `(B,Hq)` 分配 GPU 工作，CTA 數量可能很少。Flash-Decoding 將 KV sequence 切成 `N_split` 個 chunk，分別計算局部 attention，再用穩定 softmax 統計量合併，換取更多平行工作單元；相對地多出 partial result、merge 以及額外 kernel launch 的成本。

### 1.1 研究問題（RQ）

- **RQ1：Context Length 趨勢**：`S` 從 128 增至 32768 時，各固定 `N_split` 的 latency 與 speedup 如何變化？加速從哪個長度開始發生？
- **RQ2：最佳切分數**：每個 `S` 的 `N*(S)=argmin_N median(T(S,N))` 是多少？是否存在平台區與過度切分反而更慢的區間？
- **RQ3：跨 GPU 架構**：待 T4 研究完成後，在 3060 Ti 上重跑相同組態，最佳 `N*(S)` 與 crossover 點是否不同？需同時揭露其他系統性差異，不能將相關性直接宣稱為架構因果效應。
- **RQ4：與現成方法比較**：自製 Unsplit/Split 與 eager attention、PyTorch SDPA、可用的 FlashAttention backend 相比，在 kernel-only、decode-only 和完整生成流程是否有不同表現？
- **RQ5：最佳化是否疊加**：自製 Split-KV 與 `torch.compile`（或其他**合法、可組合**的執行流程最佳化）一起開啟時，效益是否高於單獨開啟？是互補、無交互作用、重疊抵消，還是負面交互作用？
- **RQ6（可選）：Split Selector**：用 shape 與 T4 硬體資訊建立啟發式最佳 Split，對未參與調參的 S 是否接近 empirical oracle？跨卡是否需要重新調校？

### 1.2 預期但不可預設的現象

- 長 Context 可能更需要沿 `S` 平行化，但不保證所有 head/batch 配置都會受益。
- 最佳 Split 可能不是最大值，而取決於 chunk 工作量、CTA 數量與 merge overhead。
- `torch.compile` 可能改善 Python/framework overhead，**不代表編譯器會重新最佳化不透明的自製 CUDA Kernel 本體**。
- 分別加速不同工作階段的技術，組合後不一定產生乘法式 speedup，仍須依 Amdahl's Law 與實測分析。

---

## 2. 優先硬體、uv 環境與模型

### 2.1 先使用單張 Tesla T4

| 項目 | 首要條件 |
|---|---|
| GPU | 單張 Tesla T4；Turing `sm_75`；16 GB 標稱 VRAM |
| 另一張 T4 | 可作重測／穩定性驗證；不做跨卡記憶體共享 |
| RTX 3060 Ti | **最後階段**才移植；Ampere `sm_86`；8 GB |
| 數值 | 兩張卡可共同支援的 FP16；累積與中間統計使用 FP32 |
| driver / CUDA | 啟動時讀取 `nvidia-smi`、`nvcc --version`、`torch.version.cuda`；不可假設 T4 driver 可支援最新 CUDA wheel |
| 官方 FlashAttention-2 | T4 `sm_75` 不在主線 FA2 的支援架構內；不得強制安裝成功與否當成專題失敗 |

T4 可能使用較舊 driver（例如某些環境是 535）。安裝 PyTorch 前先檢查 driver 能支援的 CUDA Runtime、實際 `nvcc` 版本，再選合適 wheel 與 Toolkit；**不要自動升級共享主機 driver**。`nvidia-smi` 的 CUDA Version 是 driver API 支援上限，不等於已安裝 `nvcc` 的版本。`TORCH_CUDA_ARCH_LIST=7.5` 作為 T4 編譯的預設設定。

### 2.2 Python 套件：uv 是唯一標準流程

- 固定 Python **3.11**。Repository 根目錄必須有 `pyproject.toml`、`.python-version` 與 `uv.lock`，`uv.lock` 在**成功解析且實測能使用**後提交版本控制。
- 基本依賴：`torch`、`numpy`、`pandas`、`matplotlib`、`pytest`、`pyyaml`、`huggingface-hub`、`transformers`、`datasets`（僅在需要時引入）。建置 CUDA extension 需系統 `nvcc`、C++ compiler 與 PyTorch headers。
- 建議先檢查 T4 driver／Toolkit 相容性。如果硬體環境類似 driver 535 + Toolkit 12.1/12.2，可優先嘗試官方 CUDA **12.1 wheel**（例如 `torch==2.5.1` 的 `cu121` 發行版），**但這是可選相容起點，不是無條件強制版本**。Codex 應確認實際可取得與可執行的組合後鎖定；不要默默退回 CPU wheel。
- `pyproject.toml` 對 PyTorch CUDA wheel 使用 uv 的 **explicit named index** 與 `[tool.uv.sources]`，避免以 `--index-url` 把全部依賴導向 PyTorch mirror。以下僅示意在決定 `cu121` 後的設定：

```toml
[project]
name = "flashdecoding-research"
version = "0.1.0"
requires-python = ">=3.11,<3.12"
dependencies = [
  "torch==2.5.1",
  "numpy>=1.26,<3",
  "pandas", "matplotlib", "pytest", "pyyaml",
  "huggingface-hub", "transformers", "datasets",
]

[tool.uv.sources]
torch = { index = "pytorch-cu121" }

[[tool.uv.index]]
name = "pytorch-cu121"
url = "https://download.pytorch.org/whl/cu121"
explicit = true
```

上述範例需由 Codex 根據**實機**驗證而非照貼就宣稱成功。若 `transformers` 與較舊 `torch` 版不相容，選擇相容的 transformers 發行版並註明；不要為了追新版讓 T4 CUDA 不能執行。

**必要 CLI：**

```bash
uv --version
nvidia-smi
nvcc --version
uv python pin 3.11
uv sync                   # 初次確定相容版本時建立 uv.lock
uv sync --locked          # 之後皆以 lockfile 重現
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=7.5 uv run python -m flashdecoding.env_check
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=7.5 uv run pytest -q
```

- 可以用 `torch.utils.cpp_extension.load` 以**受控的 JIT 建置入口**編譯本地 CUDA extension，避免初期被 build isolation 擋住；依賴仍全部經 uv 管理，JIT cache/編譯旗標與版本要記錄。若選 editable-package 建置亦可，但**不得同時保留兩套互相衝突的安裝方式**。
- 所有分析／繪圖腳本必須能在 CPU-only 主機使用已匯出 CSV，且不應因單純 import 就觸發 CUDA 編譯。
- `uv.lock`、`pyproject.toml` 和模型／資料集版本需寫入 `results/raw/<run_id>.env.json`（記錄檔 hash 或 revision）。

### 2.3 模型選擇

| 用途 | 模型 | Attention shape | 說明 |
|---|---|---|---|
| **主要／T4 first** | `Qwen/Qwen2.5-1.5B-Instruct` | `Hq=12,Hkv=2,D=128` | FP16；用於 LongBench 真實 Q/K/V 擷取及 E2E |
| 快速驗證 | `Qwen/Qwen2.5-0.5B-Instruct` | `Hq=14,Hkv=2,D=64` | 較低模型載入成本；快速 smoke test |
| 後續延伸 | `Qwen/Qwen2.5-3B-Instruct` | `Hq=16,Hkv=2,D=128` | 僅在 T4 顯存／時間許可時使用 |

首次下載後需從實際 `config.json` 驗證 head 數、head dimension、layer 數與 `max_position_embeddings`。**MVP 不要求大模型**：主要 Kernel sweep 的上限與模型 weights 分開管理，但 dataset-backed activations 必須真實取自選定模型。

---

## 3. CUDA Kernel API、數學與正確性

### 3.1 必須提供的 API

```python
from flashdecoding import flash_decode
out1 = flash_decode(q, k, v, n_split=1)
out8 = flash_decode(q, k, v, n_split=8)
```

```text
Q: [B, Hq, 1, D]
K: [B, Hkv, S, D]
V: [B, Hkv, S, D]
O: [B, Hq, 1, D]
Hq % Hkv == 0
kv_head = q_head // (Hq // Hkv)
scale = 1 / sqrt(D)
input/output: FP16
accumulate / partial statistics: FP32
layout: contiguous, D innermost
```

- 第一版支援 `D=64,128`、`S>=1` 與非 2 的次方的 S。
- `requested_n_split>S` 時以 `effective_n_split=min(requested_n_split,S)` 運行；保留兩個數值，禁止空的 split。
- `N=1` 呼叫**真正只使用單一 Attention Kernel** 的 Unsplit baseline，不能走 split + merge 路徑。
- `N>=2` 使用 Stage 1 partial attention + Stage 2 stable merge。Stage 間於相同 CUDA stream 執行；不包含隱藏的 PyTorch Attention fallback。
- 只實作 `Lq=1` decode（`S` 含當前 query 可注意到的 token）；不實作 projection、RoPE、prefill、backward 或 training。來自真實 Qwen 的 Q/K 應已套用對應的 RoPE。
- 對不支援的裝置、shape、dtype、stride 與輸入不一致情況明確報錯。

### 3.2 Online softmax 與數值穩定 Merge

Stage 1 的每個 `(b,hq,split_id)` 產生 FP32 partial：

```text
m_i = max_j(score_ij)
l_i = sum_j exp(score_ij - m_i)
p_i = sum_j [exp(score_ij - m_i) * v_ij]    # FP32[D]
```

Stage 2 合併：

```text
m   = max_i(m_i)
w_i = exp(m_i - m)
O   = (sum_i w_i * p_i) / (sum_i w_i * l_i)
```

- 不可平均不同 split 的 Softmax Output；必須包含最大值／分母修正。
- Scratch：`m:[B,Hq,N]`、`l:[B,Hq,N]`、`p:[B,Hq,N,D]`，全部 FP32；初期優先正確性。
- Stage 1 grid 先採 `B×Hq×effective_n_split` 個 CTA；Stage 2 先採 `B×Hq` 個 CTA。避免 race condition、越界及未初始化 scratch。
- 計時時 Stage 2、scratch 讀寫與所有必要 CUDA launch 均是總成本的一部分。

### 3.3 Correctness gate

- FP32 reference 在 PyTorch 中計算 `softmax((Q K^T) / sqrt(D)) V`，正確處理 GQA head mapping；再轉回 FP16 比較。
- 測 `S=[1,3,31,63,64,65,127,128,129,255,256,1023,1024,1025]`；`N=[1,2,3,4,8,16,32,64]`；`D=64/128`；`B=1/4`；`Hq/Hkv=12/2,16/2,8/8`。
- 測零向量、不同 seed、數值極端、尾塊、`N>S` 與非法 dtype／shape。
- 初期 FP16 容忍值 `atol=2e-2,rtol=2e-2`；保留 max/mean error 與 non-finite count。必要時以數值分析調整而非只放大閾值。
- 對每份真實 LongBench QKV snapshot 至少驗證 N=1 與一個 N>1；正式長度掃描以已通過 correctness 的 case 為準。**不測 benchmark 任務分數，不等於可以略過數值測試。**

---

## 4. Benchmark Dataset：LongBench v1（正式輸入標準）

### 4.1 為什麼選 LongBench？

- 使用來自已公開的長上下文 benchmark 的真實語言／文件輸入，並固定樣本、Tokenization 及修剪程序，讓 prompt 工作負載有來源可追溯。
- 優先測 **LongBench v1**：`qasper`、`hotpotqa`、`multi_news`、`gov_report`、`narrativeqa`（實際可取得的設定與夠長樣本為準）。可先用 `qasper + multi_news` 做 quick；正式至少取不同類型且已確認能取得的多個子集。
- **LongBench 官方的 `length` 欄位不等於 Qwen tokenizer 的 token 數**，必須自行 tokenization 後取得 `prompt_token_count`。
- 原始 LongBench benchmark 主用途是測模型長上下文理解；本專案**只借用 workload**，不進行 QA accuracy/summarization quality 評估，也不冒稱官方 LongBench leaderboard 結果。
- 如果原始 Hugging Face datasets loader 和新版 `datasets` 不相容，優先使用官方提供的 JSONL／資料壓縮包，經 `huggingface_hub` 下載並檢查 hash/revision；不要改成不明來源的替代資料，亦不要開啟不必要的 remote code execution。

官方來源：<https://github.com/THUDM/LongBench/tree/main/LongBench>；資料：<https://huggingface.co/datasets/THUDM/LongBench>（可能 redirect 至 `zai-org/LongBench`）。可選的額外長度控制資料集為 <https://github.com/NVIDIA/RULER>；**RULER 屬官方可重現的合成 benchmark，若採用必須與 LongBench 真實文本結果分開標示**。

### 4.2 Dataset manifest 的產生（必做）

實作 `scripts/prepare_longbench.py`：

1. 從**固定 HF revision / 官方資產版本**載入指定 LongBench v1 子集及樣本；不能只記 `main` 而不記 resolved commit SHA。
2. 依 LongBench 原始的 `context` / `input` 和官方公開 prompt formatting（可使用可重現且固定的本專案 template，但必須註明與官方 task prompt 不同）建立 `formatted_prompt`；Tokenize 使用**指定版本 Qwen2.5 tokenizer**，記錄 chat template 是否啟用。
3. 對目標 `S=[128,256,512,1024,2048,4096,8192,16384,32768]` 尋找長度足夠的真實樣本，以**固定的 truncation policy** 得到所需 token 長度。優先保留結尾問題、system tokens；可定義 `retain_tail`。必須記錄從原始 prompt 裁掉多少 token；不得靠 padding/repeat 隨意偽造長文件。
4. 固定抽樣種子（例如 `42`）、每個 length bucket 初期至少 `3` 個可用樣本，正式建議 `5–10` 個（依顯存／時間成本調整）；不夠就誠實記錄實際樣本數與 `insufficient_samples`，**不可複製同一筆冒充不同樣本**。
5. **清楚區分 `S` 定義**：本專案主軸 `S` 是某次 Decode Attention 實際可 attend 的 KV token 數。為取得真實 `S`，可先 prefill `S-1` 個 token，再用固定 decode token 產生包含當前 token 的 `K/V` 和 `Q`，使 `K/V.shape[-2] == S`。也可以用其他語義等價方法，但要記錄 `prefill_tokens`、`decode_tokens`、`observed_kv_tokens` 並在 gate 斷言等於目標 `S`。
6. 儲存 `data/manifests/longbench_v1_qwen25_1p5b.jsonl`；不要把 dataset 原文、私人下載憑證或無必要的大型 KV dumps 強制提交 Git。

Manifest 每筆至少包含：

```json
{
  "dataset": "LongBench-v1",
  "dataset_revision": "<resolved-hf-commit>",
  "subset": "qasper",
  "sample_id": "<official-_id>",
  "sample_key": "<stable-hash-of-dataset-subset-id-policy>",
  "prompt_sha256": "<hash-of-final-token-ids>",
  "tokenizer_id": "Qwen/Qwen2.5-1.5B-Instruct",
  "tokenizer_revision": "<resolved-commit>",
  "prompt_template_version": "v1",
  "truncation_policy": "retain_tail",
  "original_tokens": 10000,
  "target_seq_len": 8192,
  "observed_kv_tokens": 8192,
  "truncated_tokens": 1808,
  "seed": 42,
  "status": "ok"
}
```

樣本資訊必須與真正保存／產生的 token IDs 對應；不能只輸出 metadata 卻無法還原 Prompt。可另存 token IDs（壓縮的本地檔）及 hash，搭配重建腳本。

### 4.3 真實 Attention Q/K/V 擷取（正式效能測試優先使用）

**資料集有公信力，不代表把 QKV 隨機生出來就變成有公信力的推論 workload。** 因此至少需要一條可重現的 Activation Capture 路徑：

1. 在 T4 載入 `Qwen2.5-1.5B-Instruct` FP16，從 manifest 取固定 Prompt IDs。Prefill 的模型或 attention backend 可用相容的官方方法，**prefill 不計入 kernel-only latency**，但 E2E 必須計入。
2. 在指定 decoder layer（預設選中間一層，也可選 early/middle/late）取得 **RoPE 後的 Q/K**、對應 V 與當次 decode 的 token；直接從實際 cache 或 Attention 呼叫邊界擷取。不可把 RoPE 前的 Q 和 RoPE 後的 K 混用，也不可因 `use_cache`／mask 不同而悄悄改變語義。
3. 整理成 `Q=[B,Hq,1,D]`、`K/V=[B,Hkv,S,D]`，確認 contiguous、FP16、GQA head mapping。確認相同 QKV 經 PyTorch oracle、自製 Unsplit、Split 得到容許誤差內的同一結果。
4. 可以一次捕捉一個 prompt、一層 QKV 後反覆執行所有 N 以降低 VRAM／磁碟成本；**每個 S/N、method 都要對同一筆 QKV 配對比較**。可只存臨時 activations，持久化 hash/shape/meta；重建能成功即可。
5. 如 16K／32K 的 T4 prefill 遇到 OOM／backend 不支援，可以先做 512–8192 的 dataset-backed 實驗，再使用明確標記的 `synthetic-shape` 補上較長 S；不得偷換資料來源或在同一條未標註的曲線混用。

**測試分類：**

| `input_source` | 訊號內容 | 可以宣稱什麼 |
|---|---|---|
| `synthetic_test` | 固定 seed 的人工 QKV | 正確性、Debug、初步 shape scaling；**不是 LongBench 實際推論實測** |
| `longbench_qkv` | LongBench Prompt 經 Qwen 前向傳播取得 Q/K/V | Dataset-backed decode-attention kernel latency / shape comparison |
| `longbench_e2e` | LongBench Prompt 實際跑 Qwen prefill + decode | Dataset-backed model-level time / tokens/s；不評 task accuracy |

---

## 5. 核心實驗：Context Length × Split 的效能趨勢

### 5.1 主要掃描矩陣

```yaml
device: "cuda:0"             # CUDA_VISIBLE_DEVICES=0 指向 T4
model: "Qwen/Qwen2.5-1.5B-Instruct"
input_source: "longbench_qkv" # 研究用；synthetic_test 僅供開發與補充
batch: 1
heads_q: 12
heads_kv: 2
head_dim: 128
dtype: "fp16"
seed: 42
seq_lens: [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
splits: [1, 2, 4, 8, 16, 32, 64, 128]
warmup: 50
repeats: 200
trials: 5
measurement: "cuda_event"
```

- **Quick debug**：`S=[256,512,1024,2048,4096,8192]`、`N=[1,2,4,8,16,32,64]`。在真實 QKV capture 還沒完成前，明確用 `--input-source synthetic_test`。
- **Dataset quick**：`S=[512,2048,4096,8192]`，每桶先 1–3 個 LongBench 樣本，直接檢查取樣、capture、benchmark、summarize、plot 的端到端可行性。
- **Dataset full**：盡量覆蓋上述 `S` 全集，每桶目標 5–10 筆固定樣本；不足則標註。T4 實測失敗的 Context 不能偷偷刪除或編造數據。
- **Additional controls（正式實驗後）**：`B=4/8`、`Hq/Hkv=16/2 或 8/8`、`D=64`、非 power-of-two splits `3/6/12/24`；不是 MVP 的大笛卡兒積。

### 5.2 必須量測與保存的指標

在**同一 GPU、同一資料樣本、同一 S、shape、dtype、量測模式**下：

1. `total_latency_us`：Unsplit one-kernel 或 Split two-stage **完整必要 GPU 路徑**，包含 Stage 2 merge。
2. `stage1_latency_us`、`stage2_latency_us`：用來解釋 launch／merge 成本；個別 Event sum 可能不等於單次 total Event，需保存兩者。
3. `speedup_vs_unsplit(S,N,sample) = median(T_unsplit) / median(T_split)`；每個 sample 自己配對。
4. `best_split_per_sample(S)`：在同一樣本的全部有效 N 中，挑 median latency 最小的 N；並列或差距在噪音內優先較少 Split。
5. `best_split_aggregated(S)`：先對各個有效樣本做**等權重**彙總（例如各 N 的 per-sample median 再求跨樣本 median），再找最小 N；不可因某個子集樣本較多就默默改變權重。也儲存每個 N 的 sample-count、IQR 等。
6. `best_speedup(S)`：候選中的事後 empirical best（oracle），**不是線上 selector**。正式結論以 held-out 確認降低 winner's curse。
7. `chunk_tokens_min/max`、requested/effective N、`scratch_bytes`、峰值顯存、error、GPU metadata、來源 manifest/hash、run order。

除了 Kernel-only，後續 model-level 必須另外測 `prefill latency`、`decode-only ms/token`、`decode tokens/s`、`TTFT` 與 `E2E total`；不可直接把 kernel microbenchmark speedup 當成模型 speedup。

### 5.3 必出圖表（從 CSV 離線產生）

| 圖 | x 軸 | y 軸 | 說明 |
|---|---|---|---|
| **A. Latency vs Context** | `S`（log2） | µs | 各固定 Split 全曲線；同一 input_source，LongBench 結果跨樣本統計 |
| **B. Speedup vs Context** | `S`（log2） | 相對 Unsplit 倍數 | 固定 N，加上明確標註的 `oracle-best`；`y=1` 基準線 |
| **C. Optimal Split vs Context** | `S`（log2） | `N_split`（離散階梯） | 各 S 的 aggregation best；有多 GPU 時才加入跨架構線 |
| **D. Latency Heatmap** | `S` | N | Speedup 或 µs；缺失為 N/A，非零填補 |
| **E. Stage Breakdown** | N | Stage1 / Merge / Total | 找出切分太多時的 overhead |
| **F. Dataset Coverage** | S | 有效樣本數 | 讓真正長上下文覆蓋率一目了然；標示截斷比例 |

- Figure A/B/C **必做**，D/E/F 建議在 dataset full 階段完成。所有圖包含 GPU UUID 或可識別 GPU、dtype、B/Hq/Hkv/D、sample count、input source、timestamp、Git commit、測量模式。
- `longbench_qkv`、`synthetic_test`、`longbench_e2e` 不得混成同一條曲線且不加註；可分 panel 對照。
- 缺 S/N 直接斷線／N/A；不插值假造測量數據。近似持平要用試次波動／error bar 解釋。

### 5.4 CUDA 計時與性能控制

- 預設 `torch.cuda.Event(enable_timing=True)`，採 steady-state：事先分配／重用 output 與 scratch、warmup 後重複；不要拿 Python 非同步呼叫時間當 GPU latency。
- `warmup=50, repeats=200, trials=5` 為起點；每次 trial 應保留獨立估計（Event 包覆 repeats，再除 repeats），短 kernel 可增大 repeats。保留 median、p10、p90、IQR、樣本數。
- `cuda_graph` 是另一種**獨立標註的模式**；只有在能完整 replay 正確必要 kernel sequence，且所有比較方法皆有公平對應版本時才比較。不可把 Graph/no Graph 混用。
- 每個 N 在固定 QKV 上交錯或亂數化執行，記錄 `run_order`、power/clocks/temp（可取得時）；避免 T4 共用機器被其他 job 干擾。
- VRAM 先估計後執行；OOM、backend 不支援、capture 失敗皆須寫 `skipped` / `unavailable` / `failed` 和原因，不能使整批數據默默消失。
- 量測不能偷排除 Stage 2、Data Layout Convert 或必要 copy。如果所有 method 都能共用同一輸入 Layout，Kernel-only 盡量預先做 layout 準備；E2E 必須包含真正推論所需 layout convert 成本。
- 同一 Prompt/S/N 的競爭方法必須用相同 KV，否則不能做配對 speedup。新方法首次執行時的 compilation／warmup 與穩態延遲分開報告。

---

## 6. Method Baselines 與「疊加效益」實驗（T4 完成 MVP 後）

### 6.1 必須先劃清可組合與互斥的方法

| 方法 | T4 規劃 | 與自製 Split-KV 的關係 |
|---|---|---|
| PyTorch eager Attention | 可做慢速正確／性能 baseline（長 S 若 OOM 則 N/A） | **同一 Attention 計算的替代方法** |
| PyTorch `scaled_dot_product_attention` (SDPA) | 必做；記錄實際 dispatcher 選擇與 backend support | **同一 Attention 計算的替代方法**，不可當作和自製 Split 同時跑同一層兩次 |
| 官方 FlashAttention-2 | 主線通常不支援 T4 `sm_75` | T4 `unavailable`，不要嘗試冒用 3060 Ti 結果；移植階段再測 |
| 第三方 Turing Attention backend | 有相容且正確的 decode API 才可選做 | 先標明獨立變體及來源版本；不可預設可用 |
| `torch.compile` | 嘗試編譯模型剩餘運算與 custom op 周邊圖 | **可與自製 Split 同時啟用**，但實際是否能同時加速要看 graph breaks/fusion/launch overhead |
| Prefill backend（例如 SDPA） + 自製 Decode Split-KV | Phase 6 真實模型整合 | **合法的 pipeline hybrid**：Prefill 與 Decode 是不同執行階段，可分別選 backend |

尤其不可寫 `FlashAttention + Flash-Decoding = speedup_A * speedup_B`：兩者是 Attention 家族的實作，若要在同一個 decode kernel 內真正融合，必須另外實作可驗證的分 chunk FA-style kernel（不是本 MVP）。**本版堆疊研究以 `torch.compile × Split-KV` 和 Prefill/Decode Hybrid 為核心。**

### 6.2 `torch.compile × Split-KV`：2 × 2 配對因子實驗（必做）

在**同一 T4、同一 FP16 模型、相同 LongBench sample、相同 token 序列與快取策略**下比較：

| 配置代碼 | 自製 Split-KV | `torch.compile` | 角色 |
|---|---|---|---|
| **A** | Off，使用**指定且鎖定的同一基準 Attention backend** | Off | Reference |
| **B** | On | Off | 單獨 Split 效益 |
| **C** | Off，與 A 使用同 backend | On | 單獨 Compile 效益 |
| **D** | On | On | 實際組合效益 |

- **最重要的前提：** A/C 必須採同一非自製基準路徑（例如 SDPA），B/D 必須採同一自製 Split 路徑（選定固定 N 或同一 heuristic）。所有其他處理一致。不能 A 是 eager、C 卻改成另一個 attention backend 而仍將差異全歸因於編譯。
- PyTorch custom CUDA op 須有 PyTorch dispatcher 註冊與 FakeTensor/meta implementation（例如 `torch.library.register_fake`），使 `torch.compile` 可以把它當作可辨識的 op；**不代表自製 CUDA body 被 Inductor 重新最佳化**。必須測試是否 graph break、是否重編譯、編譯後是否仍呼叫同一 kernel。
- `A/B/C/D` 的 GPU steady-state latency，主報 `decode-only latency/token`，次報 `E2E generation time`；另保留 TTFT 與 compile cold-start 成本。
- 計算：

```text
T_A, T_B, T_C, T_D：四組相同工作負載的穩態延遲，越小越好
speedup_split   = T_A / T_B
speedup_compile = T_A / T_C
speedup_combined= T_A / T_D
expected_if_independent = speedup_split * speedup_compile
interaction_ratio = speedup_combined / expected_if_independent
                  = (T_B * T_C) / (T_A * T_D)
```

  `interaction_ratio>1` 表示相對**乘法式獨立效應模型**有正向交互作用，`=1` 近似獨立，`<1` 表示效益重疊或有負向交互作用；**這不是統計顯著性判斷**。必須附上多次 trial 的 dispersion／信賴區間，並同時報告絕對時間節省 `T_A-T_B`、`T_A-T_C`、`T_A-T_D`。
- 若 D 因 graph breaks 或 backend limitation 無法實現，需如實標 `unavailable`，**不得宣稱組合加速已成立**。
- 可以額外測 `N=1` 自製 Unsplit × compile，藉此把「自製 Split 演算法」和「換用自製 CUDA op」兩件事拆得更乾淨；正式進階分析推薦將它作為第二組同族因子對照。

### 6.3 Pipeline hybrid：SDPA Prefill + Custom Split Decode（必做於 E2E 階段）

至少比較：

- H0：Prefill=SDPA、Decode=SDPA。
- H1：Prefill=SDPA、Decode=自製 Split-KV。
- H2：H0 再啟用 `torch.compile`（有相容性才測）。
- H3：H1 再啟用 `torch.compile`（有相容性才測）。

**為何這是合法組合：** SDPA Prefill 與自製 Flash-Decoding 分別執行不同序列階段，不是在同一步 Decode 重複計算 Attention。需記錄 prefill 與 decode backend switch 的實作、可能發生的 layout conversion，以及完整輸出比較。

### 6.4 Method 比較輸出與圖表

- 對同一 LongBench workload，繪製 `latency_vs_context_by_method`、`decode_tokens_per_second_vs_context`、`combined_speedup_vs_context`。
- 另產生 **2×2 A/B/C/D 的分組長條圖**與 **`interaction_ratio_vs_context` 曲線**（樣本多時用分桶 median + dispersion）。
- 不支援 method 就 N/A；數值參考只用正確的同形狀／同 dtype／同一模型對照。採相同 API 時檢查並註明實際後端；SDPA auto-dispatch 若選了不同 backend，不能把名義 `SDPA` 當單一固定演算法。
- 官方 FA2 不在 T4 MVP 的必測範圍；只有將來 3060 Ti 確認相容後才加成獨立替代 method 比較，不強求與自製 Split 疊加。

---

## 7. 數據格式與產出規格

### 7.1 原始資料：每個 sample × S × N × method × trial 一列

`results/raw/<run_id>.csv` 最少包含：

```csv
run_id,timestamp,git_commit,device_id,gpu_name,gpu_uuid,sm_count,compute_capability,driver_version,cuda_runtime,pytorch_version,torch_compile,compile_graph_breaks,measurement_mode,input_source,dataset_name,dataset_revision,dataset_subset,sample_id,sample_key,prompt_sha256,tokenizer_revision,truncation_policy,original_tokens,target_seq_len,observed_kv_tokens,layer_index,model_id,model_revision,algorithm,backend,backend_actual,batch,heads_q,heads_kv,head_dim,dtype,requested_n_split,effective_n_split,chunk_tokens_min,chunk_tokens_max,trial,run_order,warmup,repeats,total_latency_us,stage1_latency_us,stage2_latency_us,scratch_bytes,peak_allocated_bytes,max_abs_error,mean_abs_error,valid,status,skip_reason
```

- 端到端實驗可用 `results/raw/<run_id>_llm.csv` 的額外欄位：`variant(A/B/C/D/H0/H1/H2/H3)`、`prefill_backend`、`decode_backend`、`prompt_tokens`、`generated_tokens`、`prefill_latency_ms`、`decode_latency_ms`、`decode_ms_per_token`、`tokens_per_second`、`e2e_latency_ms`、`compile_cold_start_ms`。
- `status = ok|skipped|failed|unavailable`。`valid` 只代表已做 correctness 且通過；未測時不能填 `true`。
- `env.json` 必須記錄 uv.lock hash、toolchain、CUDA 編譯旗標、CUDA Extension 版本／hash、dataset manifest hash、GPU UUID 與 clock/power（如可讀）、模型／tokenizer resolved revision。
- 若 `sample_id` 缺失且 `input_source=longbench_qkv`，視為無法追溯，**不可納入正式 aggregated plots**。

### 7.2 摘要、配對與畫圖

- 第一層：同一 sample/method/S/N 下彙總 trials，保留 median、p10、p90、IQR 與 trial count。
- 第二層：同一 S/N/method 下依固定 sample list 彙總 sample-level median，提供樣本數與分布；**speedup 先配對計算，不可任意以不同樣本集合的平均值相除**。
- 畫出固定 Split、oracle best、method 對照、組合效益；每份 summary 標示 `input_source`、measurement mode、GPU、model revision、sample cohort。
- 實驗改了 chunk size、warp/tile 或其他 kernel tuning，一定要改版本欄位，不能把不同 kernel 的數據混成單一候選集合。

---

## 8. Repository 規劃與 CLI 合約

```text
flash-decoding-project/
├── spec.md
├── README.md
├── pyproject.toml
├── uv.lock                     # 首次 uv sync 成功後建立並提交
├── .python-version             # 3.11
├── .gitignore                  # .venv / result dumps / caches / weights
├── csrc/
│   ├── attention_unsplit.cu
│   ├── attention_split.cu
│   ├── attention_merge.cu
│   ├── bindings.cpp
│   └── kernels.cuh
├── flashdecoding/
│   ├── __init__.py
│   ├── build.py                 # 唯一 CUDA extension 入口；JIT 或一致的 build 方案
│   ├── env_check.py
│   ├── reference.py
│   ├── capture.py               # LongBench → real Q/K/V
│   └── split_policy.py          # optional
├── data/
│   └── manifests/
├── tests/
│   ├── test_correctness.py
│   ├── test_gqa.py
│   ├── test_tail_chunks.py
│   ├── test_manifest.py
│   ├── test_capture.py
│   └── test_analysis.py
├── benchmarks/
│   ├── bench_kernel.py
│   ├── bench_backends.py         # post-MVP
│   ├── bench_llm.py              # post-MVP
│   └── configs/
│       ├── synthetic_quick.yaml
│       ├── longbench_quick.yaml
│       └── longbench_full.yaml
├── scripts/
│   ├── prepare_longbench.py
│   ├── capture_longbench_qkv.py
│   ├── summarize.py
│   ├── plot_context_sweep.py
│   ├── plot_method_interaction.py # post-MVP
│   └── compare_gpus.py           # T4 完成後才需要
├── results/
│   ├── raw/
│   ├── summary/
│   └── figures/
└── docs/
    └── experiment_notes.md
```

### 8.1 指令必須有實際對應 CLI 參數

```bash
# 一、T4 環境與 CUDA；所有 Python 都由 uv run 執行
uv sync --locked
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=7.5 uv run python -m flashdecoding.env_check
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=7.5 uv run pytest -q tests/

# 二、開發期 synthetic QKV smoke-sweep（只能標註 synthetic_test）
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=7.5 uv run python benchmarks/bench_kernel.py \
  --device cuda:0 --preset synthetic_quick --input-source synthetic_test \
  --out results/raw/t4_synthetic_quick.csv

# 三、LongBench 官方樣本：準備 tokenized manifest
uv run python scripts/prepare_longbench.py \
  --dataset longbench-v1 --subsets qasper multi_news \
  --model Qwen/Qwen2.5-1.5B-Instruct --seed 42 \
  --seq-lens 512 2048 4096 8192 \
  --out data/manifests/longbench_v1_qwen25_1p5b.jsonl

# 四、從指定 Manifest 擷取真實 Q/K/V，輸出可還原的 snapshot index
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=7.5 uv run python scripts/capture_longbench_qkv.py \
  --manifest data/manifests/longbench_v1_qwen25_1p5b.jsonl \
  --device cuda:0 --layer middle --out-index data/manifests/qkv_snapshots.jsonl

# 五、同一 QKV snapshot 上對照各種 KV Split
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=7.5 uv run python benchmarks/bench_kernel.py \
  --device cuda:0 --preset longbench_quick --input-source longbench_qkv \
  --snapshot-index data/manifests/qkv_snapshots.jsonl \
  --out results/raw/t4_longbench_quick.csv

# 六、在不需要 GPU 的環境離線產生分析與圖表
uv run python scripts/summarize.py \
  --input results/raw/t4_longbench_quick.csv \
  --out results/summary/t4_longbench_quick_summary.csv
uv run python scripts/plot_context_sweep.py \
  --input results/summary/t4_longbench_quick_summary.csv \
  --outdir results/figures

# 七、後續才啟用（必須可真正執行並標記各個變體）
CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/bench_llm.py \
  --manifest data/manifests/longbench_v1_qwen25_1p5b.jsonl \
  --variants A B C D H0 H1 H2 H3 --out results/raw/t4_llm_methods.csv
```

- `--out` 存在時預設拒絕覆蓋，明確指定 `--overwrite` 才允許。失敗 case 必須保留 skip row 和原因。
- `prepare_longbench.py`、`summarize.py`、`plot_context_sweep.py` 可在 CPU-only 執行；不要在 import 時觸發 CUDA JIT。
- `--preset` 由 YAML 提供 defaults，CLI 顯式旗標覆蓋；但 dataset-backed 的實際 S 與 manifest 必須核對一致。
- 如果選擇不永久保存 QKV Tensor，可讓 `capture_longbench_qkv.py` 建立可重現的 capture recipe/index，benchmark 開始時 on-demand capture；CLI 語義和紀錄欄位維持相同。**不允許生成 index 但從來沒有真正捕捉 Q/K/V 就填 `longbench_qkv`。**

---

## 9. 實作順序（T4-first；每階段有驗收 Gate）

### Phase 0 — uv + T4 toolchain（P0）

- `pyproject.toml`、`.python-version`、`uv.lock`、extension 建置、`env_check.py`、README 起始環境說明。
- **Gate：** 單張 T4 有可用 CUDA、可 compile `sm_75` extension、`uv run` 可以匯入 extension；無 GPU 時只能寫測試／文件，**不能宣稱 T4 通過**。

### Phase 1 — 自製 Unsplit CUDA Attention（P0）

- FP32 oracle、`n_split=1` kernel、GQA、layout/tail/error 檢查與 unit tests。
- **Gate：** T4 上 FP16 `D=64/128`、odd S 和多種 GQA 組合通過。

### Phase 2 — Split-KV + Merge（P0）

- Stage1 的 partial m/l/p、Stage2 stable merge、scratch 管理、`flash_decode(...,N)`。
- **Gate：** N=1/2/4/8/16/32/64 及尾塊 case 的 correctness；禁止偷偷以 PyTorch SDPA 取代自製 kernel。

### Phase 3A — Synthetic shape sweep 管線（P0）

- `bench_kernel`、CSV、summary、Latency/Speedup/Best-Split 圖、T4 metadata。
- **Gate：** `synthetic_test` quick 命令確實生成可重畫的圖；此階段結論只能標作 Synthetic QKV profiling。

### Phase 3B — LongBench 真實 workload 的 MVP（P0，主要原型完成點）

- 準備官方 dataset manifest、固定 Qwen tokenizer、真實 Qwen Q/K/V capture、LongBench kernel sweep；圖表帶資料來源標籤。
- **Gate：** 在 T4 上至少一個 LongBench sample / S / layer 能從 Prompt → capture → FP32 oracle → 各 Split → CSV → 圖成功；對多個 S（優先 512/2048/4096/8192）重複，若缺長序列需列出原因。**到此完成 Prototype 的主要可交付物。**

### Phase 4 — T4 method baseline 與 `torch.compile` 可組合性（P1）

- Kernel-only SDPA/eager baseline，驗證實際 backend；增加自製 custom op 的 dispatcher+FakeTensor registration，使 `torch.compile` 能看到它；測 graph break/重編譯。
- **Gate：** 對每種可用 method 的同一 QKV 產生公平 latency 表；明確列出 T4 不支援的 FA2；`torch.compile` 能否與 custom op 使用必須有實測結果而非假設。

### Phase 5 — Qwen E2E + 因子組合實驗（P1）

- Qwen 真實推論（Prefill SDPA、Decode SDPA/custom）、固定 LongBench Token IDs、decode-only/TTFT/E2E 分析；測 A/B/C/D 與 H0/H1/H2/H3 的合法配置。
- **Gate：** 對相同 prompt/generation steps 的配對比較得到 `T_A,T_B,T_C,T_D`（若有 N/A 則如實顯示）；產生 `interaction_ratio` 與不同 S 的曲線，檢驗 output/logits numerical agreement。

### Phase 6 — RTX 3060 Ti 移植與跨架構比較（P2，**最後才做**）

- 將**相同 Git commit、manifest、QKV snapshot 產生規則、測量模式、Split 候選、dtype**移到 RTX 3060 Ti 重跑；不需將 T4 的 QKV 二進位直接搬到另一張卡，可由相同 prompt+模型版本重建並檢查 hash/數值偏差。
- 在 3060 Ti 上新增**官方 FA2 若支援**的獨立 baseline；對同一 workload 比較兩卡各自的 `best_split(S)`、相對 unsplit speedup、context crossover。
- **Gate：** 完成 T4 和 3060 Ti 上具有可追溯版本／shape／dataset 的對應結果，能描述差異而不把所有差異一概歸因於 GPU 架構。

---

## 10. 正式實驗要控制／記錄的變因

| 類別 | MVP 設定 | 延伸研究／控制重點 |
|---|---|---|
| **GPU** | T4 單卡 | 3060 Ti **最後**加入；同版 kernel、相同 shape/條件，分別記錄 clocks/power |
| **資料集** | LongBench v1 固定 revision | 子集比例、sample ID、tokenizer、template、修剪位置、prompt hash |
| **Tensor 真實性** | LongBench 真實 QKV；synthetic 僅測試 | 保留 layer/activation source，不同 source 不能混線 |
| **Context** | 128–32768 盡量覆蓋 | 確認是否有足夠真實長文本與 T4 prefill 能力；失敗照記 |
| **Split** | 1/2/4/8/16/32/64/128 | 3/6/12/24 與 heuristic；記錄 requested/effective |
| **Batch / Heads** | 1、12/2、D128 | B4/B8、16/2、8/8、D64，固定其他條件分層測 |
| **Precision** | FP16 I/O + FP32 accumulate | 兩 GPU 使用同 dtype，validation 存誤差 |
| **Kernel tune** | 固定 CTA/warp/tile 參數 | 各 kernel 版本、scratch/layout changes 要分組紀錄 |
| **Methods** | 自製 Unsplit/Split | eager、SDPA、T4 可用版本、`torch.compile`、合法 hybrid |
| **Measurement** | CUDA Event steady-state | CUDA Graph 另列；warmup/repeats/trials、試次交錯 |
| **Model** | Qwen2.5-1.5B FP16 | 一樣 model revision、token IDs、prefill/decode backend、KV dtype |
| **Generation** | 固定 128 個 decode steps（可調） | **關閉 EOS 提前停止**或改成固定步數，確保各方法工作量一樣；固定 RNG 與 sampling policy |

正式比較注意：

- Attention-only、decode-only、E2E 是三種不同結果；decode latency 不包含 Prefill，而 E2E 必須含 Prefill 與 generation。
- 不以 dataset 名聲取代公平的測試流程。**採用 LongBench 只讓輸入有公認來源，不直接保證自製 kernel 比其他方法更快。**
- 不將 `oracle-best` 的每 S 最佳值當成已實作的自動 selector；未見資料以 held-out S 驗證之前是 upper-bound 式比較。
- 不能在 E2E 測試讓不同 backend 生成不同數量 token 後直接比總生成秒數；需要固定 decode 步數／工作量，或明確記錄差異。
- 使用 `torch.compile` 時保留 compile cost、graph breaks、recompiles。steady state / cold start 分開；無法編譯某後端就 N/A。
- 若套件支援的 backend 不明確，使用官方 API 強制／查驗 backend，若不成功需標記；不得把不同 backend 的變動當作同一因素。

---

## 11. Codex 驗收情境

### Scenario A — T4 + uv smoke test

1. `uv sync --locked` 安裝 lockfile 定義的 CUDA-compatible torch 等依賴。
2. 在 T4 編譯 `sm_75` kernel；`uv run pytest` 驗證 `S=129`、`N=1/2/4/8/16` 的 correctness。
3. `uv run python -m flashdecoding.env_check` 顯示 driver/Toolkit/PyTorch/torch CUDA/UUID 等實際值。
4. 所有檢測缺失／失敗要有清楚失敗原因，不能直接印 PASS。

### Scenario B — Context sweep（初期 synthetic）

1. 使用單張 T4 跑 `synthetic_quick`，輸出每個 `(S,N,trial)` CSV。
2. 產出 latency / speedup / optimal N 圖，N=1 speedup 為 1×，每個 S 的 empirical best 至少與 N=1 同速或更快（按數學定義）。
3. 在無 GPU 的環境從 CSV 重建相同 summary / plots；圖標明 `synthetic_test`。

### Scenario C — LongBench 真實 QKV（Prototype Gate）

1. 使用 LongBench 官方真實輸入、固定 sample IDs、固定 Qwen tokenizer/template，產生 manifest。
2. 在 T4 對至少一筆 LongBench Prompt 完成 Prefill/Decode，取出真實 RoPE 後 Q/K/V。
3. 相同 QKV 連跑多個 N 並通過 correctness，產生 `longbench_qkv` 的 S×N 測試結果與圖。
4. 結果可追到 LongBench revision、sample ID、token hash、model revision；缺乏樣本／OOM 應具體記錄。

### Scenario D — 組合效益（Post-MVP）

1. 用相同 LongBench Token IDs 執行 A/B/C/D 四配置，條件一致且有實際 backend 註記。
2. 儲存 decode-only 與 E2E timing，再算 single/combined speedup、independence expectation 和 interaction ratio。
3. 畫出 `combined_speedup_vs_context` 與 `interaction_ratio_vs_context`；不能憑空將 Split-KV 與互斥的 FA2 速率相乘。
4. 如 `torch.compile` 造成 graph break／未真正被使用，須顯示限制，不能宣稱「組合成功」。

### Scenario E — 3060 Ti（最後階段）

1. 重用 T4 的同版程式／資料準備規則，在 3060 Ti 執行同一 context split matrix。
2. 在各卡上分別比較 `best_split(S)`、`speedup_vs_unsplit(S)`、測量穩定性；官方 FA2 只在相容卡單獨測。
3. 清楚呈現可能的 driver、compiler、時脈／功耗、VRAM 及參考 backend 差異。

---

## 12. 參考資料（Codex 實作須先查相容性）

- Flash-Decoding 原始說明：<https://pytorch.org/blog/flash-decoding/>。
- FlashAttention 與 Online Softmax：<https://arxiv.org/abs/2205.14135>；FlashAttention-2：<https://arxiv.org/abs/2307.08691>。
- 官方 FlashAttention 實作及 GPU 支援：<https://github.com/Dao-AILab/flash-attention>；Turing port（僅供研究可用性）：<https://github.com/ssiu/flash-attention-turing>。
- PyTorch SDPA API：<https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html>。
- PyTorch Custom C++/CUDA Op 與 `torch.compile` integration：<https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html>。
- uv 的 PyTorch 指引：<https://docs.astral.sh/uv/guides/integration/pytorch/>。
- LongBench v1 官方說明／Dataset：<https://github.com/THUDM/LongBench/tree/main/LongBench>；<https://huggingface.co/datasets/THUDM/LongBench>。
- RULER（選用、受控長度）：<https://github.com/NVIDIA/RULER>。
- Qwen2.5-1.5B-Instruct：<https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct>。
- Hugging Face AttentionInterface：<https://huggingface.co/docs/transformers/attention_interface>（需留意 custom mask 與 Decode 路徑）。

---

## 13. 本次 v1.2 更動摘要

1. Python 改由 **uv + `uv.lock`** 唯一管理，不再使用 `pip install` / `requirements.txt` 作為主流程。
2. 採 **T4-first**，RTX 3060 Ti 延至後續 Phase 6；官方 FA2 在 T4 非必測，避免相容性阻斷開發。
3. **LongBench v1 作為正式 benchmark workload**：固定 dataset/tokenizer/template/sample manifest，使用真實 Qwen Q/K/V；synthetic QKV 僅用於 debug 或標明的補充實驗。不測任務準確率，但保留 Attention correctness。
4. 保留並強化核心 `Context Length × Split` sweep、最佳 Split 曲線、樣本覆蓋與可重現試次。
5. **完全移除量化研究與相關依賴／任務**。
6. 新增實際可測的**方法組合**：`Split-KV × torch.compile` 四格配對因子實驗及 SDPA Prefill + 自製 Split Decode hybrid，明訂不能把互斥 Attention 後端的 speedup 假裝相乘。
