# T4 MVP 驗證記錄

此文件保存 Phase 0–3B 的歷史驗證；Phase 4–5 的最新驗證另見 [T4 Phase 4–5](t4_phase45.md)。

驗證日期：2026-10-20。本次交付範圍為 Phase 0–3B，使用單張 Tesla T4（`CUDA_VISIBLE_DEVICES=0`），沒有使用第二張卡進行計算。Phase 4–6 均為 planned。

使用者確認的規格選擇：以修剪後 prompt 最後一個 token 做 decode；同時保存嚴格 argmin 與最小延遲 2% 內的最少 Split；正式彙總維持各子集相同樣本數，樣本等權。2% 是實務門檻，沒有統計顯著性意義。

## 實際環境

- GPU：Tesla T4，40 SM、compute capability 7.5，15,655,829,504 bytes VRAM。
- GPU UUID：`f48cac1b-4411-11d8-e1b8-87d8968926fe`。
- NVIDIA driver：535.230.02；nvcc：12.2.140；PyTorch runtime：CUDA 12.1。
- uv：0.13.3；Python：3.11.17；torch：2.5.1+cu121；transformers：4.46.3。
- 最終 kernel：`t4-tile32-warpdot-v2`，CUDA C++17、FP16 I/O、FP32 累積與 scratch。
- 實測時程式仍是工作目錄內未提交變更，env 記錄 `git_dirty=true`，並以 extension/source hash、lockfile hash 補足來源追溯，不能只依原始 HEAD 重建這些變更。

完整 toolchain、編譯旗標、GPU telemetry、依賴 hashes 及 measurement config 在各 raw CSV 旁的 `.env.json`。

## Gate 與測試

- `uv sync --locked` 成功。
- T4 extension 編譯、匯入及實際 kernel launch 成功。
- **208 項測試全部通過**。涵蓋完整規格 correctness 矩陣（每個 shape 測八個 N）、GQA、尾塊、不同 seed、極端值、N>S、非法輸入與非預設 stream。
- 額外確認 S=65537、requested N=70000 的 grid 邊界，effective N=65537，分區沒有遺漏或空塊。
- 驗證 manifest hash、實際 Qwen SDPA capture 邊界／cache、截斷與抽樣、配對 speedup、固定 cohort、子集平衡、缺測長度與來源分組。
- Benchmark CLI smoke 實際生成有效 trial；既存輸出拒絕覆寫；顯存 preflight 跳過留下 status/reason 與空 latency。
- JUnit 與逐 Split error metrics：`results/raw/correctness_final.xml`。

## 真實資料與 capture

資料來自官方 `zai-org/LongBench` 的 `data.zip`：

- Dataset revision：`5e628be450b7e67fb7ae6e201bd6d8f7056f7672`。
- Model/tokenizer：`Qwen/Qwen2.5-1.5B-Instruct`，revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。
- 實際 config：Hq=12、Hkv=2、D=128、28 層、max_position_embeddings=32768。
- `qasper` 和 `multi_news` 各三筆／長度，S=512、2048、4096、8192，共 24 筆 prompt。
- 本地 `local-v1` template、不使用 chat template、retain_tail，不補 padding 或重複文字。
- Prefill S−1、decode 1，擷取第 14 層（zero-based）的 post-RoPE Q/K 與 V；每筆 observed KV token 數皆等於目標 S。
- Prefill/decode 強制 PyTorch SDPA efficient backend，K/V 與 DynamicCache 相等；每筆 capture 通過 SDPA/oracle 和自製 N=1/N=8 gate，hidden/logits 皆有限值。
- 初次 capture 的 kernel gate 使用 v1；最終 v2 benchmark 已針對相同 snapshot 重新驗證所有 N。沒有將兩個 kernel 版本的 trial 混在同一 summary。

固定 manifest：`data/manifests/longbench_v1_qwen25_1p5b.jsonl`；snapshot index：`data/manifests/qkv_snapshots.jsonl`。Token IDs 和 snapshots 留在本地，未強制加入 Git。可提交的精簡追溯資料（sample IDs、hashes、修剪數等）保存在 [validation.json](validation.json)。

## 最終 kernel-only sweep

均採 CUDA Event、warmup=50、repeats=200、trials=5，固定相同 QKV 比較 N=1/2/4/8/16/32/64；N 的執行順序交錯，output/scratch 在計時前配置。總時間包含完整兩階段；stage timing 是另外量測。

| 來源 | S | 樣本 | Raw trial 列 | 結果 | 最大絕對誤差 |
|---|---|---:|---:|---|---:|
| synthetic_test | 256–16384，七個長度 | 每長度 1 | 245 | 全部 ok、valid | 0.0001220703125 |
| longbench_qkv | 512/2048/4096/8192 | 每長度 6 | 840 | 全部 ok、valid | 0.001953125 |

兩份 raw CSV 的 non-finite count 皆為零。容忍值維持原規格 `atol=rtol=0.02`。

LongBench 結果如下；latency 是每樣本 trial median 再跨樣本取 median，speedup 是先配對再彙總，因此不必等於表中兩個 latency 的比值。

| S | 自製 Unsplit µs | 最佳 Split µs | 嚴格最佳 N | 2% 內最少 N | 該 N 的配對 speedup |
|---:|---:|---:|---:|---:|---:|
| 512 | 62.985 | 11.369 | 16 | 16 | 5.544× |
| 2048 | 249.952 | 26.572 | 16 | 16 | 9.384× |
| 4096 | 510.196 | 55.803 | 64 | 16 | 9.161× |
| 8192 | 1456.917 | 97.509 | 64 | 64 | 15.073× |

這些 speedup 的比較對象僅為本專案自製 Unsplit kernel，不是 SDPA、官方 FlashAttention 或模型整體生成效能。最佳 N 是本次候選集合上的事後選擇，尚未驗證 held-out selector。每個 N 都使用相同六筆樣本；trial 與跨樣本 dispersion 保留在 raw/sample/aggregate CSV。

## 產物與重建

最終版本使用：

- Synthetic raw：`results/raw/t4_synthetic_v2.csv`，summary：`results/summary/t4_synthetic_v2_summary.csv`。
- LongBench raw：`results/raw/t4_longbench_quick.csv`，summary：`results/summary/t4_longbench_quick_summary.csv`。
- 各自另有 `_samples.csv` 與 `.cohorts.json`，能追蹤固定樣本集合與 supplementary rows。
- 三種圖位於 `results/figures/`，檔名前綴分別為 `t4_synthetic_v2_0_` 與 `t4_longbench_quick_0_`。
- 較早的 `t4_synthetic_quick` 是 v1 初始驗證，未納入上述最終結果。

分析／繪圖以 `CUDA_VISIBLE_DEVICES=''` 實測。固定 revisions 的 manifest 重新準備、兩組 CSV 的離線 summary／PNG 重建結果，見 [validation.json](validation.json) 的 `rebuild_checks`。README 有可重現指令。

## 範圍限制與後續

尚未執行 16K/32K 的 LongBench full sample 統計。Latency heatmap、stage breakdown 與 coverage 圖屬 full 階段的建議擴充，目前交付必做的 Latency／Speedup／Optimal Split 三圖。

Eager/SDPA 效能比較、custom op dispatcher/FakeTensor、torch.compile A/B/C/D、固定生成步數的 Qwen decode-only/E2E、hybrid H0–H3、3060 Ti 均未實作或驗收；沒有以不支援項目的零值或虛構結果代替。
