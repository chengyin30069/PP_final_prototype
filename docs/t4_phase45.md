# T4 Phase 4–5 實作與驗證

Phase 4–5 已實作並在單張 Tesla T4 實測。Phase 6／3060 Ti 仍未進行。本文件與 [validation JSON](t4_phase45_validation.json) 保存本次驗證；[MVP 記錄](experiment_notes.md) 是先前 Phase 0–3B 的歷史結果。

## 直接跑全部 metrics

```bash
bash scripts/run_t4_metrics.sh --profile full --outdir results/runs/t4_full
```

完整設定為九個 S=128–32768、五個 LongBench 子集、每子集每長度五筆樣本、128 decode steps、五次 trial。可能需要數小時。資料不足、OOM、模型 position limit 與官方 FA2 不支援保留 skipped/unavailable；不以零延遲填補。完整參數、quick/smoke 與 resume 指令見 [README](../README.md)。

本次實際完成的整合驗證命令為：

```bash
bash scripts/run_t4_metrics.sh --profile quick --generated-tokens 16 \
  --outdir results/runs/t4_phase45_validation
```

這是四個長度與全部 metric 類別的整合測試；**尚未執行 full 的九長度／五子集／各五樣本完整矩陣**。另外對一筆 4096-token 樣本執行了 128 步、兩次 trial 的四格回歸測試。

## 實作

- 自製 `flashdecoding::decode` dispatcher CUDA op 與 FakeTensor implementation；compiled graph 仍呼叫同一 CUDA C++ attention kernel。
- Kernel-only 比較：自製 Unsplit、固定 N Split、FP16 eager、強制 SDPA math、強制 SDPA efficient；用 profiler 驗證實際 dispatched operator／CUDA kernel。
- 真實 Qwen2.5-1.5B 模型：官方 SDPA efficient prefill，自訂 functional DynamicCache decode；使用原模型全部 layer、projection、post-RoPE Q/K、residual、MLP、norm 與 LM head。
- A/H0、B/H1、C/H2、D/H3 為使用者確認的別名；每次測量只有一個 measurement_id，不重複當成獨立樣本。
- A/C 固定 SDPA efficient decode，B/D 固定 custom N=16；所有變體使用相同官方模型參考 greedy tokens，teacher-force 固定步數，EOS 不提前結束。
- C/D 進行 decoder layer 與 final norm/LM head 的區域 `torch.compile(fullgraph=True,dynamic=True)`；prefill、embedding 與 rotary table 計算保持 eager。不使用 CUDA Graph。
- 保存 compile graphs／targets、自製 op nodes、實際 custom-op call 證據、graph breaks、額外 specialization、timed trial recompiles、first-generation wall、compile cold-start 與 backend compile time。
- Prefill、decode ms/token、tokens/s、TTFT、GPU Event E2E、同步 wall E2E、顯存與完整 hidden/logits sanity metrics。
- Sample/trial 級配對 speedup、兩種 timing metric 的 interaction ratio、三種絕對時間節省、dispersion、固定平衡 cohort 與離線圖。
- 整合 runner 保存每階段 log、命令、exit code、耗時與 artifact hashes，並以 source/config/GPU identity 驗證 resume。非零階段只在完整列數且全部為 ok/skipped/unavailable 時，才可視為可接受的 case skip。

Teacher-forced E2E 的邊界為預先 tokenized 的 S−1 prefill 加 G 次完整 decode（包含 LM head、argmax、cache 與 layout 成本）；排除 tokenization、輸入 H2D 與最後 CPU 結果複製。首次 KV 長度為 S，最後為 S+G−1。為逐步驗證保留輸出造成的額外顯存也記入量測峰值。

## 數值政策與修正

Attention kernel 沿用規格的 `atol=rtol=0.02`，沒有放寬。模型層級採使用者確認的每 token hidden/logits 相對 L2 最大值 ≤0.005、cosine 最小值 ≥0.9999，且無非有限值；完整保存 absolute error 與 argmax 一致率。

初次未保留中間 FP16 轉型的 128 步實驗，在一筆 4096-token 樣本的 C 組得到 logits 相對 L2=0.00508038，正確標 failed，原始資料保留於 `results/raw/t4_llm_validation.csv`，不納入本次最終有效結果。最終設定使用 Inductor `emulate_precision_casts=True`，保留 eager 的中間 FP16 轉型點。

相同樣本重新執行 128 步後，C 組 logits 相對 L2 降為 0.00404699，沒有改變通過門檻；四組兩次 trial 全部通過，timed trial recompiles 都是零。回歸 CSV 為 `results/raw/t4_llm_precision_regression.csv`。

該回歸測試的 D 組 argmax 一致率為 127/128；它仍通過已確認的向量數值 sanity gate。這也說明微小浮點差異可能改變少數 token 選擇，不能宣稱位元一致或自由生成必定相同。四組量測以共同 teacher-forced tokens 維持相同工作量。

## 整合驗證結果

- **214 項測試全部通過**，包括原 correctness 矩陣、FakeTensor、dispatcher/fullgraph、真實小型 Qwen 四路徑、benchmark CLI、cohort、interaction 與 missing-variant 行為。
- Runner **19 個階段全部 exit=0**；相同 source/config/GPU 的 `--resume` 驗證後沿用全部 19 個階段。
- S=512/2048/4096/8192；每 S 兩筆樣本（qasper/multi_news 各一筆）；FP16，B=1、Hq/Hkv=12/2、D=128；kernel warmup=50、repeats=200、trials=3。
- Synthetic：84 trial rows，全 ok/valid。
- 真實 QKV Split sweep：168 trial rows，全 ok/valid。
- Method benchmark：120 有效 trial rows；官方 FA2 另有 24 unavailable rows，未視為有效延遲。
- 模型 G=16：96 trial rows，全 ok/valid；所有 timed trial recompiles=0，這次各步 argmax 均一致。
- 最大 hidden 相對 L2=0.00304981；最大 logits 相對 L2=0.00393292；實際完整值見 validation JSON。
- **23 張圖**已產生；包含原三圖、heatmap、stage breakdown、coverage、method latency、decode throughput、TTFT、prefill、E2E、2×2 bar、combined speedup 與 interaction ratio。

以下是 **16-step、每 S 兩樣本、三次 trial** 的配對摘要，不是 full 矩陣結論。各樣本先取 trial median，再跨樣本取 median；每欄皆為配對量的統計，不能任意用 aggregate latency 反算。

| S | Decode Split speedup | Decode Compile speedup | Decode Combined speedup | Decode interaction ratio | E2E Combined speedup |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.963× | 1.537× | 1.391× | 0.940 | 1.337× |
| 2048 | 0.963× | 1.147× | 1.480× | 1.340 | 1.225× |
| 4096 | 1.136× | 1.026× | 1.632× | 1.402 | 1.192× |
| 8192 | 1.761× | 1.031× | 2.294× | 1.264 | 1.217× |

比較對象為 A（相同官方 SDPA efficient prefill，SDPA efficient decode）。512-token 的單獨 Split 沒有受益；不同 S 的交互作用方向也不同。這些小樣本 profiling 結果不構成統計顯著性判斷，不代表其他 workload／GPU 或自由生成會得到相同數值。

## 追溯與離線重建

本次全部產物集中在 `results/runs/t4_phase45_validation/`，其中：

- `run.json`：stage receipts、config/source fingerprint、metric coverage 與 non-ok case。
- `raw/llm.csv`、`raw/backends.csv` 及各自 env.json。
- `summary/llm_interactions_samples.csv`、`llm_interactions_trials.csv`、`llm_interactions.csv`。
- `figures/llm/`：所有模型／因子圖。

另外以 `CUDA_VISIBLE_DEVICES=''` 重新從 raw CSV 產生 method/LLM summary 與 11 張對應 PNG，與原產物逐位元組相同；獨立從 raw sample medians 核對每筆 `interaction_ratio=(T_B*T_C)/(T_A*T_D)`，全部一致。全部 source/artifact hashes、測試數與回歸資料已再次核對。

可提交的精簡證據：[t4_phase45_validation.json](t4_phase45_validation.json)、[t4_phase45_rebuild.json](t4_phase45_rebuild.json)。大型 token IDs、QKV、raw CSV 和圖保留在本地並由 Git ignore 排除。
