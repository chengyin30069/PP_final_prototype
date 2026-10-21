# Runtime dimension 與長 context 結果修復

CUDA API 原先只接受 D=64/128，現在接受任意正整數 D，包含非 32 倍數。原先兩個維度的特化 CUDA kernel 保留，其餘使用 runtime D 的 QK reduction、128 維輸出分塊及 stable merge，沒有轉用 SDPA。限制仍是 contiguous FP16、Lq=1、GQA 整除，以及 CUDA 記憶體／索引範圍；這是 attention operator 的泛化，不表示任意模型架構的 adapter 已實作。

一般路徑每個輸出維度塊重算 attention weights，以避免固定暫存器陣列造成維度上限。不同 D 的效能需實測，不以正確性測試宣稱效能提升。版本標記為 `t4-tile32-runtime-d-v3`。

新增 GPU 測試涵蓋 D=1/3/17/31/32/33/63/65/96/127/129/192/255/256/257/320/513/1024、GQA、batch=2、N>S、非整除尾部、16K/32K context、NaN 初始化的輸出與 scratch，以及 fullgraph compile 確實呼叫 custom op。這些是開發測試，沒有重新加入速度實驗的數值 Gate。

`t4_speed_quality` 的 raw Split 在 16384 有 720 筆成功列、32768 有 320 筆成功列；舊圖只顯示五子集等量 cohort，因此缺少長文件的子集會使整個 S 被排除。新增 `available_subsets_balanced` 總覽，以每個 S 有完整 N 配對的子集等量取樣：16K 為四個子集各三筆，共十二筆；32K 為兩個子集各三筆，共六筆。所有 N 在同一 S 共用同一批樣本。方法比較同樣保持逐樣本配對，模型比較另保留相同 reference token 序列要求。

此總覽明確揭露組成改變，不冒充五子集等量或跨 S 同文件比較。原 strict 統計及 per-subset 圖保留。`scripts/rebuild_t4_results.py` 只讀舊實驗，以 SHA256 驗證原始輸入不變，輸出到另一個結果目錄。未完成的 LLM、PPL 或 MMLU 不補資料。

另將原始 QKV index 中 status=ok 且 S=16384/32768 的 26 列原樣複製到 `results/runs/t4_runtime_dimension_fix_validation/manifests/long_qkv.jsonl`，供短程重驗。N=1/2/4/8/16/32/64/128、兩個 trial，warmup=3、repeats=20；此資料用於驗證執行完整性，不替代原正式效能量測。

驗證結果：完整測試 329 passed（56.16 秒）；長 context 重驗 416/416 成功，exit=0。CPU 重建 24/24 階段成功，exit=0；重建前後原始輸入 SHA256 一致。產物位於 `results/runs/t4_speed_quality_fixed/RESULTS.md`，GPU 驗證摘要位於 `results/runs/t4_runtime_dimension_fix_validation/validation.json`。原始 run 的 LLM CSV 只完成到部分 S=4096；8192/16384/32768 的模型 E2E 未完成，重建不會補出這些量測。Split 與 kernel backend 已有完整長度量測。
