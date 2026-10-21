# 模型數值 gate 診斷（2026-10-21，單張 T4）

模型 gate 是「每 token 的 hidden 與 logits 相對 L2 最大值 ≤0.005、cosine 最小值 ≥0.9999、無非有限值」，不是只檢查 cosine。任一條件失敗即標記 failed，且不列入正式統計。

原 full run 有 885 筆 failed trial rows，去除五次重複 trial 後為 177 個 sample/S/variant 組合。依當時保存的 FP32 指標，176 組僅因相對 L2 超標，1 組也有 cosine 超標。C 僅開 compile、未使用自製 attention，亦有失敗。不能把所有失敗都描述成 Flash Decoding 的 cosine 過低。

## 可重現的失敗

固定模型 `Qwen/Qwen2.5-1.5B-Instruct` revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`、S=1024、128 個共同 teacher-forced tokens，sample key：

`65ab0ad34623bf9daa313046463e357a18f594623ffbbb17728dcf733945429c`

完整命令見 README「定位模型數值 gate 失敗」。此次原始產物在 `results/runs/t4_numerical_diagnosis/report.json`，CPU hidden/logits 在 `report.pt`。診斷另存 source hashes、manifest hash、reference tokens；原 full run 未改寫。

下表使用修正後的 FP64 誤差統計，仍使用原 gate 門檻。模型與性能路徑維持 FP16。

| 路徑 | hidden 最大相對 L2 | logits 最大相對 L2 | logits 最小 cosine | argmax 一致率 |
|---|---:|---:|---:|---:|
| A：SDPA eager | 0% | 0% | 約 1 | 128/128 |
| B：自製 N=16 eager | 0.4872% | 0.6050% | 0.9999818622 | 128/128 |
| C：SDPA compile | 0.5378% | 0.9968% | 0.9999520891 | 128/128 |
| D：自製 N=16 compile | 1.0608% | 1.5829% | 0.9998806766 | 127/128 |

B/C/D 仍 failed。這是模型數值差異的實測結果，不能僅因 kernel 測試通過就改標成功。

## 已確認並修正的 gate 計算問題

舊 gate 用 FP32 計算長達 151936 維的 logits norm／cosine。此樣本兩份完全相同的 logits，自相似度最低仍只有 `0.9999809861183167`；FP64 計算為 `0.9999999999999999`。因此 gate 統計已改用 CPU FP64，位於模型計時區間外；新增測試防止大型向量自相似度失準，CSV 另存 `model_gate_failed_metrics` 與 `model_gate_reduction_dtype`。

這個修正改善 cosine 的測量準確度，沒有消除本樣本的相對 L2 失敗，D 的 cosine 也仍低於門檻。舊 CSV 不包含完整 hidden/logits，離線重建不會假稱已重新計算舊指標。

## 相同輸入的逐層對照

在 D 最差的 decode token（0-based index 27），每層 shadow 都使用官方路徑的同一份 hidden、原 cache、cos/sin。只有官方路徑更新 live cache，避免先前誤差污染單層比較。

- A 的 28 層 hidden 與 K/V 全部逐元素一致。
- B 的 28 層 K/V 全部逐元素一致；單層 hidden 最大相對 L2 為 `0.0004586622`（0.04587%）。本次未觀察到 B 的 cache 拼接、RoPE 或 GQA mapping 錯位。
- C/D 的 K 有少量差異、V 一致，且單層 hidden 最大相對 L2 分別為 0.04800%／0.05201%；compile 本身也會引入浮點差異。
- 另隔離檢查此 token 第一層的各算子：compiled input RMSNorm、Q/K/V projection 與 eager 逐元素一致；compiled RoPE 的 Q 有 284/1536 個元素不同（最大絕對差 0.015625）、K 有 59/256 個元素不同（最大絕對差 0.0078125）。單獨的兩個 FP16 乘法與 eager 一致，差異發生於融合後的 RoPE 表達式。因此 `emulate_precision_casts=True` 在目前軟體／硬體組合不能當成 bitwise 等價保證；先前對此設定的描述不夠精確。
- 對同一份 post-RoPE QKV 獨立計算 FP64 `softmax(QKᵀ/√D)V`：自製 N=16 在全部 28 層的 RMS error 都小於 SDPA efficient。對轉回 FP16 的 oracle，跨層最大逐元素誤差為：N=16 `0.000244140625`、N=1 `0.00048828125`、SDPA efficient `0.00390625`。

這是此樣本、此 token 的局部證據，不能延伸為所有樣本或所有 token 都已完成逐層驗證。

## FP64 attention 的模型對照

另用同樣的 FP16 prefill、FP16 模型權重與其他運算，只把每次 decode attention 換成 FP64 oracle 計算，再轉回 FP16。這條路徑僅供診斷，絕不替換自製 kernel 的性能結果，也不是完整 FP64 模型。

這條路徑與原 SDPA 模型相比，logits 最大相對 L2 仍達 **0.84492%**，超過 0.5% gate。B 與這條診斷路徑相比則為 **0.47963%**。這說明本樣本的端到端 gate 失敗可以由 attention backend 的有限精度差異與模型後續運算造成，不能僅憑此 gate 判定 split/merge 公式錯誤；但也不能據此證明所有其他失敗均無 bug。

Flash Decoding 對 attention 的等價性是實數運算的數學等價。FP16 輸出及不同歸約順序不保證位元一致；多層計算、非線性與後續 cache 會傳遞這些差異。這不是放寬門檻的依據：目前仍保留原 gate 與 failed，若改變模型 gate 的定義，需要另行確認，而非靜默把結果改成通過。

## 驗證

227 項測試通過，包含新增的大型 logits FP64 cosine、相對 L2／cosine 各自失敗原因、zero-vector 與 nonfinite-reference 檢查。單筆真實失敗樣本的完整重現、28 層 shadow、FP64-attention 模型診斷均完成。沒有重跑整套七小時實驗。
