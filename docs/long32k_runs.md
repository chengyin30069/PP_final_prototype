# 新的長文章測速入口

```bash
# 終端一：GPU 0，Qwen2.5-1.5B-Instruct，只有 128～32K 測速
bash scripts/run_qwen25_long32k_speed.sh

# 終端二：GPU 1，Qwen3.5-2B，128～32K 測速，之後完整 PPL 與 MMLU
bash scripts/run_qwen35_2b_long32k_speed_quality.sh
```

預設輸出為 `results/runs/qwen25_long32k_speed_gpu0/` 與
`results/runs/qwen35_2b_long32k_speed_quality_gpu1/`。這是新實驗，沒有讀入、修改或覆蓋舊的測速結果。
輸出目錄存在時會拒絕執行；要接續同一實驗，在原命令尾端加 `--resume`。
也可用 `--outdir results/runs/自訂名稱` 開另一個新實驗。
有階段／工作進度條、耗時與 ETA；編譯初期 ETA 可能不準確。
續跑會檢查程式與設定 fingerprint 及已完成階段產物 hash；程式或設定改動後須使用新目錄。
測速續跑的單位是階段；中斷的測速階段會重跑。PPL／MMLU 則可依已保存的項目續跑。

## 每個長度到底用哪些文章

來源改成官方 [LongBench v2](https://huggingface.co/datasets/THUDM/LongBench-v2)，
固定 revision `2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9` 的 `data.json`。
原先的 LongBench v1 五個來源不再參與這兩支腳本的測速。

以官方文章 ID 排序後用 seed=42 打亂，依序檢查文章 **context 本身**，選出前 25 篇
在 **Qwen2.5-1.5B 與 Qwen3.5-2B 兩種 tokenizer 下都至少有 32,769 token** 的文章。
不是根據資料集標示的字數或 `length` 欄位推測，也不靠附加問題湊長度。
相同 context 的不同題目也以文章 hash 去重，不會把同一篇文章當成多篇。
文章不足 25 篇就直接失敗，不減少數量、不補短文、不重複或拼接文章。

兩個模型共用這 25 個官方文章 ID；128、256、512、1024、2048、4096、8192、16384、32768
也全部使用這 25 篇文章。每篇以 `Context:\n{context}\n\nQuestion:\n{question}\n\nResponse:`
組成純文字 prompt，再取最後 S 個 token。這是測速工作負載，**不是 LongBench v2 題目 accuracy**。
不同 tokenizer 的 token 邊界會不同，不能宣稱兩個模型的 token ID 或最後 S 個 token 的文字完全相同。

文章數只有一個固定的 25 篇資料池，內部名稱 `long_context_32k`，**沒有五來源等量的條件**。
原始來源 domain 仍保存在 manifest，方便檢查內容。
每次執行保存 `manifests/longbench.jsonl` 與 `manifests/longbench.selection.json`，
列出文章 ID、原始來源、兩種 tokenizer 的實際 context token 數、抽樣規則、資料版本與 hash。
這裡的長度保證是資料準備檢查，和已取消的模型數值 Gate 無關。

## 測速設定

保留既有 metrics 與比較方式：batch=1、FP16、kernel warmup=50、repeats=200、trials=5；
模型每組 warmup=2、trials=5、每次完整生成 128 步，A/B/C/D 共用參考 greedy token 序列，
報 teacher-forced decode 與 E2E。A/H0、B/H1、C/H2、D/H3 仍是同一配置的別名。
B/D 固定 N=16；kernel 另掃 N=1/2/4/8/16/32/64/128。
數值 Gate 關閉；仍驗證實際 CUDA backend、compile graph、custom op 和 cache 長度。
Backend profiler 只觀察真實 S 下的一步 decode，prefill 在 profiler 外執行；
避免為了驗證 decode backend 而收集整個長 context DeltaNet prefill 的大量 CPU trace。
正式 prefill／decode／E2E 計時邊界不變。

輸出包含 kernel latency／split speedup／最佳 N／stage latency／scratch、backend latency 與 speedup、
模型 prefill、decode ms/token、tokens/s、TTFT、E2E GPU／wall time、peak allocated memory、
compile cold start 與 interaction 等原有欄位。Synthetic 與真實文章的 QKV 測速分開保存，不能混算。
各篇先彙總 trial 中位數，再跨文章取中位數；兩個長度之間不再更換文章。

Qwen2.5 的 heads 為 Q=12、KV=2、D=128，28 層 full attention。
Qwen3.5-2B 從固定 config 讀到 Q=8、KV=2、D=256，6 層 full attention、18 層 linear attention；
B/D 只替換 6 層 full attention，linear attention 保留官方實作。
Synthetic geometry 也從模型 config 讀取，沒有沿用 4B 的 Q=16／KV=4。
兩組 prefill 都維持原生 SDPA／模型路徑，沒有加入分塊 prefill。

正式長度掃描前，會先在最長 S 用第一篇文章執行 A/B/C/D 各一次 128 步測試，
放在 `raw/long_context_preflight.csv`。這是執行檢查，不當作正式五次 trial 的結果。
若這裡 OOM、compile 或任一變體執行失敗，立即中止，先看 `logs/long_context_preflight.log`。
正式資料若有漏測、OOM 或其他 skipped／unavailable，該階段會標失敗，整支腳本最後回傳非 0；
唯一允許的 backend N/A 是 T4 上不能使用的 FlashAttention-2。
失敗原因保留於 CSV 與 `run.json`，不再把長度缺資料當成正常完成。

### Qwen2.5 的 32K 邊界

依使用者確認：起始 S=32,768，128 步最後 KV 長度是 32,895，
超出模型宣告的原生位置上限 32,768 共 127 個位置。
腳本明確啟用 `--allow-position-extension`，讓原生 default RoPE 計算這些位置；
**不更動模型 config、RoPE theta 或 scaling**。這是超出原生範圍的速度測量，不是原生範圍品質保證。
LLM 每列保存 `native_position_limit`、`requested_kv_tokens_end`、
`position_extension_tokens`、`position_limit_policy`。
Qwen3.5-2B 宣告位置上限 262,144，這次 32K＋128 步不超出該上限。

## Qwen3.5-2B 後續品質測試

在 A/B/C/D 四組跑完整 WikiText-2 raw test：context=2048、stride=512，
所有需要計分的 token 都經過對應 decode 路徑，輸出 token 數、NLL、PPL 及逐視窗 checkpoint。
MMLU 使用原版完整 57 科 test、各科前五個 dev 示範、標準文字 prompt、選項 log-likelihood 選答案；
四組共用題目與示範，輸出整體及各科 accuracy、逐題預測與 checkpoint。
品質資料仍使用既有 WikiText-2／MMLU 協定，沒有改成 LongBench v2。

完整品質測試耗時仍會很長；進度可看終端或 `logs/quality_{ppl,mmlu}.log`。
結果總覽在該 run 的 `RESULTS.md`，圖在 `figures/`，正式模型量測在 `raw/llm.csv`，
品質結果在 `quality/{ppl,mmlu}/summary.json`。`REPORT_10_22.md` 本次不更新。

## 本次開發驗證範圍

已核對兩模型各 225 筆完整資料 manifest，確認兩者使用相同 25 個官方 ID，
每個長度都是同樣 25 篇、不重複的文章。兩種 tokenizer 的最短 context 分別為
34,677（Qwen2.5）與 35,160（Qwen3.5）token。

GPU 0／1 各以一篇文章、S=128 與 32768、G=128、warmup=2、trials=1
跑過新入口的小規模全流程；另外最長 context 預檢為 warmup=1、trials=1。
兩模型 A/B/C/D 都實際走到 KV=32,895，計時 trial 沒有重新編譯。
Qwen2.5 的 34 個階段、Qwen3.5-2B 的 37 個階段全部成功，兩支入口均回傳 0。
已檢查 split／backend／LLM 圖表對應的 summary 都保有 32K 實測資料。
Qwen3.5-2B 也跑過四變體的小規模 PPL（32 個計分 token）與 MMLU（2 題）及品質圖表流程。
這些驗證放在 `results/runs/qwen25_long32k_smoke/` 和
`results/runs/qwen35_2b_long32k_smoke_v2/`，**不能當成正式實驗結果**。
上方兩支腳本不加測試覆寫參數時，仍採 25 篇、五次 trial、完整品質 test 的正式設定。
