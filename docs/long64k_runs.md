# 只跑測速：Qwen3.5-2B 延伸至 64K、Llama 3.2 1B 跑 128～64K

各開一個終端：

```bash
# GPU 1：只新增 Qwen 的 64K，然後彙整舊資料與新資料
bash scripts/run_qwen35_2b_64k_speed.sh

# GPU 0：下載／載入官方 Llama 3.2 1B base，測 128～64K
bash scripts/run_llama32_1b_64k_speed.sh
```

兩支均不準備或執行 PPL／MMLU，維持進度條、階段 log、最長 context 預檢及 `--resume`。
例如中斷後執行 `bash scripts/run_qwen35_2b_64k_speed.sh --resume`。
續跑仍會驗證設定、程式及已完成階段產物的 hash；中斷的測速階段會重跑。

## 文章與既有數據

預設沿用的舊實驗：`results/runs/qwen35_2b_long32k_speed_quality_gpu1/`。
可用 `--baseline-run 路徑` 指定另一份相同協定的已完成測速；舊實驗的品質測試是否完成不影響測速沿用。

依使用者確認，只用原本 25 篇文章中，在 **Qwen3.5-2B 與 Llama 3.2 1B 兩種 tokenizer** 下
context 本身都 **至少 65,537 token** 的文章。實際共有 **22 篇**；最短 context 分別是
70,545（Qwen）及 68,094（Llama）token。
不把短文補長、不拼文章，也不為了湊 25 篇而在 64K 換文章。
兩個模型及所有長度都使用同樣的 22 個官方 LongBench-v2 文章 ID。
兩種 tokenizer 的 token 邊界不同，這不表示 token ID 或截取文字逐字相同。

資料與純文字模板仍是原本的固定 LongBench-v2 revision；各篇取格式化 prompt 的最後 S 個 token。
共享資料準備會鎖定快取，兩支腳本同時啟動時不會各自抽出不同文章。
每個 run 頂層的 `selection.json` 列出文章 ID、兩種 tokenizer 的完整 context token 數、排除的舊 ID、
模型／資料 revision、原始 context hash 與 manifest hash。

Qwen 只在 S=65,536 做新的 GPU 量測；128～32K 直接讀舊 CSV，選出這 22 篇的原始 trials。
跨所有長度使用固定文章數重新彙總，所以短 context 的彙總值可能與原本 25 篇的圖略有不同；
每一筆被沿用的 trial 時間完全不變。原始實驗目錄保持唯讀，不會把舊品質測試狀態帶入新測速結果。

## 測速協定

正式長度為 128、256、512、1024、2048、4096、8192、16384、32768、65536。
維持 FP16、batch=1、kernel warmup=50、repeats=200、trials=5；
模型 warmup=2、trials=5、生成 128 步、N=16、A/B/C/D 共用該模型的參考 greedy 序列。
仍是 teacher-forced model-only decode／E2E，不是自由生成或長文章任務 accuracy。
A/H0、B/H1、C/H2、D/H3 為別名，不重複當成八組量測。
數值 Gate 關閉；實際 CUDA backend、自製 op、compile graph 與 cache 長度檢查保留。

Metrics 保留 kernel split sweep（N=1/2/4/8/16/32/64/128）、backend 比較、stage latency、scratch、
memory、prefill、decode ms/token、tokens/s、TTFT、E2E GPU／wall time、cold compilation 與 interaction。
每篇先取 trial 中位數，再跨固定文章批次取中位數；synthetic 與實際文章 QKV 分開保存。

兩者維持原生 prefill，未加入分塊或 offload。64K＋128 步最後 KV 長度為 65,663，
在兩個模型宣告的位置上限內，不啟用 RoPE 超界或改動 scaling。
最長 context 會先做一篇文章的 A/B/C/D 預檢；OOM 或任一變體失敗會立即停止。
正式測量缺資料會視為失敗，僅允許 T4 上 FlashAttention-2 的既定 N/A。

Llama 使用官方 [`meta-llama/Llama-3.2-1B`](https://huggingface.co/meta-llama/Llama-3.2-1B)，
固定 revision `4e20de362430cd3b72f300e6b0f18e50e7166e08`，使用既有 Hugging Face 登入資訊。
保留官方 Llama3 RoPE scaling、RMSNorm、GQA 及 cache；A/C 用 SDPA，B/D 替換全部 16 層 full attention。
Q/KV heads=32/8、D=64，geometry 由 config 讀取。
Qwen 仍固定原 2B revision，B/D 替換 6 層 full attention，18 層 linear attention 保持原生。

## 輸出與合併稽核

Qwen 預設根目錄：`results/runs/qwen35_2b_128_64k_speed_gpu1/`。

- `measurements_64k/`：只有新的 64K raw／logs／summary／figures。
- `combined_128_64k/RESULTS.md`：完整 128～64K decode 與 E2E 表。
- `combined_128_64k/summary/{synthetic,split,backends,llm}.csv`：完整 metrics。
- `combined_128_64k/figures/`：接起 128～64K 的圖。
- `combined_128_64k/provenance.json`：來源 hash、文章清單、沿用與新測的筆數、協定與實作檢查。

合併前驗證原始 CSV artifact hash、模型 revision、CUDA kernel／hybrid decode 實作、GPU UUID、
PyTorch／CUDA、head geometry、warmup／repeats／trials／128 步／N、實際 KV 長度與 trial 完整性。
也會從 Git 找出與舊實驗所存 source hash 相符的程式，檢查 Qwen loader、capture、模型 generation
與計時的語法樹：這次新增的 Llama dispatch 和資料來源標籤可不同，Qwen 數學與計時流程必須相同。
若舊實驗執行當時有尚未 commit 的變更，依實際 source hash 尋找後來的相符版本；不直接把 Git HEAD 當成量測程式。

合併 raw CSV 保留原始時間戳與 Git 欄位，另外保存來源路徑及該來源 CSV 的 hash。
summary 同樣保留原始 provenance；只有畫圖時，在驗證過的 `curve_bundle_id` 下把不同日期接成一條曲線，
圖上列出各次時間／版本。不把重新彙總當成重新量測，也不修改舊 CSV。
穩態 trial 必須通過原本的無重編譯檢查；cold-start／累積 compile time 則保留各次程序實際的編譯歷史，
不把補跑 64K 宣稱成與舊掃描同一個連續程序的 cold-start 實驗。

Llama 預設根目錄：`results/runs/llama32_1b_128_64k_speed_gpu0/`；
完整新量測與圖表位於 `measurements_128_64k/`，總覽是該目錄的 `RESULTS.md`。
可在任一命令末尾加 `--outdir 自訂路徑` 開新實驗。
`--limit-articles`、`--profile smoke` 等覆寫只供開發驗證；正式測速使用上述預設命令。
Qwen 不允許改用與舊資料不同的 trial／生成步數後再混合成同一條正式曲線。

本次不修改 `REPORT_10_22.md`。
