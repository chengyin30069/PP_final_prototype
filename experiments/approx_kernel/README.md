# 近似 kernel：先粗看、再抽樣、最後精算

English overview: [../README.md](../README.md)

**狀態：** 原型，屬於**額外探索**，不在 proposal 的承諾裡。沒有接進 `flashdecoding/`，main 的程式完全沒改。

**一句話：** 先用很小的 K「小抄」猜哪些 token 重要，只讀那些 token 的精確 FP16 K、V 來算，其他 token 用抽樣的機率補回來。

**三組實驗：**

1. **Llama-3.1-8B，只看 attention kernel 時間**，跟 FFD、S²ANTA 比（「結果」）。
2. **Qwen2.5-1.5B，完整解碼的 tokens/s**，跟我們最快的精確版比（「接進 Qwen2.5-1.5B」）。
3. **Llama-3.1-8B，LongBench v2 的答題結果**，跟精確版、FFD、S²ANTA 比（「LongBench v2」）。

**環境：** RTX 5070 Ti（16 GB，WSL2）、driver 610.88、CUDA 12.8、torch 2.8.0、triton 3.4.0（FFD 用）。B=1。8B 的部分：模型是真實的 Llama-3.1-8B-Instruct（FP16，從硬碟一層一層讀），K/V 都是真的；時間是**一步解碼 32 層的 attention kernel 時間加總**，每次量測前清 L2；量的時候 Windows 桌面程式同時佔約 8 GB。

## 結果（Llama-3.1-8B，attention kernel 時間）

`m` 是平均抽幾個 token。`KL` 是「下一個字的機率跟精確模型差多少」，越低越好。

**跟 FFD 比**（FFD 用官方程式和官方考試設定 δ=5、7，切塊數已換成它自己最快的）。標準在量新文章前就鎖定；每次確認都用沒用過的 16 篇文章（8 篇正文、8 篇藏密碼，共 104 個位置）。

| 我們的設定 | 長度 | 快 FFD δ=5 | 快 FFD δ=7 | KL（我們） | KL（FFD δ=5／7） | 下一個字相同（我們／FFD） | 鎖定判定 |
|---|---|---:|---:|---:|---:|---:|---|
| 2-bit、128 維、m=1024 | 32K | 1.09 倍 | 1.18 倍 | 0.0016 | 0.132／0.055 | 104／95、99 | δ=5 **沒過**，δ=7 稍快 |
| 2-bit、128 維、m=1024 | 64K | 1.17 倍 | 1.30 倍 | 0.0019 | 0.099／0.052 | 104／99、100 | 稍快、明顯快 |
| **PCA 64 維、2-bit**、m=512 | 32K | **1.29 倍** | **1.40 倍** | 0.0056 | 0.125／0.043 | 99／88、97 | **兩個都明顯快** |
| **PCA 64 維、2-bit**、m=1024 | 64K | **1.44 倍** | **1.58 倍** | 0.0048 | 0.095／0.059 | 101／93、99 | **兩個都明顯快** |

- 「明顯快」的意思：8 篇文章都比較快（連我們最慢的一輪也贏 FFD 最快的一輪）、KL 不高、至少 12 篇文章的 KL 較低、下一個字相同數不少、密碼題不少（都是 40/40）、而且快至少 1.2 倍。
- PCA 那組的 256 個格子（8 篇 × 32 層）每一格都比較快。拿掉對 FFD 特別慢的第 0 層，仍快 1.22–1.48 倍。
- 密碼題太簡單，分不出高下：我們都是 40/40，FFD 是 39–40/40（第一次確認的 δ=5、32K 是 39/40）。

**跟其他方法比**（PCA 64 維，同一張卡；`*` 不在鎖定標準裡，只是描述性）：

| 跟誰比 | 32K | 64K |
|---|---:|---:|
| 組裡 main kernel（N=64）* | 15 倍 | 21 倍 |
| PyTorch 內建 Flash | 4.1 倍 | 5.5 倍 |
| 我們的精確共用讀取 kernel* | 4.0 倍 | 5.4 倍 |
| S²ANTA（ICML 2026，官方程式和論文設定）* | 3.0–3.2 倍 | 3.7–3.9 倍 |

- **S²ANTA：** 快很多，但 KL 差不多（我們 0.004 和 0.006，S²ANTA 0.006–0.008 和 0.008–0.022）。要兩邊都贏，用原本的 4-bit、m=4096（快 1.8–2.0 倍、KL 低 40–53 倍；32K，事先鎖定，舊文章）。4-bit、m=4096 的 FFD 比較輸：32K 時 FFD 比我們快 15–26%（FFD 換成最快切塊數後）。
- **PyTorch 內建 Flash：** 4.1 倍（32K）和 5.5 倍（64K）是 kernel 時間，不是 tokens/s。

## 接進 Qwen2.5-1.5B：完整解碼的 tokens/s

整步解碼（embedding、28 層、lm_head）錄成一張 CUDA Graph，每個 token 重播一次；KV 預先配置；B=1，FP16。對照組是我們最快的精確版：共用讀取 kernel＋預先配置 KV＋CUDA Graph（試了 N=64、128，取較快的 N=128）。資料是組裡 benchmark 用的 3 篇 LongBench 文章（32K、64K 各 3 篇），每篇 5 輪、每輪 128 個 token（餵精確模型自己 greedy 產生的 token），近似和精確交錯跑。

| | 32K | 64K |
|---|---:|---:|
| 精確共用讀取 kernel | 145 tok/s | 123 tok/s |
| **近似 kernel**（N=64、P=32；m=512／1024） | **159 tok/s（1.10 倍）** | **153 tok/s（1.24 倍）** |
| 完全不算 attention（任何 attention kernel 的上限）* | 181 tok/s（1.25 倍） | 182 tok/s（1.48 倍） |
| 鎖定判定：速度 | 稍快 | 明顯快（每一輪都贏） |
| 下一個字相同 | 375／384（97.7%） | 371／384（96.6%） |
| KL | 0.009 | 0.014 |
| 鎖定判定：品質 | 通過 | 通過 |

![Qwen tokens/s](figures/7_qwen_tokens_per_second.png)

- **標準在第一次跑真實 Qwen 文章前鎖定**（`qwen/qwen_judge.py`，sha256 在 `qwen/results/run/frozen.sha256`）。「明顯快」：3 篇都比較快、每篇近似最慢的一輪也贏精確最快的一輪、平均至少 1.15 倍。「稍快」：3 篇都比較快、平均至少 1.05 倍。品質「通過」：384 個位置裡下一個字相同至少 93%，而且平均 KL ≤ 0.02。
- **N、P 只用隨機 token 的提示挑**（`qwen/results/tune/`），沒有用到這 3 篇文章。m 沿用 8B 的規則 m = max(512, S/64)。
- **為什麼只快這麼多：** attention 以外（MLP、投影、lm_head）每個 token 固定約 5.5 ms，所以就算 attention 完全不花時間，64K 也最多快 1.48 倍。近似 kernel 把每個 token 的 attention 時間從約 2.6 ms 降到約 1.0 ms（64K），32K 從約 1.4 ms 降到約 0.8 ms。
- **跟之前的數字對得上：** 精確版 64K 是 123 tok/s，`../shared_read_kernel/` 的 CUDA Graph 表是 122 tok/s。
- **CUDA Graph 版：** `qwen/approx_graph.cu` 由 `qwen/gen_graph.py` 從 `approx.cu` 產生。只改一件事：長度、最後一段的長度、隨機種子和「這一步要不要更新小抄」改成從 GPU 記憶體（`meta`）讀，所以同一張圖每一步都能重播。`qwen/test_graph.py` 驗證過：跟打包版 `approx.py` 的最大相對差是 5e-5，跟打包版自己跑兩次的差（6e-5，來自 atomic 名單的順序）一樣大；小抄、PCA 基底和更新次數完全相同。

**Qwen 這部分的限制：**

1. **KL 比 8B 高**（0.009–0.014，8B 約 0.005）。
2. **自由生成比較早分岔。** 近似版和精確版各自 greedy 產生 128 個 token，相同的前綴長度是 32K：10、46、128；64K：15、85、10。不過精確版只換 N（只有加總順序不同）也會在第 47、93 個 token 分岔（6 次裡 2 次），所以這個指標很嚴格，只是描述性，**不代表答題能力**。
3. **準備成本：** 每篇 prompt 多 0.2–0.35 秒（28 層的 PCA 和小抄）。prefill 本身是 2.2–2.6 秒（32K）、6.4–6.6 秒（64K）。
4. **64K 超過 Qwen2.5-1.5B 原生的 32K 位置**（跟組裡的設定一樣）。
5. **只有 3 篇文章、一張卡、B=1。** FFD、S²ANTA 沒有接進來比 tokens/s。

## LongBench v2：答案會不會變（Llama-3.1-8B）

前面只看「下一個字」和 KL。這裡看的是：attention 換成近似之後，模型選的**答案**會不會變。

LongBench v2 全部 503 題（四選一），用官方 0-shot 模板和官方的中間截斷（超過 32000 token 就留頭尾各 16000，387 題被截）。整段 prompt 用精確 attention prefill；最後一個 token 那一步解碼時，32 層的 attention 換成各個方法（每個方法用自己的 hidden state 走完 32 層），答案取 A–D 四個字母裡 logit 最大的。FFD、S²ANTA 用官方程式和論文設定；FFD 照它自己的模型程式呼叫（滿 128 個 token 的塊用 2-bit K＋FP8 殘差，最新不滿一塊的留 FP16）。近似 kernel 是鎖定的 8B 設定（PCA 64 維、2-bit、m = max(512, S/64)）。

| 方法 | 答對 | 跟精確版選同一個答案 | 改變答案的題數 | 鎖定判定 |
|---|---:|---:|---:|---|
| 精確（PyTorch Flash） | 158／503（31.4%） | — | — | 檢查 OK |
| **近似 kernel** | **158／503（31.4%）** | **97.8%** | **11** | **通過** |
| FFD δ=5 | 157／503（31.2%） | 94.2% | 29 | 近似 kernel 比較接近精確版 |
| FFD δ=7 | 160／503（31.8%） | 96.8% | 16 | 一樣 |
| S²ANTA-prop S=128 | 156／503（31.0%） | 93.6% | 32 | 近似 kernel 比較接近精確版 |
| S²ANTA-flash S=2048 | 159／503（31.6%） | 93.8% | 31 | 近似 kernel 比較接近精確版 |

- **標準在回答第一題之前鎖定**（`longbench_v2/lb2_judge.py`，sha256 在 `longbench_v2/results/frozen.sha256`）。檢查：精確版答對率要在 22–36%（官方排行榜上 Llama-3.1-8B-Instruct 不用 CoT 約 30%，亂猜是 25%），而且精確 decode 跟整段 prefill 的答案相同至少 98%。「通過」：跟精確版選同一個答案至少 95%，答對率比精確版低不超過 1 點。「比較接近精確版」：選同一個答案的比例多至少 1 點，答對率比對方低不超過 1 點。
- **差距不是運氣：** 只有近似 kernel 跟精確版同答案、和只有對方跟精確版同答案的題數，FFD δ=5 是 23 對 5，S²ANTA-prop 是 26 對 5，S²ANTA-flash 是 24 對 4（p ≤ 0.001）。FFD δ=7 是 12 對 7（p = 0.36），分不出來；不過 kernel 時間上近似 kernel 比 FFD δ=7 快 1.40 倍（32K，見「結果」）。
- **答對率六種方法都一樣**（31.0–31.8%，跟精確版的差，95% 信賴區間都包含 0）。所以能說的是「近似 kernel 最少改變模型的答案」，**不能說「答得比較準」**。按長短、難易分組，近似 kernel 每一組的答對率都跟精確版相同（改變的 11 題剛好互相抵消）。
- **程式檢查：** 精確 decode 跟整段 prefill 有 502／503 題答案相同，平均 KL 1e-5。
- S²ANTA 論文的 LongBench v2 數字（SDPA 28.4、S²ANTA 28.1–28.8）用別的跑法和抽樣，不能一對一比。

**LongBench v2 這部分的限制：**

1. **只有選答案那一步用近似 attention，prefill 是精確的。** 測的是「會不會改變答案」，不是長篇生成會不會越走越偏。
2. **一個模型、一張卡、一個隨機種子、B=1。** FFD、S²ANTA 只用論文設定。
3. **這裡沒有比時間。** 一題的時間幾乎都花在 prefill；速度請看「結果」的 kernel 時間。

## 做法

`approx.cu` 有六個 kernel，一步解碼跑前五個，`append` 每 64 個 token 跑一次：

1. `qrot`：把這一步的 query 乘上 PCA 基底（每個 KV head 一個 128×64 的矩陣，prefill 時算好），變成 64 維。
2. `scan`：只讀旋轉後的 K 小抄（每個 token 每個 KV head 16 bytes，2-bit），算粗分數和每個 head 的 softmax 分母。沿序列切成 N 塊（N = max(16, S/1024)），每塊一個 thread block。
3. `select`：抽中的機率 = m × 粗 softmax 的平均（同一組 query head 取平均），用 prefix sum 做 systematic sampling，名單用 atomic counter 收集。開頭 64 個 token 和最後 64–127 個 token 一定讀。
4. `gather`：名單均分成 P=16 份（負載平衡），只讀被選中的列的精確 FP16 K、V，權重除以被選中的機率（把沒選到的補回來）。
5. `merge`：穩定 softmax 合併，跟 Split-KV 的合併一樣。
6. `append`：新的 key 離開「最後 64 個 token」之後，才旋轉、量化成小抄，每 64 個 token 做一次。攤提約 0.3 µs／層／步。

**更新小抄：** 小抄的編碼結果跟直接編碼完全相同（100% 的字一致），加進來之後每步慢約 1%（32K：42.1 → 42.7 µs／層；64K：59.2 → 59.5 µs／層）。FFD 的量化更新也沒有算進 FFD 的時間。攤提後約 +10 µs（32 層，約 1%）。打包版在真實 8B（舊文章）上複驗：一步 32 層是 1363–1368 µs（32K）和 1957–1973 µs（64K），鎖定版是 1365／1953 µs，誤差和 KL 也一致（`results/packaged_check.txt`）。

## 限制（一定要一起講）

1. **8B 只看 kernel 時間。** 完整模型的 tokens/s 只有 Qwen2.5-1.5B（見上），而且沒有跟 FFD、S²ANTA 比 tokens/s。
2. **只有一張卡（5070 Ti）、B=1、FP16。** 答題只跑了 LongBench v2，而且只有選答案那一步（見上）。沒有跑 RULER、WikiText-2、MMLU。
3. **準備成本：** prefill 時每層約 28 ms（PCA 的 eigen 分解約 26 ms，沒有優化），32 層約 0.9 秒，只做一次。
4. **多存一份小抄：** KV 的 3.1%（PCA 64 維 2-bit）。
5. **短文沒有優勢：** 合成資料在 8K，PCA 版約 34 µs／層，跟 128 維版（32 µs）差不多；FFD 在 8K 更快。16K 沒量。
6. **KL 每次跑會差約 4 成**（32K 有 0.0040 和 0.0056），所以請看倍數，不要看到小數點。
7. **沒有比的：** MOIRA、SANTA++。FFD 和 S²ANTA 的新版本也沒有比。不要說「贏過所有方法」。

## 跑法

```
python experiments/approx_kernel/test_approx.py      # 編碼一致性、解碼迴圈、更新的成本（合成資料，不用模型）
python experiments/approx_kernel/qwen/test_graph.py  # CUDA Graph 版跟打包版比（合成資料，不用模型）
```

Qwen 的 tokens/s 要在 repo 根目錄跑，需要 Qwen2.5-1.5B 權重和組裡 sweep 產生的 `qwen25_longbench.jsonl`（裡面有文章的 token_ids，沒有放進來）：

```
python experiments/approx_kernel/qwen/qwen_bench.py tune 65536 tune65536.csv 32,64,128 64:16,64:32   # 隨機 token，只用來挑 N、P
python experiments/approx_kernel/qwen/qwen_bench.py run 32768 out qwen25_longbench.jsonl 64,128 64:32
python experiments/approx_kernel/qwen/qwen_bench.py run 65536 out qwen25_longbench.jsonl 64,128 64:32
python experiments/approx_kernel/qwen/qwen_judge.py out
```

8B 的量測需要 Llama-3.1-8B-Instruct 權重、FFD 和 S²ANTA 官方程式。`locked/` 裡的腳本會用到它們；官方程式沒有放進來，請自己 clone：

| 程式 | 版本 |
|---|---|
| FFD | https://github.com/qluoluo/faster-flash-decoding ，commit `ca09458ab1536328e5f46502b27891412733cd6d` |
| S²ANTA | https://github.com/OPUSLab/SANTA ，commit `2e5f861196ec3d634d4b64729609fa7d687937b5` |

LongBench v2 還需要 HF 上的 `THUDM/LongBench-v2`（snapshot `2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9`，放在預設的 HF cache）。`lb2_methods.py` 是鎖定的原檔，路徑沒改：它在 `experiments/approx_kernel/approx_pkg/` 找 `approx.py`，在 `experiments/ext/ffd`、`experiments/ext/santa` 找官方程式。在 repo 根目錄先這樣準備（FFD、S²ANTA 再 checkout 到上表的 commit）：

```
ln -s . experiments/approx_kernel/approx_pkg
git clone https://github.com/qluoluo/faster-flash-decoding experiments/ext/ffd
git clone https://github.com/OPUSLab/SANTA experiments/ext/santa
python experiments/approx_kernel/longbench_v2/lb2_bench.py out test   # 一題自己編的題目，只檢查流程
python experiments/approx_kernel/longbench_v2/lb2_bench.py out all    # 503 題，約 1.2 小時
python experiments/approx_kernel/longbench_v2/lb2_judge.py out 503
```

## 檔案

| 檔案 | 內容 |
|---|---|
| `approx.cu`、`approx_bind.cpp`、`approx.py` | 近似 kernel 和解碼迴圈（含更新小抄） |
| `test_approx.py` | 測試和計時 |
| `figures/` | 4：真實 8B 對 S²ANTA、FFD；5：第一次確認（128 維）；6：第二次確認（PCA 64 維）；7：Qwen2.5-1.5B 的 tokens/s |
| `qwen/` | 接進 Qwen2.5-1.5B：CUDA Graph 版 kernel（`approx_graph.*`，由 `gen_graph.py` 產生）、量測 `qwen_bench.py`、鎖定標準 `qwen_judge.py`、測試 `test_graph.py`、畫圖 `fig_qwen.py` |
| `qwen/results/` | `run/`：時間、品質、判定、跑之前記下的 sha256、精確模型產生的 token；`tune/`：挑 N、P 的隨機 token 量測。啟動腳本 `run.sh` 裡只有作者電腦的路徑，沒有放進來，sha256 仍在清單裡 |
| `longbench_v2/` | LongBench v2：各方法的呼叫方式 `lb2_methods.py`、量測 `lb2_bench.py`、鎖定標準 `lb2_judge.py` |
| `longbench_v2/results/` | `verdict.txt`：判定；`rows.jsonl`：每題每個方法選的字母和四個字母的 logit；`frozen.sha256`：跑之前記下的 sha256；`speed.txt`：先跑 5 題估時間（只用來決定跑全部還是一半）。啟動腳本 `run.sh` 裡只有作者電腦的路徑，沒有放進來，sha256 仍在清單裡 |
| `results/` | 第一次結果（事先鎖定）、兩次確認（時間、KL、判定、文章清單）、描述性的 S²ANTA 比較 |
| `locked/` | 鎖定時的原始檔，`frozen_*.sha256` 是跑之前記下的 sha256。檔名裡的 `ucf` 是近似 kernel 的舊工作名，為了讓 sha256 對得上所以不改。這些腳本需要自己的環境路徑，是證據，不是產品 |

## 跟 proposal 的關係

平行架構（沿 KV 切塊、block 內協作、合併）符合 proposal 的 3.2。抽樣近似和 PCA 小抄不在 proposal 裡。Quantization（RQ2、3.4）只符合一部分：用了 2/4-bit 的 K，但目的是挑 token，不是省記憶體，也不是 INT8 推論，**不能當成完成了 proposal 的量化項目**。
