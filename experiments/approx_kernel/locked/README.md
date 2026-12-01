# locked：鎖定標準時的原始檔

跑新文章**之前**記下的 sha256 在 `frozen_confirm2bit.sha256`（2-bit、128 維）和 `frozen_confirm3.sha256`（PCA 64 維）。這裡的檔案是當時的內容，沒有改過。

`confirm.sh`、`confirm3.sh`（啟動腳本，只設環境和依序執行）和 `docs.json`（文章內容）沒有放進來，因為裡面是作者電腦的路徑或資料集文章，sha256 仍列在清單裡。

檔名裡的 `ucf` 是近似 kernel 的舊工作名；`ucf.cu`／`ucf4.cu` 就是現在 `approx.cu` 的前身（`approx.cu` 另外加了更新小抄、把最後一段的長度拆開）。腳本裡的路徑（`~/gqa_proto_out` 等）是作者電腦上的，別台機器要自己改；`ucf.py`（以及會 import 它的 `ucf4.py`）需要 `proto2.py`，裡面是精確版的合併 kernel，這裡沒有放，所以這些腳本只能看、不能直接跑。
