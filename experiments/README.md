# GQA decode-attention kernels in CUDA

中文說明：[共用讀取 kernel](shared_read_kernel/README.md)、[近似 kernel](approx_kernel/README.md)、[結果整理](summary/README.md)。

This folder is one member's part of a team project for the Parallel Programming course at NYCU (Fall 2026). The rest of the repository holds the team's split-KV Flash-Decoding kernel, called **main** below. This folder adds two CUDA C++ decode-attention kernels for models with grouped-query attention (GQA):

- **Shared-read kernel (exact).** One thread block computes all the query heads that share a KV head, so each block reads the shared K/V once for the whole group.
- **Approximate kernel.** A 2-bit, PCA-projected copy of the keys is scanned to estimate attention weights. Keys are sampled in proportion to those estimates, and exact FP16 attention runs only on the sampled keys, each weighted by the inverse of its sampling probability.

Author of this folder: [Dan-Yi-Chen](https://github.com/Dan-Yi-Chen). All measurements: one RTX 5070 Ti (16 GB) under WSL2, FP16, CUDA 12.8, PyTorch 2.8.

## Results

The baseline is the team's: the default attention path of Hugging Face Transformers (SDPA), called **HF default** below. "Whole model" means tokens/s of full decoding at batch size 1.

| | Result |
|---|---|
| Whole model, exact (shared-read kernel + preallocated KV + CUDA Graph) | **2.1–5.6× HF default** on Qwen2.5-1.5B and Llama-3.2-1B, 128 to 64K tokens of context (5.5–5.6× at 64K). Generated tokens are identical to HF. |
| Whole model, approximate kernel (Qwen2.5-1.5B) | **4.3× HF default at 32K, 7.0× at 64K.** Same next token as exact at 96.6–97.7% of positions. |
| Attention kernel alone, exact | **80–90% of peak memory bandwidth** at long context; 4.8–6.4× faster than main (each at its best N); about equal to PyTorch's built-in Flash attention (1–7% faster, with overlapping ranges). |
| Approximate kernel vs. FFD and S²ANTA (Llama-3.1-8B, 32K and 64K, attention time per decode step) | **1.3–1.6× faster than FFD** with lower KL (about 0.005 vs. 0.04–0.13). **3.0–3.9× faster than S²ANTA** with similar or lower KL. |
| LongBench v2, all 503 questions (Llama-3.1-8B-Instruct) | The approximate kernel changes **11** answers compared with exact attention (FFD: 16–29, S²ANTA: 31–32). Accuracy is 31.4%, the same as exact. |

Every number in the figures, with the code that computes it from the result files: [summary/figures_en/summary.md](summary/figures_en/summary.md), [summary/make_figures.py](summary/make_figures.py).

![Qwen2.5-1.5B whole-model decoding speed](summary/figures_en/1_speed_qwen.png)

![Whole-model decoding speed vs. context length](summary/figures_en/2_speed_vs_length.png)

### Where the speedup over HF comes from

- HF default already calls PyTorch's Flash attention kernel. It is slow mainly because it first copies the shared K/V once per query head (`repeat_kv`) and grows the cache with `torch.cat` at every step.
- At the kernel level, the shared-read kernel matches PyTorch's built-in Flash attention when that kernel gets the same input without the copies. It does not beat it.
- The end-to-end gain comes from three things together: reading shared K/V once, writing new K/V in place (preallocated cache), and replaying a whole decode step as one CUDA Graph, which removes most of the CPU launch overhead at batch size 1.
- At short context almost all of the gain is the CUDA Graph. From 8K up the kernel matters: with the same preallocation and CUDA Graph applied to main, the shared-read kernel is still 1.2–3.2× faster.
- HF's own static cache does not close the gap. With `StaticCache` and `torch.compile`, Qwen2.5-1.5B at 64K runs at 6.9 tokens/s (vs. 122), because the attention mask makes PyTorch fall back from the split-KV Flash kernel to a slower one.

## Shared-read kernel (exact)

Qwen2.5-1.5B has 12 query heads and 2 KV heads, so 6 query heads share each K/V (4 in Llama-3.2-1B). The kernel splits the sequence into N chunks and merges them afterwards, as in Flash-Decoding. One thread block computes a whole group of query heads, and it also:

1. keeps loads for 4 token rows in flight per thread group, so threads rarely wait on memory;
2. reduces within a group by recursive halving/doubling (the same pattern as MPI Allreduce), which needs fewer shuffles;
3. loads 8 bytes per thread at a time;
4. has no block-wide barrier inside the token loop, and merges the chunks in parallel.

The ablation below removes one of these at a time. The biggest gains come from keeping several loads in flight and from the reduction pattern. Sharing the read matters less than expected (1.1–1.7×), probably because the L2 cache absorbs most of the repeated reads. Computing a whole GQA group in one block follows the Head Group Fusion idea in the appendix of the [FlashInfer paper](https://arxiv.org/abs/2501.01005); it is not new here.

Around the kernel:

- **Preallocated KV:** each step writes the new K/V in place instead of `torch.cat` copying the whole cache.
- **CUDA Graph:** one decode step (embedding, all layers, lm_head) is recorded once and replayed for every token. The kernels read the current length from GPU memory, so the same graph keeps working as the cache grows, with no re-recording or padding.
- **Choosing N:** `auto_n.py` fits a small cost model from three short runs at startup and picks N for each length. Over 168 kernel cases it is on average 1.7% slower than the best N tried (main: 0.5%), against 10.6–37.6% for any fixed N. One term of the model was added after looking at failures on this test set, so the set is not fully held out.

![Attention kernel time vs. the time to read the KV cache once](summary/figures_en/3_kernel_bandwidth.png)

![Ablation of the shared-read kernel](summary/figures_en/4_ablation.png)

## Approximate kernel

One decode step runs five kernels (`approx_kernel/approx.cu`):

1. **qrot:** project the query onto a per-KV-head PCA basis (128 → 64 dimensions, computed once at prefill).
2. **scan:** read only the 2-bit sketch of the projected keys (16 bytes per token per KV head) and compute coarse scores and softmax denominators, split over N = max(16, S/1024) blocks.
3. **select:** give each token a sampling probability of m × its coarse softmax weight (averaged over the query heads in the group), with m = max(512, S/64), and draw by systematic sampling over a prefix sum. The first 64 and the most recent 64–127 tokens are always kept.
4. **gather:** read the exact FP16 K and V of the selected tokens only, split evenly into P parts for load balance, and weight each token by 1 / its sampling probability.
5. **merge:** numerically stable softmax merge, as in split-KV.

A sixth kernel adds new keys to the sketch every 64 tokens (about 1% of step time). The sketch takes 3.1% extra memory on top of the KV cache. Building the PCA basis costs about 28 ms per layer at prefill (not optimized).

FFD and S²ANTA were run from their authors' code with the settings from their papers ([FFD](https://github.com/qluoluo/faster-flash-decoding), [S²ANTA](https://github.com/OPUSLab/SANTA)).

![Approximate kernel vs. FFD and S2ANTA](summary/figures_en/5_approx_vs_papers.png)

![LongBench v2](summary/figures_en/6_longbench_v2.png)

## How the results were checked

- **Exact kernels:** 1,350 random inputs against an FP64 reference (max relative error 2.6e-4, the same as main). On both models, generated tokens match HF exactly at B=1 (2K, 32K, 64K) and B=4 (2K, 8K), with and without CUDA Graph.
- **Timing:** whole-model numbers are medians over 3 LongBench v2 articles × 3 trials. Kernel timings flush L2 before each run.
- **Approximate kernel:** for the FFD comparison, the Qwen2.5-1.5B tokens/s run and LongBench v2, the pass/fail criteria were written down and hashed (sha256) before the run, and the confirmation runs used articles not seen during tuning. The S²ANTA timing comparison is descriptive.
- **LongBench v2:** the approximate kernel changes fewer answers than FFD δ=5 and both S²ANTA settings (p ≤ 0.001). Against FFD δ=7 the difference is not significant (p = 0.36). Accuracy is the same for all six methods within noise, so the claim is "changes the model's answers least", not "more accurate".

## Limitations

- One GPU (RTX 5070 Ti) under WSL2. Not yet run on the T4 the course targets, or on other GPUs.
- Mostly batch size 1. Batch size 4 only up to 32K (64K at B=4 does not fit in 16 GB).
- Whole-model results are on 1–1.5B models. Llama-3.1-8B is measured only as attention-kernel time and LongBench v2 answers.
- Head dimensions 64 and 128 only.
- LongBench v2 replaces attention only at the answer step; the prompt is prefilled exactly. It does not test long free-form generation, where the approximate kernel drifts from exact earlier.
- Not compared with MOIRA, SANTA++, vLLM, or newer versions of FFD and S²ANTA.
- 64K is beyond Qwen2.5-1.5B's native 32K context (the same setting as the team's benchmark).
- Both kernels are prototypes and are not wired into the team's `flashdecoding/` package.

## Running it

From the repository root, in the team's Python environment (see the [top-level README](../README.md)):

```bash
python experiments/shared_read_kernel/check.py                # exact kernel vs. FP64
python experiments/shared_read_kernel/bench_kernel.py kernel.csv
python experiments/approx_kernel/test_approx.py               # approximate kernel, synthetic data
python experiments/summary/make_figures.py --lang en          # redraw these figures from the result files
```

Whole-model runs need the model weights and the team's LongBench v2 manifests. The 8B comparisons also need Llama-3.1-8B-Instruct and the FFD and S²ANTA code. The full commands are in the Chinese READMEs linked at the top.

## References

- Flash-Decoding (split-KV attention for decoding; the basis of the team's kernel): [Stanford CRFM blog, 2023](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
- FlashInfer, Head Group Fusion (appendix A): [arXiv:2501.01005](https://arxiv.org/abs/2501.01005)
- FFD: [qluoluo/faster-flash-decoding](https://github.com/qluoluo/faster-flash-decoding)
- S²ANTA: [OPUSLab/SANTA](https://github.com/OPUSLab/SANTA)
- LongBench v2: [THUDM/LongBench-v2](https://huggingface.co/datasets/THUDM/LongBench-v2)
