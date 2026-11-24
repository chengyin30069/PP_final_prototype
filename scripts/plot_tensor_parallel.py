"""Draw single-GPU and TP benchmark figures from existing CSVs, without CUDA."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_STYLES = {
    'hf_sdpa_default': ('HF default SDPA', '#202C42', '--', 'D'),
    'eager_fp16': ('Eager FP16', '#9B5274', '--', 'v'),
    'sdpa_math': ('SDPA math', '#6F5AA8', '--', '^'),
    'sdpa_efficient': ('SDPA efficient', '#586478', '--', 'D'),
    'sdpa_flash': ('SDPA Flash (PyTorch)', '#007785', '--', 'X'),
}
SPLIT_COLORS = ['#586478', '#8A4991', '#85632E', '#37937C', '#376BC2', '#D25428', '#806B13', '#A53969']
SPLIT_MARKERS = ['v', 'P', 'x', 's', '^', 'o', '*', 'p']
DEFAULT_SPLIT_STYLES = (2, 4, 8, 16, 32, 64, 128, 256)
TIMING_LABELS = {
    'prefill_ms': 'Prefill latency (ms)',
    'ttft_ms': 'Time to first token (ms)',
    'e2e_ms': 'End-to-end latency (ms)',
}

def length_label(length):
    return f'{length // 1024}K' if length >= 1024 and length % 1024 == 0 else str(length)


def plot_metric(ax, data, lengths, metric, ylabel, log_base=None):
    groups = data.groupby(['method', 'n_split'])
    extra_splits = sorted({n for _, n in groups.groups if n > 0 and n not in DEFAULT_SPLIT_STYLES})
    split_counts = [*DEFAULT_SPLIT_STYLES, *extra_splits]
    paired = 'custom_per_head' in data.method.values
    for (method, n), rows in sorted(groups, key=lambda group: (group[0][1] == 0, group[0][1], group[0][0])):
        if n:
            i = split_counts.index(n)
            variant = 'Per-head' if method == 'custom_per_head' else 'Shared-read' if paired else 'Custom'
            label, color, line, marker = (f'{variant} N={n}', SPLIT_COLORS[i % len(SPLIT_COLORS)],
                                          ':' if method == 'custom_per_head' else '-', SPLIT_MARKERS[i % len(SPLIT_MARKERS)])
        else:
            label, color, line, marker = METHOD_STYLES[method]
        values = rows.set_index('target_seq_len')[metric].reindex(lengths)
        ax.plot(lengths, values, label=label, color=color, linestyle=line, marker=marker,
                linewidth=1.7, markersize=4)
    ax.set_xscale('log', base=2)
    ax.set_xticks(lengths, labels=[length_label(n) for n in lengths])
    ax.set_xlim(min(lengths) / 1.15, max(lengths) * 1.15)
    if log_base:
        ax.set_yscale('log', base=log_base)
    ax.set_xlabel('Prompt tokens')
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.22)
    ax.spines[['top', 'right']].set_visible(False)


def run_details(run_dir):
    metadata = json.loads((run_dir / 'run.json').read_text())
    return metadata, sorted(map(int, metadata['samples_by_length']))


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return path


def save_comparison(data, lengths, title, metric, ylabel, path, log_base=None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), layout='constrained')
    plot_metric(axes[0], data, lengths, metric, ylabel, log_base)
    if 'speedup_vs_official' in data:
        speedup_metric, baseline = 'speedup_vs_official', 'HF default SDPA'
    else:
        speedup_metric, baseline = 'speedup_vs_n1', 'custom N=1'
    plot_metric(axes[1], data, lengths, speedup_metric, f'Paired speedup vs {baseline} (×)', log_base=2)
    axes[1].axhline(1, color='#667085', linewidth=.9, linestyle=':', zorder=0)
    axes[0].legend(fontsize=8, ncols=3)
    fig.suptitle(title)
    return save(fig, path)


def plot_split_grid(backend, llm, lengths, title, path, *, metric='speedup_vs_official', baseline='HF default SDPA'):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout='constrained')
    for ax, data, label in zip(axes, (backend, llm), ('Kernel latency speedup', 'LLM decode TPS speedup')):
        grid = data.loc[data.n_split.gt(0) & ~data.method.eq('custom_per_head')].pivot(
            index='n_split', columns='target_seq_len', values=metric).reindex(columns=lengths)
        ratios = grid.to_numpy(dtype=float)
        log_ratios = np.log2(ratios)
        limit = max(1, np.nanmax(np.abs(log_ratios)))
        chart = ax.imshow(log_ratios, aspect='auto', cmap='BrBG', vmin=-limit, vmax=limit)
        for row, column in np.ndindex(ratios.shape):
            ratio = ratios[row, column]
            if np.isfinite(ratio):
                color = 'white' if abs(log_ratios[row, column]) > limit * .68 else 'black'
                ax.text(column, row, f'{ratio:.2f}×', ha='center', va='center', color=color, fontsize=8)
        ax.set_xticks(range(len(lengths)), labels=[length_label(n) for n in lengths])
        ax.set_yticks(range(len(grid.index)), labels=grid.index)
        ax.set_ylabel('Split count N')
        ax.set_title(label)
        fig.colorbar(chart, ax=ax, label='log₂(speedup)', shrink=.86)
    axes[-1].set_xlabel('Prompt tokens')
    fig.suptitle(f'{title}  |  {baseline} baseline')
    return save(fig, path)


def plot_run(run_dir):
    metadata, lengths = run_details(run_dir)
    backend = pd.read_csv(run_dir / 'backends_summary.csv')
    llm = pd.read_csv(run_dir / 'llm_summary.csv')
    raw = pd.read_csv(run_dir / 'llm.csv')

    cohort = list(metadata['samples_by_length'].values())
    samples = str(cohort[0]) if min(cohort) == max(cohort) else f'{min(cohort)}–{max(cohort)}'
    mode = 'Single GPU' if metadata['tp_size'] == 1 else f"TP={metadata['tp_size']}"
    title = f"{metadata['model_id']}  |  {mode}  |  {samples} prompts per length"
    frames = [frame if 'batch_size' in frame else frame.assign(batch_size=1)
              for frame in (backend, llm, raw)]
    batches = sorted(frames[1]['batch_size'].unique())
    paths = []
    for batch in batches:
        out = run_dir / 'figures'
        if len(batches) > 1 or batch != 1:
            out /= f'batch_{batch}'
        subset = [frame[frame.batch_size.eq(batch)] for frame in frames]
        paths.extend(plot_batch(*subset, lengths, title, out, metadata['tp_size'], batch))
    return paths


def plot_batch(backend, llm, raw, lengths, title, figures, tp_size, batch):
    title += f'  |  B={batch}'
    paths = [
        save_comparison(backend, lengths, title + '  |  Decode attention kernel',
                        'latency_us_median', 'Backend latency (µs)',
                        figures / 'backend' / 'latency_and_speedup.png', log_base=10),
        save_comparison(llm, lengths, title + '  |  Decode',
                        'tokens_per_second_median', 'Aggregate decode throughput (tokens/s)',
                        figures / 'llm' / 'throughput_and_speedup.png'),
    ]
    keys = ['target_seq_len', 'method', 'n_split']
    per_article = raw.groupby([*keys, 'sample_id'], as_index=False)[list(TIMING_LABELS)].median()
    timing = per_article.groupby(keys, as_index=False)[list(TIMING_LABELS)].median()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3), layout='constrained')
    for ax, (metric, ylabel) in zip(axes, TIMING_LABELS.items()):
        plot_metric(ax, timing, lengths, metric, ylabel, log_base=10)
    axes[0].legend(fontsize=8, ncols=2)
    fig.suptitle(title + '  |  Serving latency')
    paths.append(save(fig, figures / 'llm' / 'latency.png'))
    if tp_size == 1:
        paths.append(plot_split_grid(backend, llm, lengths, title, figures / 'split_sweep.png'))
        if 'speedup_vs_per_head' in backend and 'speedup_vs_per_head' in llm:
            paths.append(plot_split_grid(backend, llm, lengths, title, figures / 'shared_read_vs_per_head.png',
                                         metric='speedup_vs_per_head', baseline='Per-head Split-KV'))
    return paths


def plot_overview(run_dirs, path, reused_runs=()):
    runs = []
    for run_dir in run_dirs:
        metadata, lengths = run_details(run_dir)
        summary = pd.read_csv(run_dir / 'llm_summary.csv')
        if 'batch_size' not in summary:
            summary = summary.assign(batch_size=1)
        runs.append((run_dir.name, metadata, lengths, summary))
    all_lengths = sorted({length for _, _, lengths, _ in runs for length in lengths})
    batches = sorted({b for _, _, _, summary in runs for b in summary.batch_size})
    fig, axes = plt.subplots(len(batches), len(runs), figsize=(5.5 * len(runs), 4.1 * len(batches)),
                             layout='constrained', squeeze=False, sharey='row')
    for row, batch in zip(axes, batches):
        for ax, (name, metadata, _, summary) in zip(row, runs):
            data = summary[summary.batch_size.eq(batch)]
            if data.empty:
                ax.set_visible(False)
                continue
            plot_metric(ax, data, all_lengths, 'tokens_per_second_median', 'Aggregate decode TPS')
            mode = 'Single GPU' if metadata['tp_size'] == 1 else f"TP={metadata['tp_size']}"
            suffix = '  |  Reused data' if name in reused_runs else ''
            ax.set_title(f"{metadata['model_id'].split('/')[-1]}  |  {mode}  |  B={batch}{suffix}")
        first = next((ax for ax in row if ax.get_visible()), None)
        if first is not None:
            first.legend(fontsize=8, ncols=3)
    fig.suptitle('Decode throughput across models and batch sizes')
    return save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dirs', nargs='+', type=Path, help='run folders containing the CSVs and run.json')
    parser.add_argument('--overview', type=Path, help='optional output PNG comparing model throughput')
    parser.add_argument('--reused-runs', nargs='+', default=[], help='directory names to label as reused in the overview')
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        for path in plot_run(run_dir):
            print(path)
    if args.overview:
        print(plot_overview(args.run_dirs, args.overview, args.reused_runs))


if __name__ == '__main__':
    main()
