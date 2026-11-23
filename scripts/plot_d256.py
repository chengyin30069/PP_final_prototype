"""Render paired D=256 diagnostics from benchmark raw rows."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


TIMINGS = ['stage1_latency_us', 'stage2_latency_us', 'total_latency_us']
LABELS = {'legacy': 'Legacy runtime-D', 'specialized': 'D=256 specialized',
          'pytorch_default_sdpa': 'PyTorch default SDPA'}


def plot_methods(ax, data, metric):
    for method, rows in data.groupby('method', sort=False):
        rows = rows.sort_values('target_seq_len')
        ax.plot(rows.target_seq_len, rows[f'{metric}_median'], marker='o', label=LABELS[method])
        ax.fill_between(rows.target_seq_len, rows[f'{metric}_p10'], rows[f'{metric}_p90'], alpha=.15)
    lengths = sorted(data.target_seq_len.unique())
    ax.set_xscale('log', base=2)
    ax.set_xticks(lengths, labels=[f'{n // 1024}K' for n in lengths])
    ax.set_yscale('log')
    ax.set_ylabel('Latency (µs)')
    ax.grid(alpha=.25)


def render(outdir):
    raw = pd.read_csv(outdir/'raw.csv')
    keys = ['target_seq_len', 'sample_id', 'snapshot_sha256', 'method', 'n_split']
    stats = {}
    for col in TIMINGS:
        stats[f'{col}_median'] = (col, 'median')
        stats[f'{col}_p10'] = (col, lambda x: x.quantile(.1))
        stats[f'{col}_p90'] = (col, lambda x: x.quantile(.9))
    summary = raw.groupby(keys, as_index=False).agg(**stats)
    summary.to_csv(outdir/'summary.csv', index=False)
    custom = summary[summary.method.ne('pytorch_default_sdpa')]
    specialized = custom[custom.method.eq('specialized')]
    best = specialized.sort_values(['total_latency_us_median', 'n_split']).drop_duplicates('target_seq_len')
    best = best.sort_values('target_seq_len')
    best.to_csv(outdir/'best_split.csv', index=False)
    figures = outdir/'figures'
    figures.mkdir(exist_ok=True)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout='constrained')
    for ax, (n, group) in zip(axes.flat, custom.groupby('n_split')):
        plot_methods(ax, group, 'stage1_latency_us')
        ax.set_title(f'N={n}')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('D=256 CUDA Stage 1 · RTX 3090 Ti · paired real QKV')
    fig.savefig(figures/'stage1_by_split.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout='constrained')
    sdpa = summary[summary.n_split.eq(0)]
    plot_methods(axes[0], pd.concat([custom[custom.n_split.eq(64)], sdpa]), 'total_latency_us')
    axes[0].set_title('End-to-end attention · N=64')
    axes[0].legend(fontsize=8)
    fastest_legacy = custom[custom.method.eq('legacy')].sort_values(['total_latency_us_median', 'n_split'])
    fastest_legacy = fastest_legacy.drop_duplicates('target_seq_len')
    plot_methods(axes[1], pd.concat([fastest_legacy, best, sdpa]), 'total_latency_us')
    axes[1].set_title('Best measured N per implementation')
    fig.savefig(figures/'total_latency.png', dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.8), layout='constrained')
    ax.plot(best.target_seq_len, best.n_split, marker='o')
    ax.set_xscale('log', base=2)
    ax.set_xticks(best.target_seq_len, labels=[f'{n//1024}K' for n in best.target_seq_len])
    ax.set_yscale('log', base=2)
    ax.set_yticks(sorted(specialized.n_split.unique()), labels=sorted(specialized.n_split.unique()))
    ax.set(xlabel='Context tokens', ylabel='Split count N', title='D=256 specialized · fastest median total')
    ax.grid(alpha=.25)
    fig.savefig(figures/'optimal_split.png', dpi=170)
    plt.close(fig)
