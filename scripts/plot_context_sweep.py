"""Rebuild figures from summary CSV, no CUDA or extension imports."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from flashdecoding.analysis import CONTEXT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--outdir', required=True)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    df = pd.read_csv(a.input, keep_default_na=False)
    group_cols = [c for c in CONTEXT if c != 'target_seq_len']
    group_cols += [c for c in ['aggregation_scope','dataset_subset','numerical_checks'] if c in df.columns]
    if 'curve_bundle_id' in df:
        group_cols=[c for c in group_cols if c not in ['timestamp','git_commit']]+['curve_bundle_id']
    for idx, (_, group) in enumerate(df.groupby(group_cols, dropna=False, sort=False)):
        first = group.iloc[0]
        time_label=first.get('curve_time_range',first.timestamp)
        git_label=' / '.join(v[:12] for v in str(first.get('curve_git_commits',first.git_commit)).split(' / '))
        fixed_pool=str(first.dataset_revision)=='2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9'
        stem = f'{first.run_id}_{idx}'
        paths = {name: Path(a.outdir)/f'{stem}_{name}.png' for name in
                 ['latency_vs_context','speedup_vs_context','optimal_split_vs_context']}
        for path in paths.values():
            check_output(path, a.overwrite)
        desc = (f"{first.input_source} | {first.gpu_name} {str(first.gpu_uuid)[:16]} | {first['dtype']} | "
                f'B/Hq/Hkv/D={first.batch}/{first.heads_q}/{first.heads_kv}/{first.head_dim}\n'
                f'{first.measurement_mode} | n={group.sample_count.min()}–{group.sample_count.max()} samples/S | '
                f'model={str(first.model_revision)[:12] or "N/A"} | git={git_label}\n'
                f'{time_label} | kernel={first.kernel_version}'
                + (' | SAME ARTICLES at every S' if fixed_pool else
                   ' | AVAILABLE-SUBSET BALANCED; composition varies with S' if first.get('aggregation_scope')=='available_subsets_balanced'
                   else f' | SUPPLEMENTARY subset={first.dataset_subset}' if 'aggregation_scope' in group else ' | formal balanced cohort'))
        lengths = sorted(json.loads(first.requested_seq_lens))
        fig1, ax1 = plt.subplots(figsize=(10,7))
        fig2, ax2 = plt.subplots(figsize=(10,7))
        for n, points in group.groupby('requested_n_split'):
            points = points.set_index('target_seq_len').reindex(lengths).sort_index()
            # Missing candidates remain NaN and produce genuine gaps.
            x = points.index.to_numpy(dtype=float)
            y = points.latency_median_us.to_numpy(dtype=float)
            ax1.plot(x,y,marker='o',label=f'N={n}')
            ax1.fill_between(x,points.latency_p10_us.astype(float),points.latency_p90_us.astype(float),alpha=.12)
            ax2.plot(x,points.speedup_vs_unsplit.astype(float),marker='o',label=f'N={n}')
            ax2.fill_between(x,points.speedup_p10.astype(float),points.speedup_p90.astype(float),alpha=.1)
        best = group.drop_duplicates('target_seq_len').set_index('target_seq_len').reindex(lengths).reset_index()
        x = best.target_seq_len.to_numpy(dtype=float)
        ax2.plot(x,best.oracle_best_speedup.astype(float),'k--',label='oracle-best per sample (post hoc)')
        ax2.fill_between(x,best.oracle_speedup_p10.astype(float),best.oracle_speedup_p90.astype(float),color='k',alpha=.1)
        ax2.axhline(1,color='gray',linestyle=':')
        fig3, ax3 = plt.subplots(figsize=(10,7))
        ax3.step(x,best.oracle_best_split.astype(float),where='mid',marker='o',label='strict argmin of aggregate median')
        ax3.step(x,best.split_within_2pct.astype(float),where='mid',marker='s',linestyle='--',label='smallest N within 2%')
        ax3.set_yticks(sorted(group.requested_n_split.unique()))
        for fig,ax,ylabel,path in [(fig1,ax1,'Latency (µs)',paths['latency_vs_context']),
                                  (fig2,ax2,'Paired speedup vs N=1',paths['speedup_vs_context']),
                                  (fig3,ax3,'Requested split count',paths['optimal_split_vs_context'])]:
            ax.set_xlim(min(lengths)/1.25,max(lengths)*1.25)
            ax.set_xscale('log',base=2)
            measured=set(group.target_seq_len.astype(int))
            for missing in sorted(set(lengths)-measured):
                ax.text(missing,.02,'N/A',ha='center',fontsize=7,transform=ax.get_xaxis_transform())
            labels=[str(s) for s in lengths]
            if first.get('aggregation_scope')=='available_subsets_balanced':
                coverage=group.drop_duplicates('target_seq_len').set_index('target_seq_len')
                labels=[f'{s}\nn={int(coverage.loc[s,"sample_count"])}'+('' if fixed_pool else f'\nsubsets={int(coverage.loc[s,"cohort_subset_count"])}') if s in coverage.index else f'{s}\nN/A' for s in lengths]
            ax.set_xticks(lengths,labels=labels,fontsize=8)
            ax.set_xlabel('Attended KV tokens S')
            ax.set_ylabel(ylabel)
            ax.set_title(desc,fontsize=9)
            ax.grid(True,alpha=.25)
            ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)
            print(path)

if __name__ == '__main__':
    main()
