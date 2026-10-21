"""CPU-only optional heatmap, stage breakdown and dataset coverage figures."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from flashdecoding.analysis import CONTEXT,truth,eligible_measurements
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',required=True);p.add_argument('--summary',required=True)
    p.add_argument('--outdir',required=True);p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    summary=pd.read_csv(a.summary,keep_default_na=False);raw=pd.read_csv(a.raw,keep_default_na=False)
    columns=[k for k in CONTEXT if k!='target_seq_len']
    columns += ['numerical_checks'] if 'numerical_checks' in summary else []
    for i,(_,group) in enumerate(summary.groupby(columns,dropna=False,sort=False)):
        first=group.iloc[0];lengths=json.loads(first.requested_seq_lens);splits=sorted(group.requested_n_split.unique())
        title=(f'{first.input_source} | {first.gpu_name} {str(first.gpu_uuid)[:16]} | {first["dtype"]} | '
               f'B/Hq/Hkv/D={first.batch}/{first.heads_q}/{first.heads_kv}/{first.head_dim}\n'
               f'model={str(first.model_revision)[:12] or "N/A"} | {first.measurement_mode} | '
               f'n={group.sample_count.min()}–{group.sample_count.max()} | git={str(first.git_commit)[:12]}\n'
               f'{first.timestamp} | {first.kernel_version}')
        def save(fig,name):
            fig.suptitle(title,fontsize=8);fig.tight_layout(rect=(0,0,1,.91))
            path=check_output(Path(a.outdir)/f'{first.run_id}_{i}_{name}.png',a.overwrite)
            fig.savefig(path,dpi=150);plt.close(fig);print(path)
        pivot=group.pivot(index='requested_n_split',columns='target_seq_len',values='latency_median_us').reindex(index=splits,columns=lengths)
        fig,ax=plt.subplots(figsize=(10,7));cm=plt.get_cmap('viridis').copy();cm.set_bad('lightgray')
        image=ax.imshow(np.ma.masked_invalid(pivot.to_numpy(dtype=float)),aspect='auto',cmap=cm)
        ax.set_xticks(range(len(lengths)),labels=lengths);ax.set_yticks(range(len(splits)),labels=splits)
        ax.set_xlabel('Attended KV tokens S');ax.set_ylabel('Requested N');fig.colorbar(image,ax=ax,label='Median latency µs (missing = gray)')
        save(fig,'latency_heatmap')
        points=group[group.target_seq_len==max(group.target_seq_len)].sort_values('requested_n_split')
        fig,ax=plt.subplots(figsize=(10,7));x=np.arange(len(points))
        ax.bar(x,points.stage1_median_us,label='stage1 separately timed')
        ax.bar(x,points.stage2_median_us,bottom=points.stage1_median_us,label='merge separately timed')
        ax.plot(x,points.latency_median_us,'ko-',label='full total (independent measurement)')
        ax.set_xticks(x,labels=points.requested_n_split);ax.set_xlabel(f'N at S={max(group.target_seq_len)}');ax.set_ylabel('µs');ax.legend()
        save(fig,'stage_breakdown')
        selected=raw
        for key in columns:selected=selected[selected[key].astype(str)==str(first[key])]
        successful=selected[(selected.status=='ok')&eligible_measurements(selected)]
        counts=successful.groupby('target_seq_len').sample_key.nunique().reindex(lengths,fill_value=0)
        fig,ax=plt.subplots(figsize=(10,7));x=np.arange(len(lengths))
        ax.bar(x,counts,label='measured distinct samples');ax.set_xticks(x,labels=lengths)
        ax.set_xlabel('Attended KV tokens S');ax.set_ylabel('Valid sample count')
        if first.input_source=='longbench_qkv':
            unique=successful.drop_duplicates(['sample_key','target_seq_len']).copy()
            unique['truncated_fraction']=1-unique.target_seq_len.astype(float)/unique.original_tokens.astype(float)
            fractions=unique.groupby('target_seq_len').truncated_fraction.median().reindex(lengths)
            other=ax.twinx();other.plot(x,fractions,'ro-',label='median truncated fraction');other.set_ylabel('Truncated fraction');other.set_ylim(0,1)
        ax.legend();save(fig,'dataset_coverage')

if __name__=='__main__':main()
