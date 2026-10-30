"""Plot real-QKV split latency, paired speedup and optimal N from CSV."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from flashdecoding.method_analysis import GROUP
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True)
    p.add_argument('--outdir',required=True)
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    data=pd.read_csv(a.input,keep_default_na=False)
    keys=[k for k in GROUP if k!='target_seq_len']
    if 'numerical_checks' in data:keys.append('numerical_checks')
    for index,(_,group) in enumerate(data.groupby(keys,dropna=False,sort=False)):
        first=group.iloc[0]
        lengths=sorted(json.loads(first.requested_seq_lens))
        title=f'{first.model_id} | {first.gpu_name} | real LongBench v2 QKV\npaired samples per S: {group.sample_count.min()}–{group.sample_count.max()}'
        def save(fig,ax,name,label):
            ax.set_xscale('log',base=2);ax.set_xticks(lengths,labels=lengths)
            ax.set_xlabel('Attended KV tokens S');ax.set_ylabel(label)
            ax.set_title(title,fontsize=9);ax.grid(alpha=.2);ax.legend(fontsize=8)
            fig.tight_layout()
            path=check_output(Path(a.outdir)/f'{first.run_id}_{index}_{name}.png',a.overwrite)
            fig.savefig(path,dpi=150);plt.close(fig);print(path)
        for metric,name,label in [('total_latency_us','latency_vs_context','Kernel latency (µs)'),
                                  ('paired_speedup','speedup_vs_context','Paired speedup vs N=1')]:
            fig,ax=plt.subplots(figsize=(10,6))
            for method,points in sorted(group.groupby('method'),key=lambda x:int(x[0][2:])):
                points=points.set_index('target_seq_len').reindex(lengths)
                values=[pd.to_numeric(points[f'{metric}_{stat}'],errors='coerce') for stat in ['median','p10','p90']]
                ax.plot(lengths,values[0],marker='o',label=method)
                ax.fill_between(lengths,values[1],values[2],alpha=.1)
            save(fig,ax,name,label)
        strict=[];practical=[]
        for length in lengths:
            points=group[group.target_seq_len==length].copy()
            points['latency']=pd.to_numeric(points.total_latency_us_median,errors='coerce')
            points['n']=points.method.str[2:].astype(int)
            points=points[points.latency.gt(0)].sort_values(['latency','n'])
            strict.append(points.iloc[0].n if len(points) else np.nan)
            practical.append(points[points.latency<=points.latency.min()*1.02].n.min() if len(points) else np.nan)
        fig,ax=plt.subplots(figsize=(10,6))
        ax.plot(lengths,strict,marker='o',label='argmin latency (ties: lower N)')
        ax.plot(lengths,practical,marker='s',label='smallest N within 2% of minimum')
        ax.set_yscale('log',base=2)
        save(fig,ax,'optimal_split_vs_context','Split count N')


if __name__=='__main__':main()
