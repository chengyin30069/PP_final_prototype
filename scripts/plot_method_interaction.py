"""Offline method/factor plots; unavailable methods remain NaN, aliases deduplicated."""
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
    from flashdecoding.method_analysis import GROUP
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,help='method summary CSV')
    p.add_argument('--interactions',help='factor summary CSV (auto-discovered if present)')
    p.add_argument('--outdir',required=True)
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    df=pd.read_csv(a.input,keep_default_na=False)
    outdir=Path(a.outdir)
    factors=Path(a.interactions) if a.interactions else Path(a.input).with_name(Path(a.input).stem+'_interactions.csv')
    inter=pd.read_csv(factors,keep_default_na=False) if factors.exists() and factors.stat().st_size>2 else pd.DataFrame()
    group_keys=[k for k in GROUP if k!='target_seq_len']
    group_keys += [k for k in ['aggregation_scope','dataset_subset','numerical_checks'] if k in df.columns]
    if 'curve_bundle_id' in df:
        group_keys=[k for k in group_keys if k not in ['timestamp','git_commit']]+['curve_bundle_id']
    for group_index,(_,group) in enumerate(df.groupby(group_keys,dropna=False,sort=False)):
        first=group.iloc[0];llm=first.input_source in ['longbench_e2e','long32k_e2e']
        time_label=first.get('curve_time_range',first.timestamp)
        git_label=' / '.join(v[:12] for v in str(first.get('curve_git_commits',first.git_commit)).split(' / '))
        fixed_pool=first.input_source=='long32k_e2e' or str(first.dataset_revision)=='2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9'
        lengths=sorted(json.loads(first.requested_seq_lens))
        title=(f'{first.input_source} | {first.gpu_name} {str(first.gpu_uuid)[:16]} | {first["dtype"]} | '
               f'B/Hq/Hkv/D={first.batch}/{first.heads_q}/{first.heads_kv}/{first.head_dim}\n'
               f'model={str(first.model_revision)[:12]} | {first.measurement_mode} | '
               f'n={group.sample_count.min()}–{group.sample_count.max()} | git={git_label}\n'
               f'{time_label} | {first.kernel_version}'
               + (' | SAME ARTICLES at every S' if fixed_pool else
                  ' | AVAILABLE-SUBSET BALANCED; composition varies with S' if first.get('aggregation_scope')=='available_subsets_balanced'
                  else f' | SUPPLEMENTARY subset={first.dataset_subset}' if 'aggregation_scope' in group else ' | formal balanced cohort'))
        if llm and first.model_id=='Qwen/Qwen2.5-1.5B-Instruct' and 32768 in lengths and int(first.generated_tokens)>1:
            title+=f'\n32K start: native default RoPE extrapolation, {int(first.generated_tokens)-1} positions beyond the 32768 limit'
        def save(fig,ax,name,ylabel):
            path=check_output(outdir/f'{first.run_id}_{group_index}_{name}.png',a.overwrite)
            ax.set_title(title,fontsize=8);ax.set_xlabel('Attended KV tokens S at first decode')
            ax.set_ylabel(ylabel);ax.set_xlim(min(lengths)/1.25,max(lengths)*1.25);ax.set_xscale('log',base=2);ax.set_xticks(lengths,labels=[str(s) for s in lengths])
            if first.get('aggregation_scope')=='available_subsets_balanced':
                coverage=group.drop_duplicates('target_seq_len').set_index('target_seq_len')
                ax.set_xticks(lengths,labels=[f'{s}\nn={int(coverage.loc[s,"sample_count"])}'+('' if fixed_pool else f'\nsubsets={int(coverage.loc[s,"cohort_subset_count"])}') if s in coverage.index else f'{s}\nN/A' for s in lengths],fontsize=8)
            if not (group.sample_count.astype(int)>0).any():
                ax.text(.5,.5,'N/A: no valid common balanced cohort',ha='center',transform=ax.transAxes)
            ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig);print(path)
        metric_plots=[('decode_ms_per_token','latency_vs_context_by_method','Decode ms/token'),
                      ('tokens_per_second','decode_tokens_per_second_vs_context','Decode tokens/s'),
                      ('e2e_latency_ms','e2e_vs_context_by_method','Teacher-forced E2E ms'),
                      ('ttft_ms','ttft_vs_context_by_method','TTFT ms'),
                      ('prefill_latency_ms','prefill_vs_context_by_method','Prefill ms')] if llm else [('total_latency_us','latency_vs_context_by_method','Kernel-only µs')]
        for metric,name,ylabel in metric_plots:
            fig,ax=plt.subplots(figsize=(10,7))
            for method,points in group.groupby('method'):
                points=points.set_index('target_seq_len').reindex(lengths)
                y=pd.to_numeric(points[metric+'_median'],errors='coerce')
                lo=pd.to_numeric(points[metric+'_p10'],errors='coerce');hi=pd.to_numeric(points[metric+'_p90'],errors='coerce')
                ax.plot(lengths,y,marker='o',label=method+(' (N/A)' if y.isna().all() else ''))
                ax.fill_between(lengths,lo,hi,alpha=.12)
            save(fig,ax,name,ylabel)
        if not llm:continue
        # Grouped 2x2 comparison: no duplicate H aliases as independent results.
        fig,ax=plt.subplots(figsize=(10,7));x=np.arange(len(lengths));width=.18
        for i,v in enumerate('ABCD'):
            points=group[group.method==v].set_index('target_seq_len').reindex(lengths)
            y=pd.to_numeric(points.decode_ms_per_token_median,errors='coerce')
            ax.bar(x+(i-1.5)*width,y,width,label=f'{v}/H{i}')
        ax.set_xticks(x,labels=[str(s) for s in lengths]);ax.set_xlabel('Attended KV tokens S');ax.set_ylabel('Decode ms/token')
        ax.set_title(title,fontsize=8);ax.legend();fig.tight_layout()
        path=check_output(outdir/f'{first.run_id}_{group_index}_factor_2x2.png',a.overwrite);fig.savefig(path,dpi=150);plt.close(fig)
        # Filter factorial records by all provenance fields to avoid cross-model mixing.
        selected=inter
        if not inter.empty:
            for k in group_keys:
                selected=selected[selected[k].astype(str)==str(first[k])]
        for metric in ['decode_ms_per_token','e2e_latency_ms']:
            points=selected[selected.metric==metric].set_index('target_seq_len').reindex(lengths) if not selected.empty else pd.DataFrame(index=lengths)
            for name,curves,ylabel in [('combined_speedup_vs_context',['speedup_split','speedup_compile','speedup_combined','expected_if_independent'],'Paired speedup vs A'),
                                       ('interaction_ratio_vs_context',['interaction_ratio'],'Interaction ratio (not significance)')]:
                fig,ax=plt.subplots(figsize=(10,7))
                for curve in curves:
                    y=pd.to_numeric(points.get(curve+'_median',pd.Series(index=lengths,dtype=float)),errors='coerce')
                    ax.plot(lengths,y,marker='o',label=curve+(' (N/A)' if y.isna().all() else ''))
                    if curve+'_p10' in points:ax.fill_between(lengths,pd.to_numeric(points[curve+'_p10'],errors='coerce'),pd.to_numeric(points[curve+'_p90'],errors='coerce'),alpha=.12)
                ax.axhline(1,color='gray',linestyle=':')
                save(fig,ax,metric+'_'+name,ylabel)

if __name__=='__main__':main()
