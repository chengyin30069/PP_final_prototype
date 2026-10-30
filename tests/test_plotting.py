"""Regression for real full-run crashes when an entire panel is unavailable."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from flashdecoding.method_analysis import GROUP,LLM_METRICS,KERNEL_METRICS

@pytest.mark.parametrize('kind',['kernel','llm'])
def test_all_na_method_panel_renders_on_cpu(tmp_path,kind):
    base={k:'' for k in GROUP}
    base.update(run_id='all_na',input_source='longbench_e2e' if kind=='llm' else 'longbench_qkv',
                dtype='fp16',gpu_name='Tesla T4',gpu_uuid='uuid',target_seq_len=32768,
                requested_seq_lens='[128, 16384, 32768]',sample_count=0,status='unavailable',aliases='')
    metrics=LLM_METRICS if kind=='llm' else KERNEL_METRICS
    rows=[]
    for method in ('ABCD' if kind=='llm' else ['custom_unsplit','custom_split']):
        row=dict(base,method=method)
        for metric in metrics:
            for stat in ['median','p10','p90']:row[f'{metric}_{stat}']=np.nan
        rows.append(row)
    summary=tmp_path/'summary.csv';pd.DataFrame(rows).to_csv(summary,index=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    result=subprocess.run([sys.executable,'scripts/plot_method_interaction.py','--input',str(summary),
                           '--outdir',str(tmp_path/'figures')],capture_output=True,text=True,env=env,
                           cwd=Path(__file__).resolve().parents[1])
    assert result.returncode==0,result.stderr
    pngs=list((tmp_path/'figures').glob('*.png'))
    assert len(pngs)==(10 if kind=='llm' else 1)
    assert all(path.stat().st_size>1000 for path in pngs)


def test_no_gate_factorial_summary_renders_with_policy_provenance(tmp_path):
    from flashdecoding.method_analysis import summarize_methods
    rows=[]
    for method,latency in zip('ABCD',[10,8,7,6]):
        row={k:'' for k in GROUP}
        row.update(run_id='no_gate',input_source='longbench_e2e',variant=method,aliases=method,
                   sample_id='sample',sample_key='sample',cohort_rank=0,
                   balanced_cohort=True,status='ok',valid=False,measurement_eligible=True,numerical_checks='disabled',
                   model_revision='model',dataset_revision='data',tokenizer_revision='tok',prompt_sha256='prompt',
                   reference_tokens_sha256='same',target_seq_len=512,trial=0)
        row.update({metric:latency for metric in LLM_METRICS})
        rows.append(row)
    tables=summarize_methods(pd.DataFrame(rows),'llm');summary=tmp_path/'summary.csv'
    tables['summary'].to_csv(summary,index=False)
    tables['interactions'].to_csv(tmp_path/'summary_interactions.csv',index=False)
    result=subprocess.run([sys.executable,'scripts/plot_method_interaction.py','--input',str(summary),
                           '--outdir',str(tmp_path/'figures')],capture_output=True,text=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),cwd=Path(__file__).resolve().parents[1])
    assert result.returncode==0,result.stderr
    assert len(list((tmp_path/'figures').glob('*.png')))==10

def test_split_sweep_renders_latency_speedup_and_optimal_n(tmp_path):
    base={k:'' for k in GROUP}
    base.update(run_id='split',input_source='longbench_qkv',model_id='Qwen/Qwen2.5-1.5B-Instruct',gpu_name='Tesla T4',
                requested_seq_lens='[128, 65536]',sample_count=2)
    rows=[]
    for length in [128,65536]:
        for n,latency in [(1,10),(4,5),(16,4.99)]:
            row=dict(base,target_seq_len=length,method=f'N={n}')
            for stat in ['median','p10','p90']:
                row['total_latency_us_'+stat]=latency
                row['paired_speedup_'+stat]=10/latency
            rows.append(row)
    path=tmp_path/'split.csv';pd.DataFrame(rows).to_csv(path,index=False)
    out=tmp_path/'figures/backend'
    result=subprocess.run([sys.executable,'scripts/plot_split_sweep.py','--input',str(path),'--outdir',str(out)],
                          capture_output=True,text=True,cwd=Path(__file__).resolve().parents[1])
    assert result.returncode==0,result.stderr
    assert {p.name for p in out.glob('*.png')}=={'split_0_latency_vs_context.png','split_0_speedup_vs_context.png','split_0_optimal_split_vs_context.png'}
