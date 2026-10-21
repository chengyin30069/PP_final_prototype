import pandas as pd
import pytest
from flashdecoding.method_analysis import GROUP,LLM_METRICS,summarize_methods,interaction
from benchmarks.bench_llm import ALIASES


def rows():
    result=[]
    for subset in ['qasper','multi_news']:
        for rank in range(2):
            for trial in range(3):
                for variant,time in zip('ABCD',[100,50,80,32]):
                    row={k:'' for k in GROUP}
                    row.update(run_id='test',input_source='longbench_e2e',sample_id=f'{subset}-{rank}',sample_key=f'{subset}-{rank}',
                               dataset_subset=subset,cohort_rank=rank,balanced_cohort=True,status='ok',valid=True,
                               target_seq_len=512,method=variant,variant=variant,trial=trial,reference_tokens_sha256='same',
                               model_revision='modelsha',dataset_revision='datasha',tokenizer_revision='toksha',prompt_sha256='hash',
                               aliases=variant+'|H'+str(ord(variant)-ord('A')),skip_reason='')
                    for metric in LLM_METRICS:row[metric]=time
                    result.append(row)
    return result


def test_interaction_formula_and_aliases_are_not_independent():
    result=interaction(100,50,80,32)
    assert result['interaction_ratio']==pytest.approx(1.25)
    assert result['speedup_combined']==pytest.approx(3.125)
    assert ALIASES['H3']=='D'
    tables=summarize_methods(pd.DataFrame(rows()),'llm')
    assert len(tables['summary'])==4
    assert (tables['summary'].sample_count==4).all()
    assert (tables['interactions'].interaction_ratio_median==1.25).all()
    assert len(tables['interactions_samples'])==8
    assert len(tables['interactions_trials'])==24


def test_missing_compiled_variant_never_produces_fake_interaction():
    data=rows()
    for r in data:
        if r['variant']=='D':r.update(status='unavailable',valid=False,skip_reason='compile unavailable')
    tables=summarize_methods(pd.DataFrame(data),'llm')
    assert tables['interactions'].empty
    d=tables['summary'].set_index('method').loc['D']
    assert d.status=='unavailable' and pd.isna(d.decode_ms_per_token_median)


def test_different_reference_tokens_excluded_and_subsets_rebalanced():
    data=rows()
    for r in data:
        if r['sample_id']=='qasper-0' and r['variant']=='B':r['reference_tokens_sha256']='different'
    tables=summarize_methods(pd.DataFrame(data),'llm')
    assert (tables['summary'].sample_count==2).all()
    assert set(tables['cohorts'][0]['selected_sample_keys'])=={'qasper-1','multi_news-0'}


def test_model_gate_does_not_accept_different_vectors():
    import torch
    from flashdecoding.llm import agreement
    hidden=torch.ones(1,2,16);logits=torch.ones(1,2,32);pred=torch.zeros(1,2,dtype=torch.long)
    assert agreement((hidden,logits,pred),(hidden,logits,pred))['valid']
    assert not agreement((hidden,-logits,pred),(hidden,logits,pred))['valid']


def test_explicit_no_gate_timings_keep_factorial_metrics_without_claiming_validity():
    raw=pd.DataFrame(rows())
    raw['valid']=False;raw['numerical_checks']='disabled';raw['measurement_eligible']=True
    tables=summarize_methods(raw,'llm')
    assert len(tables['summary'])==4
    assert (tables['interactions'].interaction_ratio_median==1.25).all()
    assert set(tables['interactions'].numerical_checks)=={'disabled'}
    raw['numerical_checks']='enabled'
    assert (summarize_methods(raw,'llm')['summary'].sample_count==0).all()


def test_supplementary_long_context_keeps_pairing_and_failed_rows_excluded():
    from flashdecoding.subsets import per_subset
    short=rows()
    long=[dict(r,target_seq_len=16384,balanced_cohort=False) for r in short if r['dataset_subset']=='qasper']
    missing=[dict(r,target_seq_len=16384,balanced_cohort=False,status='skipped',valid=False,sample_key='',sample_id='')
             for r in short if r['dataset_subset']=='multi_news']
    raw=pd.DataFrame(short+long+missing)
    formal=summarize_methods(raw,'llm')['summary']
    assert (formal[formal.target_seq_len==16384].sample_count==0).all()
    supplementary=per_subset(raw,'llm')
    point=supplementary['interactions'][supplementary['interactions'].target_seq_len==16384]
    assert set(point.dataset_subset)=={'qasper'}
    assert (point.interaction_ratio_median==1.25).all()
    assert not raw[raw.target_seq_len==16384].balanced_cohort.any()


def test_available_subset_overview_preserves_factorial_pairing_and_scope():
    import json
    short=rows()
    long=[dict(r,target_seq_len=16384,balanced_cohort=False) for r in short if r['dataset_subset']=='qasper']
    missing=[dict(r,target_seq_len=16384,status='skipped',valid=False,sample_key='',sample_id='')
             for r in short if r['dataset_subset']=='multi_news']
    raw=pd.DataFrame(short+long+missing)
    tables=summarize_methods(raw,'llm','available-subsets')
    points=tables['summary'][tables['summary'].target_seq_len==16384]
    assert set(points.method)==set('ABCD')
    assert (points.sample_count==2).all() and points.sample_cohort.nunique()==1
    assert json.loads(points.iloc[0].subset_sample_counts)=={'qasper':2}
    factors=tables['interactions']
    assert set(factors.aggregation_scope)=={'available_subsets_balanced'}
    assert (factors.interaction_ratio_median==1.25).all()
    raw.loc[(raw.target_seq_len==16384)&(raw.sample_key=='qasper-0')&(raw.variant=='D'),'reference_tokens_sha256']='different'
    points=summarize_methods(raw,'llm','available-subsets')['summary']
    assert (points[points.target_seq_len==16384].sample_count==1).all()
