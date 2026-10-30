import pandas as pd
import pytest
from flashdecoding.method_analysis import GROUP,LLM_METRICS,summarize_methods,interaction
from benchmarks.bench_llm import ALIASES


def rows():
    result=[]
    for article_group in ['first','second']:
        for rank in range(2):
            for trial in range(3):
                for variant,time in zip('ABCD',[100,50,80,32]):
                    row={k:'' for k in GROUP}
                    row.update(run_id='test',input_source='longbench_e2e',sample_id=f'{article_group}-{rank}',sample_key=f'{article_group}-{rank}',
                               status='ok',valid=True,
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


def test_different_reference_tokens_excluded_without_dropping_other_articles():
    data=rows()
    for r in data:
        if r['sample_id']=='first-0' and r['variant']=='B':r['reference_tokens_sha256']='different'
    tables=summarize_methods(pd.DataFrame(data),'llm')
    assert (tables['summary'].sample_count==3).all()
    assert set(tables['cohorts'][0]['selected_sample_keys'])=={'first-1','second-0','second-1'}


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



def test_split_sweep_pairs_all_n_without_subset_balancing():
    from flashdecoding.method_analysis import KERNEL_METRICS
    data=[]
    for article in ['a','b']:
        for n,latency in [(1,10),(4,5),(16,4.99)]:
            row={k:'' for k in GROUP}
            row.update(sample_id=article,sample_key=article,algorithm=f'N={n}',status='ok',valid=True,
                       target_seq_len=65536,trial=0,model_revision='model',dataset_revision='data',
                       tokenizer_revision='tokenizer',prompt_sha256='prompt',skip_reason='')
            row.update({m:latency for m in KERNEL_METRICS})
            data.append(row)
    # Article b has no N=16 measurement: exclude it from all paired curves.
    data[-1]['status']='failed'
    result=summarize_methods(pd.DataFrame(data),'split')
    summary=result['summary'].set_index('method')
    assert (summary.sample_count==1).all()
    assert summary.loc['N=4','paired_speedup_median']==2
    assert result['cohorts'][0]['selected_sample_keys']==['a']
