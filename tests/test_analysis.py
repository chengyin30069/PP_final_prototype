import pandas as pd
import pytest
from flashdecoding.analysis import CONTEXT, summarize


def make_rows():
    rows=[]
    for subset in ['qasper','multi_news']:
        for rank in range(2):
            for n in [1,2,4]:
                for trial,delta in enumerate([-1,0,1]):
                    row={k:'' for k in CONTEXT}
                    row.update(run_id='test',input_source='longbench_qkv',measurement_mode='cuda_event',
                               gpu_name='Tesla T4',gpu_uuid='uuid',dtype='fp16',batch=1,heads_q=12,heads_kv=2,
                               head_dim=128,model_id='model',model_revision='model-sha',dataset_revision='data-sha',
                               tokenizer_revision='tokenizer-sha',layer_index=14,kernel_version='v1',
                               extension_sha256='kernel-hash',torch_compile=False,backend_actual='custom',
                               target_seq_len=512,timestamp='now',git_commit='sha',
                               dataset_subset=subset,sample_id=f'{subset}-{rank}',sample_key=f'{subset}-{rank}',
                               prompt_sha256='token-hash',requested_n_split=n,effective_n_split=n,
                               cohort_rank=rank,balanced_cohort=True,total_latency_us={1:100,2:51,4:50}[n]+delta,
                               stage1_latency_us=40,stage2_latency_us=5,valid=True,status='ok',trial=trial)
                    rows.append(row)
    return rows


def test_paired_statistics_and_two_split_policies():
    agg,samples,reports=summarize(pd.DataFrame(make_rows()))
    assert len(agg)==3 and len(samples)==12
    assert (agg.oracle_best_split==4).all()
    assert (agg.split_within_2pct==2).all()
    assert agg.set_index('requested_n_split').loc[1,'speedup_vs_unsplit']==1
    assert (agg.sample_count==4).all()
    assert agg.sample_cohort.nunique()==1
    assert (agg.oracle_best_speedup>=1).all()
    assert (samples.trial_count==3).all()


def test_timings_without_numerical_gate_are_explicitly_eligible():
    raw=pd.DataFrame(make_rows())
    raw['valid']=False;raw['numerical_checks']='disabled';raw['measurement_eligible']=True
    agg,_,_=summarize(raw)
    assert len(agg)==3 and (agg.sample_count==4).all()
    assert not raw.valid.any()
    raw['numerical_checks']='enabled'
    assert summarize(raw)[0].empty


def test_failures_rebalance_subsets_without_changing_sample_pairing():
    rows=make_rows()
    for row in rows:
        if row['sample_id']=='qasper-0' and row['requested_n_split']==4:
            row.update(status='failed',valid=False)
    agg,samples,reports=summarize(pd.DataFrame(rows))
    assert (agg.sample_count==2).all()
    selected=samples[samples.in_aggregate_cohort]
    assert selected.groupby('dataset_subset').sample_key.nunique().to_dict()=={'multi_news':1,'qasper':1}
    assert set(reports[0]['selected_sample_keys'])=={'qasper-1','multi_news-0'}


def test_untraceable_longbench_is_excluded():
    rows=make_rows()
    for row in rows:
        row['sample_id']=''
    agg,samples,reports=summarize(pd.DataFrame(rows))
    assert agg.empty
    assert reports[0]['selected_samples']==0


def test_provenance_is_never_mixed():
    rows=make_rows()
    second=[]
    for row in rows:
        row=dict(row,kernel_version='different-kernel')
        second.append(row)
    agg,_,_=summarize(pd.DataFrame(rows+second))
    assert len(agg)==6
    assert agg.kernel_version.nunique()==2


def test_speedup_is_paired_before_aggregation():
    rows=make_rows()
    # Two pairs: 100/50 = 2 and 1000/100 = 10. Paired median is 6,
    # ratio of medians would be 550/75, which is different.
    for row in rows:
        baseline=100 if row['cohort_rank']==0 else 1000
        split=50 if row['cohort_rank']==0 else 100
        row['total_latency_us']=baseline if row['requested_n_split']==1 else split
    agg,_,_=summarize(pd.DataFrame(rows))
    assert agg.set_index('requested_n_split').loc[2,'speedup_vs_unsplit']==6


def test_missing_context_remains_in_plot_domain():
    rows=make_rows()
    missing=[dict(row,target_seq_len=2048,status='skipped',valid=False) for row in rows]
    agg,_,_=summarize(pd.DataFrame(rows+missing))
    assert set(agg.target_seq_len)=={512}
    assert set(agg.requested_seq_lens)=={'[512, 2048]'}


def test_long_context_supplement_does_not_change_formal_balancing():
    from flashdecoding.subsets import per_subset
    short=make_rows()
    long=[dict(r,target_seq_len=16384,balanced_cohort=False) for r in short if r['dataset_subset']=='qasper']
    missing=[dict(r,target_seq_len=16384,balanced_cohort=False,status='skipped',valid=False,sample_key='',sample_id='')
             for r in short if r['dataset_subset']=='multi_news']
    raw=pd.DataFrame(short+long+missing)
    formal,_,_=summarize(raw)
    assert set(formal.target_seq_len)=={512}
    supplementary=per_subset(raw,'split')['summary']
    points=supplementary[supplementary.target_seq_len==16384]
    assert set(points.dataset_subset)=={'qasper'}
    assert (points.sample_count==2).all()
    assert (points.aggregation_scope=='per_subset_supplementary').all()
    assert not raw[raw.target_seq_len==16384].balanced_cohort.any()


def test_available_subset_overview_restores_real_long_context_with_paired_splits():
    import json
    short=make_rows()
    long=[dict(r,target_seq_len=16384,balanced_cohort=False) for r in short if r['dataset_subset']=='qasper']
    missing=[dict(r,target_seq_len=16384,balanced_cohort=False,status='skipped',valid=False,sample_key='',sample_id='')
             for r in short if r['dataset_subset']=='multi_news']
    raw=pd.DataFrame(short+long+missing)
    assert set(summarize(raw)[0].target_seq_len)=={512}
    agg,samples,reports=summarize(raw,'available-subsets')
    points=agg[agg.target_seq_len==16384]
    assert set(points.requested_n_split)=={1,2,4}
    assert (points.sample_count==2).all() and points.sample_cohort.nunique()==1
    assert (points.cohort_subset_count==1).all()
    assert json.loads(points.iloc[0].subset_sample_counts)=={'qasper':2}
    assert reports[-1]['expected_subsets']==['multi_news','qasper']
    assert reports[-1]['active_subsets']==['qasper']
    # Missing even one split excludes the entire sample from all paired points.
    raw.loc[(raw.target_seq_len==16384)&(raw.sample_key=='qasper-0')&(raw.requested_n_split==4),'status']='failed'
    points=summarize(raw,'available-subsets')[0]
    assert (points[points.target_seq_len==16384].sample_count==1).all()
    assert not raw[raw.target_seq_len==16384].balanced_cohort.any()
