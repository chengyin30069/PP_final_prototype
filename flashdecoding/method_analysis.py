"""Offline balanced-cohort summaries and paired factorial interactions."""
import hashlib
import json
import numpy as np
import pandas as pd
from .analysis import truth,eligible_measurements

GROUP=['run_id','timestamp','git_commit','gpu_name','gpu_uuid','measurement_mode','input_source','dtype',
       'batch','heads_q','heads_kv','head_dim','model_id','model_revision','dataset_revision','tokenizer_revision',
       'layer_index','kernel_version','extension_sha256','target_seq_len','generated_tokens','generation_policy','n_split','compile_scope','model_nrmse_tol','model_cosine_min']
LLM_METRICS=['decode_ms_per_token','tokens_per_second','prefill_latency_ms','decode_latency_ms','ttft_ms',
             'e2e_latency_ms','e2e_wall_ms','compile_cold_start_ms','compile_backend_ms','peak_allocated_bytes',
             'logits_max_abs_error','hidden_max_abs_error','hidden_relative_l2_max','logits_relative_l2_max','hidden_cosine_min','logits_cosine_min','argmax_agreement','compile_graph_count','compile_recompiles']
KERNEL_METRICS=['total_latency_us','stage1_latency_us','stage2_latency_us','scratch_bytes','peak_allocated_bytes','max_abs_error']


def stats(values):
    s=pd.Series(values,dtype=float).dropna()
    if s.empty:return dict(median=np.nan,p10=np.nan,p90=np.nan,iqr=np.nan,count=0)
    return dict(median=s.median(),p10=s.quantile(.1),p90=s.quantile(.9),iqr=s.quantile(.75)-s.quantile(.25),count=len(s))


def interaction(a,b,c,d):
    if min(a,b,c,d)<=0:raise ValueError('Interaction requires positive paired timings')
    split=a/b;compile_=a/c;combined=a/d
    return dict(T_A=a,T_B=b,T_C=c,T_D=d,speedup_split=split,speedup_compile=compile_,
                speedup_combined=combined,expected_if_independent=split*compile_,
                interaction_ratio=b*c/(a*d),saved_split=a-b,saved_compile=a-c,saved_combined=a-d)


def summarize_methods(raw,kind,cohort_policy='strict'):
    if cohort_policy not in ['strict','available-subsets']:raise ValueError('Unknown cohort policy')
    raw=raw.copy().fillna('')
    if cohort_policy=='available-subsets':raw['aggregation_scope']='available_subsets_balanced'
    for c in GROUP:
        if c not in raw:raw[c]=''
    raw['method']=raw['variant'] if kind=='llm' else raw['algorithm']
    baseline='A' if kind=='llm' else 'custom_unsplit'
    metrics=LLM_METRICS if kind=='llm' else KERNEL_METRICS
    primary='decode_ms_per_token' if kind=='llm' else 'total_latency_us'
    lengths=json.dumps(sorted(raw.target_seq_len.astype(int).unique().tolist()))
    samples=[];summaries=[];reports=[];factor_samples=[];factor_trials=[]
    group_columns=GROUP+(['numerical_checks'] if 'numerical_checks' in raw else [])
    if cohort_policy=='available-subsets':group_columns+=['aggregation_scope']
    for values,rows in raw.groupby(group_columns,dropna=False,sort=False):
        context=dict(zip(group_columns,values))
        good=rows[(rows.status=='ok')&eligible_measurements(rows)&(rows.sample_id!='')&
                  (rows.model_revision!='')&(rows.dataset_revision!='')&(rows.tokenizer_revision!='')&
                  (rows.prompt_sha256!='')].copy()
        good=good[pd.to_numeric(good[primary],errors='coerce').gt(0)]
        methods=sorted(set(rows.method))
        sample_table={}
        for (key,method),trials in good.groupby(['sample_key','method'],sort=False):
            first=trials.iloc[0]
            row=dict(context,sample_key=key,sample_id=first.sample_id,dataset_subset=first.dataset_subset,
                     cohort_rank=int(first.cohort_rank),balanced_cohort=str(first.balanced_cohort).lower() in ('true','1'),
                     method=method,trial_count=len(trials),reference_tokens_sha256=first.get('reference_tokens_sha256',''))
            for metric in metrics:
                st=stats(pd.to_numeric(trials[metric],errors='coerce'))
                row.update({f'{metric}_{k}':v for k,v in st.items() if k!='count'})
            sample_table.setdefault(key,{})[method]=row
        available={m for m in methods if any(m in v for v in sample_table.values())}
        complete={key:v for key,v in sample_table.items() if set(v)>=available and baseline in v}
        # LLM comparisons require exactly the same teacher-forced sequence.
        if kind=='llm':
            complete={key:v for key,v in complete.items() if len({r['reference_tokens_sha256'] for r in v.values()})==1}
        subsets=sorted(set(rows.dataset_subset)-{''})
        requested_subsets=list(subsets)
        if cohort_policy=='available-subsets':
            subsets=sorted({v[baseline]['dataset_subset'] for v in complete.values()}-{''})
        buckets={sub:[] for sub in subsets}
        for key,v in complete.items():
            first=v[baseline]
            if cohort_policy=='available-subsets' or first['balanced_cohort']:buckets[first['dataset_subset']].append((first['cohort_rank'],key))
        n=min((len(b) for b in buckets.values()),default=0)
        selected={key for bucket in buckets.values() for _,key in sorted(bucket)[:n]}
        cohort=hashlib.sha256(json.dumps(sorted(selected)).encode()).hexdigest()
        for key,variants in sample_table.items():
            for method,r in variants.items():
                r['in_aggregate_cohort']=key in selected
                if baseline in variants:r['paired_speedup']=variants[baseline][primary+'_median']/r[primary+'_median']
                else:r['paired_speedup']=np.nan
                samples.append(r)
        reports.append(dict(context,methods=methods,available_methods=sorted(available),
                            selected_sample_keys=sorted(selected),excluded_sample_keys=sorted(set(sample_table)-selected),
                            subset_counts={sub:n for sub in subsets},sample_cohort=cohort))
        if cohort_policy=='available-subsets':reports[-1].update(expected_subsets=requested_subsets,active_subsets=subsets)
        for method in methods:
            selected_rows=[complete[key][method] for key in sorted(selected)] if method in available else []
            method_raw=rows[rows.method==method]
            result=dict(context,method=method,requested_seq_lens=lengths,sample_count=len(selected_rows),sample_cohort=cohort,
                        aliases=method_raw.iloc[0].get('aliases',''),status='ok' if selected_rows else 'unavailable',
                        skip_reason='' if selected_rows else '|'.join(sorted(set(method_raw.skip_reason)-{''})) or 'no_common_balanced_cohort')
            if cohort_policy=='available-subsets':
                result.update(cohort_subset_count=len(subsets),subset_sample_counts=json.dumps({sub:n for sub in subsets},sort_keys=True))
            for metric in metrics:
                s=stats([r[metric+'_median'] for r in selected_rows])
                result.update({metric+'_'+k:v for k,v in s.items() if k!='count'})
                result[metric+'_trial_iqr_median']=stats([r[metric+'_iqr'] for r in selected_rows])['median']
            s=stats([r['paired_speedup'] for r in selected_rows])
            result.update({'paired_speedup_'+k:v for k,v in s.items() if k!='count'})
            summaries.append(result)
        if kind=='llm' and available >= {'A','B','C','D'}:
            for key in sorted(selected):
                variants=complete[key]
                for metric in ['decode_ms_per_token','e2e_latency_ms']:
                    factor_samples.append(dict(context,sample_key=key,sample_cohort=cohort,metric=metric,
                                               **interaction(*(variants[v][metric+'_median'] for v in 'ABCD'))))
                sample_trials=good[good.sample_key==key]
                for trial,trial_rows in sample_trials.groupby('trial'):
                    by_variant={r.method:r for _,r in trial_rows.iterrows()}
                    if set(by_variant)>={'A','B','C','D'}:
                        for metric in ['decode_ms_per_token','e2e_latency_ms']:
                            factor_trials.append(dict(context,sample_key=key,sample_cohort=cohort,trial=trial,metric=metric,
                                                      **interaction(*(float(by_variant[v][metric]) for v in 'ABCD'))))
    factor_summary=[]
    fs=pd.DataFrame(factor_samples);ft=pd.DataFrame(factor_trials)
    if not fs.empty:
        keys=group_columns+['metric','sample_cohort']
        for values,rows in fs.groupby(keys,dropna=False,sort=False):
            r=dict(zip(keys,values));r['sample_count']=len(rows)
            for metric in interaction(1,1,1,1):
                s=stats(rows[metric]);r.update({metric+'_'+k:v for k,v in s.items() if k!='count'})
            # Dispersion of paired trial interaction estimates, retained separately
            # from cross-sample dispersion; this is not a significance test.
            trials=ft
            for key,value in dict(zip(keys,values)).items():trials=trials[trials[key]==value]
            r['interaction_ratio_trial_iqr']=stats(trials.interaction_ratio)['iqr']
            factor_summary.append(r)
    return dict(summary=pd.DataFrame(summaries),samples=pd.DataFrame(samples),cohorts=reports,
                interactions_samples=fs,interactions_trials=ft,interactions=pd.DataFrame(factor_summary))
