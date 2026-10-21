"""Explicit per-subset supplementary views; never alter the formal cohort."""
import json
import pandas as pd

SCOPE='per_subset_supplementary'


def per_subset(raw,kind):
    from .analysis import summarize
    from .method_analysis import summarize_methods
    collected={};reports=[]
    lengths=json.dumps(sorted(raw.target_seq_len.astype(int).unique().tolist()))
    for subset,rows in raw.groupby('dataset_subset',sort=True):
        if not subset:continue
        rows=rows.copy()
        # Eligibility for a five-subset cohort is irrelevant within a separately
        # labelled single-subset analysis. Numerical validity and pairing remain.
        rows['balanced_cohort']=True
        if kind=='split':
            summary,samples,cohorts=summarize(rows)
            tables=dict(summary=summary,samples=samples,cohorts=cohorts)
        else:tables=summarize_methods(rows,kind)
        for key,value in tables.items():
            if key=='cohorts':
                reports.extend(dict(r,dataset_subset=subset,aggregation_scope=SCOPE) for r in value)
            elif not value.empty:
                value=value.copy();value['dataset_subset']=subset;value['aggregation_scope']=SCOPE
                if 'requested_seq_lens' in value:value['requested_seq_lens']=lengths
                collected.setdefault(key,[]).append(value)
    keys=['summary','samples'] if kind=='split' else ['summary','samples','interactions','interactions_samples','interactions_trials']
    return {**{key:pd.concat(collected[key],ignore_index=True) if key in collected else pd.DataFrame() for key in keys},'cohorts':reports}
