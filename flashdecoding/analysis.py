"""CPU-only trial summaries and fixed-cohort paired comparisons."""
import hashlib
import json
import numpy as np
import pandas as pd

CONTEXT = ['run_id','input_source','measurement_mode','gpu_name','gpu_uuid','dtype','batch',
           'heads_q','heads_kv','head_dim','model_id','model_revision','dataset_revision',
           'tokenizer_revision','layer_index','kernel_version','extension_sha256','torch_compile',
           'backend_actual','target_seq_len','timestamp','git_commit']


def truth(series):
    return series.astype(str).str.lower().isin(['true','1'])


def eligible_measurements(raw):
    """Numerical validity and permission to include a timing are separate."""
    checked=truth(raw.valid)
    if 'numerical_checks' not in raw or 'measurement_eligible' not in raw:return checked
    return checked | ((raw.numerical_checks=='disabled') & truth(raw.measurement_eligible))


def summarize(raw,cohort_policy='strict'):
    if cohort_policy not in ['strict','available-subsets']:raise ValueError('Unknown cohort policy')
    raw = raw.copy().fillna('')
    if cohort_policy=='available-subsets':raw['aggregation_scope']='available_subsets_balanced'
    for name in CONTEXT:
        if name not in raw:
            raise ValueError(f'Missing provenance/grouping column {name}')
    requested_lengths = json.dumps(sorted(raw.target_seq_len.astype(int).unique().tolist()))
    group_columns=CONTEXT+(['numerical_checks'] if 'numerical_checks' in raw else [])
    if cohort_policy=='available-subsets':group_columns+=['aggregation_scope']
    good = raw[(raw.status == 'ok') & eligible_measurements(raw)].copy()
    traceable = ((good.input_source != 'longbench_qkv') |
                 ((good.sample_id != '') & (good.sample_key != '') & (good.prompt_sha256 != '') &
                  (good.model_revision != '') & (good.dataset_revision != '') & (good.tokenizer_revision != '')))
    good = good[traceable]
    good = good[pd.to_numeric(good.total_latency_us, errors='coerce').gt(0)]
    samples, aggregates, reports = [], [], []
    for values, context_raw in raw.groupby(group_columns, dropna=False, sort=False):
        context = dict(zip(group_columns, values))
        context_good = good
        for name, value in context.items():
            context_good = context_good[context_good[name] == value]
        required_splits = sorted(context_raw.requested_n_split.astype(int).unique())
        if 1 not in required_splits:
            raise ValueError('N=1 baseline missing')
        sample_rows = []
        for (key, n), trials in context_good.groupby(['sample_key','requested_n_split'], sort=False):
            if not key:
                continue
            first = trials.iloc[0]
            lat = trials.total_latency_us.astype(float)
            row = dict(context, sample_key=key, sample_id=first.sample_id,
                       dataset_subset=first.dataset_subset, prompt_sha256=first.prompt_sha256,
                       requested_n_split=int(n), effective_n_split=int(first.effective_n_split),
                       cohort_rank=int(first.cohort_rank) if first.cohort_rank != '' else 0,
                       balanced_cohort=str(first.balanced_cohort).lower() in ('true','1'),
                       latency_median_us=lat.median(),latency_p10_us=lat.quantile(.1),
                       latency_p90_us=lat.quantile(.9),latency_iqr_us=lat.quantile(.75)-lat.quantile(.25),
                       trial_count=len(lat), stage1_median_us=trials.stage1_latency_us.astype(float).median(),
                       stage2_median_us=trials.stage2_latency_us.astype(float).median())
            sample_rows.append(row)
        by_sample = {}
        for row in sample_rows:
            by_sample.setdefault(row['sample_key'], {})[row['requested_n_split']] = row
        # Require the same samples at every candidate N. Preserve excluded ones
        # in the sample-level supplementary CSV and report their exclusion.
        complete = {key: rows for key, rows in by_sample.items() if set(rows) == set(required_splits)}
        expected_subsets = sorted(set(context_raw.dataset_subset) - {''})
        active_subsets=expected_subsets
        selected = set(complete)
        if context['input_source'] == 'longbench_qkv':
            if cohort_policy=='available-subsets':
                active_subsets=sorted({rows[1]['dataset_subset'] for rows in complete.values()}-{''})
            buckets = {sub: [] for sub in active_subsets}
            for key, rows in complete.items():
                first = rows[1]
                if cohort_policy=='available-subsets' or first['balanced_cohort']:
                    buckets[first['dataset_subset']].append((first['cohort_rank'],key))
            count = min((len(v) for v in buckets.values()), default=0)
            selected = {key for bucket in buckets.values() for _,key in sorted(bucket)[:count]}
        for key, rows in by_sample.items():
            baseline = rows.get(1)
            best = min(rows, key=lambda n:(rows[n]['latency_median_us'], n)) if baseline else None
            near = min((n for n in rows if rows[n]['latency_median_us'] <= rows[best]['latency_median_us']*1.02), default=None) if best else None
            for n, row in rows.items():
                row['speedup_vs_unsplit'] = baseline['latency_median_us']/row['latency_median_us'] if baseline else np.nan
                row.update(in_aggregate_cohort=key in selected, oracle_best_split=best, split_within_2pct=near)
                samples.append(row)
        report = dict(context, candidates=required_splits, available_samples=len(by_sample),
                      complete_samples=len(complete), selected_samples=len(selected),
                      selected_sample_keys=sorted(selected),
                      excluded_sample_keys=sorted(set(by_sample)-selected),
                      expected_subsets=expected_subsets)
        if cohort_policy=='available-subsets':
            report.update(active_subsets=active_subsets,cohort_subset_count=len(active_subsets),
                          subset_sample_counts={sub:sum(complete[key][1]['dataset_subset']==sub for key in selected) for sub in active_subsets})
        reports.append(report)
        if not selected:
            continue
        cohort = hashlib.sha256(json.dumps(sorted(selected)).encode()).hexdigest()
        group_rows = []
        for n in required_splits:
            rows = [complete[key][n] for key in sorted(selected)]
            lat = pd.Series([r['latency_median_us'] for r in rows])
            speed = pd.Series([r['speedup_vs_unsplit'] for r in rows])
            group_rows.append(dict(context, requested_n_split=n,
                                   requested_seq_lens=requested_lengths,
                                   effective_n_split=rows[0]['effective_n_split'],
                                   latency_median_us=lat.median(),latency_p10_us=lat.quantile(.1),
                                   latency_p90_us=lat.quantile(.9),latency_iqr_us=lat.quantile(.75)-lat.quantile(.25),
                                   # Trial spread remains explicit even when there is just one sample.
                                   trial_iqr_median_us=np.median([r['latency_iqr_us'] for r in rows]),
                                   trial_p10_median_us=np.median([r['latency_p10_us'] for r in rows]),
                                   trial_p90_median_us=np.median([r['latency_p90_us'] for r in rows]),
                                   speedup_vs_unsplit=speed.median(),speedup_p10=speed.quantile(.1),
                                   speedup_p90=speed.quantile(.9),sample_count=len(rows),
                                   trial_count=sum(r['trial_count'] for r in rows), sample_cohort=cohort,
                                   stage1_median_us=np.median([r['stage1_median_us'] for r in rows]),
                                   stage2_median_us=np.median([r['stage2_median_us'] for r in rows])))
        best = min(group_rows, key=lambda r:(r['latency_median_us'],r['requested_n_split']))
        if cohort_policy=='available-subsets':
            for row in group_rows:
                row.update(cohort_subset_count=len(active_subsets),subset_sample_counts=json.dumps(report['subset_sample_counts'],sort_keys=True))
        near = min(r['requested_n_split'] for r in group_rows if r['latency_median_us'] <= best['latency_median_us']*1.02)
        # The oracle curve selects each sample's best candidate before aggregating
        # paired ratios. It is an upper bound, never an online selector.
        oracle_speedups = [max(r['speedup_vs_unsplit'] for r in complete[key].values()) for key in selected]
        for row in group_rows:
            row.update(oracle_best_split=best['requested_n_split'], split_within_2pct=near,
                       oracle_best_speedup=np.median(oracle_speedups),
                       oracle_speedup_p10=np.quantile(oracle_speedups,.1),
                       oracle_speedup_p90=np.quantile(oracle_speedups,.9))
        aggregates.extend(group_rows)
    return pd.DataFrame(aggregates), pd.DataFrame(samples), reports
