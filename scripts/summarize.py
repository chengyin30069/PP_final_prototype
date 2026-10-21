import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output


def main():
    import pandas as pd
    from flashdecoding.analysis import summarize
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--by-subset',action='store_true',help='supplementary per-subset cohorts; formal rules unchanged')
    p.add_argument('--cohort-policy',choices=['strict','available-subsets'],default='strict')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    out = check_output(a.out, a.overwrite)
    sample_path = check_output(out.with_name(out.stem+'_samples.csv'), a.overwrite)
    cohort_path = check_output(out.with_suffix('.cohorts.json'), a.overwrite)
    raw = pd.read_csv(a.input, keep_default_na=False, low_memory=False)
    if a.by_subset:
        from flashdecoding.subsets import per_subset
        tables=per_subset(raw,'split')
        aggregate,samples,cohorts=tables['summary'],tables['samples'],tables['cohorts']
    else:aggregate, samples, cohorts = summarize(raw,a.cohort_policy)
    aggregate.to_csv(out, index=False)
    samples.to_csv(sample_path, index=False)
    cohort_path.write_text(json.dumps(cohorts, indent=2, default=str))
    if aggregate.empty:
        raise SystemExit('No valid common cohort; see cohort report and raw statuses')
    print(f'{len(samples)} sample/split rows; {len(aggregate)} aggregate rows; {out}')

if __name__ == '__main__':
    main()
