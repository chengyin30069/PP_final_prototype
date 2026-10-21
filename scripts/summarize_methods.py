import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output


def main():
    import pandas as pd
    from flashdecoding.method_analysis import summarize_methods
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--kind',choices=['kernel','llm'],required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--by-subset',action='store_true',help='supplementary per-subset cohorts; formal rules unchanged')
    p.add_argument('--cohort-policy',choices=['strict','available-subsets'],default='strict')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    out=Path(a.out)
    names=['samples','cohorts','interactions_samples','interactions_trials','interactions']
    paths={name:out.with_name(out.stem+'_'+name+('.json' if name=='cohorts' else '.csv')) for name in names}
    for path in [out,*paths.values()]:check_output(path,a.overwrite)
    raw=pd.read_csv(a.input,keep_default_na=False,low_memory=False)
    if a.by_subset:
        from flashdecoding.subsets import per_subset
        result=per_subset(raw,a.kind)
    else:result=summarize_methods(raw,a.kind,a.cohort_policy)
    result['summary'].to_csv(out,index=False)
    for name,path in paths.items():
        if name=='cohorts':path.write_text(json.dumps(result[name],indent=2,default=str)+'\n')
        else:result[name].to_csv(path,index=False)
    print(out)
    if result['summary'].empty:raise SystemExit('No requested cases')

if __name__=='__main__':main()
