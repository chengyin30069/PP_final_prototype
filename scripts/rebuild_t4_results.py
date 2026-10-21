"""Rebuild/audit an existing run entirely on CPU, without rerunning measurements."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output,read_jsonl
from flashdecoding.progress import Progress
from flashdecoding.run_status import inspect_rows

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def audit_run(run):
    """Read-only diagnosis; numerical failures remain failed in every analysis."""
    import pandas as pd
    report=json.loads((run/'run.json').read_text())
    audit=dict(source_run=str(run),original_pipeline_completed=report.get('pipeline_completed'),
               original_failed_stages=report.get('failed_stages',[]),
               original_elapsed_hours=sum(s.get('elapsed_seconds',0) for s in report['stages'].values())/3600,
               raw={},dataset_coverage=[],original_execution_errors={},numerical_failure_cases=[])
    for name,stage in report['stages'].items():
        if stage.get('returncode',0) and name not in ['synthetic','split','backends','llm','capture']:
            path=run/'logs'/f'{name}.log'
            audit['original_execution_errors'][name]=path.read_text().splitlines()[-1] if path.exists() else 'log missing'
    for path in sorted((run/'raw').glob('*.csv')):
        audit['raw'][path.name]=dict(sha256=digest(path),**inspect_rows(path))
    manifest=read_jsonl(run/'manifests/longbench.jsonl')
    qkv=read_jsonl(run/'manifests/qkv.jsonl')
    for length in sorted({r['target_seq_len'] for r in manifest}):
        selected=[r for r in manifest if r['target_seq_len']==length]
        subsets=sorted({r['subset'] for r in selected})
        counts={sub:sum(r['status']=='ok' and r['subset']==sub for r in selected) for sub in subsets}
        captured=sum(r['status']=='ok' and r['target_seq_len']==length for r in qkv)
        audit['dataset_coverage'].append(dict(S=length,available_samples_by_subset=counts,captured_samples=captured,
            formal_balanced_sample_limit=min(counts.values())*len(counts),
            missing_subsets=[sub for sub,n in counts.items() if n==0],
            note='no five-subset balanced cohort' if min(counts.values())==0 else 'balanced cohort possible; numerical gates may reduce it'))
    llm=run/'raw/llm.csv'
    if llm.exists():
        rows=pd.read_csv(llm,keep_default_na=False,low_memory=False)
        failed=rows[rows.status=='failed']
        keys=['sample_key','target_seq_len','variant']
        audit['numerical_failure_cases']=failed.drop_duplicates(keys)[keys+['skip_reason']].to_dict('records')
        audit['llm_failed_rows_by_variant']=failed.variant.value_counts().to_dict()
        audit['llm_skipped_reasons']=rows[rows.status=='skipped'].skip_reason.value_counts().to_dict()
    return audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,help='existing run with raw CSV and manifests')
    p.add_argument('--outdir',required=True,help='separate directory for repaired analysis')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args();run=Path(a.run).resolve();out=Path(a.outdir).resolve()
    if out==run or any(out==run/name or run/name in out.parents for name in ['raw','logs','manifests','snapshots','summary','figures']):
        p.error('Use a separate output directory; original results are read-only')
    if out.exists() and not a.overwrite:p.error(f'{out} exists; pass --overwrite or use a new directory')
    out.mkdir(parents=True,exist_ok=True)
    for directory in ['summary','figures','logs']:(out/directory).mkdir(exist_ok=True)
    sources=[run/'run.json',*sorted((run/'raw').glob('*.csv')),*sorted((run/'manifests').glob('*.jsonl'))]
    hashes={str(path):digest(path) for path in sources}
    jobs=[]
    for name in ['synthetic','split']:
        raw=run/'raw'/f'{name}.csv';summary=out/'summary'/f'{name}.csv'
        if not raw.exists():continue
        jobs.extend([(name+'_summary',['scripts/summarize.py','--input',str(raw),'--out',str(summary)]),
                     (name+'_plots',['scripts/plot_context_sweep.py','--input',str(summary),'--outdir',str(out/'figures'/name)]),
                     (name+'_diagnostics',['scripts/plot_kernel_diagnostics.py','--raw',str(raw),'--summary',str(summary),'--outdir',str(out/'figures'/(name+'_diagnostics'))])])
        if name=='split':
            sub=out/'summary/split_by_subset.csv'
            jobs.extend([('split_by_subset_summary',['scripts/summarize.py','--input',str(raw),'--out',str(sub),'--by-subset']),
                         ('split_by_subset_plots',['scripts/plot_context_sweep.py','--input',str(sub),'--outdir',str(out/'figures/split_by_subset')])])
            available=out/'summary/split_available.csv'
            jobs.extend([('split_available_summary',['scripts/summarize.py','--input',str(raw),'--out',str(available),'--cohort-policy','available-subsets']),
                         ('split_available_plots',['scripts/plot_context_sweep.py','--input',str(available),'--outdir',str(out/'figures/split_available')])])
    for name,kind in [('backends','kernel'),('llm','llm')]:
        raw=run/'raw'/f'{name}.csv'
        if not raw.exists():continue
        for scope in ['strict','by_subset','available']:
            label=name+('_'+scope if scope!='strict' else '')
            summary=out/'summary'/f'{label}.csv'
            args=['scripts/summarize_methods.py','--kind',kind,'--input',str(raw),'--out',str(summary)]
            if scope=='by_subset':args+=['--by-subset']
            if scope=='available':args+=['--cohort-policy','available-subsets']
            jobs.extend([(label+'_summary',args),(label+'_plots',['scripts/plot_method_interaction.py','--input',str(summary),'--outdir',str(out/'figures'/label)])])
    jobs.append(('results_overview',['scripts/report_results.py','--run',str(run),'--analysis-root',str(out)]))
    progress=Progress(len(jobs)+1,unit='analysis stages',label='CPU rebuild')
    audit=audit_run(run);audit['analysis_stages']={}
    for name,args in jobs:
        progress.set(detail=name)
        command=[sys.executable,*args]+(['--overwrite'] if a.overwrite else [])
        log=out/'logs'/f'{name}.log'
        with log.open('w') as f:
            process=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        audit['analysis_stages'][name]=dict(returncode=process.returncode,log=str(log))
        progress.advance(detail=f'{name} exit={process.returncode}')
    audit['source_hashes_before']=hashes
    audit['original_inputs_unchanged']=all(digest(path)==sha for path,sha in hashes.items())
    if not audit['original_inputs_unchanged']:raise RuntimeError('Original input changed during rebuild')
    audit['analysis_failed_stages']=[name for name,value in audit['analysis_stages'].items() if value['returncode']]
    audit['measurement_validation_passed']=not any(v['numerical_failed_rows'] or v['execution_failed_rows'] for v in audit['raw'].values())
    audit['analysis_completed']=not audit['analysis_failed_stages']
    (out/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n')
    lines=['# T4 full run diagnosis','',f'Original run: `{run}`','',
           'This CPU rebuild does not rerun measurements or promote failed numerical gates.',
           '', '| S | Captured real samples | Five-subset balanced limit | Missing subsets |', '|---:|---:|---:|---|']
    for row in audit['dataset_coverage']:
        lines.append(f'| {row["S"]} | {row["captured_samples"]} | {row["formal_balanced_sample_limit"]} | {", ".join(row["missing_subsets"]) or "none"} |')
    lines+=['','## Original nonzero return code','']
    for name,message in audit['original_execution_errors'].items():lines.append(f'- {name}: {message}')
    lines+=['',f'LLM failed rows by variant: `{audit.get("llm_failed_rows_by_variant",{})}`.',
            '', '32768 initial KV tokens plus 128 decode steps requires position 32894 (KV length 32895), exceeding max_position_embeddings=32768.',
            '', 'Formal plots retain the balanced-cohort rule; `*_by_subset/` contains explicitly labelled supplementary curves.',
            '',f'Analysis failures: `{audit["analysis_failed_stages"]}`. Measurement validation passed: `{audit["measurement_validation_passed"]}`.',
            '', 'See `audit.json` for all numerical failures, skipped reasons, coverage and source hashes.','']
    (out/'DIAGNOSIS.md').write_text('\n'.join(lines))
    progress.finish('CPU analysis complete; original inputs unchanged')
    print(f'Rebuilt analysis: {out}; original numerical failure rows: {sum(v["numerical_failed_rows"] for v in audit["raw"].values())}')
    if audit['analysis_failed_stages']:raise SystemExit(1)

if __name__=='__main__':main()
