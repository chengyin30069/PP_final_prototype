"""Run every implemented T4 metric, keeping logs, receipts and explicit N/A rows."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PROFILES={
 'full':dict(lengths=[128,256,512,1024,2048,4096,8192,16384,32768],subsets=['qasper','hotpotqa','multi_news','gov_report','narrativeqa'],samples=5,warmup=50,repeats=200,trials=5,steps=128,llm_warmup=2),
 'quick':dict(lengths=[512,2048,4096,8192],subsets=['qasper','multi_news'],samples=1,warmup=50,repeats=200,trials=3,steps=128,llm_warmup=2),
 'smoke':dict(lengths=[512],subsets=['qasper','multi_news'],samples=1,warmup=3,repeats=10,trials=2,steps=4,llm_warmup=2),
}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=PROFILES,default='full')
    p.add_argument('--outdir',help='new run directory; existing requires --resume')
    p.add_argument('--gpu',default=os.environ.get('CUDA_VISIBLE_DEVICES','0'),help='one physical index or UUID')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--seq-lens',nargs='+',type=int)
    p.add_argument('--subsets',nargs='+')
    p.add_argument('--samples-per-subset',type=int)
    p.add_argument('--generated-tokens',type=int)
    p.add_argument('--trials',type=int)
    p.add_argument('--n-split',type=int,default=16)
    p.add_argument('--stage-timeout-seconds',type=int,default=0)
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--model-revision',default='989aa7980e4cf806f80c7fef2b1adb7bc71aa306')
    p.add_argument('--dataset-revision',default='5e628be450b7e67fb7ae6e201bd6d8f7056f7672')
    p.add_argument('--skip-tests',action='store_true',help='explicitly omit tests; report records this')
    a=p.parse_args()
    if not a.gpu or ',' in a.gpu:p.error('--gpu must select exactly one physical GPU')
    cfg=dict(PROFILES[a.profile])
    for arg,key in [('seq_lens','lengths'),('subsets','subsets'),('samples_per_subset','samples'),('generated_tokens','steps'),('trials','trials')]:
        if getattr(a,arg) is not None:cfg[key]=getattr(a,arg)
    cfg['lengths']=sorted(set(cfg['lengths']));cfg['subsets']=list(dict.fromkeys(cfg['subsets']))
    if min(cfg['lengths'])<2 or min(cfg['samples'],cfg['steps'],cfg['trials'],a.n_split)<1:p.error('Invalid counts')
    probe=subprocess.run(['nvidia-smi','-i',a.gpu,'--query-gpu=uuid,name,driver_version','--format=csv,noheader'],capture_output=True,text=True)
    if probe.returncode or 'Tesla T4' not in probe.stdout:p.error('Selected physical GPU must be an accessible Tesla T4: '+probe.stderr)
    out=Path(a.outdir) if a.outdir else ROOT/'results/runs'/('t4_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out=out.resolve()
    if out.exists() and not a.resume:p.error(f'{out} exists; use --resume or a new directory')
    if a.resume and not (out/'run.json').exists():p.error('--resume requires an existing run.json')
    out.mkdir(parents=True,exist_ok=True)
    for name in ['raw','summary','figures','manifests','snapshots','logs']:(out/name).mkdir(exist_ok=True)
    uv=shutil.which('uv') or str(Path.home()/'.local/bin/uv')
    sources=[path for directory in ['flashdecoding','csrc','benchmarks','scripts','tests']
             for path in (ROOT/directory).rglob('*') if path.suffix in ('.py','.cu','.cuh','.cpp','.yaml','.sh')]
    sources += [ROOT/'uv.lock',ROOT/'pyproject.toml',ROOT/'.python-version']
    config=dict(run_directory=str(out),gpu_identity=probe.stdout.strip(),settings=cfg,arguments={k:v for k,v in vars(a).items() if k not in ['resume','outdir']},
                source_hashes={str(path.relative_to(ROOT)):digest(path) for path in sorted(sources)})
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    report_path=out/'run.json'
    report=json.loads(report_path.read_text()) if a.resume else dict(config=config,fingerprint=fingerprint,stages={},pipeline_completed=False)
    if report['fingerprint']!=fingerprint:p.error('Configuration/source changed; use a new run directory')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,TORCH_CUDA_ARCH_LIST='7.5',TOKENIZERS_PARALLELISM='false')
    env['PATH']=str(Path(uv).parent)+os.pathsep+env.get('PATH','')
    def save():report_path.write_text(json.dumps(report,indent=2)+'\n')
    save()
    def run(name,args,outputs,critical=False):
        previous=report['stages'].get(name)
        if a.resume and previous and previous.get('accepted',previous['returncode']==0) and previous.get('artifacts') and all(Path(path).exists() and digest(path)==sha for path,sha in previous['artifacts'].items()):
            print(f'RESUME verified {name}',flush=True);return True
        command=[uv,'run','python',*args]
        if name=='sync':command=[uv,'sync','--locked']
        if a.resume and '--out' in args or a.resume and '--out-index' in args or a.resume and '--outdir' in args:
            command.append('--overwrite')
        log=out/'logs'/f'{name}.log'
        print(f'START {name}: {log}',flush=True)
        started=time.monotonic()
        proc=None;code=-1;reason=''
        try:
            with log.open('w') as f:
                proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                while True:
                    try:code=proc.wait(timeout=30);break
                    except subprocess.TimeoutExpired:
                        print(f'RUNNING {name}: {int(time.monotonic()-started)}s',flush=True)
                        if a.stage_timeout_seconds and time.monotonic()-started>a.stage_timeout_seconds:
                            reason='stage_timeout';stop(proc);code=124;break
        except KeyboardInterrupt:
            reason='interrupted';code=130
            raise
        finally:
            if proc:stop(proc)
            paths=[log]
            for path in outputs:
                paths.extend(sorted(path.rglob('*')) if path.is_dir() else [path])
            accepted=code==0
            if code==1 and name in ['capture','synthetic','split','backends','llm'] and outputs and outputs[0].exists():
                import csv
                if name=='capture':
                    rows=[json.loads(line) for line in outputs[0].read_text().splitlines() if line.strip()]
                    expected=len(manifest.read_text().splitlines())
                else:
                    with outputs[0].open() as source:rows=list(csv.DictReader(source))
                    cases_count=len(index.read_text().splitlines()) if name in ['split','backends'] else len(manifest.read_text().splitlines()) if name=='llm' else len(cfg['lengths'])
                    methods_count=4 if name=='llm' else 6 if name=='backends' else 8 if a.profile=='full' else 7
                    expected=cases_count*methods_count*cfg['trials']
                accepted=len(rows)==expected and all(r.get('status') in ['ok','skipped','unavailable'] for r in rows)
                if accepted:reason='completed_with_explicit_skips'
            report['stages'][name]=dict(command=command,returncode=code,accepted=accepted,reason=reason,elapsed_seconds=time.monotonic()-started,
                                      artifacts={str(path):digest(path) for path in paths if path.is_file()})
            save()
        print(f'END {name}: exit={code}',flush=True)
        if not accepted and critical:raise SystemExit(f'Critical stage {name} failed; see {log}')
        return accepted
    try:
        run('sync',[],[],True)
        run('environment',['-m','flashdecoding.env_check','--build'],[],True)
        if not a.skip_tests:
            run('tests',['-m','pytest','-q','tests/','--junitxml='+str(out/'raw/tests.xml'),'-o','junit_family=legacy'],[out/'raw/tests.xml'],True)
        manifest=out/'manifests/longbench.jsonl';index=out/'manifests/qkv.jsonl'
        run('prepare',['scripts/prepare_longbench.py','--subsets',*cfg['subsets'],'--dataset-revision',a.dataset_revision,
                       '--model',a.model,'--tokenizer-revision',a.model_revision,'--samples-per-subset',str(cfg['samples']),
                       '--seq-lens',*map(str,cfg['lengths']),'--out',str(manifest)],[manifest],True)
        run('capture',['scripts/capture_longbench_qkv.py','--manifest',str(manifest),'--model',a.model,'--model-revision',a.model_revision,
                       '--out-index',str(index),'--snapshot-dir',str(out/'snapshots')],[index,index.with_suffix('.env.json'),out/'snapshots'])
        kernel_defaults=['--warmup',str(cfg['warmup']),'--repeats',str(cfg['repeats']),'--trials',str(cfg['trials'])]
        # Synthetic scans include the full S matrix on the full profile, including
        # S values where real documents/prefill may be unavailable.
        for source in ['synthetic_test','longbench_qkv']:
            name='synthetic' if source=='synthetic_test' else 'split'
            raw=out/'raw'/f'{name}.csv'
            cmd=['benchmarks/bench_kernel.py','--preset','longbench_full' if a.profile=='full' else 'longbench_quick',
                 '--input-source',source,'--seq-lens',*map(str,cfg['lengths']),*kernel_defaults,'--out',str(raw)]
            if source=='longbench_qkv':cmd+=['--snapshot-index',str(index)]
            if a.model.endswith('0.5B-Instruct'):cmd+=['--heads-q','14','--head-dim','64']
            run(name,cmd,[raw,raw.with_suffix('.env.json')])
            if raw.exists():
                summary=out/'summary'/f'{name}.csv'
                if run(name+'_summary',['scripts/summarize.py','--input',str(raw),'--out',str(summary)],[summary,summary.with_name(summary.stem+'_samples.csv'),summary.with_suffix('.cohorts.json')]):
                    run(name+'_plots',['scripts/plot_context_sweep.py','--input',str(summary),'--outdir',str(out/'figures'/name)],[out/'figures'/name])
                    run(name+'_diagnostics',['scripts/plot_kernel_diagnostics.py','--raw',str(raw),'--summary',str(summary),'--outdir',str(out/'figures'/(name+'_diagnostics'))],[out/'figures'/(name+'_diagnostics')])
        raw=out/'raw/backends.csv'
        run('backends',['benchmarks/bench_backends.py','--snapshot-index',str(index),'--n-split',str(a.n_split),*kernel_defaults,'--out',str(raw)],[raw,raw.with_suffix('.env.json')])
        llm=out/'raw/llm.csv'
        run('llm',['benchmarks/bench_llm.py','--manifest',str(manifest),'--model',a.model,'--model-revision',a.model_revision,
                   '--n-split',str(a.n_split),'--generated-tokens',str(cfg['steps']),'--warmup',str(cfg['llm_warmup']),
                   '--trials',str(cfg['trials']),'--variants','A','B','C','D','H0','H1','H2','H3','--out',str(llm)],[llm,llm.with_suffix('.env.json')])
        for name,kind in [('backends','kernel'),('llm','llm')]:
            raw=out/'raw'/f'{name}.csv';summary=out/'summary'/f'{name}.csv'
            if raw.exists() and run(name+'_summary',['scripts/summarize_methods.py','--kind',kind,'--input',str(raw),'--out',str(summary)],[out/'summary'/f for f in [f'{name}.csv',f'{name}_samples.csv',f'{name}_cohorts.json',f'{name}_interactions.csv',f'{name}_interactions_samples.csv',f'{name}_interactions_trials.csv']]):
                run(name+'_plots',['scripts/plot_method_interaction.py','--input',str(summary),'--outdir',str(out/'figures'/name)],[out/'figures'/name])
        # Record status coverage independently of subprocess exit codes, including
        # expected T4 FA2 N/A, generation position limits, sample shortages and OOM.
        import csv
        report['metric_coverage']={}
        report['non_ok_cases']=[]
        for path in (out/'raw').glob('*.csv'):
            with path.open() as f:rows=list(csv.DictReader(f))
            counts={}
            for row in rows:
                key=row.get('variant') or row.get('algorithm') or 'unknown'
                if row.get('status')!='ok':
                    report['non_ok_cases'].append({k:row.get(k,'') for k in ['input_source','sample_id','target_seq_len','variant','algorithm','trial','status','skip_reason']})
                status=row['status'];counts.setdefault(key,{})[status]=counts.setdefault(key,{}).get(status,0)+1
            report['metric_coverage'][path.name]=counts
        report['phase5_factorial_observed']=(out/'summary/llm_interactions.csv').exists() and (out/'summary/llm_interactions.csv').stat().st_size>2
        report['pipeline_completed']=True
        report['failed_stages']=[name for name,s in report['stages'].items() if not s.get('accepted',s['returncode']==0)]
        save();print(json.dumps(dict(run_directory=str(out),failed_stages=report['failed_stages'],metric_coverage=report['metric_coverage']),indent=2))
        if report['failed_stages']:raise SystemExit(1)
    except KeyboardInterrupt:
        save();raise SystemExit(130)

if __name__=='__main__':main()
