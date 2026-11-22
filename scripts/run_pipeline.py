"""Run the three supported models on LongBench v2, 128–64K; quality is opt-in."""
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
sys.path.insert(0,str(ROOT))
from flashdecoding.workload import MODELS, LENGTHS, samples_for_length
from scripts.prepare_longbench import DATASET_REVISION
# Load the stdlib-only display without importing torch in the orchestration process.
import importlib.util
_spec=importlib.util.spec_from_file_location('fd_progress',ROOT/'flashdecoding/progress.py')
_progress=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_progress)
PROFILES={
 'full':dict(lengths=LENGTHS,samples=25,warmup=50,repeats=200,trials=5,steps=128,llm_warmup=2),
 'quick':dict(lengths=LENGTHS,samples=1,warmup=10,repeats=50,trials=3,steps=128,llm_warmup=2),
 'smoke':dict(lengths=LENGTHS,samples=1,warmup=3,repeats=10,trials=1,steps=4,llm_warmup=1),
}
QUALITY_PROFILES={
 'full':dict(ppl_context=2048,ppl_stride=512,ppl_max_scored_tokens=0,mmlu_limit_per_subject=0,mmlu_subjects=None,mmlu_shots=5),
 'quick':dict(ppl_context=2048,ppl_stride=512,ppl_max_scored_tokens=1024,mmlu_limit_per_subject=2,mmlu_subjects=None,mmlu_shots=5),
 'smoke':dict(ppl_context=128,ppl_stride=32,ppl_max_scored_tokens=32,mmlu_limit_per_subject=1,mmlu_subjects=['abstract_algebra','high_school_physics'],mmlu_shots=5),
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
    p.add_argument('--no-progress',action='store_true',help='disable live display; progress JSON is still saved')
    p.add_argument('--progress-interval',type=float,default=10,help='seconds between progress lines when redirected')
    p.add_argument('--profile',choices=PROFILES,default='full')
    p.add_argument('--python-executable',default=os.environ.get('FLASHDECODING_PYTHON'),help='use a prepared interpreter without uv syncing the primary environment')
    p.add_argument('--outdir',help='new run directory; existing requires --resume')
    p.add_argument('--gpu',default=os.environ.get('CUDA_VISIBLE_DEVICES','0'),help='one physical index or UUID')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--seq-lens',nargs='+',type=int)
    p.add_argument('--samples',type=int)
    p.add_argument('--long-samples',type=int,default=3,help='article cap for 16K and 32K')
    p.add_argument('--samples-64k',type=int,default=1,help='article cap for 64K')
    p.add_argument('--generated-tokens',type=int)
    p.add_argument('--trials',type=int)
    p.add_argument('--n-split',type=int,default=64)
    p.add_argument('--splits',nargs='+',type=int,default=[1,2,4,8,16,32,64])
    p.add_argument('--stage-timeout-seconds',type=int,default=0)
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--with-quality',action='store_true',help='run PPL and MMLU after speed measurements')
    p.add_argument('--allow-position-extension',action=argparse.BooleanOptionalAction,default=None,help='native RoPE extrapolation for timing; defaults on for Qwen2.5 at 64K')
    p.add_argument('--skip-tests',action='store_true',help='explicitly omit tests; report records this')
    p.add_argument('--ppl-context',type=int)
    p.add_argument('--ppl-stride',type=int)
    p.add_argument('--ppl-max-scored-tokens',type=int,help='0 = complete WikiText-2 test')
    p.add_argument('--mmlu-limit-per-subject',type=int,help='0 = complete MMLU test')
    p.add_argument('--mmlu-subjects',nargs='+')
    p.add_argument('--mmlu-shots',type=int,choices=[0,5])
    a=p.parse_args()
    a.model_key=a.model
    a.model,a.model_revision=MODELS[a.model_key]
    if a.allow_position_extension is None:a.allow_position_extension=a.model_key=='qwen25'
    if a.progress_interval<=0:p.error('--progress-interval must be positive')
    if not a.gpu or ',' in a.gpu:p.error('--gpu must select exactly one physical GPU')
    cfg=dict(PROFILES[a.profile])
    quality=dict(QUALITY_PROFILES[a.profile])
    for key in quality:
        if getattr(a,key) is not None:quality[key]=getattr(a,key)
    if quality['ppl_context']<2 or not 1<=quality['ppl_stride']<quality['ppl_context']:p.error('Require 1 <= PPL stride < context')
    if min(quality['ppl_max_scored_tokens'],quality['mmlu_limit_per_subject'])<0:p.error('Quality limits must be nonnegative')
    cfg.update(quality=quality,numerical_checks='disabled')
    for arg,key in [('seq_lens','lengths'),('samples','samples'),('generated_tokens','steps'),('trials','trials')]:
        if getattr(a,arg) is not None:cfg[key]=getattr(a,arg)
    cfg['lengths']=sorted(set(cfg['lengths']))
    if not set(cfg['lengths'])<=set(LENGTHS):p.error('Use context lengths from the 128..65536 power-of-two matrix')
    if min(cfg['samples'],cfg['steps'],cfg['trials'],a.n_split,a.long_samples,a.samples_64k)<1:p.error('Invalid counts')
    cfg['samples_by_length']={s:samples_for_length(s,cfg['samples'],a.long_samples,a.samples_64k) for s in cfg['lengths']}
    case_count=sum(cfg['samples_by_length'].values())
    a.splits=sorted(set(a.splits))
    if min(a.splits)<1 or 1 not in a.splits:p.error('--splits must be positive and include 1')
    probe=subprocess.run(['nvidia-smi','-i',a.gpu,'--query-gpu=uuid,name,driver_version','--format=csv,noheader'],capture_output=True,text=True)
    if probe.returncode or not probe.stdout.strip():p.error('Selected physical GPU must be an accessible CUDA GPU: '+probe.stderr)
    out=Path(a.outdir) if a.outdir else ROOT/'results/runs'/(a.model_key+'_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out=out.resolve()
    if out.exists() and not a.resume:p.error(f'{out} exists; use --resume or a new directory')
    if a.resume and not (out/'run.json').exists():p.error('--resume requires an existing run.json')
    out.mkdir(parents=True,exist_ok=True)
    for name in ['raw','summary','figures','manifests','snapshots','logs']:(out/name).mkdir(exist_ok=True)
    uv=shutil.which('uv') or str(Path.home()/'.local/bin/uv')
    sources=[path for directory in ['flashdecoding','csrc','benchmarks','scripts','tests']
             for path in (ROOT/directory).rglob('*') if path.suffix in ('.py','.cu','.cuh','.cpp','.yaml','.sh')]
    sources += [ROOT/'uv.lock',ROOT/'pyproject.toml',ROOT/'.python-version']
    config=dict(run_directory=str(out),gpu_identity=probe.stdout.strip(),settings=cfg,arguments={k:v for k,v in vars(a).items() if k not in ['resume','outdir','no_progress','progress_interval']},
                source_hashes={str(path.relative_to(ROOT)):digest(path) for path in sorted(sources)})
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    report_path=out/'run.json'
    report=json.loads(report_path.read_text()) if a.resume else dict(config=config,fingerprint=fingerprint,stages={},pipeline_completed=False)
    if report['fingerprint']!=fingerprint:p.error('Configuration/source changed; use a new run directory')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,TOKENIZERS_PARALLELISM='false')
    env['PATH']=str(Path(a.python_executable).parent if a.python_executable else Path(uv).parent)+os.pathsep+env.get('PATH','')
    def save():report_path.write_text(json.dumps(report,indent=2)+'\n')
    save()
    stage_number=0;stage_total=15-int(a.skip_tests)+(3 if a.with_quality else 0)
    def run(name,args,outputs,critical=False):
        nonlocal stage_number
        stage_number+=1
        stage_label=f'[{stage_number}/{stage_total}] {name}'
        previous=report['stages'].get(name)
        if a.resume and previous and previous.get('accepted',previous['returncode']==0) and previous.get('artifacts') and all(Path(path).exists() and digest(path)==sha for path,sha in previous['artifacts'].items()):
            print(f'RESUME verified {stage_label}',flush=True);return True
        command=[a.python_executable,*args] if a.python_executable else [uv,'run','python',*args]
        if name=='sync':command=[a.python_executable,'-c','import torch, transformers; print(torch.__version__, transformers.__version__)'] if a.python_executable else [uv,'sync','--locked']
        if a.resume and name in ['quality_ppl','quality_mmlu']:
            if (outputs[0]/'metadata.json').exists():command.append('--resume')
        elif a.resume and any(flag in args for flag in ['--out','--out-index','--outdir']):
            command.append('--overwrite')
        log=out/'logs'/f'{name}.log'
        progress_path=out/'logs'/f'{name}.progress.json'
        if progress_path.exists():progress_path.unlink()
        child_env=dict(env,PYTHONUNBUFFERED='1')
        child_env.pop('FLASHDECODING_PROGRESS_FILE',None)
        if name in ['prepare','prepare_quality','capture','split','backends','llm','long_context_preflight','quality_ppl','quality_mmlu']:
            child_env['FLASHDECODING_PROGRESS_FILE']=str(progress_path)
        display=None if a.no_progress else _progress.Display(interval=a.progress_interval)
        print(f'START {stage_label}: {log}',flush=True)
        started=time.monotonic()
        proc=None;code=-1;reason=''
        try:
            with log.open('w') as f:
                proc=subprocess.Popen(command,cwd=ROOT,env=child_env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                while True:
                    try:code=proc.wait(timeout=1);break
                    except subprocess.TimeoutExpired:
                        if display:
                            state=_progress.read_state(progress_path) or dict(detail='initializing / see stage log')
                            elapsed=time.monotonic()-started
                            state['elapsed_seconds']=elapsed
                            done,total=state.get('completed',0),state.get('total',0)
                            state['eta_seconds']=elapsed*(total-done)/done if done else None
                            display.show(stage_label,state)
                        if a.stage_timeout_seconds and time.monotonic()-started>a.stage_timeout_seconds:
                            reason='stage_timeout';stop(proc);code=124;break
        except KeyboardInterrupt:
            reason='interrupted';code=130
            raise
        finally:
            if proc:stop(proc)
            if display:
                state=_progress.read_state(progress_path) or dict(completed=int(code==0),total=1,unit='stage',eta_seconds=0 if code==0 else None,detail=f'exit={code}')
                state['elapsed_seconds']=time.monotonic()-started
                display.show(stage_label,state,elapsed=time.monotonic()-started,force=True);display.close()
            paths=[log,progress_path]
            for path in outputs:
                paths.extend(sorted(path.rglob('*')) if path.is_dir() else [path])
            outcome={}
            accepted=code==0
            if name in ['capture','split','backends','llm','long_context_preflight'] and outputs and outputs[0].exists():
                import csv
                spec=importlib.util.spec_from_file_location('fd_run_status',ROOT/'flashdecoding/run_status.py')
                status_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(status_module)
                outcome=status_module.inspect_rows(outputs[0])
                if name=='capture':
                    required_rows=[json.loads(line) for line in outputs[0].read_text().splitlines() if line.strip()]
                    expected=case_count
                else:
                    with outputs[0].open() as source:required_rows=list(csv.DictReader(source))
                    expected=4 if name=='long_context_preflight' else case_count*(4 if name=='llm' else len(a.splits) if name=='split' else 6)*cfg['trials']
                def usable(row):
                    return row.get('status')=='ok' or (name=='backends' and row.get('status')=='unavailable' and row.get('algorithm')=='flashattention2')
                coverage_ok=len(required_rows)==expected and all(usable(row) for row in required_rows)
                outcome.update(required_rows=expected,required_speed_coverage_passed=coverage_ok)
                accepted=code in [0,1] and coverage_ok
                if not accepted:reason='required_speed_measurements_missing_or_failed'
            report['stages'][name]=dict(command=command,returncode=code,accepted=accepted,reason=reason,outcome=outcome,elapsed_seconds=time.monotonic()-started,
                                      artifacts={str(path):digest(path) for path in paths if path.is_file()})
            save()
        print(f'END {stage_label}: exit={code}; outcome={outcome.get("status_counts",{})}',flush=True)
        if not accepted and critical:raise SystemExit(f'Critical stage {name} failed; see {log}')
        return accepted
    try:
        run('sync',[],[],True)
        run('environment',['-m','flashdecoding.env_check','--build'],[],True)
        if not a.skip_tests:
            run('tests',['-m','pytest','-q','tests/','--junitxml='+str(out/'raw/tests.xml'),'-o','junit_family=legacy'],[out/'raw/tests.xml'],True)
        manifest=out/'manifests/longbench.jsonl';index=out/'manifests/qkv.jsonl'
        prepare=['scripts/prepare_longbench.py','--model',a.model,'--tokenizer-revision',a.model_revision,
                 '--samples',str(cfg['samples']),'--long-samples',str(a.long_samples),'--samples-64k',str(a.samples_64k),
                 '--seq-lens',*map(str,cfg['lengths']),'--out',str(manifest)]
        run('prepare',prepare,[manifest,manifest.with_suffix('.selection.json')],True)
        # Check the longest context before spending time on the full matrix.
        preflight=out/'raw/long_context_preflight.csv'
        extension=['--allow-position-extension'] if a.allow_position_extension else []
        run('long_context_preflight',['benchmarks/bench_llm.py','--manifest',str(manifest),
            '--model',a.model,'--model-revision',a.model_revision,'--seq-lens',str(max(cfg['lengths'])),
            '--samples','1','--generated-tokens',str(cfg['steps']),'--warmup','1','--trials','1',
            '--variants','A','B','C','D','--n-split',str(a.n_split),'--skip-numerical-checks',
            '--out',str(preflight),*extension],[preflight,preflight.with_suffix('.env.json')],True)
        quality_input=out/'manifests/quality.json'
        quality_prepare=['scripts/prepare_quality.py','--model',a.model,'--model-revision',a.model_revision,
                         '--ppl-max-scored-tokens',str(quality['ppl_max_scored_tokens']),
                         '--mmlu-limit-per-subject',str(quality['mmlu_limit_per_subject']),'--out',str(quality_input)]
        if quality['mmlu_subjects']:quality_prepare+=['--mmlu-subjects',*quality['mmlu_subjects']]
        if a.with_quality:run('prepare_quality',quality_prepare,[quality_input],True)
        run('capture',['scripts/capture_longbench_qkv.py','--manifest',str(manifest),'--model',a.model,'--model-revision',a.model_revision,
                       '--skip-numerical-checks',*extension,
                       '--out-index',str(index),'--snapshot-dir',str(out/'snapshots')],[index,index.with_suffix('.env.json'),out/'snapshots'])
        kernel_defaults=['--warmup',str(cfg['warmup']),'--repeats',str(cfg['repeats']),'--trials',str(cfg['trials']),'--skip-numerical-checks']
        split=out/'raw/split.csv'
        run('split',['benchmarks/bench_kernel.py','--snapshot-index',str(index),'--seq-lens',*map(str,cfg['lengths']),
            '--splits',*map(str,a.splits),*kernel_defaults,'--out',str(split)],[split,split.with_suffix('.env.json')])
        raw=out/'raw/backends.csv'
        run('backends',['benchmarks/bench_backends.py','--snapshot-index',str(index),'--n-split',str(a.n_split),*kernel_defaults,'--out',str(raw)],[raw,raw.with_suffix('.env.json')])
        llm=out/'raw/llm.csv'
        run('llm',['benchmarks/bench_llm.py','--manifest',str(manifest),'--model',a.model,'--model-revision',a.model_revision,
                   '--skip-numerical-checks',
                   '--n-split',str(a.n_split),'--generated-tokens',str(cfg['steps']),'--warmup',str(cfg['llm_warmup']),
                   '--trials',str(cfg['trials']),'--variants','A','B','C','D','--out',str(llm),
                   *(['--allow-position-extension'] if a.allow_position_extension else [])],[llm,llm.with_suffix('.env.json')])
        for name,kind in [('split','split'),('backends','kernel'),('llm','llm')]:
            raw=out/'raw'/f'{name}.csv';summary=out/'summary'/f'{name}.csv'
            if raw.exists() and run(name+'_summary',['scripts/summarize_methods.py','--kind',kind,'--input',str(raw),'--out',str(summary)],[out/'summary'/f for f in [f'{name}.csv',f'{name}_samples.csv',f'{name}_cohorts.json',f'{name}_interactions.csv',f'{name}_interactions_samples.csv',f'{name}_interactions_trials.csv']]):
                run(name+'_plots',['scripts/plot_split_sweep.py' if name=='split' else 'scripts/plot_method_interaction.py','--input',str(summary),'--outdir',str(out/'figures'/('llm' if name=='llm' else 'backend'))],[out/'figures'/('llm' if name=='llm' else 'backend')])
        for task in (['ppl','mmlu'] if a.with_quality else []):
            run('quality_'+task,['benchmarks/evaluate_quality.py','--prepared',str(quality_input),'--task',task,
                '--ppl-context',str(quality['ppl_context']),'--ppl-stride',str(quality['ppl_stride']),
                '--mmlu-shots',str(quality['mmlu_shots']),'--n-split',str(a.n_split),
                '--outdir',str(out/'quality'/task)],[out/'quality'/task])
        # Record status coverage independently of subprocess exit codes, including
        # optional FA2 N/A, generation position limits, sample shortages and OOM.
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
        report['quality_results']={task:json.loads((out/'quality'/task/'summary.json').read_text())
                                   for task in ['ppl','mmlu'] if (out/'quality'/task/'summary.json').exists()}
        report['failed_stages']=[name for name,s in report['stages'].items() if not s.get('accepted',s['returncode']==0)]
        report['validation_failed_stages']=[name for name in report['failed_stages'] if report['stages'][name].get('outcome',{}).get('complete_row_count',False) and report['stages'][name].get('outcome',{}).get('numerical_failed_rows',0)>0 and not report['stages'][name].get('outcome',{}).get('execution_failed_rows',0)]
        report['execution_failed_stages']=[name for name in report['failed_stages'] if name not in report['validation_failed_stages']]
        print('Execution failures:',report['execution_failed_stages'],'Numerical validation failures:',report['validation_failed_stages'],flush=True)
        save();print(json.dumps(dict(run_directory=str(out),failed_stages=report['failed_stages'],metric_coverage=report['metric_coverage']),indent=2))
        if report['failed_stages']:raise SystemExit(1)
    except KeyboardInterrupt:
        save();raise SystemExit(130)

if __name__=='__main__':main()
