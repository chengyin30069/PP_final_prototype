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
# Load the stdlib-only display without importing torch in the orchestration process.
import importlib.util
_spec=importlib.util.spec_from_file_location('fd_progress',ROOT/'flashdecoding/progress.py')
_progress=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_progress)
PROFILES={
 'full':dict(lengths=[128,256,512,1024,2048,4096,8192,16384,32768],subsets=['qasper','hotpotqa','multi_news','gov_report','narrativeqa'],samples=5,warmup=50,repeats=200,trials=5,steps=128,llm_warmup=2),
 'quick':dict(lengths=[512,2048,4096,8192],subsets=['qasper','multi_news'],samples=1,warmup=50,repeats=200,trials=3,steps=128,llm_warmup=2),
 'smoke':dict(lengths=[512],subsets=['qasper','multi_news'],samples=1,warmup=3,repeats=10,trials=2,steps=4,llm_warmup=2),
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
    p.add_argument('--subsets',nargs='+')
    p.add_argument('--samples-per-subset',type=int)
    p.add_argument('--generated-tokens',type=int)
    p.add_argument('--trials',type=int)
    p.add_argument('--n-split',type=int,default=16)
    p.add_argument('--stage-timeout-seconds',type=int,default=0)
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--model-revision',default='989aa7980e4cf806f80c7fef2b1adb7bc71aa306')
    p.add_argument('--dataset',choices=['longbench-v1','longbench-v2-long32k','longbench-v2-long64k'],default='longbench-v1')
    p.add_argument('--prepared-manifest',help='validated long64k plan manifest; copied into this run')
    p.add_argument('--dataset-revision',default='5e628be450b7e67fb7ae6e201bd6d8f7056f7672')
    p.add_argument('--speed-only',action='store_true',help='omit quality data preparation, PPL, MMLU and quality plots')
    p.add_argument('--allow-position-extension',action='store_true',help='timing only: allow native default RoPE past declared position limit; record every affected row')
    p.add_argument('--skip-tests',action='store_true',help='explicitly omit tests; report records this')
    p.add_argument('--ppl-context',type=int)
    p.add_argument('--ppl-stride',type=int)
    p.add_argument('--ppl-max-scored-tokens',type=int,help='0 = complete WikiText-2 test')
    p.add_argument('--mmlu-limit-per-subject',type=int,help='0 = complete MMLU test')
    p.add_argument('--mmlu-subjects',nargs='+')
    p.add_argument('--mmlu-shots',type=int,choices=[0,5])
    a=p.parse_args()
    fixed_pool=a.dataset in ['longbench-v2-long32k','longbench-v2-long64k']
    if a.dataset=='longbench-v2-long64k' and not a.prepared_manifest:p.error('long64k requires --prepared-manifest')
    if a.progress_interval<=0:p.error('--progress-interval must be positive')
    if not a.gpu or ',' in a.gpu:p.error('--gpu must select exactly one physical GPU')
    cfg=dict(PROFILES[a.profile])
    quality=dict(QUALITY_PROFILES[a.profile])
    for key in quality:
        if getattr(a,key) is not None:quality[key]=getattr(a,key)
    if quality['ppl_context']<2 or not 1<=quality['ppl_stride']<quality['ppl_context']:p.error('Require 1 <= PPL stride < context')
    if min(quality['ppl_max_scored_tokens'],quality['mmlu_limit_per_subject'])<0:p.error('Quality limits must be nonnegative')
    cfg.update(quality=quality,numerical_checks='disabled')
    for arg,key in [('seq_lens','lengths'),('subsets','subsets'),('samples_per_subset','samples'),('generated_tokens','steps'),('trials','trials')]:
        if getattr(a,arg) is not None:cfg[key]=getattr(a,arg)
    cfg['lengths']=sorted(set(cfg['lengths']));cfg['subsets']=list(dict.fromkeys(cfg['subsets']))
    if fixed_pool:
        if a.subsets and a.subsets!=['long_context_32k']:p.error('long32k uses one fixed article pool; --subsets is not applicable')
        cfg['subsets']=['long_context_32k']
        if a.samples_per_subset is None:cfg['samples']=25
    if min(cfg['lengths'])<2 or min(cfg['samples'],cfg['steps'],cfg['trials'],a.n_split)<1:p.error('Invalid counts')
    probe=subprocess.run(['nvidia-smi','-i',a.gpu,'--query-gpu=uuid,name,driver_version','--format=csv,noheader'],capture_output=True,text=True)
    if probe.returncode or 'Tesla T4' not in probe.stdout:p.error('Selected physical GPU must be an accessible Tesla T4: '+probe.stderr)
    out=Path(a.outdir) if a.outdir else ROOT/'results/runs'/('t4_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out=out.resolve()
    if out.exists() and not a.resume:p.error(f'{out} exists; use --resume or a new directory')
    if a.resume and not (out/'run.json').exists():p.error('--resume requires an existing run.json')
    out.mkdir(parents=True,exist_ok=True)
    for name in ['raw','summary','figures','manifests','snapshots','logs','quality']:(out/name).mkdir(exist_ok=True)
    uv=shutil.which('uv') or str(Path.home()/'.local/bin/uv')
    sources=[path for directory in ['flashdecoding','csrc','benchmarks','scripts','tests']
             for path in (ROOT/directory).rglob('*') if path.suffix in ('.py','.cu','.cuh','.cpp','.yaml','.sh')]
    sources += [ROOT/'uv.lock',ROOT/'pyproject.toml',ROOT/'.python-version']
    config=dict(run_directory=str(out),gpu_identity=probe.stdout.strip(),settings=cfg,arguments={k:v for k,v in vars(a).items() if k not in ['resume','outdir','no_progress','progress_interval']},
                source_hashes={str(path.relative_to(ROOT)):digest(path) for path in sorted(sources)})
    if a.prepared_manifest:config['prepared_manifest_sha256']=digest(a.prepared_manifest)
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    report_path=out/'run.json'
    report=json.loads(report_path.read_text()) if a.resume else dict(config=config,fingerprint=fingerprint,stages={},pipeline_completed=False)
    if report['fingerprint']!=fingerprint:p.error('Configuration/source changed; use a new run directory')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,TORCH_CUDA_ARCH_LIST='7.5',TOKENIZERS_PARALLELISM='false')
    env['PATH']=str(Path(a.python_executable).parent if a.python_executable else Path(uv).parent)+os.pathsep+env.get('PATH','')
    def save():report_path.write_text(json.dumps(report,indent=2)+'\n')
    save()
    stage_number=0;stage_total=37-int(a.skip_tests)-(4 if a.speed_only else 0)+int(fixed_pool)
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
        if name in ['prepare','prepare_quality','capture','synthetic','split','backends','llm','long_context_preflight','quality_ppl','quality_mmlu']:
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
            if name in ['capture','synthetic','split','backends','llm','long_context_preflight'] and outputs and outputs[0].exists():
                spec=importlib.util.spec_from_file_location('fd_run_status',ROOT/'flashdecoding/run_status.py')
                status_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(status_module)
                outcome=status_module.inspect_rows(outputs[0])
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
                outcome['expected_row_count']=expected
                outcome['complete_row_count']=len(rows)==expected
                accepted=len(rows)==expected and all(r.get('status') in ['ok','skipped','unavailable'] for r in rows)
                if accepted:reason='completed_with_explicit_skips'
            if fixed_pool and name in ['capture','synthetic','split','backends','llm','long_context_preflight'] and outputs and outputs[0].exists():
                import csv
                if name=='capture':
                    required_rows=[json.loads(line) for line in outputs[0].read_text().splitlines() if line.strip()]
                    expected=len(cfg['lengths'])*cfg['samples']
                else:
                    with outputs[0].open() as source:required_rows=list(csv.DictReader(source))
                    cases=len(cfg['lengths'])*(1 if name=='synthetic' else cfg['samples'])
                    methods=4 if name=='llm' else 6 if name=='backends' else 8 if a.profile=='full' else 7
                    expected=cases*methods*cfg['trials']
                    if name=='long_context_preflight':expected=4
                # A fixed, sufficiently long pool has no legitimate shortages.
                # Keep FA2's explicit T4 N/A; OOM/position/compiler skips fail
                # the run instead of silently yielding incomplete long curves.
                def usable(row):
                    return row.get('status')=='ok' or (name=='backends' and row.get('status')=='unavailable' and row.get('algorithm')=='flashattention2')
                coverage_ok=len(required_rows)==expected and all(usable(row) for row in required_rows)
                outcome.update(required_rows=expected,required_speed_coverage_passed=coverage_ok)
                accepted=code in [0,1] and coverage_ok
                if not accepted:reason='required_long32k_measurements_missing_or_failed'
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
        prepare=['scripts/prepare_longbench.py','--subsets',*cfg['subsets'],'--dataset-revision',a.dataset_revision,
                       '--model',a.model,'--tokenizer-revision',a.model_revision,'--samples-per-subset',str(cfg['samples']),
                       '--seq-lens',*map(str,cfg['lengths']),'--out',str(manifest)]
        prepare_outputs=[manifest]
        if a.dataset=='longbench-v2-long32k':
            prepare=['scripts/prepare_long32k.py','--dataset-revision',a.dataset_revision,
                     '--model',a.model,'--tokenizer-revision',a.model_revision,'--samples',str(cfg['samples']),
                     '--seq-lens',*map(str,cfg['lengths']),'--out',str(manifest)]
            prepare_outputs.append(manifest.with_suffix('.selection.json'))
        elif a.dataset=='longbench-v2-long64k':
            prepare=['scripts/copy_speed_manifest.py','--input',a.prepared_manifest,'--model',a.model,
                     '--revision',a.model_revision,'--samples',str(cfg['samples']),
                     '--seq-lens',*map(str,cfg['lengths']),'--out',str(manifest)]
            prepare_outputs.append(manifest.with_suffix('.selection.json'))
        run('prepare',prepare,prepare_outputs,True)
        # Derive synthetic shapes from the actual checkpoint, including 2B/4B
        # models of the same architecture with different GQA head counts.
        shape_path=out/'manifests/model_shape.json'
        run('model_shape',['scripts/inspect_model_shape.py','--model',a.model,'--revision',a.model_revision,
                           '--out',str(shape_path)],[shape_path],True)
        shape=json.loads(shape_path.read_text())
        if fixed_pool:
            # Fail on the hardest case before spending hours on shorter ones.
            preflight=out/'raw/long_context_preflight.csv'
            run('long_context_preflight',['benchmarks/bench_llm.py','--manifest',str(manifest),
                '--model',a.model,'--model-revision',a.model_revision,'--seq-lens',str(max(cfg['lengths'])),
                '--samples-per-subset','1','--generated-tokens',str(cfg['steps']),
                '--warmup','1','--trials','1','--variants','A','B','C','D','--n-split',str(a.n_split),
                '--skip-numerical-checks','--out',str(preflight),
                *(['--allow-position-extension'] if a.allow_position_extension else [])],
                [preflight,preflight.with_suffix('.env.json')],True)
        quality_input=out/'manifests/quality.json'
        quality_prepare=['scripts/prepare_quality.py','--model',a.model,'--model-revision',a.model_revision,
                         '--ppl-max-scored-tokens',str(quality['ppl_max_scored_tokens']),
                         '--mmlu-limit-per-subject',str(quality['mmlu_limit_per_subject']),'--out',str(quality_input)]
        if quality['mmlu_subjects']:quality_prepare+=['--mmlu-subjects',*quality['mmlu_subjects']]
        if not a.speed_only:run('prepare_quality',quality_prepare,[quality_input],True)
        run('capture',['scripts/capture_longbench_qkv.py','--manifest',str(manifest),'--model',a.model,'--model-revision',a.model_revision,
                       '--skip-numerical-checks',
                       '--out-index',str(index),'--snapshot-dir',str(out/'snapshots')],[index,index.with_suffix('.env.json'),out/'snapshots'])
        kernel_defaults=['--warmup',str(cfg['warmup']),'--repeats',str(cfg['repeats']),'--trials',str(cfg['trials']),'--skip-numerical-checks']
        # Synthetic scans include the full S matrix on the full profile, including
        # S values where real documents/prefill may be unavailable.
        for source in ['synthetic_test','longbench_qkv']:
            name='synthetic' if source=='synthetic_test' else 'split'
            raw=out/'raw'/f'{name}.csv'
            cmd=['benchmarks/bench_kernel.py','--preset','longbench_full' if a.profile=='full' else 'longbench_quick',
                 '--input-source',source,'--seq-lens',*map(str,cfg['lengths']),*kernel_defaults,'--out',str(raw)]
            if source=='longbench_qkv':cmd+=['--snapshot-index',str(index)]
            cmd+=['--heads-q',str(shape['heads_q']),'--heads-kv',str(shape['heads_kv']),'--head-dim',str(shape['head_dim'])]
            run(name,cmd,[raw,raw.with_suffix('.env.json')])
            if raw.exists():
                summary=out/'summary'/f'{name}.csv'
                if run(name+'_summary',['scripts/summarize.py','--input',str(raw),'--out',str(summary)],[summary,summary.with_name(summary.stem+'_samples.csv'),summary.with_suffix('.cohorts.json')]):
                    run(name+'_plots',['scripts/plot_context_sweep.py','--input',str(summary),'--outdir',str(out/'figures'/name)],[out/'figures'/name])
                    run(name+'_diagnostics',['scripts/plot_kernel_diagnostics.py','--raw',str(raw),'--summary',str(summary),'--outdir',str(out/'figures'/(name+'_diagnostics'))],[out/'figures'/(name+'_diagnostics')])
                if source=='longbench_qkv' and raw.exists():
                    sub=out/'summary/split_by_subset.csv'
                    if run('split_by_subset_summary',['scripts/summarize.py','--input',str(raw),'--out',str(sub),'--by-subset'],[sub,sub.with_name('split_by_subset_samples.csv'),sub.with_suffix('.cohorts.json')]):
                        run('split_by_subset_plots',['scripts/plot_context_sweep.py','--input',str(sub),'--outdir',str(out/'figures/split_by_subset')],[out/'figures/split_by_subset'])
        raw=out/'raw/backends.csv'
        run('backends',['benchmarks/bench_backends.py','--snapshot-index',str(index),'--n-split',str(a.n_split),*kernel_defaults,'--out',str(raw)],[raw,raw.with_suffix('.env.json')])
        llm=out/'raw/llm.csv'
        run('llm',['benchmarks/bench_llm.py','--manifest',str(manifest),'--model',a.model,'--model-revision',a.model_revision,
                   '--skip-numerical-checks',
                   '--n-split',str(a.n_split),'--generated-tokens',str(cfg['steps']),'--warmup',str(cfg['llm_warmup']),
                   '--trials',str(cfg['trials']),'--variants','A','B','C','D','H0','H1','H2','H3','--out',str(llm),
                   *(['--allow-position-extension'] if a.allow_position_extension else [])],[llm,llm.with_suffix('.env.json')])
        for name,kind in [('backends','kernel'),('llm','llm')]:
            raw=out/'raw'/f'{name}.csv';summary=out/'summary'/f'{name}.csv'
            if raw.exists() and run(name+'_summary',['scripts/summarize_methods.py','--kind',kind,'--input',str(raw),'--out',str(summary)],[out/'summary'/f for f in [f'{name}.csv',f'{name}_samples.csv',f'{name}_cohorts.json',f'{name}_interactions.csv',f'{name}_interactions_samples.csv',f'{name}_interactions_trials.csv']]):
                run(name+'_plots',['scripts/plot_method_interaction.py','--input',str(summary),'--outdir',str(out/'figures'/name)],[out/'figures'/name])
            if raw.exists():
                sub=out/'summary'/f'{name}_by_subset.csv'
                sub_outputs=[sub]+[sub.with_name(sub.stem+'_'+suffix+extension) for suffix,extension in [('samples','.csv'),('cohorts','.json'),('interactions','.csv'),('interactions_samples','.csv'),('interactions_trials','.csv')]]
                if run(name+'_by_subset_summary',['scripts/summarize_methods.py','--kind',kind,'--input',str(raw),'--out',str(sub),'--by-subset'],sub_outputs):
                    run(name+'_by_subset_plots',['scripts/plot_method_interaction.py','--input',str(sub),'--outdir',str(out/'figures'/(name+'_by_subset'))],[out/'figures'/(name+'_by_subset')])
        # The overview must expose measured 16K/32K data even where one of the
        # five original subsets has no documents long enough for a strict cohort.
        for name,kind in [('split',None),('backends','kernel'),('llm','llm')]:
            raw=out/'raw'/f'{name}.csv';summary=out/'summary'/f'{name}_available.csv'
            if not raw.exists():continue
            args=['scripts/summarize.py'] if kind is None else ['scripts/summarize_methods.py','--kind',kind]
            args+=['--input',str(raw),'--out',str(summary),'--cohort-policy','available-subsets']
            companions=[summary.with_name(summary.stem+'_samples.csv'),summary.with_suffix('.cohorts.json')] if kind is None else [summary.with_name(summary.stem+'_'+suffix+extension) for suffix,extension in [('samples','.csv'),('cohorts','.json'),('interactions','.csv'),('interactions_samples','.csv'),('interactions_trials','.csv')]]
            if run(name+'_available_summary',args,[summary,*companions]):
                plot='scripts/plot_context_sweep.py' if kind is None else 'scripts/plot_method_interaction.py'
                run(name+'_available_plots',[plot,'--input',str(summary),'--outdir',str(out/'figures'/(name+'_available'))],[out/'figures'/(name+'_available')])
        run('results_overview',['scripts/report_results.py','--run',str(out)],[out/'RESULTS.md'])
        for task in ([] if a.speed_only else ['ppl','mmlu']):
            run('quality_'+task,['benchmarks/evaluate_quality.py','--prepared',str(quality_input),'--task',task,
                '--ppl-context',str(quality['ppl_context']),'--ppl-stride',str(quality['ppl_stride']),
                '--mmlu-shots',str(quality['mmlu_shots']),'--n-split',str(a.n_split),
                '--outdir',str(out/'quality'/task)],[out/'quality'/task])
        quality_summaries=[out/'quality'/task/'summary.json' for task in ['ppl','mmlu']]
        if not a.speed_only and all(path.exists() for path in quality_summaries):
            run('quality_plots',['scripts/plot_quality.py','--ppl',str(quality_summaries[0]),'--mmlu',str(quality_summaries[1]),
                '--out',str(out/'summary/quality.csv'),'--outdir',str(out/'figures/quality')],[out/'summary/quality.csv',out/'figures/quality'])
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
