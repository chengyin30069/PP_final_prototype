"""Speed-only launcher: extend Qwen by 64K or measure Llama on the shared old articles."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from flashdecoding.io import sha256_file
from scripts.prepare_long64k import MODELS,LENGTHS


def shared_plan(baseline,limit):
    key=hashlib.sha256(json.dumps(dict(baseline=str(baseline),
        manifest=sha256_file(baseline/'manifests/longbench.jsonl'),
        selection=sha256_file(baseline/'manifests/longbench.selection.json'),models=MODELS,limit=limit,
        preparer=sha256_file(ROOT/'scripts/prepare_long64k.py')),sort_keys=True).encode()).hexdigest()
    cache=ROOT/'.cache/long64k';cache.mkdir(parents=True,exist_ok=True)
    plan=cache/key
    with (cache/(key+'.lock')).open('w') as lock:
        waiting=False
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                if not waiting:print('Waiting for the other GPU launcher to prepare the same shared article selection...',flush=True);waiting=True
                time.sleep(1)
        if not plan.exists():
            temporary=Path(tempfile.mkdtemp(prefix='prepare-',dir=cache))
            try:
                cmd=[sys.executable,'scripts/prepare_long64k.py','--baseline-run',str(baseline),'--outdir',str(temporary/'plan')]
                if limit is not None:cmd+=['--limit',str(limit)]
                subprocess.run(cmd,cwd=ROOT,check=True)
                (temporary/'plan').rename(plan)
            finally:shutil.rmtree(temporary)
        selection=json.loads((plan/'selection.json').read_text())
        for path,sha in selection['source_hashes'].items():
            if sha256_file(path)!=sha:raise ValueError('Cached selection baseline changed')
        for kind,sha in selection['manifest_hashes'].items():
            if sha256_file(plan/f'{kind}.jsonl')!=sha:raise ValueError('Cached selection manifest corrupted')
    return plan,selection


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=MODELS,required=True)
    p.add_argument('--baseline-run',default='results/runs/qwen35_2b_long32k_speed_quality_gpu1')
    p.add_argument('--gpu');p.add_argument('--outdir');p.add_argument('--resume',action='store_true')
    p.add_argument('--profile',choices=['full','quick','smoke'],default='full')
    p.add_argument('--limit-articles',type=int,help='development only; default all old articles eligible in both tokenizers')
    p.add_argument('--seq-lens',nargs='+',type=int,help='Llama only; Qwen always measures only 65536')
    p.add_argument('--trials',type=int);p.add_argument('--generated-tokens',type=int)
    p.add_argument('--no-progress',action='store_true');p.add_argument('--progress-interval',type=float,default=10)
    a=p.parse_args()
    if a.kind=='qwen35' and a.seq_lens and a.seq_lens!=[65536]:p.error('Qwen extends only 65536; shorter contexts are reused')
    if a.limit_articles is not None and a.limit_articles<1:p.error('--limit-articles must be positive')
    lengths=[65536] if a.kind=='qwen35' else sorted(set(a.seq_lens or LENGTHS))
    if not set(lengths)<=set(LENGTHS):p.error('Unsupported context length')
    gpu=a.gpu or ('1' if a.kind=='qwen35' else '0')
    out=Path(a.outdir or ('results/runs/qwen35_2b_128_64k_speed_gpu1' if a.kind=='qwen35' else 'results/runs/llama32_1b_128_64k_speed_gpu0')).resolve()
    if out.exists() and not a.resume:p.error(f'{out} exists; use --resume or a new output directory')
    out.mkdir(parents=True,exist_ok=True)
    baseline=Path(a.baseline_run).resolve()
    baseline_receipt=json.loads((baseline/'run.json').read_text())
    if a.kind=='qwen35':
        from scripts.merge_qwen64k import verify_reused_implementation
        verify_reused_implementation(baseline)
        baseline_gpu=json.loads((baseline/'raw/llm.env.json').read_text())['gpu_uuid'].removeprefix('GPU-')
        selected_gpu=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip().removeprefix('GPU-')
        if selected_gpu!=baseline_gpu:p.error('Qwen extension must use the same physical GPU as the reused measurements')
        cfg=baseline_receipt['config']['settings']
        if a.profile!='full' or (a.trials is not None and a.trials!=cfg['trials']) or (a.generated_tokens is not None and a.generated_tokens!=cfg['steps']):
            p.error('Qwen extension must match the existing full-run timing protocol; refusing an incompatible combined curve')
        for name in ['synthetic','split','backends','llm']:
            stage=baseline_receipt['stages'][name];path=(baseline/'raw'/f'{name}.csv').resolve()
            if not stage.get('accepted',stage['returncode']==0) or stage['artifacts'].get(str(path))!=sha256_file(path):
                p.error(f'Cannot reuse incomplete or changed baseline measurements: {name}')
        for name,sha in baseline_receipt['config']['source_hashes'].items():
            if name.startswith('csrc/') or name in ['flashdecoding/qwen35.py','flashdecoding/compile.py','flashdecoding/ops.py','flashdecoding/backends.py']:
                if sha256_file(ROOT/name)!=sha:p.error(f'Qwen measured implementation changed: {name}')
    plan,selection=shared_plan(baseline,a.limit_articles)
    fingerprint=hashlib.sha256(json.dumps(dict(kind=a.kind,baseline=str(baseline),gpu=gpu,lengths=lengths,
        profile=a.profile,trials=a.trials,steps=a.generated_tokens,plan=sha256_file(plan/'selection.json')),sort_keys=True).encode()).hexdigest()
    launcher=out/'launcher.json'
    if launcher.exists() and json.loads(launcher.read_text())['fingerprint']!=fingerprint:p.error('Launcher configuration changed; use a new output directory')
    launcher.write_text(json.dumps(dict(fingerprint=fingerprint,selection_plan=str(plan),kind=a.kind,complete=False),indent=2)+'\n')
    shutil.copyfile(plan/'selection.json',out/'selection.json')
    model,revision=MODELS[a.kind]
    measured=out/('measurements_64k' if a.kind=='qwen35' else 'measurements_128_64k')
    print(f'Model={model}; GPU={gpu}; shared articles={selection["sample_count"]}; S={lengths}; speed only',flush=True)
    cmd=[sys.executable,'scripts/run_t4_metrics.py','--python-executable',sys.executable,
         '--profile',a.profile,'--gpu',gpu,'--model',model,'--model-revision',revision,
         '--dataset','longbench-v2-long64k','--dataset-revision',selection['dataset_revision'],
         '--prepared-manifest',str(plan/f'{a.kind}.jsonl'),'--samples-per-subset',str(selection['sample_count']),
         '--seq-lens',*map(str,lengths),'--speed-only','--skip-tests','--outdir',str(measured),
         '--progress-interval',str(a.progress_interval)]
    if a.no_progress:cmd.append('--no-progress')
    if a.trials is not None:cmd+=['--trials',str(a.trials)]
    if a.generated_tokens is not None:cmd+=['--generated-tokens',str(a.generated_tokens)]
    if a.resume and (measured/'run.json').exists():cmd.append('--resume')
    subprocess.run(cmd,cwd=ROOT,check=True)
    combined=out/'combined_128_64k'
    if a.kind=='qwen35':
        cmd=[sys.executable,'scripts/merge_qwen64k.py','--baseline-run',str(baseline),'--extension-run',str(measured),
             '--plan',str(plan/'selection.json'),'--outdir',str(combined)]
        if a.resume and combined.exists():cmd.append('--overwrite')
        subprocess.run(cmd,cwd=ROOT,check=True)
    result=json.loads(launcher.read_text());result.update(complete=True,measured_run=str(measured),
        results=str((combined if a.kind=='qwen35' else measured)/'RESULTS.md'))
    launcher.write_text(json.dumps(result,indent=2)+'\n');print('DONE:',result['results'],flush=True)


if __name__=='__main__':
    try:main()
    except subprocess.CalledProcessError as exc:raise SystemExit(exc.returncode)
    except KeyboardInterrupt:raise SystemExit(130)
