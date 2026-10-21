"""Run only PPL/MMLU with live progress, separate logs and item-level resume."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--model-revision',default='989aa7980e4cf806f80c7fef2b1adb7bc71aa306')
    p.add_argument('--gpu',default='0')
    p.add_argument('--outdir',required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--profile',choices=['full','smoke'],default='full')
    a=p.parse_args()
    if not a.gpu or ',' in a.gpu:p.error('Select exactly one physical GPU')
    out=Path(a.outdir).resolve();metadata=out/'quality_run.json'
    cfg=dict(model=a.model,model_revision=a.model_revision,gpu=a.gpu,profile=a.profile,n_split=16,
             ppl_context=2048 if a.profile=='full' else 128,ppl_stride=512 if a.profile=='full' else 32,mmlu_shots=5)
    if out.exists() and not a.resume:p.error('Output exists; use --resume or a new directory')
    if a.resume and (not metadata.exists() or json.loads(metadata.read_text())!=cfg):p.error('Resume configuration changed or quality_run.json missing')
    out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir(exist_ok=True)
    metadata.write_text(json.dumps(cfg,indent=2)+'\n')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,TORCH_CUDA_ARCH_LIST='7.5',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
    env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env.get('PATH','')
    env.setdefault('TORCH_EXTENSIONS_DIR',str(out/'.cache/extensions'))
    env.setdefault('TORCHINDUCTOR_CACHE_DIR',str(out/'.cache/inductor'))
    def run(name,args):
        command=[sys.executable,*args]
        print(f'START {name} | physical GPU {a.gpu} | log={out/"logs"/(name+".log")}',flush=True)
        with (out/'logs'/(name+'.log')).open('a' if a.resume else 'w') as log:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
            def pump():
                for line in proc.stdout:log.write(line);log.flush();print(line,end='',flush=True)
            reader=threading.Thread(target=pump,daemon=True);reader.start();started=time.monotonic()
            try:
                while proc.poll() is None:
                    reader.join(timeout=10)
                    if reader.is_alive() and proc.poll() is None:
                        print(f'[{name}] running | elapsed {int(time.monotonic()-started)}s | log={out/"logs"/(name+".log")}',flush=True)
                reader.join();code=proc.wait()
            except BaseException:
                if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
                proc.wait();reader.join();raise
        if code:raise SystemExit(code)
        print(f'END {name}: exit=0',flush=True)
    prepared=out/'quality.json'
    if not (a.resume and prepared.exists()):
        args=['scripts/prepare_quality.py','--out',str(prepared),'--model',a.model,'--model-revision',a.model_revision]
        if a.profile=='smoke':args+=['--ppl-max-scored-tokens','8','--mmlu-limit-per-subject','1','--mmlu-subjects','abstract_algebra']
        run('prepare',args)
    for task in ['ppl','mmlu']:
        taskdir=out/task
        args=['benchmarks/evaluate_quality.py','--prepared',str(prepared),'--task',task,'--ppl-context',str(cfg['ppl_context']),
              '--ppl-stride',str(cfg['ppl_stride']),'--mmlu-shots','5','--n-split','16','--outdir',str(taskdir)]
        if a.resume and (taskdir/'metadata.json').exists():args+=['--resume']
        run(task,args)
    run('plots',['scripts/plot_quality.py','--ppl',str(out/'ppl/summary.json'),'--mmlu',str(out/'mmlu/summary.json'),
                 '--out',str(out/'quality.csv'),'--outdir',str(out/'figures'),*(['--overwrite'] if a.resume else [])])
    print(f'Quality complete: {out/"quality.csv"}',flush=True)


if __name__=='__main__':main()
