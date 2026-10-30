"""Run orchestration with simulated GPU workers; verify commands, outputs and resume."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
from scripts import run_pipeline
from flashdecoding.workload import MODELS, LENGTHS


@pytest.mark.parametrize('model',list(MODELS))
@pytest.mark.parametrize('quality',[False,True])
def test_model_pipeline_has_only_requested_stages_and_two_figure_directories(tmp_path,monkeypatch,model,quality):
    out=tmp_path/'run'
    commands=[]
    monkeypatch.setattr(run_pipeline.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=0,stdout='GPU-test, Tesla T4, driver',stderr=''))

    class Worker:
        def __init__(self,command,**kwargs):
            self.returncode=0
            commands.append(command)
            def arg(flag,default=None):return command[command.index(flag)+1] if flag in command else default
            def values(flag):
                index=command.index(flag)+1
                end=next((i for i in range(index,len(command)) if command[i].startswith('--')),len(command))
                return command[index:end]
            script=next((v for v in command if v.endswith('.py')),'')
            destination=arg('--out') or arg('--out-index')
            if script.endswith('prepare_longbench.py'):
                rows=[dict(status='ok',sample_id='article',sample_key='article',article_rank=0,target_seq_len=s) for s in map(int,values('--seq-lens'))]
                Path(destination).write_text(''.join(json.dumps(row)+'\n' for row in rows))
                Path(destination).with_suffix('.selection.json').write_text('{}')
            elif script.endswith('capture_longbench_qkv.py'):
                Path(destination).write_text(Path(arg('--manifest')).read_text())
                Path(destination).with_suffix('.env.json').write_text('{}')
            elif '/bench_' in script:
                if script.endswith('bench_llm.py'):
                    methods=values('--variants');key='variant';lengths=list(map(int,values('--seq-lens'))) if '--seq-lens' in command else LENGTHS
                elif script.endswith('bench_kernel.py'):
                    methods=values('--splits');key='algorithm';lengths=LENGTHS
                else:
                    methods=['custom_unsplit','custom_split','eager_fp16','sdpa_math','sdpa_efficient','flashattention2'];key='algorithm';lengths=LENGTHS
                with Path(destination).open('w') as stream:
                    writer=csv.DictWriter(stream,fieldnames=['status',key,'target_seq_len','sample_id','skip_reason'])
                    writer.writeheader()
                    for length in lengths:
                        for method in methods:
                            writer.writerow(dict(status='unavailable' if method=='flashattention2' else 'ok',target_seq_len=length,sample_id='article',**{key:method}))
                Path(destination).with_suffix('.env.json').write_text('{}')
            elif script.endswith('summarize_methods.py'):
                path=Path(destination);path.write_text('summary')
                for suffix,extension in [('samples','.csv'),('cohorts','.json'),('interactions','.csv'),('interactions_samples','.csv'),('interactions_trials','.csv')]:
                    path.with_name(path.stem+'_'+suffix+extension).write_text('{}')
            elif 'plot_' in script:
                directory=Path(arg('--outdir'));directory.mkdir(parents=True,exist_ok=True)
                (directory/(Path(script).stem+'.png')).write_bytes(b'simulated image')
            elif script.endswith('prepare_quality.py'):
                Path(destination).write_text('{}')
            elif script.endswith('evaluate_quality.py'):
                directory=Path(arg('--outdir'));directory.mkdir(parents=True)
                (directory/'summary.json').write_text('{}')
        def wait(self,**kwargs):return 0
        def poll(self):return 0

    monkeypatch.setattr(run_pipeline.subprocess,'Popen',Worker)
    args=['run_pipeline.py','--model',model,'--profile','smoke','--outdir',str(out),'--skip-tests','--no-progress','--python-executable',sys.executable]
    if quality:args.append('--with-quality')
    monkeypatch.setattr(sys,'argv',args)
    run_pipeline.main()
    receipt=json.loads((out/'run.json').read_text())
    assert receipt['pipeline_completed'] and receipt['failed_stages']==[]
    assert receipt['config']['arguments']['model']==MODELS[model][0]
    assert receipt['config']['settings']['lengths']==LENGTHS
    assert set(p.name for p in (out/'figures').iterdir())=={'backend','llm'}
    stages=receipt['stages']
    assert {'split','backends','llm'}<=set(stages)
    assert ('quality_ppl' in stages)==quality
    assert ('quality_mmlu' in stages)==quality
    assert ('prepare_quality' in stages)==quality
    capture=stages['capture']['command']
    assert ('--allow-position-extension' in capture)==(model=='qwen25')
    commands.clear()
    monkeypatch.setattr(sys,'argv',args+['--resume'])
    run_pipeline.main()
    assert commands==[]


def test_only_three_model_shell_entrypoints():
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    assert {p.name for p in scripts.glob('*.sh')}=={'run_qwen25_1p5b.sh','run_qwen35_2b.sh','run_llama32_1b.sh'}
