"""Run orchestration with simulated GPU workers; verify commands, outputs and resume."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
from scripts import run_pipeline
from flashdecoding.workload import MODELS, LENGTHS


def fake_nvidia_smi(name):
    return lambda *a,**kw:SimpleNamespace(returncode=0,stdout=f'GPU-test, {name}, driver',stderr='')


@pytest.mark.parametrize('model',list(MODELS))
@pytest.mark.parametrize('quality',[False,True])
@pytest.mark.parametrize('flush_l2',[False,True])
def test_model_pipeline_has_only_requested_stages_and_two_figure_directories(tmp_path,monkeypatch,model,quality,flush_l2):
    out=tmp_path/'run'
    commands=[]
    # Pin the default target so the test passes whatever FLASHDECODING_GPU the shell exports.
    monkeypatch.delenv('FLASHDECODING_GPU',raising=False)
    monkeypatch.setattr(run_pipeline.subprocess,'run',fake_nvidia_smi('Tesla T4'))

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
    if flush_l2:args.append('--flush-l2')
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
    # L2 flushing applies to the kernel micro-benchmarks only, never to end-to-end LLM timing.
    assert ('--flush-l2' in stages['split']['command'])==flush_l2
    assert ('--flush-l2' in stages['backends']['command'])==flush_l2
    assert '--flush-l2' not in stages['llm']['command']
    commands.clear()
    monkeypatch.setattr(sys,'argv',args+['--resume'])
    run_pipeline.main()
    assert commands==[]


@pytest.mark.parametrize('target,probed,accepted',[
    (None,'Tesla T4',True),
    (None,'NVIDIA GeForce RTX 5070 Ti',False),
    ('NVIDIA GeForce RTX 5070 Ti','NVIDIA GeForce RTX 5070 Ti',True),
    ('NVIDIA GeForce RTX 5070 Ti','Tesla T4',False)])
def test_gpu_gate_follows_flashdecoding_gpu(tmp_path,monkeypatch,capsys,target,probed,accepted):
    if target is None:monkeypatch.delenv('FLASHDECODING_GPU',raising=False)
    else:monkeypatch.setenv('FLASHDECODING_GPU',target)
    monkeypatch.setattr(run_pipeline.subprocess,'run',fake_nvidia_smi(probed))
    class Worker:
        def __init__(self,command,**kwargs):raise RuntimeError('stop after the GPU gate')
    monkeypatch.setattr(run_pipeline.subprocess,'Popen',Worker)
    out=tmp_path/'run'
    monkeypatch.setattr(sys,'argv',['run_pipeline.py','--model','qwen25','--profile','smoke','--outdir',str(out),
                                    '--skip-tests','--no-progress','--python-executable',sys.executable])
    try:run_pipeline.main()
    except (Exception,SystemExit):pass
    assert ('Selected physical GPU must be' in capsys.readouterr().err)==(not accepted)
    assert out.exists()==accepted


def test_only_three_model_shell_entrypoints():
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    assert {p.name for p in scripts.glob('*.sh')}=={'run_qwen25_1p5b.sh','run_qwen35_2b.sh','run_llama32_1b.sh'}
