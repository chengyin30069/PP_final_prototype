"""Same-snapshot T4 eager/forced-SDPA/custom kernel-only baselines."""
import argparse
import json
import random
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import read_jsonl,sha256_file
from flashdecoding.progress import Progress


def main():
    import torch
    from flashdecoding.backends import METHODS,make_method,verify_backend
    from flashdecoding.experiments import Experiment,load_snapshot,failure_status
    from flashdecoding.reference import attention_reference,error_metrics
    from flashdecoding.measurement import MEASUREMENT_MODES,l2_flush_metadata,time_call
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot-index',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    p.add_argument('--n-split',type=int,default=16)
    p.add_argument('--seq-lens',nargs='+',type=int)
    p.add_argument('--warmup',type=int,default=50)
    p.add_argument('--repeats',type=int,default=200)
    p.add_argument('--trials',type=int,default=5)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',required=True)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--skip-numerical-checks',action='store_true',help='timing only; correctness is not asserted')
    p.add_argument('--flush-l2',action='store_true',help='evict L2 before every timed call (rows get measurement_mode=cuda_event_l2flush)')
    a=p.parse_args()
    if min(a.n_split,a.repeats,a.trials)<1 or a.warmup<0:p.error('Invalid counts')
    exp=Experiment(a.out,a.device,vars(a),a.overwrite)
    exp.env.update(snapshot_index_sha256=sha256_file(a.snapshot_index),backend_proofs={},
                   allocation_contract='custom output/scratch reused; eager/SDPA public APIs allocate output; GQA repeats included',
                   l2_flush=dict(enabled=True,**l2_flush_metadata()) if a.flush_l2 else dict(enabled=False))
    exp.save_env()
    rng=random.Random(a.seed)
    cases=read_jsonl(a.snapshot_index)
    if a.seq_lens:cases=[r for r in cases if r['target_seq_len'] in a.seq_lens]
    progress=Progress(len(cases)*len(a.methods)*a.trials,unit='trials',label='backends')
    try:
        with torch.inference_mode():
            for case in cases:
                progress.set(detail=f'S={case["target_seq_len"]} prepare/warmup')
                base=exp.base(case,'longbench_qkv')
                base.update(warmup=a.warmup,repeats=a.repeats,torch_compile=False,compile_graph_breaks=0,measurement_mode=MEASUREMENT_MODES[a.flush_l2],
                            numerical_checks='disabled' if a.skip_numerical_checks else 'enabled',measurement_eligible=False)
                prepared={}
                try:
                    if case['status']!='ok':raise ValueError(case.get('skip_reason','snapshot_not_ok'))
                    # Preflight conservative oracle/repeated-head budget before GPU copies.
                    shape=case['model_config'];s=case['target_seq_len']
                    estimate=(4 if a.skip_numerical_checks else 12)*shape['heads_q']*s*shape['head_dim']+4*shape['heads_kv']*s*shape['head_dim']
                    base['estimated_peak_bytes']=estimate
                    if estimate>torch.cuda.mem_get_info(a.device)[0]*.9:raise MemoryError('backend_memory_preflight')
                    q,k,v=load_snapshot(case,a.device)
                    base.update(batch=q.shape[0],heads_q=q.shape[1],heads_kv=k.shape[1],head_dim=q.shape[-1])
                    ref=None if a.skip_numerical_checks else attention_reference(q,k,v)
                    for method in a.methods:
                        info={}
                        try:
                            progress.set(detail=f'S={case["target_seq_len"]} method={method} prepare/profile/warmup')
                            fn,ws=make_method(method,q,k,v,a.n_split)
                            info.update(dict(valid=False) if a.skip_numerical_checks else error_metrics(fn(),ref))
                            if not a.skip_numerical_checks and not info['valid']:raise ValueError('Numerical gate failed')
                            proof=verify_backend(fn,method)
                            exp.env['backend_proofs'][method]=proof
                            for _ in range(a.warmup):fn()
                            torch.cuda.synchronize()
                            prepared[method]=(fn,ws,dict(info,backend_proof=json.dumps(proof)))
                        except Exception as exc:
                            prepared[method]=(None,None,dict(info,status=failure_status(exc),valid=False,skip_reason=f'{type(exc).__name__}: {exc}'))
                except Exception as exc:
                    prepared={m:(None,None,dict(status=case['status'] if case['status']!='ok' else failure_status(exc),
                                 valid=False,skip_reason=f'{type(exc).__name__}: {exc}')) for m in a.methods}
                for trial in range(a.trials):
                    methods=list(a.methods);rng.shuffle(methods);telemetry=exp.telemetry()
                    for method in methods:
                        progress.set(detail=f'S={case["target_seq_len"]} method={method} trial={trial+1}/{a.trials}')
                        fn,ws,info=prepared[method]
                        row=dict(base,**telemetry,**info,algorithm=method,backend=method,backend_actual=method if fn else '',
                                 requested_n_split=a.n_split if method=='custom_split' else 1,
                                 effective_n_split=min(a.n_split,case['target_seq_len']) if method=='custom_split' else 1,trial=trial)
                        if fn:
                            try:
                                torch.cuda.reset_peak_memory_stats(a.device)
                                row.update(total_latency_us=time_call(fn,a.repeats,a.flush_l2),status='ok',measurement_eligible=True,
                                           scratch_bytes=ws.scratch_bytes if ws else '',
                                           peak_allocated_bytes=torch.cuda.max_memory_allocated(a.device))
                                if ws:
                                    row.update(stage1_latency_us=time_call(ws.stage1,a.repeats,a.flush_l2),
                                               stage2_latency_us=time_call(ws.stage2,a.repeats,a.flush_l2) if ws.n>1 else 0.)
                            except Exception as exc:row.update(status=failure_status(exc),valid=False,skip_reason=str(exc))
                        exp.write(row)
                        progress.advance(detail=f'S={case["target_seq_len"]} {method} {row["status"]}')
                print(f'backends S={case["target_seq_len"]} sample={case.get("sample_id")}',flush=True)
                prepared.clear();fn=ws=q=k=v=ref=None
                torch.cuda.empty_cache()
    finally:exp.close()
    progress.finish()
    if any(r['status']=='failed' for r in exp.rows):raise SystemExit(1)

if __name__=='__main__':main()
