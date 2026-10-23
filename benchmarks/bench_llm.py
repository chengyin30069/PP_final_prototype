"""Paired teacher-forced Qwen decode and E2E experiment on one T4."""
import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import read_jsonl,sha256_file,token_hash
from flashdecoding.progress import Progress

ALIASES={'A':'A','B':'B','C':'C','D':'D','H0':'A','H1':'B','H2':'C','H3':'D'}


def main():
    import torch
    from flashdecoding.models import load_model,full_attention_layers,head_dim
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from transformers import AutoModelForCausalLM
    from huggingface_hub import HfApi
    from flashdecoding.llm import DecodeRunner,reference_sequence,generation,agreement,generation_position_policy,prefill
    from flashdecoding.capture import validate_manifest_row
    from flashdecoding.experiments import Experiment,failure_status
    from flashdecoding.ops import call_count
    from flashdecoding.backends import verify_backend
    from torch._dynamo.utils import counters
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--model-revision',default='989aa7980e4cf806f80c7fef2b1adb7bc71aa306')
    p.add_argument('--variants',nargs='+',choices=ALIASES,default=list(ALIASES))
    p.add_argument('--seq-lens',nargs='+',type=int)
    p.add_argument('--samples-per-subset',type=int)
    p.add_argument('--generated-tokens',type=int,default=128)
    p.add_argument('--warmup',type=int,default=2,help='full untimed generations per variant')
    p.add_argument('--repeats',type=int,default=1,help='complete generations per raw trial')
    p.add_argument('--trials',type=int,default=5)
    p.add_argument('--model-nrmse-tol',type=float,default=.005)
    p.add_argument('--model-cosine-min',type=float,default=.9999)
    p.add_argument('--n-split',type=int,default=16)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',required=True)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--skip-numerical-checks',action='store_true',help='timing only, with no hidden/logits comparison or gate')
    p.add_argument('--allow-position-extension',action='store_true',help='allow explicitly labelled native default RoPE extrapolation for timing; no RoPE/config changes')
    a=p.parse_args()
    if min(a.generated_tokens,a.warmup,a.repeats,a.trials,a.n_split)<1:p.error('Counts must be positive')
    if a.model_nrmse_tol<=0 or not -1<=a.model_cosine_min<=1:p.error('Invalid model sanity thresholds')
    if a.samples_per_subset is not None and a.samples_per_subset<1:p.error('--samples-per-subset must be positive')
    variants=list(dict.fromkeys(ALIASES[v] for v in a.variants))
    exp=Experiment(a.out,a.device,vars(a),a.overwrite)
    sha=HfApi().repo_info(a.model,revision=a.model_revision).sha
    torch._dynamo.reset();counters.clear()
    # Regional function specializations are tracked rather than silently hitting
    # Dynamo's default small cache limit and reverting to eager.
    torch._dynamo.config.cache_size_limit=64
    exp.env.update(model_id=a.model,model_revision=sha,manifest_sha256=sha256_file(a.manifest),
                   variants={v:[key for key,value in ALIASES.items() if value==v] for v in variants},
                   compile_scope='decode_decoder_layer_and_final_norm_lm_head; prefill/embeddings/rotary eager',
                   compile_emulate_precision_casts=True,compile_fullgraph_per_region=True,compile_dynamic=True,compile_cuda_graphs=False,
                   generation_policy='reference_greedy_teacher_forced_fixed_steps_no_eos',
                   numerical_checks='disabled' if a.skip_numerical_checks else 'enabled',
                   retain_hidden_logits=not a.skip_numerical_checks,
                   timing_boundary='pretokenized S-1 prefill + G decode steps including LM head/argmax/layout/cache; excludes tokenization, H2D and final CPU copies',
                   cold_start_definition='wall time of first full generation when new region graphs compile, including normal inference and CPU result copies; zero if no new compilation; backend compile time separate',
                   backend_proofs={},compile_reports={},reference_sequences={})
    progress=Progress(0,unit='planned generations',label='llm')
    progress.set(detail='resolving/loading model')
    model=None;load_error=None
    try:
        model=load_model(a.model,sha,a.device)
    except Exception as exc:load_error=f'{type(exc).__name__}: {exc}'
    if model is not None:
        exp.env['attention_scope']=dict(full_attention_layer_indices=full_attention_layers(model.config),custom_replaces='full_attention_only',linear_attention_layers_preserved=model.config.num_hidden_layers-len(full_attention_layers(model.config)))
        if model.config.model_type=='qwen3_5_text':torch._dynamo.config.cache_size_limit=256
    runners={v:DecodeRunner(model,v in ('B','D'),v in ('C','D'),a.n_split) for v in variants} if model else {}
    rng=random.Random(a.seed)
    cases=read_jsonl(a.manifest)
    if a.seq_lens:cases=[r for r in cases if r['target_seq_len'] in a.seq_lens]
    if a.samples_per_subset:
        cases=[r for r in cases if r.get('cohort_rank',0)<a.samples_per_subset]
    case_work=1+len(variants)*(a.warmup+1+a.trials*a.repeats)
    progress.total=len(cases)*case_work
    try:
        with torch.inference_mode(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            for case_index,case in enumerate(cases):
                case_base=case_index*case_work
                label=f'S={case["target_seq_len"]} subset={case.get("subset")} sample={str(case.get("sample_id"))[:10]}'
                progress.set(case_base,detail=label+' preflight')
                base=exp.base(case,'long32k_e2e' if case.get('dataset','').startswith('LongBench-v2-long') else 'longbench_e2e')
                base.update(model_id=a.model,model_revision=sha,model_nrmse_tol='' if a.skip_numerical_checks else a.model_nrmse_tol,
                            model_cosine_min='' if a.skip_numerical_checks else a.model_cosine_min,prefill_backend='sdpa_efficient',batch=1,
                            numerical_checks='disabled' if a.skip_numerical_checks else 'enabled',measurement_eligible=False,
                            generated_tokens=a.generated_tokens,prompt_tokens=case['target_seq_len'],
                            n_split=a.n_split,warmup=a.warmup,repeats=a.repeats,
                            warmup_generations=a.warmup,steady_repeats=a.repeats,
                            compile_scope=exp.env['compile_scope'],generation_policy=exp.env['generation_policy'])
                ready={}
                try:
                    if load_error:raise RuntimeError(load_error)
                    validate_manifest_row(case)
                    if case['tokenizer_id']!=a.model:raise ValueError('Manifest tokenizer/model mismatch')
                    c=model.config;last=case['target_seq_len']+a.generated_tokens-1
                    base.update(generation_position_policy(c,case['target_seq_len'],a.generated_tokens,a.allow_position_extension))
                    estimate=4*len(full_attention_layers(c))*c.num_key_value_heads*last*(head_dim(c))
                    estimate+=32*case['target_seq_len']*c.hidden_size+4*case['target_seq_len']*c.intermediate_size
                    estimate+=8*a.generated_tokens*(c.vocab_size+c.hidden_size)
                    base.update(estimated_additional_bytes=estimate,heads_q=c.num_attention_heads,heads_kv=c.num_key_value_heads,
                                head_dim=head_dim(c),prefill_backend='sdpa_efficient')
                    if estimate>torch.cuda.mem_get_info(a.device)[0]*.9:raise MemoryError('llm_memory_preflight')
                    ids=torch.tensor([case['token_ids']],device=a.device)
                    print(f'reference S={case["target_seq_len"]} sample={case["sample_id"]}',flush=True)
                    inputs,rh,rl,rp=reference_sequence(model,ids,a.generated_tokens,
                        collect_outputs=not a.skip_numerical_checks,
                        progress_callback=lambda done,total:progress.set(case_base+done/total,detail=f'reference tokens {done}/{total} | '+label))
                    expected=(rh,rl,rp)
                    input_ids=inputs[0].cpu().tolist()
                    base['reference_tokens_sha256']=token_hash(input_ids)
                    key=f'{case["sample_key"]}:{case["target_seq_len"]}'
                    exp.env['reference_sequences'][key]=dict(decode_input_ids=input_ids,greedy_output_ids=rp[0].tolist(),
                                                            sha256=base['reference_tokens_sha256'])
                    for variant_index,variant in enumerate(variants):
                        runner=runners[variant];info={}
                        print(f'warmup {variant} S={case["target_seq_len"]}',flush=True)
                        try:
                            warm_base=case_base+1+variant_index*(a.warmup+1)
                            progress.set(warm_base,detail=f'{variant} warmup 1/{a.warmup} (may compile) | '+label)
                            graphs_before=len(runner.tracker.graphs)
                            started=time.perf_counter()
                            result,_=generation(model,runner,ids,inputs,collect_outputs=not a.skip_numerical_checks)
                            cold=(time.perf_counter()-started)*1000
                            progress.set(warm_base+1,detail=f'{variant} warmup complete | '+label)
                            info.update(dict(valid=False) if a.skip_numerical_checks else agreement(result,expected,a.model_nrmse_tol,a.model_cosine_min))
                            if not a.skip_numerical_checks and not info['valid']:raise ValueError(f'Logits/hidden correctness gate failed: {info}')
                            for warm_index in range(1,a.warmup):
                                progress.set(detail=f'{variant} warmup {warm_index+1}/{a.warmup} | '+label)
                                generation(model,runner,ids,inputs,collect_outputs=not a.skip_numerical_checks)
                                progress.set(warm_base+warm_index+1)
                            # Profile the exact one-token decode path at the real S.
                            # Prefill is outside profiling: collecting every long
                            # DeltaNet prefill operation can consume minutes and GB
                            # of CPU trace memory without proving decode dispatch.
                            progress.set(detail=f'{variant} backend proof | '+label)
                            proof_cache,_,_=prefill(model,ids[:,:-1])
                            before=call_count()
                            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                                proof_hidden,proof_logits=runner.step(ids[:,-1:],proof_cache,
                                    torch.tensor([[case['target_seq_len']-1]],device=ids.device))
                                torch.cuda.synchronize()
                            proof=sorted({event.key for event in prof.key_averages()})
                            calls=call_count()-before
                            del proof_cache,proof_hidden,proof_logits
                            if variant in ('B','D'):
                                if calls!=len(full_attention_layers(c)) or not any('attention_kernel' in k or 'attention_runtime_kernel' in k for k in proof):
                                    raise RuntimeError('Custom CUDA path was not actually executed in every layer')
                            elif not any('_scaled_dot_product_efficient_attention' in k or '_efficient_attention_forward' in k for k in proof):
                                raise RuntimeError('Locked SDPA efficient backend not observed')
                            report=runner.tracker.report()
                            if runner.compiled and (report['compile_graph_count']==0 or report['compile_graph_breaks']):
                                raise RuntimeError('Compilation not active or graph break observed')
                            if variant=='D' and report['compile_custom_op_nodes']==0:
                                raise RuntimeError('Compiled graph contains no custom op')
                            info.update(compile_cold_start_ms=cold if runner.compiled and len(runner.tracker.graphs)>graphs_before else 0.,
                                        first_generation_wall_ms=cold,
                                        custom_op_calls_proof=calls,backend_proof=json.dumps(proof))
                            exp.env['backend_proofs'][variant]=proof
                            ready[variant]=dict(info,measurement_eligible=True)
                        except Exception as exc:
                            ready[variant]=dict(info,valid=False,status='failed' if isinstance(exc,ValueError) else 'unavailable' if runner.compiled else failure_status(exc),
                                                skip_reason=f'{type(exc).__name__}: {exc}')
                except Exception as exc:
                    ready={v:dict(valid=False,status=case['status'] if case['status']!='ok' else failure_status(exc),
                                  skip_reason=f'{type(exc).__name__}: {exc}') for v in variants}
                prepared_work=case_base+1+len(variants)*(a.warmup+1)
                progress.set(prepared_work,detail=label+' timed trials')
                row_index=0
                for trial in range(a.trials):
                    order=list(variants);rng.shuffle(order);telemetry=exp.telemetry()
                    for variant in order:
                        progress.set(detail=f'{variant} trial {trial+1}/{a.trials} | '+label)
                        runner=runners.get(variant)
                        row=dict(base,**telemetry,**ready[variant],variant=variant,
                                 aliases='|'.join(k for k,v in ALIASES.items() if v==variant),
                                 measurement_id=f'{exp.path.stem}:{case.get("sample_key")}:{case["target_seq_len"]}:{variant}:{trial}',
                                 trial=trial,torch_compile=variant in ('C','D'),algorithm='custom_split' if variant in ('B','D') else 'sdpa_efficient',
                                 backend='custom_cuda' if variant in ('B','D') else 'sdpa_efficient',
                                 backend_actual='custom_split' if variant in ('B','D') else 'sdpa_efficient',
                                 decode_backend='custom_split' if variant in ('B','D') else 'sdpa_efficient')
                        if row.get('measurement_eligible'):
                            try:
                                metrics=[];previous=len(runner.tracker.graphs)
                                torch.cuda.reset_peak_memory_stats(a.device)
                                for repeat_index in range(a.repeats):
                                    result,timing=generation(model,runner,ids,inputs,collect_outputs=not a.skip_numerical_checks)
                                    gate=dict(valid=False) if a.skip_numerical_checks else agreement(result,expected,a.model_nrmse_tol,a.model_cosine_min)
                                    if not a.skip_numerical_checks and not gate['valid']:raise ValueError(f'Trial numerical gate failed: {gate}')
                                    metrics.append(timing)
                                    progress.set(prepared_work+row_index*a.repeats+repeat_index+1,detail=f'{variant} trial {trial+1}/{a.trials} | '+label)
                                row.update({k:sum(m[k] for m in metrics)/len(metrics) for k in metrics[0]})
                                row.update(gate,observed_kv_tokens=metrics[0]['kv_tokens_start'],
                                           kv_tokens_start=metrics[0]['kv_tokens_start'],kv_tokens_end=metrics[0]['kv_tokens_end'],
                                           peak_allocated_bytes=torch.cuda.max_memory_allocated(a.device),
                                           trial_recompiles=len(runner.tracker.graphs)-previous,status='ok')
                                if row['trial_recompiles']:
                                    row.update(status='unavailable',skip_reason='recompiled_during_steady_state')
                            except Exception as exc:row.update(status=failure_status(exc),valid=False,skip_reason=f'{type(exc).__name__}: {exc}')
                        if runner:
                            report=runner.tracker.report()
                            row.update({k:report[k] for k in ['compile_graph_count','compile_graph_breaks','compile_backend_ms','compile_custom_op_nodes']})
                            row['compile_recompiles']=max(0,report['compile_graph_count']-2)
                        exp.write(row)
                        row_index+=1
                        progress.set(prepared_work+row_index*a.repeats,detail=f'{variant} {row["status"]} trial {trial+1}/{a.trials} | '+label)
                for v,r in runners.items():exp.env['compile_reports'][v]=r.tracker.report()
                exp.save_env()
                print(f'completed LLM S={case["target_seq_len"]}',flush=True)
                ids=inputs=expected=result=rh=rl=rp=None
                gc.collect();torch.cuda.empty_cache()
    finally:exp.close()
    progress.finish()
    if any(r['status']=='failed' for r in exp.rows):raise SystemExit(1)

if __name__=='__main__':main()
