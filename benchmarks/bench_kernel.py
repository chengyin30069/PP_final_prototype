"""T4-only paired kernel sweep, reusable storage, independent raw trials."""
import argparse
import csv
import datetime
import json
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output, read_jsonl, sha256_file
from flashdecoding.progress import Progress

FIELDS = '''run_id,timestamp,git_commit,device_id,gpu_name,gpu_uuid,sm_count,compute_capability,driver_version,cuda_runtime,pytorch_version,torch_compile,compile_graph_breaks,measurement_mode,input_source,dataset_name,dataset_revision,dataset_subset,sample_id,sample_key,prompt_sha256,tokenizer_revision,truncation_policy,original_tokens,target_seq_len,observed_kv_tokens,layer_index,model_id,model_revision,algorithm,backend,backend_actual,batch,heads_q,heads_kv,head_dim,dtype,requested_n_split,effective_n_split,chunk_tokens_min,chunk_tokens_max,trial,run_order,warmup,repeats,total_latency_us,stage1_latency_us,stage2_latency_us,scratch_bytes,peak_allocated_bytes,max_abs_error,mean_abs_error,valid,status,skip_reason,nonfinite_count,kernel_version,balanced_cohort,cohort_rank,extension_sha256,sm_clock_mhz,memory_clock_mhz,power_draw_w,temperature_c,estimated_peak_bytes'''.split(',')


FIELDS+=['numerical_checks','measurement_eligible']


def parse_args():
    import yaml
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--preset', choices=['synthetic_quick', 'longbench_quick', 'longbench_full'], required=True)
    p.add_argument('--input-source', choices=['synthetic_test', 'longbench_qkv'], required=True)
    p.add_argument('--snapshot-index')
    p.add_argument('--out', required=True)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--skip-numerical-checks', action='store_true',help='timing only; correctness is not asserted')
    for arg in ['seq-lens', 'splits']:
        p.add_argument('--'+arg, type=int, nargs='+')
    for arg in ['batch', 'heads-q', 'heads-kv', 'head-dim', 'warmup', 'repeats', 'trials', 'seed']:
        p.add_argument('--'+arg, type=int)
    a = p.parse_args()
    defaults = dict(batch=1, heads_q=12, heads_kv=2, head_dim=128, snapshot_index=None)
    defaults.update(yaml.safe_load((Path(__file__).parent/'configs'/f'{a.preset}.yaml').read_text()))
    for key, value in vars(a).items():
        if value is not None:
            defaults[key] = value
    if defaults['measurement'] != 'cuda_event':
        p.error('Only separately labelled CUDA Event measurement is implemented')
    if min(defaults['seq_lens']+defaults['splits']) < 1 or min(defaults['repeats'],defaults['trials']) < 1 or defaults['warmup'] < 0:
        p.error('Lengths/splits/repeats/trials must be positive; warmup >= 0')
    if a.input_source == 'longbench_qkv' and not a.snapshot_index:
        p.error('--snapshot-index is required for longbench_qkv')
    if a.input_source == 'synthetic_test' and a.snapshot_index:
        p.error('Synthetic inputs cannot use a dataset snapshot index')
    defaults['splits'] = sorted(set(defaults['splits']))
    if 1 not in defaults['splits']:
        p.error('Include N=1 for paired baseline')
    return argparse.Namespace(**defaults)


def time_call(fn, repeats):
    import torch
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repeats):
        fn()
    end.record(); end.synchronize()
    return start.elapsed_time(end)*1000/repeats


def main():
    import torch
    from flashdecoding.api import Workspace
    from flashdecoding.build import KERNEL_VERSION, load_extension
    from flashdecoding.capture import tensor_hash
    from flashdecoding.env_check import environment, command
    from flashdecoding.reference import attention_reference, error_metrics
    a = parse_args()
    dest = check_output(a.out, a.overwrite)
    env_path = check_output(dest.with_suffix('.env.json'), a.overwrite)
    env = environment(a.device)
    if env.get('gpu_name') != 'Tesla T4':
        raise RuntimeError('T4-first benchmark requires one Tesla T4')
    torch.cuda.set_device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    run_id = dest.stem
    env.update(config=vars(a), timestamp=now, run_id=run_id,
               model_revisions=[], tokenizer_revisions=[], manifest_hashes=[],
               stage_timing='separate repeats of stage1 and stage2; sum need not equal total',
               allocator='all workspaces preallocated per snapshot outside timing',
               telemetry_sampling='before each trial, outside timed regions; shared by its split candidates')
    if a.snapshot_index:
        env['snapshot_index_sha256'] = sha256_file(a.snapshot_index)
        all_cases = read_jsonl(a.snapshot_index)
        env['model_revisions'] = sorted({r.get('model_revision','') for r in all_cases})
        env['tokenizer_revisions'] = sorted({r.get('tokenizer_revision','') for r in all_cases})
        env['manifest_hashes'] = sorted({r.get('manifest_sha256','') for r in all_cases})
        cases = [r for r in all_cases if r['target_seq_len'] in a.seq_lens]
        present = {r['target_seq_len'] for r in cases}
        cases += [dict(target_seq_len=s, status='skipped', skip_reason='no_snapshot_for_requested_length')
                  for s in a.seq_lens if s not in present]
    else:
        cases = [dict(target_seq_len=s, status='ok', sample_id=f'synthetic-seed{a.seed}',
                      sample_key=f'synthetic-seed{a.seed}', balanced_cohort=True, cohort_rank=0)
                 for s in a.seq_lens]
    progress=Progress(len(cases)*a.trials*len(a.splits),unit='trials',label='kernel')
    progress.set(detail='loading CUDA extension')
    env_path.write_text(json.dumps(env, indent=2))
    load_extension()
    rng = random.Random(a.seed)
    order = 0
    failures = 0
    driver = command(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader']).get('stdout','').splitlines()[0]
    base = {k:env.get(k, '') for k in ['git_commit','device_id','gpu_name','gpu_uuid','sm_count',
                                     'compute_capability','cuda_runtime','pytorch_version','extension_sha256']}
    base.update(run_id=run_id, timestamp=now, driver_version=driver, torch_compile=False,
                compile_graph_breaks='', measurement_mode='cuda_event', input_source=a.input_source,
                kernel_version=KERNEL_VERSION, backend='custom_cuda', backend_actual=KERNEL_VERSION,
                dtype='fp16', warmup=a.warmup, repeats=a.repeats,
                numerical_checks='disabled' if a.skip_numerical_checks else 'enabled',measurement_eligible=False)
    with dest.open('w', newline='') as f, torch.inference_mode():
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for case in cases:
            row_base = dict(base, dataset_name=case.get('dataset',''), dataset_subset=case.get('subset',''))
            for key in ['dataset_revision','sample_id','sample_key','prompt_sha256','tokenizer_revision',
                        'truncation_policy','original_tokens','target_seq_len','observed_kv_tokens',
                        'layer_index','model_id','model_revision','balanced_cohort','cohort_rank']:
                row_base[key] = case.get(key, '')
            row_base.update(batch=a.batch,heads_q=a.heads_q,heads_kv=a.heads_kv,head_dim=a.head_dim)
            s = int(case['target_seq_len'])
            progress.set(detail=f'S={s} subset={case.get("subset","synthetic")} sample={case.get("sample_id")} prepare/warmup')
            workspaces, metrics = {}, {}
            prep_error = None
            prep_status = 'failed'
            try:
                if case['status'] != 'ok':
                    prep_status = case['status']
                    raise ValueError(case.get('skip_reason','snapshot_not_ok'))
                # Conservative preflight: inputs, all candidate workspaces and
                # FP32 oracle/repeated-head temporaries; allocator fragmentation
                # and backend workspaces may still cause a recorded runtime OOM.
                input_bytes = 2*a.batch*a.head_dim*(a.heads_q+2*a.heads_kv*s)
                scratch_bytes = sum(4*a.batch*a.heads_q*min(n,s)*(a.head_dim+2)
                                    for n in a.splits if min(n,s)>1)
                output_bytes = 2*a.batch*a.heads_q*a.head_dim*len(a.splits)
                oracle_bytes = 0 if a.skip_numerical_checks else 8*a.batch*a.heads_q*s*(a.head_dim+1)+4*a.batch*a.heads_q*a.head_dim
                row_base['estimated_peak_bytes'] = input_bytes+scratch_bytes+output_bytes+oracle_bytes
                free_bytes, _ = torch.cuda.mem_get_info(a.device)
                if row_base['estimated_peak_bytes'] > free_bytes*.9:
                    prep_status = 'skipped'
                    raise MemoryError(f'conservative_memory_preflight: estimated {row_base["estimated_peak_bytes"]} bytes, free {free_bytes}')
                if a.input_source == 'synthetic_test':
                    gen = torch.Generator(device=a.device).manual_seed(a.seed+s)
                    q = torch.randn(a.batch,a.heads_q,1,a.head_dim,device=a.device,dtype=torch.float16,generator=gen)
                    k = torch.randn(a.batch,a.heads_kv,s,a.head_dim,device=a.device,dtype=torch.float16,generator=gen)
                    v = torch.randn(k.shape,device=a.device,dtype=torch.float16,generator=gen)
                    row_base['observed_kv_tokens'] = s
                else:
                    if not case.get('sample_id') or not case.get('model_revision') or not case.get('prompt_sha256'):
                        raise ValueError('Untraceable LongBench snapshot')
                    if sha256_file(case['snapshot_path']) != case['snapshot_sha256']:
                        raise ValueError('Snapshot file hash mismatch')
                    tensors = torch.load(case['snapshot_path'], map_location='cpu', weights_only=True)
                    for key in ('q','k','v'):
                        if tensor_hash(tensors[key]) != case['qkv_sha256'][key]:
                            raise ValueError(f'{key} activation hash mismatch')
                    q,k,v = (tensors[key].to(a.device) for key in ('q','k','v'))
                    if k.shape[-2] != s or case['observed_kv_tokens'] != s:
                        raise ValueError('Observed/manifest/snapshot S mismatch')
                    for key, actual in [('batch',q.shape[0]), ('heads_q',q.shape[1]), ('heads_kv',k.shape[1]), ('head_dim',q.shape[-1])]:
                        if actual != getattr(a,key):
                            raise ValueError(f'Snapshot {key}={actual} differs from configured {getattr(a,key)}; use explicit shape flags')
                row_base.update(batch=q.shape[0],heads_q=q.shape[1],heads_kv=k.shape[1],head_dim=q.shape[-1])
                expected = None if a.skip_numerical_checks else attention_reference(q,k,v)
                for n in a.splits:
                    try:
                        ws = Workspace(q,k,v,n)
                        m = dict(valid=False) if a.skip_numerical_checks else error_metrics(ws.run(),expected)
                        metrics[n] = m
                        if not a.skip_numerical_checks and not m['valid']:
                            raise ValueError(f'correctness gate failed: {m}')
                        workspaces[n], metrics[n] = ws, m
                    except Exception as exc:
                        metrics[n] = dict(metrics.get(n, {}),valid=False,status='skipped' if isinstance(exc,torch.cuda.OutOfMemoryError) else 'failed',
                                          skip_reason=f'{type(exc).__name__}: {exc}')
                # Warm up all valid candidates before randomized trials.
                for ws in workspaces.values():
                    for _ in range(a.warmup): ws.run()
                torch.cuda.synchronize(a.device)
            except Exception as exc:
                prep_error = f'{type(exc).__name__}: {exc}'
                if isinstance(exc,torch.cuda.OutOfMemoryError): prep_status = 'skipped'
            for trial in range(a.trials):
                telemetry = command(['nvidia-smi', '-i', 'GPU-'+env['gpu_uuid'].removeprefix('GPU-'),
                    '--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu', '--format=csv,noheader,nounits'])
                telemetry_values = telemetry.get('stdout', '').split(',')
                trial_telemetry = dict(zip(['sm_clock_mhz','memory_clock_mhz','power_draw_w','temperature_c'],
                                           [v.strip() for v in telemetry_values])) if telemetry.get('returncode') == 0 else {}
                candidates = list(a.splits); rng.shuffle(candidates)
                for n in candidates:
                    progress.set(detail=f'S={s} N={n} trial={trial+1}/{a.trials}')
                    effective = min(n,s)
                    row = dict(row_base, **trial_telemetry, requested_n_split=n, effective_n_split=effective,
                               chunk_tokens_min=s//effective,chunk_tokens_max=(s+effective-1)//effective,
                               algorithm='unsplit' if effective==1 else 'split_kv',trial=trial,run_order=order)
                    order += 1
                    if prep_error:
                        row.update(status=prep_status,skip_reason=prep_error,valid=False)
                    elif n not in workspaces:
                        row.update(metrics[n])
                    else:
                        ws = workspaces[n]
                        row.update(metrics[n], scratch_bytes=ws.scratch_bytes)
                        try:
                            torch.cuda.reset_peak_memory_stats(a.device)
                            row['total_latency_us'] = time_call(ws.run,a.repeats)
                            row['stage1_latency_us'] = time_call(ws.stage1,a.repeats)
                            row['stage2_latency_us'] = time_call(ws.stage2,a.repeats) if ws.n>1 else 0.0
                            row['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(a.device)
                            row['status'] = 'ok'
                            row['measurement_eligible'] = True
                        except Exception as exc:
                            row.update(status='failed',valid=False,skip_reason=f'{type(exc).__name__}: {exc}')
                    failures += row['status'] != 'ok'
                    writer.writerow(row); f.flush()
                    progress.advance(detail=f'S={s} N={n} trial={trial+1}/{a.trials} {row["status"]}')
            print(f'S={s} sample={case.get("sample_id")} completed', flush=True)
            workspaces.clear()
            # Drop references before moving to the next snapshot.
            ws = q = k = v = expected = None
            torch.cuda.empty_cache()
    progress.finish()
    env['gpu_telemetry_after'] = command(['nvidia-smi'])
    env['failed_or_skipped_rows'] = failures
    env_path.write_text(json.dumps(env, indent=2))
    print(f'{dest}: {order} raw rows; failed/skipped={failures}')
    if failures:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
