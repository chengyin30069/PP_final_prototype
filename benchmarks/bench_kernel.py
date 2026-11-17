"""LongBench v2 real-QKV split sweep, reusable storage, independent raw trials."""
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

from flashdecoding.measurement import FIELDS, MEASUREMENT_MODES, l2_flush_metadata, time_call


def parse_args():
    from flashdecoding.workload import LENGTHS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--snapshot-index', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--skip-numerical-checks', action='store_true')
    p.add_argument('--seq-lens', type=int, nargs='+', default=LENGTHS)
    p.add_argument('--splits', type=int, nargs='+', default=[1,2,4,8,16,32,64,128])
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--repeats', type=int, default=200)
    p.add_argument('--trials', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--flush-l2', action='store_true',
                   help='evict L2 before every timed call (cold-cache timing; rows get measurement_mode=cuda_event_l2flush)')
    a = p.parse_args()
    if not set(a.seq_lens)<=set(LENGTHS):p.error('Unsupported context length')
    if min(a.splits+[a.repeats,a.trials])<1 or a.warmup<0:p.error('Invalid counts')
    a.splits=sorted(set(a.splits))
    if 1 not in a.splits:p.error('Include N=1 for paired baseline')
    cases=read_jsonl(a.snapshot_index)
    shape=next((r['model_config'] for r in cases if r.get('status')=='ok'),None)
    if shape is None:p.error('No captured QKV snapshots')
    a.batch=1
    a.heads_q=shape['heads_q'];a.heads_kv=shape['heads_kv'];a.head_dim=shape['head_dim']
    return a


def main():
    import torch
    from flashdecoding.api import Workspace
    from flashdecoding.build import KERNEL_VERSION, load_extension
    from flashdecoding.capture import tensor_hash
    from flashdecoding.env_check import environment, command, TARGET_GPU
    from flashdecoding.reference import attention_reference, error_metrics
    a = parse_args()
    dest = check_output(a.out, a.overwrite)
    env_path = check_output(dest.with_suffix('.env.json'), a.overwrite)
    env = environment(a.device)
    if env.get('gpu_name') != TARGET_GPU:
        raise RuntimeError(f'Benchmark requires one {TARGET_GPU}')
    torch.cuda.set_device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    run_id = dest.stem
    env.update(config=vars(a), timestamp=now, run_id=run_id,
               model_revisions=[], tokenizer_revisions=[], manifest_hashes=[],
               stage_timing='separate repeats of stage1 and stage2; sum need not equal total',
               allocator='all workspaces preallocated per snapshot outside timing',
               telemetry_sampling='before each trial, outside timed regions; shared by its split candidates',
               l2_flush=dict(enabled=True, **l2_flush_metadata()) if a.flush_l2 else dict(enabled=False))
    env['snapshot_index_sha256'] = sha256_file(a.snapshot_index)
    all_cases = read_jsonl(a.snapshot_index)
    env['model_revisions'] = sorted({r.get('model_revision','') for r in all_cases})
    env['tokenizer_revisions'] = sorted({r.get('tokenizer_revision','') for r in all_cases})
    cases = [r for r in all_cases if r['target_seq_len'] in a.seq_lens]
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
                compile_graph_breaks='', measurement_mode=MEASUREMENT_MODES[a.flush_l2], input_source='longbench_qkv',
                kernel_version=KERNEL_VERSION, backend='custom_cuda', backend_actual=KERNEL_VERSION,
                dtype='fp16', warmup=a.warmup, repeats=a.repeats,
                numerical_checks='disabled' if a.skip_numerical_checks else 'enabled',measurement_eligible=False)
    with dest.open('w', newline='') as f, torch.inference_mode():
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for case in cases:
            row_base = dict(base, dataset_name=case.get('dataset',''))
            for key in ['dataset_revision','sample_id','sample_key','prompt_sha256','tokenizer_revision',
                        'truncation_policy','original_tokens','target_seq_len','observed_kv_tokens',
                        'layer_index','model_id','model_revision','article_rank']:
                row_base[key] = case.get(key, '')
            row_base.update(batch=a.batch,heads_q=a.heads_q,heads_kv=a.heads_kv,head_dim=a.head_dim)
            s = int(case['target_seq_len'])
            progress.set(detail=f'S={s} sample={case.get("sample_id")} prepare/warmup')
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
                        raise ValueError(f'Snapshot {key}={actual} differs from configured {getattr(a,key)}')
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
                            row['total_latency_us'] = time_call(ws.run,a.repeats,a.flush_l2)
                            row['stage1_latency_us'] = time_call(ws.stage1,a.repeats,a.flush_l2)
                            row['stage2_latency_us'] = time_call(ws.stage2,a.repeats,a.flush_l2) if ws.n>1 else 0.0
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
