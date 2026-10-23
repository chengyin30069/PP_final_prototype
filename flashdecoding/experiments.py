"""Shared experiment provenance, snapshot validation and CSV lifecycle."""
import csv
import datetime
import json
from pathlib import Path
import torch
from .build import KERNEL_VERSION,load_extension
from .capture import tensor_hash
from .env_check import environment,command
from .io import check_output,sha256_file
from benchmarks.bench_kernel import FIELDS

EXTRA=['compile_graph_count','compile_recompiles','compile_custom_op_nodes','compile_cold_start_ms',
       'first_generation_wall_ms','compile_backend_ms','compile_scope','custom_op_calls_proof','backend_proof',
       'variant','aliases','measurement_id','prefill_backend','decode_backend','prompt_tokens',
       'generated_tokens','kv_tokens_start','kv_tokens_end','generation_policy','reference_tokens_sha256',
       'prefill_latency_ms','decode_latency_ms','decode_ms_per_token','tokens_per_second','ttft_ms',
       'e2e_latency_ms','e2e_wall_ms','logits_max_abs_error','logits_mean_abs_error',
       'hidden_max_abs_error','hidden_mean_abs_error','argmax_agreement',
       'hidden_relative_l2_max','logits_relative_l2_max','hidden_cosine_min','logits_cosine_min','model_nrmse_tol','model_cosine_min','warmup_generations','steady_repeats','trial_recompiles','n_split','estimated_additional_bytes',
       'model_gate_failed_metrics','model_gate_reduction_dtype',
       'native_position_limit','requested_kv_tokens_end','position_extension_tokens','position_limit_policy']


def load_snapshot(row,device):
    for key in ['sample_id','sample_key','prompt_sha256','dataset_revision','model_revision','tokenizer_revision']:
        if not row.get(key): raise ValueError(f'Untraceable snapshot: missing {key}')
    if row['status']!='ok': raise ValueError(row.get('skip_reason','snapshot_not_ok'))
    if sha256_file(row['snapshot_path'])!=row['snapshot_sha256']:
        raise ValueError('Snapshot file hash mismatch')
    tensors=torch.load(row['snapshot_path'],map_location='cpu',weights_only=True)
    for name in ('q','k','v'):
        if tensor_hash(tensors[name])!=row['qkv_sha256'][name]:
            raise ValueError(f'{name} hash mismatch')
    if tensors['k'].shape[-2]!=row['target_seq_len'] or row['observed_kv_tokens']!=row['target_seq_len']:
        raise ValueError('Observed/target S mismatch')
    return tuple(tensors[name].to(device) for name in ('q','k','v'))


def failure_status(exc):
    if isinstance(exc,(MemoryError,torch.cuda.OutOfMemoryError)): return 'skipped'
    if isinstance(exc,NotImplementedError): return 'unavailable'
    return 'failed'


class Experiment:
    def __init__(self,out,device,config,overwrite=False):
        self.path=check_output(out,overwrite)
        self.env_path=check_output(self.path.with_suffix('.env.json'),overwrite)
        self.env=environment(device)
        if self.env.get('gpu_name')!='Tesla T4': raise RuntimeError('Requires one Tesla T4')
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32=False
        load_extension()
        self.env.update(config=config,timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        source_hashes={str(p.relative_to(Path(__file__).parents[1])):sha256_file(p)
                                       for directory in ['flashdecoding','benchmarks','scripts']
                                       for p in (Path(__file__).parents[1]/directory).glob('*.py')})
        self.env['driver_version']=command(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader']).get('stdout','').splitlines()[0]
        self.device=device
        self.file=self.path.open('w',newline='')
        self.writer=csv.DictWriter(self.file,fieldnames=list(dict.fromkeys(FIELDS+EXTRA)),extrasaction='raise')
        self.writer.writeheader()
        self.order=0
        self.rows=[]
        self.save_env()

    def save_env(self):
        self.env_path.write_text(json.dumps(self.env,indent=2,default=str)+'\n')

    def base(self,case,source):
        row={key:self.env.get(key,'') for key in ['timestamp','git_commit','device_id','gpu_name','gpu_uuid',
             'sm_count','compute_capability','driver_version','cuda_runtime','pytorch_version','extension_sha256']}
        row.update(run_id=self.path.stem,measurement_mode='cuda_event',input_source=source,
                   kernel_version=KERNEL_VERSION,dtype='fp16',dataset_name=case.get('dataset',''),dataset_subset=case.get('subset',''))
        for key in ['dataset_revision','sample_id','sample_key','prompt_sha256','tokenizer_revision','truncation_policy',
                    'original_tokens','target_seq_len','observed_kv_tokens','layer_index','model_id','model_revision',
                    'balanced_cohort','cohort_rank']:
            row[key]=case.get(key,'')
        return row

    def telemetry(self):
        r=command(['nvidia-smi','-i','GPU-'+self.env['gpu_uuid'].removeprefix('GPU-'),
                   '--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu','--format=csv,noheader,nounits'])
        if r.get('returncode')!=0:return {}
        return dict(zip(['sm_clock_mhz','memory_clock_mhz','power_draw_w','temperature_c'],[s.strip() for s in r['stdout'].split(',')]))

    def write(self,row):
        row=dict(row,run_order=self.order)
        self.order+=1
        self.writer.writerow(row);self.file.flush()
        self.rows.append(row)

    def close(self):
        self.file.close()
        self.env['status_counts']={status:sum(r.get('status')==status for r in self.rows)
                                   for status in ['ok','skipped','failed','unavailable']}
        self.env['gpu_telemetry_after']=command(['nvidia-smi'])
        self.save_env()
