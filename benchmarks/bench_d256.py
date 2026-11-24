"""Paired old/new D=256 Stage 1, merge and total latency on saved Qwen3.5 QKV."""
import argparse
import csv
from functools import partial
import json
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flashdecoding.api import Workspace
from flashdecoding.env_check import command, environment
from flashdecoding.experiments import load_snapshot
from flashdecoding.io import read_jsonl, sha256_file
from flashdecoding.measurement import time_call
from flashdecoding.reference import attention_reference


LENGTHS = [2048, 8192, 16384, 32768, 65536]
SPLITS = [1, 2, 4, 8, 16, 32, 64, 128]


class LegacyWorkspace(Workspace):
    """Benchmark-only Stage 1 switch; use the same production merge."""
    def stage1(self):
        if self.q.shape[-1] != 256:
            raise ValueError('Expected D=256')
        if self.n == 1:
            self.ext._legacy_unsplit_out(self.q, self.k, self.v, self.out)
        else:
            self.ext._legacy_split_out(self.q, self.k, self.v, self.m, self.l, self.p, self.n)


def compare_to_oracle(actual, expected):
    torch.testing.assert_close(actual, expected, atol=.002, rtol=.002)
    x, y = actual.float().flatten(), expected.float().flatten()
    diff = x - y
    norm = torch.linalg.vector_norm(y)
    cosine = F.cosine_similarity(x, y, dim=0).item() if norm else 1.
    return dict(max_abs_error=diff.abs().max().item(), relative_l2=(diff.norm()/norm.clamp_min(1e-12)).item(),
                cosine=cosine)


def select_snapshots(index):
    by_length = {length: {} for length in LENGTHS}
    for row in read_jsonl(index):
        length = row['target_seq_len']
        if length in by_length and row['status'] == 'ok':
            by_length[length][row['sample_id']] = row
    common = set.intersection(*(set(rows) for rows in by_length.values()))
    if not common:
        raise ValueError('No common article has a usable QKV snapshot at every requested length')
    article = min(common, key=lambda key: by_length[LENGTHS[0]][key]['article_rank'])
    return [by_length[length][article] for length in LENGTHS]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot-index', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=25)
    args = parser.parse_args()
    if args.warmup < 30 or args.trials < 5 or args.repeats < 1:
        parser.error('Require warmup >=30, trials >=5 and repeats >=1')
    cases = select_snapshots(args.snapshot_index)
    if torch.cuda.device_count() != 1:
        parser.error('Select exactly one CUDA device')
    device = torch.device('cuda:0')
    torch.backends.cuda.matmul.allow_tf32 = False
    args.outdir.mkdir(parents=True)
    metadata = dict(config=vars(args), environment=environment(device), input='LongBench-v2 post-RoPE QKV',
                    snapshot_index_sha256=sha256_file(args.snapshot_index), article_id=cases[0]['sample_id'],
                    pairing='same article across lengths and same snapshot for every method within a length',
                    selection='minimum median total latency among specialized splits; ties prefer lower N',
                    sdpa='unforced PyTorch SDPA with native GQA enabled')
    (args.outdir/'run.json').write_text(json.dumps(metadata, indent=2, default=str) + '\n')
    rows = []
    order = random.Random(42)
    for case in cases:
        length = case['target_seq_len']
        q, k, v = load_snapshot(case, device)
        if q.shape != (1, 8, 1, 256) or k.shape != (1, 2, length, 256):
            raise ValueError(f'Unexpected Qwen3.5 QKV shape: {q.shape}, {k.shape}')
        reference = attention_reference(q, k, v)
        methods = {('pytorch_default_sdpa', 0): (lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True), None)}
        for n in SPLITS:
            for name, cls in [('legacy', LegacyWorkspace), ('specialized', partial(Workspace, shared_read=False))]:
                ws = cls(q, k, v, n)
                methods[name, n] = (ws.run, ws)
        checks = {}
        for key, (fn, _) in methods.items():
            checks[key] = compare_to_oracle(fn(), reference)
            for _ in range(args.warmup):
                fn()
        torch.cuda.synchronize()
        gpu = torch.cuda.get_device_properties(device)
        for trial in range(args.trials):
            keys = list(methods)
            order.shuffle(keys)
            telemetry = command(['nvidia-smi', '-i', 'GPU-'+str(gpu.uuid).removeprefix('GPU-'),
                                 '--query-gpu=clocks.sm,clocks.mem,temperature.gpu',
                                 '--format=csv,noheader,nounits']).get('stdout', '').split(',')
            clocks = dict(zip(['sm_clock_mhz', 'memory_clock_mhz', 'temperature_c'], [v.strip() for v in telemetry]))
            for run_order, key in enumerate(keys):
                fn, ws = methods[key]
                total = time_call(fn, args.repeats)
                stage1 = time_call(ws.stage1, args.repeats) if ws else None
                stage2 = (time_call(ws.stage2, args.repeats) if ws.n > 1 else 0.) if ws else None
                rows.append(dict(target_seq_len=length, sample_id=case['sample_id'], snapshot_sha256=case['snapshot_sha256'],
                                 method=key[0], n_split=key[1], trial=trial, run_order=run_order,
                                 warmup=args.warmup, repeats=args.repeats, total_latency_us=total,
                                 stage1_latency_us=stage1, stage2_latency_us=stage2,
                                 **{k:clocks.get(k) for k in ('sm_clock_mhz','memory_clock_mhz','temperature_c')},
                                 **checks[key]))
        print(f'Completed {length} with original QKV {case["snapshot_sha256"][:12]}', flush=True)
        with (args.outdir / 'raw.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    from scripts.plot_d256 import render
    render(args.outdir)


if __name__ == '__main__':
    main()
