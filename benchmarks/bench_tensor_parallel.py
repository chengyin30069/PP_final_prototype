"""Measure Split-KV and batch-1 generation on one GPU or with NCCL TP=2."""
import argparse
from contextlib import contextmanager, nullcontext
import csv
from functools import partial
import json
import os
from pathlib import Path
import random
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flashdecoding.backends import DECODE_BACKENDS, make_method, select_decode_attention, use_hf_decode_backend
from flashdecoding.build import KERNEL_VERSION, cuda_arch_list, load_extension
from flashdecoding.capture import capture_sdpa, resolve_layer, validate_manifest_row
from flashdecoding.io import read_jsonl, sha256_file, token_hash
from flashdecoding.llm import DecodeRunner, generation_position_policy
from flashdecoding.models import full_attention_layers, load_model, new_cache
from flashdecoding.ops import call_count
from flashdecoding.reference import attention_reference
from flashdecoding.tensor_parallel import shard_model
from flashdecoding.workload import MODELS, samples_for_length


DEFAULT_SPLITS = [2, 4, 8, 16, 32, 64]
BASELINE = 'hf_sdpa_default'


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--manifest', type=Path, help='pretokenized LongBench manifest for this model')
    source.add_argument('--smoke', action='store_true', help='validate TP with a tiny local model and generated token IDs')
    parser.add_argument('--model', choices=MODELS, default='qwen25')
    parser.add_argument('--batch-sizes', nargs='+', type=int, choices=[1, 4], default=[1])
    parser.add_argument('--single-gpu', action='store_true', help='run one CUDA process without sharding or NCCL')
    parser.add_argument('--seq-lens', type=int, nargs='+')
    parser.add_argument('--samples', type=int, default=25)
    parser.add_argument('--long-samples', type=int, default=3)
    parser.add_argument('--samples-64k', type=int, default=1)
    parser.add_argument('--splits', type=int, nargs='+', default=DEFAULT_SPLITS)
    parser.add_argument('--trials', type=int)
    parser.add_argument('--generated-tokens', type=int)
    parser.add_argument('--kernel-warmup', type=int, default=10)
    parser.add_argument('--kernel-repeats', type=int, default=50)
    parser.add_argument('--llm-warmup', type=int, default=1)
    parser.add_argument('--decode-cpu', type=int,
                        help='bind the single-GPU submitting thread to this CPU for warmup and timed decode/kernel work')
    parser.add_argument('--hf-and-custom-only', action='store_true',
                        help='measure HF default SDPA and the selected custom splits')
    parser.add_argument('--compare-per-head', action='store_true',
                        help='pair shared-read and per-head Stage 1 at the same split counts')
    parser.add_argument('--shuffle-cases', action='store_true', help='interleave prompt lengths and batch sizes in a fixed random order')
    parser.add_argument('--reserve-qwen35-kv', action='store_true', help='reserve the decode KV budget after prefill for all Qwen3.5 methods')
    parser.add_argument('--profile-ranks', action='store_true',
                        help='trace up to four custom decode tokens per GPU on the first prompt, outside benchmark timing')
    parser.add_argument('--allow-position-extension', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    args.splits = sorted(set(args.splits))
    args.batch_sizes = sorted(set(args.batch_sizes))
    if args.trials is None:
        args.trials = 1 if args.smoke else 3
    if args.generated_tokens is None:
        args.generated_tokens = 4 if args.smoke else 128
    if args.allow_position_extension is None:
        args.allow_position_extension = args.model == 'qwen25'
    if min(args.splits) < 2:
        parser.error('--splits must be >= 2; HF default SDPA is the baseline')
    if min(args.samples, args.long_samples, args.samples_64k, args.trials, args.generated_tokens,
           args.kernel_repeats) < 1 or min(args.kernel_warmup, args.llm_warmup) < 0:
        parser.error('invalid benchmark counts')
    if args.seq_lens is not None and min(args.seq_lens) < 2:
        parser.error('context lengths must be at least 2 tokens')
    if args.reserve_qwen35_kv and (args.model != 'qwen35' or not args.single_gpu):
        parser.error('--reserve-qwen35-kv requires single-GPU Qwen3.5')
    if args.decode_cpu is not None:
        if not args.single_gpu or not hasattr(os, 'sched_setaffinity'):
            parser.error('--decode-cpu requires Linux single-GPU mode')
        if args.decode_cpu not in os.sched_getaffinity(0):
            parser.error(f'CPU {args.decode_cpu} is outside the current affinity mask')
    if args.outdir.exists():
        parser.error('--outdir must be new')
    if args.single_gpu:
        if os.environ.get('WORLD_SIZE', '1') != '1' or args.profile_ranks:
            parser.error('--single-gpu requires a single process and does not support --profile-ranks')
    elif args.batch_sizes != [1] or os.environ.get('WORLD_SIZE') != '2' or os.environ.get('LOCAL_WORLD_SIZE') != '2':
        parser.error('launch on one host with torchrun --standalone --nproc-per-node=2')
    return args


def smoke_model(model_key, max_position):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    dimensions = dict(vocab_size=256, hidden_size=256, intermediate_size=512,
                      num_attention_heads=4, num_key_value_heads=2,
                      num_hidden_layers=2, max_position_embeddings=max_position)
    if model_key == 'qwen35':
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        config = Qwen3_5TextConfig(**dimensions, head_dim=256, layer_types=['linear_attention', 'full_attention'],
                                  linear_num_key_heads=2, linear_num_value_heads=4,
                                  linear_key_head_dim=8, linear_value_head_dim=8,
                                  rope_parameters=dict(rope_type='default', rope_theta=10000.,
                                                       partial_rotary_factor=.5, mrope_section=[4, 4, 0]))
        cls = Qwen3_5ForCausalLM
    elif model_key == 'llama32':
        config, cls = LlamaConfig(**dimensions), LlamaForCausalLM
    else:
        config, cls = Qwen2Config(**dimensions, use_sliding_window=False), Qwen2ForCausalLM
    config._attn_implementation = 'sdpa'
    return cls(config).eval().half()


def workload(args):
    if args.smoke:
        rng = random.Random(42)
        cases = []
        for length in sorted(set(args.seq_lens or [128, 512])):
            for article in range(3 if 4 in args.batch_sizes else 1):
                ids = [rng.randrange(256) for _ in range(length)]
                cases.append(dict(sample_id=f'tiny-{length}-{article}', target_seq_len=length, token_ids=ids,
                                  prompt_sha256=token_hash(ids), prefill_tokens=length-1, decode_tokens=1,
                                  decode_token_id=ids[-1], status='ok'))
        return cases
    model_id, revision = MODELS[args.model]
    manifest = read_jsonl(args.manifest)
    lengths = set(args.seq_lens or [case['target_seq_len'] for case in manifest])
    cases = []
    for length in sorted(lengths):
        cap = samples_for_length(length, args.samples, args.long_samples, args.samples_64k)
        group = sorted((c for c in manifest if c['target_seq_len'] == length), key=lambda c: c['article_rank'])
        if len({c['sample_id'] for c in group[:cap]}) != cap:
            raise ValueError(f'Manifest must provide {cap} distinct samples for S={length}')
        for case in group[:cap]:
            if (case['tokenizer_id'], case['tokenizer_revision']) != (model_id, revision):
                raise ValueError('Manifest must match the pinned model and tokenizer revision')
            cases.append(case)
    return cases


def batch_workload(cases, sizes):
    cohorts = {}
    for case in cases:
        cohorts.setdefault(case['target_seq_len'], []).append(case)
    for cohort in cohorts.values():
        for size in sizes:
            for index in range(len(cohort)):
                yield [cohort[(index + offset) % len(cohort)] for offset in range(size)]


def prefill_cache(model, ids, prefill_batch_size=None, decode_budget=0):
    def native(batch):
        cache = new_cache(model, force_qwen35_repeated_kv=False, reserve_qwen35_kv=bool(decode_budget))
        return model.model(input_ids=batch, past_key_values=cache, use_cache=True,
                           return_dict=True).past_key_values

    if prefill_batch_size is None or prefill_batch_size == ids.shape[0]:
        result = native(ids)
    else:
        caches = [native(chunk) for chunk in ids.split(prefill_batch_size)]
        result = caches[0]
        # Equal-length requests can be joined along the batch dimension.
        attributes = ['key_cache', 'value_cache']
        if hasattr(result, 'conv_states'):
            attributes += ['conv_states', 'recurrent_states']
        for name in attributes:
            lists = [getattr(cache, name) for cache in caches]
            for layer, entry in enumerate(lists[0]):
                if entry is None:
                    continue
                lists[0][layer] = torch.cat([states[layer] for states in lists], dim=0)
                for states in lists[1:]:
                    states[layer] = None
    if decode_budget:
        result.reserve_decode(decode_budget)
    return result


def select_prefill_batch_size(model, ids, decode_budget=0):
    for size in (4, 2):
        try:
            cache = prefill_cache(model, ids, size, decode_budget)
            torch.cuda.synchronize()
            del cache
            return size
        except torch.cuda.OutOfMemoryError:
            pass
        # The exception and its traceback have now released local tensors.
        torch.cuda.empty_cache()
    return 1


def reference_and_qkv(model, ids, steps, layer_index, collect_logits, prefill_batch_size=None):
    """HF reference token IDs and the first post-RoPE QKV shard on each rank."""
    cache = prefill_cache(model, ids[:, :-1], prefill_batch_size)
    token = ids[:, -1:]
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    local_kv = model.config.num_key_value_heads // world_size
    target = model.model.layers[layer_index].self_attn
    inputs = []
    logits = []
    for i in range(steps):
        inputs.append(token)
        if i == 0:
            with capture_sdpa(target, local_kv, record_call=True) as capture:
                hidden = model.model(input_ids=token, past_key_values=cache, use_cache=True).last_hidden_state
            if capture['calls'] != 1 or capture['k'].shape[-2] != ids.shape[1]:
                raise RuntimeError('Failed to capture exactly one local QKV shard')
            if not torch.equal(capture['k'], cache.key_cache[layer_index]) or not torch.equal(
                    capture['v'], cache.value_cache[layer_index]):
                raise RuntimeError('Captured KV differs from the rank-local model cache')
        else:
            hidden = model.model(input_ids=token, past_key_values=cache, use_cache=True).last_hidden_state
        scores = model.lm_head(hidden)
        if collect_logits:
            logits.append(scores)
        token = scores[:, -1].argmax(dim=-1, keepdim=True)
        # Force the next reference input to be identical even if logits tie.
        if dist.is_initialized():
            dist.broadcast(token, src=0)
    qkv = tuple(capture[name] for name in ('q', 'k', 'v'))
    return inputs, qkv, capture['replay'], torch.cat(logits, dim=1) if logits else None


def sync_start():
    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()


@contextmanager
def submission_affinity(cpu):
    """Bind the calling thread for GPU submission and restore its prior mask."""
    if cpu is None:
        yield
        return
    original = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {cpu})
    try:
        yield
    finally:
        os.sched_setaffinity(0, original)


def rank_max(values, device):
    if not dist.is_initialized():
        return values
    result = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(result, op=dist.ReduceOp.MAX)
    return result.tolist()


def kernel_trial(fn, repeats, device):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    sync_start()
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    local_us = start.elapsed_time(end) * 1000 / repeats
    return rank_max([local_us], device)[0]


def generation_trial(model, runner, ids, tokens, positions, measure, collect_logits=False,
                     method=BASELINE, prefill_batch_size=None, decode_budget=0, decode_cpu=None):
    if measure:
        sync_start()
        start = time.perf_counter()
    cache = prefill_cache(model, ids[:, :-1], prefill_batch_size, decode_budget)
    if measure:
        torch.cuda.synchronize()
        prefill_end = time.perf_counter()
    logits = []
    before = call_count()
    context = use_hf_decode_backend(method) if method in DECODE_BACKENDS else nullcontext()
    with submission_affinity(decode_cpu):
        if measure:
            decode_start = time.perf_counter() if decode_cpu is not None else prefill_end
        with context:
            for i, (token, position) in enumerate(zip(tokens, positions)):
                if runner is None:
                    output = model(input_ids=token, past_key_values=cache, use_cache=True, return_dict=True)
                    scores = output.logits
                    cache = output.past_key_values
                else:
                    _, scores = runner.step(token, cache, position)
                scores[:, -1].argmax(dim=-1)
                if collect_logits:
                    logits.append(scores)
                if measure and i == 0:
                    torch.cuda.synchronize()
                    first_token = time.perf_counter()
        if measure:
            torch.cuda.synchronize()
            end = time.perf_counter()
    expected = len(tokens) * len(full_attention_layers(model.config)) if runner is not None else 0
    if call_count() - before != expected or cache.get_seq_length() != ids.shape[1] + len(tokens) - 1:
        raise RuntimeError('Generation did not execute the expected custom calls or cache updates')
    if not measure:
        return torch.cat(logits, dim=1) if logits else None
    return rank_max([(prefill_end-start)*1000, (end-decode_start)*1000,
                     (first_token-start)*1000, (end-start)*1000,
                     torch.cuda.max_memory_allocated(ids.device)], ids.device)


def profile_rank_decode(outdir, model, runner, ids, tokens, positions, local_heads):
    from flashdecoding.tp_profile import summarize_cuda_kernels
    from torch.profiler import ProfilerActivity, profile

    cache = prefill_cache(model, ids[:, :-1])
    steps = min(4, len(tokens))
    sync_start()
    before = call_count()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for token, position in zip(tokens[:steps], positions[:steps]):
            _, scores = runner.step(token, cache, position)
            scores[:, -1].argmax(dim=-1)
        torch.cuda.synchronize(ids.device)
    events = trace.events()
    kernel_stats = summarize_cuda_kernels(events)
    rank = dist.get_rank()
    profile_dir = outdir / 'rank_profiles'
    profile_dir.mkdir(parents=True, exist_ok=True)
    trace.export_chrome_trace(str(profile_dir / f'rank{rank}.trace.json'))
    summary = dict(
        rank=rank, pid=os.getpid(), device=str(ids.device),
        gpu_uuid=str(torch.cuda.get_device_properties(ids.device).uuid),
        prompt_tokens=ids.shape[1], decode_tokens=steps, local_q_heads=local_heads[0],
        local_kv_heads=local_heads[1], n_split=runner.n_split,
        custom_decode_calls=call_count() - before,
        expected_custom_decode_calls=steps * len(full_attention_layers(model.config)),
        cpu_all_reduce_calls=sum(event.name == 'c10d::allreduce_' for event in events),
        kernel_stats=kernel_stats,
        timing_note='Summed CUDA event durations in microseconds; NCCL includes waiting and events can overlap.',
    )
    (profile_dir / f'rank{rank}.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Saved rank {rank} decode profile in {profile_dir}', flush=True)


def write_rows(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(outdir, rows, kind, metric, higher_is_better):
    import pandas as pd

    trials = pd.DataFrame(rows)
    keys = ['target_seq_len', 'batch_size', 'prefill_batch_size', 'sample_id']
    per_sample = trials.groupby([*keys, 'method', 'n_split'], as_index=False)[metric].median()
    baseline = per_sample[per_sample['method'] == BASELINE].set_index(keys)[metric].rename('official')
    per_sample = per_sample.join(baseline, on=keys)
    measured, official = per_sample[metric], per_sample['official']
    if not official.gt(0).all():
        raise ValueError('Every measured prompt requires a matching official baseline')
    per_sample['speedup_vs_official'] = measured / official if higher_is_better else official / measured
    aggregates = {'speedup_vs_official': ('speedup_vs_official', 'median')}
    if per_sample['method'].eq('custom_per_head').any():
        by_split = [*keys, 'n_split']
        per_head = per_sample[per_sample['method'].eq('custom_per_head')].set_index(by_split)[metric].rename('per_head')
        per_sample = per_sample.join(per_head, on=by_split)
        shared = per_sample['method'].eq('custom_split')
        measured, per_head = per_sample.loc[shared, metric], per_sample.loc[shared, 'per_head']
        if not per_head.gt(0).all():
            raise ValueError('Every shared-read sample requires a matching per-head sample and split count')
        per_sample.loc[shared, 'speedup_vs_per_head'] = measured / per_head if higher_is_better else per_head / measured
        aggregates['speedup_vs_per_head'] = ('speedup_vs_per_head', 'median')
    groups = ['target_seq_len', 'batch_size', 'prefill_batch_size', 'method', 'n_split']
    summary = per_sample.groupby(groups, as_index=False).agg(
        sample_count=('sample_id', 'size'),
        **{f'{metric}_median': (metric, 'median')},
        **aggregates,
    )
    summary.to_csv(outdir/f'{kind}_summary.csv', index=False)


def run_case(args, model, cases, backend_rows, llm_rows, device, unsharded, prefill_sizes, *, profile_ranks=False):
    for row in cases:
        validate_manifest_row(row)
    case = cases[0]
    length = case['target_seq_len']
    batch_size = len(cases)
    position_policy = generation_position_policy(model.config, length, args.generated_tokens, args.allow_position_extension)
    ids = torch.tensor([row['token_ids'] for row in cases], device=device)
    prefill_key = (length, batch_size)
    decode_budget = args.generated_tokens if args.reserve_qwen35_kv else 0
    if prefill_key not in prefill_sizes:
        prefill_sizes[prefill_key] = select_prefill_batch_size(model, ids[:, :-1], decode_budget) if batch_size == 4 else 1
        if prefill_sizes[prefill_key] < batch_size:
            print(f'B={batch_size} S={length}: prefill microbatch {prefill_sizes[prefill_key]}', flush=True)
    prefill_batch_size = prefill_sizes[prefill_key]
    layer = resolve_layer(model.config, 'middle')
    tokens, qkv, replay_sdpa, reference = reference_and_qkv(
        model, ids, args.generated_tokens, layer, args.smoke, prefill_batch_size)
    positions = [torch.full((batch_size, 1), length-1+i, device=device) for i in range(len(tokens))]
    if unsharded is not None:
        cache = prefill_cache(unsharded, ids[:, :-1])
        logits = [unsharded(input_ids=token, past_key_values=cache, use_cache=True).logits for token in tokens]
        torch.testing.assert_close(reference, torch.cat(logits, dim=1), atol=.02, rtol=.03)
    base = dict(tp_size=1 if args.single_gpu else 2, batch_size=batch_size,
                prefill_batch_size=prefill_batch_size, sample_id=case['sample_id'],
                batch_sample_ids=json.dumps([row['sample_id'] for row in cases]),
                batch_prompt_sha256=token_hash([row['prompt_sha256'] for row in cases]),
                target_seq_len=length,
                prompt_sha256=case['prompt_sha256'], local_q_heads=qkv[0].shape[1],
                local_kv_heads=qkv[1].shape[1], head_dim=qkv[0].shape[-1], submission_cpu=args.decode_cpu)
    methods = [('custom_split', n) for n in args.splits]
    if args.compare_per_head:
        methods.extend(('custom_per_head', n) for n in args.splits)
    work = {(BASELINE, 0): replay_sdpa}
    if args.single_gpu and not args.hf_and_custom_only:
        for method in DECODE_BACKENDS:
            if method == 'sdpa_flash' and torch.cuda.get_device_capability(device) < (8, 0):
                continue
            work[method, 0] = partial(replay_sdpa, partial(select_decode_attention, method))
    oracle = attention_reference(*qkv) if args.smoke else None
    for method, n in methods:
        fn, _ = make_method(method, *qkv, n, shared_read=args.compare_per_head and method == 'custom_split')
        work[method, n] = fn
    order = random.Random(42)
    with submission_affinity(args.decode_cpu):
        for fn in work.values():
            if args.smoke:
                torch.testing.assert_close(fn(), oracle, atol=.02, rtol=.02)
            for _ in range(args.kernel_warmup):
                fn()
        for trial in range(args.trials):
            candidates = list(work)
            order.shuffle(candidates)
            for method, n in candidates:
                critical_us = kernel_trial(work[method, n], args.kernel_repeats, device)
                backend_rows.append(dict(base, layer_index=layer, trial=trial, method=method, n_split=n,
                                         effective_n_split=min(n, length), latency_us=critical_us))
    llm_methods = methods + [key for key in work if key[1] == 0]
    work.clear()
    del qkv, oracle, fn, _, replay_sdpa
    runners = {(method, n): DecodeRunner(model, custom=True, n_split=n,
                                        shared_read=args.compare_per_head and method == 'custom_split') if n else None
               for method, n in llm_methods}
    for (method, _), runner in runners.items():
        for _ in range(max(int(args.smoke), args.llm_warmup)):
            logits = generation_trial(model, runner, ids, tokens, positions, measure=False,
                                      collect_logits=args.smoke, method=method,
                                      prefill_batch_size=prefill_batch_size, decode_budget=decode_budget,
                                      decode_cpu=args.decode_cpu)
            if args.smoke:
                torch.testing.assert_close(logits, reference, atol=.02, rtol=.03)
    reference_tokens = torch.cat(tokens, dim=-1).tolist()
    ref_hash = token_hash(reference_tokens[0] if batch_size == 1 else reference_tokens)
    for trial in range(args.trials):
        order.shuffle(llm_methods)
        for method, n in llm_methods:
            torch.cuda.reset_peak_memory_stats()
            started_unix = time.time()
            prefill_ms, decode_ms, ttft_ms, e2e_ms, peak_bytes = generation_trial(
                model, runners[method, n], ids, tokens, positions, measure=True, method=method,
                prefill_batch_size=prefill_batch_size, decode_budget=decode_budget, decode_cpu=args.decode_cpu)
            llm_rows.append(dict(base, **position_policy, trial=trial, method=method, n_split=n,
                                 effective_n_split=min(n, length), generated_tokens=len(tokens),
                                 reference_tokens_sha256=ref_hash, prefill_ms=prefill_ms, decode_ms=decode_ms,
                                 ttft_ms=ttft_ms, e2e_ms=e2e_ms, tokens_per_second=batch_size*len(tokens)*1000/decode_ms,
                                 tokens_per_second_per_sequence=len(tokens)*1000/decode_ms,
                                 peak_allocated_bytes=int(peak_bytes), started_unix=started_unix))
    if profile_ranks:
        profile_rank_decode(args.outdir, model, runners['custom_split', max(args.splits)], ids, tokens,
                            positions, (base['local_q_heads'], base['local_kv_heads']))


def main():
    args = arguments()
    if args.single_gpu and torch.cuda.device_count() != 1:
        raise SystemExit('--single-gpu requires exactly one visible CUDA device')
    device = torch.device('cuda', 0 if args.single_gpu else int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    if not args.single_gpu:
        torch.backends.cuda.matmul.allow_tf32 = False
        dist.init_process_group('nccl', device_id=device)
    mode = 'Single GPU' if args.single_gpu else 'TP=2'
    try:
        rank = 0 if args.single_gpu else dist.get_rank()
        cases = workload(args)
        if not cases:
            raise ValueError('No benchmark inputs')
        if rank == 0:
            args.outdir.mkdir(parents=True)
        properties = torch.cuda.get_device_properties(device)
        gpu = dict(name=properties.name, uuid=str(properties.uuid), arch=cuda_arch_list(device))
        if args.single_gpu:
            gpu_info = [gpu]
        else:
            gpu_info = [None] * 2
            dist.all_gather_object(gpu_info, gpu)
        # The two Transformers environments have different PyTorch header paths.
        default_cache = (Path.home() / '.cache/torch_extensions/flashdecoding_sweep' /
                         Path(sys.prefix).name / f'{torch.__version__}-sm{properties.major}{properties.minor}')
        os.environ.setdefault('TORCH_EXTENSIONS_DIR', str(default_cache))
        load_extension()
        model_id, revision = MODELS[args.model]
        max_pos = max(case['target_seq_len'] for case in cases) + args.generated_tokens
        unsharded = None
        if args.smoke:
            model = smoke_model(args.model, max_pos)
            if rank == 0 and not args.single_gpu:
                unsharded = smoke_model(args.model, max_pos).to(device)
        else:
            model = load_model(model_id, revision, 'cpu', force_qwen35_repeated_kv=False)
        recurrent_rule = None
        if args.model == 'qwen35':
            from flashdecoding.qwen35 import configure_recurrent_decode
            configure_recurrent_decode(model)
            linear = next(layer.linear_attn for layer in model.model.layers if layer.layer_type == 'linear_attention')
            recurrent_rule = linear.recurrent_gated_delta_rule.__name__
        if not args.single_gpu:
            model = shard_model(model)
        model = model.to(device)
        backend_rows, llm_rows = [], []
        if rank == 0:
            metadata = dict(config=vars(args), tp_size=len(gpu_info), devices=gpu_info, torch_version=torch.__version__,
                            cuda_runtime=torch.version.cuda, model_id=model_id if not args.smoke else f'tiny-{args.model}',
                            model_revision=revision if not args.smoke else None,
                            manifest_sha256=sha256_file(args.manifest) if args.manifest else None,
                            backend_timing=('single GPU CUDA event average, attention only' if args.single_gpu else
                                            'max of per-rank CUDA event averages, rank-local attention only'),
                            baseline_method=BASELINE,
                            backend_baseline='replay of HF decode SDPA call with original arguments and default PyTorch dispatch',
                            llm_baseline='original HF forward with default PyTorch SDPA dispatch' + (
                                '' if args.single_gpu else ' and the same TP projections'),
                            llm_timing=('CUDA-synchronized wall time' if args.single_gpu else
                                        'max of per-rank synchronized wall times, including NCCL all-reduce'),
                            kernel_version=KERNEL_VERSION,
                            custom_split_implementation=('shared-read for supported D/GQA shapes, per-head otherwise'
                                                         if args.compare_per_head else 'per-head'),
                            generation_policy='eager teacher-forced with fixed per-sequence token count',
                            batch_policy='cyclic rotation per length; B=4 reuses one of three articles per batch',
                            prefill_policy='native unless B=4 preflight runs out of memory; then split across requests',
                            decode_kv_policy=('reserved at end of prefill; reserve cost included in prefill' if args.reserve_qwen35_kv
                                              else 'dynamic append'), qwen35_recurrent_rule=recurrent_rule,
                            cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                            submission_affinity=dict(cpu=args.decode_cpu, scope='calling thread during kernel and decode',
                                                     transition_in_decode_timing=False),
                            tps_definition='aggregate tokens across all batch elements / decode wall time',
                            samples_by_length={length: sum(c['target_seq_len'] == length for c in cases)
                                               for length in sorted({c['target_seq_len'] for c in cases})})
            (args.outdir/'run.json').write_text(json.dumps(metadata, indent=2, default=str)+'\n')
            if args.decode_cpu is not None:
                print(f'CPU {args.decode_cpu} for kernel and decode submission; prefill affinity: {metadata["cpu_affinity"]}',
                      flush=True)
        batches = list(batch_workload(cases, args.batch_sizes))
        if args.shuffle_cases:
            random.Random(24).shuffle(batches)
        prefill_sizes = {}
        with torch.inference_mode():
            for i, batch in enumerate(batches, 1):
                if rank == 0:
                    print(f"[{i}/{len(batches)}] B={len(batch)} S={batch[0]['target_seq_len']} sample={batch[0]['sample_id']}", flush=True)
                run_case(args, model, batch, backend_rows, llm_rows, device, unsharded, prefill_sizes,
                         profile_ranks=args.profile_ranks and i == 1)
                if rank == 0:
                    write_rows(args.outdir/'backends.csv', backend_rows)
                    write_rows(args.outdir/'llm.csv', llm_rows)
        if rank == 0:
            write_summary(args.outdir, backend_rows, 'backends', 'latency_us', higher_is_better=False)
            write_summary(args.outdir, llm_rows, 'llm', 'tokens_per_second', higher_is_better=True)
    finally:
        if not args.single_gpu:
            dist.destroy_process_group()
    if rank == 0:
        from scripts.plot_tensor_parallel import plot_run

        for path in plot_run(args.outdir):
            print(f'Saved figure {path}', flush=True)
        print(f'Completed {mode} benchmark in {args.outdir}', flush=True)


if __name__ == '__main__':
    main()
