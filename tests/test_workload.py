"""The long-context workload must never silently drop or replace articles at long S."""
from concurrent.futures import ThreadPoolExecutor
import os
from types import SimpleNamespace
import pytest
from scripts.prepare_longbench import select_documents, build_rows, TOKENIZERS
from flashdecoding.capture import validate_manifest_row
from flashdecoding.llm import generation_position_policy


class Tokenizer:
    def __init__(self, divisor=1):self.divisor=divisor
    def encode(self, text, add_special_tokens=False, **kwargs):
        return [ord(c) for c in text][::self.divisor]


def test_batch_four_fills_from_the_same_three_articles_evenly():
    from benchmarks.bench_tensor_parallel import batch_workload
    cases = [dict(target_seq_len=128, sample_id=s) for s in 'ABC']
    batches = list(batch_workload(cases, [1, 4]))
    assert [[row['sample_id'] for row in batch] for batch in batches] == [
        ['A'], ['B'], ['C'],
        list('ABCA'), list('BCAB'), list('CABC'),
    ]


@pytest.mark.skipif(not hasattr(os, 'sched_setaffinity'), reason='Linux affinity required')
def test_submission_affinity_restores_mask_and_leaves_worker_unchanged():
    from benchmarks.bench_tensor_parallel import submission_affinity

    mask = os.sched_getaffinity(0)
    if len(mask) < 2:
        pytest.skip('Needs at least two eligible CPUs')
    cpu = min(mask)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(os.sched_getaffinity, 0).result() == mask
        with pytest.raises(RuntimeError, match='decode failed'):
            with submission_affinity(cpu):
                assert os.sched_getaffinity(0) == {cpu}
                assert pool.submit(os.sched_getaffinity, 0).result() == mask
                raise RuntimeError('decode failed')
    assert os.sched_getaffinity(0) == mask


def test_generation_separates_prefill_and_decode_affinity(monkeypatch):
    from contextlib import contextmanager
    import torch
    from benchmarks import bench_tensor_parallel as bench

    calls = []
    ids = torch.zeros(1, 3, dtype=torch.long)
    token = ids[:, -1:]
    cache = SimpleNamespace(get_seq_length=lambda: 4)

    @contextmanager
    def affinity(cpu):
        assert cpu == 6
        calls.append('pin')
        try:
            yield
        finally:
            calls.append('restore')

    def prefill(*args):
        calls.append('prefill')
        return cache

    def hf_step(**kwargs):
        calls.append('decode')
        return SimpleNamespace(logits=ids[:, None, :], past_key_values=cache)

    ticks = iter((0, 2, 2.5, 3, 4))
    monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter=lambda: next(ticks)))
    monkeypatch.setattr(bench, 'prefill_cache', prefill)
    monkeypatch.setattr(bench, 'submission_affinity', affinity)
    monkeypatch.setattr(bench.torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(bench.torch.cuda, 'max_memory_allocated', lambda _: 0)
    timed = bench.generation_trial(hf_step, None, ids, [token, token], [0, 1], measure=True, decode_cpu=6)
    assert calls == ['prefill', 'pin', 'decode', 'decode', 'restore']
    assert timed[:4] == [2000, 1500, 3000, 4000]


def records():
    return [dict(_id=str(i),context='x'*(i+1)*20,question='why?',domain='test') for i in range(8)]


def test_both_tokenizers_must_pass_and_selection_does_not_depend_on_input_order():
    tokenizers={'a':Tokenizer(), 'b':Tokenizer(2)}
    chosen=select_documents(records(),tokenizers,3,42,minimum_tokens=50)
    assert chosen==select_documents(list(reversed(records())),tokenizers,3,42,minimum_tokens=50)
    assert len({r['_id'] for r,_ in chosen})==3
    assert all(min(lengths.values())>=50 for _,lengths in chosen)
    with pytest.raises(ValueError,match='No output written'):
        select_documents(records(),tokenizers,5,42,minimum_tokens=50)


def test_same_articles_at_all_lengths_exact_tail_no_padding_and_valid_capture_rows():
    tok=Tokenizer()
    selected=select_documents(records(),{'a':tok},3,42,minimum_tokens=50)
    model=next(iter(TOKENIZERS))
    rows=build_rows(selected,tok,model,TOKENIZERS[model],[8,16,32],42,'asset','revision')
    assert len(rows)==9
    for length in [8,16,32]:
        group=[r for r in rows if r['target_seq_len']==length]
        assert [r['sample_id'] for r in group]==[r['_id'] for r,_ in selected]
        assert all(r['samples_available']==3 for r in group)
        for row in group:validate_manifest_row(row)
    for sample in {r['sample_id'] for r in rows}:
        group=[r for r in rows if r['sample_id']==sample]
        assert len({r['sample_key'] for r in group})==1
        assert group[0]['token_ids']==group[-1]['token_ids'][-8:]


def test_different_question_ids_do_not_allow_repeating_the_same_context():
    duplicated=[dict(_id=str(i),context='x'*100,question='why?',domain='test') for i in range(4)]
    with pytest.raises(ValueError,match='found 1'):
        select_documents(duplicated,{'a':Tokenizer()},2,42,minimum_tokens=50)


def test_long_lengths_use_a_shared_prefix_of_the_short_context_articles():
    tokenizer = Tokenizer()
    model = next(iter(TOKENIZERS))
    selected = [(dict(_id=str(i), context='x'*65537, question='why?', domain='test'),
                 {'a': 65537}) for i in range(4)]
    rows = build_rows(selected, tokenizer, model, TOKENIZERS[model],
                      [8192, 16384, 32768, 65536], 42, 'asset', 'revision')
    for length, count in [(8192, 4), (16384, 3), (32768, 3), (65536, 1)]:
        group = [row for row in rows if row['target_seq_len'] == length]
        assert [row['sample_id'] for row in group] == [str(i) for i in range(count)]
        assert all(row['samples_requested'] == count for row in group)
        for row in group:
            validate_manifest_row(row)


def test_32k_plus_128_requires_explicit_native_rope_extrapolation():
    c=SimpleNamespace(model_type='qwen2',max_position_embeddings=32768,rope_scaling=None)
    assert generation_position_policy(c,32641,128)['position_extension_tokens']==0
    with pytest.raises(ValueError,match='use --allow-position-extension'):
        generation_position_policy(c,32768,128)
    policy=generation_position_policy(c,32768,128,True)
    assert policy['requested_kv_tokens_end']==32895 and policy['position_extension_tokens']==127
    assert policy['position_limit_policy']=='native_default_rope_extrapolation'
    assert c.max_position_embeddings==32768 and c.rope_scaling is None
    c.rope_scaling={'rope_type':'dynamic'}
    with pytest.raises(ValueError,match='without scaling'):
        generation_position_policy(c,32768,128,True)
