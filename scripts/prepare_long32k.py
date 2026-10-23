"""Fixed same-document speed workload: real LongBench-v2 contexts >32K in both tokenizers.

This is a speed workload, not a LongBench-v2 accuracy evaluation. Never pad,
concatenate documents, substitute short samples, or silently shrink the cohort.
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output, sha256_file, token_hash, write_jsonl
from flashdecoding.progress import Progress

DATASET = 'THUDM/LongBench-v2'
DATASET_REVISION = '2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9'
TOKENIZERS = {
    'Qwen/Qwen2.5-1.5B-Instruct': '989aa7980e4cf806f80c7fef2b1adb7bc71aa306',
    'Qwen/Qwen3.5-2B': '15852e8c16360a2fea060d615a32b45270f8a8fc',
}
TEMPLATE = 'Context:\n{context}\n\nQuestion:\n{question}\n\nResponse:'
SUBSET = 'long_context_32k'


def select_documents(records, tokenizers, count, seed, minimum_tokens=32769, progress=None):
    """Deterministic shared IDs; eligibility is based on context alone in EVERY tokenizer."""
    ids = [r['_id'] for r in records]
    if len(set(ids)) != len(ids) or not all(ids):
        raise ValueError('Missing or duplicate official LongBench-v2 IDs')
    candidates = sorted(records, key=lambda r: r['_id'])
    random.Random(seed).shuffle(candidates)
    selected = []
    selected_context_hashes = set()
    for index, record in enumerate(candidates):
        if progress:
            progress.set(len(selected), detail=f'checking candidate {index+1}/{len(candidates)}; selected {len(selected)}/{count}')
        context_hash = hashlib.sha256(record['context'].encode()).hexdigest()
        if context_hash in selected_context_hashes:
            continue
        lengths = {}
        for name, tokenizer in tokenizers.items():
            lengths[name] = len(tokenizer.encode(record['context'], add_special_tokens=False, verbose=False))
        if min(lengths.values()) >= minimum_tokens:
            selected.append((record, lengths))
            selected_context_hashes.add(context_hash)
            if len(selected) == count:
                return selected
    raise ValueError(f'Need {count} articles with context >= {minimum_tokens} tokens in BOTH tokenizers; found {len(selected)}. No output written.')


def build_rows(selected, tokenizer, model, revision, lengths, seed, asset_hash, dataset_revision):
    count = len(selected)
    rows = []
    prompt_ids = {record['_id']: tokenizer.encode(TEMPLATE.format(**record), add_special_tokens=False, verbose=False)
                  for record, _ in selected}
    for length in sorted(set(lengths)):
        for rank, (record, context_lengths) in enumerate(selected):
            full_ids = prompt_ids[record['_id']]
            if len(full_ids) < length:
                raise ValueError(f'{record["_id"]}: formatted prompt shorter than S={length}')
            ids = full_ids[-length:]
            key = hashlib.sha256(f'{dataset_revision}:{record["_id"]}:long32k-v1:retain_tail'.encode()).hexdigest()
            rows.append(dict(
                dataset='LongBench-v2-long32k', dataset_repo=DATASET,
                dataset_revision=dataset_revision, dataset_asset_sha256=asset_hash,
                subset=SUBSET, source_domain=record['domain'], source_sub_domain=record.get('sub_domain'),
                source_context_sha256=hashlib.sha256(record['context'].encode()).hexdigest(),
                tokenizer_id=model, tokenizer_revision=revision, eligibility_tokenizer_revisions=TOKENIZERS,
                context_tokens_by_tokenizer=context_lengths, minimum_context_tokens=32769,
                prompt_template_version='long32k-v1', prompt_template=TEMPLATE,
                official_task_template=False, chat_template=False, add_special_tokens=False,
                truncation_policy='retain_tail', target_seq_len=length, seed=seed,
                samples_requested=count, samples_available=count, balanced_cohort_size=count,
                observed_kv_tokens=None, prefill_tokens=length-1, decode_tokens=1,
                decode_token_policy='last_prompt_token', sample_id=record['_id'], sample_key=key,
                original_tokens=len(full_ids), truncated_tokens=len(full_ids)-length,
                prompt_sha256=token_hash(ids), token_ids=ids, decode_token_id=ids[-1],
                cohort_rank=rank, balanced_cohort=True, status='ok',
                selection_policy='same_official_ids_all_lengths_and_both_models; context_only_gt_32768',
            ))
    return rows


def main():
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=TOKENIZERS, required=True)
    p.add_argument('--tokenizer-revision', required=True)
    p.add_argument('--dataset-revision', default=DATASET_REVISION)
    p.add_argument('--samples', type=int, default=25)
    p.add_argument('--seq-lens', nargs='+', type=int, default=[128,256,512,1024,2048,4096,8192,16384,32768])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', required=True)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if a.samples < 1 or min(a.seq_lens) < 2 or max(a.seq_lens) > 32768:
        p.error('Require samples >= 1 and 2 <= S <= 32768')
    if a.tokenizer_revision != TOKENIZERS[a.model]:
        p.error('Use the pinned tokenizer revision: the shared selection must be identical in both runs')
    dest = check_output(a.out, a.overwrite)
    audit_path = check_output(dest.with_suffix('.selection.json'), a.overwrite)
    progress = Progress(a.samples, unit='eligible articles', label='prepare long32k')
    progress.set(detail='downloading pinned LongBench-v2 and loading both tokenizers')
    dataset_revision = HfApi().repo_info(DATASET, repo_type='dataset', revision=a.dataset_revision).sha
    asset = hf_hub_download(DATASET, 'data.json', repo_type='dataset', revision=dataset_revision)
    records = json.loads(Path(asset).read_text())
    tokenizers = {name: AutoTokenizer.from_pretrained(name, revision=revision) for name, revision in TOKENIZERS.items()}
    selected = select_documents(records, tokenizers, a.samples, a.seed, progress=progress)
    progress.set(detail=f'verified {len(selected)} articles; writing all context lengths')
    asset_hash = sha256_file(asset)
    rows = build_rows(selected, tokenizers[a.model], a.model, a.tokenizer_revision,
                      a.seq_lens, a.seed, asset_hash, dataset_revision)
    write_jsonl(dest, rows, a.overwrite)
    audit = dict(dataset_repo=DATASET, dataset_revision=dataset_revision, dataset_asset_sha256=asset_hash,
                 eligibility_tokenizer_revisions=TOKENIZERS, minimum_context_tokens=32769, seed=a.seed,
                 selection_policy='sorted official IDs, Random(seed).shuffle, first N eligible unique contexts in both tokenizers',
                 same_articles_at_every_length=True, samples=len(selected), manifest_sha256=sha256_file(dest),
                 articles=[dict(sample_id=r['_id'], domain=r['domain'], context_tokens_by_tokenizer=lens,
                                source_context_sha256=hashlib.sha256(r['context'].encode()).hexdigest())
                           for r,lens in selected])
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n')
    progress.finish(f'{len(selected)} shared articles; {len(rows)} cases; no shortages')
    print(json.dumps(dict(manifest=str(dest), selection=str(audit_path), rows=len(rows)), indent=2))


if __name__ == '__main__':
    main()
