"""Select shared real LongBench v2 articles exceeding 64K in all three tokenizers."""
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
from flashdecoding.workload import TOKENIZERS, LENGTHS, samples_for_length
TEMPLATE = 'Context:\n{context}\n\nQuestion:\n{question}\n\nResponse:'


def select_documents(records, tokenizers, count, seed, minimum_tokens=65537, progress=None):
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
    raise ValueError(f'Need {count} articles with context >= {minimum_tokens} tokens in ALL tokenizers; found {len(selected)}. No output written.')


def build_rows(selected, tokenizer, model, revision, lengths, seed, asset_hash, dataset_revision, long_samples=3, samples_64k=1):
    count = len(selected)
    rows = []
    prompt_ids = {record['_id']: tokenizer.encode(TEMPLATE.format(**record), add_special_tokens=False, verbose=False)
                  for record, _ in selected}
    for length in sorted(set(lengths)):
        cap = samples_for_length(length, count, long_samples, samples_64k)
        for rank, (record, context_lengths) in enumerate(selected[:cap]):
            full_ids = prompt_ids[record['_id']]
            if len(full_ids) < length:
                raise ValueError(f'{record["_id"]}: formatted prompt shorter than S={length}')
            ids = full_ids[-length:]
            key = hashlib.sha256(f'{dataset_revision}:{record["_id"]}:longbench-v2-speed-v1:retain_tail'.encode()).hexdigest()
            rows.append(dict(
                dataset='LongBench-v2', dataset_repo=DATASET,
                dataset_revision=dataset_revision, dataset_asset_sha256=asset_hash,
                source_domain=record['domain'], source_sub_domain=record.get('sub_domain'),
                source_context_sha256=hashlib.sha256(record['context'].encode()).hexdigest(),
                tokenizer_id=model, tokenizer_revision=revision, eligibility_tokenizer_revisions=TOKENIZERS,
                context_tokens_by_tokenizer=context_lengths, minimum_context_tokens=65537,
                prompt_template_version='longbench-v2-speed-v1', prompt_template=TEMPLATE,
                official_task_template=False, chat_template=False, add_special_tokens=False,
                truncation_policy='retain_tail', target_seq_len=length, seed=seed,
                samples_requested=cap, samples_available=cap,
                observed_kv_tokens=None, prefill_tokens=length-1, decode_tokens=1,
                decode_token_policy='last_prompt_token', sample_id=record['_id'], sample_key=key,
                original_tokens=len(full_ids), truncated_tokens=len(full_ids)-length,
                prompt_sha256=token_hash(ids), token_ids=ids, decode_token_id=ids[-1],
                article_rank=rank, status='ok',
                selection_policy='shared_ranked_official_ids_across_three_models; per_length_prefix; context_only_gt_65536',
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
    p.add_argument('--long-samples', type=int, default=3, help='article cap for 16K and 32K')
    p.add_argument('--samples-64k', type=int, default=1, help='article cap for 64K')
    p.add_argument('--seq-lens', nargs='+', type=int, default=LENGTHS)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', required=True)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if min(a.samples, a.long_samples, a.samples_64k) < 1 or not set(a.seq_lens) <= set(LENGTHS):
        p.error('Require samples >= 1 and S in the 128..65536 power-of-two matrix')
    if a.tokenizer_revision != TOKENIZERS[a.model]:
        p.error('Use the pinned tokenizer revision: the shared selection must be identical across all three runs')
    dest = check_output(a.out, a.overwrite)
    audit_path = check_output(dest.with_suffix('.selection.json'), a.overwrite)
    progress = Progress(a.samples, unit='eligible articles', label='prepare LongBench v2')
    progress.set(detail='downloading pinned LongBench-v2 and loading all three tokenizers')
    dataset_revision = HfApi().repo_info(DATASET, repo_type='dataset', revision=a.dataset_revision).sha
    asset = hf_hub_download(DATASET, 'data.json', repo_type='dataset', revision=dataset_revision)
    records = json.loads(Path(asset).read_text())
    tokenizers = {name: AutoTokenizer.from_pretrained(name, revision=revision) for name, revision in TOKENIZERS.items()}
    samples_by_length = {s: samples_for_length(s, a.samples, a.long_samples, a.samples_64k) for s in sorted(set(a.seq_lens))}
    selection_count = max(samples_by_length.values())
    progress.total = selection_count
    selected = select_documents(records, tokenizers, selection_count, a.seed, progress=progress)
    progress.set(detail=f'verified {len(selected)} articles; writing all context lengths')
    asset_hash = sha256_file(asset)
    rows = build_rows(selected, tokenizers[a.model], a.model, a.tokenizer_revision,
                      a.seq_lens, a.seed, asset_hash, dataset_revision, a.long_samples, a.samples_64k)
    write_jsonl(dest, rows, a.overwrite)
    audit = dict(dataset_repo=DATASET, dataset_revision=dataset_revision, dataset_asset_sha256=asset_hash,
                 eligibility_tokenizer_revisions=TOKENIZERS, minimum_context_tokens=65537, seed=a.seed,
                 selection_policy='sorted official IDs, Random(seed).shuffle, first N eligible unique contexts in all three tokenizers',
                 same_articles_at_every_length=len(set(samples_by_length.values())) == 1,
                 samples_by_length=samples_by_length, samples=len(selected), manifest_sha256=sha256_file(dest),
                 articles=[dict(sample_id=r['_id'], domain=r['domain'], context_tokens_by_tokenizer=lens,
                                source_context_sha256=hashlib.sha256(r['context'].encode()).hexdigest())
                           for r,lens in selected])
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n')
    progress.finish(f'{len(selected)} shared articles; {len(rows)} cases; no shortages')
    print(json.dumps(dict(manifest=str(dest), selection=str(audit_path), rows=len(rows)), indent=2))


if __name__ == '__main__':
    main()
