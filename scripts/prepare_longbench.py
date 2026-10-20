"""Prepare fixed, traceable LongBench-v1 token IDs without executing dataset code."""
import argparse
import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output, sha256_file, token_hash, write_jsonl

TEMPLATE = 'Context:\n{context}\n\nInput:\n{input}\n\nResponse:'


def select_bucket(candidates, length, count, seed):
    eligible = sorted((r for r in candidates if len(r['token_ids']) >= length), key=lambda r: r['sample_id'])
    random.Random(seed).shuffle(eligible)
    return eligible[:count]


def main():
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['longbench-v1'], default='longbench-v1')
    p.add_argument('--dataset-repo', default='zai-org/LongBench')
    p.add_argument('--dataset-revision', default='main')
    p.add_argument('--subsets', nargs='+', default=['qasper', 'multi_news'])
    p.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--tokenizer-revision', default='main')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--samples-per-subset', type=int, default=3)
    p.add_argument('--seq-lens', nargs='+', type=int, default=[128,256,512,1024,2048,4096,8192,16384,32768])
    p.add_argument('--out', required=True)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if min(a.seq_lens) < 2 or a.samples_per_subset < 1:
        p.error('Capture recipe requires S>=2 and positive sample count')
    check_output(a.out, a.overwrite)
    api = HfApi()
    ds_sha = api.repo_info(a.dataset_repo, repo_type='dataset', revision=a.dataset_revision).sha
    tok_sha = api.repo_info(a.model, revision=a.tokenizer_revision).sha
    tok = AutoTokenizer.from_pretrained(a.model, revision=tok_sha)
    archive = hf_hub_download(a.dataset_repo, 'data.zip', repo_type='dataset', revision=ds_sha)
    archive_hash = sha256_file(archive)
    by_subset = {}
    with zipfile.ZipFile(archive) as z:
        for subset in a.subsets:
            names = [n for n in z.namelist() if n.endswith('/'+subset+'.jsonl') or n == subset+'.jsonl']
            if len(names) != 1:
                raise ValueError(f'Expected exactly one official {subset}.jsonl; found {names}')
            candidates = []
            for line in z.read(names[0]).decode().splitlines():
                r = json.loads(line)
                if not r.get('_id'):
                    raise ValueError(f'Official ID missing in {subset}')
                prompt = TEMPLATE.format(context=r['context'], input=r['input'])
                candidates.append(dict(sample_id=str(r['_id']), token_ids=tok.encode(prompt, add_special_tokens=False)))
            if len({r['sample_id'] for r in candidates}) != len(candidates):
                raise ValueError(f'Duplicate official IDs in {subset}')
            by_subset[subset] = candidates
    rows = []
    for s in sorted(set(a.seq_lens)):
        selected = {sub: select_bucket(c, s, a.samples_per_subset, a.seed) for sub, c in by_subset.items()}
        balanced_count = min(len(c) for c in selected.values())
        for sub, candidates in selected.items():
            base = dict(dataset='LongBench-v1', dataset_repo=a.dataset_repo, dataset_revision=ds_sha,
                        dataset_asset_sha256=archive_hash, subset=sub, tokenizer_id=a.model,
                        tokenizer_revision=tok_sha, prompt_template_version='local-v1',
                        prompt_template=TEMPLATE, official_task_template=False, chat_template=False,
                        add_special_tokens=False, truncation_policy='retain_tail', target_seq_len=s,
                        seed=a.seed, samples_requested=a.samples_per_subset, samples_available=len(candidates),
                        balanced_cohort_size=balanced_count, observed_kv_tokens=None,
                        prefill_tokens=s-1, decode_tokens=1, decode_token_policy='last_prompt_token')
            for rank, r in enumerate(candidates):
                ids = r['token_ids'][-s:]
                key = hashlib.sha256(f'{ds_sha}:{sub}:{r["sample_id"]}:local-v1:retain_tail'.encode()).hexdigest()
                rows.append(dict(base, sample_id=r['sample_id'], sample_key=key,
                                 original_tokens=len(r['token_ids']), truncated_tokens=len(r['token_ids'])-s,
                                 prompt_sha256=token_hash(ids), token_ids=ids, decode_token_id=ids[-1],
                                 cohort_rank=rank, balanced_cohort=rank < balanced_count, status='ok'))
            if len(candidates) < a.samples_per_subset:
                rows.append(dict(base, status='skipped', skip_reason='insufficient_samples',
                                 sample_id=None, sample_key=None, balanced_cohort=False))
    write_jsonl(a.out, rows, a.overwrite)
    print(json.dumps(dict(manifest=a.out, dataset_revision=ds_sha, tokenizer_revision=tok_sha,
                          rows=len(rows), usable=sum(r['status']=='ok' for r in rows)), indent=2))

if __name__ == '__main__':
    main()
