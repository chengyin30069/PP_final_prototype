"""Extend a completed Qwen workload using only its articles long enough in BOTH new tokenizers."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import read_jsonl,write_jsonl,sha256_file,token_hash
from flashdecoding.progress import Progress
from scripts.prepare_long32k import TEMPLATE,DATASET,DATASET_REVISION

MODELS={'qwen35':('Qwen/Qwen3.5-2B','15852e8c16360a2fea060d615a32b45270f8a8fc'),
        'llama':('meta-llama/Llama-3.2-1B','4e20de362430cd3b72f300e6b0f18e50e7166e08')}
LENGTHS=[128,256,512,1024,2048,4096,8192,16384,32768,65536]


def eligible_articles(articles,llama_lengths,limit=None):
    qwen=MODELS['qwen35'][0]
    chosen=[r for r in articles if r['context_tokens_by_tokenizer'][qwen]>65536 and llama_lengths[r['sample_id']]>65536]
    if limit is not None:chosen=chosen[:limit]
    if not chosen:raise ValueError('No old articles exceed 65536 context tokens in BOTH tokenizers')
    return chosen


def main():
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-run',required=True)
    p.add_argument('--outdir',required=True)
    p.add_argument('--limit',type=int,help='development only; default all eligible old articles')
    a=p.parse_args()
    out=Path(a.outdir)
    if out.exists():p.error('Plan directory exists; parent runner verifies and reuses completed plans')
    if a.limit is not None and a.limit<1:p.error('--limit must be positive')
    old=Path(a.baseline_run).resolve()
    old_manifest=old/'manifests/longbench.jsonl';old_audit=old/'manifests/longbench.selection.json'
    audit=json.loads(old_audit.read_text());baseline=read_jsonl(old_manifest)
    if audit['dataset_revision']!=DATASET_REVISION:raise ValueError('Unexpected baseline dataset revision')
    if sha256_file(old_manifest)!=audit['manifest_sha256']:raise ValueError('Baseline manifest hash mismatch')
    if any(r['tokenizer_id']!=MODELS['qwen35'][0] or r['tokenizer_revision']!=MODELS['qwen35'][1] for r in baseline):raise ValueError('Unexpected Qwen revision')
    asset=hf_hub_download(DATASET,'data.json',repo_type='dataset',revision=DATASET_REVISION)
    if sha256_file(asset)!=audit['dataset_asset_sha256']:raise ValueError('Dataset asset differs from baseline')
    records={r['_id']:r for r in json.loads(Path(asset).read_text())}
    candidates=[r for r in audit['articles'] if r['context_tokens_by_tokenizer'][MODELS['qwen35'][0]]>65536]
    if a.limit is not None:candidates=candidates[:a.limit]
    progress=Progress(len(candidates),label='shared 64K articles',unit='articles checked')
    tokenizers={key:AutoTokenizer.from_pretrained(model,revision=rev) for key,(model,rev) in MODELS.items()}
    lengths={}
    for item in candidates:
        sid=item['sample_id'];record=records[sid]
        context_hash=hashlib.sha256(record['context'].encode()).hexdigest()
        if context_hash!=item['source_context_sha256']:raise ValueError(f'Original article changed: {sid}')
        progress.set(detail=f'checking Llama tokenizer: {sid}')
        lengths[sid]=len(tokenizers['llama'].encode(record['context'],add_special_tokens=False,verbose=False))
        progress.advance()
    selected=eligible_articles(candidates,lengths,a.limit)
    old_by={(r['sample_id'],r['target_seq_len']):r for r in baseline}
    selected_ids=[r['sample_id'] for r in selected]
    identities=[];outputs={key:[] for key in MODELS}
    for rank,item in enumerate(selected):
        sid=item['sample_id'];record=records[sid]
        counts={MODELS['qwen35'][0]:item['context_tokens_by_tokenizer'][MODELS['qwen35'][0]],MODELS['llama'][0]:lengths[sid]}
        identities.append(dict(sample_id=sid,source_context_sha256=item['source_context_sha256'],context_tokens_by_tokenizer=counts))
        for key,(model,rev) in MODELS.items():
            progress.set(detail=f'tokenizing prompt {rank+1}/{len(selected)} for {key}')
            full=tokenizers[key].encode(TEMPLATE.format(**record),add_special_tokens=False,verbose=False)
            for s in LENGTHS:
                original=old_by[(sid,min(s,32768))]
                ids=full[-s:]
                if len(ids)!=s:raise ValueError(f'Insufficient prompt tokens: {sid} S={s}')
                if key=='qwen35' and s<65536 and token_hash(ids)!=original['prompt_sha256']:
                    raise ValueError('Qwen short-context tokenization no longer matches measured baseline')
                row=dict(original,dataset='LongBench-v2-long64k',tokenizer_id=model,tokenizer_revision=rev,
                         eligibility_tokenizer_revisions=dict(MODELS.values()),context_tokens_by_tokenizer=counts,
                         minimum_context_tokens=65537,token_ids=ids,prompt_sha256=token_hash(ids),
                         original_tokens=len(full),truncated_tokens=len(full)-s,target_seq_len=s,
                         decode_token_id=ids[-1],prefill_tokens=s-1,decode_tokens=1,observed_kv_tokens=None,
                         samples_requested=len(selected),samples_available=len(selected),balanced_cohort_size=len(selected),
                         cohort_rank=rank,balanced_cohort=True,status='ok',
                         selection_policy='same_eligible_old_article_ids_all_lengths_both_models; context_gt_65536')
                outputs[key].append(row)
    out.mkdir(parents=True)
    for key,rows in outputs.items():write_jsonl(out/f'{key}.jsonl',rows)
    plan=dict(protocol='same_old_articles_64k_v1',baseline_run=str(old),dataset_revision=DATASET_REVISION,
              dataset_asset_sha256=audit['dataset_asset_sha256'],models=MODELS,minimum_context_tokens=65537,
              sample_count=len(selected),sample_ids=selected_ids,articles=identities,lengths=LENGTHS,
              excluded_old_sample_ids=[r['sample_id'] for r in audit['articles'] if r['sample_id'] not in selected_ids],
              source_hashes={str(path):sha256_file(path) for path in [old_manifest,old_audit]},
              manifest_hashes={key:sha256_file(out/f'{key}.jsonl') for key in MODELS},development_limit=a.limit)
    (out/'selection.json').write_text(json.dumps(plan,indent=2)+'\n')
    progress.finish(f'{len(selected)} shared articles; every context >64K in both tokenizers')
    print(json.dumps(dict(outdir=str(out),samples=len(selected),excluded=plan['excluded_old_sample_ids']),indent=2))


if __name__=='__main__':main()
