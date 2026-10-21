"""Pin and prepare WikiText-2 test and original 57-subject MMLU dev/test."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output,sha256_file,token_hash
from flashdecoding.progress import Progress

WIKITEXT_REVISION='b08601e04326c79dfdd32d625aee71d232d685c3'
MMLU_REVISION='c30699e8356da336a370243923dbaf21066bb9fe'


def main():
    from huggingface_hub import HfApi,hf_hub_download
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--model-revision',default='989aa7980e4cf806f80c7fef2b1adb7bc71aa306')
    p.add_argument('--wikitext-revision',default=WIKITEXT_REVISION)
    p.add_argument('--mmlu-revision',default=MMLU_REVISION)
    p.add_argument('--ppl-max-scored-tokens',type=int,default=0,help='0 = entire test corpus; positive = explicit subset')
    p.add_argument('--mmlu-limit-per-subject',type=int,default=0,help='0 = complete test')
    p.add_argument('--mmlu-subjects',nargs='+')
    a=p.parse_args()
    if min(a.ppl_max_scored_tokens,a.mmlu_limit_per_subject)<0:p.error('Limits must be nonnegative')
    dest=check_output(a.out,a.overwrite);progress=Progress(4,label='prepare quality',unit='assets/tokenization')
    api=HfApi();model_sha=api.repo_info(a.model,revision=a.model_revision).sha
    tok=AutoTokenizer.from_pretrained(a.model,revision=model_sha)
    sources=[]
    def load(repo,revision,name):
        sha=api.repo_info(repo,repo_type='dataset',revision=revision).sha
        path=hf_hub_download(repo,name,repo_type='dataset',revision=sha)
        sources.append(dict(repo=repo,revision=sha,file=name,sha256=sha256_file(path)))
        return pq.read_table(path).to_pylist()
    wiki=load('Salesforce/wikitext',a.wikitext_revision,'wikitext-2-raw-v1/test-00000-of-00001.parquet')
    progress.advance(detail='WikiText-2 test downloaded')
    text='\n\n'.join(r['text'] for r in wiki);ids=tok.encode(text,add_special_tokens=False,verbose=False)
    original_count=len(ids)
    if a.ppl_max_scored_tokens:ids=ids[:a.ppl_max_scored_tokens+1]
    progress.advance(detail=f'tokenized WikiText-2: {len(ids)} tokens')
    dev=load('cais/mmlu',a.mmlu_revision,'all/dev-00000-of-00001.parquet')
    test=load('cais/mmlu',a.mmlu_revision,'all/test-00000-of-00001.parquet')
    subjects=sorted({r['subject'] for r in test})
    if len(subjects)!=57:raise ValueError(f'Expected 57 MMLU subjects, got {len(subjects)}')
    progress.advance(detail=f'MMLU downloaded: {len(test)} test questions / 57 subjects')
    if a.mmlu_subjects and not set(a.mmlu_subjects)<=set(subjects):p.error('Unknown MMLU subject')
    chosen=[];counts={}
    for i,row in enumerate(test):
        subject=row['subject']
        if a.mmlu_subjects and subject not in a.mmlu_subjects:continue
        if a.mmlu_limit_per_subject and counts.get(subject,0)>=a.mmlu_limit_per_subject:continue
        chosen.append(dict(row,item_id=f'{subject}:{i}'));counts[subject]=counts.get(subject,0)+1
    payload=dict(protocol_version=1,model=a.model,model_revision=model_sha,tokenizer_revision=model_sha,
        sources=sources,config={k:v for k,v in vars(a).items() if k not in ['out','overwrite']},
        ppl=dict(dataset='Salesforce/wikitext',subset='wikitext-2-raw-v1',split='test',join='\\n\\n',
                 add_special_tokens=False,full_test=len(ids)==original_count,original_token_count=original_count,
                 token_ids=ids,token_ids_sha256=token_hash(ids)),
        mmlu=dict(dataset='cais/mmlu',split='test',dev_split='dev',original_test_count=len(test),subjects=subjects,
                  full_test=len(chosen)==len(test),test=chosen,dev=dev,fewshot_policy='first subject dev examples in source order'))
    dest.write_text(json.dumps(payload,ensure_ascii=False)+'\n');progress.finish(f'prepared {dest}')


if __name__=='__main__':main()
