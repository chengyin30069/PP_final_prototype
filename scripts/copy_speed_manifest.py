"""Validate and copy a preselected fixed workload into a new measured run."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import read_jsonl,write_jsonl,check_output,sha256_file
from flashdecoding.capture import validate_manifest_row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True);p.add_argument('--out',required=True)
    p.add_argument('--model',required=True);p.add_argument('--revision',required=True)
    p.add_argument('--seq-lens',nargs='+',type=int,required=True)
    p.add_argument('--samples',type=int,required=True);p.add_argument('--overwrite',action='store_true')
    a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r['target_seq_len'] in a.seq_lens]
    sets=[]
    for s in a.seq_lens:
        group=[r for r in rows if r['target_seq_len']==s]
        if len(group)!=a.samples or len({r['sample_id'] for r in group})!=a.samples:raise ValueError('Incomplete fixed article pool')
        sets.append({r['sample_id'] for r in group})
        for r in group:
            validate_manifest_row(r)
            if r['tokenizer_id']!=a.model or r['tokenizer_revision']!=a.revision:raise ValueError('Model/tokenizer mismatch')
            if min(r['context_tokens_by_tokenizer'].values())<65537:raise ValueError('Article is not >64K in both tokenizers')
    if any(s!=sets[0] for s in sets):raise ValueError('Article identities change across lengths')
    write_jsonl(a.out,sorted(rows,key=lambda r:(r['target_seq_len'],r['cohort_rank'])),a.overwrite)
    audit=dict(samples=a.samples,same_articles_at_every_length=True,minimum_context_tokens=65537,
               sample_ids=sorted(sets[0]),source_manifest=str(Path(a.input).resolve()),source_sha256=sha256_file(a.input),
               manifest_sha256=sha256_file(a.out))
    check_output(Path(a.out).with_suffix('.selection.json'),a.overwrite).write_text(json.dumps(audit,indent=2)+'\n')


if __name__=='__main__':main()
