"""Evaluate actual A/B/C/D decode paths, with resumable per-item checkpoints."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import sha256_file,token_hash
from flashdecoding.progress import Progress

ROOT=Path(__file__).resolve().parents[1]


def atomic_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def main():
    import torch
    from flashdecoding.models import load_model,full_attention_layers,head_dim
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from torch._dynamo.utils import counters
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from flashdecoding.llm import DecodeRunner
    from flashdecoding.ops import call_count
    from flashdecoding.quality import (PROTOCOL_VERSION,ppl_windows,mmlu_prompt,encode_choices,prefix_cache,
        fork_cache,score_ppl_window,score_mmlu,read_checkpoint,summarize_quality)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',required=True)
    p.add_argument('--task',choices=['ppl','mmlu'],required=True)
    p.add_argument('--variants',nargs='+',choices=list('ABCD'),default=list('ABCD'))
    p.add_argument('--ppl-context',type=int,default=2048)
    p.add_argument('--ppl-stride',type=int,default=512)
    p.add_argument('--mmlu-shots',type=int,choices=[0,5],default=5)
    p.add_argument('--n-split',type=int,default=16)
    p.add_argument('--outdir',required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.n_split<1:p.error('--n-split must be positive')
    variants=list(dict.fromkeys(a.variants))
    prepared=Path(a.prepared).resolve();data=json.loads(prepared.read_text());out=Path(a.outdir).resolve()
    if out.exists() and not a.resume:p.error('Output exists; use --resume or a new directory')
    out.mkdir(parents=True,exist_ok=True);meta=out/'metadata.json';checkpoint=out/'items.jsonl'
    sources=[ROOT/'benchmarks/evaluate_quality.py',*sorted((ROOT/'flashdecoding').glob('*.py')),*sorted((ROOT/'csrc').glob('*'))]
    config=dict(protocol_version=PROTOCOL_VERSION,prepared_sha256=sha256_file(prepared),task=a.task,variants=variants,
                ppl_context=a.ppl_context,ppl_stride=a.ppl_stride,mmlu_shots=a.mmlu_shots,n_split=a.n_split,
                source_hashes={str(path.relative_to(ROOT)):sha256_file(path) for path in sources if path.is_file()})
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if a.resume:
        if not meta.exists() or json.loads(meta.read_text())['fingerprint']!=fingerprint:
            p.error('Checkpoint protocol, input or source changed; use a new output directory')
        metadata=json.loads(meta.read_text())
    else:
        metadata=dict(config=config,fingerprint=fingerprint,model=data['model'],model_revision=data['model_revision'],
                      numerical_gate=False,prefill_backend='sdpa_efficient',dtype='fp16',backend_proofs={})
        atomic_json(meta,metadata)
    if a.task=='ppl':
        tokens=data['ppl']['token_ids']
        items=[dict(w,item_id=f'{w["begin"]}:{w["end"]}') for w in ppl_windows(len(tokens),a.ppl_context,a.ppl_stride)]
        expected_tokens=len(tokens)-1;scope_full=data['ppl']['full_test']
        units={r['item_id']:r['token_count'] for r in items}
    else:
        items=data['mmlu']['test'];expected_tokens=None;scope_full=data['mmlu']['full_test']
        units={r['item_id']:1 for r in items}
    if not items:p.error('No evaluation items')
    rows=read_checkpoint(checkpoint) if a.resume else []
    done={}
    for row in rows:
        key=(row['item_id'],row['variant'])
        if row.get('task')!=a.task or row['item_id'] not in units or row['variant'] not in variants or key in done:
            raise ValueError('Unexpected/duplicate checkpoint item')
        done[key]=row
    # Rewriting valid rows removes a possible final torn append before resuming.
    with checkpoint.open('w') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    total=len(variants)*sum(units.values());completed=sum(units[key[0]] for key in done)
    progress=Progress(total,unit='scored tokens' if a.task=='ppl' else 'questions',label=a.task)
    progress.set(completed,detail='loading model / restoring checkpoint')
    def save_summary(runners=None):
        summary=summarize_quality(list(done.values()),a.task,variants,len(items),expected_tokens)
        payload=dict(task=a.task,full_test=scope_full,protocol=config,results=summary,
                     complete=all(v['status']=='ok' for v in summary.values()))
        atomic_json(out/'summary.json',payload)
        flat=[dict(task=a.task,full_test=scope_full,**{k:v for k,v in row.items() if k!='subjects'}) for row in summary.values()]
        with (out/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
        if a.task=='mmlu':
            with (out/'subjects.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['variant','subject','correct','count','accuracy']);writer.writeheader()
                for variant,result in summary.items():
                    for subject,score in result['subjects'].items():writer.writerow(dict(variant=variant,subject=subject,**score))
        if runners:
            metadata['compile_reports']={v:r.tracker.report() for v,r in runners.items()}
        metadata.update(completed_items=len(done),expected_items=len(items)*len(variants),complete=payload['complete'])
        atomic_json(meta,metadata)
        return payload['complete']
    if completed==total:
        save_summary();progress.finish('checkpoint already complete');return
    target=os.environ.get('FLASHDECODING_GPU', 'Tesla T4')
    if torch.cuda.get_device_name()!=target:raise RuntimeError(f'Quality runner requires one {target}')
    torch.backends.cuda.matmul.allow_tf32=False
    torch._dynamo.reset();counters.clear();torch._dynamo.config.cache_size_limit=64
    model=load_model(data['model'],data['model_revision'])
    import transformers
    metadata['environment']=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES',''))
    metadata['attention_scope']=dict(full_attention_layer_indices=full_attention_layers(model.config),
        custom_replaces='full_attention_only',linear_attention_layers_preserved=model.config.num_hidden_layers-len(full_attention_layers(model.config)))
    if model.config.model_type=='qwen3_5_text':torch._dynamo.config.cache_size_limit=256
    tokenizer=AutoTokenizer.from_pretrained(data['model'],revision=data['tokenizer_revision']) if a.task=='mmlu' else None
    runners={v:DecodeRunner(model,v in 'BD',v in 'CD',a.n_split) for v in variants}
    verified=set()
    try:
        with checkpoint.open('a') as sink,torch.inference_mode(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            for item_index,item in enumerate(items):
                pending=[v for v in variants if (item['item_id'],v) not in done]
                if not pending:continue
                if a.task=='ppl':
                    ids=torch.tensor([tokens[item['begin']:item['end']]],device='cuda')
                    prefix=item['target_begin']-item['begin']-1
                    first_position=prefix;first_token=ids[:,prefix:prefix+1];continuations=None
                else:
                    prompt=mmlu_prompt(item,data['mmlu']['dev'],a.mmlu_shots)
                    encoded,continuations=encode_choices(tokenizer,prompt)
                    ids=torch.tensor([encoded],device='cuda');prefix=ids.shape[1]-1
                    first_position=prefix;first_token=ids[:,-1:]
                if ids.shape[1]>model.config.max_position_embeddings:raise ValueError('Quality item exceeds model position limit; no silent truncation')
                input_hash=token_hash(ids[0].tolist());cache=prefix_cache(model,ids,prefix)
                for variant in pending:
                    label=f'{variant} {a.task} item {item_index+1}/{len(items)}'+(' '+item['subject'] if a.task=='mmlu' else '')
                    progress.set(completed,detail=label);runner=runners[variant]
                    # Prove the path once per process/variant, outside scoring.
                    if variant not in verified:
                        pos=torch.tensor([[first_position]],device='cuda')
                        runner.step(first_token,fork_cache(cache),pos)
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                            runner.step(first_token,fork_cache(cache),pos)
                        proof=sorted({event.key for event in prof.key_averages()})
                        required='attention_kernel' if variant in 'BD' else '_efficient_attention_forward'
                        if not any(required in name or (variant in 'BD' and 'attention_runtime_kernel' in name) for name in proof):raise RuntimeError(f'{variant} backend proof missing')
                        metadata['backend_proofs'][variant]=proof;verified.add(variant)
                    before=call_count();started=time.monotonic()
                    if a.task=='ppl':
                        result=score_ppl_window(runner,ids,item,fork_cache(cache),
                            progress_callback=lambda n:progress.set(completed+n,detail=label+f' token {n}/{item["token_count"]}'))
                        if not math.isfinite(result['nll_sum']):raise ValueError('Nonfinite perplexity loss')
                        row=dict(result,window_begin=item['begin'],window_end=item['end'],target_begin=item['target_begin'])
                    else:
                        row=score_mmlu(runner,ids,continuations,fork_cache(cache))
                        row.update(subject=item['subject'],gold_answer=item['answer'],correct=row['predicted_answer']==item['answer'])
                    calls=call_count()-before;report=runner.tracker.report()
                    if variant in 'BD' and calls!=len(full_attention_layers(model.config))*row['decode_steps']:
                        raise RuntimeError('Custom attention did not execute in every scored decoder layer')
                    if runner.compiled and (not report['compile_graph_count'] or report['compile_graph_breaks']):
                        raise RuntimeError('Quality compile path missing or graph break observed')
                    if variant=='D' and not report['compile_custom_op_nodes']:raise RuntimeError('Compiled quality graph missing custom CUDA op')
                    row.update(task=a.task,item_id=item['item_id'],variant=variant,input_sha256=input_hash,
                               custom_op_calls=calls,elapsed_seconds=time.monotonic()-started)
                    sink.write(json.dumps(row)+'\n');sink.flush();done[(item['item_id'],variant)]=row
                    completed+=units[item['item_id']];progress.set(completed,detail=label+' saved')
                del cache,ids
    finally:save_summary(runners)
    progress.finish('quality evaluation complete')


if __name__=='__main__':main()
