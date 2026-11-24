"""Shared quality protocols, scoring through the actual decode implementation."""
import json
import math
from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from .llm import prefill

LABELS='ABCD'
PROTOCOL_VERSION=1


def ppl_windows(length,context=2048,stride=512):
    if context<2 or not 1<=stride<context:raise ValueError('Require 1 <= stride < context')
    previous=0
    for begin in range(0,length,stride):
        end=min(begin+context,length);target_begin=max(1,previous)
        if end>target_begin:
            yield dict(begin=begin,end=end,target_begin=target_begin,token_count=end-target_begin)
        previous=end
        if end==length:break


def format_question(row,answer=False):
    text=row['question']+''.join(f'\n{label}. {choice}' for label,choice in zip(LABELS,row['choices']))+'\nAnswer:'
    return text+(f' {LABELS[row["answer"]]}\n\n' if answer else '')


def mmlu_prompt(row,dev,shots=5):
    examples=[r for r in dev if r['subject']==row['subject']]
    if len(examples)<shots:raise ValueError('Not enough subject dev examples for requested few-shot protocol')
    return ('The following are multiple choice questions (with answers) about '+row['subject'].replace('_',' ')+'.\n\n'
            +''.join(format_question(r,True) for r in examples[:shots])+format_question(row))


def encode_choices(tokenizer,prompt):
    context=tokenizer.encode(prompt,add_special_tokens=False)
    continuations=[]
    for label in LABELS:
        joint=tokenizer.encode(prompt+' '+label,add_special_tokens=False)
        if joint[:len(context)]!=context:raise ValueError('Choice tokenization changed the prompt boundary')
        continuation=joint[len(context):]
        if not continuation:raise ValueError('Empty choice continuation')
        continuations.append(continuation)
    return context,continuations


def empty_cache(model,device):
    from .models import new_cache,head_dim
    cache=new_cache(model);c=model.config
    if c.model_type=='qwen3_5_text':return cache
    shape=(1,c.num_key_value_heads,0,head_dim(c))
    for i in range(c.num_hidden_layers):
        cache.update(torch.empty(shape,device=device,dtype=model.dtype),torch.empty(shape,device=device,dtype=model.dtype),i)
    return cache


def fork_cache(cache):
    # DecodeRunner replaces cache entries using torch.cat; it never mutates the
    # underlying K/V tensors. Separate lists therefore suffice for branching.
    if hasattr(cache,'conv_states'):
        import copy
        result=copy.copy(cache)
        result.key_cache=list(cache.key_cache);result.value_cache=list(cache.value_cache)
        if hasattr(cache,'key_storage'):
            result.key_storage=[None]*len(cache)
            result.value_storage=[None]*len(cache)
        # DeltaNet mutates convolution state in place; branches must own it.
        result.conv_states=[x.clone() if x is not None else None for x in cache.conv_states]
        result.recurrent_states=[x.clone() if x is not None else None for x in cache.recurrent_states]
        return result
    result=DynamicCache()
    result.key_cache=list(cache.key_cache);result.value_cache=list(cache.value_cache)
    result._seen_tokens=cache._seen_tokens
    return result


@torch.inference_mode()
def prefix_cache(model,ids,length):
    return prefill(model,ids[:,:length])[0] if length else empty_cache(model,ids.device)


@torch.inference_mode()
def score_ppl_window(runner,ids,window,cache,progress_callback=None):
    first=window['target_begin']-window['begin']
    count=window['token_count'];loss=torch.zeros((),device=ids.device,dtype=torch.float64)
    positions=torch.arange(first-1,first+count-1,device=ids.device).reshape(1,-1)
    for i in range(count):
        position=first-1+i
        _,logits=runner.step(ids[:,position:position+1],cache,positions[:,i:i+1])
        loss.add_(F.cross_entropy(logits[:,-1].float(),ids[:,position+1],reduction='sum').double())
        if progress_callback and ((i+1)%16==0 or i+1==count):progress_callback(i+1)
    return dict(nll_sum=loss.item(),token_count=count,decode_steps=count)


@torch.inference_mode()
def score_mmlu(runner,ids,continuations,cache):
    position=ids.shape[1]-1
    _,logits=runner.step(ids[:,-1:],cache,torch.tensor([[position]],device=ids.device))
    first=logits[:,-1].float().log_softmax(-1);scores=[];steps=1
    for continuation in continuations:
        score=first[0,continuation[0]]
        branch=fork_cache(cache)
        for i in range(1,len(continuation)):
            token=torch.tensor([[continuation[i-1]]],device=ids.device)
            _,next_logits=runner.step(token,branch,torch.tensor([[position+i]],device=ids.device))
            score=score+next_logits[0,-1].float().log_softmax(-1)[continuation[i]];steps+=1
        scores.append(score)
    values=torch.stack(scores).cpu().tolist()
    if not all(math.isfinite(x) for x in values):raise ValueError('Nonfinite MMLU likelihood')
    return dict(choice_log_likelihoods=values,predicted_answer=max(range(4),key=lambda i:values[i]),decode_steps=steps)


def read_checkpoint(path):
    """Recover only a final torn append; interior corruption is an error."""
    path=Path(path)
    if not path.exists():return []
    lines=path.read_bytes().splitlines(keepends=True);rows=[]
    for i,line in enumerate(lines):
        try:row=json.loads(line)
        except (ValueError,UnicodeDecodeError):
            if i==len(lines)-1 and not line.endswith(b'\n'):break
            raise ValueError(f'Corrupt checkpoint line {i+1}')
        rows.append(row)
    return rows


def summarize_quality(rows,task,variants,expected_count,expected_tokens=None):
    result={}
    for variant in variants:
        selected=[r for r in rows if r['variant']==variant]
        complete=len(selected)==expected_count
        summary=dict(variant=variant,status='ok' if complete else 'incomplete',completed_items=len(selected),expected_items=expected_count)
        if task=='ppl':
            tokens=sum(r['token_count'] for r in selected);nll=math.fsum(r['nll_sum'] for r in selected)
            complete=complete and tokens==expected_tokens
            summary.update(status='ok' if complete else 'incomplete',token_count=tokens,expected_tokens=expected_tokens,
                           nll_sum=nll,perplexity=math.exp(nll/tokens) if complete and tokens else None)
        else:
            counts=Counter(r['subject'] for r in selected)
            correct=Counter(r['subject'] for r in selected if r['correct'])
            summary.update(correct=sum(correct.values()),accuracy=sum(correct.values())/len(selected) if complete and selected else None,
                subjects={subject:dict(correct=correct[subject],count=count,accuracy=correct[subject]/count) for subject,count in sorted(counts.items())})
        result[variant]=summary
    return result
