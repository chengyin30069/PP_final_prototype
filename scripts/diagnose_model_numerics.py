"""Reproduce a model gate failure and isolate it using identical layer inputs.

This is a diagnostic, not a benchmark: FP64 attention and shadow executions
must never supply performance metrics or silently replace the custom kernel.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from transformers import AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb,repeat_kv
from flashdecoding import flash_decode
from flashdecoding.io import check_output,read_jsonl,sha256_file,token_hash
from flashdecoding.llm import DecodeRunner,agreement,generation,prefill,reference_sequence,token_vector_metrics
from flashdecoding.progress import Progress

ROOT=Path(__file__).resolve().parents[1]


def fp64_attention(q,k,v,n_split=1):
    k=repeat_kv(k,q.shape[1]//k.shape[1])
    v=repeat_kv(v,q.shape[1]//v.shape[1])
    return ((q.double()@k.double().transpose(-1,-2)/math.sqrt(q.shape[-1])).softmax(-1)@v.double())


def comparison(actual,expected):
    result=agreement(actual,expected)
    per_token={}
    for name,x,y in [('hidden',actual[0],expected[0]),('logits',actual[1],expected[1])]:
        relative,cosine=token_vector_metrics(x,y)
        per_token[name+'_relative_l2']=relative[0].tolist()
        per_token[name+'_cosine']=cosine[0].tolist()
    result['per_token']=per_token
    return result


def tensor_metrics(actual,expected):
    actual=actual.double();expected=expected.double();diff=actual-expected
    return dict(max_abs=diff.abs().max().item(),rms=diff.square().mean().sqrt().item(),
                relative_l2=(diff.norm()/expected.norm().clamp_min(1e-12)).item(),
                bitwise_equal=torch.equal(actual,expected))


def trace(model,ids,inputs,token_index,runners,progress):
    """Each shadow receives the official layer's exact hidden/cache/position.

    Only the official model updates the live cache. Shadow concatenations are
    functional. Consequently this separates local operator error from error
    accumulated through earlier layers and decode tokens.
    """
    cache,_,_=prefill(model,ids[:,:-1])
    for i in range(token_index):
        model.model(input_ids=inputs[:,i:i+1],past_key_values=cache,use_cache=True,return_dict=True)
    layers=[];pending={}

    def before(layer,args,kwargs):
        h=args[0] if args else kwargs['hidden_states']
        cos,sin=kwargs['position_embeddings'];live=kwargs['past_key_value'];attn=layer.self_attn;i=attn.layer_idx
        k,v=live.key_cache[i],live.value_cache[i]
        row=dict(layer=i,shadow={})
        shadows={name:runner.layer_fn(h,cos,sin,k,v,layer,runner.backend,runner.n_split)
                 for name,runner in runners.items()}
        x=layer.input_layernorm(h);b,t,_=x.shape
        q=attn.q_proj(x).view(b,t,attn.num_heads,attn.head_dim).transpose(1,2)
        nk=attn.k_proj(x).view(b,t,attn.num_key_value_heads,attn.head_dim).transpose(1,2)
        nv=attn.v_proj(x).view(b,t,attn.num_key_value_heads,attn.head_dim).transpose(1,2)
        q,nk=apply_rotary_pos_emb(q,nk,cos,sin)
        k=torch.cat((k,nk),2);v=torch.cat((v,nv),2)
        oracle=fp64_attention(q,k,v)
        efficient=F.scaled_dot_product_attention(q,repeat_kv(k,attn.num_key_value_groups),
                                                 repeat_kv(v,attn.num_key_value_groups),is_causal=False)
        outputs=dict(custom_N1=flash_decode(q.contiguous(),k.contiguous(),v.contiguous(),1),
                     custom_N16=flash_decode(q.contiguous(),k.contiguous(),v.contiguous(),16),sdpa_efficient=efficient)
        row['attention']={name:dict(vs_fp64=tensor_metrics(out,oracle),
                                   vs_fp64_rounded=tensor_metrics(out,oracle.half()),
                                   vs_sdpa=tensor_metrics(out,efficient)) for name,out in outputs.items()}
        pending[i]=(row,shadows)

    def after(layer,args,kwargs,output):
        i=layer.self_attn.layer_idx;row,shadows=pending.pop(i);live=kwargs['past_key_value']
        for name,(h,k,v) in shadows.items():
            row['shadow'][name]=dict(hidden=tensor_metrics(h,output[0]),
                                    key=tensor_metrics(k,live.key_cache[i]),value=tensor_metrics(v,live.value_cache[i]))
        layers.append(row)
        progress.set(detail=f'same-input trace layer {i+1}/{len(model.model.layers)}')

    handles=[]
    try:
        for layer in model.model.layers:
            handles.extend([layer.register_forward_pre_hook(before,with_kwargs=True),
                            layer.register_forward_hook(after,with_kwargs=True)])
        model.model(input_ids=inputs[:,token_index:token_index+1],past_key_values=cache,use_cache=True,return_dict=True)
    finally:
        for handle in handles:handle.remove()
    return dict(token_index=token_index,layers=layers)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True)
    p.add_argument('--sample-key',required=True)
    p.add_argument('--seq-len',type=int,required=True)
    p.add_argument('--steps',type=int,default=128)
    p.add_argument('--trace-token',type=int,help='default: worst relative-L2 logits token in D')
    p.add_argument('--attention-oracle',action='store_true',help='also run FP64-attention/FP16-rest model and custom N=1')
    p.add_argument('--save-tensors',action='store_true',help='save CPU hidden/logits for future gate audits without GPU reruns')
    p.add_argument('--out',required=True)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--model-revision',default='989aa7980e4cf806f80c7fef2b1adb7bc71aa306')
    a=p.parse_args()
    if a.steps<1:p.error('--steps must be positive')
    if a.trace_token is not None and not 0<=a.trace_token<a.steps:p.error('--trace-token must be within the decode sequence')
    dest=check_output(a.out,a.overwrite)
    tensors_path=check_output(dest.with_suffix('.pt'),a.overwrite) if a.save_tensors else None
    case=next(r for r in read_jsonl(a.manifest) if r.get('sample_key')==a.sample_key and r['target_seq_len']==a.seq_len and r['status']=='ok')
    torch.backends.cuda.matmul.allow_tf32=False
    torch._dynamo.config.cache_size_limit=64
    progress=Progress(8 if a.attention_oracle else 6,unit='diagnostic stages',label='model numerics')
    progress.set(detail='loading model')
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.model_revision,torch_dtype=torch.float16,
                                             attn_implementation='sdpa').eval().cuda()
    if a.seq_len+a.steps-1>model.config.max_position_embeddings:p.error('Decode exceeds model position limit')
    ids=torch.tensor([case['token_ids']],device='cuda')
    report=dict(config=vars(a),pytorch_version=torch.__version__,gpu=torch.cuda.get_device_name(),
                manifest_sha256=sha256_file(a.manifest),source_hashes={name:sha256_file(ROOT/name) for name in
                ['flashdecoding/llm.py','flashdecoding/compile.py','csrc/kernels.cuh','csrc/attention_merge.cu','scripts/diagnose_model_numerics.py']},
                scope='one-sample numerical diagnosis; no performance claims',variants={})
    actual={};runners={}
    with torch.inference_mode(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        inputs,*expected=reference_sequence(model,ids,a.steps)
        report['reference_decode_input_ids']=inputs[0].tolist()
        report['reference_tokens_sha256']=token_hash(report['reference_decode_input_ids'])
        progress.advance(detail='official reference complete')
        for name in 'ABCD':
            progress.set(detail=f'{name} full model reproduction')
            runner=runners[name]=DecodeRunner(model,name in 'BD',name in 'CD',16)
            actual[name],_=generation(model,runner,ids,inputs)
            report['variants'][name]=comparison(actual[name],expected)
            progress.advance(detail=f'{name} valid={report["variants"][name]["valid"]}')
        worst=a.trace_token if a.trace_token is not None else max(range(a.steps),key=lambda i:report['variants']['D']['per_token']['logits_relative_l2'][i])
        report['same_input_trace']=trace(model,ids,inputs,worst,runners,progress)
        progress.advance(detail='same-input layer trace complete')
        if a.attention_oracle:
            actual['custom_N1'],_=generation(model,DecodeRunner(model,True,False,1),ids,inputs)
            report['custom_N1_vs_sdpa']=comparison(actual['custom_N1'],expected)
            progress.advance(detail='custom N=1 model complete')
            with patch('flashdecoding.llm.decode',lambda q,k,v,n:fp64_attention(q,k,v,n).half()):
                actual['fp64_attention'],_=generation(model,DecodeRunner(model,True,False,16),ids,inputs)
            report['fp64_attention_model_vs_sdpa']=comparison(actual['fp64_attention'],expected)
            report['vs_fp64_attention_model']={name:comparison(result,actual['fp64_attention']) for name,result in actual.items() if name!='fp64_attention'}
            progress.advance(detail='FP64-attention diagnostic complete')
    report['all_variants_pass_model_gate']=all(v['valid'] for v in report['variants'].values())
    dest.write_text(json.dumps(report,indent=2)+'\n')
    if tensors_path:torch.save(dict(reference=expected,variants=actual,ids=ids.cpu(),inputs=inputs.cpu()),tensors_path)
    progress.finish(f'diagnosis saved to {dest}')


if __name__=='__main__':main()
