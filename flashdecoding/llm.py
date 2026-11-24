"""Qwen2.5 full-attention inference with regional decode compilation.

Prefill always calls the original HF SDPA model. All four decode configurations
use identical functional DynamicCache semantics and differ only in attention
implementation and regional torch.compile. No padding/static-cache substitution.
"""
import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv
from .ops import decode
from .compile import CompileTracker


def generation_position_policy(config, context, steps, allow_extension=False):
    end=context+steps-1
    limit=config.max_position_embeddings
    excess=max(0,end-limit)
    if excess:
        if not allow_extension:
            raise ValueError(f'Generation KV length {end} exceeds native position limit {limit}; use --allow-position-extension explicitly for timing')
        if config.model_type!='qwen2' or getattr(config,'rope_scaling',None):
            raise ValueError('Position extension is only implemented for Qwen2 native default RoPE without scaling')
    return dict(native_position_limit=limit,requested_kv_tokens_end=end,
                position_extension_tokens=excess,
                position_limit_policy='native_default_rope_extrapolation' if excess else 'within_native_limit')


def layer_step(hidden,cos,sin,k,v,layer,backend,n_split,shared_read=False):
    residual=hidden
    x=layer.input_layernorm(hidden)
    attn=layer.self_attn
    batch,length,_=x.shape
    q=attn.q_proj(x).view(batch,length,attn.num_heads,attn.head_dim).transpose(1,2)
    new_k=attn.k_proj(x).view(batch,length,attn.num_key_value_heads,attn.head_dim).transpose(1,2)
    new_v=attn.v_proj(x).view(batch,length,attn.num_key_value_heads,attn.head_dim).transpose(1,2)
    q,new_k=apply_rotary_pos_emb(q,new_k,cos,sin)
    k=torch.cat((k,new_k),dim=2)
    v=torch.cat((v,new_v),dim=2)
    if backend=='custom':
        out=decode(q.contiguous(),k.contiguous(),v.contiguous(),n_split,shared_read)
    else:
        out=F.scaled_dot_product_attention(q,repeat_kv(k,attn.num_key_value_groups),
                                          repeat_kv(v,attn.num_key_value_groups),dropout_p=0.0,is_causal=False)
    out=out.transpose(1,2).contiguous().reshape(batch,length,-1)
    hidden=residual+attn.o_proj(out)
    hidden=hidden+layer.mlp(layer.post_attention_layernorm(hidden))
    return hidden,k,v


def output_step(hidden,norm,lm_head):
    hidden=norm(hidden)
    return hidden,lm_head(hidden)


class DecodeRunner:
    def __new__(cls,model,custom=False,compiled=False,n_split=16,*,shared_read=False):
        if model.config.model_type=='qwen3_5_text':
            from .qwen35 import Qwen35DecodeRunner
            return Qwen35DecodeRunner(model,custom,compiled,n_split,shared_read=shared_read)
        return super().__new__(cls)

    def __init__(self,model,custom=False,compiled=False,n_split=16,*,shared_read=False):
        if model.config.model_type not in ['qwen2','llama'] or getattr(model.config,'use_sliding_window',False):
            raise ValueError('Only full-attention Qwen2/Qwen2.5 and Llama supported')
        self.model=model
        self.backend='custom' if custom else 'sdpa'
        self.n_split=n_split
        self.shared_read=shared_read
        self.compiled=compiled
        self.tracker=CompileTracker()
        self.layer_fn=self.tracker.wrap(layer_step) if compiled else layer_step
        self.output_fn=self.tracker.wrap(output_step) if compiled else output_step

    def step(self,token,cache,position):
        hidden=self.model.model.embed_tokens(token)
        cos,sin=self.model.model.rotary_emb(hidden,position)
        for i,layer in enumerate(self.model.model.layers):
            hidden,k,v=self.layer_fn(hidden,cos,sin,cache.key_cache[i],cache.value_cache[i],
                                     layer,self.backend,self.n_split,self.shared_read)
            cache.key_cache[i],cache.value_cache[i]=k,v
        # DynamicCache's seen-token metadata must agree with its tensor lengths.
        cache._seen_tokens=cache.key_cache[0].shape[2]
        return self.output_fn(hidden,self.model.model.norm,self.model.lm_head)


@torch.inference_mode()
def prefill(model,ids):
    from .models import new_cache
    cache=new_cache(model)
    output=model.model(input_ids=ids,past_key_values=cache,use_cache=True,return_dict=True)
    hidden=output.last_hidden_state[:,-1:]
    return cache,hidden,None


@torch.inference_mode()
def reference_sequence(model,ids,steps,progress_callback=None,collect_outputs=True):
    """Untimed HF reference: S-1 prefill, last prompt token then greedy tokens."""
    cache,_,_=prefill(model,ids[:,:-1])
    token=ids[:,-1:]
    inputs=[];hidden=[];logits=[];predictions=[]
    for i in range(steps):
        inputs.append(token.clone())
        output=model.model(input_ids=token,past_key_values=cache,use_cache=True,return_dict=True)
        h=output.last_hidden_state
        l=model.lm_head(h)
        token=l[:,-1].argmax(dim=-1,keepdim=True)
        if collect_outputs:
            hidden.append(h.cpu());logits.append(l.cpu())
        predictions.append(token.cpu())
        if progress_callback and ((i+1)%16==0 or i+1==steps):progress_callback(i+1,steps)
    return (torch.cat(inputs,dim=1),torch.cat(hidden,dim=1) if collect_outputs else None,
            torch.cat(logits,dim=1) if collect_outputs else None,torch.cat(predictions,dim=1))


@torch.inference_mode()
def generation(model,runner,ids,inputs,collect_outputs=True):
    """Timed model-only teacher-forced generation, excluding tokenization/H2D.

    The first attended KV length is S and the final is S+G-1. Hidden states,
    logits and argmax are computed at every step, with EOS stopping disabled.
    """
    import time
    steps=inputs.shape[1]
    tokens=[inputs[:,i:i+1].contiguous() for i in range(steps)]
    positions=[torch.tensor([[ids.shape[1]-1+i]],device=ids.device) for i in range(steps)]
    events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
    torch.cuda.synchronize();wall=time.perf_counter()
    events[0].record()
    cache,_,_=prefill(model,ids[:,:-1])
    events[1].record()
    hidden=[];logits=[];predictions=[]
    for i in range(steps):
        h,l=runner.step(tokens[i],cache,positions[i])
        p=l[:,-1].argmax(dim=-1,keepdim=True)
        if collect_outputs:
            hidden.append(h);logits.append(l)
        predictions.append(p)
        if i==0:events[2].record()
    events[3].record();events[3].synchronize()
    wall_ms=(time.perf_counter()-wall)*1000
    prefill_ms=events[0].elapsed_time(events[1])
    decode_ms=events[1].elapsed_time(events[3])
    metrics=dict(prefill_latency_ms=prefill_ms,decode_latency_ms=decode_ms,
                 decode_ms_per_token=decode_ms/steps,tokens_per_second=steps*1000/decode_ms,
                 ttft_ms=events[0].elapsed_time(events[2]),e2e_latency_ms=events[0].elapsed_time(events[3]),
                 e2e_wall_ms=wall_ms,kv_tokens_start=ids.shape[1],kv_tokens_end=cache.get_seq_length())
    return (torch.cat(hidden,dim=1).cpu() if collect_outputs else None,
            torch.cat(logits,dim=1).cpu() if collect_outputs else None,torch.cat(predictions,dim=1).cpu()),metrics


def token_vector_metrics(actual,expected):
    """Per-token diagnostics in FP64 on CPU, outside model timing.

    Vocabulary-sized FP32 norm/dot reductions can noticeably underestimate
    cosine similarity, even for identical vectors. Do not use model precision
    for the reduction that decides whether model precision is acceptable.
    """
    if actual.shape!=expected.shape:raise ValueError('Sanity gate tensor shape mismatch')
    x=actual.to(device='cpu',dtype=torch.float64)
    reference=expected.to(device='cpu',dtype=torch.float64)
    reference_norm=torch.linalg.vector_norm(reference,dim=-1)
    actual_norm=torch.linalg.vector_norm(x,dim=-1)
    relative=torch.linalg.vector_norm(x-reference,dim=-1)/reference_norm.clamp_min(1e-12)
    cosine=((x*reference).sum(dim=-1)/(actual_norm*reference_norm).clamp_min(1e-24)).clamp(-1,1)
    cosine=torch.where((reference_norm==0)&(actual_norm==0),torch.ones_like(cosine),cosine)
    return relative,cosine


def agreement(actual,expected,nrmse_tol=.005,cosine_min=.9999):
    h,l,p=actual;rh,rl,rp=expected
    hd=(h.float()-rh.float()).abs();ld=(l.float()-rl.float()).abs()
    def normalized(x,reference):
        relative,cosine=token_vector_metrics(x,reference)
        return relative.max().item(),cosine.min().item()
    hr,hc=normalized(h,rh);lr,lc=normalized(l,rl)
    finite=bool(torch.isfinite(h).all() and torch.isfinite(l).all() and torch.isfinite(rh).all() and torch.isfinite(rl).all())
    valid=finite and max(hr,lr)<=nrmse_tol and min(hc,lc)>=cosine_min
    failed=[]
    if not finite:failed.append('nonfinite')
    for name,value,passed in [('hidden_relative_l2_max',hr,hr<=nrmse_tol),('logits_relative_l2_max',lr,lr<=nrmse_tol),
                              ('hidden_cosine_min',hc,hc>=cosine_min),('logits_cosine_min',lc,lc>=cosine_min)]:
        if not passed:failed.append(name)
    return dict(valid=bool(valid),hidden_max_abs_error=hd.max().item(),hidden_mean_abs_error=hd.mean().item(),
                logits_max_abs_error=ld.max().item(),logits_mean_abs_error=ld.mean().item(),
                hidden_relative_l2_max=hr,logits_relative_l2_max=lr,hidden_cosine_min=hc,logits_cosine_min=lc,
                nonfinite_count=int((~torch.isfinite(h)).sum()+(~torch.isfinite(l)).sum()),
                argmax_agreement=(p==rp).float().mean().item(),
                model_gate_failed_metrics='|'.join(failed),model_gate_reduction_dtype='float64')
