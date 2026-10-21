"""Qwen3.5 text decode; preserve DeltaNet, Q/K norm, partial RoPE and output gate."""
import torch
import torch.nn.functional as F
from .ops import decode
from .compile import CompileTracker


@torch.library.custom_op('flashdecoding::qwen35_conv',mutates_args=(),device_types='cuda')
def qwen35_conv(x:torch.Tensor,weight:torch.Tensor,bias:torch.Tensor | None,state:torch.Tensor | None)->tuple[torch.Tensor,torch.Tensor]:
    # Keep the same PyTorch convolution in eager/compiled variants. PyTorch
    # 2.5 Inductor predicts an incorrect output stride for grouped conv1d.
    width=weight.shape[-1];length=x.shape[-1]
    if state is None:
        new_state=F.pad(x,(width-length,0))
        out=F.silu(F.conv1d(x,weight,bias,padding=width-1,groups=x.shape[1])[:,:,:length])
    else:
        joined=torch.cat((state,x),dim=-1).to(weight.dtype)
        new_state=joined[:,:,-width:].to(state.dtype).clone()
        out=F.silu(F.conv1d(joined,weight,bias,groups=x.shape[1])[:,:,-length:]).to(x.dtype)
    return out,new_state


@qwen35_conv.register_fake
def _conv_fake(x,weight,bias,state):
    new_state=torch.empty((x.shape[0],x.shape[1],weight.shape[-1]),device=x.device,dtype=x.dtype if state is None else state.dtype)
    return torch.empty_like(x),new_state


def full_layer_step(hidden,cos,sin,k,v,layer,backend,n_split):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb,repeat_kv
    residual=hidden;x=layer.input_layernorm(hidden);attn=layer.self_attn
    shape=x.shape[:-1];heads_shape=(*shape,-1,attn.head_dim)
    q,gate=attn.q_proj(x).view(*shape,-1,attn.head_dim*2).chunk(2,dim=-1)
    gate=gate.reshape(*shape,-1)
    q=attn.q_norm(q.reshape(heads_shape)).transpose(1,2)
    new_k=attn.k_norm(attn.k_proj(x).view(heads_shape)).transpose(1,2)
    new_v=attn.v_proj(x).view(heads_shape).transpose(1,2)
    q,new_k=apply_rotary_pos_emb(q,new_k,cos,sin)
    k=new_k if k is None else torch.cat((k,new_k),dim=2)
    v=new_v if v is None else torch.cat((v,new_v),dim=2)
    if backend=='custom':out=decode(q.contiguous(),k.contiguous(),v.contiguous(),n_split)
    else:out=F.scaled_dot_product_attention(q,repeat_kv(k,attn.num_key_value_groups),repeat_kv(v,attn.num_key_value_groups),dropout_p=0.0,is_causal=False)
    out=out.transpose(1,2).reshape(*shape,-1).contiguous()*torch.sigmoid(gate)
    hidden=residual+attn.o_proj(out)
    return hidden+layer.mlp(layer.post_attention_layernorm(hidden)),k,v


def linear_layer_step(hidden,conv_state,recurrent_state,layer):
    # Functional cache boundary: use the official DeltaNet projections/rules,
    # returning new state rather than mutating cache lists inside torch.compile.
    residual=hidden;x=layer.input_layernorm(hidden);attn=layer.linear_attn
    batch,length,_=x.shape
    mixed=attn.in_proj_qkv(x).transpose(1,2)
    z=attn.in_proj_z(x).reshape(batch,length,-1,attn.head_v_dim)
    b=attn.in_proj_b(x);a=attn.in_proj_a(x)
    mixed,new_conv=qwen35_conv(mixed,attn.conv1d.weight,attn.conv1d.bias,conv_state)
    q,k,v=torch.split(mixed.transpose(1,2),[attn.key_dim,attn.key_dim,attn.value_dim],dim=-1)
    q=q.reshape(batch,length,-1,attn.head_k_dim);k=k.reshape(batch,length,-1,attn.head_k_dim)
    v=v.reshape(batch,length,-1,attn.head_v_dim)
    beta=b.sigmoid();g=-attn.A_log.float().exp()*F.softplus(a.float()+attn.dt_bias)
    if attn.num_v_heads//attn.num_k_heads>1:
        q=q.repeat_interleave(attn.num_v_heads//attn.num_k_heads,dim=2)
        k=k.repeat_interleave(attn.num_v_heads//attn.num_k_heads,dim=2)
    rule=attn.chunk_gated_delta_rule if conv_state is None else attn.recurrent_gated_delta_rule
    out,new_recurrent=rule(q,k,v,g=g,beta=beta,initial_state=recurrent_state,
        output_final_state=True,use_qk_l2norm_in_kernel=True)
    out=attn.norm(out.reshape(-1,attn.head_v_dim),z.reshape(-1,attn.head_v_dim))
    hidden=residual+attn.out_proj(out.reshape(batch,length,-1))
    return hidden+layer.mlp(layer.post_attention_layernorm(hidden)),new_conv,new_recurrent


class Qwen35DecodeRunner:
    def __init__(self,model,custom=False,compiled=False,n_split=16):
        from .llm import output_step
        self.model=model;self.backend='custom' if custom else 'sdpa';self.n_split=n_split
        self.compiled=compiled;self.tracker=CompileTracker(inductor_options=dict(layout_optimization=False))
        self.layer_fn=self.tracker.wrap(full_layer_step) if compiled else full_layer_step
        self.linear_fn=self.tracker.wrap(linear_layer_step) if compiled else linear_layer_step
        self.output_fn=self.tracker.wrap(output_step) if compiled else output_step

    def step(self,token,cache,position):
        hidden=self.model.model.embed_tokens(token)
        cos,sin=self.model.model.rotary_emb(hidden,position)
        for i,layer in enumerate(self.model.model.layers):
            if layer.layer_type=='full_attention':
                hidden,k,v=self.layer_fn(hidden,cos,sin,cache.key_cache[i],cache.value_cache[i],layer,self.backend,self.n_split)
                cache.key_cache[i],cache.value_cache[i]=k,v
            else:
                hidden,conv,recurrent=self.linear_fn(hidden,cache.conv_states[i],cache.recurrent_states[i],layer)
                cache.conv_states[i],cache.recurrent_states[i]=conv,recurrent
        return self.output_fn(hidden,self.model.model.norm,self.model.lm_head)
