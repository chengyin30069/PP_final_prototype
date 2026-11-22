"""Version-pinned Qwen2.5 capture at the post-RoPE SDPA call boundary.

The temporary SDPA interception is scoped to a single model/layer and restored
in finally. This utility is single-threaded; it does not replace model attention.
"""
import contextlib
import hashlib
import torch
import torch.nn.functional as F
from .io import token_hash
from .reference import attention_reference, error_metrics


def validate_manifest_row(row):
    if row.get('status') != 'ok':
        raise ValueError(row.get('skip_reason','Capture requires a usable sample'))
    if not row.get('sample_id'):
        raise ValueError('Capture requires an official sample ID')
    ids = row['token_ids']
    if len(ids) != row['target_seq_len'] or token_hash(ids) != row['prompt_sha256']:
        raise ValueError('Manifest token IDs do not match target/hash')
    if row['prefill_tokens'] != len(ids)-1 or row['decode_tokens'] != 1:
        raise ValueError('Only S-1 prefill plus last-prompt-token decode is supported')
    if row['decode_token_id'] != ids[-1]:
        raise ValueError('Decode token differs from saved prompt')


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def resolve_layer(config, layer):
    from .models import full_attention_layers
    eligible=full_attention_layers(config)
    if hasattr(config,'layer_types'):
        if layer=='middle':return min(eligible,key=lambda i:abs(i-config.num_hidden_layers//2))
        if layer=='early':return eligible[0]
        if layer=='late':return eligible[-1]
        if int(layer) not in eligible:raise ValueError('Capture layer must be full_attention')
    if layer == 'middle':
        return config.num_hidden_layers // 2
    if layer == 'early':
        return 0
    if layer == 'late':
        return config.num_hidden_layers - 1
    result = int(layer)
    if not 0 <= result < config.num_hidden_layers:
        raise ValueError('Layer index out of range')
    return result


@contextlib.contextmanager
def capture_sdpa(attention, hkv, *, record_call=False):
    original = F.scaled_dot_product_attention
    state = dict(active=False, calls=0)
    def enter(module, args):
        state['active'] = True
    def leave(module, args, output):
        state['active'] = False
    def wrapped(q, k, v, *args, **kwargs):
        out = original(q, k, v, *args, **kwargs)
        if state['active'] and q.shape[-2] == 1:
            if args or kwargs.get('is_causal', False) or kwargs.get('dropout_p', 0):
                raise ValueError('Unexpected decode SDPA semantics')
            mask = kwargs.get('attn_mask')
            if mask is not None and not bool((mask if mask.dtype == torch.bool else mask == 0).all()):
                raise ValueError('Decode mask restricts tokens; unmasked kernel not equivalent')
            groups = q.shape[1] // hkv
            kg, vg = (k,v) if k.shape[1]==hkv else (k[:, ::groups],v[:, ::groups])
            if k.shape[1]!=hkv and (not torch.equal(kg.repeat_interleave(groups, dim=1), k) or not torch.equal(vg.repeat_interleave(groups, dim=1), v)):
                raise ValueError('Unexpected GQA repeat layout')
            state.update(q=q.detach().contiguous().clone(), k=kg.detach().contiguous().clone(),
                         v=vg.detach().contiguous().clone(), sdpa_output=out.detach().clone())
            if record_call:
                state['replay'] = lambda call=original: call(q, k, v, *args, **kwargs)
            state['calls'] += 1
        return out
    pre = attention.register_forward_pre_hook(enter)
    post = attention.register_forward_hook(leave)
    F.scaled_dot_product_attention = wrapped
    try:
        yield state
    finally:
        F.scaled_dot_product_attention = original
        pre.remove(); post.remove()


@torch.inference_mode()
def capture_prompt(model, row, layer, device,numerical_checks=True,allow_position_extension=False):
    from .models import new_cache,head_dim,full_attention_layers
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from . import flash_decode
    validate_manifest_row(row)
    config = model.config
    if config.model_type not in ['qwen2','qwen3_5_text','llama'] or getattr(config,'use_sliding_window',False):
        raise ValueError('Unsupported attention model architecture')
    from .llm import generation_position_policy
    position_policy = generation_position_policy(config,row['target_seq_len'],1,allow_position_extension)
    s = row['target_seq_len']
    d = head_dim(config)
    cache_bytes = 4*len(full_attention_layers(config))*config.num_key_value_heads*s*d
    temporary_bytes = 32*s*config.hidden_size + 4*s*config.intermediate_size
    estimated_additional_bytes = cache_bytes + temporary_bytes
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if estimated_additional_bytes > free_bytes*.9:
        raise MemoryError(f'conservative_capture_preflight: estimated additional {estimated_additional_bytes} bytes, free {free_bytes}')
    ids = torch.tensor([row['token_ids']], device=device)
    cache = new_cache(model)
    # Force and record a T4-supported official SDPA backend; avoid a silent
    # auto-dispatch change or the O(S²) materialization of the math backend.
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        model.model(input_ids=ids[:, :-1], past_key_values=cache, use_cache=True, return_dict=True)
        with capture_sdpa(model.model.layers[layer].self_attn, config.num_key_value_heads) as state:
            output = model.model(input_ids=ids[:, -1:], past_key_values=cache, use_cache=True, return_dict=True)
    if state['calls'] != 1:
        raise ValueError(f'Expected one decode SDPA call, got {state["calls"]}')
    q, k, v = (state[name] for name in ('q', 'k', 'v'))
    if k.shape[-2] != row['target_seq_len'] or q.shape[-2] != 1:
        raise ValueError('Observed KV length differs from target S')
    if not torch.equal(k, cache.key_cache[layer]) or not torch.equal(v, cache.value_cache[layer]):
        raise ValueError('SDPA capture differs from actual KV cache')
    gates={};hidden_finite=logits_finite=None
    if numerical_checks:
        expected = attention_reference(q, k, v)
        gates = {'sdpa': error_metrics(state['sdpa_output'], expected)}
        for n in (1, 8):
            gates[str(n)] = error_metrics(flash_decode(q, k, v, n), expected)
        if not all(g['valid'] for g in gates.values()):
            raise ValueError(f'Capture correctness gate failed: {gates}')
        hidden = output.last_hidden_state
        logits = model.lm_head(hidden[:, -1:])
        hidden_finite=bool(torch.isfinite(hidden).all());logits_finite=bool(torch.isfinite(logits).all())
        if not hidden_finite or not logits_finite:
            raise ValueError('Model produced nonfinite hidden states/logits')
    metadata = dict(observed_kv_tokens=k.shape[-2], layer_index=layer,
                    estimated_additional_bytes=estimated_additional_bytes,
                    capture_boundary=type(model.model.layers[layer].self_attn).__name__+'.post_rope_sdpa',
                    prefill_backend='sdpa_efficient', decode_backend='sdpa_efficient',
                    cache_verified=True, correctness=gates,
                    qkv_sha256={name: tensor_hash(state[name]) for name in ('q','k','v')},
                    hidden_finite=hidden_finite, logits_finite=logits_finite,
                    numerical_checks='enabled' if numerical_checks else 'disabled',
                    model_config=dict(heads_q=config.num_attention_heads, heads_kv=config.num_key_value_heads,
                                      head_dim=head_dim(config),
                                      num_hidden_layers=config.num_hidden_layers,
                                      max_position_embeddings=config.max_position_embeddings))
    metadata.update(position_policy)
    return {name: state[name].cpu() for name in ('q','k','v')}, metadata
