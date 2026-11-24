"""Pinned text-model loading and architecture-specific cache construction."""
import torch


def load_model(model_id,revision,device='cuda',*,force_qwen35_repeated_kv=True):
    from .workload import TOKENIZERS
    if model_id not in TOKENIZERS or revision != TOKENIZERS[model_id]:
        raise ValueError('Use one of the three supported models at its pinned revision')
    from transformers import AutoConfig,AutoModelForCausalLM
    config=AutoConfig.from_pretrained(model_id,revision=revision)
    if config.model_type=='qwen3_5':
        if force_qwen35_repeated_kv:
            configure_qwen35_sdpa()
        from transformers import Qwen3_5ForCausalLM
        model,info=Qwen3_5ForCausalLM.from_pretrained(model_id,revision=revision,config=config.text_config,
            key_mapping={r'^model\.language_model\.':'model.'},dtype=torch.float16,attn_implementation='sdpa',output_loading_info=True)
        if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
            raise RuntimeError(f'Incomplete Qwen3.5 text checkpoint loading: {info}')
        from .qwen35 import configure_recurrent_decode
        configure_recurrent_decode(model)
    elif config.model_type in ['qwen2','llama']:
        model=AutoModelForCausalLM.from_pretrained(model_id,revision=revision,torch_dtype=torch.float16,attn_implementation='sdpa')
    else:raise ValueError(f'Unsupported model architecture: {config.model_type}')
    return model.eval().to(device)


def new_cache(model,*,force_qwen35_repeated_kv=True,reserve_qwen35_kv=False):
    if model.config.model_type=='qwen3_5_text':
        if force_qwen35_repeated_kv:
            configure_qwen35_sdpa()
        if reserve_qwen35_kv:
            from .qwen35 import Qwen35DecodeCache
            return Qwen35DecodeCache(model.config)
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache
        return Qwen3_5DynamicCache(model.config)
    from transformers.cache_utils import DynamicCache
    return DynamicCache()


def head_dim(config):
    return getattr(config,'head_dim',None) or config.hidden_size//config.num_attention_heads


def full_attention_layers(config):
    return [i for i,t in enumerate(config.layer_types) if t=='full_attention'] if hasattr(config,'layer_types') else list(range(config.num_hidden_layers))


def configure_qwen35_sdpa():
    # PyTorch 2.5 efficient SDPA on T4 requires explicit KV head repetition.
    # HF 5.3 otherwise requests enable_gqa, which has no efficient CUDA kernel.
    import transformers.integrations.sdpa_attention as integration
    integration.use_gqa_in_sdpa=lambda attention_mask,key:False
