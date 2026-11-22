from importlib.metadata import version
import pytest
import torch
import torch.nn.functional as F
from flashdecoding.capture import capture_sdpa, capture_prompt
from flashdecoding.io import token_hash


def test_capture_restores_sdpa_after_exception():
    original = F.scaled_dot_product_attention
    attention = torch.nn.Identity()
    with pytest.raises(RuntimeError):
        with capture_sdpa(attention,2):
            raise RuntimeError('intentional capture failure')
    assert F.scaled_dot_product_attention is original
    assert not attention._forward_hooks
    assert not attention._forward_pre_hooks


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.skipif(int(version('transformers').split('.')[0]) >= 5,
                    reason='Qwen2 cache integration requires the pinned transformers 4 environment; Qwen3.5 is tested separately')
def test_real_qwen_call_boundary_on_tiny_local_model(monkeypatch):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    config = Qwen2Config(vocab_size=100,hidden_size=256,intermediate_size=512,
                         num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                         max_position_embeddings=256,use_sliding_window=False)
    config._attn_implementation='sdpa'
    model=Qwen2ForCausalLM(config).eval().half().cuda()
    ids=list(range(65))
    row=dict(token_ids=ids,status='ok',sample_id='local-correctness-only',target_seq_len=65,
             prompt_sha256=token_hash(ids),prefill_tokens=64,decode_tokens=1,decode_token_id=64)
    tensors,meta=capture_prompt(model,row,1,'cuda:0')
    assert tensors['q'].shape==(1,4,1,64)
    assert tensors['k'].shape==(1,2,65,64)
    assert meta['observed_kv_tokens']==65
    assert meta['cache_verified']
    assert all(result['valid'] for result in meta['correctness'].values())

    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (1, 1))
    with pytest.raises(MemoryError, match='conservative_capture_preflight'):
        capture_prompt(model,row,1,'cuda:0')
