"""Hybrid cache and decode regression; run with the pinned Qwen3.5 interpreter."""
import pytest
import torch

hf=pytest.importorskip('transformers.models.qwen3_5.modeling_qwen3_5')
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from flashdecoding.llm import DecodeRunner,prefill
from flashdecoding.quality import fork_cache,empty_cache
from flashdecoding.ops import call_count
from flashdecoding.capture import resolve_layer,capture_prompt
from flashdecoding.io import token_hash

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


def model():
    config=Qwen3_5TextConfig(vocab_size=128,hidden_size=64,intermediate_size=128,num_hidden_layers=4,
        num_attention_heads=2,num_key_value_heads=1,head_dim=256,
        layer_types=['linear_attention']*3+['full_attention'],linear_num_key_heads=2,
        linear_num_value_heads=4,linear_key_head_dim=8,linear_value_head_dim=8,
        max_position_embeddings=256,rope_parameters={'rope_type':'default','rope_theta':10000000.,
            'partial_rotary_factor':.25,'mrope_section':[11,11,10]})
    config._attn_implementation='sdpa'
    return hf.Qwen3_5ForCausalLM(config).eval().half().cuda()


@torch.inference_mode()
def test_hybrid_decode_matches_hf_and_cache_branches_are_independent():
    from torch.nn.attention import sdpa_kernel,SDPBackend
    m=model();ids=torch.arange(9,device='cuda').reshape(1,-1)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        cache,_,_=prefill(m,ids[:,:5]);reference=fork_cache(cache)
        assert resolve_layer(m.config,'middle')==3
        parent=cache.conv_states[0].clone()
        branches={v:fork_cache(cache) for v in 'AB'}
        for i in range(5,9):
            official=m.model(input_ids=ids[:,i:i+1],past_key_values=reference,use_cache=True).last_hidden_state
            for v in 'AB':
                before=call_count()
                hidden,logits=DecodeRunner(m,v=='B').step(ids[:,i:i+1],branches[v],torch.tensor([[i]],device='cuda'))
                torch.testing.assert_close(hidden,official,atol=.02,rtol=.02)
                torch.testing.assert_close(logits,m.lm_head(official),atol=.02,rtol=.02)
                assert call_count()-before==(1 if v=='B' else 0)
        torch.testing.assert_close(cache.conv_states[0],parent,atol=0,rtol=0)
        assert cache.get_seq_length()==5 and branches['B'].get_seq_length()==9
        tokens=ids[0].tolist();row=dict(token_ids=tokens,status='ok',sample_id='local',target_seq_len=9,
            prompt_sha256=token_hash(tokens),prefill_tokens=8,decode_tokens=1,decode_token_id=8)
        tensors,meta=capture_prompt(m,row,3,'cuda:0')
        assert tensors['q'].shape==(1,2,1,256) and tensors['k'].shape==(1,1,9,256)
        assert meta['cache_verified']


@torch.inference_mode()
def test_hybrid_compiled_empty_to_recurrent_cache_executes_custom_op():
    from torch.nn.attention import sdpa_kernel,SDPBackend
    torch._dynamo.reset();torch._dynamo.config.cache_size_limit=256
    m=model();runner=DecodeRunner(m,custom=True,compiled=True)
    cache=empty_cache(m,'cuda');reference=empty_cache(m,'cuda');token=torch.tensor([[7]],device='cuda')
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        for i in range(3):
            expected=m.model(input_ids=token,past_key_values=reference,use_cache=True).last_hidden_state
            before=call_count()
            hidden,logits=runner.step(token,cache,torch.tensor([[i]],device='cuda'))
            torch.testing.assert_close(hidden,expected,atol=.02,rtol=.02)
            assert call_count()-before==1
            assert torch.isfinite(hidden).all() and torch.isfinite(logits).all()
    report=runner.tracker.report()
    assert report['compile_graph_breaks']==0 and report['compile_custom_op_nodes']>0
    assert cache.get_seq_length()==3


@torch.inference_mode()
def test_microbatched_prefill_preserves_four_independent_requests():
    from benchmarks.bench_tensor_parallel import prefill_cache

    torch.manual_seed(12)
    m = model()
    ids = torch.randint(0, m.config.vocab_size, (4, 32), device='cuda')
    native = prefill_cache(m, ids[:, :-1])
    split = prefill_cache(m, ids[:, :-1], prefill_batch_size=2)
    for field in ('key_cache', 'value_cache', 'conv_states', 'recurrent_states'):
        for actual, expected in zip(getattr(split, field), getattr(native, field)):
            if expected is None:
                assert actual is None
            else:
                assert actual.shape[0] == 4
                torch.testing.assert_close(actual, expected, atol=.002, rtol=.002)
    expected = m(input_ids=ids[:, -1:], past_key_values=native, use_cache=True).logits
    hidden, actual = DecodeRunner(m, custom=True, n_split=7).step(
        ids[:, -1:], split, torch.full((4, 1), 31, device='cuda'))
    torch.testing.assert_close(actual, expected, atol=.02, rtol=.02)
