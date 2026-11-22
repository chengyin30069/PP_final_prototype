from importlib.metadata import version
import pytest
import torch
from flashdecoding import flash_decode
from flashdecoding.reference import attention_reference,error_metrics
from flashdecoding.compile import CompileTracker
from flashdecoding.ops import call_count

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


def test_fake_and_dispatcher_compile_execute_original_kernel():
    from torch._subclasses.fake_tensor import FakeTensorMode
    q=torch.randn(1,12,1,64,device='cuda',dtype=torch.float16)
    k=torch.randn(1,2,129,64,device='cuda',dtype=torch.float16)
    with FakeTensorMode() as mode:
        fq,fk=mode.from_tensor(q),mode.from_tensor(k)
        out=torch.ops.flashdecoding.decode(fq,fk,fk,8)
        assert out.shape==q.shape and out.dtype==q.dtype
    tracker=CompileTracker();fn=tracker.wrap(lambda q,k:flash_decode(q,k,k,8))
    ref=attention_reference(q,k,k)
    assert error_metrics(fn(q,k),ref)['valid']
    before=call_count();count=len(tracker.graphs)
    assert error_metrics(fn(q,k),ref)['valid']
    assert call_count()==before+1
    assert len(tracker.graphs)==count
    assert tracker.report()['compile_custom_op_nodes']>=1


@pytest.mark.skipif(int(version('transformers').split('.')[0]) >= 5,
                    reason='Qwen2 cache integration requires the pinned transformers 4 environment; Qwen3.5 is tested separately')
def test_qwen_all_four_decode_paths_match_official_reference():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from flashdecoding.llm import DecodeRunner,reference_sequence,generation,agreement
    config=Qwen2Config(vocab_size=100,hidden_size=256,intermediate_size=512,num_hidden_layers=2,
                       num_attention_heads=4,num_key_value_heads=2,use_sliding_window=False)
    config._attn_implementation='sdpa'
    torch.manual_seed(42)
    model=Qwen2ForCausalLM(config).eval().half().cuda()
    ids=torch.arange(33,device='cuda').unsqueeze(0)
    with torch.inference_mode(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        inputs,h,l,p=reference_sequence(model,ids,4)
        for custom,compiled in [(False,False),(True,False),(False,True),(True,True)]:
            runner=DecodeRunner(model,custom,compiled,8)
            result,timing=generation(model,runner,ids,inputs)
            assert agreement(result,(h,l,p))['valid']
            count=len(runner.tracker.graphs)
            result,timing=generation(model,runner,ids,inputs)
            assert len(runner.tracker.graphs)==count
            assert timing['kv_tokens_start']==33 and timing['kv_tokens_end']==36
            assert timing['e2e_latency_ms']>=timing['ttft_ms']>0
            assert agreement(result,(h,l,p))['valid']
