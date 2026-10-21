import pytest
import torch
from flashdecoding import flash_decode
from flashdecoding.api import Workspace
from flashdecoding.reference import attention_reference

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


@pytest.mark.parametrize('dim',[1,3,17,31,32,33,63,65,96,127,129,192,255,256,257,320,513,1024])
@pytest.mark.parametrize('splits',[1,2,7,257])
def test_runtime_dimensions_gqa_split_and_tails(dim,splits):
    generator=torch.Generator(device='cuda').manual_seed(dim)
    q=torch.randn(2,6,1,dim,device='cuda',dtype=torch.float16,generator=generator)
    k=torch.randn(2,2,129,dim,device='cuda',dtype=torch.float16,generator=generator)
    v=torch.randn(k.shape,device='cuda',dtype=torch.float16,generator=generator)
    expected=attention_reference(q,k,v)
    ws=Workspace(q,k,v,splits);ws.out.fill_(float('nan'))
    if ws.n>1:ws.m.fill_(float('nan'));ws.l.fill_(float('nan'));ws.p.fill_(float('nan'))
    actual=ws.run()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual,expected,atol=.002,rtol=.002)


@pytest.mark.parametrize('dim',[33,192,256,257])
@pytest.mark.parametrize('length',[1,16384,32768])
def test_runtime_dimensions_real_sweep_lengths(dim,length):
    torch.manual_seed(dim+length)
    q=torch.randn(1,4,1,dim,device='cuda',dtype=torch.float16)
    k=torch.randn(1,2,length,dim,device='cuda',dtype=torch.float16);v=torch.randn_like(k)
    expected=attention_reference(q,k,v)
    for n in [1,16,128]:
        torch.testing.assert_close(flash_decode(q,k,v,n),expected,atol=.002,rtol=.002)


def test_runtime_dimension_fullgraph_dynamic_compile_has_no_sdpa_fallback():
    from flashdecoding.compile import CompileTracker
    from flashdecoding.ops import call_count
    tracker=CompileTracker();fn=tracker.wrap(lambda q,k,v:flash_decode(q,k,v,7))
    for dim in [192,256,257]:
        q=torch.randn(1,6,1,dim,device='cuda',dtype=torch.float16)
        k=torch.randn(1,2,131,dim,device='cuda',dtype=torch.float16);v=torch.randn_like(k)
        before=call_count()
        torch.testing.assert_close(fn(q,k,v),attention_reference(q,k,v),atol=.002,rtol=.002)
        assert call_count()>before
    assert tracker.report()['compile_custom_op_nodes']>0
    assert tracker.report()['compile_graph_breaks']==0
