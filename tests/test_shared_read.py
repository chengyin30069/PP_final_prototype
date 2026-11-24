import pytest
import torch

from flashdecoding.api import Workspace
from flashdecoding.reference import attention_reference


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('heads', [(12, 2, 128), (32, 8, 64), (8, 2, 256)])
@pytest.mark.parametrize('batch,length,splits', [(1, 65, 7), (4, 4097, 256)])
def test_shared_read_matches_per_head_and_reference(heads, batch, length, splits):
    hq, hkv, dim = heads
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q = torch.randn(batch, hq, 1, dim, device='cuda', dtype=torch.float16)
        if dim == 256:
            k = torch.randn(batch, hkv, length+3, dim, device='cuda', dtype=torch.float16)[:, :, 1:length+1]
            v = torch.randn(batch, hkv, length+7, dim, device='cuda', dtype=torch.float16)[:, :, :length]
        else:
            k, v = (torch.randn(batch, hkv, length, dim, device='cuda', dtype=torch.float16) for _ in range(2))
        shared = Workspace(q, k, v, splits, shared_read=True)
        per_head = Workspace(q, k, v, splits, shared_read=False)
        expected = attention_reference(q, k, v)
        for ws in (shared, per_head):
            for tensor in (ws.m, ws.l, ws.p, ws.out):
                tensor.fill_(float('nan'))
            torch.testing.assert_close(ws.run(), expected, atol=.002, rtol=.002)
            assert all(torch.isfinite(tensor).all() for tensor in (ws.m, ws.l, ws.p))
    stream.synchronize()


@pytest.mark.parametrize('heads', [(12, 2, 128), (32, 8, 64), (8, 2, 256)])
def test_shared_read_dispatch(heads):
    hq, hkv, dim = heads
    q = torch.zeros(1, hq, 1, dim, device='cuda', dtype=torch.float16)
    kv = torch.zeros(1, hkv, 65, dim, device='cuda', dtype=torch.float16)
    for shared_read in (True, False):
        ws = Workspace(q, kv, kv, 7, shared_read=shared_read)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            ws.run()
            torch.cuda.synchronize()
        assert any('attention_kernel_shared_read' in event.name for event in prof.events()) is shared_read
