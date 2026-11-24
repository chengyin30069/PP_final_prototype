import pytest
import torch

from benchmarks.bench_d256 import LegacyWorkspace, compare_to_oracle
from flashdecoding.api import Workspace, flash_decode
from flashdecoding.reference import attention_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('length', [1, 31, 32, 33, 129, 8192, 32768, 65536])
@pytest.mark.parametrize('splits', [1, 2, 7, 16, 32, 64, 128])
def test_d256_paired_correctness_on_nondefault_stream(length, splits):
    check_pair(length, splits, (1, 8, 2), 'random')


@pytest.mark.parametrize('shape', [(2, 8, 2), (1, 8, 8), (4, 8, 2)])
@pytest.mark.parametrize('kind', ['zeros', 'large_logits', 'peaked', 'negative_logits'])
def test_d256_stress(shape, kind):
    for n in (1, 7, 128):
        check_pair(33 if n == 128 else 129, n, shape, kind)


@pytest.mark.parametrize('splits', [1, 7, 64, 129])
@torch.inference_mode()
def test_d256_decode_with_reserved_kv(splits):
    rng = torch.Generator(device='cuda').manual_seed(42)
    q = torch.randn((4, 8, 1, 256), device='cuda', dtype=torch.float16, generator=rng)
    k = torch.randn((4, 2, 4224, 256), device='cuda', dtype=torch.float16, generator=rng)[:, :, :4096]
    v = torch.randn((4, 2, 4225, 256), device='cuda', dtype=torch.float16, generator=rng)[:, :, 1:4097]
    assert not k.is_contiguous() and not v.is_contiguous()
    compare_to_oracle(flash_decode(q, k, v, splits), attention_reference(q, k, v))


def check_pair(length, splits, shape, kind):
    b, hq, hkv = shape
    stream = torch.cuda.Stream()
    rng = torch.Generator(device='cuda').manual_seed(2026)
    with torch.cuda.stream(stream):
        q = torch.randn(b, hq, 1, 256, device='cuda', dtype=torch.float16, generator=rng)
        k = torch.randn(b, hkv, length, 256, device='cuda', dtype=torch.float16, generator=rng)
        v = torch.randn(k.shape, device='cuda', dtype=torch.float16, generator=rng)
        if kind == 'zeros':
            q.zero_(); k.zero_(); v.zero_()
        elif kind == 'large_logits':
            q.mul_(40); k.mul_(40)
        elif kind == 'peaked':
            k[:, :, -1] = q[:, :hkv, 0] * 150
        elif kind == 'negative_logits':
            q.abs_(); k.abs_().neg_().mul_(10)
        expected = attention_reference(q, k, v)
        for cls in (LegacyWorkspace, Workspace):
            ws = cls(q, k, v, splits)
            assert ws.n == min(length, splits)
            ws.out.fill_(float('nan'))
            if ws.n > 1:
                for scratch in (ws.m, ws.l, ws.p):
                    scratch.fill_(float('nan'))
            actual = ws.run()
            assert torch.isfinite(actual).all()
            if ws.n > 1:
                assert all(torch.isfinite(x).all() for x in (ws.m, ws.l, ws.p))
            metrics = compare_to_oracle(actual, expected)
            assert metrics['cosine'] > .999
    stream.synchronize()


def test_compiled_d256_dispatches_shared_read_kernel():
    from flashdecoding.compile import CompileTracker
    from flashdecoding.ops import call_count, decode

    q = torch.randn(1, 8, 1, 256, device='cuda', dtype=torch.float16)
    kv = torch.randn(1, 2, 131, 256, device='cuda', dtype=torch.float16)
    tracker = CompileTracker()
    forward = tracker.wrap(lambda q, kv: decode(q, kv, kv, 7, shared_read=True))
    expected = attention_reference(q, kv, kv)
    forward(q, kv)
    before = call_count()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        output = forward(q, kv)
        torch.cuda.synchronize()
    compare_to_oracle(output, expected)
    assert call_count() == before + 1
    assert any('attention_kernel_shared_read<256, 4>' in e.name for e in prof.events())
    assert not any('_scaled_dot_product' in e.name for e in prof.events())
    report = tracker.report()
    assert report['compile_custom_op_nodes'] and not report['compile_graph_breaks']
