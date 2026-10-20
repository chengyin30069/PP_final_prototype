import json
from pathlib import Path
import pytest
import torch
from flashdecoding import flash_decode
from flashdecoding.reference import attention_reference, error_metrics

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
SEQ = [1, 3, 31, 63, 64, 65, 127, 128, 129, 255, 256, 1023, 1024, 1025]
SPLITS = [1, 2, 3, 4, 8, 16, 32, 64]

@pytest.mark.parametrize('s', SEQ)
@pytest.mark.parametrize('d', [64, 128])
@pytest.mark.parametrize('batch', [1, 4])
@pytest.mark.parametrize('heads', [(12, 2), (16, 2), (8, 8)])
def test_correctness(s, d, batch, heads, record_property):
    gen = torch.Generator(device='cuda').manual_seed(s + d + batch)
    hq, hkv = heads
    q = torch.randn(batch, hq, 1, d, device='cuda', dtype=torch.float16, generator=gen)
    k = torch.randn(batch, hkv, s, d, device='cuda', dtype=torch.float16, generator=gen)
    v = torch.randn(k.shape, device='cuda', dtype=torch.float16, generator=gen)
    expected = attention_reference(q, k, v)
    for n in SPLITS:
        metrics = error_metrics(flash_decode(q, k, v, n), expected)
        record_property(f'split_{n}', json.dumps(metrics))
        assert metrics['valid'], (n, metrics)

@pytest.mark.parametrize('seed', [0, 17, 42])
@pytest.mark.parametrize('mode', ['zeros', 'large', 'negative', 'imbalanced'])
def test_stability(seed, mode):
    torch.manual_seed(seed)
    q = torch.randn(1, 12, 1, 128, device='cuda', dtype=torch.float16)
    k = torch.randn(1, 2, 129, 128, device='cuda', dtype=torch.float16)
    v = torch.randn_like(k)
    if mode == 'zeros':
        q.zero_(); k.zero_()
    elif mode == 'large':
        q *= 100; k *= 100
    elif mode == 'negative':
        q.fill_(100); k.fill_(-100)
    else:
        q.fill_(1); k[:, :, :64].fill_(-20); k[:, :, 64:].fill_(20)
    expected = attention_reference(q, k, v)
    for n in [1, 2, 3, 8, 64, 256]:
        metrics = error_metrics(flash_decode(q, k, v, n), expected)
        assert metrics['valid'], metrics


def test_nondefault_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q = torch.randn(1, 12, 1, 64, device='cuda', dtype=torch.float16)
        k = torch.randn(1, 2, 65, 64, device='cuda', dtype=torch.float16)
        v = torch.randn_like(k)
        out = flash_decode(q, k, v, 8)
        expected = attention_reference(q, k, v)
    stream.synchronize()
    assert error_metrics(out, expected)['valid']


def test_large_split_grid_has_no_empty_or_truncated_partitions():
    # Cross the 65535 y-grid boundary while keeping memory use small.
    q = torch.zeros(1,1,1,64,device='cuda',dtype=torch.float16)
    k = torch.zeros(1,1,65537,64,device='cuda',dtype=torch.float16)
    v = torch.ones_like(k)
    out = flash_decode(q,k,v,70000)
    assert torch.equal(out,torch.ones_like(out))
