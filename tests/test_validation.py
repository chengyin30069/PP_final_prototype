import pytest
import torch
from flashdecoding import flash_decode

@pytest.mark.parametrize('case', ['cpu', 'dtype', 'rank', 'lq', 'dim', 'gqa', 'kv', 'empty', 'stride', 'grad', 'split0', 'split_float', 'split_bool'])
def test_invalid(case):
    q = torch.zeros(1, 12, 1, 128, dtype=torch.float16)
    k = torch.zeros(1, 2, 3, 128, dtype=torch.float16)
    v = k.clone()
    n = 1
    if case == 'dtype': q = q.float()
    if case == 'rank': q = q.squeeze(2)
    if case == 'lq': q = q.expand(1, 12, 2, 128).contiguous()
    if case == 'dim': q = q[..., :32].contiguous()
    if case == 'gqa': q = q[:, :11].contiguous()
    if case == 'kv': v = v[:, :, :2].contiguous()
    if case == 'empty': k = k[:, :, :0]; v = v[:, :, :0]
    if case == 'stride': q = torch.zeros(1, 12, 1, 256, dtype=torch.float16)[..., ::2]
    if case == 'grad': q.requires_grad_()
    if case == 'split0': n = 0
    if case == 'split_float': n = 1.5
    if case == 'split_bool': n = True
    with pytest.raises((ValueError, TypeError)):
        flash_decode(q, k, v, n)
