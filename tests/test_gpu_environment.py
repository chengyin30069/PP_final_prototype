"""Architecture selection and GPU admission independent of the host hardware."""
import pytest
import torch
from flashdecoding.build import cuda_arch_list
from flashdecoding.env_check import require_supported_gpu


@pytest.mark.parametrize('capability', [(7, 5), (8, 6)])
def test_build_targets_selected_device(monkeypatch, capability):
    monkeypatch.delenv('TORCH_CUDA_ARCH_LIST', raising=False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    selected = []
    def detect(device):
        selected.append(device)
        return capability
    monkeypatch.setattr(torch.cuda, 'get_device_capability', detect)
    assert cuda_arch_list('cuda:1') == '.'.join(map(str, capability))
    assert selected == ['cuda:1']


def test_explicit_build_architecture_is_preserved(monkeypatch):
    monkeypatch.setenv('TORCH_CUDA_ARCH_LIST', '7.5;8.6')
    assert cuda_arch_list() == '7.5;8.6'


@pytest.mark.parametrize('capability', ['7.5', '8.6'])
def test_supported_gpu_is_checked_by_capability(capability):
    require_supported_gpu(dict(cuda_available=True, compute_capability=capability))


@pytest.mark.parametrize('env', [dict(cuda_available=False),
                                dict(cuda_available=True, compute_capability='7.0')])
def test_unsupported_environment_is_rejected(env):
    with pytest.raises(RuntimeError):
        require_supported_gpu(env)
