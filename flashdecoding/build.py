"""The only extension loader. Importing this module never builds CUDA."""
import functools
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / 'csrc' / f for f in ('bindings.cpp', 'attention_unsplit.cu', 'attention_split.cu',
                                     'attention_shared_read.cu', 'attention_merge.cu')]
FLAGS = ['-O3', '-std=c++17']
CUDA_FLAGS = FLAGS + ['-lineinfo']
KERNEL_VERSION = 'tile32-shared-read-strided-kv-v6'
EXTENSION_NAME = 'flashdecoding_cuda_v4'

def cuda_arch_list(device=None):
    """Use an explicit build target, otherwise the selected CUDA device."""
    if os.environ.get('TORCH_CUDA_ARCH_LIST'):
        return os.environ['TORCH_CUDA_ARCH_LIST']
    import torch
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability(device)
    return f'{major}.{minor}'


@functools.lru_cache(maxsize=1)
def load_extension():
    arch = cuda_arch_list()
    if arch is not None:
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', arch)
    os.environ.setdefault('MAX_JOBS', '2')
    from torch.utils.cpp_extension import load
    return load(name=EXTENSION_NAME, sources=[str(p) for p in SOURCES],
                extra_cflags=FLAGS, extra_cuda_cflags=CUDA_FLAGS,
                verbose=os.environ.get('FLASHDECODING_BUILD_VERBOSE') == '1')

if __name__ == '__main__':
    load_extension()
    print('CUDA extension built and imported')
