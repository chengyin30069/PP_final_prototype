"""The only extension loader. Importing this module never builds CUDA."""
import functools
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / 'csrc' / f for f in ('bindings.cpp', 'attention_unsplit.cu', 'attention_split.cu', 'attention_merge.cu')]
FLAGS = ['-O3', '-std=c++17']
CUDA_FLAGS = FLAGS + ['-lineinfo']
KERNEL_VERSION = 't4-tile32-runtime-d-v3'

@functools.lru_cache(maxsize=1)
def load_extension():
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '7.5')
    os.environ.setdefault('MAX_JOBS', '2')
    from torch.utils.cpp_extension import load
    return load(name='flashdecoding_cuda_v1', sources=[str(p) for p in SOURCES],
                extra_cflags=FLAGS, extra_cuda_cflags=CUDA_FLAGS,
                verbose=os.environ.get('FLASHDECODING_BUILD_VERBOSE') == '1')

if __name__ == '__main__':
    load_extension()
    print('CUDA extension built and imported')
