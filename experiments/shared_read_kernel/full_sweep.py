"""Team's unmodified benchmark. --splits <1000: main kernel; 1000-1999: first version with N-1000; >=2000: shared-read kernel with N-2000.
The shared-read paths run the same per-call validate() and load_extension() as main, so CPU cost per call is comparable."""
import os, runpy, sys
import torch
if 'FD_VRAM_FRACTION' in os.environ:   # 0.86 was used on the RTX 5070 Ti
    torch.cuda.set_per_process_memory_fraction(float(os.environ['FD_VRAM_FRACTION']), 0)
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flashdecoding.api as api, flashdecoding.backends as fb
from flashdecoding.build import load_extension
from first_version import FirstVersion
from shared_read import SharedRead


def checked(base):
    class C(base):
        def __init__(s, q, k, v, n):
            n = api.validate(q, k, v, n); load_extension()
            super().__init__(q, k, v, n)
    return C


Main, First, Shared = api.Workspace, checked(FirstVersion), checked(SharedRead)
new = lambda q, k, v, n: Shared(q, k, v, n - 2000) if n >= 2000 else First(q, k, v, n - 1000) if n >= 1000 else Main(q, k, v, n)
api.Workspace = new; fb.Workspace = new
fb.DECODE_BACKENDS = ()          # keep only the HF default baseline
if __name__ == '__main__':
    sys.argv = ['benchmarks/bench_tensor_parallel.py', *sys.argv[1:]]
    runpy.run_path('benchmarks/bench_tensor_parallel.py', run_name='__main__')
