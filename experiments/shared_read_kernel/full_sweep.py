"""Team's unmodified benchmark. --splits <1000: main kernel; >=1000: shared-read kernel with N-1000 splits.
The shared-read path runs the same per-call validate() and load_extension() as main, so CPU cost per call is comparable."""
import os, runpy, sys
import torch
if 'FD_VRAM_FRACTION' in os.environ:   # 0.86 was used on the RTX 5070 Ti
    torch.cuda.set_per_process_memory_fraction(float(os.environ['FD_VRAM_FRACTION']), 0)
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flashdecoding.api as api, flashdecoding.backends as fb
from flashdecoding.build import load_extension
from proto import GQA


class Shared(GQA):
    def __init__(s, q, k, v, n):
        n = api.validate(q, k, v, n); load_extension()
        super().__init__(q, k, v, n)


Old = api.Workspace
def new(q, k, v, n, *, shared_read=True):
    # Preserve the prototype's original encoding after the integrated kernel
    # became the default for ordinary split counts.
    return Shared(q, k, v, n - 1000) if n >= 1000 else Old(q, k, v, n, shared_read=False)


api.Workspace = new; fb.Workspace = new
fb.DECODE_BACKENDS = ()          # keep only the HF default baseline
if __name__ == '__main__':
    sys.argv = ['benchmarks/bench_tensor_parallel.py', *sys.argv[1:]]
    runpy.run_path('benchmarks/bench_tensor_parallel.py', run_name='__main__')
