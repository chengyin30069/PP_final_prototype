"""main's split kernel, unchanged except that K/V rows of one head are found with a stride (capacity) instead of S, so it can read a preallocated buffer.
The kernel text is taken from the team's csrc/kernels.cuh at build time; their file is not modified."""
import os, re, torch
from torch.utils.cpp_extension import load
from first_version import ext as ext1
H = os.path.dirname(os.path.abspath(__file__)); CSRC = os.path.join(H, '..', '..', 'csrc')
B = os.path.expanduser('~/.cache/shared_read_kernel_mainstride'); os.makedirs(B, exist_ok=True)
t = open(f'{CSRC}/kernels.cuh').read()
i = t.index('template<int D, bool Split>\n__global__ void attention_kernel('); j = t.index('\ntemplate', i + 10); body = t[i:j]
if '__global__' in body[body.index('attention_kernel(') + 20:]: raise RuntimeError('unexpected kernel layout')
for a, b in (('int Hq, int Hkv, int S, int N) {', 'int Hq, int Hkv, int S, int N, int CAP) {'),
             ('int64_t ko = ((int64_t)b * Hkv + kh) * S * D;', 'int64_t ko = ((int64_t)b * Hkv + kh) * CAP * D;'), ('attention_kernel(', 'attention_kernel_stride(')):
    assert body.count(a) == 1, (a, body.count(a)); body = body.replace(a, b)
src = '''#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
''' + body + '''
void launch_ms(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor m, torch::Tensor l, torch::Tensor p, int64_t n) {
    auto stream=c10::cuda::getCurrentCUDAStream();
    int B=q.size(0), H=q.size(1), Hkv=k.size(1), S=k.size(2), D=q.size(3); int CAP=k.stride(1)/D;
    TORCH_CHECK(k.stride(2)==D&&v.stride(2)==D&&k.stride(1)==v.stride(1)&&(B==1||(k.stride(0)==(int64_t)Hkv*CAP*D&&v.stride(0)==k.stride(0)))&&n<=65535,"bad layout");
    dim3 grid(B*H,n,1);
    if (D==64) attention_kernel_stride<64,true><<<grid,128,0,stream>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),nullptr,m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),H,Hkv,S,n,CAP);
    else if (D==128) attention_kernel_stride<128,true><<<grid,128,0,stream>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),nullptr,m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),H,Hkv,S,n,CAP);
    else TORCH_CHECK(false,"unsupported D");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''
def write(path, s):
    if not os.path.exists(path) or open(path).read() != s: open(path, 'w').write(s)
write(f'{B}/main_stride.cu', src)
write(f'{B}/bind.cpp', '#include <torch/extension.h>\nvoid launch_ms(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor m, torch::Tensor l, torch::Tensor p, int64_t n);\n'
      'PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){ m.def("split",&launch_ms); }\n')
ext = load('fdmainstride', [f'{B}/bind.cpp', f'{B}/main_stride.cu'], extra_cflags=['-O3'], extra_cuda_cflags=['-O3'], build_directory=B, verbose=False)


class MainStride:
    """Same four scratch tensors and the same merge as main's Workspace."""
    def __init__(s, q, k, v, n):
        s.q, s.k, s.v, s.n = q, k, v, min(n, k.shape[2]); sh = (q.shape[0], q.shape[1], s.n)
        s.out = torch.empty_like(q); s.m = torch.empty(sh, device=q.device); s.l = torch.empty_like(s.m); s.p = torch.empty((*sh, q.shape[-1]), device=q.device)

    def run(s):
        ext.split(s.q, s.k, s.v, s.m, s.l, s.p, s.n); ext1.merge(s.m, s.l, s.p, s.out)
        return s.out
