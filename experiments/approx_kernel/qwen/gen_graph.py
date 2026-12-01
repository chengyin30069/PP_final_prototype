"""approx_graph.cu = approx.cu where the length S, the tail window, the seed and the code update can come from GPU memory
(meta, int32[8]: S, tail, begin of the batch to encode, encode yes/no, number of encoded tokens), so one CUDA Graph works for every step.
Passing an empty meta tensor gives exactly the old behaviour. usage: python gen_graph.py <approx.cu> <out folder>"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src, encoding='utf-8').read()


def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:80], s.count(a)); s = s.replace(a, b)


# kernels
rep('int Hkv,int S,int N,int64_t cb,int64_t ch,int64_t cap_s,int head,int tail){',
    'int Hkv,int S_,int N,int64_t cb,int64_t ch,int64_t cap_s,int head,int tail_,const int* __restrict__ meta){\n    const int S=meta?meta[0]:S_, tail=meta?meta[1]:tail_;')
rep('int S,int N,int cap,float budget,int head,int tail,uint32_t seed,int64_t cap_s){',
    'int S_,int N,int cap,float budget,int head,int tail_,uint32_t seed_,int64_t cap_s,const int* __restrict__ meta){\n'
    '    const int S=meta?meta[0]:S_, tail=meta?meta[1]:tail_; const uint32_t seed=meta?(seed_^mix32((uint32_t)S*2654435761u)):seed_;')
rep('int Hkv,int begin,int rows,int64_t kb,int64_t kh,int64_t cb,int64_t ch){',
    'int Hkv,int begin_,int rows,int64_t kb,int64_t kh,int64_t cb,int64_t ch,const int* __restrict__ meta){\n    if(meta&&!meta[3]) return; const int begin=meta?meta[2]:begin_;')
# host side: one extra tensor argument, empty = old behaviour
rep('torch::Tensor cnt,int64_t S,int64_t n,int64_t bits,int64_t head,int64_t tail){\n    auto st',
    'torch::Tensor cnt,int64_t S,int64_t n,int64_t bits,int64_t head,int64_t tail,torch::Tensor meta){\n    const int* MP=meta.numel()?meta.data_ptr<int>():nullptr;\n    auto st')
rep('sc.size(1),(int)head,(int)tail); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }', 'sc.size(1),(int)head,(int)tail,MP); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }')
rep('torch::Tensor cnt,int64_t S,int64_t n,double budget,int64_t head,int64_t tail,int64_t seed){\n    auto st',
    'torch::Tensor cnt,int64_t S,int64_t n,double budget,int64_t head,int64_t tail,int64_t seed,torch::Tensor meta){\n    const int* MP=meta.numel()?meta.data_ptr<int>():nullptr;\n    auto st')
rep('    TORCH_CHECK((S+n-1)/n<=128*32-128,"split too long for select");',
    '    TORCH_CHECK((S+n-1)/n<=128*32-128&&(!MP||(sc.size(1)+n-1)/n<=128*32-128),"split too long for select");')
rep('(uint32_t)seed,sc.size(1)); C10', '(uint32_t)seed,sc.size(1),MP); C10')
rep('torch::Tensor code,int64_t begin,int64_t rows,int64_t bits){\n    auto st',
    'torch::Tensor code,int64_t begin,int64_t rows,int64_t bits,torch::Tensor meta){\n    const int* MP=meta.numel()?meta.data_ptr<int>():nullptr;\n    auto st')
rep('code.stride(0),code.stride(1));\n', 'code.stride(0),code.stride(1),MP);\n', 2)
s += '''
// ---------------------------------------------------------------- bookkeeping once per decode step (before the first layer), so a CUDA Graph can replay every step
//  meta: [0] S = position + 1, [1] tail window, [2] first row of the batch to encode, [3] encode this step (0/1), [4] number of encoded tokens (state kept between steps)
__global__ void book_kernel(const int64_t* __restrict__ pos,int* __restrict__ meta,int batch,int tail){
    const int S=(int)pos[0]+1; int n=meta[4]; const int d=(S-n>=batch+tail)?1:0;
    meta[2]=n; meta[3]=d; if(d) n+=batch; meta[4]=n; meta[0]=S; meta[1]=max(tail,S-n);
}
void ucf_book(torch::Tensor pos,torch::Tensor meta,int64_t batch,int64_t tail){
    TORCH_CHECK(pos.scalar_type()==at::kLong&&meta.scalar_type()==at::kInt&&meta.numel()>=5,"bad book tensors");
    book_kernel<<<1,1,0,c10::cuda::getCurrentCUDAStream()>>>(pos.data_ptr<int64_t>(),meta.data_ptr<int>(),(int)batch,(int)tail); C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''
s = s.replace('// Approximate decode-attention kernel:', '// CUDA Graph version (S, tail, seed and code update read from GPU memory). Approximate decode-attention kernel:', 1)
open(f'{out}/approx_graph.cu', 'w', encoding='utf-8', newline='\n').write(s)
open(f'{out}/approx_graph_bind.cpp', 'w', encoding='utf-8', newline='\n').write('''#include <torch/extension.h>
void ucf_scan(torch::Tensor q,torch::Tensor code,torch::Tensor sig,torch::Tensor sc,torch::Tensor ms,torch::Tensor ls,torch::Tensor cnt,int64_t S,int64_t n,int64_t bits,int64_t head,int64_t tail,torch::Tensor meta);
void ucf_select(torch::Tensor sc,torch::Tensor ms,torch::Tensor ls,torch::Tensor list,torch::Tensor lpi,torch::Tensor cnt,int64_t S,int64_t n,double budget,int64_t head,int64_t tail,int64_t seed,torch::Tensor meta);
void ucf_gather(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor list,torch::Tensor lpi,torch::Tensor cnt,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t P);
void ucf_merge(torch::Tensor m,torch::Tensor l,torch::Tensor p,torch::Tensor out);
void ucf_qrot(torch::Tensor q,torch::Tensor rt,torch::Tensor qr);
void ucf_append(torch::Tensor k,torch::Tensor rt,torch::Tensor mu,torch::Tensor sig,torch::Tensor code,int64_t begin,int64_t rows,int64_t bits,torch::Tensor meta);
void ucf_book(torch::Tensor pos,torch::Tensor meta,int64_t batch,int64_t tail);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){ m.def("scan",&ucf_scan); m.def("select",&ucf_select); m.def("gather",&ucf_gather); m.def("merge",&ucf_merge); m.def("qrot",&ucf_qrot); m.def("append",&ucf_append); m.def("book",&ucf_book); }
''')
print('wrote approx_graph.cu, approx_graph_bind.cpp')
