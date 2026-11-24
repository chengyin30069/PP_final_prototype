#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "kernels.cuh"
#include <limits>

void validate(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool legacy_d256) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "Q/K/V must be CUDA tensors");
    TORCH_CHECK(q.device()==k.device() && q.device()==v.device(), "Q/K/V devices must match");
    TORCH_CHECK(q.scalar_type()==torch::kFloat16 && k.scalar_type()==torch::kFloat16 && v.scalar_type()==torch::kFloat16, "Q/K/V must be FP16");
    TORCH_CHECK(q.dim()==4 && k.dim()==4 && v.dim()==4, "Q/K/V must have rank 4");
    TORCH_CHECK(q.size(0)>0 && q.size(1)>0 && k.size(1)>0 && k.size(2)>0, "Dimensions must be positive");
    TORCH_CHECK(q.size(2)==1 && q.size(3)>0, "Only Lq=1 and positive D supported");
    TORCH_CHECK(k.sizes()==v.sizes() && k.size(0)==q.size(0) && k.size(3)==q.size(3), "Inconsistent Q/K/V shapes");
    const bool packed_kv_rows = !legacy_d256 && q.size(3)==256 && k.stride(3)==1 && v.stride(3)==1
        && k.stride(2)==256 && v.stride(2)==256;
    TORCH_CHECK(q.is_contiguous() && ((k.is_contiguous() && v.is_contiguous()) || packed_kv_rows),
                "Q/K/V must be contiguous, except D=256 KV with packed sequence and head dimensions");
    TORCH_CHECK(q.size(1)%k.size(1)==0, "Hq must be divisible by Hkv");
    TORCH_CHECK(k.size(2)<=std::numeric_limits<int>::max() && q.size(3)<=std::numeric_limits<int>::max() && q.size(0)*q.size(1)<=std::numeric_limits<int>::max(), "Shape exceeds kernel index limits");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "Inference only; backward is unsupported");
    auto props=at::cuda::getDeviceProperties(q.get_device());
    TORCH_CHECK(props->major>=7 && !(props->major==7 && props->minor<5), "Requires compute capability >= 7.5");
}
void check_out(torch::Tensor q, torch::Tensor out) {
    TORCH_CHECK(out.device()==q.device() && out.scalar_type()==q.scalar_type() && out.sizes()==q.sizes() && out.is_contiguous(), "Invalid output tensor");
    TORCH_CHECK(!out.is_alias_of(q), "Output must not alias input");
}
void check_scratch(torch::Tensor q, torch::Tensor m, torch::Tensor l, torch::Tensor p, int64_t n) {
    TORCH_CHECK(n>=2 && n<=std::numeric_limits<int>::max(), "Effective splits exceed kernel index limits");
    auto shape=std::vector<int64_t>{q.size(0),q.size(1),n};
    TORCH_CHECK(m.sizes()==c10::IntArrayRef(shape) && l.sizes()==m.sizes(), "Invalid m/l shape");
    shape.push_back(q.size(3));
    TORCH_CHECK(p.sizes()==c10::IntArrayRef(shape), "Invalid p shape");
    for (auto x:{m,l,p}) TORCH_CHECK(x.device()==q.device() && x.scalar_type()==torch::kFloat32 && x.is_contiguous(), "Invalid scratch dtype/device/layout");
}
template<bool Legacy = false>
void unsplit_out(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out) {
    validate(q,k,v,Legacy); check_out(q,out);
    TORCH_CHECK(!out.is_alias_of(k) && !out.is_alias_of(v), "Output must not alias input");
    c10::cuda::CUDAGuard guard(q.device()); launch_unsplit(q,k,v,out,Legacy);
}
template<bool Legacy = false, bool SharedRead = !Legacy>
void split_out(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor m, torch::Tensor l, torch::Tensor p, int64_t n) {
    validate(q,k,v,Legacy); TORCH_CHECK(n<=k.size(2), "Empty splits forbidden"); check_scratch(q,m,l,p,n);
    c10::cuda::CUDAGuard guard(q.device()); launch_split(q,k,v,m,l,p,n,Legacy,SharedRead);
}
void merge_out(torch::Tensor m, torch::Tensor l, torch::Tensor p, torch::Tensor out) {
    TORCH_CHECK(out.is_cuda() && out.dim()==4 && out.size(2)==1 && out.size(3)>0 && out.size(3)<=std::numeric_limits<int>::max() && out.scalar_type()==torch::kFloat16 && out.is_contiguous(), "Invalid merge output");
    check_scratch(out,m,l,p,m.size(2));
    c10::cuda::CUDAGuard guard(out.device()); launch_merge(m,l,p,out);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("unsplit_out", &unsplit_out<>);
    m.def("split_out", &split_out<>);
    m.def("_per_head_split_out", &split_out<false, false>);
    m.def("merge_out", &merge_out);
    // Private hooks for paired benchmarking of D=256 in the same process.
    m.def("_legacy_unsplit_out", &unsplit_out<true>);
    m.def("_legacy_split_out", &split_out<true>);
}
