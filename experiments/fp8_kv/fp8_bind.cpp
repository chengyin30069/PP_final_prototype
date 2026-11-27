#include <torch/extension.h>
void launch_fp8(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor ks,torch::Tensor vs,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t n);
void launch_fp8_dyn(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor ks,torch::Tensor vs,torch::Tensor s,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t n);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){ m.def("split",&launch_fp8); m.def("split_dyn",&launch_fp8_dyn); }
