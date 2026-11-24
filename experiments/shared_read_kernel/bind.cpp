#include <torch/extension.h>
void launch_gqa(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t n);
void launch_merge(torch::Tensor m, torch::Tensor l, torch::Tensor p, torch::Tensor out);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){ m.def("gqa_split",&launch_gqa); m.def("merge",&launch_merge); }
