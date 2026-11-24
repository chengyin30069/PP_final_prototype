#include <torch/extension.h>
void launch_gqa2(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t n);
void launch_merge2(torch::Tensor m, torch::Tensor l, torch::Tensor p, torch::Tensor out);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){ m.def("split",&launch_gqa2); m.def("merge",&launch_merge2); }
