#include <torch/extension.h>
void launch_shared_read(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t n);
void launch_shared_read_merge(torch::Tensor m, torch::Tensor l, torch::Tensor p, torch::Tensor out);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){ m.def("split",&launch_shared_read); m.def("merge",&launch_shared_read_merge); }
