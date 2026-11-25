#include <torch/extension.h>
void ucf_scan(torch::Tensor q,torch::Tensor code,torch::Tensor sig,torch::Tensor sc,torch::Tensor ms,torch::Tensor ls,torch::Tensor cnt,int64_t S,int64_t n,int64_t bits,int64_t sink);
void ucf_select(torch::Tensor sc,torch::Tensor ms,torch::Tensor ls,torch::Tensor list,torch::Tensor lpi,torch::Tensor cnt,int64_t S,int64_t n,double budget,int64_t sink,int64_t seed);
void ucf_gather(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor list,torch::Tensor lpi,torch::Tensor cnt,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t P);
void ucf_qrot(torch::Tensor q,torch::Tensor rt,torch::Tensor qr);
void ucf_merge(torch::Tensor m,torch::Tensor l,torch::Tensor p,torch::Tensor out);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){ m.def("scan",&ucf_scan); m.def("select",&ucf_select); m.def("gather",&ucf_gather); m.def("qrot",&ucf_qrot); m.def("merge",&ucf_merge); }
