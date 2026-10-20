#include "kernels.cuh"
void launch_unsplit(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out) {
    auto stream=c10::cuda::getCurrentCUDAStream();
    int B=q.size(0), H=q.size(1), Hkv=k.size(1), S=k.size(2);
    if (q.size(3)==64)
        attention_kernel<64,false><<<B*H,128,0,stream>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),(half*)out.data_ptr(),nullptr,nullptr,nullptr,H,Hkv,S,1);
    else
        attention_kernel<128,false><<<B*H,128,0,stream>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),(half*)out.data_ptr(),nullptr,nullptr,nullptr,H,Hkv,S,1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
