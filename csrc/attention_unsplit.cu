#include "kernels.cuh"
void launch_unsplit(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out, bool legacy_d256) {
    auto stream=c10::cuda::getCurrentCUDAStream();
    int B=q.size(0), H=q.size(1), Hkv=k.size(1), S=k.size(2);
    if (q.size(3)==64)
        attention_kernel<64,false><<<B*H,128,0,stream>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),(half*)out.data_ptr(),nullptr,nullptr,nullptr,H,Hkv,S,1);
    else if (q.size(3)==128)
        attention_kernel<128,false><<<B*H,128,0,stream>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),(half*)out.data_ptr(),nullptr,nullptr,nullptr,H,Hkv,S,1);
    else if (q.size(3)==256 && !legacy_d256)
        attention_kernel_d256<false><<<B*H,128,0,stream>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),(half*)out.data_ptr(),nullptr,nullptr,nullptr,H,Hkv,S,1,k.stride(0),k.stride(1),v.stride(0),v.stride(1));
    else {
        int D=q.size(3); int64_t tiles=((int64_t)D+127)/128, blocks=(int64_t)B*H*tiles;
        TORCH_CHECK(blocks<=2147483647LL,"Runtime-D launch exceeds CUDA grid limit");
        attention_runtime_kernel<false><<<blocks,128,0,stream>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),(half*)out.data_ptr(),nullptr,nullptr,nullptr,H,Hkv,S,1,D,tiles);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
