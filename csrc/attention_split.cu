#include "kernels.cuh"
void launch_split(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor m, torch::Tensor l, torch::Tensor p, int64_t n, bool legacy_d256, bool shared_read) {
    if (shared_read && launch_shared_read(q,k,v,m,l,p,n)) return;
    auto stream=c10::cuda::getCurrentCUDAStream();
    int B=q.size(0), H=q.size(1), Hkv=k.size(1), S=k.size(2);
    int grid_y = n < 65535 ? n : 65535;
    dim3 grid(B*H,grid_y,(n+grid_y-1)/grid_y);
    if (q.size(3)==64)
        attention_kernel<64,true><<<grid,128,0,stream>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),nullptr,m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),H,Hkv,S,n);
    else if (q.size(3)==128)
        attention_kernel<128,true><<<grid,128,0,stream>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),nullptr,m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),H,Hkv,S,n);
    else if (q.size(3)==256 && !legacy_d256)
        attention_kernel_d256<true><<<grid,128,0,stream>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),nullptr,m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),H,Hkv,S,n,k.stride(0),k.stride(1),v.stride(0),v.stride(1));
    else {
        int D=q.size(3); int64_t tiles=((int64_t)D+127)/128;
        TORCH_CHECK((int64_t)B*H*n<=2147483647LL/tiles,"Runtime-D launch exceeds CUDA grid limit");
        int64_t blocks=(int64_t)B*H*n*tiles;
        attention_runtime_kernel<true><<<blocks,128,0,stream>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),nullptr,m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),H,Hkv,S,n,D,tiles);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
