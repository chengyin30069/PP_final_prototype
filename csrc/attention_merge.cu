#include "kernels.cuh"
template<int D>
__global__ void merge_kernel(const float* m, const float* l, const float* p, half* out, int N) {
    int d=threadIdx.x; int64_t base=(int64_t)blockIdx.x*N;
    __shared__ float max_m, denom;
    if (d==0) {
        float mx=-INFINITY;
        for (int i=0;i<N;++i) mx=fmaxf(mx,m[base+i]);
        float sum=0.f;
        for (int i=0;i<N;++i) sum+=expf(m[base+i]-mx)*l[base+i];
        max_m=mx; denom=sum;
    }
    __syncthreads();
    if (d<D) {
        float sum=0.f;
        for (int i=0;i<N;++i) sum+=expf(m[base+i]-max_m)*p[(base+i)*D+d];
        out[(int64_t)blockIdx.x*D+d]=__float2half_rn(sum/denom);
    }
}
void launch_merge(torch::Tensor m, torch::Tensor l, torch::Tensor p, torch::Tensor out) {
    auto stream=c10::cuda::getCurrentCUDAStream();
    if (out.size(3)==64)
        merge_kernel<64><<<out.size(0)*out.size(1),128,0,stream>>>(m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),(half*)out.data_ptr(),m.size(2));
    else
        merge_kernel<128><<<out.size(0)*out.size(1),128,0,stream>>>(m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),(half*)out.data_ptr(),m.size(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
