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
__global__ void merge_runtime_kernel(const float* m,const float* l,const float* p,half* out,int N,int D,int tiles) {
    int64_t bh=blockIdx.x/tiles, d=(int64_t)(blockIdx.x%tiles)*128+threadIdx.x, base=bh*N;
    __shared__ float max_m,denom;
    if (threadIdx.x==0) {
        float mx=-INFINITY,sum=0.f;
        for(int i=0;i<N;++i) mx=fmaxf(mx,m[base+i]);
        for(int i=0;i<N;++i) sum+=expf(m[base+i]-mx)*l[base+i];
        max_m=mx;denom=sum;
    }
    __syncthreads();
    if(d<D) {
        float sum=0.f;
        for(int i=0;i<N;++i) sum+=expf(m[base+i]-max_m)*p[(base+i)*D+d];
        out[bh*D+d]=__float2half_rn(sum/denom);
    }
}

void launch_merge(torch::Tensor m, torch::Tensor l, torch::Tensor p, torch::Tensor out) {
    auto stream=c10::cuda::getCurrentCUDAStream();
    if (out.size(3)==64)
        merge_kernel<64><<<out.size(0)*out.size(1),128,0,stream>>>(m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),(half*)out.data_ptr(),m.size(2));
    else if (out.size(3)==128)
        merge_kernel<128><<<out.size(0)*out.size(1),128,0,stream>>>(m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),(half*)out.data_ptr(),m.size(2));
    else {
        int D=out.size(3);int64_t tiles=((int64_t)D+127)/128,blocks=out.size(0)*out.size(1)*tiles;
        TORCH_CHECK(blocks<=2147483647LL,"Runtime-D merge exceeds CUDA grid limit");
        merge_runtime_kernel<<<blocks,128,0,stream>>>(m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),(half*)out.data_ptr(),m.size(2),D,tiles);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
