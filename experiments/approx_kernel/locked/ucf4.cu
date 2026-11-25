// Approximate kernel with PCA-rotated coarse keys: the scan reads only the 64 most important channels of K (after a per-KV-head rotation), 2 or 4 bits each.
//  kernel 0 qrot    q (G query heads of one KV head, 128 channels) -> rotated q, 64 channels (needs the rotation matrix R of that KV head)
//  kernel 1 scan    as in ucf.cu, template D=64 (codes of the rotated, truncated keys; 16 or 32 bytes per token and KV head)
//  select / gather / merge: unchanged, exact FP16 K and V, 128 channels
#include "ucf.cu"
template<int G>
__global__ void ucf_qrot_kernel(const half* __restrict__ q,const float* __restrict__ rt,half* __restrict__ qr,int Hkv){
    constexpr int D=128, DC=64;
    const int x=blockIdx.x, t=threadIdx.x;
    for(int o=t;o<G*DC;o+=128){
        const int g=o/DC, c=o%DC; const float* r=rt+((int64_t)x*DC+c)*D; const half* qq=q+((int64_t)x*G+g)*D;
        float y=0.f;
        #pragma unroll
        for(int j=0;j<D/4;++j){
            const float4 a=reinterpret_cast<const float4*>(r)[j]; const uint2 b=reinterpret_cast<const uint2*>(qq)[j];
            float f[4]; unpack4(b,f); y+=a.x*f[0]+a.y*f[1]+a.z*f[2]+a.w*f[3];
        }
        qr[((int64_t)x*G+g)*DC+c]=__float2half_rn(y);
    }
}
void ucf_qrot(torch::Tensor q,torch::Tensor rt,torch::Tensor qr){
    auto st=c10::cuda::getCurrentCUDAStream(); const int Hkv=rt.size(0),G=q.size(1)/Hkv; dim3 grid(Hkv);
    TORCH_CHECK(q.size(0)==1&&q.size(3)==128&&rt.dim()==3&&rt.size(1)==64&&rt.size(2)==128&&qr.numel()==Hkv*G*64&&rt.scalar_type()==at::kFloat,"bad qrot shapes");
    if(G==4) ucf_qrot_kernel<4><<<grid,128,0,st>>>((half*)q.data_ptr(),rt.data_ptr<float>(),(half*)qr.data_ptr(),Hkv);
    else if(G==6) ucf_qrot_kernel<6><<<grid,128,0,st>>>((half*)q.data_ptr(),rt.data_ptr<float>(),(half*)qr.data_ptr(),Hkv);
    else TORCH_CHECK(false,"unsupported G");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
