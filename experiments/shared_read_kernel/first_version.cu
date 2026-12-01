// Prototype: one CTA owns (batch, KV head, split) and serves all G query heads that share that KV head,
// so each K/V row is read from memory once instead of G times. Same Stage-1 outputs/layout as attention_split.
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

template<int D,int G>
__global__ void gqa_split_kernel(const half* q,const half* k,const half* v,float* ms,float* ls,float* ps,int Hkv,int S,int N) {
    int split=blockIdx.y; int64_t bk=blockIdx.x; int b=bk/Hkv, kh=bk%Hkv;
    int t=threadIdx.x, lane=t&31, warp=t>>5;
    int begin=(int)((int64_t)S*split/N), end=(int)((int64_t)S*(split+1)/N);
    int64_t h0=((int64_t)b*Hkv+kh)*G, ko=bk*S*D;
    const float scale=rsqrtf((float)D);
    float qr[G][D/32];
    for(int g=0;g<G;++g) for(int d=0;d<D/32;++d) qr[g][d]=__half2float(q[(h0+g)*D+lane+32*d])*scale;
    __shared__ float w[G][32], sm[G], sl[G], sa[G];
    if(t<G){ sm[t]=-INFINITY; sl[t]=0.f; }
    __syncthreads();
    float acc[G]; for(int g=0;g<G;++g) acc[g]=0.f;
    constexpr int parts=128/D;               // D=64: two thread halves take 16 tokens each
    const int part=t/D, dim=t%D;
    for(int base=begin;base<end;base+=32){
        for(int j=warp;j<32;j+=4){
            int pos=base+j; float s[G];
            #pragma unroll
            for(int g=0;g<G;++g) s[g]=0.f;
            if(pos<end){
                #pragma unroll
                for(int d=0;d<D/32;++d){
                    float kv=__half2float(k[ko+(int64_t)pos*D+lane+32*d]);
                    #pragma unroll
                    for(int g=0;g<G;++g) s[g]+=qr[g][d]*kv;
                }
            }
            #pragma unroll
            for(int g=0;g<G;++g){
                #pragma unroll
                for(int delta=16;delta>0;delta/=2) s[g]+=__shfl_down_sync(0xffffffff,s[g],delta);
                if(lane==0) w[g][j]=pos<end?s[g]:-INFINITY;
            }
        }
        __syncthreads();
        for(int g=warp;g<G;g+=4){
            float score=w[g][lane], mx=score;
            #pragma unroll
            for(int delta=16;delta>0;delta/=2) mx=fmaxf(mx,__shfl_down_sync(0xffffffff,mx,delta));
            mx=__shfl_sync(0xffffffff,mx,0);
            float nm=fmaxf(sm[g],mx), e=expf(score-nm); w[g][lane]=e; float sum=e;
            #pragma unroll
            for(int delta=16;delta>0;delta/=2) sum+=__shfl_down_sync(0xffffffff,sum,delta);
            if(lane==0){ float a=expf(sm[g]-nm); sa[g]=a; sl[g]=a*sl[g]+sum; sm[g]=nm; }
        }
        __syncthreads();
        #pragma unroll
        for(int g=0;g<G;++g) acc[g]*=sa[g];
        for(int j=part*(32/parts);j<(part+1)*(32/parts) && base+j<end;++j){
            float vv=__half2float(v[ko+(int64_t)(base+j)*D+dim]);
            #pragma unroll
            for(int g=0;g<G;++g) acc[g]+=w[g][j]*vv;
        }
        __syncthreads();
    }
    if constexpr(parts>1){
        __shared__ float tmp[G][128];
        for(int g=0;g<G;++g) tmp[g][t]=acc[g];
        __syncthreads();
        if(part==0) for(int g=0;g<G;++g) acc[g]=tmp[g][dim]+tmp[g][dim+D];
    }
    for(int g=0;g<G;++g){
        int64_t idx=(h0+g)*N+split;
        if(part==0) ps[idx*D+dim]=acc[g];
        if(t==0){ ms[idx]=sm[g]; ls[idx]=sl[g]; }
    }
}
void launch_gqa(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t n){
    auto st=c10::cuda::getCurrentCUDAStream();
    int Hkv=k.size(1),S=k.size(2),D=q.size(3),G=q.size(1)/Hkv; dim3 grid(q.size(0)*Hkv,n);
    TORCH_CHECK(n<=65535,"n too large");
#define GO(DD,GG) if(D==DD&&G==GG){ gqa_split_kernel<DD,GG><<<grid,128,0,st>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),Hkv,S,n); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
    GO(128,6) GO(64,4) GO(128,4) GO(128,1) GO(64,1)
    TORCH_CHECK(false,"unsupported D/G in prototype");
}
