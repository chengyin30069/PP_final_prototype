// FP8 (e4m3) KV variant of Danny's shared-read kernel (shared_read.cu). Each K/V row is stored as D bytes of e4m3
// plus one FP32 scale per row (per token, per KV head); value = e4m3 * scale. Each lane now loads 4 bytes (4 dims)
// instead of 8, so the kernel reads half the bytes. Everything else (online softmax, reductions, outputs) is unchanged,
// so the same merge kernel is used. Original header follows.
// Shared-read kernel. Same Stage-1 outputs as first_version.cu / attention_split, so the same merge works.
// The first version loads 2 bytes per thread and needs 3 block-wide barriers per 32 tokens. Here:
//  - every lane loads 8 bytes (4 dims) of K and V, R token rows at a time, so a warp keeps kilobytes of loads in flight;
//  - each lane group (one token row wide) runs its own online softmax, so the token loop has no block-wide barrier;
//  - R dot products are reduced inside the group by recursive halving / doubling (reduce-scatter + allgather).
// K/V may be a slice of a larger preallocated buffer (strides are read from the tensors).
#include <torch/extension.h>
#include <cfloat>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

__device__ __forceinline__ void unpack4(uint2 x,float* f){
    float2 a=__half22float2(*reinterpret_cast<half2*>(&x.x)), b=__half22float2(*reinterpret_cast<half2*>(&x.y));
    f[0]=a.x; f[1]=a.y; f[2]=b.x; f[3]=b.y;
}
// each lane holds R partial sums; returns the group-wide sum of row (lane % R)
template<int R,int L>
__device__ __forceinline__ float reduce_scatter(float* s,int lane){
    #pragma unroll
    for(int d=1;d<R;d*=2){
        const bool hi=lane&d;
        #pragma unroll
        for(int i=0;i<R/(2*d);++i){ float lo=s[2*i],h=s[2*i+1]; s[i]=(hi?h:lo)+__shfl_xor_sync(0xffffffff,hi?lo:h,d); }
    }
    float r=s[0];
    #pragma unroll
    for(int e=R;e<L;e*=2) r+=__shfl_xor_sync(0xffffffff,r,e);
    return r;
}
template<int R>
__device__ __forceinline__ void all_gather(float e,float* w,int lane){
    w[0]=e;
    #pragma unroll
    for(int d=1;d<R;d*=2){
        const bool hi=lane&d;
        #pragma unroll
        for(int i=0;i<d;++i){ float a=w[i],o=__shfl_xor_sync(0xffffffff,a,d); w[i]=hi?o:a; w[i+d]=hi?a:o; }
    }
}

__device__ __forceinline__ void unpack4_e4m3(uint32_t x,float* f){
    __half2_raw a=__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(x&0xffffu),__NV_E4M3);
    __half2_raw b=__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(x>>16),__NV_E4M3);
    float2 fa=__half22float2(*reinterpret_cast<half2*>(&a)), fb=__half22float2(*reinterpret_cast<half2*>(&b));
    f[0]=fa.x; f[1]=fa.y; f[2]=fb.x; f[3]=fb.y;
}
template<int D,int G,int R>
__global__ void fp8_split_kernel(const half* __restrict__ q,const uint8_t* __restrict__ k,const uint8_t* __restrict__ v,const float* __restrict__ ks,const float* __restrict__ vs,
                                  float* __restrict__ ms,float* __restrict__ ls,float* __restrict__ ps,
                                  int Hkv,int S0,const int* __restrict__ Sp,int N,int64_t kb,int64_t kh,int64_t vb,int64_t vh,int64_t sb,int64_t sh){
    const int S=Sp?*Sp:S0;                               // length from GPU memory (CUDA Graph) or from the host
    constexpr int L=D/4, GR=128/L;                       // lanes per token row, independent groups per block
    const int split=blockIdx.y, b=blockIdx.x/Hkv, h=blockIdx.x%Hkv;
    const int t=threadIdx.x, lane=t%L, grp=t/L;
    const int begin=(int)((int64_t)S*split/N), end=(int)((int64_t)S*(split+1)/N);
    const int64_t h0=((int64_t)b*Hkv+h)*G;
    const uint32_t* kp=reinterpret_cast<const uint32_t*>(k+b*kb+h*kh)+lane;
    const uint32_t* vp=reinterpret_cast<const uint32_t*>(v+b*vb+h*vh)+lane;
    const float* ksp=ks+b*sb+h*sh; const float* vsp=vs+b*sb+h*sh;
    const float scale=rsqrtf((float)D);
    float qr[G][4], acc[G][4], sm[G], sl[G];
    #pragma unroll
    for(int g=0;g<G;++g){
        unpack4(reinterpret_cast<const uint2*>(q+(h0+g)*D)[lane],qr[g]); sm[g]=-INFINITY; sl[g]=0.f;
        #pragma unroll
        for(int c=0;c<4;++c){ qr[g][c]*=scale; acc[g][c]=0.f; }
    }
    const int myrow=lane&(R-1);
    // Same trip count for every group: shfl below uses the full warp mask, and for D=64 two groups share a warp.
    for(int tile=begin;tile<end;tile+=GR*R){
        const int s0=tile+grp;
        uint32_t ku[R],vu[R]; float kq[R],vq[R];
        #pragma unroll
        for(int r=0;r<R;++r){
            const int64_t pos=s0+GR*r; const bool ok=pos<end;
            ku[r]=ok?kp[pos*L]:0u; vu[r]=ok?vp[pos*L]:0u;
            kq[r]=ok?ksp[pos]:0.f; vq[r]=ok?vsp[pos]:0.f;
        }
        float kf[R][4],vf[R][4];
        #pragma unroll
        for(int r=0;r<R;++r){ unpack4_e4m3(ku[r],kf[r]); unpack4_e4m3(vu[r],vf[r]); }
        const bool mine_ok=s0+GR*myrow<end;
        #pragma unroll
        for(int g=0;g<G;++g){
            float s[R],w[R];
            #pragma unroll
            for(int r=0;r<R;++r) s[r]=kq[r]*(qr[g][0]*kf[r][0]+qr[g][1]*kf[r][1]+qr[g][2]*kf[r][2]+qr[g][3]*kf[r][3]);
            float x=reduce_scatter<R,L>(s,lane); if(!mine_ok) x=-INFINITY;
            float mx=x;
            #pragma unroll
            for(int d=1;d<R;d*=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,d));
            // -FLT_MAX floor: a group with no valid row in this tile must not compute exp(-inf - -inf)
            const float nm=fmaxf(fmaxf(sm[g],mx),-FLT_MAX), a=expf(sm[g]-nm);
            all_gather<R>(expf(x-nm),w,lane);
            float sum=0.f;
            #pragma unroll
            for(int r=0;r<R;++r) sum+=w[r];
            sl[g]=a*sl[g]+sum; sm[g]=nm;
            #pragma unroll
            for(int c=0;c<4;++c){
                float y=a*acc[g][c];
                #pragma unroll
                for(int r=0;r<R;++r) y+=(w[r]*vq[r])*vf[r][c];
                acc[g][c]=y;
            }
        }
    }
    // merge the groups of this block
    __shared__ float A[GR][G][D], M[GR][G], LL[GR][G], W[GR][G];
    #pragma unroll
    for(int g=0;g<G;++g){
        #pragma unroll
        for(int c=0;c<4;++c) A[grp][g][lane*4+c]=acc[g][c];
        if(lane==0){ M[grp][g]=sm[g]; LL[grp][g]=sl[g]; }
    }
    __syncthreads();
    if(t<GR*G){
        const int g=t%G; float mx=-INFINITY;
        #pragma unroll
        for(int i=0;i<GR;++i) mx=fmaxf(mx,M[i][g]);
        W[t/G][g]=expf(M[t/G][g]-mx);
    }
    __syncthreads();
    #pragma unroll
    for(int g=0;g<G;++g){
        const int64_t idx=(h0+g)*N+split;
        if(t<D){
            float y=0.f;
            #pragma unroll
            for(int i=0;i<GR;++i) y+=W[i][g]*A[i][g][t];
            ps[idx*D+t]=y;
        }
        if(t==0){
            float mx=-INFINITY,sum=0.f;
            #pragma unroll
            for(int i=0;i<GR;++i){ mx=fmaxf(mx,M[i][g]); sum+=W[i][g]*LL[i][g]; }
            ms[idx]=mx; ls[idx]=sum;
        }
    }
}


// k,v: uint8 views of float8_e4m3fn tensors (B,Hkv,S,D), rows contiguous; ks,vs: FP32 (B,Hkv,S) scales, may be slices.
static void run_fp8(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor ks,torch::Tensor vs,const int* Sp,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t n){
    auto st=c10::cuda::getCurrentCUDAStream();
    const int Hkv=k.size(1),S=k.size(2),D=q.size(3),G=q.size(1)/Hkv; dim3 grid(q.size(0)*Hkv,n);
    TORCH_CHECK(n<=65535,"n too large");
    TORCH_CHECK(k.scalar_type()==torch::kUInt8&&v.scalar_type()==torch::kUInt8,"K/V must be uint8 views of e4m3");
    TORCH_CHECK(ks.scalar_type()==torch::kFloat&&vs.scalar_type()==torch::kFloat,"scales must be FP32");
    TORCH_CHECK(k.stride(3)==1&&k.stride(2)==D&&v.stride(3)==1&&v.stride(2)==D,"K/V rows must be contiguous");
    TORCH_CHECK(ks.stride(2)==1&&vs.stride(2)==1&&ks.stride(0)==vs.stride(0)&&ks.stride(1)==vs.stride(1),"scales: last dim contiguous, K and V scales same strides");
    TORCH_CHECK(ks.size(2)==S&&vs.size(2)==S,"scale length must match K/V");
    TORCH_CHECK(q.size(0)==k.size(0)&&k.sizes()==v.sizes()&&ks.size(0)==k.size(0)&&ks.size(1)==Hkv,"shapes");
    TORCH_CHECK(m.size(2)==n&&l.size(2)==n&&p.size(2)==n,"m/l/p must have n splits");
    TORCH_CHECK((((uintptr_t)k.data_ptr()|(uintptr_t)v.data_ptr())&3)==0&&(((uintptr_t)q.data_ptr())&7)==0,"alignment");
#define GO(DD,GG) if(D==DD&&G==GG){ fp8_split_kernel<DD,GG,4><<<grid,128,0,st>>>((half*)q.data_ptr(),k.data_ptr<uint8_t>(),v.data_ptr<uint8_t>(),ks.data_ptr<float>(),vs.data_ptr<float>(),m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),Hkv,S,Sp,n,k.stride(0),k.stride(1),v.stride(0),v.stride(1),ks.stride(0),ks.stride(1)); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
    GO(128,6) GO(64,4) GO(128,4) GO(128,1) GO(64,1)
    TORCH_CHECK(false,"unsupported D/G");
}

// lengths from the shapes of K/V (slices of a preallocated buffer are fine)
void launch_fp8(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor ks,torch::Tensor vs,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t n){
    run_fp8(q,k,v,ks,vs,nullptr,m,l,p,n);
}
// CUDA Graph version: k/v/ks/vs are the whole buffers (capacity in dim 2); the current length S is s[0] (int32 on the GPU), S <= capacity
void launch_fp8_dyn(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor ks,torch::Tensor vs,torch::Tensor s,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t n){
    TORCH_CHECK(s.scalar_type()==torch::kInt&&s.is_cuda()&&s.numel()>=1,"s: int32 CUDA tensor");
    run_fp8(q,k,v,ks,vs,s.data_ptr<int>(),m,l,p,n);
}
