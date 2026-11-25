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

template<int D,int G,int R>
__global__ void shared_read_split_kernel(const half* __restrict__ q,const half* __restrict__ k,const half* __restrict__ v,
                                  float* __restrict__ ms,float* __restrict__ ls,float* __restrict__ ps,
                                  int Hkv,int S,int N,int64_t kb,int64_t kh,int64_t vb,int64_t vh){
    constexpr int L=D/4, GR=128/L;                       // lanes per token row, independent groups per block
    const int split=blockIdx.y, b=blockIdx.x/Hkv, h=blockIdx.x%Hkv;
    const int t=threadIdx.x, lane=t%L, grp=t/L;
    const int begin=(int)((int64_t)S*split/N), end=(int)((int64_t)S*(split+1)/N);
    const int64_t h0=((int64_t)b*Hkv+h)*G;
    const uint2* kp=reinterpret_cast<const uint2*>(k+b*kb+h*kh)+lane;
    const uint2* vp=reinterpret_cast<const uint2*>(v+b*vb+h*vh)+lane;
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
        uint2 ku[R],vu[R];
        #pragma unroll
        for(int r=0;r<R;++r){
            const int64_t pos=s0+GR*r; const bool ok=pos<end;
            ku[r]=ok?kp[pos*L]:make_uint2(0,0); vu[r]=ok?vp[pos*L]:make_uint2(0,0);
        }
        float kf[R][4],vf[R][4];
        #pragma unroll
        for(int r=0;r<R;++r){ unpack4(ku[r],kf[r]); unpack4(vu[r],vf[r]); }
        const bool mine_ok=s0+GR*myrow<end;
        #pragma unroll
        for(int g=0;g<G;++g){
            float s[R],w[R];
            #pragma unroll
            for(int r=0;r<R;++r) s[r]=qr[g][0]*kf[r][0]+qr[g][1]*kf[r][1]+qr[g][2]*kf[r][2]+qr[g][3]*kf[r][3];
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
                for(int r=0;r<R;++r) y+=w[r]*vf[r][c];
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

constexpr int MERGE_MAX=1024;
template<int D>
__global__ void shared_read_merge_kernel(const float* __restrict__ m,const float* __restrict__ l,const float* __restrict__ p,half* out,int N){
    const int t=threadIdx.x, warp=t>>5; const int64_t base=(int64_t)blockIdx.x*N;
    __shared__ float W[MERGE_MAX], red[4];
    float mx=-INFINITY;
    for(int i=t;i<N;i+=128) mx=fmaxf(mx,m[base+i]);
    #pragma unroll
    for(int d=16;d>0;d/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,d));
    if((t&31)==0) red[warp]=mx;
    __syncthreads();
    mx=fmaxf(fmaxf(red[0],red[1]),fmaxf(red[2],red[3]));
    __syncthreads();
    float sum=0.f;
    for(int i=t;i<N;i+=128){ const float w=expf(m[base+i]-mx); W[i]=w; sum+=w*l[base+i]; }
    #pragma unroll
    for(int d=16;d>0;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
    if((t&31)==0) red[warp]=sum;
    __syncthreads();
    const float denom=red[0]+red[1]+red[2]+red[3];
    constexpr int parts=128/D; const int part=t/D, d=t%D;
    float acc=0.f; int i=part;
    for(;i+parts*7<N;i+=parts*8){
        float x[8];
        #pragma unroll
        for(int j=0;j<8;++j) x[j]=p[(base+i+parts*j)*D+d];
        #pragma unroll
        for(int j=0;j<8;++j) acc+=W[i+parts*j]*x[j];
    }
    for(;i<N;i+=parts) acc+=W[i]*p[(base+i)*D+d];
    if constexpr(parts>1){
        __shared__ float tmp[128]; tmp[t]=acc; __syncthreads();
        if(part==0){ acc=0.f; for(int j=0;j<parts;++j) acc+=tmp[d+D*j]; }
    }
    if(part==0) out[(int64_t)blockIdx.x*D+d]=__float2half_rn(acc/denom);
}

void launch_shared_read(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t n){
    auto st=c10::cuda::getCurrentCUDAStream();
    const int Hkv=k.size(1),S=k.size(2),D=q.size(3),G=q.size(1)/Hkv; dim3 grid(q.size(0)*Hkv,n);
    TORCH_CHECK(n<=65535,"n too large");
    TORCH_CHECK(k.stride(3)==1&&k.stride(2)==D&&v.stride(3)==1&&v.stride(2)==D,"K/V rows must be contiguous");
    TORCH_CHECK((((uintptr_t)q.data_ptr()|(uintptr_t)k.data_ptr()|(uintptr_t)v.data_ptr())&7)==0,"Q/K/V must be 8-byte aligned");
#define GO(DD,GG) if(D==DD&&G==GG){ shared_read_split_kernel<DD,GG,4><<<grid,128,0,st>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),Hkv,S,n,k.stride(0),k.stride(1),v.stride(0),v.stride(1)); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
    GO(128,6) GO(64,4) GO(128,4) GO(128,1) GO(64,1)
    TORCH_CHECK(false,"unsupported D/G");
}
void launch_shared_read_merge(torch::Tensor m,torch::Tensor l,torch::Tensor p,torch::Tensor out){
    auto st=c10::cuda::getCurrentCUDAStream(); const int D=out.size(3), N=m.size(2);
    TORCH_CHECK(N<=MERGE_MAX,"N too large for this merge");
    const int blocks=out.size(0)*out.size(1);
    if(D==128) shared_read_merge_kernel<128><<<blocks,128,0,st>>>(m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),(half*)out.data_ptr(),N);
    else if(D==64) shared_read_merge_kernel<64><<<blocks,128,0,st>>>(m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),(half*)out.data_ptr(),N);
    else TORCH_CHECK(false,"unsupported D");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
