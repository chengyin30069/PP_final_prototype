// CUDA Graph version (S, tail, seed and code update read from GPU memory). Approximate decode-attention kernel: coarse scan with PCA-rotated 2-/4-bit keys (64 channels), importance sampling, exact FP16 K and V for the selected tokens, incremental update of the codes.
// One decode step, with an importance-sampled (asymptotically unbiased) tail.
//  stage 1 scan    every token: score from 2-bit / 4-bit keys, shared by the G query heads of one KV head
//  stage 2 select  inclusion probability per token (mean of the G coarse softmax weights), systematic sampling by an integer
//                  prefix sum inside the block, compaction into one list per KV head (atomic counter)
//  stage 3 gather  the list is cut into equal parts (load balance); selected rows use exact FP16 K and V, log-weight - log(pi)
//  stage 4 merge   v2's merge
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
// 1 + code / 2^BITS as a float, with bit operations only
template<int BITS>
__device__ __forceinline__ float level(uint32_t u,int c){
    const int from=c*BITS, to=23-BITS; const uint32_t m=((1u<<BITS)-1u)<<to;
    const uint32_t x=(from<=to)?(u<<(to-from)):(u>>(from-to));
    return __uint_as_float((x&m)|0x3f800000u);
}

// ---------------------------------------------------------------- stage 1
template<int D,int G,int BITS>
__global__ void ucf_scan_kernel(const half* __restrict__ q,const uint32_t* __restrict__ code,const float* __restrict__ sig,
                                half* __restrict__ sc,float* __restrict__ ms,float* __restrict__ ls,int* __restrict__ cnt,
                                int Hkv,int S_,int N,int64_t cb,int64_t ch,int64_t cap_s,int head,int tail_,const int* __restrict__ meta){
    const int S=meta?meta[0]:S_, tail=meta?meta[1]:tail_;
    constexpr int C=32/BITS, L=D/C, GR=128/L, R=(L<8)?L:8;
    const int split=blockIdx.y, x=blockIdx.x, b=x/Hkv, h=x%Hkv, t=threadIdx.x, lane=t%L, grp=t/L;
    const int begin=(int)((int64_t)S*split/N), end=(int)((int64_t)S*(split+1)/N);
    if(split==0&&t==0) cnt[x]=0;
    const uint32_t* cp=code+b*cb+h*ch+lane;
    const float scale=rsqrtf((float)D)*(float)(1<<BITS), shift=1.f+0.5f*(float)((1<<BITS)-1)/(float)(1<<BITS);
    float w[G][C], off[G], m[G], l[G];
    #pragma unroll
    for(int g=0;g<G;++g){
        float o=0.f;
        #pragma unroll
        for(int c=0;c<C;++c){ w[g][c]=__half2float(q[((int64_t)x*G+g)*D+lane*C+c])*sig[(int64_t)x*D+lane*C+c]*scale; o+=w[g][c]; }
        off[g]=-shift*o; m[g]=-FLT_MAX; l[g]=0.f;
    }
    const int myrow=lane&(R-1); const bool own=lane<R;
    half* out=sc+(int64_t)x*cap_s*G;
    for(int tile=begin;tile<end;tile+=GR*R){
        const int s0=tile+grp; uint32_t u[R];
        #pragma unroll
        for(int r=0;r<R;++r){ const int64_t pos=s0+GR*r; u[r]=pos<end?cp[pos*L]:0u; }
        float s[G][R];
        #pragma unroll
        for(int r=0;r<R;++r){
            float y[G];
            #pragma unroll
            for(int g=0;g<G;++g) y[g]=off[g];
            #pragma unroll
            for(int c=0;c<C;++c){
                const float f=level<BITS>(u[r],c);
                #pragma unroll
                for(int g=0;g<G;++g) y[g]+=w[g][c]*f;
            }
            #pragma unroll
            for(int g=0;g<G;++g) s[g][r]=y[g];
        }
        const int64_t pos=s0+GR*myrow; const bool ok=own&&pos<end, in=ok&&pos>=head&&pos<S-tail;   // always-read windows stay out of the normalizer
        #pragma unroll
        for(int g=0;g<G;++g){
            float v=reduce_scatter<R,L>(s[g],lane);
            if(ok) out[pos*G+g]=__float2half_rn(v);
            if(!in) v=-FLT_MAX;
            const float nm=fmaxf(m[g],v); l[g]=l[g]*expf(m[g]-nm)+(in?expf(v-nm):0.f); m[g]=nm;
        }
    }
    __shared__ float RM[4][G], RL[4][G];
    #pragma unroll
    for(int g=0;g<G;++g){
        float mx=m[g];
        #pragma unroll
        for(int d=16;d>0;d/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,d));
        float sum=l[g]*expf(m[g]-mx);
        #pragma unroll
        for(int d=16;d>0;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
        if((t&31)==0){ RM[t>>5][g]=mx; RL[t>>5][g]=sum; }
    }
    __syncthreads();
    if(t<G){
        float mx=fmaxf(fmaxf(RM[0][t],RM[1][t]),fmaxf(RM[2][t],RM[3][t])),sum=0.f;
        for(int i=0;i<4;++i) sum+=RL[i][t]*expf(RM[i][t]-mx);
        const int64_t idx=((int64_t)x*N+split)*G+t; ms[idx]=mx; ls[idx]=sum;
    }
}

// ---------------------------------------------------------------- stage 2
__device__ __forceinline__ uint32_t mix32(uint32_t a){ a^=a>>16; a*=0x85ebca6bu; a^=a>>13; a*=0xc2b2ae35u; a^=a>>16; return a; }
template<int G>
__global__ void ucf_select_kernel(const half* __restrict__ sc,const float* __restrict__ ms,const float* __restrict__ ls,
                                  int* __restrict__ list,float* __restrict__ lpi,int* __restrict__ cnt,
                                  int S_,int N,int cap,float budget,int head,int tail_,uint32_t seed_,int64_t cap_s,const int* __restrict__ meta){
    const int S=meta?meta[0]:S_, tail=meta?meta[1]:tail_; const uint32_t seed=meta?(seed_^mix32((uint32_t)S*2654435761u)):seed_;
    constexpr int FX=20, MAXC=32;
    const int x=blockIdx.x, split=blockIdx.y, t=threadIdx.x, lane=t&31, warp=t>>5;
    __shared__ float RM[4][G], RL[4][G];
    float lz[G];
    {   // log normalizer of every head from all splits
        float mx[G], sm[G];
        #pragma unroll
        for(int g=0;g<G;++g){
            mx[g]=-FLT_MAX; for(int j=t;j<N;j+=128) mx[g]=fmaxf(mx[g],ms[((int64_t)x*N+j)*G+g]);
            #pragma unroll
            for(int d=16;d>0;d/=2) mx[g]=fmaxf(mx[g],__shfl_xor_sync(0xffffffff,mx[g],d));
            if(lane==0) RM[warp][g]=mx[g];
        }
        __syncthreads();
        #pragma unroll
        for(int g=0;g<G;++g){
            mx[g]=fmaxf(fmaxf(RM[0][g],RM[1][g]),fmaxf(RM[2][g],RM[3][g]));
            sm[g]=0.f; for(int j=t;j<N;j+=128){ const int64_t i=((int64_t)x*N+j)*G+g; sm[g]+=ls[i]*expf(ms[i]-mx[g]); }
            #pragma unroll
            for(int d=16;d>0;d/=2) sm[g]+=__shfl_xor_sync(0xffffffff,sm[g],d);
            if(lane==0) RL[warp][g]=sm[g];
        }
        __syncthreads();
        #pragma unroll
        for(int g=0;g<G;++g) lz[g]=mx[g]+logf(RL[0][g]+RL[1][g]+RL[2][g]+RL[3][g]);
    }
    const int begin=(int)((int64_t)S*split/N), end=(int)((int64_t)S*(split+1)/N), per=(end-begin+127)/128;
    const half* in=sc+(int64_t)x*cap_s*G;
    uint32_t pf[MAXC], sum=0;
    for(int c=0;c<per;++c){
        const int64_t pos=begin+t*per+c; uint32_t f=0;
        if(pos<end){
            float p=0.f;
            #pragma unroll
            for(int g=0;g<G;++g) p+=expf(__half2float(in[pos*G+g])-lz[g]);
            p=budget*p/(float)G;
            f=(pos<head||pos>=S-tail||p>=1.f)?(1u<<FX):(uint32_t)(p*(float)(1<<FX));
        }
        pf[c]=f; sum+=f;
    }
    // exclusive integer prefix sum over the 128 threads (exact, so no slot is lost or duplicated)
    uint32_t inc=sum;
    #pragma unroll
    for(int d=1;d<32;d*=2){ const uint32_t y=__shfl_up_sync(0xffffffff,inc,d); if(lane>=d) inc+=y; }
    __shared__ uint32_t WT[4]; __shared__ int OFF;
    if(lane==31) WT[warp]=inc;
    __syncthreads();
    uint32_t cur=inc-sum; for(int i=0;i<warp;++i) cur+=WT[i];
    const uint32_t total=WT[0]+WT[1]+WT[2]+WT[3], u=mix32(seed^mix32((uint32_t)x*7919u+(uint32_t)split))&((1u<<FX)-1u);
    if(t==0) OFF=atomicAdd(&cnt[x],(int)((total+u)>>FX));
    __syncthreads();
    cur+=u;
    for(int c=0;c<per;++c){
        const uint32_t nx=cur+pf[c];
        if((nx>>FX)>(cur>>FX)){
            const int slot=OFF+(int)(cur>>FX);
            if(slot<cap){ list[(int64_t)x*cap+slot]=begin+t*per+c; lpi[(int64_t)x*cap+slot]=logf((float)pf[c]*(1.f/(float)(1<<FX))); }
        }
        cur=nx;
    }
}

// ---------------------------------------------------------------- stage 3
template<int D,int G,int R>
__global__ void ucf_gather_kernel(const half* __restrict__ q,const half* __restrict__ k,const half* __restrict__ v,
                                  const int* __restrict__ list,const float* __restrict__ lpi,const int* __restrict__ cnt,
                                  float* __restrict__ ms,float* __restrict__ ls,float* __restrict__ ps,
                                  int Hkv,int P,int cap,int64_t kb,int64_t kh,int64_t vb,int64_t vh){
    constexpr int L=D/4, GR=128/L;
    const int part=blockIdx.y, x=blockIdx.x, b=x/Hkv, h=x%Hkv, t=threadIdx.x, lane=t%L, grp=t/L;
    const int n=min(cnt[x],cap), begin=(int)((int64_t)n*part/P), end=(int)((int64_t)n*(part+1)/P);
    const int64_t h0=(int64_t)x*G; const int* li=list+(int64_t)x*cap; const float* lw=lpi+(int64_t)x*cap;
    const uint2* kp=reinterpret_cast<const uint2*>(k+b*kb+h*kh)+lane;
    const uint2* vp=reinterpret_cast<const uint2*>(v+b*vb+h*vh)+lane;
    const float scale=rsqrtf((float)D);
    float qr[G][4], acc[G][4], sm[G], sl[G];
    #pragma unroll
    for(int g=0;g<G;++g){
        unpack4(reinterpret_cast<const uint2*>(q+(h0+g)*D)[lane],qr[g]); sm[g]=-FLT_MAX; sl[g]=0.f;
        #pragma unroll
        for(int c=0;c<4;++c){ qr[g][c]*=scale; acc[g][c]=0.f; }
    }
    const int myrow=lane&(R-1);
    for(int tile=begin;tile<end;tile+=GR*R){
        const int s0=tile+grp; uint2 ku[R],vu[R]; int row[R];
        #pragma unroll
        for(int r=0;r<R;++r){ const int j=s0+GR*r; row[r]=j<end?li[j]:-1; }
        const int mj=s0+GR*myrow; const bool mine=mj<end; const float mylp=mine?lw[mj]:0.f;
        #pragma unroll
        for(int r=0;r<R;++r){
            const int64_t p=(int64_t)row[r]*L;
            ku[r]=row[r]>=0?kp[p]:make_uint2(0,0); vu[r]=row[r]>=0?vp[p]:make_uint2(0,0);
        }
        float kf[R][4],vf[R][4];
        #pragma unroll
        for(int r=0;r<R;++r){ unpack4(ku[r],kf[r]); unpack4(vu[r],vf[r]); }
        #pragma unroll
        for(int g=0;g<G;++g){
            float s[R],w[R];
            #pragma unroll
            for(int r=0;r<R;++r) s[r]=qr[g][0]*kf[r][0]+qr[g][1]*kf[r][1]+qr[g][2]*kf[r][2]+qr[g][3]*kf[r][3];
            float y=reduce_scatter<R,L>(s,lane); y=mine?y-mylp:-FLT_MAX;
            float mx=y;
            #pragma unroll
            for(int d=1;d<R;d*=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,d));
            const float nm=fmaxf(sm[g],mx), a=expf(sm[g]-nm);
            all_gather<R>(mine?expf(y-nm):0.f,w,lane);
            float sum=0.f;
            #pragma unroll
            for(int r=0;r<R;++r) sum+=w[r];
            sl[g]=a*sl[g]+sum; sm[g]=nm;
            #pragma unroll
            for(int c=0;c<4;++c){
                float z=a*acc[g][c];
                #pragma unroll
                for(int r=0;r<R;++r) z+=w[r]*vf[r][c];
                acc[g][c]=z;
            }
        }
    }
    __shared__ float A[GR][G][D], M[GR][G], LL[GR][G], W[GR][G];
    #pragma unroll
    for(int g=0;g<G;++g){
        #pragma unroll
        for(int c=0;c<4;++c) A[grp][g][lane*4+c]=acc[g][c];
        if(lane==0){ M[grp][g]=sm[g]; LL[grp][g]=sl[g]; }
    }
    __syncthreads();
    if(t<GR*G){
        const int g=t%G; float mx=-FLT_MAX;
        #pragma unroll
        for(int i=0;i<GR;++i) mx=fmaxf(mx,M[i][g]);
        W[t/G][g]=expf(M[t/G][g]-mx);
    }
    __syncthreads();
    #pragma unroll
    for(int g=0;g<G;++g){
        const int64_t idx=(h0+g)*P+part;
        if(t<D){
            float y=0.f;
            #pragma unroll
            for(int i=0;i<GR;++i) y+=W[i][g]*A[i][g][t];
            ps[idx*D+t]=y;
        }
        if(t==0){
            float mx=-FLT_MAX,sum=0.f;
            #pragma unroll
            for(int i=0;i<GR;++i){ mx=fmaxf(mx,M[i][g]); sum+=W[i][g]*LL[i][g]; }
            ms[idx]=mx; ls[idx]=sum;
        }
    }
}

constexpr int MERGE_MAX=1024;
template<int D>
__global__ void merge2_kernel(const float* __restrict__ m,const float* __restrict__ l,const float* __restrict__ p,half* out,int N){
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


// ---------------------------------------------------------------- key codes
template<int D,int BITS>
__global__ void ucf_encode_kernel(const half* __restrict__ k,const float* __restrict__ mu,const float* __restrict__ sig,uint32_t* __restrict__ code,
                                  int Hkv,int begin,int end,int N,int64_t kb,int64_t kh,int64_t cb,int64_t ch){
    constexpr int C=32/BITS, L=D/C, GR=128/L; const int x=blockIdx.x,b=x/Hkv,h=x%Hkv,t=threadIdx.x,lane=t%L,grp=t/L;
    const int lo=begin+(int)((int64_t)(end-begin)*blockIdx.y/N), hi=begin+(int)((int64_t)(end-begin)*(blockIdx.y+1)/N);
    float m[C], inv[C];
    #pragma unroll
    for(int c=0;c<C;++c){ const int64_t i=(int64_t)x*D+lane*C+c; m[c]=mu[i]; inv[c]=1.f/sig[i]; }
    const float half_levels=(float)(1<<(BITS-1)), top=(float)((1<<BITS)-1);
    for(int64_t pos=lo+grp;pos<hi;pos+=GR){
        const half* r=k+b*kb+h*kh+pos*D+lane*C; uint32_t w=0;
        #pragma unroll
        for(int c=0;c<C;++c){ const float z=floorf((__half2float(r[c])-m[c])*inv[c])+half_levels; w|=(uint32_t)fminf(fmaxf(z,0.f),top)<<(c*BITS); }
        code[b*cb+h*ch+pos*L+lane]=w;
    }
}
// ---------------------------------------------------------------- launches
void ucf_scan(torch::Tensor q,torch::Tensor code,torch::Tensor sig,torch::Tensor sc,torch::Tensor ms,torch::Tensor ls,torch::Tensor cnt,int64_t S,int64_t n,int64_t bits,int64_t head,int64_t tail,torch::Tensor meta){
    const int* MP=meta.numel()?meta.data_ptr<int>():nullptr;
    auto st=c10::cuda::getCurrentCUDAStream();
    const int Hkv=code.size(1),D=q.size(3),G=q.size(1)/Hkv; dim3 grid(q.size(0)*Hkv,n);
    TORCH_CHECK(code.scalar_type()==at::kInt&&code.size(3)==D*bits/32&&code.stride(2)==code.size(3)&&code.size(2)>=S&&sc.size(1)>=S&&sc.size(2)==G&&sig.numel()==q.size(0)*Hkv*D,"bad scan shapes");
#define SCAN(DD,GG,BB) if(D==DD&&G==GG&&bits==BB){ ucf_scan_kernel<DD,GG,BB><<<grid,128,0,st>>>((half*)q.data_ptr(),(uint32_t*)code.data_ptr(),sig.data_ptr<float>(),(half*)sc.data_ptr(),ms.data_ptr<float>(),ls.data_ptr<float>(),cnt.data_ptr<int>(),Hkv,S,n,code.stride(0),code.stride(1),sc.size(1),(int)head,(int)tail,MP); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
    SCAN(128,6,2) SCAN(128,6,4) SCAN(64,6,2) SCAN(64,6,4) SCAN(64,4,2) SCAN(64,4,4) SCAN(128,4,2) SCAN(128,4,4)
    TORCH_CHECK(false,"unsupported D/G/bits");
}
void ucf_select(torch::Tensor sc,torch::Tensor ms,torch::Tensor ls,torch::Tensor list,torch::Tensor lpi,torch::Tensor cnt,int64_t S,int64_t n,double budget,int64_t head,int64_t tail,int64_t seed,torch::Tensor meta){
    const int* MP=meta.numel()?meta.data_ptr<int>():nullptr;
    auto st=c10::cuda::getCurrentCUDAStream(); const int X=cnt.numel(),G=sc.size(2),cap=list.size(1); dim3 grid(X,n);
    TORCH_CHECK((S+n-1)/n<=128*32-128&&(!MP||(sc.size(1)+n-1)/n<=128*32-128),"split too long for select");
#define SEL(GG) if(G==GG){ ucf_select_kernel<GG><<<grid,128,0,st>>>((half*)sc.data_ptr(),ms.data_ptr<float>(),ls.data_ptr<float>(),list.data_ptr<int>(),lpi.data_ptr<float>(),cnt.data_ptr<int>(),S,n,cap,(float)budget,(int)head,(int)tail,(uint32_t)seed,sc.size(1),MP); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
    SEL(6) SEL(4)
    TORCH_CHECK(false,"unsupported G");
}
void ucf_gather(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor list,torch::Tensor lpi,torch::Tensor cnt,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t P){
    auto st=c10::cuda::getCurrentCUDAStream(); const int Hkv=k.size(1),D=q.size(3),G=q.size(1)/Hkv,cap=list.size(1); dim3 grid(q.size(0)*Hkv,P);
    TORCH_CHECK(k.stride(3)==1&&k.stride(2)==D&&v.stride(3)==1&&v.stride(2)==D,"K/V rows must be contiguous");
#define GAT(DD,GG) if(D==DD&&G==GG){ ucf_gather_kernel<DD,GG,4><<<grid,128,0,st>>>((half*)q.data_ptr(),(half*)k.data_ptr(),(half*)v.data_ptr(),list.data_ptr<int>(),lpi.data_ptr<float>(),cnt.data_ptr<int>(),m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),Hkv,P,cap,k.stride(0),k.stride(1),v.stride(0),v.stride(1)); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
    GAT(128,6) GAT(64,4) GAT(128,4)
    TORCH_CHECK(false,"unsupported D/G");
}

void ucf_encode(torch::Tensor k,torch::Tensor mu,torch::Tensor sig,torch::Tensor code,int64_t begin,int64_t end,int64_t bits){
    auto st=c10::cuda::getCurrentCUDAStream(); const int Hkv=k.size(1),D=k.size(3); const int n=(end-begin)>4096?64:1; dim3 grid(k.size(0)*Hkv,n);
    TORCH_CHECK(k.stride(2)==D&&code.stride(2)==code.size(3)&&code.size(2)>=end&&k.size(2)>=end&&code.size(3)==D*bits/32,"bad encode shapes");
#define ENC(DD,BB) if(D==DD&&bits==BB){ ucf_encode_kernel<DD,BB><<<grid,128,0,st>>>((half*)k.data_ptr(),mu.data_ptr<float>(),sig.data_ptr<float>(),(uint32_t*)code.data_ptr(),Hkv,begin,end,n,k.stride(0),k.stride(1),code.stride(0),code.stride(1)); C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
    ENC(128,2) ENC(128,4) ENC(64,2) ENC(64,4)
    TORCH_CHECK(false,"unsupported D/bits");
}
void ucf_merge(torch::Tensor m,torch::Tensor l,torch::Tensor p,torch::Tensor out){
    auto st=c10::cuda::getCurrentCUDAStream(); const int D=out.size(3),N=m.size(2),blocks=out.size(0)*out.size(1);
    if(D==128) merge2_kernel<128><<<blocks,128,0,st>>>(m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),(half*)out.data_ptr(),N);
    else if(D==64) merge2_kernel<64><<<blocks,128,0,st>>>(m.data_ptr<float>(),l.data_ptr<float>(),p.data_ptr<float>(),(half*)out.data_ptr(),N);
    else TORCH_CHECK(false,"unsupported D");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------- rotation of the query (PCA basis of the keys), 64 channels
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
// ---------------------------------------------------------------- incremental update of the coarse codes: rows [begin,begin+rows) of K are rotated, quantized and packed
//  grid (KV heads, ceil(rows/8)); 128 threads work on two rows at a time, one thread per channel; codes go through shared memory, 16 (2-bit) / 8 (4-bit) channels per word
template<int BITS>
__global__ void ucf_append_kernel(const half* __restrict__ k,const float* __restrict__ rt,const float* __restrict__ mu,const float* __restrict__ sig,uint32_t* __restrict__ code,
                                  int Hkv,int begin_,int rows,int64_t kb,int64_t kh,int64_t cb,int64_t ch,const int* __restrict__ meta){
    if(meta&&!meta[3]) return; const int begin=meta?meta[2]:begin_;
    constexpr int D=128, DC=64, C=32/BITS, WPR=DC/C, hi=1<<(BITS-1), top=(1<<BITS)-1, CH=8;
    const int x=blockIdx.x, b=x/Hkv, h=x%Hkv, y0=blockIdx.y*CH, t=threadIdx.x, slot=t/DC, c=t%DC, nrow=min(CH,rows-y0);
    __shared__ unsigned char cv[2][DC];
    const float* rw=rt+((int64_t)x*DC+c)*D; const float m=mu[(int64_t)x*DC+c], inv=1.f/sig[(int64_t)x*DC+c];
    const half* kp=k+b*kb+h*kh;
    for(int r=0;r<nrow;r+=2){
        const int rr=r+slot;
        if(rr<nrow){
            const uint2* kr=reinterpret_cast<const uint2*>(kp+((int64_t)(begin+y0+rr))*D); float y=0.f;
            #pragma unroll
            for(int j=0;j<D/4;++j){ const float4 a=reinterpret_cast<const float4*>(rw)[j]; float f[4]; unpack4(kr[j],f); y+=a.x*f[0]+a.y*f[1]+a.z*f[2]+a.w*f[3]; }
            const float z=floorf((y-m)*inv)+(float)hi;
            cv[slot][c]=(unsigned char)fminf(fmaxf(z,0.f),(float)top);
        }
        __syncthreads();
        const int s2=t/WPR, w=t%WPR;                                // one thread per word of the two rows
        if(s2<2&&r+s2<nrow){
            uint32_t u=0;
            #pragma unroll
            for(int i=0;i<C;++i) u|=(uint32_t)cv[s2][w*C+i]<<(i*BITS);
            code[b*cb+h*ch+(int64_t)(begin+y0+r+s2)*WPR+w]=u;
        }
        __syncthreads();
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
void ucf_append(torch::Tensor k,torch::Tensor rt,torch::Tensor mu,torch::Tensor sig,torch::Tensor code,int64_t begin,int64_t rows,int64_t bits,torch::Tensor meta){
    const int* MP=meta.numel()?meta.data_ptr<int>():nullptr;
    auto st=c10::cuda::getCurrentCUDAStream(); const int Hkv=k.size(1),B=k.size(0); dim3 grid(B*Hkv,(rows+7)/8);
    TORCH_CHECK(B==1&&k.size(3)==128&&k.stride(2)==128&&rt.size(1)==64&&rt.size(2)==128&&mu.numel()==Hkv*64&&sig.numel()==Hkv*64&&code.size(3)==64*bits/32&&code.stride(2)==code.size(3)&&code.size(2)>=begin+rows&&k.size(2)>=begin+rows&&rows>0,"bad append shapes");
    if(bits==2) ucf_append_kernel<2><<<grid,128,0,st>>>((half*)k.data_ptr(),rt.data_ptr<float>(),mu.data_ptr<float>(),sig.data_ptr<float>(),(uint32_t*)code.data_ptr(),Hkv,begin,rows,k.stride(0),k.stride(1),code.stride(0),code.stride(1),MP);
    else if(bits==4) ucf_append_kernel<4><<<grid,128,0,st>>>((half*)k.data_ptr(),rt.data_ptr<float>(),mu.data_ptr<float>(),sig.data_ptr<float>(),(uint32_t*)code.data_ptr(),Hkv,begin,rows,k.stride(0),k.stride(1),code.stride(0),code.stride(1),MP);
    else TORCH_CHECK(false,"unsupported bits");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------- bookkeeping once per decode step (before the first layer), so a CUDA Graph can replay every step
//  meta: [0] S = position + 1, [1] tail window, [2] first row of the batch to encode, [3] encode this step (0/1), [4] number of encoded tokens (state kept between steps)
__global__ void book_kernel(const int64_t* __restrict__ pos,int* __restrict__ meta,int batch,int tail){
    const int S=(int)pos[0]+1; int n=meta[4]; const int d=(S-n>=batch+tail)?1:0;
    meta[2]=n; meta[3]=d; if(d) n+=batch; meta[4]=n; meta[0]=S; meta[1]=max(tail,S-n);
}
void ucf_book(torch::Tensor pos,torch::Tensor meta,int64_t batch,int64_t tail){
    TORCH_CHECK(pos.scalar_type()==at::kLong&&meta.scalar_type()==at::kInt&&meta.numel()>=5,"bad book tensors");
    book_kernel<<<1,1,0,c10::cuda::getCurrentCUDAStream()>>>(pos.data_ptr<int64_t>(),meta.data_ptr<int>(),(int)batch,(int)tail); C10_CUDA_KERNEL_LAUNCH_CHECK();
}
