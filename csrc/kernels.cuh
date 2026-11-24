#pragma once
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

void launch_unsplit(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out, bool legacy_d256);
void launch_split(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor m, torch::Tensor l, torch::Tensor p, int64_t n, bool legacy_d256, bool shared_read);
bool launch_shared_read(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor m, torch::Tensor l, torch::Tensor p, int64_t n);
void launch_merge(torch::Tensor m, torch::Tensor l, torch::Tensor p, torch::Tensor out);

#ifdef __CUDACC__
// Four warps cooperatively process a 32-token tile. Warp dot products read
// adjacent head dimensions; dimension threads accumulate coalesced V loads.
template<int D, bool Split>
__global__ void attention_kernel(const half* q, const half* k, const half* v,
                                 half* out, float* ms, float* ls, float* ps,
                                 int Hq, int Hkv, int S, int N) {
    int h = blockIdx.x % Hq, b = blockIdx.x / Hq;
    int split = blockIdx.y + blockIdx.z * gridDim.y;
    if (split >= N) return;
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    int kh = h / (Hq / Hkv);
    // Balanced nonempty partitions even when N is not a divisor of S.
    int begin = (int)((int64_t)S * split / N);
    int end = (int)((int64_t)S * (split + 1) / N);
    int64_t qo = ((int64_t)b * Hq + h) * D;
    int64_t ko = ((int64_t)b * Hkv + kh) * S * D;
    float qr[D / 32];
    #pragma unroll
    for (int d=0; d<D/32; ++d) qr[d] = __half2float(q[qo + lane + 32*d]);
    __shared__ float weights[32];
    __shared__ float state[4]; // running max, denominator, rescale, tile denominator
    if (t==0) { state[0] = -INFINITY; state[1] = 0.f; }
    __syncthreads();
    float acc=0.f;
    for (int base=begin; base<end; base+=32) {
        for (int j=warp; j<32; j+=4) {
            int pos=base+j;
            float score=0.f;
            if (pos<end) {
                #pragma unroll
                for (int d=0; d<D/32; ++d)
                    score += qr[d] * __half2float(k[ko + (int64_t)pos*D + lane+32*d]);
            }
            for (int delta=16; delta>0; delta/=2)
                score += __shfl_down_sync(0xffffffff, score, delta);
            if (lane==0) weights[j] = pos<end ? score * rsqrtf((float)D) : -INFINITY;
        }
        __syncthreads();
        if (warp==0) {
            float score=weights[lane], mx=score;
            for (int delta=16; delta>0; delta/=2)
                mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, delta));
            mx=__shfl_sync(0xffffffff, mx, 0);
            float new_m=fmaxf(state[0],mx);
            float w=expf(score-new_m);
            weights[lane]=w;
            float sum=w;
            for (int delta=16; delta>0; delta/=2)
                sum+=__shfl_down_sync(0xffffffff,sum,delta);
            if (lane==0) {
                float alpha=expf(state[0]-new_m);
                state[2]=alpha;
                state[1]=alpha*state[1]+sum;
                state[0]=new_m;
            }
        }
        __syncthreads();
        if (t<D) {
            acc*=state[2];
            for (int j=0; j<32 && base+j<end; ++j)
                acc += weights[j] * __half2float(v[ko+(int64_t)(base+j)*D+t]);
        }
        __syncthreads();
    }
    int64_t idx=((int64_t)b*Hq+h)*N+split;
    if constexpr (Split) {
        if (t<D) ps[idx*D+t]=acc;
        if (t==0) { ms[idx]=state[0]; ls[idx]=state[1]; }
    } else {
        if (t<D) out[qo+t]=__float2half_rn(acc/state[1]);
    }
}

// One CTA owns all 256 output dimensions and computes one set of weights.
template<bool Split>
__global__ void attention_kernel_d256(const half* q, const half* k, const half* v,
                                 half* out, float* ms, float* ls, float* ps,
                                 int Hq, int Hkv, int S, int N,
                                 int64_t kb, int64_t kh_stride, int64_t vb, int64_t vh_stride) {
    constexpr int D = 256;
    int h = blockIdx.x % Hq, b = blockIdx.x / Hq;
    int split = blockIdx.y + blockIdx.z * gridDim.y;
    if (split >= N) return;
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    int kh = h / (Hq / Hkv);
    // Balanced nonempty partitions even when N is not a divisor of S.
    int64_t begin = (int64_t)S * split / N;
    int64_t end = (int64_t)S * (split + 1) / N;
    int64_t qo = ((int64_t)b * Hq + h) * D;
    int64_t ko = b * kb + kh * kh_stride;
    int64_t vo = b * vb + kh * vh_stride;
    float qr[D / 32];
    #pragma unroll
    for (int d=0; d<D/32; ++d) qr[d] = __half2float(q[qo + lane + 32*d]);
    __shared__ float weights[32];
    __shared__ float state[4]; // running max, denominator, rescale, tile denominator
    if (t==0) { state[0] = -INFINITY; state[1] = 0.f; }
    __syncthreads();
    float acc_lo=0.f, acc_hi=0.f;
    for (int64_t base=begin; base<end; base+=32) {
        for (int j=warp; j<32; j+=4) {
            int64_t pos=base+j;
            float score=0.f;
            if (pos<end) {
                #pragma unroll
                for (int d=0; d<D/32; ++d)
                    score += qr[d] * __half2float(k[ko + (int64_t)pos*D + lane+32*d]);
            }
            for (int delta=16; delta>0; delta/=2)
                score += __shfl_down_sync(0xffffffff, score, delta);
            if (lane==0) weights[j] = pos<end ? score * rsqrtf((float)D) : -INFINITY;
        }
        __syncthreads();
        if (warp==0) {
            float score=weights[lane], mx=score;
            for (int delta=16; delta>0; delta/=2)
                mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, delta));
            mx=__shfl_sync(0xffffffff, mx, 0);
            float new_m=fmaxf(state[0],mx);
            float w=expf(score-new_m);
            weights[lane]=w;
            float sum=w;
            for (int delta=16; delta>0; delta/=2)
                sum+=__shfl_down_sync(0xffffffff,sum,delta);
            if (lane==0) {
                float alpha=expf(state[0]-new_m);
                state[2]=alpha;
                state[1]=alpha*state[1]+sum;
                state[0]=new_m;
            }
        }
        __syncthreads();
        acc_lo *= state[2];
        acc_hi *= state[2];
        for (int j=0; j<32 && base+j<end; ++j) {
            const auto offset = vo + (base+j)*D + t;
            const float w = weights[j];
            acc_lo += w * __half2float(v[offset]);
            acc_hi += w * __half2float(v[offset+128]);
        }
        __syncthreads();
    }
    int64_t idx=((int64_t)b*Hq+h)*N+split;
    if constexpr (Split) {
        ps[idx*D+t] = acc_lo;
        ps[idx*D+t+128] = acc_hi;
        if (t==0) { ms[idx]=state[0]; ls[idx]=state[1]; }
    } else {
        out[qo+t] = __float2half_rn(acc_lo/state[1]);
        out[qo+t+128] = __float2half_rn(acc_hi/state[1]);
    }
}

// Runtime-D path. One CTA owns 128 output dimensions; additional tiles
// recompute the same attention weights, avoiding a fixed-size register array
// or a limit on head dimension. Only tile 0 owns the shared partial m/l.
template<bool Split>
__global__ void attention_runtime_kernel(const half* q, const half* k, const half* v,
                                        half* out, float* ms, float* ls, float* ps,
                                        int Hq, int Hkv, int S, int N, int D, int tiles) {
    int tile = blockIdx.x % tiles;
    int64_t head_split = (int64_t)blockIdx.x / tiles;
    int split = head_split % N;
    int64_t bh = head_split / N;
    int h = bh % Hq, b = bh / Hq, kh = h / (Hq / Hkv);
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    int64_t dim = (int64_t)tile * 128 + t;
    int64_t begin = (int64_t)S * split / N, end = (int64_t)S * (split + 1) / N;
    int64_t qo = bh * D, ko = ((int64_t)b * Hkv + kh) * S * D;
    __shared__ float weights[32], state[3];
    if (t == 0) { state[0] = -INFINITY; state[1] = 0.f; }
    __syncthreads();
    float acc = 0.f;
    for (int64_t base = begin; base < end; base += 32) {
        for (int j = warp; j < 32; j += 4) {
            int64_t pos = base + j;
            float score = 0.f;
            if (pos < end) {
                for (int64_t d = lane; d < D; d += 32)
                    score += __half2float(q[qo+d]) * __half2float(k[ko+pos*D+d]);
            }
            for (int delta=16; delta>0; delta/=2)
                score += __shfl_down_sync(0xffffffff,score,delta);
            if (lane==0) weights[j] = pos<end ? score*rsqrtf((float)D) : -INFINITY;
        }
        __syncthreads();
        if (warp==0) {
            float score=weights[lane], mx=score;
            for (int delta=16;delta>0;delta/=2)
                mx=fmaxf(mx,__shfl_down_sync(0xffffffff,mx,delta));
            mx=__shfl_sync(0xffffffff,mx,0);
            float new_m=fmaxf(state[0],mx), w=expf(score-new_m), sum=w;
            weights[lane]=w;
            for (int delta=16;delta>0;delta/=2)
                sum+=__shfl_down_sync(0xffffffff,sum,delta);
            if (lane==0) {
                state[2]=expf(state[0]-new_m);
                state[1]=state[2]*state[1]+sum;
                state[0]=new_m;
            }
        }
        __syncthreads();
        if (dim<D) {
            acc*=state[2];
            for (int j=0;j<32 && base+j<end;++j)
                acc+=weights[j]*__half2float(v[ko+(base+j)*D+dim]);
        }
        __syncthreads();
    }
    if constexpr (Split) {
        if (dim<D) ps[head_split*D+dim]=acc;
        if (tile==0 && t==0) { ms[head_split]=state[0]; ls[head_split]=state[1]; }
    } else {
        if (dim<D) out[qo+dim]=__float2half_rn(acc/state[1]);
    }
}

#endif
