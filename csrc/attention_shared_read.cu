#include "kernels.cuh"

// Adapted from experiments/shared_read_kernel/gqa.cu. One CTA serves the
// query heads sharing a KV head, with independent softmax states per head.
template<int D, int Group>
__global__ void attention_kernel_shared_read(const half* q, const half* k, const half* v,
                                              float* ms, float* ls, float* ps, int Hkv, int S, int N,
                                              int64_t kb, int64_t kh, int64_t vb, int64_t vh) {
    const int64_t split = blockIdx.y + (int64_t)blockIdx.z * gridDim.y;
    if (split >= N) return;
    const int64_t begin = (int64_t)S * split / N;
    const int64_t end = (int64_t)S * (split + 1) / N;
    const int batch = blockIdx.x / Hkv, kv_head = blockIdx.x % Hkv;
    const int64_t first_head = (int64_t)blockIdx.x * Group;
    const int64_t k_offset = batch * kb + kv_head * kh;
    const int64_t v_offset = batch * vb + kv_head * vh;
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    constexpr int parts = D == 64 ? 2 : 1;
    const int part = t / D, dim = t % D;
    float qr[Group][D / 32];
    #pragma unroll
    for (int g = 0; g < Group; ++g) {
        #pragma unroll
        for (int d = 0; d < D / 32; ++d)
            qr[g][d] = __half2float(q[(first_head + g) * D + lane + 32*d]);
    }
    __shared__ float weights[Group][32], maximum[Group], denom[Group], rescale[Group];
    if (t < Group) { maximum[t] = -INFINITY; denom[t] = 0.f; }
    __syncthreads();
    float low[Group] = {}, high[Group] = {};
    for (int64_t base = begin; base < end; base += 32) {
        for (int j = warp; j < 32; j += 4) {
            const int64_t pos = base + j;
            float score[Group] = {};
            if (pos < end) {
                #pragma unroll
                for (int d = 0; d < D / 32; ++d) {
                    const float key = __half2float(k[k_offset + pos*D + lane + 32*d]);
                    #pragma unroll
                    for (int g = 0; g < Group; ++g) score[g] += qr[g][d] * key;
                }
            }
            #pragma unroll
            for (int g = 0; g < Group; ++g) {
                #pragma unroll
                for (int delta = 16; delta > 0; delta /= 2)
                    score[g] += __shfl_down_sync(0xffffffff, score[g], delta);
                if (lane == 0) weights[g][j] = pos < end ? score[g] * rsqrtf((float)D) : -INFINITY;
            }
        }
        __syncthreads();
        for (int g = warp; g < Group; g += 4) {
            const float score = weights[g][lane];
            float mx = score;
            #pragma unroll
            for (int delta = 16; delta > 0; delta /= 2)
                mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, delta));
            const float next_max = fmaxf(maximum[g], __shfl_sync(0xffffffff, mx, 0));
            const float weight = expf(score - next_max);
            weights[g][lane] = weight;
            float sum = weight;
            #pragma unroll
            for (int delta = 16; delta > 0; delta /= 2)
                sum += __shfl_down_sync(0xffffffff, sum, delta);
            if (lane == 0) {
                rescale[g] = expf(maximum[g] - next_max);
                denom[g] = rescale[g] * denom[g] + sum;
                maximum[g] = next_max;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < Group; ++g) {
            low[g] *= rescale[g];
            if constexpr (D == 256) high[g] *= rescale[g];
        }
        for (int j = part*(32/parts); j < (part+1)*(32/parts) && base+j < end; ++j) {
            const int64_t offset = v_offset + (base+j)*D + dim;
            const float value = __half2float(v[offset]);
            const float value_high = D == 256 ? __half2float(v[offset+128]) : 0.f;
            #pragma unroll
            for (int g = 0; g < Group; ++g) {
                low[g] += weights[g][j] * value;
                if constexpr (D == 256) high[g] += weights[g][j] * value_high;
            }
        }
        __syncthreads();
    }
    if constexpr (parts == 2) {
        __shared__ float partial[Group][128];
        #pragma unroll
        for (int g = 0; g < Group; ++g) partial[g][t] = low[g];
        __syncthreads();
        if (part == 0) {
            #pragma unroll
            for (int g = 0; g < Group; ++g) low[g] += partial[g][dim+D];
        }
    }
    if (part == 0) {
        #pragma unroll
        for (int g = 0; g < Group; ++g) {
            const int64_t idx = (first_head + g)*N + split;
            ps[idx*D+dim] = low[g];
            if constexpr (D == 256) ps[idx*D+dim+128] = high[g];
            if (t == 0) { ms[idx] = maximum[g]; ls[idx] = denom[g]; }
        }
    }
}

template<int D, int Group>
void run_shared_read(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor m,
                     torch::Tensor l, torch::Tensor p, int64_t n) {
    const int64_t grid_y = n < 65535 ? n : 65535;
    const dim3 grid(q.size(0)*k.size(1), grid_y, (n+grid_y-1)/grid_y);
    attention_kernel_shared_read<D, Group><<<grid, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(q.data_ptr()), reinterpret_cast<const half*>(k.data_ptr()),
        reinterpret_cast<const half*>(v.data_ptr()), m.data_ptr<float>(), l.data_ptr<float>(), p.data_ptr<float>(),
        k.size(1), k.size(2), n, k.stride(0), k.stride(1), v.stride(0), v.stride(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool launch_shared_read(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor m,
                        torch::Tensor l, torch::Tensor p, int64_t n) {
    const auto group = q.size(1) / k.size(1);
    const auto dim = q.size(3);
    if (dim == 64 && group == 4) run_shared_read<64, 4>(q,k,v,m,l,p,n);
    else if (dim == 128 && group == 6) run_shared_read<128, 6>(q,k,v,m,l,p,n);
    else if (dim == 128 && group == 4) run_shared_read<128, 4>(q,k,v,m,l,p,n);
    else if (dim == 256 && group == 4) run_shared_read<256, 4>(q,k,v,m,l,p,n);
    else return false;
    return true;
}
