"""Where does the speed of the shared-read kernel come from? Kernel only, cold L2, interleaved rounds. usage: python ablation.py <output folder>
 ablation.csv            long context, N=64: remove one technique at a time
 ablation_per_block.csv  the same with N=1 and N=8, where memory bandwidth is not the limit (speed of one thread block)
 scaling.csv             main and shared-read for N = 1 .. 256 (speedup and parallel efficiency)
Every variant is the text of shared_read.cu with one patch, so nothing else can differ."""
import csv, os, sys, statistics as st, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..')); sys.path.insert(0, H)
from torch.utils.cpp_extension import load
from flashdecoding.backends import make_method
from first_version import FirstVersion, ext as ext_first
from shared_read import SharedRead
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); torch.manual_seed(0)
SRC = open(f'{H}/shared_read.cu', encoding='utf-8').read()


def patch(*pairs):
    s = SRC
    for a, b in pairs:
        if s.count(a) != 1: raise RuntimeError(f'patch target found {s.count(a)} times: {a[:60]}')
        s = s.replace(a, b)
    return s


V = {'full': SRC}
V['no_shared_read'] = patch(      # every query head reads K/V on its own
    ('int Hkv,int S,int N,int64_t kb,int64_t kh,int64_t vb,int64_t vh){', 'int Hkv,int S,int N,int64_t kb,int64_t kh,int64_t vb,int64_t vh,int GK){'),
    ('const int split=blockIdx.y, b=blockIdx.x/Hkv, h=blockIdx.x%Hkv;', 'const int split=blockIdx.y, HQ=Hkv*GK, b=blockIdx.x/HQ, hq=blockIdx.x%HQ, h=hq/GK;'),
    ('const int64_t h0=((int64_t)b*Hkv+h)*G;', 'const int64_t h0=(int64_t)b*HQ+hq;'),
    ('dim3 grid(q.size(0)*Hkv,n);', 'dim3 grid(q.size(0)*Hkv*G,n);'),
    ('shared_read_split_kernel<DD,GG,4><<<grid', 'shared_read_split_kernel<DD,1,4><<<grid'),
    ('k.stride(0),k.stride(1),v.stride(0),v.stride(1)); C10', 'k.stride(0),k.stride(1),v.stride(0),v.stride(1),GG); C10'))
V['load_2_bytes'] = patch(        # four 2-byte loads instead of one 8-byte load
    ('    const float scale=rsqrtf((float)D);\n', '    const float scale=rsqrtf((float)D);\n    const half* kph=k+b*kb+h*kh+lane*4; const half* vph=v+b*vb+h*vh+lane*4; const half hz=__float2half(0.f);\n'),
    ('        uint2 ku[R],vu[R];\n', '        half ku[R][4],vu[R][4];\n'),
    ('            ku[r]=ok?kp[pos*L]:make_uint2(0,0); vu[r]=ok?vp[pos*L]:make_uint2(0,0);\n',
     '            #pragma unroll\n            for(int c=0;c<4;++c){ ku[r][c]=ok?kph[pos*D+c]:hz; vu[r][c]=ok?vph[pos*D+c]:hz; }\n'),
    ('        for(int r=0;r<R;++r){ unpack4(ku[r],kf[r]); unpack4(vu[r],vf[r]); }\n',
     '        for(int r=0;r<R;++r){\n            #pragma unroll\n            for(int c=0;c<4;++c){ kf[r][c]=__half2float(ku[r][c]); vf[r][c]=__half2float(vu[r][c]); }\n        }\n'))
V['one_row_in_flight'] = patch(('shared_read_split_kernel<DD,GG,4><<<grid', 'shared_read_split_kernel<DD,GG,1><<<grid'))
V['barriers_back'] = patch(       # as many block-wide barriers as the first version (3 per 32 tokens)
    ('        const bool mine_ok=s0+GR*myrow<end;\n',
     '        const bool mine_ok=s0+GR*myrow<end;\n        { const int nb=(GR*R==32)?3:((((tile-begin)/(GR*R))&1)?1:2); for(int i=0;i<nb;++i) __syncthreads(); }\n'))
V['plain_all_reduce'] = patch(    # butterfly all-reduce for every row instead of recursive halving / doubling
    ('            float x=reduce_scatter<R,L>(s,lane); if(!mine_ok) x=-INFINITY;\n            float mx=x;\n            #pragma unroll\n            for(int d=1;d<R;d*=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,d));\n',
     '            float mx=-INFINITY;\n            #pragma unroll\n            for(int r=0;r<R;++r){\n                #pragma unroll\n                for(int e=1;e<L;e*=2) s[r]+=__shfl_xor_sync(0xffffffff,s[r],e);\n                if(!(s0+GR*r<end)) s[r]=-INFINITY;\n                mx=fmaxf(mx,s[r]);\n            }\n'),
    ('            all_gather<R>(expf(x-nm),w,lane);\n', '            #pragma unroll\n            for(int r=0;r<R;++r) w[r]=expf(s[r]-nm);\n'))
E = {}
for n, s in V.items():
    B = os.path.expanduser(f'~/.cache/shared_read_ablation/{n}'); os.makedirs(B, exist_ok=True); p = f'{B}/{n}.cu'
    if not os.path.exists(p) or open(p, encoding='utf-8').read() != s: open(p, 'w', encoding='utf-8', newline='\n').write(s)
    E[n] = load(f'fd_ablation_{n}', [f'{H}/shared_read_bind.cpp', p], extra_cflags=['-O3'], extra_cuda_cflags=['-O3'], build_directory=B, verbose=False); print('built', n, flush=True)
BUF = torch.zeros(64 << 20, dtype=torch.float32, device='cuda')


def us(f, reps):
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        BUF.amax(); a.record(); f(); b.record()          # read 256 MB first: cold L2, as inside a model
    torch.cuda.synchronize()
    return sum(a.elapsed_time(b) for a, b in ev) * 1000 / reps


class Variant(FirstVersion):
    def __init__(s, q, k, v, n, split, merge): super().__init__(q, k, v, n); s.sp, s.mg = split, merge
    def run(s):
        s.sp(s.q, s.k, s.v, s.m, s.l, s.p, s.n); s.mg(s.m, s.l, s.p, s.out)
        return s.out


def methods(q, k, v, N, first_n):
    W = {'main': make_method('custom_split', q, k, v, N)[0], 'first_version': FirstVersion(q, k, v, first_n).run, 'shared_read': Variant(q, k, v, N, E['full'].split, E['full'].merge).run}
    for n in ('no_shared_read', 'load_2_bytes', 'one_row_in_flight', 'barriers_back', 'plain_all_reduce'): W[n] = Variant(q, k, v, N, E[n].split, E['full'].merge).run
    W['first_version_merge'] = Variant(q, k, v, N, E['full'].split, ext_first.merge).run
    return W


def measure(W, rounds, reps, warm):
    r = {}
    for f in W.values():
        for _ in range(warm): f()
    for _ in range(rounds):
        for m, f in W.items(): r.setdefault(m, []).append(us(f, reps))
    return r


def oracle(q, k, v):
    g = q.shape[1] // k.shape[1]; a = torch.softmax(q[:1].double() @ k[:1].repeat_interleave(g, 1).double().transpose(-1, -2) / q.shape[-1] ** .5, -1)
    return torch.stack([a[:, h] @ v[:1, h // g].double() for h in range(q.shape[1])], 1)


def save(name, rows):
    with open(f'{OUT}/{name}', 'w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)


ab, pb, sc = [], [], []
with torch.inference_mode():
    for name, B, Hq, Hkv, d, S in (('qwen25', 1, 12, 2, 128, 65536), ('llama32', 1, 32, 8, 64, 65536), ('qwen25', 4, 12, 2, 128, 32768), ('llama32', 4, 32, 8, 64, 32768)):
        mk = lambda h, s: torch.randn(B, h, s, d, device='cuda', dtype=torch.float16)
        q, k, v = mk(Hq, 1), mk(Hkv, S), mk(Hkv, S); floor = 2 * B * Hkv * S * d * 2 / 896e9 * 1e6
        W = methods(q, k, v, 64, 256 if B == 1 else 64); ref = oracle(q, k, v); err = {m: float((f()[:1].double() - ref).norm() / ref.norm()) for m, f in W.items()}; del ref
        r = measure(W, 9, 30, 20); base = st.median(r['shared_read']); print(f'{name} B={B} S={S} N=64, KV read once at 896 GB/s: {floor:.0f} us')
        for m, x in r.items():
            print(f'   {m:22s} {st.median(x):8.1f} us  {st.median(x)/base:.2f}x  rel. error {err[m]:.1e}', flush=True)
            ab.append(dict(model=name, batch_size=B, seq_len=S, n_split=64, variant=m, us_median=round(st.median(x), 1), us_min=round(min(x), 1), us_max=round(max(x), 1), rel_error=err[m], kv_read_once_us=round(floor, 1), rounds=len(x)))
        if B == 1:
            for N in (1, 8):
                r = measure(methods(q, k, v, N, N), 5, 4, 2); base = st.median(r['shared_read']); print(f'{name} B={B} S={S} N={N}')
                for m, x in r.items():
                    print(f'   {m:22s} {st.median(x):9.1f} us  {st.median(x)/base:.2f}x', flush=True)
                    pb.append(dict(model=name, batch_size=B, seq_len=S, n_split=N, variant=m, us_median=round(st.median(x), 1), us_min=round(min(x), 1), us_max=round(max(x), 1), rounds=len(x)))
            W = {}
            for n in (1, 2, 4, 8, 16, 32, 64, 128, 256): W['main', n] = make_method('custom_split', q, k, v, n)[0]; W['shared_read', n] = SharedRead(q, k, v, n).run
            r = measure(W, 5, 10, 5)
            for (m, n), x in r.items():
                t1, t = st.median(r[m, 1]), st.median(x); sc.append(dict(model=name, batch_size=B, seq_len=S, method=m, n_split=n, us_median=round(t, 1), us_min=round(min(x), 1), us_max=round(max(x), 1), speedup_vs_n1=round(t1 / t, 2), rounds=len(x)))
        del q, k, v, W; torch.cuda.empty_cache()
save('ablation.csv', ab); save('ablation_per_block.csv', pb); save('scaling.csv', sc); print('wrote', OUT)
