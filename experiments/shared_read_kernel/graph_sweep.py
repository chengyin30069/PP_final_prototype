"""kv_sweep.py + CUDA Graph: one whole decode step (embedding, all layers, lm_head) is recorded once and replayed for every token. --splits codes:
7000+N  shared-read kernel, preallocated KV, CUDA Graph
8000+N  main's kernel (stride instead of S, length from GPU memory, nothing else changed), preallocated KV, CUDA Graph
The kernels read the current length S from GPU memory, so a growing KV needs no new recording and no padding.
The recording happens in the benchmark's untimed warm-up; copying the prefill KV into the static buffers is inside the measured decode time."""
import os, runpy, sys
import torch
sys.path.insert(0, os.getcwd()); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import kv_sweep as KS                               # everything below code 7000 is exactly kv_sweep.py
import flashdecoding.llm as L, flashdecoding.ops as ops
from flashdecoding.build import load_extension
from torch.utils.cpp_extension import load
import mainstride
from shared_read import ext as ext_shared
from first_version import ext as ext_first
ROOM = KS.ROOM


def patched(text, *pairs):
    for a, b in pairs:
        if text.count(a) != 1: raise RuntimeError(f'patch target found {text.count(a)} times: {a[:70]}')
        text = text.replace(a, b)
    return text


def build(name, cu, bind):
    B = os.path.expanduser(f'~/.cache/shared_read_graph/{name}'); os.makedirs(B, exist_ok=True); paths = []
    for f, s in (('bind.cpp', bind), (f'{name}.cu', cu)):
        p = f'{B}/{f}'; paths.append(p)
        if not os.path.exists(p) or open(p, encoding='utf-8').read() != s: open(p, 'w', encoding='utf-8', newline='\n').write(s)
    return load(f'fd_graph_{name}', paths, extra_cflags=['-O3'], extra_cuda_cflags=['-O3'], build_directory=B, verbose=False)


SIG = 'void {f}(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor s, torch::Tensor m, torch::Tensor l, torch::Tensor p, int64_t n)'
BIND = '#include <torch/extension.h>\n' + SIG + ';\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){{ m.def("split",&{f}); }}\n'
src = patched(open(f'{H}/shared_read.cu', encoding='utf-8').read(),
              ('int Hkv,int S,int N,int64_t kb,', 'int Hkv,const int* __restrict__ Sp,int N,int64_t kb,'),
              ('    const int split=blockIdx.y, b=blockIdx.x/Hkv,', '    const int S=*Sp; const int split=blockIdx.y, b=blockIdx.x/Hkv,'),
              ('void launch_shared_read(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor m,torch::Tensor l,torch::Tensor p,int64_t n){', SIG.format(f='launch_shared_read_dyn') + '{'),
              ('p.data_ptr<float>(),Hkv,S,n,', 'p.data_ptr<float>(),Hkv,s.data_ptr<int>(),n,'))
src = src[:src.index('void launch_shared_read_merge(')]          # the merge does not depend on S: the one of shared_read.py is used
ext_s = build('shared', src, BIND.format(f='launch_shared_read_dyn'))
src = patched(mainstride.src, ('int Hq, int Hkv, int S, int N, int CAP) {', 'int Hq, int Hkv, const int* __restrict__ Sp, int N, int CAP) { const int S=*Sp;'),
              ('void launch_ms(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor m, torch::Tensor l, torch::Tensor p, int64_t n) {', SIG.format(f='launch_main_dyn') + ' {'))
assert src.count(',H,Hkv,S,n,CAP)') == 2; src = src.replace(',H,Hkv,S,n,CAP)', ',H,Hkv,s.data_ptr<int>(),n,CAP)')
ext_m = build('main', src, BIND.format(f='launch_main_dyn'))


def attention(q, k, v, s, n, main):
    sh = (q.shape[0], q.shape[1], n); m = torch.empty(sh, device=q.device); l = torch.empty_like(m); p = torch.empty((*sh, q.shape[-1]), device=q.device); out = torch.empty_like(q)
    if main: ext_m.split(q, k, v, s, m, l, p, n); ext_first.merge(m, l, p, out)
    else: ext_s.split(q, k, v, s, m, l, p, n); ext_shared.merge(m, l, p, out)
    return out


KV = {}                                              # static KV buffers, shared by all graph runners of the same shape


def static_kv(model, B, cap):
    c = model.config; D = getattr(c, 'head_dim', None) or c.hidden_size // c.num_attention_heads; key = (id(model), B, cap)
    if key not in KV:
        KV.clear(); GRAPHS.clear(); torch.cuda.empty_cache()
        KV[key] = [tuple(torch.empty((B, c.num_key_value_heads, cap, D), device='cuda', dtype=model.dtype) for _ in range(2)) for _ in range(c.num_hidden_layers)]
    return key, KV[key]


GRAPHS = {}


def body(model, buf, tok, pos, n, main):
    hidden = model.model.embed_tokens(tok); cos, sin = model.model.rotary_emb(hidden, pos); idx = pos.reshape(-1)[:1]; s = (idx + 1).to(torch.int32)
    for (k, v), layer in zip(buf, model.model.layers):
        residual = hidden; x = layer.input_layernorm(hidden); attn = layer.self_attn; batch, length, _ = x.shape
        q = attn.q_proj(x).view(batch, length, attn.num_heads, attn.head_dim).transpose(1, 2)
        nk = attn.k_proj(x).view(batch, length, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        nv = attn.v_proj(x).view(batch, length, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        q, nk = L.apply_rotary_pos_emb(q, nk, cos, sin); k.index_copy_(2, idx, nk); v.index_copy_(2, idx, nv)
        out = attention(q.contiguous(), k, v, s, n, main).transpose(1, 2).contiguous().reshape(batch, length, -1)
        hidden = residual + attn.o_proj(out); hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return model.lm_head(model.model.norm(hidden))


def graph_for(key, model, buf, token, position, n, main):
    g = GRAPHS.get((key, n, main))
    if g is None:
        tok, pos = token.clone(), position.clone()
        for _ in range(2): body(model, buf, tok, pos, n, main)               # warm up before recording
        torch.cuda.synchronize(); graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): logits = body(model, buf, tok, pos, n, main)
        g = GRAPHS[key, n, main] = (graph, tok, pos, logits)
    return g


old_step = L.DecodeRunner.step


def step(self, token, cache, position):
    if self.n_split < 7000: return old_step(self, token, cache, position)
    load_extension(); main = self.n_split >= 8000; n = self.n_split % 1000; model = self.model; k0 = cache.key_cache[0]; own = getattr(cache, '_static_key', None)
    if own is None:                                  # first decode step of a generation: move the prefill KV into the static buffers
        S0, B = k0.shape[2], k0.shape[0]
        if n > S0: raise ValueError('N larger than the context')
        own, buf = static_kv(model, B, S0 + ROOM)
        for i, (k, v) in enumerate(buf):
            k[:, :, :S0].copy_(cache.key_cache[i]); v[:, :, :S0].copy_(cache.value_cache[i]); cache.key_cache[i], cache.value_cache[i] = k[:, :, :S0], v[:, :, :S0]
        cache._static_key, cache._static_len = own, S0
    buf = KV[own]; S = cache._static_len
    if S >= buf[0][0].shape[2]: raise RuntimeError('static KV is full')
    graph, tok, pos, logits = graph_for(own, model, buf, token, position, n, main)
    tok.copy_(token); pos.copy_(position); graph.replay(); ops._CALLS += len(buf)
    S += 1; cache._static_len = cache._seen_tokens = S; cache.key_cache[0], cache.value_cache[0] = buf[0][0][:, :, :S], buf[0][1][:, :, :S]      # length bookkeeping
    return None, logits


L.DecodeRunner.step = step
if __name__ == '__main__':
    sys.argv = ['benchmarks/bench_tensor_parallel.py', *sys.argv[1:]]
    runpy.run_path('benchmarks/bench_tensor_parallel.py', run_name='__main__')
