"""Phase 2a: FP8 KV cache inside the whole model. Qwen2.5-1.5B-Instruct and Llama-3.2-1B, LongBench prompts of the team manifests.
For each (model, B, S): every prompt is prefilled on its own (exact, HF); its KV is copied into a preallocated FP16 buffer, and the FP8
buffer is the same KV quantized once (per row absmax / 448). Then T decode steps with one hand-written step for all methods
(embedding, all layers, lm_head; same as Danny's graph_sweep.body except the attention call):
  exact  PyTorch SDPA on the FP16 KV, query heads of a KV head folded into the query length (eager)  -> reference logits and greedy tokens
  fp16   Danny's shared-read kernel, length read from GPU memory, FP16 KV, CUDA Graph                    (= his split code 70NN)
  fp8    the FP8 kernel, same structure, FP8 KV; the new token's K/V is quantized when written, CUDA Graph
  fp8s   fp8 with centered keys: K - mu is stored, mu = the per (sequence, KV head, channel) mean of the prompt's keys. q.mu is the same for
         every token, so softmax and the output are unchanged (as SageAttention smooths K). Same kernel. Why: Qwen2.5's k_proj bias gives a few
         key channels a large, nearly constant value; e4m3's rounding step there (32 between 256 and 448) is large in absolute terms, and that
         noise, multiplied by large q values in the same channels, swamps the logits. Centering removes the constant part before rounding.
Fidelity, teacher forced on the reference tokens: top-1 agreement, max relative L2 of the logits, mean / max KL(exact || method).
Fidelity, free running (each method feeds its own argmax): tokens equal to the reference, steps before the first difference.
Speed: ms per decode step with CUDA Graph replay, steady state (prefill and the KV copy are not timed), median of 3 interleaved trials.
usage (repo root): python experiments/fp8_kv/e2e.py <manifest folder> <out.csv> [--quick]"""
import csv, gc, os, statistics as st, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, os.path.join(H, '..', 'shared_read_kernel')); sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb as rope   # the one Danny's graph_sweep.body uses (same formula as Llama's)
from flashdecoding.models import new_cache
T, N, TRIALS, DEV = 64, 64, 3, 'cuda'
if __name__ == '__main__':
    import graph_sweep as GS                     # Danny's CUDA Graph shared-read kernel (dynamic length) + merge
    from fp8 import ext as fp8_ext, sr_ext, quantize
else:                                            # CPU test (test_e2e_cpu.py) supplies quantize
    GS = fp8_ext = sr_ext = quantize = None


class KV:
    """Preallocated KV of all layers for B prompts of S tokens (+T for decoding), in FP16 and in FP8."""
    def __init__(s, model, B, S):
        c = model.config; s.D = getattr(c, 'head_dim', None) or c.hidden_size // c.num_attention_heads; s.Hkv = c.num_key_value_heads; s.cap = S + T + 8
        sh = (B, s.Hkv, s.cap, s.D); L = c.num_hidden_layers
        s.k16 = [torch.empty(sh, dtype=torch.float16, device=DEV) for _ in range(L)]; s.v16 = [torch.empty_like(x) for x in s.k16]
        s.sh = sh                                         # the FP8 buffers are allocated after prefill (fill), to keep prefill's peak memory low

    def fill(s, model, ids, keep_first=False):
        """prefill each prompt alone (ids[:, :-1]) and copy its KV; then quantize the whole prefix once. keep_first: return HF's cache of prompt 0"""
        P = ids.shape[1] - 1; first = None
        for b in range(ids.shape[0]):
            c = model.model(input_ids=ids[b:b + 1, :-1], past_key_values=new_cache(model, force_qwen35_repeated_kv=False), use_cache=True, return_dict=True).past_key_values
            for l in range(len(s.k16)):
                s.k16[l][b, :, :P].copy_(c.key_cache[l][0]); s.v16[l][b, :, :P].copy_(c.value_cache[l][0])
            if b == 0 and keep_first: first = c
            del c
            if DEV == 'cuda': torch.cuda.empty_cache()
        L, sh = len(s.k16), s.sh
        s.k8 = [torch.empty(sh, dtype=torch.uint8, device=DEV) for _ in range(L)]; s.v8 = [torch.empty_like(x) for x in s.k8]
        s.ks = [torch.empty(sh[:3], dtype=torch.float32, device=DEV) for _ in range(L)]; s.vs = [torch.empty_like(x) for x in s.ks]
        s.k8s = [torch.empty_like(x) for x in s.k8]; s.v8s = [torch.empty_like(x) for x in s.k8]
        s.kss = [torch.empty_like(x) for x in s.ks]; s.vss = [torch.empty_like(x) for x in s.ks]; s.sm = []; st_ = []
        for l in range(L):
            s.sm.append(s.k16[l][:, :, :P].float().mean(2, keepdim=True))               # mu: (B, Hkv, 1, D), FP32
            ka = s.k16[l][:, :, :P].float().abs(); st_.append((float(ka.amax()), float(ka.mean()), float(s.sm[l].abs().amax()), float((s.k16[l][:, :, :P].float() - s.sm[l]).abs().amax()))); del ka
            q8, sc = quantize(s.k16[l][:, :, :P].float() - s.sm[l]); s.k8s[l][:, :, :P].copy_(q8); s.kss[l][:, :, :P].copy_(sc)
            q8, sc = quantize(s.v16[l][:, :, :P]); s.v8s[l][:, :, :P].copy_(q8); s.vss[l][:, :, :P].copy_(sc); del q8, sc
        s.kstat = dict(k_absmax=max(x[0] for x in st_), k_absmean=sum(x[1] for x in st_) / L, k_mean_absmax=max(x[2] for x in st_), k_centered_absmax=max(x[3] for x in st_))
        for l in range(len(s.k16)):
            for src, d8, ds in ((s.k16, s.k8, s.ks), (s.v16, s.v8, s.vs)):
                q8, sc = quantize(src[l][:, :, :P]); d8[l][:, :, :P].copy_(q8); ds[l][:, :, :P].copy_(sc); del q8, sc
        return first


def attn_exact(kv, S_now):
    def f(l, q, k, v, idx, s):
        kv.k16[l].index_copy_(2, idx, k); kv.v16[l].index_copy_(2, idx, v); S = S_now[0]; B, Hq, _, D = q.shape
        o = F.scaled_dot_product_attention(q.reshape(B, kv.Hkv, Hq // kv.Hkv, D), kv.k16[l][:, :, :S], kv.v16[l][:, :, :S])
        return o.reshape(B, Hq, 1, D)
    return f


def attn_fp16(kv):
    def f(l, q, k, v, idx, s):
        kv.k16[l].index_copy_(2, idx, k); kv.v16[l].index_copy_(2, idx, v)
        return GS.attention(q, kv.k16[l], kv.v16[l], s, N, False)
    return f


def attn_fp8(kv):
    def f(l, q, k, v, idx, s):
        for x, d8, ds in ((k, kv.k8, kv.ks), (v, kv.v8, kv.vs)):
            q8, sc = quantize(x); d8[l].index_copy_(2, idx, q8); ds[l].index_copy_(2, idx, sc)
        B, Hq, _, D = q.shape; m = torch.empty((B, Hq, N), device=DEV); lse = torch.empty_like(m); p = torch.empty((B, Hq, N, D), device=DEV); out = torch.empty_like(q)
        fp8_ext.split_dyn(q, kv.k8[l], kv.v8[l], kv.ks[l], kv.vs[l], s, m, lse, p, N); sr_ext.merge(m, lse, p, out)
        return out
    return f


def attn_fp8s(kv):
    def f(l, q, k, v, idx, s):
        for x, d8, ds in ((k.float() - kv.sm[l], kv.k8s, kv.kss), (v, kv.v8s, kv.vss)):
            q8, sc = quantize(x); d8[l].index_copy_(2, idx, q8); ds[l].index_copy_(2, idx, sc)
        B, Hq, _, D = q.shape
        m = torch.empty((B, Hq, N), device=DEV); lse = torch.empty_like(m); p = torch.empty((B, Hq, N, D), device=DEV); out = torch.empty_like(q)
        fp8_ext.split_dyn(q, kv.k8s[l], kv.v8s[l], kv.kss[l], kv.vss[l], s, m, lse, p, N); sr_ext.merge(m, lse, p, out)
        return out
    return f


def body(model, attn, tok, pos):
    hidden = model.model.embed_tokens(tok); cos, sin = model.model.rotary_emb(hidden, pos); idx = pos.reshape(-1)[:1]; s = (idx + 1).to(torch.int32)
    for l, layer in enumerate(model.model.layers):
        residual = hidden; x = layer.input_layernorm(hidden); a = layer.self_attn; b, t, _ = x.shape
        q = a.q_proj(x).view(b, t, a.num_heads, a.head_dim).transpose(1, 2)
        k = a.k_proj(x).view(b, t, a.num_key_value_heads, a.head_dim).transpose(1, 2)
        v = a.v_proj(x).view(b, t, a.num_key_value_heads, a.head_dim).transpose(1, 2)
        q, k = rope(q, k, cos, sin)
        out = attn(l, q.contiguous(), k, v, idx, s).transpose(1, 2).contiguous().reshape(b, t, -1)
        hidden = residual + a.o_proj(out); hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return model.lm_head(model.model.norm(hidden))


def record(model, attn, tok0, pos0):
    tok, pos = tok0.clone(), pos0.clone()
    for _ in range(2): body(model, attn, tok, pos)             # warm up (writes the same row it will write again)
    torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): logits = body(model, attn, tok, pos)
    return g, tok, pos, logits


def compare(ref, got):
    """ref, got: (B, V) logits of one step -> (top-1 equal count, relative L2 per row, KL(ref || got) per row)"""
    r, g = ref.double(), got.double(); lr, lg = torch.log_softmax(r, -1), torch.log_softmax(g, -1)
    return int((r.argmax(-1) == g.argmax(-1)).sum()), ((g - r).norm(dim=-1) / r.norm(dim=-1)), (lr.exp() * (lr - lg)).sum(-1)


def one(model, key, man, B, S, gpu):
    """one (model, B, S): every tensor of it is local, so all of it is freed when it returns"""
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); rs = [r['token_ids'] for r in man if r['target_seq_len'] == S][:B]
    while len(rs) < B: rs.append(rs[0][7:] + rs[0][:7])                         # as llm_check.py: a rotated copy if the manifest has fewer prompts
    ids = torch.tensor(rs, device=DEV); kv = KV(model, B, S); hfc = kv.fill(model, ids, keep_first=(B == 1))
    poss = [torch.full((B, 1), S - 1 + i, device=DEV) for i in range(T)]
    # reference: exact attention, greedy
    S_now = [0]; ex = attn_exact(kv, S_now); tok = ids[:, -1:]; toks, ref = [], []
    for i in range(T):
        S_now[0] = S + i; toks.append(tok); lg = body(model, ex, tok, poss[i])[:, -1].float(); ref.append(lg); tok = lg.argmax(-1, keepdim=True)
    hf_rel = float('nan')
    if hfc is not None:                                                              # plumbing: the hand-written step with exact attention = HF's own step
        hl = model(input_ids=ids[:1, -1:], past_key_values=hfc, use_cache=True).logits[:, -1].float(); hf_rel = float((ref[0][:1] - hl).norm() / hl.norm()); del hfc, hl
    ref_tok = torch.cat([t for t in toks[1:]] + [tok], 1)                            # (B, T) greedy tokens produced by the reference
    graphs = {'fp16': record(model, attn_fp16(kv), toks[0], poss[0]), 'fp8': record(model, attn_fp8(kv), toks[0], poss[0]), 'fp8s': record(model, attn_fp8s(kv), toks[0], poss[0])}
    res = {}
    for name, (g, tk, ps, lgt) in graphs.items():
        agree, rel, kls = 0, [], []
        for i in range(T):                                                           # teacher forced
            tk.copy_(toks[i]); ps.copy_(poss[i]); g.replay(); a, r_, k_ = compare(ref[i], lgt[:, -1]); agree += a; rel.append(r_); kls.append(k_)
        rel, kls = torch.cat(rel), torch.cat(kls)
        tk.copy_(toks[0]); own = []                                                     # free running
        for i in range(T):
            ps.copy_(poss[i]); g.replay(); nxt = lgt[:, -1].argmax(-1, keepdim=True); own.append(nxt); tk.copy_(nxt)
        own = torch.cat(own, 1); same = own == ref_tok                                  # (B, T)
        first = torch.where(same.all(1), torch.full((B,), T, device=DEV), (~same).int().argmax(1)).float()   # steps before the first different token
        res[name] = dict(top1_agree=agree / (B * T), relL2_max=float(rel.max()), kl_mean=float(kls.mean()), kl_max=float(kls.max()),
                         free_equal=float(same.float().mean()), free_first_diff_mean=float(first.mean()))
    ms = {name: [] for name in graphs}
    for trial in range(TRIALS):                                                       # speed, interleaved
        for name, (g, tk, ps, lgt) in graphs.items():
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); a.record()
            for i in range(T): tk.copy_(toks[i]); ps.copy_(poss[i]); g.replay()
            b.record(); torch.cuda.synchronize(); ms[name].append(a.elapsed_time(b) / T)
    out = []; kvb = {'fp16': 2 * len(kv.k16) * B * kv.Hkv * S * kv.D * 2, 'fp8': 2 * len(kv.k16) * B * kv.Hkv * S * (kv.D + 4)}; kvb['fp8s'] = kvb['fp8']
    for name in graphs:
        t = st.median(ms[name])
        out.append(dict(gpu=gpu, model=key, batch_size=B, seq_len=S, T=T, n_split=N, method=name, ms_per_step=round(t, 4), ms_min=round(min(ms[name]), 4),
                         tokens_per_second=round(B * 1000 / t, 1), kv_bytes=kvb[name], exact_vs_hf_relL2=hf_rel, **{k: round(v, 3) for k, v in kv.kstat.items()}, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in res[name].items()}))
    a16, a8 = st.median(ms['fp16']), st.median(ms['fp8'])
    print(f"{key} B={B} S={S}: keys |max| {kv.kstat['k_absmax']:.0f} (mean |k| {kv.kstat['k_absmean']:.2f}, |channel mean| up to {kv.kstat['k_mean_absmax']:.0f}, centered |max| {kv.kstat['k_centered_absmax']:.0f})", flush=True)
    print(f"{key} B={B} S={S}: exact step vs HF relL2 {hf_rel:.1e} | step fp16 {a16:.3f} ms  fp8 {a8:.3f} ms  speedup {a16 / a8:.2f}x | fp16 vs exact: top1 {res['fp16']['top1_agree']:.3f} KL {res['fp16']['kl_mean']:.1e}"
          f" free {res['fp16']['free_equal']:.2f} | fp8 vs exact: top1 {res['fp8']['top1_agree']:.3f} KL {res['fp8']['kl_mean']:.1e} (max {res['fp8']['kl_max']:.1e})"
          f" free {res['fp8']['free_equal']:.2f} first diff {res['fp8']['free_first_diff_mean']:.1f}/{T} | fp8s: step {st.median(ms['fp8s']):.3f} ms top1 {res['fp8s']['top1_agree']:.3f} KL {res['fp8s']['kl_mean']:.1e} (max {res['fp8s']['kl_max']:.1e}) free {res['fp8s']['free_equal']:.2f} first diff {res['fp8s']['free_first_diff_mean']:.1f}/{T}  ({time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)", flush=True)
    return out


def main():
  from flashdecoding.io import read_jsonl
  from flashdecoding.models import load_model
  from flashdecoding.workload import MODELS
  MF, OUT = sys.argv[1], sys.argv[2]
  CONFIGS = [(1, 8192), (4, 8192)] if '--quick' in sys.argv else [(1, 8192), (1, 32768), (1, 65536), (4, 8192), (4, 32768), (4, 65536)]
  rows = []; gpu = torch.cuda.get_device_name(0)
  with torch.inference_mode():
    for key in ('qwen25', 'llama32'):
        model = load_model(*MODELS[key], 'cpu', force_qwen35_repeated_kv=False).to('cuda'); man = read_jsonl(f'{MF}/{key}_longbench.jsonl')
        for B, S in CONFIGS:
            try:
                rows += one(model, key, man, B, S, gpu)
            except torch.OutOfMemoryError:
                print(f"{key} B={B} S={S}: out of memory, skipped", flush=True)
            gc.collect(); torch.cuda.empty_cache()
            if rows:
                with open(OUT, 'w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
        del model; torch.cuda.empty_cache()
  print('wrote', OUT)


if __name__ == '__main__':
    main()
