"""Qwen2.5-1.5B, B=1, whole decode step in one CUDA Graph (embedding, 28 layers, lm_head), preallocated KV.
exact  = shared-read kernel (graph_sweep.py code 7000+N)      approx = approximate kernel (PCA-64 2-bit scan, m = max(512, S/64))      run mode also: the same graph with attention skipped (output = q), the upper bound of any attention kernel
usage:
  python qwen_bench.py tune <S> <out.csv> <exact Ns> <approx N:P,...>      random-token prompt (speed only; used to pick N and P)
  python qwen_bench.py run  <S> <out folder> <manifest.jsonl> <exact Ns> <approx N:P>
Timing as graph_decode_bench.py: T greedy tokens of the exact model fed in (teacher forced), argmax every step, synchronize + perf_counter around the loop,
trials interleaved exact / approx. The prefill and the one-time preparation of the approx kernel are timed separately."""
import csv, json, os, sys, time, statistics as st
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'experiments/shared_read_kernel')); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import torch, graph_sweep as GS
import flashdecoding.llm as L
from flashdecoding.build import load_extension
from flashdecoding.io import read_jsonl
from flashdecoding.models import load_model, new_cache
from flashdecoding.workload import MODELS
from approx_graph import ApproxLayers
load_extension(); mode, S = sys.argv[1], int(sys.argv[2]); NOATT = 'no attention (upper bound)'


def body_approx(model, buf, tok, pos, A):
    hidden = model.model.embed_tokens(tok); cos, sin = model.model.rotary_emb(hidden, pos); idx = pos.reshape(-1)[:1]
    if A is not None: A.book(idx)
    for i, ((k, v), layer) in enumerate(zip(buf, model.model.layers)):
        residual = hidden; x = layer.input_layernorm(hidden); attn = layer.self_attn; batch, length, _ = x.shape
        q = attn.q_proj(x).view(batch, length, attn.num_heads, attn.head_dim).transpose(1, 2)
        nk = attn.k_proj(x).view(batch, length, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        nv = attn.v_proj(x).view(batch, length, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        q, nk = L.apply_rotary_pos_emb(q, nk, cos, sin); k.index_copy_(2, idx, nk); v.index_copy_(2, idx, nv)
        out = (A.attn(i, q.contiguous()) if A is not None else q).transpose(1, 2).contiguous().reshape(batch, length, -1)
        hidden = residual + attn.o_proj(out); hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return model.lm_head(model.model.norm(hidden))


def record(fn, reset, tok0, pos0):
    tok, pos = tok0.clone(), pos0.clone(); reset()
    for _ in range(2): fn(tok, pos)
    reset(); torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): logits = fn(tok, pos)
    return g, tok, pos, logits


def decode(G, reset, toks, poss, keep=None, free=False):
    """keep: (T, V) fp32 GPU tensor for the logits; free: feed the model's own argmax instead of toks (greedy generation)"""
    g, tok, pos, logits = G; reset(); out = []; torch.cuda.synchronize(); t0 = time.perf_counter()
    for i, p in enumerate(poss):
        if i == 0 or not free: tok.copy_(toks[i])
        else: tok.copy_(nxt)
        pos.copy_(p); g.replay(); nxt = logits[:, -1].argmax(-1, keepdim=True)
        if keep is not None: keep[i].copy_(logits[0, -1])
        if free: out.append(nxt)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    return dt, (torch.cat(out, 1) if free else None)


with torch.inference_mode():
    m = load_model(*MODELS['qwen25'], 'cpu', force_qwen35_repeated_kv=False).to('cuda'); cfg = m.config; nofix = lambda: None
    if mode == 'tune':
        OUT, exact_ns, cfgs, T, trials = sys.argv[3], [int(x) for x in sys.argv[4].split(',')], [tuple(int(y) for y in x.split(':')) for x in sys.argv[5].split(',')], 64, 3
        g0 = torch.Generator().manual_seed(1234); prompts = [torch.randint(1000, 150000, (1, S), generator=g0).cuda()]
    else:
        D, MAN, exact_ns, (aN, aP) = sys.argv[3], sys.argv[4], [int(x) for x in sys.argv[5].split(',')], [int(y) for y in sys.argv[6].split(':')]; cfgs, T, trials = [(aN, aP)], 128, 5
        rows = [r for r in read_jsonl(MAN) if r['target_seq_len'] == S]; prompts = [torch.tensor([r['token_ids']], device='cuda') for r in rows]; os.makedirs(D, exist_ok=True)
    res, qual = [], []
    for a, ids in enumerate(prompts):
        own, buf = GS.static_kv(m, 1, S - 1 + GS.ROOM); GS.GRAPHS.clear(); torch.cuda.synchronize(); t0 = time.perf_counter()
        c = m.model(input_ids=ids[:, :-1], past_key_values=new_cache(m, force_qwen35_repeated_kv=False), use_cache=True, return_dict=True).past_key_values
        torch.cuda.synchronize(); t_pre = time.perf_counter() - t0
        for (k, v), x, y in zip(buf, c.key_cache, c.value_cache): k[:, :, :S - 1].copy_(x); v[:, :, :S - 1].copy_(y)
        del c; torch.cuda.empty_cache()
        tok0, pos0 = ids[:, -1:], torch.tensor([[S - 1]], device='cuda'); poss = [torch.tensor([[S - 1 + i]], device='cuda') for i in range(T)]
        G = {f'exact N={n}': record(lambda t, p, n=n: GS.body(m, buf, t, p, n, False), nofix, tok0, pos0) for n in exact_ns}
        ref_name = next(iter(G)); V = cfg.vocab_size; L_ref = torch.empty((T, G[ref_name][3].shape[-1]), device='cuda')
        _, gen = decode(G[ref_name], nofix, [tok0], poss, keep=L_ref, free=True)               # greedy tokens of the exact model
        toks = [tok0] + [gen[:, i:i + 1] for i in range(T - 1)]
        A, prep = {}, {}
        for (N, P) in cfgs:
            mm = max(512, S // 64); x = ApproxLayers(buf, cfg.num_attention_heads, mm, N, P); torch.cuda.synchronize(); t0 = time.perf_counter(); x.prepare(S - 1); torch.cuda.synchronize(); prep[N, P] = time.perf_counter() - t0
            name = f'approx m={mm} N={N} P={P}'; A[name] = (x, lambda x=x: x.reset(S - 1)); G[name] = record(lambda t, p, x=x: body_approx(m, buf, t, p, x), A[name][1], tok0, pos0)
        if mode == 'run': G[NOATT] = record(lambda t, p: body_approx(m, buf, t, p, None), nofix, tok0, pos0)      # attention skipped: upper bound of any attention kernel
        reset = {n: (A[n][1] if n in A else nofix) for n in G}
        for trial in range(-1, trials):
            for n in G:
                dt, _ = decode(G[n], reset[n], toks, poss)
                if trial >= 0: res.append(dict(article=a, S=S, method=n, trial=trial, decode_ms=round(dt * 1000, 2), tokens_per_second=round(T / dt, 2), prefill_ms=round(t_pre * 1000, 1)))
        for n in G:
            x = [r['tokens_per_second'] for r in res if r['article'] == a and r['method'] == n]; print(f'S={S} article {a} {n}: {st.median(x):.1f} tok/s [{min(x):.1f}-{max(x):.1f}]', flush=True)
        print(f'S={S} article {a}: prefill {t_pre * 1000:.0f} ms; preparation of the approx kernel (28 layers) ' + ', '.join(f'{v * 1000:.0f} ms' for v in prep.values()), flush=True)
        if mode == 'run':                                                                        # quality against the exact model on its own greedy tokens
            pr = torch.softmax(L_ref.double(), -1); lr = torch.log_softmax(L_ref.double(), -1)
            for n in G:
                if n == ref_name or n == NOATT: continue
                Lx = torch.empty_like(L_ref); decode(G[n], reset[n], toks, poss, keep=Lx); lx = torch.log_softmax(Lx.double(), -1); kl = (pr * (lr - lx)).sum(-1)
                _, gx = decode(G[n], reset[n], [tok0], poss, free=True); same = (gx == gen)[0]; first = int((~same).nonzero()[0]) if (~same).any() else T
                for i in range(T): qual.append(dict(article=a, S=S, method=n, step=i, kl=float(kl[i]), top1_same=int(Lx[i].argmax() == L_ref[i].argmax())))
                print(f'S={S} article {a} {n} vs {ref_name}: KL mean {float(kl.mean()):.4f} max {float(kl.max()):.3f}; next token same {sum(q["top1_same"] for q in qual if q["article"] == a and q["method"] == n)}/{T}; free greedy generation identical for the first {first}/{T} tokens', flush=True)
            json.dump(dict(prompt_sha=rows[a]['prompt_sha256'], exact_tokens=gen[0].tolist()), open(f'{D}/tokens_{S}_{a}.json', 'w'))
        for x, _ in A.values(): del x
        A.clear(); G.clear(); GS.GRAPHS.clear(); torch.cuda.empty_cache()
    path = OUT if mode == 'tune' else f'{D}/time_{S}.csv'
    with open(path, 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(res[0]), lineterminator='\n'); w.writeheader(); w.writerows(res)
    if qual:
        with open(f'{D}/quality_{S}.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(qual[0]), lineterminator='\n'); w.writeheader(); w.writerows(qual)
