"""Baseline asked for by the team: Hugging Face with transformers' own preallocated cache (StaticCache), eager and with torch.compile(mode='reduce-overhead') (which records CUDA Graphs),
next to HF's default DynamicCache (torch.cat) and to the variants of graph_sweep.py. Decode loop only, teacher forced on HF's greedy tokens, same timing as generation_trial
(synchronize, perf_counter, argmax every step, the prefill KV is copied into the static buffers inside the timed region).
usage: python hf_static_bench.py <folder with *_longbench.jsonl> <output.csv> <model> <B> <S> <trials> [static]
Everything runs under no_grad: torch.compile cannot write a cache in place that was touched in inference_mode.
'static': memory-saving mode for B=4 32K: only the StaticCache variants, prefilled directly into the cache (no copy in the timed region)"""
import csv, os, sys, time, statistics as st
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, graph_sweep as GS
from transformers.cache_utils import StaticCache
from flashdecoding.build import load_extension
from flashdecoding.io import read_jsonl
from flashdecoding.llm import DecodeRunner
from flashdecoding.models import load_model, new_cache
from flashdecoding.workload import MODELS
load_extension(); MAN, OUT, key, B, S, trials = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); only_static = len(sys.argv) > 7; T = 128
m = load_model(*MODELS[key], 'cpu', force_qwen35_repeated_kv=False).to('cuda').eval(); arts = [r['token_ids'] for r in read_jsonl(f'{MAN}/{key}_longbench.jsonl') if r['target_seq_len'] == S]
ids = torch.tensor([arts[i % len(arts)] for i in range(B)], device='cuda'); n_layers = len(m.model.layers); rows = []


def prefill(b):
    with torch.no_grad(): return m.model(input_ids=ids[b:b + 1, :-1], past_key_values=new_cache(m, force_qwen35_repeated_kv=False), use_cache=True, return_dict=True).past_key_values


with torch.no_grad():
    sc = StaticCache(m.config, batch_size=B, max_cache_len=S - 1 + GS.ROOM, device='cuda', dtype=m.dtype); base = None
    if only_static:
        for b in range(B):
            c = prefill(b)
            for i in range(n_layers): sc.key_cache[i][b:b + 1, :, :S - 1].copy_(c.key_cache[i]); sc.value_cache[i][b:b + 1, :, :S - 1].copy_(c.value_cache[i])
            del c
    else:
        parts = [prefill(b) for b in range(B)]
        base = [tuple(torch.cat([getattr(p, f)[i] for p in parts]).contiguous().clone() for f in ('key_cache', 'value_cache')) for i in range(n_layers)]; del parts
    torch.cuda.empty_cache(); pos = [torch.tensor([S - 1 + i], device='cuda') for i in range(T)]


def dyn():
    c = new_cache(m, force_qwen35_repeated_kv=False); c.key_cache = [k for k, _ in base]; c.value_cache = [v for _, v in base]; c._seen_tokens = S - 1; return c


def hf_dynamic(toks):
    c = dyn(); out = []
    for t in toks: out.append(m(input_ids=t, past_key_values=c, use_cache=True, return_dict=True).logits[:, -1].argmax(-1))
    return out


def one(tok, cp): return m(input_ids=tok, past_key_values=sc, use_cache=True, cache_position=cp, position_ids=cp[None], return_dict=True).logits


fast = torch.compile(one, mode='reduce-overhead', fullgraph=True)


def hf_static(toks, f, compiled):
    if base is not None:
        for i, (k, v) in enumerate(base): sc.key_cache[i][:, :, :S - 1].copy_(k); sc.value_cache[i][:, :, :S - 1].copy_(v)
    out = []
    for t, p in zip(toks, pos):
        if compiled: torch.compiler.cudagraph_mark_step_begin()
        out.append(f(t, p)[:, -1].argmax(-1))
    return out


def ours(n):
    r = DecodeRunner(m, custom=True, n_split=n)
    def f(toks):
        c, out = dyn(), []
        for t, p in zip(toks, pos): out.append(r.step(t, c, p[None])[1][:, -1].argmax(-1))
        return out
    return f


W = {}
if not only_static:
    W['HF DynamicCache (torch.cat)'] = hf_dynamic; W['HF prealloc, sliced (code 5001)'] = ours(5001)
    W['main prealloc'] = ours(6128 if B == 1 else 6064); W['shared-read prealloc'] = ours(4064); W['main prealloc + Graph'] = ours(8064); W['shared-read prealloc + Graph'] = ours(7064)
W['HF StaticCache'] = lambda t: hf_static(t, one, False); W['HF StaticCache + torch.compile'] = lambda t: hf_static(t, fast, True)
with torch.no_grad():
    toks = [ids[:, -1:].clone()]
    if base is not None:
        c = dyn()
        for _ in range(T): toks.append(m(input_ids=toks[-1], past_key_values=c, use_cache=True, return_dict=True).logits[:, -1].argmax(-1, keepdim=True))
        ref = torch.stack(toks[1:]).squeeze(-1); toks = toks[:T]; del c
    else: ref = None; toks += [ids[:, i:i + 1].clone() for i in range(64, 64 + T - 1)]
    agree, done = {}, {}
    for name in list(W):                                                          # untimed warm-up: compile, record graphs, check the tokens
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                for _ in range(3 if name.endswith('compile') else 1): o = W[name](toks)
                agree[name] = f'{int((torch.stack(o) == ref).sum())}/{ref.numel()}' if ref is not None else ''
            torch.cuda.synchronize(); print(f'warm-up {name}: {time.perf_counter()-t0:.1f} s, same token as HF {agree[name]}', flush=True)
        except Exception as e: print(f'FAILED {name}: {type(e).__name__} {str(e)[:300]}', flush=True); del W[name]
    for trial in range(trials):
        for name, f in W.items():
            with torch.no_grad():
                torch.cuda.synchronize(); t0 = time.perf_counter(); f(toks); torch.cuda.synchronize(); dt = time.perf_counter() - t0
            rows.append(dict(model=key, batch_size=B, seq_len=S, method=name, trial=trial, decode_ms=round(dt * 1000, 2), tokens_per_second=round(B * T / dt, 2), same_token_as_hf=agree[name]))
for name in W:
    x = [r['tokens_per_second'] for r in rows if r['method'] == name]; print(f'{key} B={B} S={S} {name:34s} {st.median(x):7.1f} tok/s [{min(x):.1f}-{max(x):.1f}]  same token as HF {agree[name]}', flush=True)
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
