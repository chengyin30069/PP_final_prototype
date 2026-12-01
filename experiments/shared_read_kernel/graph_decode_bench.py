"""Decode speed when the benchmark's own prefill does not fit next to the static KV buffers (B=4, 32K on 16 GB).
The prompt is prefilled one sequence at a time straight into the static buffers; only the decode loop is timed (same timing as generation_trial: synchronize, perf_counter, 128 teacher-forced tokens, argmax every step).
usage: python graph_decode_bench.py <folder with *_longbench.jsonl> <output.csv> <models> <B> <S> <trials> <codes>      codes as in graph_sweep.py (4064, 6064, 7064, 8064)"""
import csv, os, sys, time, statistics as st
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, graph_sweep as GS
from flashdecoding.build import load_extension
from flashdecoding.io import read_jsonl
from flashdecoding.llm import DecodeRunner
from flashdecoding.models import load_model, new_cache
from flashdecoding.workload import MODELS
load_extension(); MAN, OUT, keys, B, S, trials, codes = sys.argv[1], sys.argv[2], sys.argv[3].split(','), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), [int(x) for x in sys.argv[7].split(',')]
T, rows = 128, []
with torch.inference_mode():
    for key in keys:
        m = load_model(*MODELS[key], 'cpu', force_qwen35_repeated_kv=False).to('cuda'); arts = [r['token_ids'] for r in read_jsonl(f'{MAN}/{key}_longbench.jsonl') if r['target_seq_len'] == S]
        ids = torch.tensor([arts[i % len(arts)] for i in range(B)], device='cuda'); own, buf = GS.static_kv(m, B, S - 1 + GS.ROOM)
        def prefill_static():
            for b in range(B):
                c = m.model(input_ids=ids[b:b + 1, :-1], past_key_values=new_cache(m, force_qwen35_repeated_kv=False), use_cache=True, return_dict=True).past_key_values
                for (k, v), x, y in zip(buf, c.key_cache, c.value_cache): k[b:b + 1, :, :S - 1].copy_(x); v[b:b + 1, :, :S - 1].copy_(y)
                del c
            torch.cuda.empty_cache()
        prefill_static(); toks = [ids[:, -1:]] + [ids[:, i:i + 1] for i in range(64, 64 + T - 1)]; pos = [torch.tensor([[S - 1 + i]], device='cuda') for i in range(T)]
        def cache():
            c = new_cache(m, force_qwen35_repeated_kv=False); c.key_cache = [k[:, :, :S - 1] for k, _ in buf]; c.value_cache = [v[:, :, :S - 1] for _, v in buf]; c._seen_tokens = S - 1; c._static_key, c._static_len = own, S - 1
            return c
        runners = {n: DecodeRunner(m, custom=True, n_split=n) for n in codes}
        for trial in range(-1, trials):             # trial -1: untimed warm-up (records the graphs)
            for n, r in runners.items():
                c = cache(); torch.cuda.synchronize(); t0 = time.perf_counter()
                for t, p in zip(toks, pos): r.step(t, c, p)[1][:, -1].argmax(-1)
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                if trial >= 0: rows.append(dict(model=key, batch_size=B, seq_len=S, n_split=n, trial=trial, decode_ms=round(dt * 1000, 2), tokens_per_second=round(B * T / dt, 2)))
        for n in codes:
            x = [r['tokens_per_second'] for r in rows if r['model'] == key and r['n_split'] == n]; print(f'{key} B={B} S={S} code={n}: {st.median(x):.1f} tok/s [{min(x):.1f}-{max(x):.1f}]', flush=True)
        GS.KV.clear(); GS.GRAPHS.clear(); del m, buf, runners; torch.cuda.empty_cache()
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
