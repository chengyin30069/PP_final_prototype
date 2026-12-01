"""Real models: argmax vs unmodified HF for torch.cat and preallocated KV; 400 tokens at 2K so the preallocated buffer (320 spare tokens) is also regrown once.
usage: python llm_check.py <folder with qwen25_longbench.jsonl and llama32_longbench.jsonl>"""
import sys, os
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, kv_sweep
from flashdecoding.build import load_extension
from flashdecoding.io import read_jsonl
from flashdecoding.llm import DecodeRunner
from flashdecoding.models import load_model, new_cache
from flashdecoding.workload import MODELS
load_extension()


def prefill(m, ids):
    return m.model(input_ids=ids, past_key_values=new_cache(m, force_qwen35_repeated_kv=False), use_cache=True, return_dict=True).past_key_values


with torch.inference_mode():
    for key in ('qwen25', 'llama32'):
        m = load_model(*MODELS[key], 'cpu', force_qwen35_repeated_kv=False).to('cuda')
        rows = read_jsonl(f'{sys.argv[1]}/{key}_longbench.jsonl')
        for B, S, T in ((1, 2048, 400), (4, 2048, 64), (1, 32768, 64), (1, 65536, 64), (4, 8192, 64)):
            rs = [r['token_ids'] for r in rows if r['target_seq_len'] == S][:B]
            while len(rs) < B: rs.append(rs[0][7:] + rs[0][:7])
            ids = torch.tensor(rs, device='cuda'); pos = [torch.tensor([[S - 1 + i]], device='cuda') for i in range(T)]
            c = prefill(m, ids[:, :-1]); tok = ids[:, -1:]; toks, ref = [], []
            for i in range(T):
                toks.append(tok); s = m.lm_head(m.model(input_ids=tok, past_key_values=c, use_cache=True).last_hidden_state)
                ref.append(s[:, -1].float().cpu()); tok = s[:, -1].argmax(-1, keepdim=True)
            del c; torch.cuda.empty_cache(); ref = torch.stack(ref).double(); out = {}
            for name, n in (('shared-read cat', 2064), ('shared-read prealloc', 4064), ('HF prealloc', 5001), ('main prealloc', 6064)):
                r = DecodeRunner(m, custom=True, n_split=n); c = prefill(m, ids[:, :-1]); got = []
                for t, p in zip(toks, pos): got.append(r.step(t, c, p)[1][:, -1].float().cpu())
                ok = c.get_seq_length() == S - 1 + T
                got = torch.stack(got).double(); del c; torch.cuda.empty_cache()
                out[name] = f'{int((got.argmax(-1)==ref.argmax(-1)).sum())}/{T*B} relL2 {float(((got-ref).norm(dim=-1)/ref.norm(dim=-1)).max()):.1e}' + ('' if ok else ' BAD LENGTH')
            print(key, f'B={B} S={S} T={T}', out, flush=True)
        del m; torch.cuda.empty_cache()
