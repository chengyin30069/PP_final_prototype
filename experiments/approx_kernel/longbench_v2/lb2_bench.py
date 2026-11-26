"""LongBench v2 answer accuracy with the decode attention replaced in all 32 layers. Llama-3.1-8B-Instruct (FP16; the layers are kept in pinned CPU memory and copied to the GPU one at a time).
usage: python lb2_bench.py <out folder> test|speed|all|half
  test   one made-up question (not from the data set) with a planted fact: checks the pipeline and the time of one full-length question
  speed  the first 5 questions of the order, prints only the time (written to <out>/speed_rows.jsonl, not used for any result)
  all / half   the run (resumes from <out>/rows.jsonl)
Protocol (THUDM/LongBench @ 2e00731: prompts/0shot.txt and pred.py):
  prompt = the official 0-shot template; if it has more than MAXLEN = 32000 tokens, keep the first and the last 16000 tokens and decode (official middle truncation);
  Llama 3.1 chat template (default system header), the assistant turn starts with 'The correct answer is ('; the answer is the letter A-D with the largest logit at the next position
  (official runs sample 128 tokens at temperature 0.1 and parse the same sentence; here the choice is deterministic).
  The whole prompt is prefilled exactly (PyTorch Flash, causal). The last prompt token is then one decode step in which every method computes attention in all 32 layers
  with its own hidden state (its own q, k, v of the new token; the K/V of the other S-1 tokens are the exact ones). The exact prefill of the last token is kept as a plumbing check.
Methods and settings: lb2_methods.py. Order: questions sorted by sha256(_id). half: in every (length, difficulty) cell, every second question of that order."""
import collections, glob, hashlib, json, os, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import torch, torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoConfig, AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb
import lb2_methods as LM
OUT, MODE = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
REPO, DT, MAXLEN, ANS = 'meta-llama/Llama-3.1-8B-Instruct', torch.float16, 32000, 'The correct answer is ('
DATA = os.path.expanduser('~/.cache/huggingface/hub/datasets--THUDM--LongBench-v2/snapshots/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9/data.json')
TEMPLATE = ('Please read the following text and answer the question below.\n\n<text>\n$DOC$\n</text>\n\nWhat is the correct answer to this question: $Q$\nChoices:\n(A) $C_A$\n(B) $C_B$\n(C) $C_C$\n(D) $C_D$\n\n'
            'Format your response as follows: "The correct answer is (insert answer here)".')
NAMES = list(LM.METHODS); NM = len(NAMES); WN = ('input_layernorm', 'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'post_attention_layernorm', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')

DIR = snapshot_download(REPO, local_files_only=True, allow_patterns=['*.json', '*.safetensors']); CFG = AutoConfig.from_pretrained(DIR); TOK = AutoTokenizer.from_pretrained(DIR)
Hq, Hkv, L, EPS, D = CFG.num_attention_heads, CFG.num_key_value_heads, CFG.num_hidden_layers, CFG.rms_norm_eps, 128; g = Hq // Hkv; ROPE = LlamaRotaryEmbedding(config=CFG, device='cuda')
_base = TOK.encode('Answer: ' + ANS, add_special_tokens=False); LET = {}
for X in 'ABCD':
    f = TOK.encode('Answer: ' + ANS + X, add_special_tokens=False); assert f[:len(_base)] == _base and len(f) == len(_base) + 1; LET[X] = f[-1]
assert len(set(LET.values())) == 4


def rms(x, w): y = x.float(); return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype) * w
def mlp(x, w):
    x2 = rms(x, w['post_attention_layernorm']); return torch.cat([F.linear(F.silu(F.linear(c, w['mlp.gate_proj'])) * F.linear(c, w['mlp.up_proj']), w['mlp.down_proj']) for c in x2.split(4096, 1)], 1)
def qkv(x, w, pos):
    x = rms(x, w['input_layernorm']); B, T, _ = x.shape; q, k, v = (F.linear(x, w[f'self_attn.{n}_proj']).view(B, T, h, D).transpose(1, 2) for n, h in (('q', Hq), ('k', Hkv), ('v', Hkv)))
    cos, sin = ROPE(x, pos[None]); q, k = apply_rotary_pos_emb(q, k, cos, sin); return q, k, v


def build(item):
    p = TEMPLATE.replace('$DOC$', item['context'].strip()).replace('$Q$', item['question'].strip())
    for X in 'ABCD': p = p.replace(f'$C_{X}$', item[f'choice_{X}'].strip())
    ids = TOK.encode(p); cut = len(ids) > MAXLEN
    if cut: p = TOK.decode(ids[:MAXLEN // 2] + ids[-MAXLEN // 2:], skip_special_tokens=True)
    text = TOK.apply_chat_template([{'role': 'user', 'content': p}], add_generation_prompt=True, tokenize=False) + ANS; x = TOK.encode(text, add_special_tokens=False)
    for X, t in LET.items(): assert TOK.encode(text + X, add_special_tokens=False) == x + [t]
    return x, cut


def made_up():
    """a question that is not in the data set: a planted fact inside about 31K tokens of generated filler"""
    import random
    r = random.Random(11); words = 'river stone garden window market winter morning letter bridge village teacher music paper orange silver forest kitchen station travel quiet'.split()
    sent = [' '.join(r.choice(words) for _ in range(12)).capitalize() + '.' for _ in range(2600)]; sent.insert(1700, 'The secret color of the house at 14 Elm Street is turquoise.')
    return dict(_id='made-up', length='test', difficulty='test', answer='B', context=' '.join(sent), question='What is the secret color of the house at 14 Elm Street?',
                choice_A='red', choice_B='turquoise', choice_C='blue', choice_D='green')


class Pinned:
    def __init__(s):
        ix = json.load(open(f'{DIR}/model.safetensors.index.json'))['weight_map']; fs = {}
        def get(n):
            if ix[n] not in fs: fs[ix[n]] = safe_open(f'{DIR}/{ix[n]}', framework='pt', device='cpu')
            return fs[ix[n]].get_tensor(n).to(DT)
        t0 = time.time(); s.lay = [{n: get(f'model.layers.{i}.{n}.weight').pin_memory() for n in WN} for i in range(L)]
        s.emb = get('model.embed_tokens.weight'); s.norm = get('model.norm.weight').cuda(); s.head = get('lm_head.weight').cuda(); s.cs = torch.cuda.Stream()
        print(f'weights in pinned memory: {time.time() - t0:.0f} s', flush=True)
    def fetch(s, l):
        with torch.cuda.stream(s.cs): w = {n: t.to('cuda', non_blocking=True) for n, t in s.lay[l].items()}; ev = torch.cuda.Event(); ev.record(s.cs)
        return w, ev
    def wait(s, x):
        w, ev = x; torch.cuda.current_stream().wait_event(ev)
        for t in w.values(): t.record_stream(torch.cuda.current_stream())
        return w


def answer(Wt, item, r):
    x, cut = build(item); S = len(x); n = S - 1; t0 = time.time()
    h = F.embedding(torch.tensor([x]), Wt.emb).cuda(); own = h[:, n:n + 1].repeat(NM, 1, 1).contiguous()
    pos, pl = torch.arange(S, device='cuda'), torch.tensor([n], device='cuda'); Kb = torch.empty((1, Hkv, S, D), dtype=DT, device='cuda'); Vb = torch.empty_like(Kb); nxt = Wt.fetch(0)
    for l in range(L):
        w = Wt.wait(nxt); nxt = Wt.fetch(l + 1) if l + 1 < L else None
        q, k, v = qkv(h, w, pos); Kb[:, :, :n] = k[:, :, :n]; Vb[:, :, :n] = v[:, :, :n]
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION): a = F.scaled_dot_product_attention(q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1), is_causal=True)
        del q, k, v; h = h + F.linear(a.transpose(1, 2).reshape(1, S, Hq * D), w['self_attn.o_proj']); del a; h = h + mlp(h, w)
        qo, ko, vo = qkv(own, w, pl); dec = LM.Decoder(Kb, Vb, Hq, 2, 16); dec.prefill(n); outs = []
        for i, nm in enumerate(NAMES):
            Kb[:, :, n] = ko[i, :, 0]; Vb[:, :, n] = vo[i, :, 0]; outs.append(LM.METHODS[nm](qo[i:i + 1].contiguous(), Kb, Vb, dict(dec=dec, seed=100003 * r + 1000 * l + 1)))
        own = own + F.linear(torch.cat(outs).transpose(1, 2).reshape(NM, 1, Hq * D), w['self_attn.o_proj']); own = own + mlp(own, w); del dec, w, outs
    lg = F.linear(rms(torch.cat([h[:, n], own[:, 0]]), Wt.norm), Wt.head).double(); lp = torch.log_softmax(lg, -1); li = [LET[X] for X in 'ABCD']
    res = {}
    for i, nm in enumerate(['prefill check'] + NAMES):
        z = lg[i, li]; res[nm] = dict(pred='ABCD'[int(z.argmax())], letter_logits=[round(float(a), 4) for a in z], top1_is_letter=int(lg[i].argmax()) in li)
    kl = float((lp[0].exp() * (lp[0] - lp[1])).sum()); torch.cuda.synchronize()
    return dict(id=item['_id'], rank=r, length=item['length'], difficulty=item['difficulty'], answer=item['answer'], S=S, truncated=cut, seconds=round(time.time() - t0, 2), check_kl=kl, methods=res)


def order():
    d = json.load(open(DATA)); d.sort(key=lambda x: hashlib.sha256(x['_id'].encode()).hexdigest()); return d


def half(d):
    c = collections.defaultdict(int); out = []
    for x in d:
        k = (x['length'], x['difficulty'])
        if c[k] % 2 == 0: out.append(x)
        c[k] += 1
    return out


with torch.inference_mode():
    Wt = Pinned()
    if MODE == 'test':
        for _ in range(2):
            row = answer(Wt, made_up(), 0); print(json.dumps(row), flush=True)
    else:
        d = order(); todo = d[:5] if MODE == 'speed' else d if MODE == 'all' else half(d); path = f'{OUT}/{"speed_" if MODE == "speed" else ""}rows.jsonl'
        done = {json.loads(l)['id'] for l in open(path)} if os.path.exists(path) and MODE != 'speed' else set()
        if MODE == 'speed' and os.path.exists(path): os.remove(path)
        rank = {x['_id']: i for i, x in enumerate(d)}; t0 = time.time(); k = 0
        print(f'{MODE}: {len(todo)} questions, {len(done)} already done', flush=True)
        for x in todo:
            if x['_id'] in done: continue
            row = answer(Wt, x, rank[x['_id']]); k += 1
            with open(path, 'a') as f: f.write(json.dumps(row) + '\n')
            left = len(todo) - len(done) - k; per = (time.time() - t0) / k
            print(f'{len(done) + k}/{len(todo)}  S={row["S"]}  {row["seconds"]:.1f} s  (mean {per:.1f} s, left about {left * per / 3600:.1f} h)', flush=True)
        if MODE == 'speed': print(f'projection: all 503 about {503 * per / 3600:.1f} h, half about {len(half(d)) * per / 3600:.1f} h (rule: half if all > 4 h)', flush=True)
