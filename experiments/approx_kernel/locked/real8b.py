"""Speed and error on the REAL K/V of a Llama model that does not fit on this card (layers are streamed from disk one at a time).
usage: real8b.py <repo id[@revision]> <S> <output prefix> [text articles] [needle articles]

For every layer and every document: prefill exactly (PyTorch Flash), then at each evaluated position p run one decode-attention step on K/V[0..p] with every method.
  err    attention output error vs FP32 exact attention, same q for all methods
  logit  every method carries its own hidden state through all layers -> next-token KL / top-1 vs the exact model (K/V prefix is exact)
  needle 5 random pass keys (5 cities, so the other 4 are distractors) hidden in the article at depth 10..90%, asked one after another; correct = the first answer token (3 digits) is the argmax
Every evaluated length is a multiple of 128 because FFD's quantizer needs that.
  time   kernel time, cold L2, methods interleaved, 7 rounds x 20 calls, 4 layers x text articles, K/V of exactly S tokens

CRITERIA FIXED BEFORE THE FIRST 8B RUN (2026-11-25). Our headline setting is 4-bit m=4096 (chosen earlier on the small models); m=1024 / 16384 are reported too.
Competitor settings are the ones their own papers / eval configs use: S2ANTA-prop S=128, S2ANTA-flash S=2048, FFD delta=5 and 7 (2-bit keys, FP8 residual, BS=128).
We say "better than X at X's setting" only if, at S=32768, B=1:  (1) median kernel time at least 1.2x lower and the ranges of the rounds do not overlap in every timed cell;
(2) mean next-token KL not higher;  (3) needles found not fewer.  Anything else is reported as a trade-off or as a loss."""
import sys, os
ARG = sys.argv[1:]; sys.argv = ['x']
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'experiments/shared_read_kernel')); H = os.path.dirname(os.path.abspath(__file__)); sys.path.append(H); EXT = os.path.join(os.path.dirname(H), 'ext')
import ast, csv, importlib.util, json, math, random, statistics as st, time
import torch, torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.utils.cpp_extension import load
from transformers import AutoConfig, AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb
from flashdecoding.backends import make_method
from flashdecoding.build import load_extension
from flashdecoding.io import read_jsonl
from shared_read import SharedRead
from ucf import UCF, stats, encode
load_extension()
MAN = os.path.expanduser('~/PP_main_sweep/results/runs/single_gpu_sweep_5070ti'); DT = torch.float16
REPO, S, OUT = ARG[0], int(ARG[1]), os.path.expanduser(ARG[2]); NTEXT, NNEEDLE = int(ARG[3]) if len(ARG) > 3 else 3, int(ARG[4]) if len(ARG) > 4 else 3; LEADS = int(os.environ.get('LEADS', 8))


def mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


FFDK = mod('ffd_fast_kernel', f'{EXT}/ffd/ffd_core/kernels/fast_decode_kernel.py')
_src = open(f'{EXT}/ffd/ffd_core/modeling/quantized_cache.py', encoding='utf-8').read(); _fn = [n for n in ast.parse(_src).body if isinstance(n, ast.FunctionDef) and n.name == 'quantize_symmetric_blocks'][0]
_ns = {'torch': torch, 'SUPPORTED_K_BITS': (2, 4)}; exec(ast.get_source_segment(_src, _fn), _ns); ffd_quant = _ns['quantize_symmetric_blocks']


def ext(name, d):
    b = os.path.expanduser(f'~/gqa_proto_build_{name}'); os.makedirs(b, exist_ok=True)
    return load(name, [f'{EXT}/santa/{d}/santa_cuda.cpp', f'{EXT}/santa/{d}/santa_cuda_kernel.cu'], extra_cflags=['-O3'], extra_cuda_cflags=['-O3'], build_directory=b, verbose=False)


PROP, FL = ext('santa_prop_batch_cuda', 'santa_fused_proportional_tile_budgets'), ext('santa_flash_batch_cuda', 'flash_style_fused_santa_fixed_tile_budgets')
BUF = torch.zeros(64 << 20, dtype=torch.float32, device='cuda')


def us(f, reps=20):
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev: BUF.amax(); a.record(); f(); b.record()
    torch.cuda.synchronize(); return sum(a.elapsed_time(b) for a, b in ev) * 1000 / reps


class Weights:
    def __init__(s, repo):
        s.dir = snapshot_download(repo.split('@')[0], revision=repo.split('@')[1] if '@' in repo else None, local_files_only=True, allow_patterns=['*.json', '*.safetensors']); ix = f'{s.dir}/model.safetensors.index.json'
        s.map = json.load(open(ix))['weight_map'] if os.path.exists(ix) else None; s.f = {}
    def get(s, name, dev='cuda'):
        fn = s.map[name] if s.map else 'model.safetensors'
        if fn not in s.f: s.f[fn] = safe_open(f'{s.dir}/{fn}', framework='pt', device='cpu')
        return s.f[fn].get_tensor(name).to(dev, DT)
    def layer(s, i): return {n: s.get(f'model.layers.{i}.{n}.weight') for n in ('input_layernorm', 'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'post_attention_layernorm', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')}


W8 = Weights(REPO); CFG = AutoConfig.from_pretrained(W8.dir)
if os.environ.get('FAKE8B'):                           # code test only: 8B shapes, random weights, 2 layers
    for a, b in dict(hidden_size=4096, num_attention_heads=32, num_key_value_heads=8, head_dim=128, intermediate_size=14336, num_hidden_layers=2, tie_word_embeddings=False).items(): setattr(CFG, a, b)
    _C, _I, _V = 4096, 14336, CFG.vocab_size; _sh = {'q_proj': (4096, _C), 'k_proj': (1024, _C), 'v_proj': (1024, _C), 'o_proj': (_C, 4096), 'gate_proj': (_I, _C), 'up_proj': (_I, _C), 'down_proj': (_C, _I), 'embed_tokens': (_V, _C), 'lm_head': (_V, _C)}
    def _fake(name, dev='cuda'):
        n = name.split('.')[-2]; torch.manual_seed(abs(hash(name)) % 2 ** 31); return (torch.randn(_sh[n], device='cuda').mul_(.02) if n in _sh else torch.ones(_C, device='cuda')).to(dev, DT)
    W8.get = _fake
Hq, Hkv, L, EPS = CFG.num_attention_heads, CFG.num_key_value_heads, CFG.num_hidden_layers, CFG.rms_norm_eps; D = getattr(CFG, 'head_dim', None) or CFG.hidden_size // Hq; g = Hq // Hkv
TOK = AutoTokenizer.from_pretrained(W8.dir); ROPE = LlamaRotaryEmbedding(config=CFG, device='cuda')
def rms(x, w): y = x.float(); return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype) * w
def mlp(x, w):
    x2 = rms(x, w['post_attention_layernorm']); return torch.cat([F.linear(F.silu(F.linear(c, w['mlp.gate_proj'])) * F.linear(c, w['mlp.up_proj']), w['mlp.down_proj']) for c in x2.split(4096, 1)], 1)
def qkv(x, w, pos):                                   # x (B,T,C), pos (T,) -> (B,H,T,D)
    x = rms(x, w['input_layernorm']); B, T, _ = x.shape; q, k, v = (F.linear(x, w[f'self_attn.{n}_proj']).view(B, T, h, D).transpose(1, 2) for n, h in (('q', Hq), ('k', Hkv), ('v', Hkv)))
    cos, sin = ROPE(x, pos[None]); q, k = apply_rotary_pos_emb(q, k, cos, sin); return q, k, v


# ---------------- documents
def make_docs():
    rows = [r for r in read_jsonl(f'{MAN}/llama32_longbench.jsonl') if r['target_seq_len'] == S]; docs = []
    for a, r in enumerate(rows[:NTEXT]): docs.append(dict(kind='text', name=f'text{a}', ids=r['token_ids'], pos=[S - 1 - 128 * i for i in range(LEADS)][::-1], tgt=None))
    city = ['Tokyo', 'Paris', 'Cairo', 'Lima', 'Oslo', 'Delhi', 'Rome', 'Quito', 'Berlin', 'Seoul']; enc = lambda t: TOK.encode(t, add_special_tokens=False)
    for a in range(NNEEDLE):
        rnd = random.Random(f'real8b-{S}-{a}'); cs = rnd.sample(city, 5); pk = {c: str(rnd.randint(10000, 99999)) for c in cs}; body = list(rows[a % len(rows)]['token_ids']); ins = {c: enc(f' The pass key for {c} is {pk[c]}. ') for c in cs}
        n0 = S - 5 * 128; hay = body[:n0 - sum(len(x) for x in ins.values())]; seq, last = [], 0                   # 5 keys in the haystack, then 5 blocks of 128 tokens, each ends with one question
        for c, x in zip(cs, (.1, .3, .5, .7, .9)): i = int(len(hay) * x); seq += hay[last:i] + ins[c]; last = i
        seq += hay[last:]; assert len(seq) == n0; pos, tgt, key, nxt, prev = [], [], [], len(hay), []
        for c in rnd.sample(cs, 5):                                                                                 # the first answer token (3 digits) is the one that has to be found
            head, full = enc(f'\nThe pass key for {c} is '), enc(f'\nThe pass key for {c} is {pk[c]}.'); n = 0
            while n < len(head) and head[n] == full[n]: n += 1
            fill = 128 - len(prev) - n; seq += prev + body[nxt:nxt + fill] + full[:n]; nxt += fill; prev = full[n:]; pos.append(len(seq) - 1); tgt.append(full[n]); key.append(c)
        assert len(seq) == S and all((x + 1) % 128 == 0 for x in pos)
        docs.append(dict(kind='needle', name=f'needle{a}', ids=seq, pos=pos, tgt=tgt, key=key))
    return docs


def methods(q, k, v):
    """closures over the q buffer (1,Hq,1,D); refill it in place and call again. K/V (1,Hkv,S,D) contiguous."""
    n = k.shape[2]; m = {}; q1 = q[0, :, 0]; qf = q.transpose(1, 2)
    def folded():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION): return F.scaled_dot_product_attention(q.reshape(1, Hkv, g, D), k, v).reshape(1, Hq, 1, D)
    m['PyTorch Flash (folded)'] = lambda sd: folded()
    f0 = make_method('custom_split', q, k, v, 64)[0]; m['main N=64'] = lambda sd: f0()
    s0 = SharedRead(q, k, v, 64); m['shared-read (exact)'] = lambda sd: s0.run()
    kf, vf = k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous(); k1, v1 = kf[0], vf[0]
    for s in (128, 512): m[f'S2ANTA-prop S={s}'] = (lambda s: lambda sd: PROP.decode_systematic_scalar(q1, k1, v1, s, sd)[0].reshape(1, Hq, 1, D))(s)
    for s in (256, 2048) if D == 128 else (): m[f'S2ANTA-flash S={s}'] = (lambda s: lambda sd: FL.decode_systematic_scalar(q1, k1, v1, s, sd)[0].reshape(1, Hq, 1, D))(s)
    if D == 128:
        kq, sc, res = ffd_quant(kf, 128, 2); kq, sc, res = kq.contiguous(), sc.float().contiguous(), res.contiguous()
        for dl in (5., 7., 10.): m[f'FFD delta={dl:.0f}'] = (lambda dl: lambda sd: FFDK.attn_forward_decode_quantized(q=qf, k_q=kq, k_scale=sc, v=vf, k_residual=res, k_bits=2, scale=1 / math.sqrt(D), BS=128, SBS=None, delta=dl, use_fp8_residual=True, num_splits=128).reshape(1, Hq, 1, D))(dl)
    mu, sig = stats(k, 4); code = encode(k, mu, sig, 4)
    for b, P in ((1024, 16), (4096, 32), (16384, 64)):
        if b < n:
            u = UCF(q, k, v, code, sig, 4, b, 64, 128, P)
            def run(sd, u=u): u.seed = sd; return u.run()
            m[f'ours 4-bit m={b}'] = run
    if os.environ.get('TWOBIT'):                           # exploratory, added after the first 8B run
        mu2, sig2 = stats(k, 2); code2 = encode(k, mu2, sig2, 2)
        for b, P in ((1024, 16), (4096, 32), (8192, 32)):
            if b < n:
                u2 = UCF(q, k, v, code2, sig2, 2, b, 64, 64, P)
                def run2(sd, u=u2): u.seed = sd; return u.run()
                m[f'ours 2-bit m={b}'] = run2
    if os.environ.get('ONLY'): m = {a: f for a, f in m.items() if any(a.startswith(x) for x in os.environ['ONLY'].split(','))}
    return m


def oracle(q, k, v):
    s = torch.matmul(q[0].view(Hkv, g, D).float(), k[0].float().transpose(-1, -2)) / D ** .5; return torch.matmul(torch.softmax(s, -1), v[0].float()).view(1, Hq, 1, D)


def save(n, rows):
    with open(f'{OUT}_{n}.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)


ERR, TIME, LOG = [], [], []
with torch.inference_mode():
    docs = make_docs(); emb = W8.get('model.embed_tokens.weight', 'cpu'); t0 = time.time(); TL = list(range(L)) if os.environ.get('ALLLAYERS') else sorted({0, L // 3, 2 * L // 3, L - 1})
    for d in docs: d['h'] = F.embedding(torch.tensor([d['ids']]), emb); d['own'] = None
    print(f'{REPO} S={S} heads {Hq}/{Hkv}/{D} layers {L}; {len(docs)} documents, {sum(len(d["pos"]) for d in docs)} evaluated positions', flush=True)
    for l in range(L):
        w = W8.layer(l)
        for d in docs:
            h = d['h'].cuda(); q, k, v = qkv(h, w, torch.arange(S, device='cuda')); kc, vc = k.contiguous(), v.contiguous()
            qe = {p: q[:, :, p:p + 1].contiguous().clone() for p in d['pos']}
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION): a = F.scaled_dot_product_attention(q, kc.repeat_interleave(g, 1), vc.repeat_interleave(g, 1), is_causal=True)
            del q, k, v; h = h + F.linear(a.transpose(1, 2).reshape(1, S, Hq * D), w['self_attn.o_proj']); del a; h = h + mlp(h, w); d['h'] = h.cpu(); del h
            for j, p in enumerate(d['pos']):
                kp, vp = (kc, vc) if p == S - 1 else (kc[:, :, :p + 1].contiguous(), vc[:, :, :p + 1].contiguous()); qb = qe[p].clone(); M = methods(qb, kp, vp); names = list(M); ref = oracle(qb, kp, vp); sd = 1690 + 1000 * l + p
                if d['own'] is None: d['own'] = {}
                if j not in d['own']: d['own'][j] = {n: F.embedding(torch.tensor([[d['ids'][p]]]), emb).cuda() for n in names}
                for n in names: ERR.append(dict(doc=d['name'], pos=p, layer=l, method=n, rel_l2=float((M[n](sd).float() - ref).norm() / ref.norm())))
                if d['kind'] == 'text' and p == S - 1 and l in TL:
                    for n in names:
                        for _ in range(5): M[n](sd)
                    torch.cuda.synchronize(); r = {}
                    for _ in range(7):
                        for n in names: r.setdefault(n, []).append(us(lambda: M[n](sd)))
                    for n, x in r.items(): TIME.append(dict(doc=d['name'], layer=l, method=n, us_median=round(st.median(x), 1), us_min=round(min(x), 1), us_max=round(max(x), 1), rounds=len(x)))
                own = torch.cat([d['own'][j][n] for n in names]); qo = qkv(own, w, torch.tensor([p], device='cuda'))[0]; outs = []
                for i, n in enumerate(names): qb.copy_(qo[i:i + 1]); outs.append(M[n](sd).clone())
                own = own + F.linear(torch.cat(outs).transpose(1, 2).reshape(len(names), 1, Hq * D), w['self_attn.o_proj']); own = own + mlp(own, w)
                d['own'][j] = {n: own[i:i + 1] for i, n in enumerate(names)}; del M, kp, vp, outs
            del kc, vc, qe; torch.cuda.empty_cache()
        del w; print(f'  layer {l + 1}/{L}  {time.time() - t0:.0f} s', flush=True)
    norm = W8.get('model.norm.weight'); head = W8.get('lm_head.weight') if not CFG.tie_word_embeddings else emb.cuda(); lg = lambda x: F.log_softmax(F.linear(rms(x, norm), head).float().double(), -1)
    for d in docs:
        for j, p in enumerate(d['pos']):
            ref = lg(d['h'][:, p].cuda())[0]
            for n, x in d['own'][j].items():
                lp = lg(x[:, 0])[0]; LOG.append(dict(doc=d['name'], pos=p, key=d['key'][j] if d['kind'] == 'needle' else '', method=n, top1_same=int(lp.argmax() == ref.argmax()), kl=float((ref.exp() * (ref - lp)).sum()), target_ok=int(lp.argmax() == d['tgt'][j]) if d['tgt'] else '', ref_ok=int(ref.argmax() == d['tgt'][j]) if d['tgt'] else ''))
    if os.environ.get('HFCHECK'):                          # small models only: is the streamed forward pass the same as Hugging Face?
        from transformers import AutoModelForCausalLM
        hf = AutoModelForCausalLM.from_pretrained(W8.dir, torch_dtype=DT, attn_implementation='sdpa').to('cuda').eval()
        for d in docs:
            hs = hf.model(input_ids=torch.tensor([d['ids']], device='cuda')).last_hidden_state; x = [F.log_softmax(hf.lm_head(hs[:, p]).float().double(), -1)[0] for p in d['pos']]; y = [lg(d['h'][:, p].cuda())[0] for p in d['pos']]
            print(f'  HF check {d["name"]}: top-1 same {sum(int(a.argmax() == b.argmax()) for a, b in zip(x, y))}/{len(x)}  KL mean {sum(float((a.exp() * (a - b)).sum()) for a, b in zip(x, y)) / len(x):.1e}', flush=True)
save('err', ERR); save('time', TIME); save('logit', LOG)
print(f'S={S}: time = median over cells of the medians [min-max of all rounds]; error = relative L2 vs FP32 exact; KL/top-1 vs the exact model; needles = first answer token (3 digits) right')
base = st.median(r['us_median'] for r in TIME if r['method'].startswith('PyTorch')) if TIME else 1
for n in dict.fromkeys(r['method'] for r in ERR):
    t = [r for r in TIME if r['method'] == n]; e = sorted(r['rel_l2'] for r in ERR if r['method'] == n); x = [r for r in LOG if r['method'] == n]; k = sorted(r['kl'] for r in x); nd = {}
    for r in x:
        if r['key']: nd[(r['doc'], r['key'])] = min(nd.get((r['doc'], r['key']), 1), r['target_ok'])
    tm = st.median(r['us_median'] for r in t) if t else 0
    print(f'  {n:24s} {tm:7.1f} us [{min(r["us_min"] for r in t):.0f}-{max(r["us_max"] for r in t):.0f}] {base/tm:5.2f}x | error mean {sum(e)/len(e):.1e} p95 {e[int(.95*len(e))]:.1e} | KL mean {sum(k)/len(k):.1e} max {k[-1]:.1e} | top-1 {sum(r["top1_same"] for r in x)}/{len(x)} | needles {sum(nd.values())}/{len(nd)}', flush=True)
