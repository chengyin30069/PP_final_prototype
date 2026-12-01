"""New articles for the 2-bit confirmation: the official selection rule of the team repo (sorted ids, Random(42).shuffle, eligible unique contexts), positions 4..19. Positions 1..3 are the ones used so far. Reads only the cached data set."""
import sys, os, json, hashlib
sys.path.insert(0, os.getcwd())
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer
from flashdecoding.io import read_jsonl
from scripts.prepare_longbench import select_documents, TEMPLATE, TOKENIZERS, DATASET, DATASET_REVISION
OUT = sys.argv[1]; NT, NN = 8, 8; FROM = int(sys.argv[2]) if len(sys.argv) > 2 else 3; OLDDOCS = sys.argv[3] if len(sys.argv) > 3 else ''
rec = json.loads(Path(hf_hub_download(DATASET, 'data.json', repo_type='dataset', revision=DATASET_REVISION, local_files_only=True)).read_text())
tok = {n: AutoTokenizer.from_pretrained(n, revision=r, local_files_only=True) for n, r in TOKENIZERS.items()}
sel = select_documents(rec, tok, FROM + NT + NN, 42)
old = json.load(open(os.path.expanduser('~/PP_main_sweep/results/runs/single_gpu_sweep_5070ti/llama32_longbench.selection.json')))['articles']
assert [r['_id'] for r, _ in sel[:3]] == [a['sample_id'] for a in old], 'selection rule does not reproduce the old articles'
T8 = AutoTokenizer.from_pretrained(snapshot_download('meta-llama/Llama-3.1-8B-Instruct', local_files_only=True, allow_patterns=['*.json']))
enc = lambda r: T8.encode(TEMPLATE.format(**r), add_special_tokens=False, verbose=False)
man = read_jsonl(os.path.expanduser('~/PP_main_sweep/results/runs/single_gpu_sweep_5070ti/llama32_longbench.jsonl'))
assert enc(sel[0][0])[-32768:] == [x for x in man if x['target_seq_len'] == 32768][0]['token_ids'], 'tokenizer differs'
docs = []
for i, (r, _) in enumerate(sel[FROM:]):
    ids = enc(r); docs.append(dict(use='text' if i < NT else 'needle', rank=i + FROM, id=r['_id'], domain=r['domain'], sub=r.get('sub_domain'), sha=hashlib.sha256(r['context'].encode()).hexdigest(), tokens=len(ids), ids=ids[-65536:]))
    print(docs[-1]['use'], docs[-1]['rank'], docs[-1]['id'], docs[-1]['domain'], '|', docs[-1]['sub'], '|', len(ids))
assert not {d['sha'] for d in docs} & {a['source_context_sha256'] for a in old}
if OLDDOCS: assert not {d['sha'] for d in docs} & {d['sha'] for d in json.load(open(OLDDOCS))}, 'overlaps the previous confirmation set'
json.dump(docs, open(OUT, 'w')); print('wrote', OUT, hashlib.sha256(open(OUT, 'rb').read()).hexdigest())
