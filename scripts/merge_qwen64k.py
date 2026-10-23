"""Read-only reuse of measured short contexts, plus new 64K; preserve every raw timestamp."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import sha256_file,read_jsonl,write_jsonl,token_hash

ROOT=Path(__file__).resolve().parents[1]


def verify_reused_implementation(baseline,new=None):
    """Verify the unchanged Qwen timing/math from the baseline's hash-verified Git sources.

    The only permitted edits are the separate dense Llama dispatch, supported
    architecture lists/error text and the dataset's input-source label.
    """
    receipt=json.loads((baseline/'run.json').read_text())
    revision=json.loads((baseline/'raw/llm.env.json').read_text())['git_commit']
    functions={
        'flashdecoding/llm.py':['prefill','generation','reference_sequence','output_step','generation_position_policy'],
        'flashdecoding/capture.py':['capture_prompt','capture_sdpa','tensor_hash','resolve_layer','validate_manifest_row'],
        'flashdecoding/models.py':['load_model','new_cache','head_dim','full_attention_layers','configure_qwen35_sdpa'],
        'benchmarks/bench_llm.py':['main'],
    }
    class MetadataOnly(ast.NodeTransformer):
        def visit_Compare(self,node):
            self.generic_visit(node)
            if isinstance(node.left,ast.Attribute) and node.left.attr=='model_type':
                for value in node.comparators:
                    if isinstance(value,ast.List):value.elts=[x for x in value.elts if not (isinstance(x,ast.Constant) and x.value=='llama')]
                if len(node.comparators)==1 and isinstance(node.comparators[0],ast.List) and len(node.comparators[0].elts)==1:
                    node.comparators=[node.comparators[0].elts[0]]
                    node.ops=[ast.NotEq() if isinstance(node.ops[0],ast.NotIn) else ast.Eq()]
            return node
        def visit_Call(self,node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='exp' and node.func.attr=='base' and len(node.args)==2:
                node.args[1]=ast.Constant(value='input_source_label')
            return node
        def visit_Constant(self,node):
            if node.value in ['Only full-attention Qwen2.5 is supported','Unsupported attention model architecture']:
                return ast.Constant(value='architecture_guard_error')
            return node
    proofs={}
    for path,names in functions.items():
        expected_hash=receipt['config']['source_hashes'][path]
        # Runs may have measured uncommitted changes that were committed later.
        # Resolve by the RECORDED SOURCE HASH, never assume Git HEAD alone is
        # the measured implementation. Preserve the original recorded commit.
        history=subprocess.check_output(['git','log','--all','--format=%H','--',path],cwd=ROOT,text=True).splitlines()
        source=None
        for source_revision in dict.fromkeys([revision,'HEAD',*history]):
            try:candidate=subprocess.check_output(['git','show',f'{source_revision}:{path}'],cwd=ROOT,stderr=subprocess.DEVNULL)
            except subprocess.CalledProcessError:continue
            if hashlib.sha256(candidate).hexdigest()==expected_hash:source=candidate;break
        if source is None:raise ValueError(f'Cannot find hash-verified baseline source in Git history: {path}')
        old_hash=expected_hash
        current=(ROOT/path).read_bytes();new_hash=hashlib.sha256(current).hexdigest()
        if new is not None and new['config']['source_hashes'][path]!=new_hash:raise ValueError(f'Measured implementation no longer matches working source: {path}')
        trees=[MetadataOnly().visit(ast.parse(text)) for text in [source,current]]
        for name in names:
            nodes=[next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name) for tree in trees]
            if ast.dump(nodes[0],include_attributes=False)!=ast.dump(nodes[1],include_attributes=False):
                raise ValueError(f'Qwen math/timing implementation changed: {path}:{name}')
        proofs[path]=dict(baseline_sha256=old_hash,new_sha256=new_hash,verified_functions=names,
                          recorded_git_commit=revision,hash_matching_source_revision=source_revision)
    return proofs


def validate_protocol(old,new):
    for key in ['warmup','repeats','trials','steps','llm_warmup','numerical_checks']:
        if old['config']['settings'][key]!=new['config']['settings'][key]:raise ValueError(f'Benchmark protocol differs: {key}')
    for key in ['model','model_revision','n_split','allow_position_extension']:
        if old['config']['arguments'][key]!=new['config']['arguments'][key]:raise ValueError(f'Model protocol differs: {key}')
    # The hybrid decode, native linear attention and CUDA implementation must
    # remain the same. Llama support changes only the separate dense dispatch.
    hashes=old['config']['source_hashes'];other=new['config']['source_hashes']
    for key in hashes:
        if key.startswith('csrc/') or key in ['flashdecoding/qwen35.py','flashdecoding/compile.py','flashdecoding/ops.py','flashdecoding/backends.py']:
            if hashes[key]!=other.get(key):raise ValueError(f'Measured implementation differs: {key}')


def filter_rows(rows,sample_ids,lengths,synthetic=False):
    return [r for r in rows if int(r['target_seq_len']) in lengths and (synthetic or r['sample_id'] in sample_ids)]


def verify_nested_prompts(old,new,old_receipt,new_receipt,ids,short_lengths):
    manifests=[]
    for run,receipt in [(old,old_receipt),(new,new_receipt)]:
        path=run/'manifests/longbench.jsonl'
        if receipt['stages']['prepare']['artifacts'].get(str(path))!=sha256_file(path):
            raise ValueError(f'Measured input manifest changed: {path}')
        manifests.append([r for r in read_jsonl(path) if r['sample_id'] in ids])
    extended={r['sample_id']:r for r in manifests[1] if r['target_seq_len']==65536}
    if set(extended)!=set(ids):raise ValueError('64K article identities differ from the selected old articles')
    for row in manifests[0]:
        if row['target_seq_len'] not in short_lengths:continue
        full=extended[row['sample_id']]
        if row['sample_key']!=full['sample_key'] or token_hash(full['token_ids'][-row['target_seq_len']:])!=row['prompt_sha256']:
            raise ValueError('New 64K prompt is not the exact same-article tail extension of an old measured prompt')
    return manifests[0]+manifests[1]


def read_verified(run,name,receipt):
    stage=receipt['stages'][name]
    if not stage.get('accepted',stage['returncode']==0):raise ValueError(f'{run}: measured stage {name} did not succeed')
    path=(run/'raw'/f'{name}.csv').resolve()
    recorded=stage['artifacts'].get(str(path))
    if not recorded or sha256_file(path)!=recorded:raise ValueError(f'Measured CSV hash mismatch: {path}')
    with path.open() as f:return list(csv.DictReader(f))


def validate_rows(old,new,name,ids,trials,lengths):
    invariant=['gpu_uuid','gpu_name','sm_count','compute_capability','cuda_runtime','pytorch_version',
               'dtype','batch','heads_q','heads_kv','head_dim','measurement_mode','kernel_version','extension_sha256',
               'model_id','model_revision','dataset_revision','tokenizer_revision','layer_index','warmup','repeats']
    if name=='llm':invariant+=['generated_tokens','generation_policy','n_split','prefill_backend','compile_scope','numerical_checks','native_position_limit']
    if name=='synthetic':invariant=[k for k in invariant if k not in ['model_id','model_revision','dataset_revision','tokenizer_revision','layer_index']]
    for key in invariant:
        left={r.get(key,'') for r in old};right={r.get(key,'') for r in new}
        if left!=right or len(left)!=1:raise ValueError(f'{name}: incompatible measured provenance {key}: {left} vs {right}')
    combined=old+new
    candidates=set(r['requested_n_split'] for r in combined) if name in ['split','synthetic'] else set('ABCD') if name=='llm' else {'custom_unsplit','custom_split','eager_fp16','sdpa_math','sdpa_efficient','flashattention2'}
    method='requested_n_split' if name in ['split','synthetic'] else 'variant' if name=='llm' else 'algorithm'
    seen=set()
    for row in combined:
        if row['status']!='ok' and not (name=='backends' and row['algorithm']=='flashattention2' and row['status']=='unavailable'):
            raise ValueError(f'{name}: missing timing: {row["status"]} {row.get("skip_reason")}')
        if name=='llm' and (int(row['kv_tokens_start'])!=int(row['target_seq_len']) or
                           int(row['kv_tokens_end'])!=int(row['target_seq_len'])+int(row['generated_tokens'])-1):
            raise ValueError('Measured KV lengths do not match the stated experiment')
        key=(int(row['target_seq_len']),row['sample_id'],row[method],int(row['trial']))
        if key in seen:raise ValueError(f'Duplicate measured row: {key}')
        seen.add(key)
    samples={r['sample_id'] for r in combined} if name=='synthetic' else set(ids)
    expected={(s,sid,m,t) for s in lengths for sid in samples for m in candidates for t in range(trials)}
    if seen!=expected:raise ValueError(f'{name}: incomplete fixed pool: missing {len(expected-seen)}, unexpected {len(seen-expected)}')


def main():
    import pandas as pd
    from flashdecoding.analysis import summarize
    from flashdecoding.method_analysis import summarize_methods
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-run',required=True);p.add_argument('--extension-run',required=True)
    p.add_argument('--plan',required=True);p.add_argument('--outdir',required=True)
    p.add_argument('--overwrite',action='store_true');a=p.parse_args()
    old=Path(a.baseline_run).resolve();new=Path(a.extension_run).resolve();out=Path(a.outdir).resolve()
    if out==old or out==new or old in out.parents or new in out.parents:raise ValueError('Combined analysis must be separate from both measured runs')
    if out.exists() and not a.overwrite:p.error('Combined output exists; use --overwrite to rebuild derived results')
    plan=json.loads(Path(a.plan).read_text());ids=set(plan['sample_ids']);lengths=plan['lengths'];short=[s for s in lengths if s<65536]
    before={str(path):sha256_file(path) for run in [old,new] for path in [run/'run.json',run/'manifests/longbench.jsonl',*list((run/'raw').glob('*.csv'))]}
    old_receipt=json.loads((old/'run.json').read_text());new_receipt=json.loads((new/'run.json').read_text())
    validate_protocol(old_receipt,new_receipt)
    implementation_proof=verify_reused_implementation(old,new_receipt)
    manifest=verify_nested_prompts(old,new,old_receipt,new_receipt,ids,short)
    for d in ['raw','summary','figures','manifests','logs']:(out/d).mkdir(parents=True,exist_ok=True)
    sources={};bundle=hashlib.sha256(json.dumps(dict(inputs=before,ids=sorted(ids)),sort_keys=True).encode()).hexdigest()
    time_range=[];commits=[]
    for name in ['synthetic','split','backends','llm']:
        left=filter_rows(read_verified(old,name,old_receipt),ids,short,name=='synthetic')
        right=filter_rows(read_verified(new,name,new_receipt),ids,[65536],name=='synthetic')
        validate_rows(left,right,name,ids,old_receipt['config']['settings']['trials'],lengths)
        rows=[]
        for origin,part in [(old,left),(new,right)]:
            for row in part:rows.append(dict(row,source_run=str(origin),source_csv_sha256=before[str(origin/'raw'/f'{name}.csv')]))
        raw=pd.DataFrame(rows);raw.to_csv(out/'raw'/f'{name}.csv',index=False)
        time_range=list(raw.timestamp.unique());commits=list(raw.git_commit.unique())
        if name in ['synthetic','split']:
            summary,samples,cohorts=summarize(raw,'available-subsets')
            tables={'summary':summary,'samples':samples,'cohorts':cohorts}
        else:tables=summarize_methods(raw,'llm' if name=='llm' else 'kernel','available-subsets')
        for label,table in tables.items():
            path=out/'summary'/f'{name}{"" if label=="summary" else "_"+label}'
            if isinstance(table,list):path.with_suffix('.json').write_text(json.dumps(table,indent=2,default=str)+'\n');continue
            table=table.copy()
            if not table.empty:
                table['curve_bundle_id']=bundle
                table['requested_seq_lens']=json.dumps(lengths)
                table['minimum_context_tokens']=65537
                table['curve_time_range']=' / '.join(sorted(set(time_range)))
                table['curve_git_commits']=' / '.join(sorted(set(commits)))
            table.to_csv(path.with_suffix('.csv'),index=False)
        sources[name]=dict(reused_rows=len(left),new_rows=len(right),selected_articles=len(ids) if name!='synthetic' else None)
        plot='scripts/plot_context_sweep.py' if name in ['synthetic','split'] else 'scripts/plot_method_interaction.py'
        args=[sys.executable,plot,'--input',str(out/'summary'/f'{name}.csv'),'--outdir',str(out/'figures'/name)]
        if a.overwrite:args.append('--overwrite')
        with (out/'logs'/f'{name}_plots.log').open('w') as log:subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    write_jsonl(out/'manifests/longbench.jsonl',[r for r in manifest if r['sample_id'] in ids],a.overwrite)
    if any(sha256_file(path)!=sha for path,sha in before.items()):raise RuntimeError('Measured inputs changed during analysis')
    provenance=dict(complete=True,curve_bundle_id=bundle,selection=plan,source_hashes=before,counts=sources,
                    verified_reused_implementation=implementation_proof,
                    original_inputs_unchanged=True,raw_timestamps_preserved=True,
                    grouping='Only plotting joins timestamps/git commits under a validated curve_bundle_id; raw and summary rows retain original provenance')
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    summary=pd.read_csv(out/'summary/llm.csv',keep_default_na=False)
    lines=['# Qwen3.5-2B：128～64K 測速','',f'固定 {len(ids)} 篇文章，兩種 tokenizer 下的 context 都超過 65,536 token。',
           '128～32K 直接重用原始量測，只補跑 64K；原始時間戳、程式版本、來源路徑與 CSV hash 保留在 raw／summary／provenance.json。',
           '這裡沒有執行品質測試。Synthetic 與真實文章測速分開保存。','',
           '| S | 文章數 | A ms/token | B ms/token | C ms/token | D ms/token | A E2E ms | B E2E ms | C E2E ms | D E2E ms |','|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in lengths:
        points=summary[summary.target_seq_len.astype(int)==s].set_index('method')
        values=[f'{float(points.loc[v,metric]):.6f}' for metric in ['decode_ms_per_token_median','e2e_latency_ms_median'] for v in 'ABCD']
        lines.append('| '+' | '.join([str(s),str(len(ids)),*values])+' |')
    lines+=['','完整 metrics：`summary/{synthetic,split,backends,llm}.csv`；圖：`figures/`；抽樣與來源：`provenance.json`。','']
    (out/'RESULTS.md').write_text('\n'.join(lines));print(out/'RESULTS.md')


if __name__=='__main__':main()
