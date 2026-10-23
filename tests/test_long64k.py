import copy
from pathlib import Path
import subprocess
import sys
import json
import pandas as pd
import pytest
from scripts.prepare_long64k import eligible_articles,MODELS
from scripts.merge_qwen64k import filter_rows,validate_rows,validate_protocol


def test_common_64k_selection_excludes_short_context_in_either_tokenizer():
    qwen=MODELS['qwen35'][0]
    rows=[dict(sample_id=str(i),context_tokens_by_tokenizer={qwen:n}) for i,n in enumerate([65536,65537,80000])]
    chosen=eligible_articles(rows,{'0':90000,'1':65536,'2':70000})
    assert [r['sample_id'] for r in chosen]==['2']
    with pytest.raises(ValueError):eligible_articles(rows,{'0':1,'1':1,'2':1})


def llm_rows(s,timestamp):
    return [dict(target_seq_len=str(s),sample_id='kept',variant=v,trial='0',status='ok',
                 timestamp=timestamp,gpu_uuid='gpu',generated_tokens='128',kv_tokens_start=str(s),kv_tokens_end=str(s+127)) for v in 'ABCD']


def test_merge_preserves_measured_rows_and_rejects_missing_or_incompatible_trials():
    old=llm_rows(128,'old time');new=llm_rows(65536,'new time')
    unchanged=copy.deepcopy(old+new)
    validate_rows(old,new,'llm',{'kept'},1,[128,65536])
    assert old+new==unchanged
    assert filter_rows(old+[dict(old[0],sample_id='excluded')],{'kept'},[128])==old
    with pytest.raises(ValueError,match='incomplete'):validate_rows(old,new[:-1],'llm',{'kept'},1,[128,65536])
    bad=copy.deepcopy(new);bad[0]['gpu_uuid']='another gpu'
    with pytest.raises(ValueError,match='gpu_uuid'):validate_rows(old,bad,'llm',{'kept'},1,[128,65536])
    bad=copy.deepcopy(new);bad[0]['kv_tokens_end']='65536'
    with pytest.raises(ValueError,match='KV lengths'):validate_rows(old,bad,'llm',{'kept'},1,[128,65536])


def test_merged_plot_joins_two_dates_without_rewriting_summary_provenance(tmp_path):
    from flashdecoding.method_analysis import GROUP,LLM_METRICS,summarize_methods
    rows=[]
    for s,time in [(128,'original'),(65536,'extension')]:
        for variant,latency in zip('ABCD',[10,8,7,6]):
            r={k:'' for k in GROUP}
            r.update(run_id='llm',timestamp=time,git_commit=time,input_source='long32k_e2e',variant=variant,
                     aliases=variant,dataset_subset='long_context_32k',sample_id='kept',sample_key='key',
                     cohort_rank=0,balanced_cohort=True,status='ok',valid=True,model_revision='model',
                     dataset_revision='data',tokenizer_revision='tok',prompt_sha256='hash',
                     reference_tokens_sha256=f'ref{s}',target_seq_len=s,trial=0)
            r.update({metric:latency for metric in LLM_METRICS});rows.append(r)
    tables=summarize_methods(pd.DataFrame(rows),'llm')
    for label in ['summary','interactions']:
        table=tables[label];table['curve_bundle_id']='verified bundle'
        table['curve_time_range']='original / extension';table['curve_git_commits']='original / extension'
        table['requested_seq_lens']=json.dumps([128,65536])
        table.to_csv(tmp_path/('llm.csv' if label=='summary' else 'llm_interactions.csv'),index=False)
    before=(tmp_path/'llm.csv').read_bytes()
    result=subprocess.run([sys.executable,'scripts/plot_method_interaction.py','--input',str(tmp_path/'llm.csv'),
                           '--outdir',str(tmp_path/'figures')],capture_output=True,text=True,cwd=Path(__file__).resolve().parents[1])
    assert result.returncode==0,result.stderr
    assert len(list((tmp_path/'figures').glob('*.png')))==10
    assert (tmp_path/'llm.csv').read_bytes()==before


def test_complete_cpu_merge_pipeline_preserves_raw_sources(tmp_path,monkeypatch):
    """Synthetic fixtures exercise full CSV/table/plot assembly without GPU measurements."""
    import csv
    from flashdecoding.analysis import CONTEXT
    from flashdecoding.method_analysis import GROUP,LLM_METRICS,KERNEL_METRICS
    from flashdecoding.io import sha256_file,write_jsonl,token_hash
    import scripts.merge_qwen64k as merger
    old=tmp_path/'old';new=tmp_path/'new';out=tmp_path/'combined'
    settings=dict(warmup=50,repeats=200,trials=1,steps=128,llm_warmup=2,numerical_checks='disabled')
    arguments=dict(model='model',model_revision='revision',n_split=16,allow_position_extension=False)
    for root,s,date in [(old,128,'original'),(new,65536,'extension')]:
        (root/'raw').mkdir(parents=True);(root/'manifests').mkdir()
        receipt=dict(config=dict(settings=settings,arguments=arguments,source_hashes={}),stages={})
        prompt=[1]*s;manifest=root/'manifests/longbench.jsonl'
        write_jsonl(manifest,[dict(sample_id='sample',sample_key='key',target_seq_len=s,token_ids=prompt,prompt_sha256=token_hash(prompt))])
        receipt['stages']['prepare']=dict(returncode=0,accepted=True,artifacts={str(manifest):sha256_file(manifest)})
        for name in ['synthetic','split','backends','llm']:
            methods=[1,16] if name in ['synthetic','split'] else list('ABCD') if name=='llm' else ['custom_unsplit','custom_split','eager_fp16','sdpa_math','sdpa_efficient','flashattention2']
            rows=[]
            for method in methods:
                row={key:'' for key in set(CONTEXT+GROUP)}
                row.update({key:10. for key in set(LLM_METRICS+KERNEL_METRICS)})
                row.update(run_id=name,timestamp=date,git_commit=date,gpu_name='Tesla T4',gpu_uuid='gpu',
                           measurement_mode='cuda_event',dtype='fp16',batch=1,heads_q=8,heads_kv=2,head_dim=256,
                           model_id='model',model_revision='revision',dataset_revision='dataset',tokenizer_revision='tok',
                           input_source='synthetic_test' if name=='synthetic' else 'long32k_e2e' if name=='llm' else 'longbench_qkv',
                           layer_index=11,kernel_version='kernel',extension_sha256='binary',torch_compile=False,
                           sample_id='synthetic' if name=='synthetic' else 'sample',sample_key='key',
                           dataset_subset='pool',prompt_sha256=token_hash(prompt),cohort_rank=0,balanced_cohort=True,skip_reason='',
                           trial=0,status='ok',valid=False,numerical_checks='disabled',measurement_eligible=True,
                           target_seq_len=s,requested_n_split=method if name in ['synthetic','split'] else 16,
                           effective_n_split=method if name in ['synthetic','split'] else 16,
                           variant=method if name=='llm' else '',algorithm=method if name=='backends' else 'custom',
                           backend_actual='custom',reference_tokens_sha256='ref',aliases=str(method),
                           generated_tokens=128,generation_policy='reference',kv_tokens_start=s,kv_tokens_end=s+127,
                           n_split=16,prefill_backend='sdpa',compile_scope='scope',native_position_limit=262144,
                           warmup=2 if name=='llm' else 50,repeats=1 if name=='llm' else 200)
                if method=='flashattention2':row.update(status='unavailable',measurement_eligible=False)
                rows.append(row)
            path=root/'raw'/f'{name}.csv'
            with path.open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            receipt['stages'][name]=dict(returncode=0,accepted=True,artifacts={str(path):sha256_file(path)})
        (root/'run.json').write_text(json.dumps(receipt))
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(sample_ids=['sample'],lengths=[128,65536])))
    before={str(p):p.read_bytes() for root in [old,new] for p in root.rglob('*') if p.is_file()}
    monkeypatch.setattr(merger,'verify_reused_implementation',lambda *args:{'test':'isolated data assembly'})
    monkeypatch.setattr(sys,'argv',['merge','--baseline-run',str(old),'--extension-run',str(new),
                                  '--plan',str(plan),'--outdir',str(out)])
    merger.main()
    assert all(Path(p).read_bytes()==content for p,content in before.items())
    raw=pd.read_csv(out/'raw/llm.csv')
    assert set(raw.timestamp)=={'original','extension'} and len(raw)==8
    assert set(raw.source_run)=={str(old),str(new)}
    summary=pd.read_csv(out/'summary/llm.csv')
    assert set(summary.target_seq_len)=={128,65536} and set(summary.sample_count)=={1}
    assert summary.curve_bundle_id.nunique()==1
    provenance=json.loads((out/'provenance.json').read_text())
    assert provenance['complete'] and provenance['raw_timestamps_preserved'] and provenance['original_inputs_unchanged']
    assert '| 65536 |' in (out/'RESULTS.md').read_text()
    assert len(list((out/'figures/llm').glob('*.png')))==10


@pytest.mark.skipif(not __import__('torch').cuda.is_available(),reason='CUDA required')
def test_llama_scaled_rope_and_dynamic_cache_match_hf_at_64k_positions():
    import torch
    from transformers import LlamaConfig,LlamaForCausalLM
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from flashdecoding.llm import DecodeRunner,prefill
    from flashdecoding.quality import fork_cache
    from flashdecoding.capture import capture_prompt
    from flashdecoding.io import token_hash
    from flashdecoding.ops import call_count
    c=LlamaConfig(vocab_size=128,hidden_size=256,intermediate_size=512,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=131072,
        rope_scaling=dict(rope_type='llama3',factor=32.,low_freq_factor=1.,high_freq_factor=4.,original_max_position_embeddings=8192))
    c._attn_implementation='sdpa'
    m=LlamaForCausalLM(c).eval().half().cuda();ids=torch.arange(12,device='cuda').reshape(1,-1)
    with torch.inference_mode(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        cache,_,_=prefill(m,ids[:,:8]);reference=fork_cache(cache)
        branches={v:fork_cache(cache) for v in 'AB'};runners={v:DecodeRunner(m,v=='B') for v in 'AB'}
        for i in range(3):
            position=torch.tensor([[65536+i]],device='cuda');token=ids[:,8+i:9+i]
            expected=m.model(input_ids=token,past_key_values=reference,position_ids=position,use_cache=True).last_hidden_state
            for v in 'AB':
                before=call_count();hidden,logits=runners[v].step(token,branches[v],position)
                torch.testing.assert_close(hidden,expected,atol=.02,rtol=.02)
                torch.testing.assert_close(logits,m.lm_head(expected),atol=.02,rtol=.02)
                assert call_count()-before==(2 if v=='B' else 0)
        tokens=ids[0].tolist();row=dict(status='ok',sample_id='local llama',token_ids=tokens,target_seq_len=12,
            prefill_tokens=11,decode_tokens=1,decode_token_id=11,prompt_sha256=token_hash(tokens))
        tensors,meta=capture_prompt(m,row,1,'cuda:0')
        assert meta['cache_verified'] and tensors['k'].shape==(1,2,12,64)
