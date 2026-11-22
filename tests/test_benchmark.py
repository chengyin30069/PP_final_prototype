"""Exercise the retained speed CLIs with QKV captured from a tiny local model."""
from importlib.metadata import version
import json
import sys
import pandas as pd
import pytest
import torch
from flashdecoding.io import token_hash, sha256_file

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


@pytest.mark.parametrize('kind',['split','backend'])
@pytest.mark.skipif(int(version('transformers').split('.')[0]) >= 5,
                    reason='Qwen2 cache integration requires the pinned transformers 4 environment; Qwen3.5 is tested separately')
def test_real_capture_speed_csv_and_overwrite_contract(tmp_path,monkeypatch,kind):
    from transformers import Qwen2Config,Qwen2ForCausalLM
    from flashdecoding.capture import capture_prompt
    from benchmarks import bench_kernel,bench_backends
    config=Qwen2Config(vocab_size=256,hidden_size=256,intermediate_size=512,num_hidden_layers=2,
                       num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=256,use_sliding_window=False)
    config._attn_implementation='sdpa'
    model=Qwen2ForCausalLM(config).eval().half().cuda()
    ids=list(range(128))
    row=dict(token_ids=ids,status='ok',dataset='LongBench-v2',sample_id='local-development-only',sample_key='local',
             target_seq_len=128,prompt_sha256=token_hash(ids),prefill_tokens=127,decode_tokens=1,decode_token_id=127,
             article_rank=0,model_id='local-model',model_revision='local-revision',tokenizer_revision='local-revision',dataset_revision='local-data')
    tensors,meta=capture_prompt(model,row,1,'cuda:0',numerical_checks=False)
    snapshot=tmp_path/'qkv.pt';torch.save(tensors,snapshot)
    row.update(meta,snapshot_path=str(snapshot),snapshot_sha256=sha256_file(snapshot))
    row.pop('token_ids')
    index=tmp_path/'qkv.jsonl';index.write_text(json.dumps(row)+'\n')
    output=tmp_path/(kind+'.csv')
    args=[kind,'--snapshot-index',str(index),'--seq-lens','128','--warmup','1','--repeats','2','--trials','2',
          '--skip-numerical-checks','--out',str(output)]
    if kind=='split':args+=['--splits','1','4','16']
    else:args+=['--methods','custom_unsplit','custom_split','sdpa_efficient']
    main=bench_kernel.main if kind=='split' else bench_backends.main
    monkeypatch.setattr(sys,'argv',args)
    main()
    rows=pd.read_csv(output)
    assert len(rows)==6 and (rows.status=='ok').all()
    assert rows.measurement_eligible.all() and not rows.valid.any()
    assert (rows.numerical_checks=='disabled').all() and (rows.total_latency_us>0).all()
    assert 'dataset_subset' not in rows
    original=output.read_bytes()
    with pytest.raises(FileExistsError):main()
    assert output.read_bytes()==original
