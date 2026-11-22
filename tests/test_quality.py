from importlib.metadata import version
import json
import math
import pytest
import torch
from transformers.cache_utils import DynamicCache
from flashdecoding.quality import (ppl_windows,mmlu_prompt,encode_choices,score_ppl_window,score_mmlu,
    fork_cache,read_checkpoint,summarize_quality)


@pytest.mark.parametrize('length,context,stride',[(2,8,3),(8,8,3),(19,8,3),(31,8,7),(33,128,32)])
def test_strided_windows_score_every_causal_target_exactly_once(length,context,stride):
    windows=list(ppl_windows(length,context,stride))
    targets=[i for w in windows for i in range(w['target_begin'],w['end'])]
    assert targets==list(range(1,length))
    assert all(w['end']-w['begin']<=context and w['target_begin']>w['begin'] for w in windows)


class MarkovRunner:
    def __init__(self):
        self.table=torch.arange(36,dtype=torch.float32).reshape(6,6).sin();self.positions=[]

    def step(self,token,cache,position):
        self.positions.append(position.item())
        if cache is not None:
            new=torch.zeros(1,1,1,2)
            cache.update(new,new,0)
        return None,self.table[token]


def test_ppl_uses_predictor_not_target_and_sums_token_weighted_nll():
    corpus=torch.tensor([[0,1,2,3,4,5,0,1,2,3,4]])
    runner=MarkovRunner();nll=0;count=0
    for w in ppl_windows(corpus.shape[1],8,3):
        result=score_ppl_window(runner,corpus[:,w['begin']:w['end']],w,None)
        nll+=result['nll_sum'];count+=result['token_count']
    expected=-runner.table.log_softmax(-1)[corpus[0,:-1],corpus[0,1:]].sum().item()
    assert count==corpus.shape[1]-1
    assert nll==pytest.approx(expected,rel=1e-6)


@pytest.mark.skipif(int(version('transformers').split('.')[0]) >= 5,
                    reason='Qwen2 cache integration requires the pinned transformers 4 environment; Qwen3.5 is tested separately')
def test_mmlu_multitoken_likelihood_and_cache_branches():
    runner=MarkovRunner();cache=DynamicCache();new=torch.zeros(1,1,2,2);cache.update(new,new,0)
    ids=torch.tensor([[0,3]]);choices=[[1,5],[2],[4,0],[5]]
    result=score_mmlu(runner,ids,choices,cache)
    scores=runner.table.log_softmax(-1)
    expected=[(scores[3,1]+scores[1,5]).item(),scores[3,2].item(),(scores[3,4]+scores[4,0]).item(),scores[3,5].item()]
    assert result['choice_log_likelihoods']==pytest.approx(expected)
    assert result['predicted_answer']==max(range(4),key=lambda i:expected[i])
    assert result['decode_steps']==3
    assert cache.key_cache[0].shape[2]==3  # only common prompt step, not choices
    copy=fork_cache(cache);copy.key_cache[0]=torch.empty(1,1,0,2)
    assert cache.key_cache[0].shape[2]==3


def test_mmlu_dev_only_prompt_and_continuation_boundary():
    row=dict(subject='high_school_physics',question='Target?',choices=['x','y','z','w'],answer=2)
    dev=[dict(row,question=f'Dev {i}?',answer=i%4) for i in range(5)]
    prompt=mmlu_prompt(row,dev,5)
    assert prompt.endswith('Target?\nA. x\nB. y\nC. z\nD. w\nAnswer:')
    assert 'about high school physics.' in prompt
    assert prompt.count('Dev ')==5 and not prompt.endswith('Answer: C')
    class Tokenizer:
        def encode(self,text,**kwargs):return [ord(c) for c in text]
    context,choices=encode_choices(Tokenizer(),prompt)
    assert choices==[[32,ord(c)] for c in 'ABCD']
    assert context[-1]==ord(':')


def test_checkpoint_recovers_only_torn_final_write(tmp_path):
    path=tmp_path/'items.jsonl';row=dict(item_id='one',variant='A')
    path.write_text(json.dumps(row)+'\n{"item_id":')
    assert read_checkpoint(path)==[row]
    path.write_text(json.dumps(row)+'\nBAD\n')
    with pytest.raises(ValueError,match='Corrupt checkpoint'):read_checkpoint(path)


def test_summary_weights_tokens_and_withholds_incomplete_scores():
    rows=[dict(variant='A',token_count=2,nll_sum=4),dict(variant='A',token_count=1,nll_sum=1)]
    report=summarize_quality(rows,'ppl',['A','B'],2,3)
    assert report['A']['perplexity']==pytest.approx(math.exp(5/3))
    assert report['B']['status']=='incomplete' and report['B']['perplexity'] is None
    questions=[dict(variant='A',subject='one',correct=True),dict(variant='A',subject='two',correct=False),dict(variant='A',subject='two',correct=False)]
    result=summarize_quality(questions,'mmlu',['A'],3)['A']
    assert result['accuracy']==pytest.approx(1/3)
    assert result['subjects']['two']['count']==2


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.skipif(int(version('transformers').split('.')[0]) >= 5,
                    reason='Qwen2 cache integration requires the pinned transformers 4 environment; Qwen3.5 is tested separately')
def test_real_qwen_strided_decode_scoring_matches_official_causal_likelihood():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from flashdecoding.llm import DecodeRunner
    from flashdecoding.quality import prefix_cache
    config=Qwen2Config(vocab_size=32,hidden_size=128,intermediate_size=256,num_hidden_layers=2,
                      num_attention_heads=2,num_key_value_heads=1,use_sliding_window=False)
    config._attn_implementation='sdpa';torch.manual_seed(7)
    model=Qwen2ForCausalLM(config).eval().half().cuda();runner=DecodeRunner(model)
    corpus=torch.arange(19,device='cuda').unsqueeze(0)%32
    with torch.inference_mode(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        for w in ppl_windows(19,8,3):
            ids=corpus[:,w['begin']:w['end']]
            first=w['target_begin']-w['begin']
            measured=score_ppl_window(runner,ids,w,prefix_cache(model,ids,first-1))
            cache=DynamicCache();expected=0
            for i in range(ids.shape[1]-1):
                out=model.model(input_ids=ids[:,i:i+1],past_key_values=cache,use_cache=True)
                logits=model.lm_head(out.last_hidden_state)[:,-1].float()
                if i+1>=first:expected+=torch.nn.functional.cross_entropy(logits,ids[:,i+1]).item()
            assert measured['nll_sum']==pytest.approx(expected,abs=.01)
