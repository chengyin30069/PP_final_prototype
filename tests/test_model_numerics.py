import pytest
import torch
from flashdecoding.llm import agreement,token_vector_metrics


def test_large_vocabulary_cosine_uses_precise_reductions():
    # Even self-similarity must not depend on FP32 reduction error over 152K
    # logits. This matters for the 0.9999 cosine gate on the real Qwen model.
    logits=torch.linspace(-4,4,151936).half().reshape(1,1,-1)
    h=torch.ones(1,1,1536,dtype=torch.float16)
    p=torch.zeros(1,1,dtype=torch.long)
    result=agreement((h,logits,p),(h,logits,p))
    assert result['valid']
    assert result['logits_cosine_min']==pytest.approx(1.,abs=1e-12)
    assert result['model_gate_reduction_dtype']=='float64'
    assert result['model_gate_failed_metrics']==''


def test_relative_error_gate_is_unchanged_and_identifies_the_failure():
    h=torch.ones(1,2,16,dtype=torch.float64)
    logits=torch.ones(1,2,32,dtype=torch.float64)
    p=torch.zeros(1,2,dtype=torch.long)
    good=agreement((h,logits*1.004,p),(h,logits,p))
    bad=agreement((h,logits*1.006,p),(h,logits,p))
    assert good['valid'] and not bad['valid']
    assert bad['logits_relative_l2_max']==pytest.approx(.006)
    assert bad['logits_cosine_min']==pytest.approx(1.,abs=1e-12)
    assert bad['model_gate_failed_metrics']=='logits_relative_l2_max'


def test_cosine_gate_and_zero_vector_convention():
    reference=torch.tensor([[[1.,0.],[0.,0.]]])
    actual=torch.tensor([[[1.,.02],[0.,0.]]])
    relative,cosine=token_vector_metrics(actual,reference)
    assert relative[0,0]==pytest.approx(.02)
    assert cosine[0,0]<.9999
    assert relative[0,1]==0 and cosine[0,1]==1
    p=torch.zeros(1,2,dtype=torch.long)
    result=agreement((reference,actual,p),(reference,reference,p),nrmse_tol=.1)
    assert not result['valid']
    assert result['model_gate_failed_metrics']=='logits_cosine_min'


def test_nonfinite_reference_and_shape_mismatch_cannot_pass():
    h=torch.ones(1,1,16);l=torch.ones(1,1,32);p=torch.zeros(1,1,dtype=torch.long)
    expected=l.clone();expected[0,0,0]=float('nan')
    result=agreement((h,l,p),(h,expected,p))
    assert not result['valid'] and 'nonfinite' in result['model_gate_failed_metrics']
    with pytest.raises(ValueError,match='shape mismatch'):
        token_vector_metrics(l,l[:,:,:16])
