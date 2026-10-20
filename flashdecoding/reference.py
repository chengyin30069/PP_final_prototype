import math
import torch

@torch.no_grad()
def attention_reference(q, k, v):
    """FP32 GQA oracle, explicitly independent of SDPA dispatch."""
    hkv = torch.arange(q.shape[1], device=q.device) // (q.shape[1] // k.shape[1])
    scores = q.float() @ k[:, hkv].float().transpose(-1, -2) / math.sqrt(q.shape[-1])
    return (scores.softmax(dim=-1) @ v[:, hkv].float()).half()


def error_metrics(actual, expected, atol=2e-2, rtol=2e-2):
    diff = (actual.float() - expected.float()).abs()
    nonfinite = int((~torch.isfinite(actual)).sum().item())
    return dict(max_abs_error=diff.max().item(), mean_abs_error=diff.mean().item(),
                nonfinite_count=nonfinite,
                valid=bool(nonfinite == 0 and torch.isfinite(expected).all().item()
                           and torch.allclose(actual, expected, atol=atol, rtol=rtol)))
