"""Decode-attention methods for the LongBench v2 run. Each method: f(q, K, V, ctx) -> (1, Hq, 1, 128)
q (1, Hq, 1, 128) FP16; K, V (1, Hkv, S, 128) FP16 with the new token in row S-1; ctx: dec (approx Decoder prefilled on rows 0..S-2) and seed.
Settings are the ones of the papers / eval configs:
  exact            PyTorch Flash, query heads of one KV head folded into the query length
  ours             approx.py (PCA-64, 2-bit coarse scan, m = max(512, S/64), N = max(16, S/1024), 16 gather parts) = the locked 8B setting
  FFD delta=5 / 7  the authors' paged decode kernel, called as their model code does (ffd_core/modeling/llama.py): full blocks of 128 tokens as
                   2-bit keys + FP8 residual, the newest S mod 128 tokens kept in FP16 (k_current), BS=128, all layers sparse (pattern_layers=None)
  S2ANTA-prop S=128, S2ANTA-flash S=2048   the authors' decode kernels (decode_systematic_scalar)"""
import ast, importlib.util, math, os, sys
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.utils.cpp_extension import load
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); EXT = os.path.join(os.path.dirname(P), 'ext'); sys.path.insert(0, os.path.join(P, 'approx_pkg'))
from approx import Decoder  # noqa: E402
D = 128


def _mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


FFDP = _mod('ffd_paged_kernel', f'{EXT}/ffd/ffd_core/kernels/paged_decode_kernel.py')
_src = open(f'{EXT}/ffd/ffd_core/modeling/quantized_cache.py', encoding='utf-8').read(); _fn = [n for n in ast.parse(_src).body if isinstance(n, ast.FunctionDef) and n.name == 'quantize_symmetric_blocks'][0]
_ns = {'torch': torch, 'SUPPORTED_K_BITS': (2, 4)}; exec(ast.get_source_segment(_src, _fn), _ns); ffd_quant = _ns['quantize_symmetric_blocks']


def _ext(name, d):
    b = os.path.expanduser(f'~/gqa_proto_build_{name}'); os.makedirs(b, exist_ok=True)
    return load(name, [f'{EXT}/santa/{d}/santa_cuda.cpp', f'{EXT}/santa/{d}/santa_cuda_kernel.cu'], extra_cflags=['-O3'], extra_cuda_cflags=['-O3'], build_directory=b, verbose=False)


PROP, FL = _ext('santa_prop_batch_cuda', 'santa_fused_proportional_tile_budgets'), _ext('santa_flash_batch_cuda', 'flash_style_fused_santa_fixed_tile_budgets')


def exact(q, K, V, c):
    Hq, Hkv = q.shape[1], K.shape[1]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION): return F.scaled_dot_product_attention(q.reshape(1, Hkv, Hq // Hkv, D), K, V).reshape(1, Hq, 1, D)


def ours(q, K, V, c):
    d = c['dec']; d.S = K.shape[2]; d.seed = c['seed']; return d.step(q).clone()


def ffd(delta):
    def f(q, K, V, c):
        S, Hq, Hkv = K.shape[2], q.shape[1], K.shape[1]; nq = S // 128 * 128; cur = S - nq
        kf, vf = K.transpose(1, 2).contiguous(), V.transpose(1, 2).contiguous()                  # (1, S, Hkv, D) as in their cache
        kq, sc, res = ffd_quant(kf[:, :nq].contiguous(), 128, 2)
        kn = torch.zeros((1, 128, Hkv, D), dtype=K.dtype, device=K.device); vn = torch.zeros_like(kn); kn[:, :cur] = kf[:, nq:]; vn[:, :cur] = vf[:, nq:]
        o = FFDP.attn_forward_decode_quantized(q=q.transpose(1, 2).contiguous(), k_q=kq.contiguous(), k_scale=sc.float().contiguous(), v=vf, k_new=kn, v_new=vn,
                                               k_residual=res.to(torch.float8_e4m3fn).contiguous(), k_bits=2, scale=1 / math.sqrt(D), BS=128, delta=float(delta),
                                               use_fp8_residual=True, current_len=cur, seq_len=nq)
        return o.reshape(1, Hq, 1, D)
    return f


def santa(fn, s):
    def f(q, K, V, c):
        kf, vf = K[0].transpose(0, 1).contiguous(), V[0].transpose(0, 1).contiguous()           # (S, Hkv, D)
        return fn.decode_systematic_scalar(q[0, :, 0].contiguous(), kf, vf, s, c['seed'])[0].reshape(1, q.shape[1], 1, D)
    return f


METHODS = {'exact': exact, 'ours': ours, 'FFD delta=5': ffd(5), 'FFD delta=7': ffd(7), 'S2ANTA-prop S=128': santa(PROP, 128), 'S2ANTA-flash S=2048': santa(FL, 2048)}
