"""Criteria for the Qwen2.5-1.5B tokens/s run, written before the approx kernel was ever run on a real Qwen prompt (only random-token prompts were used to pick N and P).
Data: the 3 articles of the team manifest qwen25_longbench.jsonl at 32K and at 64K (the ones behind the team's tokens/s numbers). B=1, RTX 5070 Ti.
Speed, per length: exact = the faster (median over everything) of the exact settings measured (shared-read kernel + preallocated KV + CUDA Graph).
  ratio per article = median tok/s of approx / median tok/s of exact (5 trials each, 128 tokens, interleaved).
  CLEARLY FASTER  : all 3 ratios > 1, in every article the slowest approx trial beats the fastest exact trial, mean ratio >= 1.15
  SLIGHTLY FASTER : all 3 ratios > 1 and mean ratio >= 1.05
  otherwise NOT FASTER
Quality, per length, against the exact model on the exact model's own greedy tokens (teacher forced, 3 x 128 = 384 positions):
  PASS if the next token is the same at >= 93 % of the positions and the mean KL(exact || approx) <= 0.02, otherwise FAIL.
Descriptive only: the same graph with attention skipped (upper bound), how many tokens of free greedy generation stay identical, prefill time, one-time preparation time.
usage: python qwen_judge.py <folder with time_<S>.csv and quality_<S>.csv>"""
import sys, pandas as pd
D = sys.argv[1]
for S in (32768, 65536):
    t = pd.read_csv(f'{D}/time_{S}.csv'); q = pd.read_csv(f'{D}/quality_{S}.csv')
    ex = [m for m in t.method.unique() if m.startswith('exact')]; ap = [m for m in t.method.unique() if m.startswith('approx')][0]
    best = max(ex, key=lambda m: t[t.method == m].tokens_per_second.median())
    g = t.groupby(['article', 'method']).tokens_per_second; med, lo, hi = g.median(), g.min(), g.max()
    arts = sorted(t.article.unique()); ratio = [med[a, ap] / med[a, best] for a in arts]; sep = all(lo[a, ap] > hi[a, best] for a in arts); mr = sum(ratio) / len(ratio)
    v = 'CLEARLY FASTER' if all(r > 1 for r in ratio) and sep and mr >= 1.15 else 'SLIGHTLY FASTER' if all(r > 1 for r in ratio) and mr >= 1.05 else 'NOT FASTER'
    q = q[q.method == ap]; top, n, kl = int(q.top1_same.sum()), len(q), float(q.kl.mean()); qv = 'PASS' if top >= 0.93 * n and kl <= 0.02 else 'FAIL'
    print(f'S={S}: exact reference {best}: ' + ', '.join(f'{med[a, best]:.1f}' for a in arts) + f' tok/s; {ap}: ' + ', '.join(f'{med[a, ap]:.1f}' for a in arts) + ' tok/s')
    print(f'  ratios ' + ', '.join(f'{r:.3f}' for r in ratio) + f', mean {mr:.3f}, every approx trial above every exact trial: {sep}  ->  {v}')
    print(f'  quality: next token same {top}/{n} ({top / n * 100:.1f} %), mean KL {kl:.4f}, max KL {q.kl.max():.3f}  ->  {qv}')
    if 'no attention (upper bound)' in set(t.method): print(f'  (descriptive: attention skipped entirely, the upper bound of any attention kernel: ' + ', '.join(f'{med[a, "no attention (upper bound)"]:.1f}' for a in arts) + ' tok/s)')
    for m in ex:
        if m != best: print(f'  (other exact setting {m}: ' + ', '.join(f'{med[a, m]:.1f}' for a in arts) + ' tok/s)')
