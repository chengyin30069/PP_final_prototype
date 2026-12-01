"""CRITERIA for the LongBench v2 answer-accuracy run. Written and hashed (frozen.sha256) BEFORE any question of the data set was answered, 2026-11-26.
Data: <folder>/rows.jsonl from lb2_bench.py, Llama-3.1-8B-Instruct, prompts truncated to 32000 tokens, B=1, RTX 5070 Ti. All 503 questions, or the 'half' subset if the
5-question speed test projected more than 4 hours (which one is written in frozen.sha256). The only setting of ours is the locked 8B one (PCA-64 2-bit, m = max(512, S/64)).
Per method: accuracy = share of questions where the chosen letter is the right answer; agreement = share of questions where the chosen letter is the one the exact method chose.
0. SANITY. Exact accuracy must be between 22 % and 36 % (Llama-3.1-8B-Instruct: about 30 % on the official leaderboard without CoT, chance is 25 %), and the exact decode step
   must agree with the exact prefill of the whole prompt on >= 98 % of the questions with mean KL <= 0.001. Otherwise: SETUP BROKEN, nothing is claimed.
1. OURS, "answers not worse than exact": PASS if agreement >= 95 % and accuracy(ours) - accuracy(exact) >= -1.0 point; otherwise FAIL.
2. OURS vs X, for X in FFD delta=5, FFD delta=7, S2ANTA-prop S=128, S2ANTA-flash S=2048 (their papers' settings):
   CLOSER TO EXACT THAN X : agreement(ours) - agreement(X) >= 1.0 point and accuracy(ours) >= accuracy(X) - 1.0 point
   MIXED                  : agreement(ours) - agreement(X) >= 1.0 point but accuracy(ours) < accuracy(X) - 1.0 point
   X CLOSER TO EXACT      : agreement(X) - agreement(ours) >= 1.0 point
   SAME                   : otherwise
Descriptive only: accuracy by length and by difficulty; 95 % paired bootstrap interval of accuracy(method) - accuracy(exact) (10,000 resamples, seed 0); for ours vs X the number of
questions where only ours / only X agrees with exact and the exact two-sided binomial p-value of that split; share of questions whose unrestricted top-1 token is a letter;
the S2ANTA paper's LongBench v2 numbers (Llama 8B, 30K tokens: SDPA 28.4, S2ANTA-prop 28.1, S2ANTA-flash 28.8; other harness and sampling, so not comparable one to one).
usage: python lb2_judge.py <folder> [expected number of questions]"""
import json, math, random, sys
D = sys.argv[1]; R = [json.loads(l) for l in open(f'{D}/rows.jsonl')]; n = len(R)
if len(sys.argv) > 2: assert n == int(sys.argv[2]), f'{n} rows, expected {sys.argv[2]}'
assert len({r['id'] for r in R}) == n
M = ['exact', 'ours', 'FFD delta=5', 'FFD delta=7', 'S2ANTA-prop S=128', 'S2ANTA-flash S=2048']; X = M[2:]
ok = {m: [int(r['methods'][m]['pred'] == r['answer']) for r in R] for m in M}; ag = {m: [int(r['methods'][m]['pred'] == r['methods']['exact']['pred']) for r in R] for m in M}
acc = {m: 100 * sum(ok[m]) / n for m in M}; agr = {m: 100 * sum(ag[m]) / n for m in M}
chk = sum(int(r['methods']['prefill check']['pred'] == r['methods']['exact']['pred']) for r in R) / n; ckl = sum(r['check_kl'] for r in R) / n
print(f'{n} questions, mean S {sum(r["S"] for r in R) / n:.0f} tokens, {sum(r["truncated"] for r in R)} truncated to 32000; plumbing check: exact decode = exact prefill on {100 * chk:.1f} %, mean KL {ckl:.1e}')
sane = 22 <= acc['exact'] <= 36 and chk >= .98 and ckl <= 1e-3
print(f'0. SANITY: exact accuracy {acc["exact"]:.1f} %  ->  {"OK" if sane else "SETUP BROKEN, nothing is claimed"}')
print(f'   {"method":22s} {"accuracy":>9s} {"agreement":>10s}  {"acc - exact, 95 % CI":>24s}  top-1 is a letter')
rnd = random.Random(0); idx = [[rnd.randrange(n) for _ in range(n)] for _ in range(10000)]
for m in M:
    dif = [ok[m][i] - ok['exact'][i] for i in range(n)]; bs = sorted(100 * sum(dif[i] for i in b) / n for b in idx); lt = 100 * sum(r['methods'][m]['top1_is_letter'] for r in R) / n
    print(f'   {m:22s} {acc[m]:8.1f} % {agr[m]:9.1f} %  {acc[m] - acc["exact"]:+6.1f} [{bs[250]:+5.1f}, {bs[9750]:+5.1f}] points  {lt:5.1f} %')
if sane:
    d1 = acc['ours'] - acc['exact']; p1 = agr['ours'] >= 95 and d1 >= -1.0
    print(f'1. OURS answers not worse than exact: agreement {agr["ours"]:.1f} % (>= 95), accuracy difference {d1:+.1f} points (>= -1.0)  ->  {"PASS" if p1 else "FAIL"}')
    print('2. OURS vs X:')
    for x in X:
        da, dc = agr['ours'] - agr[x], acc['ours'] - acc[x]
        v = ('CLOSER TO EXACT THAN X' if dc >= -1.0 else 'MIXED') if da >= 1.0 else 'X CLOSER TO EXACT' if da <= -1.0 else 'SAME'
        a = sum(1 for i in range(n) if ag['ours'][i] and not ag[x][i]); b = sum(1 for i in range(n) if ag[x][i] and not ag['ours'][i]); k, t = min(a, b), a + b
        p = min(1.0, 2 * sum(math.comb(t, j) for j in range(k + 1)) / 2 ** t) if t else 1.0
        print(f'   vs {x:20s} agreement {agr["ours"]:.1f} vs {agr[x]:.1f} ({da:+.1f}), accuracy {acc["ours"]:.1f} vs {acc[x]:.1f} ({dc:+.1f})  ->  {v}   (only ours agrees {a}, only X agrees {b}, p = {p:.3f})')
print('descriptive, accuracy by group (%):')
for key in ('length', 'difficulty'):
    for gv in sorted({r[key] for r in R}):
        ii = [i for i, r in enumerate(R) if r[key] == gv]
        print(f'   {key}={gv:6s} n={len(ii):3d}  ' + '  '.join(f'{m} {100 * sum(ok[m][i] for i in ii) / len(ii):.1f}' for m in M))
print('reference, S2ANTA paper (Llama 8B, LongBench v2, 30K tokens, other harness): SDPA 28.4, S2ANTA-prop 28.1, S2ANTA-flash 28.8')
