"""Apply the criteria written in confirm2bit.py (before the run) to its CSVs. Written before the run as well. usage: confirm_judge.py <folder>"""
import csv, sys, math, collections
D = sys.argv[1]; R = lambda n: list(csv.DictReader(open(f'{D}/{n}')))
O = 'ours 2-bit m=1024'; REFS = ('PyTorch Flash (folded)', 'FFD delta=5', 'FFD delta=7', O, 'ours 4-bit m=4096')
gm = lambda x: math.exp(sum(math.log(v) for v in x) / len(x))
for S in (32768, 65536):
    try: T, E, L = R(f'new{S}_time.csv'), R(f'new{S}_err.csv'), R(f'new{S}_logit.csv')
    except FileNotFoundError: continue
    tot = {m: collections.defaultdict(lambda: [0., 0., 0.]) for m in REFS}; cells = collections.defaultdict(dict)
    for r in T:
        a = tot[r['method']][r['doc']]; x = [float(r[c]) for c in ('us_median', 'us_min', 'us_max')]; cells[r['method']][(r['doc'], r['layer'])] = x
        for i in range(3): a[i] += x[i]
    docs = sorted(tot[O]); assert len(docs) == 8 and all(len(cells[m]) == 256 for m in REFS), (len(docs), {m: len(cells[m]) for m in REFS})
    kl = {m: [float(r['kl']) for r in L if r['method'] == m] for m in REFS}; mk = {m: sum(v) / len(v) for m, v in kl.items()}; assert all(len(v) == 104 for v in kl.values())
    dk = {m: {d: sum(x) / len(x) for d, x in ((d, [float(r['kl']) for r in L if r['method'] == m and r['doc'] == d]) for d in sorted({r['doc'] for r in L}))} for m in REFS}
    top = {m: sum(int(r['top1_same']) for r in L if r['method'] == m) for m in REFS}; nd = {m: sum(int(r['target_ok']) for r in L if r['method'] == m and r['key']) for m in REFS}; nn = sum(1 for r in L if r['method'] == O and r['key'])
    print(f'\n=== S={S}: 8 text articles x 32 layers timed, 104 positions in {len(dk[O])} documents, {nn} pass keys (the exact model finds {sum(int(r["ref_ok"]) for r in L if r["method"] == O and r["key"])})')
    for m in REFS:
        e = [float(r['rel_l2']) for r in E if r['method'] == m]
        print(f'  {m:24s} {sum(tot[m][d][0] for d in docs) / 8:7.0f} us per step, per article ' + ' '.join(f'{tot[m][d][0]:.0f}' for d in docs) + f' | attention error {sum(e) / len(e):.1e} | KL mean {mk[m]:.1e} max {max(kl[m]):.1e} | top-1 {top[m]}/104 | keys {nd[m]}/{nn}')
    for t in ('FFD delta=5', 'FFD delta=7'):
        ra = [tot[t][d][0] / tot[O][d][0] for d in docs]; wc = [tot[t][d][1] / tot[O][d][2] for d in docs]; low = sum(dk[O][d] < dk[t][d] for d in dk[O]); g = gm(ra)
        c1 = all(x > 1 for x in wc); c2 = mk[O] <= mk[t] and low >= 12; c3 = top[O] >= top[t] and nd[O] >= nd[t]
        v = 'NOT FASTER' if not c1 else 'CLEARLY FASTER' if g >= 1.2 else 'SLIGHTLY FASTER'
        if not (c2 and c3): v += ', but accuracy criterion FAILED: claim nothing'
        print(f'  {O} vs {t}: ratio geo-mean {g:.3f} (articles min {min(ra):.3f} max {max(ra):.3f}); worst case (their fastest rounds / our slowest rounds) min {min(wc):.3f}; faster in {sum(cells[O][c][0] < cells[t][c][0] for c in cells[O])}/256 cells'
              f'\n      KL mean {mk[O]:.2e} vs {mk[t]:.2e} ({mk[t] / mk[O]:.1f}x lower), lower in {low}/16 documents; top-1 {top[O]} vs {top[t]}; keys {nd[O]} vs {nd[t]}'
              f'\n      (1) {"PASS" if c1 else "fail"}  (2) {"PASS" if c2 else "fail"}  (3) {"PASS" if c3 else "fail"}  ratio>=1.2 {"yes" if g >= 1.2 else "no"}  ->  {v}')
