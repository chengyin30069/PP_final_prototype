"""Apply the criteria written in real8b.py (before the first run) to its CSVs. usage: judge8b.py <folder>"""
import csv, sys, math, statistics as st, collections
D = sys.argv[1]; R = lambda n: list(csv.DictReader(open(f'{D}/{n}')))
OURS = ('ours 4-bit m=1024', 'ours 4-bit m=4096', 'ours 4-bit m=16384'); THEIRS = ('PyTorch Flash (folded)', 'S2ANTA-prop S=128', 'S2ANTA-flash S=2048', 'FFD delta=5', 'FFD delta=7')
gm = lambda x: math.exp(sum(math.log(v) for v in x) / len(x))
for S in (8192, 16384, 32768, 65536):
    T, E, L = R(f's{S}_time.csv'), R(f's{S}_err.csv'), R(f's{S}_logit.csv'); cell = collections.defaultdict(dict)
    for r in T: cell[r['method']][(r['doc'], r['layer'])] = (float(r['us_median']), float(r['us_min']), float(r['us_max']))
    kl = lambda m: sum(float(r['kl']) for r in L if r['method'] == m) / sum(r['method'] == m for r in L)
    nd = lambda m: sum(int(r['target_ok']) for r in L if r['method'] == m and r['key']); nn = sum(1 for r in L if r['method'] == THEIRS[0] and r['key'])
    t1 = lambda m: (sum(int(r['top1_same']) for r in L if r['method'] == m), sum(r['method'] == m for r in L)); er = lambda m: sum(float(r['rel_l2']) for r in E if r['method'] == m) / sum(r['method'] == m for r in E)
    print(f'\n=== S={S}: {len(cell[THEIRS[0]])} timed cells, {t1(THEIRS[0])[1]} positions, {nn} needles')
    for m in cell:
        x = [v[0] for v in cell[m].values()]; print(f'  {m:24s} mean of cells {sum(x)/len(x):7.1f} us  median {st.median(x):7.1f}  worst {max(x):7.1f} | err {er(m):.1e} | KL {kl(m):.1e} | top-1 {t1(m)[0]}/{t1(m)[1]} | needles {nd(m)}/{nn}')
    for o in OURS:
        if o not in cell: continue
        for t in THEIRS:
            k = sorted(cell[o]); ra = [cell[t][c][0] / cell[o][c][0] for c in k]; sep = sum(cell[o][c][2] < cell[t][c][1] for c in k)
            c1 = gm(ra) >= 1.2 and sep == len(k); c2 = kl(o) <= kl(t); c3 = nd(o) >= nd(t)
            print(f'  {o:20s} vs {t:24s} speed geo-mean {gm(ra):.2f}x (min {min(ra):.2f} max {max(ra):.2f}), ranges apart in {sep}/{len(k)} cells, KL ratio theirs/ours {kl(t)/kl(o):8.1f} -> speed {"PASS" if c1 else "fail"} KL {"PASS" if c2 else "fail"} needles {"PASS" if c3 else "fail"} => {"WIN" if c1 and c2 and c3 else "-"}')
