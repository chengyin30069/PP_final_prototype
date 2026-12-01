"""summary of the descriptive run: whole-step time, KL, top-1 per method. usage: descr_sum.py <folder>"""
import csv, sys, collections
D = sys.argv[1]
for S in (32768, 65536):
    T, L, E = (list(csv.DictReader(open(f'{D}/descr{S}_{n}.csv'))) for n in ('time', 'logit', 'err'))
    tot = collections.defaultdict(float); nd = collections.defaultdict(set); lo = collections.defaultdict(float); hi = collections.defaultdict(float)
    for r in T: tot[r['method']] += float(r['us_median']); lo[r['method']] += float(r['us_min']); hi[r['method']] += float(r['us_max']); nd[r['method']].add(r['doc'])
    print(f'S={S}')
    for m in tot:
        n = len(nd[m]); k = [float(r['kl']) for r in L if r['method'] == m]; e = [float(r['rel_l2']) for r in E if r['method'] == m]; x = [r for r in L if r['method'] == m]
        print(f'  {m:26s} {tot[m]/n:7.0f} us per step (min {lo[m]/n:.0f}, max {hi[m]/n:.0f})  error {sum(e)/len(e):.1e}  KL {sum(k)/len(k):.2e}  top-1 {sum(int(r["top1_same"]) for r in x)}/{len(x)}  keys {sum(int(r["target_ok"]) for r in x if r["key"])}')
