"""paired comparison of mean KL per document (16 documents) between ours and S2ANTA / FFD, bootstrap over documents. usage: descr_stats.py <folder>"""
import csv, sys, random, math
D = sys.argv[1]
for S in (32768, 65536):
    L = list(csv.DictReader(open(f'{D}/descr{S}_logit.csv'))); docs = sorted({r['doc'] for r in L}); rnd = random.Random(0)
    kl = {}
    for m in dict.fromkeys(r['method'] for r in L):
        kl[m] = {d: (lambda v: sum(v) / len(v))([float(r['kl']) for r in L if r['method'] == m and r['doc'] == d]) for d in docs}
    print(f'S={S}: {len(docs)} documents')
    o = 'ours PCA64 2-bit'
    for t in ('S2ANTA-prop S=128', 'S2ANTA-flash S=2048', 'FFD delta=5', 'FFD delta=7'):
        low = sum(kl[o][d] < kl[t][d] for d in docs); r = math.exp(sum(math.log(kl[t][d] / kl[o][d]) for d in docs) / len(docs))
        bs = []
        for _ in range(5000):
            s = [rnd.choice(docs) for _ in docs]; bs.append(math.exp(sum(math.log(kl[t][d] / kl[o][d]) for d in s) / len(s)))
        bs.sort(); mean = sum(kl[t].values()) / sum(kl[o].values())
        print(f'  {o} vs {t}: lower in {low}/16 documents; geo-mean ratio per document {r:.2f} [95% bootstrap {bs[125]:.2f}-{bs[4874]:.2f}]; ratio of means {mean:.2f}')
