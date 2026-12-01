import csv, sys, statistics as st, collections
D=sys.argv[1]
for S in (8192,16384,32768,65536):
    T=list(csv.DictReader(open(f'{D}/all{S}_time.csv'))); c=collections.defaultdict(dict)
    for r in T: c[r['method']][(r['doc'],int(r['layer']))]=(float(r['us_median']),float(r['us_min']),float(r['us_max']))
    docs=sorted({d for d,_ in c['PyTorch Flash (folded)']}); n=len(c['PyTorch Flash (folded)'])
    print(f'=== S={S}: {n} cells; sum over 32 layers (us), per article')
    tot={m:[sum(v[0] for (d,l),v in x.items() if d==dd) for dd in docs] for m,x in c.items()}
    lo={m:[sum(v[1] for (d,l),v in x.items() if d==dd) for dd in docs] for m,x in c.items()}; hi={m:[sum(v[2] for (d,l),v in x.items() if d==dd) for dd in docs] for m,x in c.items()}
    b=sum(tot['PyTorch Flash (folded)'])/len(docs)
    for m in c:
        v=[x[0] for x in c[m].values()]; a=sum(tot[m])/len(docs)
        print(f'  {m:24s} {a:8.0f} us per step ({b/a:4.2f}x)  per layer mean {a/32:6.1f} median {st.median(v):6.1f} min {min(v):6.1f} max {max(v):6.1f}  articles ' + ' '.join(f'{t:.0f}' for t in tot[m]))
    for o in ('ours 4-bit m=1024','ours 4-bit m=4096','ours 4-bit m=16384'):
        if o not in c: continue
        for t in ('S2ANTA-prop S=128','S2ANTA-flash S=2048','FFD delta=5','FFD delta=7'):
            k=list(c[o]); f=sum(c[o][x][0]<c[t][x][0] for x in k); sep=sum(c[o][x][2]<c[t][x][1] for x in k); slow=sum(c[t][x][2]<c[o][x][1] for x in k)
            print(f'    {o} vs {t:20s}: whole step {sum(tot[t])/sum(tot[o]):.2f}x; worst-case sums (our max vs their min) {min(lo[t][i]/hi[o][i] for i in range(len(docs))):.2f}x; we are faster in {f}/{len(k)} cells (clearly {sep}, clearly slower {slow})')
