"""Combine A/B/C/D perplexity and MMLU quality reports, independently of speed."""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ppl',required=True)
    p.add_argument('--mmlu',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--outdir',required=True)
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args();reports={task:json.loads(Path(getattr(a,task)).read_text()) for task in ['ppl','mmlu']}
    dest=check_output(a.out,a.overwrite);variants=list('ABCD');rows=[]
    for variant in variants:
        ppl=reports['ppl']['results'][variant];mmlu=reports['mmlu']['results'][variant]
        rows.append(dict(variant=variant,ppl_status=ppl['status'],perplexity=ppl['perplexity'],ppl_tokens=ppl['token_count'],
                         ppl_full_test=reports['ppl']['full_test'],mmlu_status=mmlu['status'],accuracy=mmlu['accuracy'],
                         mmlu_questions=mmlu['completed_items'],mmlu_full_test=reports['mmlu']['full_test']))
    with dest.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for task,metric,title in [('ppl','perplexity','WikiText-2 perplexity'),('mmlu','accuracy','MMLU accuracy')]:
        report=reports[task];fig,ax=plt.subplots(figsize=(7,5))
        values=[report['results'][v][metric] for v in variants]
        bars=ax.bar(variants,[v if v is not None else np.nan for v in values])
        for bar,value in zip(bars,values):
            if value is not None:ax.annotate(f'{value:.4f}',(bar.get_x()+bar.get_width()/2,value),ha='center',va='bottom')
        ax.set_title(title+(' | full test' if report['full_test'] else ' | SUBSET smoke/quick')+(' | INCOMPLETE' if not report['complete'] else ''))
        ax.set_ylabel(metric);ax.grid(axis='y',alpha=.2);fig.tight_layout()
        fig.savefig(check_output(Path(a.outdir)/(task+'.png'),a.overwrite),dpi=150);plt.close(fig)
    report=reports['mmlu'];subjects=sorted({s for r in report['results'].values() for s in r['subjects']})
    if subjects:
        values=np.array([[report['results'][v]['subjects'].get(s,{}).get('accuracy',np.nan) for v in variants] for s in subjects])
        fig,ax=plt.subplots(figsize=(8,max(4,len(subjects)*.24)))
        heat=ax.imshow(values,vmin=0,vmax=1,aspect='auto');ax.set_xticks(range(4),variants);ax.set_yticks(range(len(subjects)),subjects,fontsize=7)
        ax.set_title('MMLU per-subject accuracy'+(' | full test' if report['full_test'] else ' | SUBSET')+(' | INCOMPLETE' if not report['complete'] else ''))
        fig.colorbar(heat,ax=ax);fig.tight_layout();fig.savefig(check_output(Path(a.outdir)/'mmlu_subjects.png',a.overwrite),dpi=150);plt.close(fig)


if __name__=='__main__':main()
