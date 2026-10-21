"""Make measured long-context results and their changing cohorts discoverable."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output


def main():
    import pandas as pd
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,help='source run; read only')
    p.add_argument('--analysis-root',help='separate analysis directory, default source run')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args();run=Path(a.run).resolve();root=Path(a.analysis_root).resolve() if a.analysis_root else run
    dest=check_output(root/'RESULTS.md',a.overwrite)
    manifest=run/'manifests/longbench.jsonl'
    requested_lengths={int(json.loads(line)['target_seq_len']) for line in manifest.read_text().splitlines() if line.strip()} if manifest.exists() else set()
    lines=['# Measured results: 128 through 32768 KV tokens','',
        'The overview uses all subsets that have a complete paired cohort at each S, with equal sample counts per available subset. '
        'Subset composition can change with S; counts and identities are explicit below. '
        'The original five-subset strict summaries and per-subset plots remain separate. No missing measurements are filled or synthesized.','']
    for name,title in [('split','Split-KV'),('backends','Kernel methods'),('llm','Model decode / E2E')]:
        path=root/'summary'/f'{name}_available.csv'
        if not path.exists():continue
        frame=pd.read_csv(path,keep_default_na=False)
        lines += [f'## {title}','',f'[CSV](summary/{name}_available.csv) · [All figures](figures/{name}_available/) · '
                  f'[Strict five-subset summary](summary/{name}.csv) · [Per-subset figures](figures/{name}_by_subset/)','',
                  '| S | Successful raw rows | Measured samples | Samples in paired available-subset cohort | Subsets and selected count |',
                  '|---:|---:|---:|---:|---|']
        raw=pd.read_csv(run/'raw'/f'{name}.csv',keep_default_na=False,low_memory=False)
        measured_lengths=set(raw.loc[raw.status=='ok','target_seq_len'].astype(int))
        for length in sorted(requested_lengths|set(raw.target_seq_len.astype(int))):
            ok=raw[(raw.target_seq_len.astype(int)==length)&(raw.status=='ok')]
            points=frame[frame.target_seq_len.astype(int)==length].sort_values('sample_count',ascending=False)
            selected=int(points.iloc[0].sample_count) if len(points) else 0
            counts=points.iloc[0].get('subset_sample_counts','{}') if len(points) else '{}'
            lines.append(f'| {length} | {len(ok)} | {ok.sample_key.nunique()} | {selected} | `{counts}` |')
        absent=sorted(requested_lengths-measured_lengths)
        if absent:lines+=['',f'No successful raw measurements in the source run at S={absent}. Missing or interrupted work is not completed by this CPU rebuild.','']
        pattern='*latency_vs_context.png' if name=='split' else '*latency_vs_context_by_method.png'
        figures=sorted((root/'figures'/f'{name}_available').glob(pattern))
        if figures:lines+=['',f'![{title}]({figures[0].relative_to(root).as_posix()})','']
        if name=='llm':
            reasons=sorted(set(raw.loc[raw.status!='ok','skip_reason'])-{''})
            if reasons:lines+=['Unavailable model cases retain their recorded reasons (including model position limits):','',*['- '+reason for reason in reasons],'']
    lines+=['## Interpretation','',
            'A change in dataset composition across context lengths is not a controlled same-document scaling experiment. '
            'Within each S, all compared splits/methods use the same selected samples. '
            'Use the per-subset curves to compare one subset across lengths and the strict summaries for the original five-subset rule.','']
    dest.write_text('\n'.join(lines));print(dest)


if __name__=='__main__':main()
