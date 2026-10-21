"""Distinguish a complete experiment with failed gates from execution errors."""
import csv
import json
from collections import Counter
from pathlib import Path


def inspect_rows(path):
    path=Path(path)
    if path.suffix=='.jsonl':
        rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        with path.open() as source:rows=list(csv.DictReader(source))
    numerical=('numerical gate','correctness gate','logits/hidden correctness','trial numerical')
    failed=[r for r in rows if r.get('status')=='failed']
    numerical_failed=[r for r in failed if any(part in r.get('skip_reason','').lower() for part in numerical)]
    return dict(row_count=len(rows),status_counts=dict(Counter(r.get('status','missing') for r in rows)),
                numerical_failed_rows=len(numerical_failed),execution_failed_rows=len(failed)-len(numerical_failed),
                reason_counts=dict(Counter(r.get('skip_reason','') for r in rows if r.get('status')!='ok')))
