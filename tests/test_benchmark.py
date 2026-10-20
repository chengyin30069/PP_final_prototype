"""Exercise the actual benchmark CLI and failure CSV contract on one GPU."""
import os
import subprocess
import sys
from pathlib import Path
import pandas as pd
import pytest
import torch

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
ROOT=Path(__file__).resolve().parents[1]


def run_bench(path, seq_len):
    return subprocess.run([sys.executable,str(ROOT/'benchmarks/bench_kernel.py'),
                           '--device','cuda:0','--preset','synthetic_quick',
                           '--input-source','synthetic_test','--seq-lens',str(seq_len),
                           '--splits','1','2','4','--warmup','2','--repeats','5',
                           '--trials','2','--out',str(path)],capture_output=True,text=True,cwd=ROOT)


def test_cli_writes_real_trials_and_refuses_overwrite(tmp_path):
    path=tmp_path/'smoke.csv'
    result=run_bench(path,129)
    assert result.returncode==0,result.stdout+result.stderr
    rows=pd.read_csv(path)
    assert len(rows)==6 and rows.valid.all() and (rows.status=='ok').all()
    assert (rows.total_latency_us>0).all()
    assert (rows.estimated_peak_bytes>0).all()
    assert (rows[rows.requested_n_split==1].scratch_bytes==0).all()
    original=path.read_bytes()
    again=run_bench(path,129)
    assert again.returncode!=0 and 'pass --overwrite explicitly' in again.stderr
    assert path.read_bytes()==original


def test_preflight_skip_is_a_record_not_a_zero_time(tmp_path):
    path=tmp_path/'memory-skip.csv'
    result=run_bench(path,2**30)
    assert result.returncode!=0
    rows=pd.read_csv(path)
    assert len(rows)==6 and (rows.status=='skipped').all()
    assert not rows.valid.any()
    assert rows.skip_reason.str.contains('conservative_memory_preflight').all()
    assert rows.total_latency_us.isna().all()
