import csv
import io
import json
from flashdecoding.progress import Progress,Display,read_state,duration
from flashdecoding.run_status import inspect_rows


def test_progress_side_channel_is_atomic_and_counts_skips(monkeypatch,tmp_path):
    target=tmp_path/'stage.progress.json'
    monkeypatch.setenv('FLASHDECODING_PROGRESS_FILE',str(target))
    clock=[0.]
    monkeypatch.setattr('flashdecoding.progress.time.monotonic',lambda:clock[0])
    p=Progress(2,unit='trials')
    assert read_state(target)['eta_seconds'] is None
    clock[0]=60
    p.advance(detail='S=16384 N=16 trial=1')
    state=read_state(target)
    assert state['completed']==1 and state['eta_seconds']==60
    assert 'S=16384' in state['detail']
    p.advance(detail='skipped: insufficient_samples');p.finish()
    assert read_state(target)['completed']==2 and read_state(target)['eta_seconds']==0
    assert list(tmp_path.iterdir())==[target]


def test_non_tty_progress_has_eta_and_no_terminal_escape_codes():
    stream=io.StringIO();display=Display(stream=stream)
    display.show('[1/25] llm',dict(completed=1,total=2,eta_seconds=61,elapsed_seconds=62,detail='D trial 1/5'),force=True)
    text=stream.getvalue()
    assert '[##########----------]' in text and '50.0%' in text
    assert 'ETA~ 01:01' in text and 'D trial 1/5' in text
    assert '\x1b' not in text and '\r' not in text
    assert duration(3661)=='1:01:01'


def test_missing_or_partial_progress_is_not_a_runner_failure(tmp_path):
    assert read_state(tmp_path/'missing') is None
    path=tmp_path/'bad';path.write_text('{')
    assert read_state(path) is None


def test_numerical_failure_remains_distinct_from_execution_failure(tmp_path):
    path=tmp_path/'raw.csv'
    rows=[dict(status='failed',skip_reason='ValueError: Logits/hidden correctness gate failed'),
          dict(status='failed',skip_reason='RuntimeError: unexpected backend failure'),
          dict(status='skipped',skip_reason='insufficient_samples'),
          dict(status='unavailable',skip_reason='FA2 unsupported')]
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['status','skip_reason']);writer.writeheader();writer.writerows(rows)
    result=inspect_rows(path)
    assert result['numerical_failed_rows']==1 and result['execution_failed_rows']==1
    assert result['status_counts']=={'failed':2,'skipped':1,'unavailable':1}
