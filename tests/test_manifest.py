import copy
import pytest
from flashdecoding.capture import validate_manifest_row
from flashdecoding.io import token_hash, check_output
from scripts.prepare_longbench import select_bucket


def manifest_row():
    ids = list(range(128))
    return dict(token_ids=ids, status='ok', sample_id='official-test-id',
                target_seq_len=128,prompt_sha256=token_hash(ids),prefill_tokens=127,
                decode_tokens=1,decode_token_id=ids[-1])


def test_manifest_hash_and_length_gate():
    row = manifest_row()
    validate_manifest_row(row)
    for field, value in [('token_ids',[1]*128),('target_seq_len',127),('prefill_tokens',128),
                         ('decode_token_id',1),('sample_id','')]:
        bad = copy.deepcopy(row); bad[field] = value
        with pytest.raises(ValueError):
            validate_manifest_row(bad)


def test_sampling_is_unique_deterministic_and_never_pads():
    candidates = [dict(sample_id=str(i),token_ids=list(range(i+3))) for i in range(10)]
    first = select_bucket(candidates,8,10,42)
    assert first == select_bucket(list(reversed(candidates)),8,10,42)
    assert len(first) == 5
    assert len({r['sample_id'] for r in first}) == 5
    assert all(len(r['token_ids']) >= 8 for r in first)


def test_no_accidental_overwrite(tmp_path):
    p = tmp_path/'existing.csv'; p.write_text('original')
    with pytest.raises(FileExistsError):
        check_output(p)
    assert p.read_text() == 'original'
    assert check_output(p,True) == p


def test_shortage_placeholder_has_a_clear_reason_not_token_ids_keyerror():
    row=dict(status='skipped',skip_reason='insufficient_samples',sample_id=None,target_seq_len=32768)
    with pytest.raises(ValueError,match='insufficient_samples'):
        validate_manifest_row(row)
