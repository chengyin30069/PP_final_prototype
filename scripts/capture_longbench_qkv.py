import argparse
import gc
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output, read_jsonl, sha256_file
from flashdecoding.progress import Progress


def main():
    import torch
    from flashdecoding.models import load_model,full_attention_layers,head_dim
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM
    from flashdecoding.capture import capture_prompt, resolve_layer
    from flashdecoding.env_check import environment, TARGET_GPU
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--layer', default='middle')
    p.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--model-revision', default='main')
    p.add_argument('--out-index', required=True)
    p.add_argument('--snapshot-dir', default='data/snapshots')
    p.add_argument('--limit', type=int)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--skip-numerical-checks',action='store_true')
    p.add_argument('--allow-position-extension',action='store_true')
    a = p.parse_args()
    dest = check_output(a.out_index, a.overwrite)
    env_path = check_output(dest.with_suffix('.env.json'), a.overwrite)
    env = environment(a.device)
    if env.get('gpu_name') != TARGET_GPU:
        raise RuntimeError(f'Capture requires one {TARGET_GPU}')
    rows = read_jsonl(a.manifest)
    if a.limit:
        rows = rows[:a.limit]
    progress=Progress(len(rows),unit='samples',label='capture')
    progress.set(detail='resolving/loading model')
    sha = HfApi().repo_info(a.model, revision=a.model_revision).sha
    env.update(model_id=a.model, model_revision=sha, manifest_sha256=sha256_file(a.manifest))
    env_path.write_text(json.dumps(env, indent=2))
    # Load failure is represented for every requested case rather than hiding them.
    model, load_error = None, None
    try:
        model = load_model(a.model,sha,a.device)
        layer = resolve_layer(model.config, a.layer)
    except Exception as exc:
        load_error = f'{type(exc).__name__}: {exc}'
    failures = 0
    with dest.open('w') as out:
        for row in rows:
            progress.set(detail=f'S={row["target_seq_len"]} sample={row.get("sample_id")}')
            meta = {k:v for k,v in row.items() if k != 'token_ids'}
            meta.update(model_id=a.model, model_revision=sha, manifest_sha256=sha256_file(a.manifest),
                        manifest_path=str(Path(a.manifest).resolve()))
            if row['status'] != 'ok':
                out.write(json.dumps(meta)+'\n'); out.flush()
                progress.advance(detail=meta.get('skip_reason','skipped'))
                continue
            try:
                if load_error:
                    raise RuntimeError(load_error)
                if a.model != row['tokenizer_id']:
                    raise ValueError('Capture model must match manifest tokenizer model')
                snapshot_path = Path(a.snapshot_dir) / f'{row["sample_key"]}_{row["target_seq_len"]}_layer{layer}_{sha[:12]}.pt'
                check_output(snapshot_path, a.overwrite)
                tensors, capture_meta = capture_prompt(model, row, layer, a.device,numerical_checks=not a.skip_numerical_checks,allow_position_extension=a.allow_position_extension)
                torch.save(tensors, snapshot_path)
                meta.update(capture_meta, snapshot_path=str(snapshot_path.resolve()),
                            snapshot_sha256=sha256_file(snapshot_path), status='ok')
                print(f'captured {row["sample_id"]} S={row["target_seq_len"]}', flush=True)
            except Exception as exc:
                failures += 1
                meta.update(status='skipped' if isinstance(exc, (torch.cuda.OutOfMemoryError, MemoryError)) else 'failed',
                            skip_reason=f'{type(exc).__name__}: {exc}')
                print(meta['skip_reason'], flush=True)
            finally:
                gc.collect(); torch.cuda.empty_cache()
            out.write(json.dumps(meta)+'\n'); out.flush()
            progress.advance(detail=f'S={row["target_seq_len"]} {meta["status"]}')
    progress.finish()
    print(f'index={dest}, failures={failures}')
    if failures:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
