import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from .build import ROOT, SOURCES, FLAGS, CUDA_FLAGS, KERNEL_VERSION, EXTENSION_NAME, cuda_arch_list
from .io import sha256_file


def command(args):
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=15)
        return dict(returncode=proc.returncode, stdout=proc.stdout.strip(), stderr=proc.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(error=str(exc))


def environment(device='cuda:0'):
    import torch
    from torch.utils.cpp_extension import get_default_build_root
    env = dict(python=platform.python_version(), platform=platform.platform(),
               pytorch_version=torch.__version__, cuda_runtime=torch.version.cuda,
               cuda_available=torch.cuda.is_available(),
               driver=command(['nvidia-smi']), nvcc=command(['nvcc', '--version']),
               compiler=command(['c++', '--version']), uv=command(['uv', '--version']),
               git_commit=command(['git', 'rev-parse', 'HEAD']).get('stdout', ''),
               git_dirty=bool(command(['git', 'status', '--porcelain']).get('stdout')),
               flags=FLAGS, cuda_flags=CUDA_FLAGS,
               jit_cache_base=os.environ.get('TORCH_EXTENSIONS_DIR', get_default_build_root()),
               extension_name=EXTENSION_NAME,
               compiler_overrides={key:os.environ.get(key) for key in ['CC','CXX','CUDA_HOME','MAX_JOBS']},
               arch=cuda_arch_list(device),
               kernel_version=KERNEL_VERSION,
               extension_sha256=hashlib.sha256(b''.join(p.read_bytes() for p in SOURCES + [ROOT/'csrc/kernels.cuh'])).hexdigest(),
               file_hashes={str(p.relative_to(ROOT)): sha256_file(p) for p in
                            (ROOT/'uv.lock', ROOT/'pyproject.toml') if p.exists()})
    env['gpu_telemetry'] = command(['nvidia-smi', '--query-gpu=index,uuid,name,driver_version,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu', '--format=csv,noheader'])
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(device)
        env.update(device_id=str(device), gpu_name=p.name, gpu_uuid=str(p.uuid),
                   sm_count=p.multi_processor_count, compute_capability=f'{p.major}.{p.minor}',
                   total_memory=p.total_memory)
    return env


def require_supported_gpu(env):
    if not env.get('cuda_available'):
        raise RuntimeError('CUDA unavailable; a CUDA GPU is required')
    capability = tuple(map(int, env['compute_capability'].split('.')))
    if capability < (7, 5):
        raise RuntimeError('Requires compute capability >= 7.5')


def main():
    import argparse
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--build', action='store_true')
    args = parser.parse_args()
    env = environment(args.device)
    print(json.dumps(env, indent=2))
    require_supported_gpu(env)
    torch.cuda.set_device(args.device)
    if env['nvcc'].get('returncode') != 0:
        raise SystemExit('nvcc unavailable')
    if args.build:
        from . import flash_decode
        q = torch.zeros(1, 12, 1, 128, device=args.device, dtype=torch.float16)
        k = torch.zeros(1, 2, 3, 128, device=args.device, dtype=torch.float16)
        assert torch.equal(flash_decode(q, k, k, 2), q)
        torch.cuda.synchronize()
        print('CUDA extension build/import/launch smoke passed')

if __name__ == '__main__':
    main()
