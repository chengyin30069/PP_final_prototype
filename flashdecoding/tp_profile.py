"""Summarize rank-local decode kernels from a PyTorch CUDA trace."""
from torch.autograd import DeviceType


def summarize_cuda_kernels(events):
    stats = {name: {'count': 0, 'total_us': 0.0}
             for name in ('split_kv_attention', 'split_kv_merge', 'nccl', 'other_cuda')}
    for event in events:
        if event.device_type != DeviceType.CUDA:
            continue
        name = event.name.lower()
        if 'nccl' in name:
            group = 'nccl'
        elif any(k in name for k in ('attention_kernel<', 'attention_kernel_d256<', 'attention_runtime_kernel<')):
            group = 'split_kv_attention'
        elif 'merge_kernel<' in name or 'merge_runtime_kernel<' in name:
            group = 'split_kv_merge'
        else:
            group = 'other_cuda'
        stats[group]['count'] += 1
        stats[group]['total_us'] += event.time_range.elapsed_us()
    return stats
