"""Shared raw schema and CUDA Event timing."""
FIELDS = '''run_id,timestamp,git_commit,device_id,gpu_name,gpu_uuid,sm_count,compute_capability,driver_version,cuda_runtime,pytorch_version,torch_compile,compile_graph_breaks,measurement_mode,input_source,dataset_name,dataset_revision,sample_id,sample_key,prompt_sha256,tokenizer_revision,truncation_policy,original_tokens,target_seq_len,observed_kv_tokens,layer_index,model_id,model_revision,algorithm,backend,backend_actual,batch,heads_q,heads_kv,head_dim,dtype,requested_n_split,effective_n_split,chunk_tokens_min,chunk_tokens_max,trial,run_order,warmup,repeats,total_latency_us,stage1_latency_us,stage2_latency_us,scratch_bytes,peak_allocated_bytes,max_abs_error,mean_abs_error,valid,status,skip_reason,nonfinite_count,kernel_version,article_rank,extension_sha256,sm_clock_mhz,memory_clock_mhz,power_draw_w,temperature_c,estimated_peak_bytes'''.split(',')


FIELDS+=['numerical_checks','measurement_eligible']


MEASUREMENT_MODES = {False: 'cuda_event', True: 'cuda_event_l2flush'}
FLUSH_MIN_BYTES = 256 << 20
_FLUSH_BUFFERS = {}


def _flush_buffer():
    """Per-device buffer several times the L2 size, allocated once outside timing."""
    import torch
    index = torch.cuda.current_device()
    if index not in _FLUSH_BUFFERS:
        l2 = getattr(torch.cuda.get_device_properties(index), 'L2_cache_size', 0) or 0
        _FLUSH_BUFFERS[index] = torch.zeros(max(FLUSH_MIN_BYTES, 4*l2)//4, dtype=torch.float32, device=index)
    return _FLUSH_BUFFERS[index]


def l2_flush_metadata():
    """Allocate the flush buffer now (so memory preflights see it) and describe it."""
    import torch
    buf = _flush_buffer()
    return dict(l2_cache_bytes=getattr(torch.cuda.get_device_properties(buf.device), 'L2_cache_size', None),
                flush_buffer_bytes=buf.numel()*buf.element_size(),
                flush_method='read-only reduction over the buffer before every timed call; '
                             'each call timed by its own CUDA event pair')


def time_call(fn, repeats, flush_l2=False):
    """Mean microseconds per call.

    Default: back-to-back calls between one event pair, so inputs that fit in
    L2 stay cached across repeats. With flush_l2, a read-only pass over a
    buffer >= 4x L2 runs before each call (evicting inputs without leaving
    dirty lines to write back) and only the call itself is timed.
    """
    import torch
    if not flush_l2:
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(repeats):
            fn()
        end.record(); end.synchronize()
        return start.elapsed_time(end)*1000/repeats
    buf = _flush_buffer()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    for start, end in zip(starts, ends):
        buf.amax()
        start.record()
        fn()
        end.record()
    ends[-1].synchronize()
    return sum(s.elapsed_time(e) for s, e in zip(starts, ends))*1000/repeats

