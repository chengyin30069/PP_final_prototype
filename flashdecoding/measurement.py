"""Shared raw schema and CUDA Event timing."""
FIELDS = '''run_id,timestamp,git_commit,device_id,gpu_name,gpu_uuid,sm_count,compute_capability,driver_version,cuda_runtime,pytorch_version,torch_compile,compile_graph_breaks,measurement_mode,input_source,dataset_name,dataset_revision,sample_id,sample_key,prompt_sha256,tokenizer_revision,truncation_policy,original_tokens,target_seq_len,observed_kv_tokens,layer_index,model_id,model_revision,algorithm,backend,backend_actual,batch,heads_q,heads_kv,head_dim,dtype,requested_n_split,effective_n_split,chunk_tokens_min,chunk_tokens_max,trial,run_order,warmup,repeats,total_latency_us,stage1_latency_us,stage2_latency_us,scratch_bytes,peak_allocated_bytes,max_abs_error,mean_abs_error,valid,status,skip_reason,nonfinite_count,kernel_version,article_rank,extension_sha256,sm_clock_mhz,memory_clock_mhz,power_draw_w,temperature_c,estimated_peak_bytes'''.split(',')


FIELDS+=['numerical_checks','measurement_eligible']


def time_call(fn, repeats):
    import torch
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repeats):
        fn()
    end.record(); end.synchronize()
    return start.elapsed_time(end)*1000/repeats

