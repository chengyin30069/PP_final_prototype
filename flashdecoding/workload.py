"""Pinned production models and the sole speed workload."""
MODELS = {
    'qwen25': ('Qwen/Qwen2.5-1.5B-Instruct', '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'),
    'qwen35': ('Qwen/Qwen3.5-2B', '15852e8c16360a2fea060d615a32b45270f8a8fc'),
    'llama32': ('meta-llama/Llama-3.2-1B', '4e20de362430cd3b72f300e6b0f18e50e7166e08'),
}
TOKENIZERS = dict(MODELS.values())
LENGTHS = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]


def samples_for_length(length, samples, long_samples=3, samples_64k=1):
    """Use a prefix of the same article cohort at the longest contexts."""
    if length >= 65536:
        return min(samples, samples_64k)
    if length >= 16384:
        return min(samples, long_samples)
    return samples
