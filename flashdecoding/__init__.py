"""FP16 inference-only CUDA Flash-Decoding, with no import-time compilation."""
from .api import flash_decode
__all__ = ['flash_decode']
