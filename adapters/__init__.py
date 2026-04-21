"""
Inference engine adapters for sequential KV compression.

Each adapter hooks the engine's KV cache write/read path to apply:
  Layer 1: PLT probabilistic prefix deduplication (prefix_index.py)
  Layer 2: Predictive delta coding (predictive_delta.py)

Available adapters:
  - hf              : HuggingFace transformers (reference / development)
  - vllm            : vLLM (PagedAttention)
  - sglang          : SGLang (RadixAttention)
  - tensorrt        : TensorRT-LLM
  - llamacpp        : llama.cpp (via llama-cpp-python bindings)
  - gguf_adapter    : Direct GGUF file analysis (no runtime required)
  - safetensors     : Direct Safetensors weight analysis (no runtime required)
"""

from .hf import HFAdapter
from .vllm_adapter import VLLMAdapter
from .sglang_adapter import SGLangAdapter
from .tensorrt_adapter import TensorRTAdapter
from .llamacpp_adapter import LlamaCppAdapter
from .gguf_adapter import GGUFAdapter
from .safetensors_adapter import SafetensorsAdapter

__all__ = [
    "HFAdapter",
    "VLLMAdapter",
    "SGLangAdapter",
    "TensorRTAdapter",
    "LlamaCppAdapter",
    "GGUFAdapter",
    "SafetensorsAdapter",
]
