"""
llama.cpp Adapter
==================
Integrates sequential KV compression with llama.cpp via the
llama-cpp-python Python bindings.

llama.cpp architecture relevant to this integration:
  - Written in C/C++ with no external dependencies; runs on CPU and GPU
  - KV cache is a contiguous tensor of shape (n_layers, 2, n_ctx, n_head, head_dim)
    accessible in Python via llama_cpp.Llama._ctx.kv_cache()
  - The eval loop (llama_decode) writes KV for new tokens in-place
  - llama-cpp-python exposes the logits after each eval step via
    Llama.eval_logits or the LogitsProcessor callback interface

Integration strategy:
  llama-cpp-python's LogitsProcessor provides a per-token callback that
  fires after logits are computed but before the token is sampled. At
  this point the KV vectors for the just-processed token have been
  written to the cache. We use this callback to:
    1. Read the just-written KV vectors
    2. Compute KV_hat via linear embedding approximation
    3. Overwrite the cache with the residual R_i = KV_i - KV_hat_i

  On cache read (during the next token's attention), the inverse
  operation adds KV_hat back. This requires patching the eval loop's
  KV read path — currently a stub pending a ctypes-level patch of
  ggml_flash_attn_ext or equivalent.

Tested against: llama-cpp-python >= 0.2.90

Hardware coverage:
  llama.cpp runs on CPU (all platforms), CUDA (NVIDIA), Metal (Apple Silicon),
  ROCm (AMD), and Vulkan. This adapter works on all backends since it
  operates at the Python level via numpy/ctypes rather than GPU kernels.

Local deployment note:
  llama.cpp is the dominant local inference engine (via Ollama, LM Studio,
  Jan, etc.). For edge/local deployments with Llama 3.x / Llama 4 Scout
  on consumer hardware, this is the highest-leverage adapter to implement
  fully, because KV cache memory is the primary constraint on consumer GPUs.
"""

from __future__ import annotations
from typing import Optional, List
import numpy as np

from .base import BaseAdapter, AdapterConfig


class LlamaCppAdapter(BaseAdapter):
    """
    Sequential KV compression adapter for llama-cpp-python.

    Usage
    -----
        from llama_cpp import Llama
        from adapters.llamacpp_adapter import LlamaCppAdapter, AdapterConfig

        llm = Llama(
            model_path="./llama-3.1-8b-instruct.Q4_K_M.gguf",
            n_ctx=32768,
            n_gpu_layers=-1,    # offload all layers to GPU
            verbose=False,
        )

        config = AdapterConfig(top_k=20, target_bits=3)
        adapter = LlamaCppAdapter(llm, config)
        adapter.install()

        output = llm("Hello, world!", max_tokens=100)
        print(adapter.compression_stats())
        adapter.uninstall()

    Notes
    -----
    - llama.cpp's quantized GGUF models (Q4_K_M, Q8_0, etc.) already apply
      per-weight quantization. This adapter adds KV cache compression on top,
      which is orthogonal (weights ≠ KV cache).
    - The adapter installs as a LogitsProcessor, which fires after each token's
      forward pass. Overhead is O(top_k * d_emb) per token.
    - Full KV residual write-back requires ctypes access to ggml KV cache
      memory. The current implementation measures residuals; write-back is
      marked TODO pending safe ctypes buffer access.
    - Compatible with Ollama: Ollama wraps llama.cpp; the Llama object is
      accessible via ollama's model runner for direct use with this adapter.
    """

    def __init__(
        self,
        llama,
        config: Optional[AdapterConfig] = None,
        model_log_prob_fn=None,
    ):
        # llama-cpp-python doesn't expose a torch model; pass a stub
        # The adapter uses numpy for embedding operations
        self.llama = llama
        self.config = config or AdapterConfig()
        self._surprisal_history: list[float] = []
        self._residual_history: list[float] = []
        self._original_logits_processor = None
        self._installed = False
        self._hooks = []

        # We don't call super().__init__() with a torch model since
        # llama.cpp operates outside PyTorch. Compression logic is
        # reimplemented with numpy below.

    def install(self) -> None:
        """Install a LogitsProcessor to measure per-token surprisal."""
        if self._installed:
            return

        try:
            import llama_cpp
        except ImportError:
            raise ImportError(
                "llama-cpp-python is not installed. "
                "Install with: pip install llama-cpp-python"
            )

        adapter = self

        def compression_logits_processor(
            input_ids: List[int],
            logits: List[float],
        ) -> List[float]:
            """
            LogitsProcessor callback: fires after forward pass, before sampling.

            At this point:
              - input_ids contains the token sequence so far
              - logits contains the model's output distribution

            We use this to:
              1. Compute surprisal of the most recent input token
              2. Estimate residual magnitude via embedding approximation
              3. (TODO) Write residual back to KV cache via ctypes

            Returns logits unchanged (pure measurement mode).
            """
            import math

            if len(logits) == 0 or len(input_ids) == 0:
                return logits

            # Compute probability of last token (surprisal)
            last_token = input_ids[-1]
            # logits is a list; convert to softmax probabilities
            log_z = np.log(sum(np.exp(l - max(logits)) for l in logits)) + max(logits)
            prob_last = np.exp(logits[last_token] - log_z)
            surprisal = float(-np.log2(max(prob_last, 1e-10)))
            adapter._surprisal_history.append(surprisal)

            # Estimate residual via embedding approximation
            # llama.cpp exposes token embeddings via llama_token_get_text
            # and the embed matrix is accessible via model internals
            # For now: use surprisal as a proxy for residual magnitude
            # (Corollary 4: E[||R_i||] ~ O(sqrt(H_i * ln2)))
            import math
            h_i = surprisal
            residual_proxy = math.sqrt(max(h_i * math.log(2), 0))
            adapter._residual_history.append(residual_proxy)

            return logits  # unchanged

        # Register as a logits processor
        if hasattr(self.llama, '_logits_processor_list'):
            self._original_logits_processor = self.llama._logits_processor_list
            self.llama._logits_processor_list = (
                (self._original_logits_processor or []) + [compression_logits_processor]
            )
        else:
            # Older llama-cpp-python versions use different attribute names
            print("[LlamaCppAdapter] Warning: could not locate _logits_processor_list. "
                  "Surprisal measurement may not be available.")

        self._installed = True
        print("[LlamaCppAdapter] Installed (measurement mode).")
        print("[LlamaCppAdapter] NOTE: KV residual write-back requires ctypes "
              "buffer access to ggml KV cache. See TODO in _compress_kv_cache().")

    def uninstall(self) -> None:
        if not self._installed:
            return
        if hasattr(self.llama, '_logits_processor_list') and \
                self._original_logits_processor is not None:
            self.llama._logits_processor_list = self._original_logits_processor
        self._installed = False
        print("[LlamaCppAdapter] Uninstalled.")

    def compression_stats(self) -> dict:
        if not self._surprisal_history:
            return {}
        h = self._surprisal_history
        mean_h = sum(h) / len(h)
        return {
            "num_tokens": len(h),
            "mean_surprisal_bits": mean_h,
            "sequential_bound_bits_per_token": mean_h,
            "estimated_perplexity": 2 ** mean_h,
            "mean_residual_proxy": (
                sum(self._residual_history) / len(self._residual_history)
                if self._residual_history else 0.0
            ),
        }

    def _compress_kv_cache(self):
        """
        TODO: Write KV residuals back to llama.cpp's KV cache.

        llama.cpp KV cache is accessible as a contiguous C array via:
          ctx = self.llama._ctx
          kv_ptr = llama_cpp.llama_get_kv_cache(ctx)  # ctypes void*
          # Cast to float16 array of shape (n_layers, 2, n_ctx, n_head, head_dim)

        Steps:
          1. Read KV_i from cache via ctypes pointer arithmetic
          2. Compute KV_hat via linear embedding approximation (numpy)
          3. Write R_i = KV_i - KV_hat to cache in place
          4. On read: add back KV_hat before attention computation

        The read-side requires patching ggml_flash_attn_ext or the
        equivalent ggml operation, which is a C-level change. Until that
        is implemented, this method is a stub.
        """
        pass
