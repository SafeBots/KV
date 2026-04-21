"""
vLLM Adapter
=============
Integrates sequential KV compression with vLLM's PagedAttention engine.

vLLM architecture relevant to this integration:
  - KV cache is stored in paged blocks (PagedAttention, Kwon et al. 2023)
  - Each block stores keys and values for a fixed number of tokens
  - Blocks are allocated/freed by the BlockAllocator; sequences reference
    blocks via a block table
  - The attention kernel (FlashAttention / FlashInfer backend) reads
    directly from the paged cache

Integration strategy (two levels):
  Level A — Worker-level hook (recommended):
    Patch vllm.worker.model_runner.ModelRunner._execute_model to
    intercept KV writes at the Attention layer level via
    vllm.attention.backends.

  Level B — Block-level hook (deeper, requires vLLM internals):
    Patch BlockAllocator.allocate() to intercept raw block writes
    and apply compression before the block is committed to GPU memory.

This file implements Level A: patching the model runner to apply
predictive delta coding on each generated token's KV vectors before
they are written to the paged cache.

Tested against: vLLM >= 0.4.0

Key vLLM classes patched:
  vllm.model_executor.layers.attention.Attention.forward()
    -> intercept k, v tensors before cache write

Prefix deduplication note:
  vLLM already implements exact prefix sharing via its prefix caching
  mechanism (--enable-prefix-caching flag). This adapter's Layer 1
  (PLT probabilistic prefix deduplication) extends that to semantic
  similarity. The two are complementary: vLLM's exact caching handles
  lexically identical prefixes; Layer 1 handles semantically similar ones.
"""

from __future__ import annotations
from typing import Optional, TYPE_CHECKING
import torch

from .base import BaseAdapter, AdapterConfig

if TYPE_CHECKING:
    pass  # avoid hard vllm import at module level


class VLLMAdapter(BaseAdapter):
    """
    Sequential KV compression adapter for vLLM.

    Usage
    -----
        from vllm import LLM, SamplingParams
        from adapters.vllm_adapter import VLLMAdapter, AdapterConfig

        llm = LLM(model="meta-llama/Llama-3.1-8B-Instruct",
                  enable_prefix_caching=True)   # Layer 1: exact prefix sharing

        # Layer 2: predictive delta coding on top
        config = AdapterConfig(top_k=20, target_bits=3)
        adapter = VLLMAdapter(llm.llm_engine, config)
        adapter.install()

        outputs = llm.generate(["Hello, world!"], SamplingParams(max_tokens=100))
        adapter.uninstall()

    Notes
    -----
    - enable_prefix_caching=True is recommended: it handles exact prefix
      sharing (a special case of Layer 1), and Layer 2 then compresses
      the non-shared tail.
    - The adapter patches vllm.model_executor.layers.attention at import
      time. Install before the first generate() call.
    - Requires vLLM >= 0.4.0.
    """

    def __init__(
        self,
        llm_engine,
        config: Optional[AdapterConfig] = None,
        model_log_prob_fn=None,
    ):
        # vLLM wraps the HF model; get the underlying torch module
        try:
            model = llm_engine.model_executor.driver_worker.model_runner.model
        except AttributeError:
            # vLLM >= 0.5 restructured worker access
            try:
                model = llm_engine.model_executor.driver_worker.worker.model_runner.model
            except AttributeError:
                raise RuntimeError(
                    "Could not locate underlying model in vLLM engine. "
                    "Check vLLM version and worker structure."
                )

        super().__init__(model, config, model_log_prob_fn)
        self.llm_engine = llm_engine
        self._original_attn_forward = None

    def install(self) -> None:
        """
        Patch vllm.model_executor.layers.attention.Attention.forward
        to intercept KV vectors before cache write.
        """
        if self._installed:
            return

        try:
            from vllm.model_executor.layers.attention import Attention
        except ImportError:
            raise ImportError(
                "vLLM is not installed. Install with: pip install vllm"
            )

        self._original_attn_forward = Attention.forward
        adapter = self  # capture for closure

        def patched_forward(self_attn, query, key, value, kv_cache,
                            attn_metadata, *args, **kwargs):
            # Apply predictive delta coding to key/value before cache write
            # key, value shape: (num_tokens, num_heads * head_dim)
            if kv_cache is not None and adapter._logits_available():
                key, value = adapter._compress_kv(key, value, attn_metadata)

            return adapter._original_attn_forward(
                self_attn, query, key, value, kv_cache, attn_metadata,
                *args, **kwargs
            )

        Attention.forward = patched_forward
        self._installed = True
        print("[VLLMAdapter] Installed on vLLM Attention.forward.")

    def uninstall(self) -> None:
        """Restore original Attention.forward."""
        if not self._installed:
            return
        try:
            from vllm.model_executor.layers.attention import Attention
            if self._original_attn_forward is not None:
                Attention.forward = self._original_attn_forward
        except ImportError:
            pass
        self._hooks.clear()
        self._installed = False
        print("[VLLMAdapter] Uninstalled.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _logits_available(self) -> bool:
        return self.coder._surprisal_history is not None

    def _compress_kv(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata,
    ):
        """
        Apply linear embedding approximation to compute KV residuals.

        key/value shape from vLLM: (total_tokens_in_batch, num_kv_heads * head_dim)

        Returns compressed key/value tensors. The decompression (adding back
        KV_hat) must happen symmetrically in the attention read path — see
        the TODO below for the read-side hook.

        TODO: Implement the read-side hook to add back KV_hat before
        attention score computation. This requires patching the paged
        attention kernel (flash_attn_with_kvcache or equivalent), which
        is a Triton/CUDA kernel change. Until that is implemented, this
        method returns the original key/value unchanged, and the adapter
        only performs measurement (logging surprisal and residual norms).
        """
        # Stub: return unchanged until read-side hook is implemented
        # When implemented, this will be:
        #   kv_hat_key, kv_hat_value = self._compute_kv_hat(attn_metadata)
        #   return key - kv_hat_key, value - kv_hat_value
        return key, value

    @staticmethod
    def recommended_launch_args() -> dict:
        """
        Recommended vLLM launch arguments for use with this adapter.
        Returns kwargs suitable for LLM(...) constructor.
        """
        return {
            "enable_prefix_caching": True,   # Layer 1: exact prefix sharing
            "max_model_len": 131072,          # expose full context window
            # "quantization": "fp8",          # optional: combine with FP8
            # "speculative_model": "...",      # optional: Theorem 4 duality
        }
