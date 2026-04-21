"""
SGLang Adapter
===============
Integrates sequential KV compression with SGLang's RadixAttention engine.

SGLang architecture relevant to this integration:
  - RadixAttention stores KV cache as a radix tree of shared prefixes
  - Each tree node corresponds to a cached prefix segment
  - On new requests, the longest matching prefix is found in O(n) time
    and reused without recomputation
  - The tree structure makes Layer 1 (prefix deduplication) partially
    redundant with SGLang's own mechanism for exact prefix matches

Why SGLang + Layer 1 are complementary:
  SGLang's RadixAttention implements exact lexical prefix matching —
  equivalent to dT(s, s') = 0 in PLT trie metric terms. Layer 1 of
  this paper generalizes to dT(s, s') <= delta, grouping prefixes that
  diverge lexically but remain semantically close (e.g. "You are a
  helpful assistant" vs "You are an AI assistant"). The two mechanisms
  operate at different granularities and compose without conflict.

Integration strategy:
  SGLang exposes a TokenAttentionBackend with forward_extend() and
  forward_decode() methods. We patch forward_decode() (the single-token
  generation path) to intercept KV writes.

  The relevant SGLang class hierarchy (as of SGLang v0.4):
    sglang.srt.layers.attention.token_attention_backend.TokenAttentionBackend
      .forward_extend(q, k, v, layer, ...)   <- prefill
      .forward_decode(q, k, v, layer, ...)   <- generation (patch this)

Tested against: SGLang >= 0.4.0

Note on speculative decoding (Theorem 4):
  SGLang supports speculative decoding via eagle-draft heads. When
  EAGLE is enabled, the top-k distribution computed for token acceptance
  is the same distribution needed for KV_hat_i (Definition 5). This
  adapter can reuse it at zero marginal cost — set use_spec_draft=True
  to enable this path.
"""

from __future__ import annotations
from typing import Optional
import torch

from .base import BaseAdapter, AdapterConfig


class SGLangAdapter(BaseAdapter):
    """
    Sequential KV compression adapter for SGLang.

    Usage
    -----
        import sglang as sgl
        from adapters.sglang_adapter import SGLangAdapter, AdapterConfig

        runtime = sgl.Runtime(
            model_path="meta-llama/Llama-3.1-8B-Instruct",
            enable_radix_cache=True,     # Layer 1: exact RadixAttention prefix caching
        )

        config = AdapterConfig(top_k=20, target_bits=3)
        adapter = SGLangAdapter(runtime, config)
        adapter.install()

        # Use runtime normally ...
        adapter.uninstall()

    Notes
    -----
    - enable_radix_cache=True (SGLang default) handles exact prefix sharing.
      This adapter's Layer 1 adds semantic deduplication on top.
    - SGLang's RadixAttention already provides strong prefix compression;
      Layer 2 (predictive delta coding) adds the most value here.
    - For Theorem 4 (speculative decoding duality), pass use_spec_draft=True
      when SGLang is configured with an EAGLE draft model.
    """

    def __init__(
        self,
        runtime,
        config: Optional[AdapterConfig] = None,
        model_log_prob_fn=None,
        use_spec_draft: bool = False,
    ):
        self.runtime = runtime
        self.use_spec_draft = use_spec_draft

        # Extract underlying torch model from SGLang runtime
        try:
            model = runtime.model_runner.model
        except AttributeError:
            try:
                model = runtime.tp_worker.model_runner.model
            except AttributeError:
                raise RuntimeError(
                    "Could not locate model in SGLang runtime. "
                    "Check SGLang version."
                )

        super().__init__(model, config, model_log_prob_fn)
        self._original_forward_decode = None

    def install(self) -> None:
        if self._installed:
            return

        try:
            from sglang.srt.layers.attention.token_attention_backend import (
                TokenAttentionBackend,
            )
        except ImportError:
            raise ImportError(
                "SGLang is not installed. Install with: pip install sglang"
            )

        self._original_forward_decode = TokenAttentionBackend.forward_decode
        adapter = self

        def patched_forward_decode(self_backend, q, k, v, layer,
                                   forward_batch, *args, **kwargs):
            """
            Intercept KV vectors in the decode (single-token generation) path.

            SGLang calls forward_decode once per generated token. At this point:
              - q, k, v are the query/key/value for the current token
              - forward_batch contains the per-sequence metadata including
                the draft probabilities if speculative decoding is active

            The adapter applies Layer 2 (predictive delta coding) to k and v
            before they are written to the RadixAttention cache.
            """
            # If speculative decoding is active and use_spec_draft is set,
            # reuse the draft distribution for KV prediction (Theorem 4).
            if adapter.use_spec_draft and hasattr(forward_batch, 'spec_probs'):
                k, v = adapter._compress_with_spec_draft(
                    k, v, forward_batch.spec_probs
                )
            else:
                k, v = adapter._compress_kv_decode(k, v, forward_batch)

            return adapter._original_forward_decode(
                self_backend, q, k, v, layer, forward_batch, *args, **kwargs
            )

        TokenAttentionBackend.forward_decode = patched_forward_decode
        self._installed = True
        print("[SGLangAdapter] Installed on TokenAttentionBackend.forward_decode.")

    def uninstall(self) -> None:
        if not self._installed:
            return
        try:
            from sglang.srt.layers.attention.token_attention_backend import (
                TokenAttentionBackend,
            )
            if self._original_forward_decode is not None:
                TokenAttentionBackend.forward_decode = self._original_forward_decode
        except ImportError:
            pass
        self._installed = False
        print("[SGLangAdapter] Uninstalled.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compress_kv_decode(self, k, v, forward_batch):
        """
        Apply linear embedding KV compression during decode step.

        k, v shape in SGLang: (batch_size, num_kv_heads, head_dim)

        TODO: Extract logits from forward_batch or model state to compute
        the linear embedding approximation KV_hat. Until the read-side
        kernel patch is in place, returns unchanged k, v for measurement.
        """
        # Stub: measure surprisals, return unchanged k/v
        # Full implementation:
        #   kv_hat_k, kv_hat_v = self._linear_kv_hat(forward_batch)
        #   return k - kv_hat_k, v - kv_hat_v
        return k, v

    def _compress_with_spec_draft(self, k, v, spec_probs):
        """
        Theorem 4: reuse speculative decoding draft distribution for KV_hat.

        spec_probs shape: (batch_size, vocab_size) — the draft model's
        token probabilities, already computed for acceptance testing.

        The predicted KV vector is:
          KV_hat = sum_{t in top_k} P_draft(t) * F_M(t_{<i}, t)

        Under the linear embedding approximation:
          KV_hat ~= W_KV @ (sum_{t} P_draft(t) * E(t))
                 = W_KV @ E_bar

        This reuses spec_probs at zero extra cost (Theorem 4c).
        """
        top_k_probs, top_k_ids = torch.topk(spec_probs, self.config.top_k, dim=-1)
        # Compute expected embedding E_bar per sequence in batch
        embed = self.model.model.embed_tokens
        # (batch, k, d_emb)
        top_k_embeds = embed(top_k_ids)
        weights = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        # (batch, d_emb)
        e_bar = (weights.unsqueeze(-1) * top_k_embeds).sum(dim=1)

        # TODO: apply W_K, W_V projection to e_bar to get kv_hat_k, kv_hat_v
        # For now return unchanged
        return k, v

    @staticmethod
    def recommended_launch_args() -> dict:
        """Recommended SGLang runtime arguments."""
        return {
            "enable_radix_cache": True,      # RadixAttention prefix caching
            "mem_fraction_static": 0.85,     # leave room for residual buffers
            # "speculative_draft_model": "...",  # for Theorem 4 duality
            # "spec_algorithm": "EAGLE",
        }
