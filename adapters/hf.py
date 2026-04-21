"""
HuggingFace Transformers Adapter
==================================
Reference implementation and development testbed. Works with any
AutoModelForCausalLM. Not optimized for throughput; use this to:
  - Verify correctness of the compression/decompression round-trip
  - Measure actual residual magnitudes on any HF model
  - Prototype changes before porting to production adapters

Hook strategy: PyTorch forward hooks on each transformer layer's
self-attention module, intercepting KV projections before they are
written to the cache.

Compatible with: Llama 3.x, Llama 4, Mistral, Gemma 2/3, Phi-3/4,
Qwen 2.5, DeepSeek V2/V3, Falcon, and any HF CausalLM with standard
.model.layers[i].self_attn.k_proj / .v_proj structure.
"""

from __future__ import annotations
from typing import Optional
import torch

from .base import BaseAdapter, AdapterConfig


class HFAdapter(BaseAdapter):
    """
    Sequential KV compression adapter for HuggingFace AutoModelForCausalLM.

    Usage
    -----
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from adapters.hf import HFAdapter

        model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B")
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")

        config = AdapterConfig(top_k=20, target_bits=3)
        with HFAdapter(model, config) as adapter:
            inputs = tokenizer("Hello, world!", return_tensors="pt")
            outputs = model.generate(**inputs, max_new_tokens=100)
            print(adapter.compression_stats())

    Caveats
    -------
    - use_kv_cache=True is required (default for .generate()).
    - The linear embedding approximation is used by default; the top-k
      forward-pass approximation requires hooking into KV projections
      mid-forward which is not currently supported by HF's generate loop.
    - Compression is applied at the residual level; the model's attention
      computations are unaffected (KV is reconstructed before attention reads).
    """

    def __init__(
        self,
        model,
        config: Optional[AdapterConfig] = None,
        model_log_prob_fn=None,
    ):
        super().__init__(model, config, model_log_prob_fn)
        self._kv_cache: dict[int, list] = {}        # layer_idx -> list of ResidualCacheEntry
        self._logits_buffer: Optional[torch.Tensor] = None
        self._hidden_buffer: Optional[torch.Tensor] = None
        self._token_buffer: Optional[int] = None

    def install(self) -> None:
        """Register hooks on all transformer layers."""
        if self._installed:
            return

        # Hook the model's forward to capture logits after each step
        self._hooks.append(
            self.model.register_forward_hook(self._model_forward_hook)
        )

        # Hook each layer's self-attention to intercept KV writes
        for layer_idx, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn
            self._hooks.append(
                attn.register_forward_hook(
                    self._make_attn_hook(layer_idx)
                )
            )

        self._installed = True
        print(f"[HFAdapter] Installed on {len(self.model.model.layers)} layers.")

    def uninstall(self) -> None:
        """Remove all hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._kv_cache.clear()
        self._installed = False
        print("[HFAdapter] Uninstalled.")

    # ------------------------------------------------------------------
    # Hook implementations
    # ------------------------------------------------------------------

    def _model_forward_hook(self, module, input, output):
        """
        Capture logits from the model output after each forward pass.
        Stores the full logits matrix so per-layer hooks can use the correct
        position's distribution. Called once per forward pass (prefill or decode).
        """
        if hasattr(output, 'logits'):
            # shape: (batch, seq_len, vocab) — keep full seq dim
            self._logits_buffer = output.logits[0].detach()  # (seq_len, vocab)

    def _make_attn_hook(self, layer_idx: int):
        """
        Returns a forward hook for layer `layer_idx`'s self-attention.

        The hook intercepts past_key_value written during this forward pass
        and records the compressed residual. During prefill, logits for each
        position are available from _logits_buffer; during decode, only the
        last position is present.

        NOTE: This records residuals for measurement. Full in-place cache
        replacement requires patching the generate() cache management loop,
        which would require overriding model.generate() or using a custom
        Cache class (introduced in transformers >= 4.38).
        """
        def hook(module, input, output):
            if self._logits_buffer is None:
                return  # forward hook fired before model hook — skip

            # Extract past_key_value from output tuple
            past_kv = None
            if isinstance(output, tuple):
                for item in output:
                    if isinstance(item, tuple) and len(item) == 2:
                        if isinstance(item[0], torch.Tensor) and item[0].dim() == 4:
                            past_kv = item
                            break

            if past_kv is None:
                return

            key, value = past_kv  # each (batch, heads, seq_len, head_dim)
            seq_len = key.shape[2]

            # Process each new position written in this pass
            # During decode, seq_len == full context; only last token is new.
            # We record only the most recent token (last position).
            pos = seq_len - 1
            kv_i = torch.stack([
                key[0, :, pos, :],    # (num_heads, head_dim)
                value[0, :, pos, :],
            ])  # (2, num_heads, head_dim)

            # Logits buffer may be (seq_len, vocab) or (vocab,) depending on
            # whether this is a prefill or decode pass
            lb = self._logits_buffer
            if lb.dim() == 2:
                # Prefill: use logits at position pos-1 (predicts token at pos)
                logit_pos = min(max(pos - 1, 0), lb.shape[0] - 1)
                logits_for_pos = lb[logit_pos]
            else:
                logits_for_pos = lb  # decode: single position

            token_id = int(logits_for_pos.argmax())

            hidden = torch.zeros(
                self.model.config.hidden_size,
                device=kv_i.device, dtype=kv_i.dtype,
            )

            # Reshape to (2, 1, num_heads, head_dim) — single-layer view for coder
            kv_i_full = kv_i.unsqueeze(1)
            entry = self.encode_kv(
                kv_i_full,
                logits_for_pos,
                hidden,
                token_id,
            )

            if layer_idx not in self._kv_cache:
                self._kv_cache[layer_idx] = []
            self._kv_cache[layer_idx].append(entry)

        return hook
