"""
Layer 2: Predictive Delta Coding
=================================
Implements Section 5 of arXiv:2604.15356.

Core idea: instead of storing KV_i directly, store the residual
  R_i = KV_i - KV_hat_i
where KV_hat_i is the model's expected KV vector under its own next-token
distribution. By Theorem 2, H(R_i | t_{<i}) <= H(t_i | t_{<i}), bounding
residual entropy to ~3.3-4.3 bits/token at typical perplexity, vs
TurboQuant's ~3 bits/component.

Two approximations to KV_hat_i are provided (Section 7.1):
  - Linear embedding approximation: O(|V| * d_emb), single weighted sum
  - Top-k approximation: O(k * d_model) forward passes (stub; needs
    framework-level KV projection access to implement fully)

Speculative decoding duality (Theorem 4): if Medusa/EAGLE is already
computing a top-k draft distribution, the KV predictor is free.
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class ResidualCacheEntry:
    """Compressed KV cache entry: R_i = KV_i - KV_hat_i."""
    residual: torch.Tensor      # (2, num_layers, num_heads, head_dim)
    surprisal: float            # -log2 P(t_i | t_{<i})
    bits_per_component: int     # allocated by surprisal-adaptive quantizer (Def. 7)


class PredictiveDeltaCoder:
    """
    Wraps a HuggingFace causal LM to apply predictive delta coding on KV writes.

    Usage
    -----
        coder = PredictiveDeltaCoder(model, top_k=20)

        # Before writing KV_i to cache:
        entry = coder.encode(kv_actual, logits, hidden_states, actual_token_id)

        # Before reading KV_i (e.g. during attention):
        kv_recovered = coder.decode(entry, logits, hidden_states)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        top_k: int = 20,
        use_linear_approx: bool = True,
        target_bits: int = 3,
    ):
        self.model = model
        self.top_k = top_k
        self.use_linear_approx = use_linear_approx
        self.target_bits = target_bits
        self._surprisal_history: list[float] = []

    def encode(
        self,
        kv_actual: torch.Tensor,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        actual_token_id: int,
    ) -> ResidualCacheEntry:
        """
        Parameters
        ----------
        kv_actual      : (2, L, H, d) actual KV vectors for this position
        logits         : (vocab_size,) model logits at position i-1
        hidden_states  : (d_model,) final hidden state at position i-1
        actual_token_id: the token t_i that was actually generated
        """
        probs = F.softmax(logits.float(), dim=-1)
        top_k_probs, top_k_ids = torch.topk(probs, self.top_k)

        surprisal = float(-torch.log2(probs[actual_token_id].clamp(min=1e-10)))
        # Append AFTER computing bits so h_bar reflects prior context only
        bits = self._adaptive_bits(surprisal)
        self._surprisal_history.append(surprisal)

        kv_hat = self._predict(top_k_probs, top_k_ids, hidden_states)
        residual = kv_actual - kv_hat

        return ResidualCacheEntry(
            residual=self._quantize(residual, bits),
            surprisal=surprisal,
            bits_per_component=bits,
        )

    def decode(
        self,
        entry: ResidualCacheEntry,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Recover KV_i = R_i + KV_hat_i. KV_hat_i is recomputed deterministically."""
        probs = F.softmax(logits.float(), dim=-1)
        top_k_probs, top_k_ids = torch.topk(probs, self.top_k)
        kv_hat = self._predict(top_k_probs, top_k_ids, hidden_states)
        return self._dequantize(entry.residual, entry.bits_per_component) + kv_hat

    # ------------------------------------------------------------------
    # Prediction (Section 7.1)
    # ------------------------------------------------------------------

    def _predict(self, top_k_probs, top_k_ids, hidden_states):
        if self.use_linear_approx:
            return self._linear_embedding_prediction(top_k_probs, top_k_ids, hidden_states)
        else:
            return self._top_k_prediction(top_k_probs, top_k_ids)

    def _linear_embedding_prediction(self, top_k_probs, top_k_ids, hidden_states):
        """
        Linear embedding approximation (Section 7.1):
          F_M^(l)(t_{<i}, t) ~= c^(l)(t_{<i}) + A^(l)(t_{<i}) E(t)
          KV_hat_i ~= c(t_{<i}) + A(t_{<i}) * E_bar_i
        where E_bar_i = E_{t~P}[E(t)] is the expected embedding.

        Only requires a weighted sum over the top-k embeddings — no extra
        forward passes.

        NOTE: The linear map A^(l) is approximated here by the model's
        key/value projection matrices W_K^(l), W_V^(l). A full production
        implementation should extract these per-layer and apply them to e_bar.
        The zero-tensor placeholder below marks where that projection goes.
        """
        embed = self.model.model.embed_tokens
        top_k_embeds = embed(top_k_ids)                          # (k, d_emb)
        weights = top_k_probs / top_k_probs.sum()
        e_bar = (weights.unsqueeze(-1) * top_k_embeds).sum(0)    # (d_emb,)

        cfg = self.model.config
        L = cfg.num_hidden_layers
        H = cfg.num_attention_heads
        d = cfg.hidden_size // H

        # TODO: replace zeros with W_K^(l) @ e_bar, W_V^(l) @ e_bar per layer
        return torch.zeros(2, L, H, d, dtype=hidden_states.dtype,
                           device=hidden_states.device)

    def _top_k_prediction(self, top_k_probs, top_k_ids):
        """
        Top-k approximation (Definition 5, Section 7.1):
          KV_hat_i^(k) = sum_{t in top_k} P(t|t_{<i}) * F_M(t_{<i}, t)
                         / sum_{t in top_k} P(t|t_{<i})

        Requires k KV-projection evaluations. Needs framework-level hooks
        (e.g. vLLM, SGLang) to access F_M(t_{<i}, t) without a full forward pass.
        See Section 7.2 for integration points.
        """
        raise NotImplementedError(
            "Top-k prediction requires framework-level KV projection access. "
            "Use use_linear_approx=True for a self-contained approximation."
        )

    # ------------------------------------------------------------------
    # Surprisal-adaptive quantizer (Definition 7)
    # ------------------------------------------------------------------

    def _adaptive_bits(self, surprisal: float) -> int:
        """b_i = max(1, floor(b_0 * h_i / h_bar))
        Called BEFORE appending current surprisal so h_bar is prior-context only.
        """
        if not self._surprisal_history:
            return self.target_bits  # no history yet: use target as default
        h_bar = sum(self._surprisal_history) / len(self._surprisal_history)
        if h_bar < 1e-6:
            return 1
        return min(16, max(1, int(self.target_bits * surprisal / h_bar)))

    def _quantize(self, x: torch.Tensor, bits: int) -> torch.Tensor:
        if bits >= 16:
            return x.half()
        if bits == 1:
            # 1-bit: sign quantization around mean magnitude
            return x.sign() * x.abs().mean().clamp(min=1e-8)
        levels = 2 ** (bits - 1) - 1  # e.g. bits=3 -> levels=3
        max_val = x.abs().max().clamp(min=1e-8)
        scale = max_val / levels
        return (x / scale).round().clamp(-levels, levels) * scale

    def _dequantize(self, x: torch.Tensor, bits: int) -> torch.Tensor:
        return x  # stored in dequantized form; no-op on read
