"""
Base class for sequential KV compression adapters.

All adapters implement the same interface so callers can swap engines
without changing application code. The compression logic (Layers 1 & 2)
lives in src/; the adapter's job is purely to wire up the engine's KV
cache hooks to call it.

Integration points (Section 7.2 of arXiv:2604.15356):
  Before writing KV_i : compute residual R_i = KV_i - KV_hat_i
  Before reading KV_i : recover KV_i = R_i + KV_hat_i
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import math
import torch

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.predictive_delta import PredictiveDeltaCoder, ResidualCacheEntry
from src.prefix_index import PLTPrefixIndex
from src.adaptive_quantizer import AdaptiveQuantizer


@dataclass
class AdapterConfig:
    """
    Configuration shared across all adapters.

    Parameters
    ----------
    top_k : int
        Top-k tokens for KV prediction approximation (Section 7.1).
        k=20 captures >95% mass at PP=10-20. Increase to 50 for PP>30.
    target_bits : int
        Average bits per component for the surprisal-adaptive quantizer
        (Definition 7). Default 3 matches TurboQuant's operating point.
    use_linear_approx : bool
        Use linear embedding approximation instead of top-k forward passes.
        Faster (no extra forward passes) but less accurate. Recommended True
        until framework-level KV projection hooks are available.
    enable_prefix_dedup : bool
        Enable Layer 1 probabilistic prefix deduplication. Requires a
        model_log_prob_fn to be provided. Disable for single-session use.
    prefix_delta_threshold : float
        Maximum PLT trie distance d_T(s, s*) for prefix cluster membership.
        Lower = more exact matching; higher = more semantic grouping.
    """
    top_k: int = 20
    target_bits: int = 3
    use_linear_approx: bool = True
    enable_prefix_dedup: bool = False
    prefix_delta_threshold: float = 10.0


class BaseAdapter(ABC):
    """
    Abstract base class for inference engine adapters.

    Subclasses must implement:
      _get_kv_write_hook()   - called before KV_i is written to cache
      _get_kv_read_hook()    - called before KV_i is read from cache
      install()              - register hooks with the engine
      uninstall()            - remove hooks and restore original behavior
    """

    def __init__(
        self,
        model,
        config: Optional[AdapterConfig] = None,
        model_log_prob_fn=None,
    ):
        self.model = model
        self.config = config or AdapterConfig()
        self.coder = PredictiveDeltaCoder(
            model=model,
            top_k=self.config.top_k,
            use_linear_approx=self.config.use_linear_approx,
            target_bits=self.config.target_bits,
        )
        self.quantizer = AdaptiveQuantizer(target_bits=self.config.target_bits)

        if self.config.enable_prefix_dedup and model_log_prob_fn is not None:
            self.prefix_index = PLTPrefixIndex(
                model_log_prob_fn=model_log_prob_fn,
                delta_threshold=self.config.prefix_delta_threshold,
            )
        else:
            self.prefix_index = None

        self._hooks = []
        self._installed = False

    # ------------------------------------------------------------------
    # Context manager interface
    # ------------------------------------------------------------------

    def __enter__(self):
        self.install()
        return self

    def __exit__(self, *args):
        self.uninstall()

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def install(self) -> None:
        """Register KV cache hooks with the engine."""
        ...

    @abstractmethod
    def uninstall(self) -> None:
        """Remove hooks and restore original engine behavior."""
        ...

    # ------------------------------------------------------------------
    # Shared encode/decode logic (called by all subclasses)
    # ------------------------------------------------------------------

    def encode_kv(
        self,
        kv_actual: torch.Tensor,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        actual_token_id: int,
    ) -> ResidualCacheEntry:
        """Layer 2: encode KV_i -> residual R_i."""
        return self.coder.encode(kv_actual, logits, hidden_states, actual_token_id)

    def decode_kv(
        self,
        entry: ResidualCacheEntry,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Layer 2: decode residual R_i -> KV_i."""
        return self.coder.decode(entry, logits, hidden_states)

    @property
    def is_installed(self) -> bool:
        return self._installed

    def compression_stats(self) -> dict:
        """Return running compression statistics."""
        history = self.coder._surprisal_history
        if not history:
            return {}
        mean_h = sum(history) / len(history)
        return {
            "num_tokens": len(history),
            "mean_surprisal_bits": mean_h,
            "sequential_bound_bits_per_token": mean_h,
            "estimated_perplexity": 2 ** mean_h,
        }
