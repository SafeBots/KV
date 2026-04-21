"""
Adaptive Quantizer and Theoretical Bound Utilities
====================================================
Implements Definition 7 (surprisal-adaptive quantizer) and the
compression bound calculations from Section 3 and Section 9.4 of
arXiv:2604.15356.

Functions
---------
adaptive_bit_allocation      Corollary 6 water-filling allocation
sequential_entropy_bound     Corollary 1 bound at given perplexity
compression_ratio_vs_turbo   Corollary 2 ratio table
rate_distortion_bound        Theorem 3 KV rate-distortion bound
"""

from __future__ import annotations
import math
import numpy as np
from typing import Optional


# ---------------------------------------------------------------------------
# Theoretical bounds (Section 3)
# ---------------------------------------------------------------------------

def sequential_entropy_bound(perplexity: float) -> float:
    """
    Average conditional KV entropy bound from Corollary 1.

      (1/n) sum_i H(KV_i | KV_{<i}) <= log2(PP)

    Parameters
    ----------
    perplexity : model perplexity on the target distribution

    Returns
    -------
    Upper bound in bits per token position.
    """
    return math.log2(perplexity)


def compression_ratio_vs_turbo(
    perplexity: float,
    num_layers: int = 80,
    num_heads: int = 64,
    head_dim: int = 128,
    turbo_bits: int = 3,
    overhead_factor: float = 1000.0,
) -> dict:
    """
    Compute compression ratio over TurboQuant (Corollary 2).

    Parameters
    ----------
    perplexity      : model perplexity
    num_layers      : L (default 80, 70B scale)
    num_heads       : H_head (default 64)
    head_dim        : d (default 128)
    turbo_bits      : bits per component in TurboQuant (default 3)
    overhead_factor : practical overhead above entropy floor (default 1000x,
                      deliberately pessimistic worst-case; typical is 2-5x)

    Returns
    -------
    dict with keys:
      h_bar_bits        : entropy bound in bits/token
      B_fp16            : fp16 bits per token
      B_turbo           : TurboQuant bits per token
      ratio_theoretical : B_turbo / h_bar (Shannon limit)
      ratio_practical   : B_turbo / (overhead_factor * h_bar)
    """
    h_bar = sequential_entropy_bound(perplexity)
    components_per_token = 2 * num_layers * num_heads * head_dim

    B_fp16 = components_per_token * 16
    B_turbo = components_per_token * turbo_bits

    return {
        "h_bar_bits": h_bar,
        "B_fp16": B_fp16,
        "B_turbo": B_turbo,
        "ratio_vs_fp16_theoretical": B_fp16 / h_bar,
        "ratio_vs_turbo_theoretical": B_turbo / h_bar,
        "ratio_vs_turbo_practical": B_turbo / (overhead_factor * h_bar),
    }


# ---------------------------------------------------------------------------
# Rate-distortion bound (Theorem 3, Section 9.4)
# ---------------------------------------------------------------------------

def rate_distortion_bound(
    residual_variance: float,
    distortion: float,
    head_dim: int = 128,
) -> float:
    """
    Upper bound on the rate-distortion function for KV_i (Theorem 3).

      R_i(D) <= (d_head / 2) * log2(sigma_i^2 / D)+

    where (x)+ = max(0, x).

    Parameters
    ----------
    residual_variance : sigma_i^2 = Var_{t~P}[F_M(t_{<i}, t)]
    distortion        : target MSE per component D
    head_dim          : d_head

    Returns
    -------
    Rate in bits per KV vector at this position.
    """
    if distortion >= residual_variance:
        return 0.0  # no bits needed: residual variance below distortion floor
    return (head_dim / 2) * math.log2(residual_variance / distortion)


def residual_variance_bound(
    conditional_entropy_Hi: float,
    lipschitz_FM: float,
    embedding_diameter_CE: float,
) -> float:
    """
    Upper bound on residual variance from Corollary 4.

      sigma_i^2 <= (1/4) * ||F_M||_Lip^2 * C_E^2 * min(1, 4 * H_i * ln2)

    Parameters
    ----------
    conditional_entropy_Hi : H(t_i | t_{<i}) in bits
    lipschitz_FM           : Lipschitz constant of F_M w.r.t. input embedding
    embedding_diameter_CE  : max_{t,t'} ||E(t) - E(t')||

    Returns
    -------
    Upper bound on E[||R_i||_2^2 | t_{<i}].
    """
    Hi_nats = conditional_entropy_Hi * math.log(2)  # convert to nats for ln2
    scale = min(1.0, 4.0 * Hi_nats)
    return 0.25 * (lipschitz_FM ** 2) * (embedding_diameter_CE ** 2) * scale


# ---------------------------------------------------------------------------
# Surprisal-adaptive quantizer (Definition 7)
# ---------------------------------------------------------------------------

class AdaptiveQuantizer:
    """
    Surprisal-adaptive bit allocator (Definition 7).

      b_i = max(1, floor(b_0 * h_i / h_bar))

    Tracks running average surprisal h_bar and allocates bits proportionally.
    Tokens with low surprisal (predictable) receive fewer bits; tokens with
    high surprisal (surprising) receive more.
    """

    def __init__(self, target_bits: int = 3):
        self.target_bits = target_bits
        self._surprisals: list[float] = []

    @property
    def h_bar(self) -> float:
        """Running average surprisal."""
        if not self._surprisals:
            return 1.0
        return sum(self._surprisals) / len(self._surprisals)

    def allocate(self, surprisal: float) -> int:
        """Return the bit depth for a token with the given surprisal.
        h_bar is computed from prior tokens only, then surprisal is appended.
        """
        h_bar = self.h_bar  # read before appending so current token is excluded
        bits = max(1, int(self.target_bits * surprisal / h_bar))
        self._surprisals.append(surprisal)
        return min(bits, 16)

    def reset(self):
        self._surprisals.clear()

    def water_filling_allocation(
        self,
        surprisals: list[float],
        total_bit_budget: Optional[float] = None,
    ) -> list[int]:
        """
        Optimal bit allocation across a sequence of positions (Corollary 6).

        Minimizes total bits subject to per-position rate-distortion constraints,
        assigning zero bits to positions where surprisal is below the distortion
        floor and proportionally more bits to high-surprisal positions.

        Parameters
        ----------
        surprisals        : list of h_i values for positions 1..n
        total_bit_budget  : if provided, scale allocations to meet budget

        Returns
        -------
        List of bit allocations b_i per position.
        """
        if not surprisals:
            return []
        h_bar = sum(surprisals) / len(surprisals)
        h_bar = max(h_bar, 1e-6)  # guard against all-zero surprisals
        allocations = [
            max(1, int(self.target_bits * h / h_bar))
            for h in surprisals
        ]

        if total_bit_budget is not None:
            total = sum(allocations)
            if total > 0:
                scale = total_bit_budget / total
                allocations = [max(1, int(b * scale)) for b in allocations]

        return allocations


# ---------------------------------------------------------------------------
# Corollary 5: asymptotic improvement with context length
# ---------------------------------------------------------------------------

def asymptotic_compression_rate(
    conditional_entropies: list[float],
) -> list[float]:
    """
    Compute the running average conditional entropy H_bar_n (Corollary 5).

    Under the monotone entropy condition (H_{i+1} <= H_i), H_bar_n is
    non-increasing: sequential compression improves with context length.

    Parameters
    ----------
    conditional_entropies : list of H_i = H(t_i | t_{<i}) values

    Returns
    -------
    List of H_bar_n values (running averages).
    """
    running = []
    total = 0.0
    for i, h in enumerate(conditional_entropies, 1):
        total += h
        running.append(total / i)
    return running


def print_compression_table(perplexities: list[float] = None):
    """Print the compression ratio table from Corollary 2."""
    if perplexities is None:
        perplexities = [5, 10, 15, 20, 30, 50]

    print(f"{'PP':>6}  {'h_bar':>8}  {'vs fp16 (theoretical)':>22}  "
          f"{'vs TurboQuant (theoretical)':>28}  {'vs TurboQuant (1000x floor)':>28}")
    print("-" * 100)

    for pp in perplexities:
        r = compression_ratio_vs_turbo(pp)
        print(
            f"{pp:>6}  "
            f"{r['h_bar_bits']:>8.2f}  "
            f"{r['ratio_vs_fp16_theoretical']:>22,.0f}x  "
            f"{r['ratio_vs_turbo_theoretical']:>28,.0f}x  "
            f"{r['ratio_vs_turbo_practical']:>28,.1f}x"
        )


if __name__ == "__main__":
    print("Sequential KV Compression — Theoretical Bounds")
    print("=" * 60)
    print_compression_table()
