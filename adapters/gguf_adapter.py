"""
GGUF Adapter
=============
Loads a GGUF model file directly (without llama-cpp-python) using the
`gguf` Python library, extracts embedding and projection tensors, and
runs KV residual measurement as a pure-numpy/torch pipeline.

This is useful when you have a .gguf file and want to:
  1. Measure theoretical compression bounds without a full inference runtime
  2. Inspect the model's embedding geometry (C_E, Lipschitz estimates)
  3. Run the bound calculations from Corollary 2 for your specific model

For actual inference with GGUF, use llamacpp_adapter.py which wraps
llama-cpp-python. This adapter reads GGUF metadata and tensors directly
for analysis purposes.

Supported quantization types in GGUF (as of 2026):
  F32, F16, BF16, Q8_0, Q6_K, Q5_K_M, Q5_K_S, Q4_K_M, Q4_K_S,
  Q4_0, Q3_K_M, Q3_K_S, Q2_K, IQ4_XS, IQ3_XXS (read-only analysis)

Install:
    pip install gguf numpy torch

"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Optional
import numpy as np


class GGUFAdapter:
    """
    Direct GGUF file adapter for sequential KV compression analysis.

    Reads GGUF tensors (embeddings and KV projection weights) without
    running a full inference engine. Computes theoretical compression bounds
    from the paper for the specific model.

    Usage
    -----
        from adapters.gguf_adapter import GGUFAdapter

        adapter = GGUFAdapter("llama-3.1-8b-instruct.Q4_K_M.gguf")
        adapter.load()

        # Print model architecture
        adapter.print_architecture()

        # Compute theoretical bounds for this model
        bounds = adapter.compression_bounds(perplexity=12.0)
        print(bounds)

        # Estimate embedding diameter C_E and Lipschitz constant
        stats = adapter.embedding_geometry_stats(sample_size=1000)
        print(stats)
    """

    def __init__(self, gguf_path: str):
        self.path = Path(gguf_path)
        if not self.path.exists():
            raise FileNotFoundError(f"GGUF file not found: {gguf_path}")
        self._reader = None
        self._metadata = {}
        self._tensors = {}

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self) -> "GGUFAdapter":
        """
        Load GGUF metadata and tensor index (lazy — tensors not read into RAM).
        """
        try:
            from gguf import GGUFReader
        except ImportError:
            raise ImportError(
                "gguf library not installed. Install with: pip install gguf"
            )

        print(f"Loading GGUF: {self.path}")
        self._reader = GGUFReader(str(self.path))

        # Parse metadata fields
        for field in self._reader.fields.values():
            self._metadata[field.name] = self._get_field_value(field)

        # Index tensor names -> GGUFReader tensor objects
        for tensor in self._reader.tensors:
            self._tensors[tensor.name] = tensor

        print(f"  {len(self._tensors)} tensors, {len(self._metadata)} metadata fields")
        return self

    def _get_field_value(self, field):
        """Extract scalar value from a GGUF field."""
        if field.types:
            # Array fields
            return [part.tolist() if hasattr(part, 'tolist') else part
                    for part in field.parts[field.data[0]:]]
        return None

    # ------------------------------------------------------------------
    # Architecture info
    # ------------------------------------------------------------------

    @property
    def num_layers(self) -> int:
        return int(self._metadata.get("llama.block_count", 32))

    @property
    def num_attention_heads(self) -> int:
        return int(self._metadata.get("llama.attention.head_count", 32))

    @property
    def num_kv_heads(self) -> int:
        return int(self._metadata.get("llama.attention.head_count_kv",
                                      self.num_attention_heads))

    @property
    def hidden_size(self) -> int:
        return int(self._metadata.get("llama.embedding_length", 4096))

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def vocab_size(self) -> int:
        return int(self._metadata.get("llama.vocab_size",
                   self._metadata.get("tokenizer.ggml.vocab_size", 32000)))

    def print_architecture(self) -> None:
        """Print model architecture summary."""
        print(f"\nGGUF Model: {self.path.name}")
        print(f"  Layers (L):          {self.num_layers}")
        print(f"  Attention heads:     {self.num_attention_heads}")
        print(f"  KV heads (GQA):      {self.num_kv_heads}")
        print(f"  Hidden size:         {self.hidden_size}")
        print(f"  Head dim:            {self.head_dim}")
        print(f"  Vocab size:          {self.vocab_size}")
        quant = self._metadata.get("general.quantization_version", "unknown")
        print(f"  Quantization:        {quant}")

        # KV cache size per 1K tokens (fp16)
        kv_per_k = (2 * self.num_layers * self.num_kv_heads *
                    self.head_dim * 1000 * 2) / (1024 ** 3)
        print(f"\n  KV cache (fp16) per 1K tokens: {kv_per_k:.3f} GB")
        print(f"  KV cache (fp16) per 128K tokens: {kv_per_k * 128:.1f} GB")

    # ------------------------------------------------------------------
    # Embedding geometry (for Corollary 4 estimates)
    # ------------------------------------------------------------------

    def embedding_geometry_stats(self, sample_size: int = 2000) -> dict:
        """
        Estimate C_E = max_{t,t'} ||E(t) - E(t')||_2 and the average
        embedding norm, using a random sample of token pairs.

        These constants appear in the residual variance bound (Corollary 4):
          sigma_i^2 <= (1/4) * ||F_M||_Lip^2 * C_E^2 * min(1, 4*H_i*ln2)

        Returns dict with geometry estimates.
        """
        embed_tensor = self._get_tensor_numpy("token_embd.weight")
        if embed_tensor is None:
            return {"error": "Embedding tensor not found in GGUF"}

        # Sample random token indices
        vocab = embed_tensor.shape[0]
        sample_size = min(sample_size, vocab)
        rng = np.random.default_rng(42)
        idx = rng.choice(vocab, size=sample_size, replace=False)
        E = embed_tensor[idx].astype(np.float32)

        norms = np.linalg.norm(E, axis=1)
        idx_max = norms.argmax()
        idx_min = norms.argmin()
        c_e_estimate = float(np.linalg.norm(E[idx_max] - E[idx_min]))

        # Pairwise diameter lower bound from a small sample
        n_pairs = min(500, sample_size)
        pair_idx = rng.choice(sample_size, size=(n_pairs, 2), replace=False)
        pairwise_dists = np.linalg.norm(
            E[pair_idx[:, 0]] - E[pair_idx[:, 1]], axis=1
        )
        diameter_lb = float(pairwise_dists.max())

        return {
            "embedding_diameter_estimate_CE": max(c_e_estimate, diameter_lb),
            "mean_embedding_norm": float(norms.mean()),
            "std_embedding_norm": float(norms.std()),
            "sample_size": sample_size,
            "vocab_size": vocab,
        }

    def lipschitz_estimate(self, layer_idx: int = 0) -> dict:
        """
        Estimate the Lipschitz constant of F_M at a given layer using
        the operator norms of K and V projection matrices.

        For GQA models: W_K shape is (num_kv_heads * head_dim, hidden_size).
        Returns operator norm ||W_K||_2 as a Lipschitz lower bound.
        """
        k_name = f"blk.{layer_idx}.attn_k.weight"
        v_name = f"blk.{layer_idx}.attn_v.weight"

        wk = self._get_tensor_numpy(k_name)
        wv = self._get_tensor_numpy(v_name)

        if wk is None or wv is None:
            return {"error": f"KV projection tensors not found for layer {layer_idx}"}

        wk = wk.astype(np.float32)
        wv = wv.astype(np.float32)

        # Spectral norm via power iteration (20 steps)
        def spectral_norm(W, n_iter=20):
            rng = np.random.default_rng(0)
            v = rng.standard_normal(W.shape[1]).astype(np.float32)
            for _ in range(n_iter):
                u = W @ v
                u /= np.linalg.norm(u) + 1e-10
                v = W.T @ u
                v /= np.linalg.norm(v) + 1e-10
            return float((W @ v) @ u)

        sk = spectral_norm(wk)
        sv = spectral_norm(wv)

        return {
            "layer": layer_idx,
            "k_proj_spectral_norm": sk,
            "v_proj_spectral_norm": sv,
            "lipschitz_estimate": (sk + sv) / 2.0,
            "k_proj_shape": list(wk.shape),
            "v_proj_shape": list(wv.shape),
        }

    # ------------------------------------------------------------------
    # Theoretical bounds for this model
    # ------------------------------------------------------------------

    def compression_bounds(
        self,
        perplexity: float = 15.0,
        overhead_factor: float = 1000.0,
    ) -> dict:
        """
        Compute theoretical compression bounds (Corollary 2) for this
        specific model's architecture.

        Parameters
        ----------
        perplexity      : expected model perplexity on target distribution
        overhead_factor : practical overhead above entropy floor

        Returns dict with compression ratio estimates.
        """
        from src.adaptive_quantizer import compression_ratio_vs_turbo

        # Use this model's actual dimensions
        return compression_ratio_vs_turbo(
            perplexity=perplexity,
            num_layers=self.num_layers,
            num_heads=self.num_kv_heads,    # use KV heads for cache size
            head_dim=self.head_dim,
            overhead_factor=overhead_factor,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_tensor_numpy(self, name: str) -> Optional[np.ndarray]:
        """Read a tensor from the GGUF file by name, dequantized to float32."""
        if name not in self._tensors:
            return None
        tensor = self._tensors[name]
        try:
            # GGUFReader tensors expose .data as a numpy array
            # Quantized types are automatically dequantized by the gguf library
            return np.array(tensor.data, dtype=np.float32)
        except Exception as e:
            print(f"  Warning: could not read tensor {name}: {e}")
            return None

    def list_tensors(self) -> list[str]:
        """List all tensor names in the GGUF file."""
        return list(self._tensors.keys())


# ---------------------------------------------------------------------------
# CLI usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    parser = argparse.ArgumentParser(
        description="Analyze a GGUF model file for sequential KV compression bounds."
    )
    parser.add_argument("gguf_path", help="Path to .gguf model file")
    parser.add_argument("--perplexity", type=float, default=15.0)
    parser.add_argument("--layer", type=int, default=0,
                        help="Layer to estimate Lipschitz constant for")
    parser.add_argument("--sample-size", type=int, default=2000)
    args = parser.parse_args()

    adapter = GGUFAdapter(args.gguf_path)
    adapter.load()
    adapter.print_architecture()

    print("\n--- Embedding Geometry ---")
    geom = adapter.embedding_geometry_stats(args.sample_size)
    for k, v in geom.items():
        print(f"  {k}: {v}")

    print(f"\n--- Lipschitz Estimate (layer {args.layer}) ---")
    lip = adapter.lipschitz_estimate(args.layer)
    for k, v in lip.items():
        print(f"  {k}: {v}")

    print(f"\n--- Compression Bounds (perplexity={args.perplexity}) ---")
    bounds = adapter.compression_bounds(args.perplexity)
    print(f"  Sequential entropy bound: {bounds['h_bar_bits']:.2f} bits/token")
    print(f"  vs TurboQuant (theoretical): {bounds['ratio_vs_turbo_theoretical']:,.0f}x")
    print(f"  vs TurboQuant (1000x floor): {bounds['ratio_vs_turbo_practical']:.1f}x")
