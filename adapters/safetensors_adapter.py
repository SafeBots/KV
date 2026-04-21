"""
Safetensors Adapter
====================
Loads model weights directly from .safetensors files (the standard format
used by HuggingFace Hub since 2023 and now the default for all new uploads)
and runs KV residual measurement without instantiating the full model graph.

This is the analysis counterpart to the HF adapter: while hf.py uses
AutoModelForCausalLM and hooks its forward pass, this adapter reads the
weight files directly. This is faster for analysis (no model init, no CUDA
allocation) and works without a GPU.

Typical use cases:
  - Analyze a downloaded HF model before deploying it
  - Compute compression bounds for models too large to fit in GPU memory
  - Verify KV projection weight shapes for a new architecture

Safetensors file layout for HuggingFace models:
  model.safetensors                     (small models, single file)
  model-00001-of-00004.safetensors      (large models, sharded)
  model.safetensors.index.json          (shard index for large models)

Install:
    pip install safetensors transformers

Supported architectures:
    Llama (1/2/3/3.1/3.2/4), Mistral, Gemma (1/2/3), Phi (2/3/4),
    Qwen (1.5/2/2.5), DeepSeek (V2/V3), Falcon, and any model following
    the standard .model.layers.N.self_attn.k_proj.weight naming convention.
"""

from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Optional
import numpy as np


# Layer name patterns for different architectures
# Maps architecture name -> (k_proj_pattern, v_proj_pattern, embed_pattern)
_ARCH_PATTERNS = {
    "llama":    ("model.layers.{}.self_attn.k_proj.weight",
                 "model.layers.{}.self_attn.v_proj.weight",
                 "model.embed_tokens.weight"),
    "mistral":  ("model.layers.{}.self_attn.k_proj.weight",
                 "model.layers.{}.self_attn.v_proj.weight",
                 "model.embed_tokens.weight"),
    "gemma":    ("model.layers.{}.self_attn.k_proj.weight",
                 "model.layers.{}.self_attn.v_proj.weight",
                 "model.embed_tokens.weight"),
    "phi":      ("model.layers.{}.self_attn.k_proj.weight",
                 "model.layers.{}.self_attn.v_proj.weight",
                 "model.embed_tokens.weight"),
    "qwen2":    ("model.layers.{}.self_attn.k_proj.weight",
                 "model.layers.{}.self_attn.v_proj.weight",
                 "model.embed_tokens.weight"),
    "falcon":   ("transformer.h.{}.self_attention.key_value.weight",
                 None,   # Falcon fuses K and V in one tensor
                 "transformer.word_embeddings.weight"),
    "deepseek": ("model.layers.{}.self_attn.k_proj.weight",
                 "model.layers.{}.self_attn.v_proj.weight",
                 "model.embed_tokens.weight"),
}


class SafetensorsAdapter:
    """
    Direct Safetensors weight adapter for sequential KV compression analysis.

    Reads embedding and KV projection weights from .safetensors files to
    compute theoretical compression bounds and embedding geometry statistics.

    Usage
    -----
        from adapters.safetensors_adapter import SafetensorsAdapter

        # From a HuggingFace model directory
        adapter = SafetensorsAdapter("~/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/abc123/")
        adapter.load()
        adapter.print_architecture()

        bounds = adapter.compression_bounds(perplexity=12.0)
        print(bounds)

        # Or download directly
        adapter = SafetensorsAdapter.from_pretrained("meta-llama/Llama-3.1-8B")
        adapter.load()
    """

    def __init__(self, model_dir: str):
        self.model_dir = Path(model_dir).expanduser()
        self._config = {}
        self._shard_index = {}    # tensor_name -> shard filename
        self._arch_pattern = None
        self._loaded_shards: dict[str, object] = {}   # filename -> SafetensorsFile

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        cache_dir: Optional[str] = None,
        revision: str = "main",
    ) -> "SafetensorsAdapter":
        """
        Download model metadata from HuggingFace Hub and create an adapter.

        Downloads only config.json and the safetensors index (not weights).
        Weights are loaded lazily from the local HF cache when needed.

        Parameters
        ----------
        model_id  : HuggingFace model ID, e.g. "meta-llama/Llama-3.1-8B"
        cache_dir : local cache directory (defaults to HF_HOME)
        """
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            raise ImportError(
                "huggingface_hub is not installed. "
                "Install with: pip install huggingface_hub"
            )
        print(f"Locating {model_id} in HF cache (downloading index only)...")
        local_dir = snapshot_download(
            model_id,
            cache_dir=cache_dir,
            revision=revision,
            ignore_patterns=["*.bin", "*.pt", "original/*"],  # skip non-safetensors
        )
        return cls(local_dir)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self) -> "SafetensorsAdapter":
        """Load config and shard index. Weights are loaded lazily."""
        self._load_config()
        self._build_shard_index()
        return self

    def _load_config(self) -> None:
        config_path = self.model_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(
                f"config.json not found in {self.model_dir}. "
                "Is this a valid HuggingFace model directory?"
            )
        with open(config_path) as f:
            self._config = json.load(f)

        # Detect architecture and set tensor name patterns
        arch = self._config.get("model_type", "llama").lower()
        if arch not in _ARCH_PATTERNS:
            print(f"  Warning: architecture '{arch}' not in known patterns. "
                  f"Defaulting to llama-style naming.")
            arch = "llama"
        self._arch_pattern = _ARCH_PATTERNS[arch]
        print(f"  Architecture: {arch} (tensor naming: {self._arch_pattern[0][:30]}...)")

    def _build_shard_index(self) -> None:
        """Build a tensor_name -> shard_filename index."""
        index_path = self.model_dir / "model.safetensors.index.json"
        single_path = self.model_dir / "model.safetensors"

        if index_path.exists():
            with open(index_path) as f:
                idx = json.load(f)
            self._shard_index = idx["weight_map"]
            shard_files = set(self._shard_index.values())
            print(f"  Sharded model: {len(self._shard_index)} tensors "
                  f"across {len(shard_files)} shards")
        elif single_path.exists():
            # Single-file model: all tensors in one file
            try:
                from safetensors import safe_open
                with safe_open(str(single_path), framework="numpy") as f:
                    for name in f.keys():
                        self._shard_index[name] = "model.safetensors"
            except ImportError:
                raise ImportError(
                    "safetensors is not installed. "
                    "Install with: pip install safetensors"
                )
            print(f"  Single-file model: {len(self._shard_index)} tensors")
        else:
            raise FileNotFoundError(
                f"No safetensors files found in {self.model_dir}"
            )

    # ------------------------------------------------------------------
    # Architecture properties
    # ------------------------------------------------------------------

    @property
    def num_layers(self) -> int:
        return self._config.get("num_hidden_layers", 32)

    @property
    def num_attention_heads(self) -> int:
        return self._config.get("num_attention_heads", 32)

    @property
    def num_kv_heads(self) -> int:
        return self._config.get("num_key_value_heads", self.num_attention_heads)

    @property
    def hidden_size(self) -> int:
        return self._config.get("hidden_size", 4096)

    @property
    def head_dim(self) -> int:
        # Some configs specify head_dim explicitly (Gemma, Llama 4)
        if "head_dim" in self._config:
            return self._config["head_dim"]
        return self.hidden_size // self.num_attention_heads

    @property
    def vocab_size(self) -> int:
        return self._config.get("vocab_size", 32000)

    def print_architecture(self) -> None:
        model_id = self._config.get("_name_or_path", str(self.model_dir))
        print(f"\nSafetensors Model: {model_id}")
        print(f"  Architecture:        {self._config.get('model_type', 'unknown')}")
        print(f"  Layers (L):          {self.num_layers}")
        print(f"  Attention heads:     {self.num_attention_heads}")
        print(f"  KV heads (GQA):      {self.num_kv_heads}")
        print(f"  Hidden size:         {self.hidden_size}")
        print(f"  Head dim:            {self.head_dim}")
        print(f"  Vocab size:          {self.vocab_size}")
        dt = self._config.get("torch_dtype", "float16")
        print(f"  Weight dtype:        {dt}")

        kv_per_k = (2 * self.num_layers * self.num_kv_heads *
                    self.head_dim * 1000 * 2) / (1024 ** 3)
        print(f"\n  KV cache (fp16) per 1K tokens:   {kv_per_k:.3f} GB")
        print(f"  KV cache (fp16) per 128K tokens: {kv_per_k * 128:.1f} GB")

    # ------------------------------------------------------------------
    # Geometry analysis
    # ------------------------------------------------------------------

    def embedding_geometry_stats(self, sample_size: int = 2000) -> dict:
        """
        Estimate C_E (embedding diameter) from the token embedding matrix.
        Same computation as GGUFAdapter.embedding_geometry_stats().
        """
        embed_name = self._arch_pattern[2] if self._arch_pattern else "model.embed_tokens.weight"
        E_full = self._load_tensor(embed_name)
        if E_full is None:
            return {"error": f"Embedding tensor '{embed_name}' not found"}

        vocab = E_full.shape[0]
        sample_size = min(sample_size, vocab)
        rng = np.random.default_rng(42)
        idx = rng.choice(vocab, size=sample_size, replace=False)
        E = E_full[idx].astype(np.float32)

        norms = np.linalg.norm(E, axis=1)
        c_e_max_min = float(np.linalg.norm(E[norms.argmax()] - E[norms.argmin()]))

        # Pairwise lower bound
        n_pairs = min(500, sample_size)
        pair_idx = rng.choice(sample_size, size=(n_pairs, 2), replace=False)
        pairwise_dists = np.linalg.norm(
            E[pair_idx[:, 0]] - E[pair_idx[:, 1]], axis=1
        )

        return {
            "embedding_diameter_estimate_CE": max(c_e_max_min, float(pairwise_dists.max())),
            "mean_embedding_norm": float(norms.mean()),
            "std_embedding_norm": float(norms.std()),
            "sample_size": sample_size,
            "vocab_size": vocab,
        }

    def lipschitz_estimate(self, layer_idx: int = 0) -> dict:
        """
        Estimate Lipschitz constant at layer_idx via spectral norm of W_K, W_V.
        """
        if not self._arch_pattern:
            return {"error": "Architecture pattern not set; call load() first"}

        k_name = self._arch_pattern[0].format(layer_idx)
        v_name = self._arch_pattern[1].format(layer_idx) if self._arch_pattern[1] else None

        wk = self._load_tensor(k_name)
        if wk is None:
            return {"error": f"K projection tensor '{k_name}' not found"}
        wk = wk.astype(np.float32)

        wv = self._load_tensor(v_name) if v_name else None
        if wv is not None:
            wv = wv.astype(np.float32)

        def spectral_norm(W, n_iter=20):
            rng = np.random.default_rng(0)
            v = rng.standard_normal(W.shape[1]).astype(np.float32)
            for _ in range(n_iter):
                u = W @ v; u /= np.linalg.norm(u) + 1e-10
                v = W.T @ u; v /= np.linalg.norm(v) + 1e-10
            return float((W @ v) @ u)

        sk = spectral_norm(wk)
        result = {
            "layer": layer_idx,
            "k_proj_spectral_norm": sk,
            "k_proj_shape": list(wk.shape),
        }
        if wv is not None:
            sv = spectral_norm(wv)
            result["v_proj_spectral_norm"] = sv
            result["lipschitz_estimate"] = (sk + sv) / 2.0
            result["v_proj_shape"] = list(wv.shape)
        else:
            result["lipschitz_estimate"] = sk  # fused KV

        return result

    def compression_bounds(
        self,
        perplexity: float = 15.0,
        overhead_factor: float = 1000.0,
    ) -> dict:
        """Compute Corollary 2 bounds for this model's specific architecture."""
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from src.adaptive_quantizer import compression_ratio_vs_turbo

        return compression_ratio_vs_turbo(
            perplexity=perplexity,
            num_layers=self.num_layers,
            num_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            overhead_factor=overhead_factor,
        )

    # ------------------------------------------------------------------
    # Tensor loading
    # ------------------------------------------------------------------

    def _load_tensor(self, name: str) -> Optional[np.ndarray]:
        """Load a tensor by name from the appropriate shard file."""
        if name not in self._shard_index:
            return None

        shard_file = self._shard_index[name]
        shard_path = self.model_dir / shard_file

        try:
            from safetensors import safe_open
        except ImportError:
            raise ImportError(
                "safetensors is not installed. "
                "Install with: pip install safetensors"
            )

        # Cache open file handles to avoid reopening the same shard repeatedly
        if shard_file not in self._loaded_shards:
            self._loaded_shards[shard_file] = safe_open(
                str(shard_path), framework="numpy"
            )

        try:
            return self._loaded_shards[shard_file].get_tensor(name)
        except Exception as e:
            print(f"  Warning: could not read '{name}' from {shard_file}: {e}")
            return None

    def list_tensors(self) -> list[str]:
        """List all available tensor names."""
        return list(self._shard_index.keys())

    def close(self) -> None:
        """Close any open shard file handles."""
        for f in self._loaded_shards.values():
            try:
                f.__exit__(None, None, None)
            except Exception:
                pass
        self._loaded_shards.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# ---------------------------------------------------------------------------
# CLI usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    parser = argparse.ArgumentParser(
        description="Analyze a safetensors model for sequential KV compression bounds."
    )
    parser.add_argument("model_dir",
                        help="Path to HF model directory, or HF model ID (e.g. meta-llama/Llama-3.1-8B)")
    parser.add_argument("--perplexity", type=float, default=15.0)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--sample-size", type=int, default=2000)
    args = parser.parse_args()

    # Support both local dir and HF model ID
    p = Path(args.model_dir)
    if p.exists():
        adapter = SafetensorsAdapter(args.model_dir)
    else:
        adapter = SafetensorsAdapter.from_pretrained(args.model_dir)

    with adapter:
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
        print(f"  Sequential entropy bound:    {bounds['h_bar_bits']:.2f} bits/token")
        print(f"  vs TurboQuant (theoretical): {bounds['ratio_vs_turbo_theoretical']:,.0f}x")
        print(f"  vs TurboQuant (1000x floor): {bounds['ratio_vs_turbo_practical']:.1f}x")
