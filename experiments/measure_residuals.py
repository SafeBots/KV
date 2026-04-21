"""
measure_residuals.py — Empirical Residual Measurement Harness
==============================================================
Hooks into a HuggingFace CausalLM to measure actual KV residual magnitudes
under the linear embedding approximation (Section 7.1), and compares them
to the theoretical bound from Corollary 4:

    E[||R_i||_2 | t_{<i}] <= (1/2) * ||F_M||_Lip * C_E * sqrt(min(1, 4*H_i*ln2))

The key empirical question the paper leaves open (Section 9.6):
    Is Var_{t~P}[F_M(t_{<i}, t)] actually small when H_i is small
    for real trained models?

This script answers that by logging, for each token position in each sample:
  - surprisal h_i = -log2 P(t_i | t_{<i})
  - residual ||R_i||_2 = ||KV_i - KV_hat_i||_2 under the linear approximation
  - theoretical bound on E[||R_i||_2] from Corollary 4

Design: a SINGLE forward pass per document computes all token distributions
and KV caches, avoiding O(n^2) recomputation.

Usage:
    python experiments/measure_residuals.py \\
        --model meta-llama/Llama-3.1-8B \\
        --dataset wikitext \\
        --num-samples 100 \\
        --layer 0 \\
        --output results/residuals.npz

Requirements:
    pip install torch transformers datasets
"""

import argparse
import math
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path


def get_kv_projections(model, layer_idx: int):
    """
    Extract K and V projection matrices for a given layer.
    Handles GQA (grouped-query attention) used in Llama 3.x and most modern models.
    Returns: (wk, wv, num_kv_heads, head_dim)
    """
    try:
        layer = model.model.layers[layer_idx]
        attn = layer.self_attn
        cfg = model.config
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        num_kv_heads = getattr(cfg, 'num_key_value_heads', cfg.num_attention_heads)
        wk = attn.k_proj.weight  # (num_kv_heads * head_dim, hidden_size)
        wv = attn.v_proj.weight
        return wk, wv, num_kv_heads, head_dim
    except AttributeError:
        raise NotImplementedError(
            "Model architecture not recognized. "
            "Add extraction logic for your model in get_kv_projections()."
        )


def embedding_diameter(embedding_matrix: torch.Tensor) -> float:
    """
    Estimate C_E = max_{t,t'} ||E(t) - E(t')||_2 (diameter of the embedding set).

    Uses the pair (argmax norm, argmin norm) as a tight lower bound on the
    true diameter. Correct estimate: ||E(t_max) - E(t_min)||, NOT
    max(norms) - min(norms) (which is a scalar, not a vector distance).
    """
    with torch.no_grad():
        norms = embedding_matrix.norm(dim=1)
        idx_max = norms.argmax().item()
        idx_min = norms.argmin().item()
        return float((embedding_matrix[idx_max] - embedding_matrix[idx_min]).norm())


def measure_document(
    model,
    input_ids: torch.Tensor,   # (1, seq_len)
    layer_idx: int,
    max_positions: int = 200,
) -> dict:
    """
    Run ONE forward pass on input_ids and extract all per-token KV residuals.

    Returns dict with arrays indexed by token position:
      surprisals        : h_i = -log2 P(t_i | t_{<i})
      entropies         : H_i = H(t_i | t_{<i})  (not surprisal; see paper §3.4)
      residual_norms    : ||KV_i - KV_hat_i||_2 averaged over KV heads and K/V
      theoretical_bounds: Corollary 4 bound per position
    """
    seq_len = input_ids.shape[1]
    if seq_len < 3:
        return {}

    with torch.no_grad():
        outputs = model(input_ids, use_cache=True, output_hidden_states=False)
        logits_all = outputs.logits[0]       # (seq_len, vocab)
        past_kv = outputs.past_key_values    # list of (k, v) tuples per layer

    # KV tensors for the chosen layer.
    # HF returns past_key_values as list of (k, v) per layer.
    # k shape: (batch=1, num_kv_heads, seq_len, head_dim)
    k_cache, v_cache = past_kv[layer_idx]
    k_cache = k_cache[0].float()   # (num_kv_heads, seq_len, head_dim)
    v_cache = v_cache[0].float()

    wk, wv, num_kv_heads, head_dim = get_kv_projections(model, layer_idx)
    wk = wk.float()
    wv = wv.float()

    # Verify projection output size matches cache shape to catch unexpected configs
    kv_proj_out = wk.shape[0]
    expected_kv_size = num_kv_heads * head_dim
    if kv_proj_out != expected_kv_size:
        raise RuntimeError(
            f"Layer {layer_idx}: k_proj output dim {kv_proj_out} != "
            f"num_kv_heads({num_kv_heads}) * head_dim({head_dim}) = {expected_kv_size}. "
            f"Check get_kv_projections() for this architecture."
        )

    embedding_matrix = model.get_input_embeddings().weight.float()  # (vocab, d_model)

    # Pre-compute constants for theoretical bound
    ce = embedding_diameter(embedding_matrix)
    # Lipschitz estimate: average row norm of K and V projection matrices
    lipschitz_est = (wk.norm(dim=1).mean() + wv.norm(dim=1).mean()).item() / 2.0

    surprisals, entropies, residual_norms, bounds = [], [], [], []

    n_positions = min(seq_len - 1, max_positions)
    for pos in range(1, n_positions + 1):
        actual_token = input_ids[0, pos].item()

        # Distribution predicted at position pos-1
        logits_prev = logits_all[pos - 1]                      # (vocab,)
        probs = F.softmax(logits_prev, dim=-1)                 # (vocab,)

        # Surprisal of actual token
        h_i = float(-math.log2(float(probs[actual_token].clamp(min=1e-10))))
        surprisals.append(h_i)

        # Conditional entropy H_i (not the same as surprisal h_i)
        log_probs = F.log_softmax(logits_prev, dim=-1)
        H_i = float(-(probs * log_probs).sum()) / math.log(2)
        entropies.append(H_i)

        # Expected embedding E_bar = sum_t P(t) * E(t)
        e_bar = probs @ embedding_matrix    # (d_model,)

        # Predicted KV: KV_hat = W_{KV} @ e_bar
        k_hat = (wk @ e_bar).reshape(num_kv_heads, head_dim)  # (kv_heads, head_dim)
        v_hat = (wv @ e_bar).reshape(num_kv_heads, head_dim)

        # Actual KV at this position from the single forward pass
        k_actual = k_cache[:, pos, :]   # (num_kv_heads, head_dim)
        v_actual = v_cache[:, pos, :]

        # Residual norm: average over KV heads, then average K and V
        k_res = (k_actual - k_hat).norm(dim=-1).mean().item()
        v_res = (v_actual - v_hat).norm(dim=-1).mean().item()
        residual_norms.append((k_res + v_res) / 2.0)

        # Theoretical bound (Corollary 4): use H_i (conditional entropy), not h_i
        hi_ln2 = max(H_i, 0.0) * math.log(2)
        var_factor = min(1.0, 4.0 * hi_ln2)
        bounds.append(0.5 * lipschitz_est * ce * math.sqrt(var_factor))

    return {
        "surprisals": np.array(surprisals, dtype=np.float32),
        "entropies": np.array(entropies, dtype=np.float32),
        "residual_norms": np.array(residual_norms, dtype=np.float32),
        "theoretical_bounds": np.array(bounds, dtype=np.float32),
    }


def load_texts(dataset_name: str, split: str, num_samples: int) -> list:
    from datasets import load_dataset
    if dataset_name == "wikitext":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        texts = [x["text"] for x in ds if len(x["text"].strip()) > 200]
    elif dataset_name == "pg19":
        ds = load_dataset("pg19", split=split, streaming=True)
        texts = [x["text"][:4000] for x in ds if len(x.get("text", "")) > 200]
    else:
        ds = load_dataset(dataset_name, split=split)
        key = "text" if "text" in ds.column_names else ds.column_names[0]
        texts = [x[key] for x in ds if len(str(x.get(key, ""))) > 200]
    return texts[:num_samples]


def main():
    parser = argparse.ArgumentParser(
        description="Measure KV residual magnitudes vs surprisal on a real model."
    )
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B",
                        help="HuggingFace model name or local path")
    parser.add_argument("--dataset", default="wikitext",
                        help="Dataset: wikitext, pg19, or any HF dataset name")
    parser.add_argument("--split", default="test")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--layer", type=int, default=0,
                        help="Layer index to measure (0 = first layer)")
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--max-positions", type=int, default=200,
                        help="Max positions to measure per document")
    parser.add_argument("--output", default="results/residuals.npz")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    import transformers
    print(f"Loading model: {args.model}")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map=args.device,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    model.eval()

    print(f"Loading dataset: {args.dataset} ({args.split}), {args.num_samples} samples")
    texts = load_texts(args.dataset, args.split, args.num_samples)
    print(f"Processing {len(texts)} documents at layer {args.layer}...")

    all_surp, all_ent, all_res, all_bounds = [], [], [], []

    for i, text in enumerate(texts):
        print(f"  [{i+1}/{len(texts)}]", end="\r")
        try:
            input_ids = tokenizer(
                text, return_tensors="pt",
                truncation=True, max_length=args.max_seq_len
            ).input_ids.to(model.device)

            result = measure_document(
                model, input_ids,
                layer_idx=args.layer,
                max_positions=args.max_positions,
            )
            if result:
                all_surp.append(result["surprisals"])
                all_ent.append(result["entropies"])
                all_res.append(result["residual_norms"])
                all_bounds.append(result["theoretical_bounds"])
        except Exception as e:
            print(f"\n  Warning: skipped sample {i}: {e}")

    if not all_surp:
        print("No data collected. Check model and dataset.")
        return

    surp = np.concatenate(all_surp)
    ent = np.concatenate(all_ent)
    res = np.concatenate(all_res)
    bounds = np.concatenate(all_bounds)

    print(f"\nCollected {len(surp)} token measurements.")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output,
             surprisals=surp, entropies=ent, residual_norms=res,
             theoretical_bounds=bounds,
             model_name=np.array([args.model]),
             layer_idx=np.array([args.layer]))
    print(f"Saved to {args.output}")

    print(f"\nSummary:")
    print(f"  Mean surprisal h_i:       {surp.mean():.3f} bits  (PP ~ {2**surp.mean():.1f})")
    print(f"  Mean cond. entropy H_i:   {ent.mean():.3f} bits")
    print(f"  Mean residual ||R_i||:    {res.mean():.4f}")
    print(f"  Mean theoretical bound:   {bounds.mean():.4f}")
    print(f"  Bound/actual ratio:       {(bounds / (res + 1e-8)).mean():.2f}x")
    print(f"  Pearson r(h_i, ||R_i||):  {np.corrcoef(surp, res)[0,1]:.3f}")
    print()
    print(f"  Residual norm by surprisal quartile:")
    print(f"  {'Quartile':>10}  {'h range':>14}  {'Mean ||R||':>12}  {'N':>6}")
    qs = np.percentile(surp, [0, 25, 50, 75, 100])
    for qi in range(4):
        mask = (surp >= qs[qi]) & (surp <= qs[qi + 1])
        if mask.sum() > 0:
            print(f"  {'Q'+str(qi+1):>10}  "
                  f"{qs[qi]:5.1f}–{qs[qi+1]:5.1f} bits  "
                  f"{res[mask].mean():>12.4f}  "
                  f"{mask.sum():>6}")


if __name__ == "__main__":
    main()
