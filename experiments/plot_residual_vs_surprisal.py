"""
plot_residual_vs_surprisal.py — Visualize Residual Norm vs Surprisal

Loads the .npz output from measure_residuals.py and produces:
  1. Scatter plot of ||R_i||_2 vs h_i (surprisal), with theoretical bound overlay
  2. Binned mean residual norm vs surprisal (smoothed)
  3. Compression ratio estimate vs perplexity

The key prediction from Corollary 4:
    E[||R_i||_2 | t_{<i}] <= (1/2) * ||F_M||_Lip * C_E * sqrt(min(1, 4*H_i*ln2))

If the bound is empirically tight, residual norms should scale as ~sqrt(H_i)
at low surprisal positions. This is the primary open question from Section 9.6.

Usage:
    python plot_residual_vs_surprisal.py \\
        --input results/residuals.npz \\
        --output results/residual_plot.pdf
"""

import argparse
import math
import numpy as np
from pathlib import Path


def load_results(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    return {
        "surprisals": data["surprisals"],
        "entropies": data["entropies"] if "entropies" in data else data["surprisals"],
        "residual_norms": data["residual_norms"],
        "theoretical_bounds": data["theoretical_bounds"],
        "model_name": str(data["model_name"][0]),
        "layer_idx": int(data["layer_idx"][0]),
    }


def plot_scatter_with_bound(ax, surprisals, residuals, bounds, model_name):
    """Scatter plot of actual residuals vs surprisal, with theoretical bound."""
    ax.scatter(surprisals, residuals, alpha=0.15, s=8, color="#3a86ff",
               label="Actual $\\|R_i\\|_2$", rasterized=True)

    # Theoretical bound overlay
    h_range = np.linspace(0, max(surprisals), 200)
    bound_curve = []
    for h in h_range:
        hi_ln2 = h * math.log(2)
        # Use median of stored bounds scaled to this surprisal
        factor = math.sqrt(min(1.0, 4.0 * hi_ln2))
        # Estimate scale from data
        if len(bounds) > 0 and max(surprisals) > 0:
            scale = np.median(bounds) / (math.sqrt(min(1.0, 4.0 * np.median(surprisals) * math.log(2))) + 1e-8)
            bound_curve.append(scale * factor)
        else:
            bound_curve.append(0)

    ax.plot(h_range, bound_curve, color="#ff006e", linewidth=2,
            label="Theoretical bound (Cor. 4)", linestyle="--")

    ax.set_xlabel("Surprisal $h_i = -\\log_2 P(t_i | t_{<i})$ (bits)", fontsize=12)
    ax.set_ylabel("Residual norm $\\|R_i\\|_2$", fontsize=12)
    ax.set_title(f"KV Residual vs Surprisal\n{model_name}", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)


def plot_binned_mean(ax, surprisals, residuals):
    """Binned mean residual norm vs surprisal with sqrt(h) reference curve."""
    bins = np.linspace(0, np.percentile(surprisals, 95), 20)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_means = []
    bin_stds = []

    for i in range(len(bins) - 1):
        mask = (surprisals >= bins[i]) & (surprisals < bins[i+1])
        if mask.sum() > 5:
            bin_means.append(residuals[mask].mean())
            bin_stds.append(residuals[mask].std())
        else:
            bin_means.append(np.nan)
            bin_stds.append(np.nan)

    bin_means = np.array(bin_means)
    bin_stds = np.array(bin_stds)
    valid = ~np.isnan(bin_means)

    ax.errorbar(bin_centers[valid], bin_means[valid], yerr=bin_stds[valid],
                fmt='o-', color="#3a86ff", capsize=3, label="Mean $\\pm$ 1 std")

    # sqrt(h) reference
    h_ref = bin_centers[valid]
    sqrt_ref = np.sqrt(h_ref * math.log(2))
    # Scale to match
    if sqrt_ref.sum() > 0:
        scale = (bin_means[valid] * sqrt_ref).sum() / (sqrt_ref ** 2).sum()
        ax.plot(h_ref, scale * sqrt_ref, "--", color="#ff006e",
                label="$c \\cdot \\sqrt{H_i \\ln 2}$ (Cor. 4 prediction)")

    ax.set_xlabel("Surprisal $h_i$ (bits)", fontsize=12)
    ax.set_ylabel("Mean $\\|R_i\\|_2$", fontsize=12)
    ax.set_title("Binned Mean Residual Norm", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)


def plot_compression_ratio_curve(ax):
    """
    Theoretical compression ratio vs TurboQuant as a function of perplexity
    (Corollary 2b), for three overhead scenarios.
    """
    perplexities = np.linspace(2, 50, 200)

    # Model parameters (70B scale)
    L, H, d, b_tq = 80, 64, 128, 3
    b_tq_total = 2 * L * H * d * b_tq  # bits/token under TurboQuant

    for overhead, label, color in [
        (1.0,    "Shannon limit",        "#2dc653"),
        (20.0,   "20× overhead",         "#3a86ff"),
        (1000.0, "1000× overhead (pess.)", "#ff006e"),
    ]:
        ratios = b_tq_total / (overhead * np.log2(perplexities))
        ax.semilogy(perplexities, ratios, label=label, color=color, linewidth=2)

    ax.axvline(x=10, color="gray", linestyle=":", alpha=0.7, label="PP=10 (fluent English)")
    ax.axvline(x=20, color="gray", linestyle="--", alpha=0.7, label="PP=20")

    ax.set_xlabel("Model Perplexity", fontsize=12)
    ax.set_ylabel("Compression ratio vs TurboQuant", fontsize=12)
    ax.set_title("Theoretical Sequential Compression Gain\n(Corollary 2b)", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which="both")


def print_text_summary(data: dict) -> None:
    """Text-only summary for environments without matplotlib."""
    surp = data["surprisals"]
    res = data["residual_norms"]
    bounds = data["theoretical_bounds"]

    print(f"\n{'='*60}")
    print(f"Residual Analysis: {data['model_name']}")
    print(f"Layer {data['layer_idx']}")
    print(f"{'='*60}")
    print(f"  Data points:         {len(surp)}")
    print(f"  Mean surprisal:      {surp.mean():.3f} bits")
    print(f"  Perplexity estimate: {2**surp.mean():.1f}")
    print(f"  Mean residual norm:  {res.mean():.4f}")
    print(f"  Mean theor. bound:   {bounds.mean():.4f}")
    bound_ratio = (bounds / np.where(res > 1e-8, res, np.full_like(res, np.nan)))
    print(f"  Bound/actual ratio:  {np.nanmean(bound_ratio):.2f}x")
    print(f"  Correlation(h,||R||):{np.corrcoef(surp, res)[0,1]:.3f}")

    # Bin by surprisal quartile
    quartiles = np.percentile(surp, [0, 25, 50, 75, 100])
    print(f"\n  Residual norm by surprisal quartile:")
    print(f"  {'Quartile':>12} {'h range':>14} {'Mean ||R||':>12} {'N':>6}")
    for i in range(4):
        mask = (surp >= quartiles[i]) & (surp < quartiles[i+1])
        if mask.sum() > 0:
            print(f"  {'Q'+str(i+1):>12} "
                  f"{quartiles[i]:5.1f} – {quartiles[i+1]:5.1f} bits  "
                  f"{res[mask].mean():>12.4f} "
                  f"{mask.sum():>6}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot KV residual norm vs surprisal from measurement results."
    )
    parser.add_argument("--input", default="results/residuals.npz",
                        help="Path to .npz results from measure_residuals.py")
    parser.add_argument("--output", default="results/residual_plot.pdf",
                        help="Output path for the figure")
    parser.add_argument("--text-only", action="store_true",
                        help="Print text summary only (no matplotlib required)")
    args = parser.parse_args()

    data = load_results(args.input)
    print_text_summary(data)

    if args.text_only:
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle(
            "Sequential KV Compression: Empirical Validation\n"
            "Residual magnitude vs surprisal (linear embedding approximation)",
            fontsize=13, fontweight="bold"
        )

        plot_scatter_with_bound(
            axes[0],
            data["surprisals"], data["residual_norms"], data["theoretical_bounds"],
            data["model_name"]
        )
        plot_binned_mean(axes[1], data["surprisals"], data["residual_norms"])
        plot_compression_ratio_curve(axes[2])

        plt.tight_layout()
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"\nFigure saved to {output_path}")

    except ImportError:
        print("\nmatplotlib not available. Use --text-only for text summary.")


if __name__ == "__main__":
    main()
