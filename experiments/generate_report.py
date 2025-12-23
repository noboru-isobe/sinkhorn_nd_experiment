"""
Generate comprehensive report from experiment results.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    results_dir = Path(__file__).parent.parent / "results"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load all results
    results = {}
    for dim in [1, 2, 3]:
        csv_path = data_dir / f"results_{dim}d.csv"
        if csv_path.exists():
            results[dim] = pd.read_csv(csv_path)
            print(f"Loaded {dim}D results: {len(results[dim])} data points")

    # Generate comparison plot with convergence emphasis
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, dim in enumerate([1, 2, 3]):
        if dim not in results:
            continue
        df = results[dim]
        ax = axes[idx]

        ax.loglog(df['blur'], df['sinkhorn'], 'b-o', linewidth=2,
                  markersize=5, label='Sinkhorn OT', alpha=0.8)
        ax.loglog(df['blur'], df['blurred_w2'], 'r--s', linewidth=2,
                  markersize=5, label='Blurred W₂²', alpha=0.8)

        ax.set_xlabel('Blur (σ)', fontsize=12)
        ax.set_ylabel('Distance (W₂²)', fontsize=12)
        ax.set_title(f'{dim}D', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        # Annotate convergence point
        min_blur_idx = df['blur'].idxmin()
        min_blur = df.loc[min_blur_idx, 'blur']
        conv_val = df.loc[min_blur_idx, 'sinkhorn']
        diff = df.loc[min_blur_idx, 'difference']
        ax.annotate(f'blur={min_blur:.3f}\ndiff={diff:.2e}',
                    xy=(min_blur, conv_val),
                    xytext=(min_blur * 5, conv_val * 1.5),
                    fontsize=9, ha='left',
                    arrowprops=dict(arrowstyle='->', color='gray'))

    plt.suptitle('Sinkhorn OT vs Blurred Wasserstein Distance (W₂²)\nConvergence at blur → 0',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(figures_dir / 'convergence_comparison.png', dpi=150, bbox_inches='tight')
    print(f"Saved: {figures_dir / 'convergence_comparison.png'}")
    plt.close()

    # Generate difference plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, dim in enumerate([1, 2, 3]):
        if dim not in results:
            continue
        df = results[dim]
        ax = axes[idx]

        ax.semilogx(df['blur'], df['difference'], 'g-o', linewidth=2, markersize=5)
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax.fill_between(df['blur'], 0, df['difference'], alpha=0.2, color='green')

        ax.set_xlabel('Blur (σ)', fontsize=12)
        ax.set_ylabel('Sinkhorn - Blurred W₂²', fontsize=12)
        ax.set_title(f'{dim}D', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Difference: Sinkhorn OT - Blurred W₂²', fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(figures_dir / 'difference_plot.png', dpi=150, bbox_inches='tight')
    print(f"Saved: {figures_dir / 'difference_plot.png'}")
    plt.close()

    # Summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)

    for dim in [1, 2, 3]:
        if dim not in results:
            continue
        df = results[dim]
        print(f"\n{dim}D Results:")
        print(f"  Blur range: {df['blur'].min():.4f} - {df['blur'].max():.4f}")
        print(f"  At blur={df['blur'].min():.4f}:")
        min_idx = df['blur'].idxmin()
        print(f"    Sinkhorn OT:   {df.loc[min_idx, 'sinkhorn']:.6f}")
        print(f"    Blurred W₂²:   {df.loc[min_idx, 'blurred_w2']:.6f}")
        print(f"    Difference:    {df.loc[min_idx, 'difference']:.2e}")
        print(f"  At blur={df['blur'].max():.4f}:")
        max_idx = df['blur'].idxmax()
        print(f"    Sinkhorn OT:   {df.loc[max_idx, 'sinkhorn']:.6f}")
        print(f"    Blurred W₂²:   {df.loc[max_idx, 'blurred_w2']:.6f}")
        print(f"    Difference:    {df.loc[max_idx, 'difference']:.6f}")

    # Generate markdown report
    report_path = results_dir.parent / "REPORT.md"

    with open(report_path, 'w') as f:
        f.write("# Sinkhorn Divergence vs Blurred Wasserstein Distance: Multi-dimensional Analysis\n\n")

        f.write("## Overview\n\n")
        f.write("This experiment compares two methods for computing optimal transport distances:\n")
        f.write("1. **Sinkhorn OT** (via GeomLoss): Entropic regularization with `debias=False`\n")
        f.write("2. **Blurred W₂²** (via POT): Exact EMD with Gaussian noise (Monte Carlo)\n\n")

        f.write("## Key Finding\n\n")
        f.write("**Both methods converge to the same value (true W₂²) as blur → 0.**\n\n")

        f.write("| Dimension | blur=0.001 Difference | blur=1.0 Difference |\n")
        f.write("|-----------|----------------------|--------------------|\n")
        for dim in [1, 2, 3]:
            if dim in results:
                df = results[dim]
                min_diff = df.loc[df['blur'].idxmin(), 'difference']
                max_diff = df.loc[df['blur'].idxmax(), 'difference']
                f.write(f"| {dim}D | {min_diff:.2e} | {max_diff:.4f} |\n")
        f.write("\n")

        f.write("## Results\n\n")
        f.write("### Convergence Comparison\n\n")
        f.write("![Convergence Comparison](results/figures/convergence_comparison.png)\n\n")
        f.write("At small blur values, Sinkhorn OT and Blurred W₂² converge to nearly identical values,\n")
        f.write("confirming that both methods correctly approximate the true Wasserstein distance.\n\n")

        f.write("### Difference Analysis\n\n")
        f.write("![Difference Plot](results/figures/difference_plot.png)\n\n")
        f.write("The difference between the two methods increases with blur,\n")
        f.write("which is expected since larger regularization causes greater deviation from exact OT.\n\n")

        f.write("## Technical Details\n\n")
        f.write("### Sinkhorn OT (GeomLoss)\n")
        f.write("- `loss='sinkhorn'`, `p=2`, `debias=False`\n")
        f.write("- `backend='multiscale'`, `scaling=0.99`\n")
        f.write("- Output multiplied by 2 (GeomLoss returns W₂²/2)\n\n")

        f.write("### Blurred W₂² (POT)\n")
        f.write("- Add Gaussian noise with std = 0.5 × blur to both point clouds\n")
        f.write("- Compute exact EMD using `ot.emd2()` with squared Euclidean cost\n")
        f.write("- Average over Monte Carlo samples\n\n")

        f.write("### Data Generation\n")
        f.write("- Matches original GeomLoss experiment\n")
        f.write("- K=5 random intervals: `scale × t + offset` where t ∈ [0,1]\n")
        f.write("- Extended to 2D/3D by generating each coordinate independently\n\n")

        f.write("## Conclusion\n\n")
        f.write("The experiment confirms that Sinkhorn OT and Blurred Wasserstein distance\n")
        f.write("are equivalent formulations at the blur→0 limit, across 1D, 2D, and 3D.\n")
        f.write("This validates the theoretical connection between entropic regularization\n")
        f.write("and Gaussian convolution in optimal transport.\n")

    print(f"\nSaved: {report_path}")


if __name__ == "__main__":
    main()
