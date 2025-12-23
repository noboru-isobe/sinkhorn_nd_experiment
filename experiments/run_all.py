"""
Run all experiments (1D, 2D, 3D) and generate comparison plots.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import numpy as np
import pandas as pd
from datetime import datetime

from run_1d import run_1d_experiment
from run_2d import run_2d_experiment
from run_3d import run_3d_experiment
from src.visualization import plot_dimension_comparison


def run_all_experiments(
    n_samples: int = 1000,
    n_intervals: int = 5,
    n_blur_steps: int = 30,
    blur_min: float = 0.01,
    blur_max: float = 2.0,
    n_noise: int = 100,
    seed: int = 42,
    device: str = "cuda",
    save_dir: str = "results",
):
    """
    Run all experiments and generate comparison plots.
    """
    print("=" * 70)
    print("  SINKHORN DIVERGENCE vs BLURRED WASSERSTEIN DISTANCE")
    print("  Multi-dimensional Experiment (1D, 2D, 3D)")
    print("=" * 70)
    print(f"\nStarted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    save_dir = Path(save_dir)

    # Common parameters
    params = {
        'n_samples': n_samples,
        'n_intervals': n_intervals,
        'n_blur_steps': n_blur_steps,
        'blur_min': blur_min,
        'blur_max': blur_max,
        'n_noise': n_noise,
        'seed': seed,
        'device': device,
        'save_dir': str(save_dir),
    }

    results = {}

    # Run 1D experiment
    print("\n" + "=" * 70)
    blur_1d, sinkhorn_1d, w2_1d = run_1d_experiment(**params)
    results[1] = (sinkhorn_1d, w2_1d)

    # Run 2D experiment
    print("\n" + "=" * 70)
    blur_2d, sinkhorn_2d, w2_2d = run_2d_experiment(**params)
    results[2] = (sinkhorn_2d, w2_2d)

    # Run 3D experiment
    print("\n" + "=" * 70)
    blur_3d, sinkhorn_3d, w2_3d = run_3d_experiment(**params)
    results[3] = (sinkhorn_3d, w2_3d)

    # Generate dimension comparison plot
    print("\n" + "=" * 70)
    print("Generating dimension comparison plot...")
    blur_values = np.logspace(np.log10(blur_min), np.log10(blur_max), n_blur_steps)
    plot_dimension_comparison(
        blur_values, results,
        save_path=str(save_dir / "figures" / "dimension_comparison.png")
    )
    print(f"Dimension comparison plot saved.")

    # Save summary
    summary = {
        'dimension': [1, 2, 3],
        'mean_sinkhorn': [sinkhorn_1d.mean(), sinkhorn_2d.mean(), sinkhorn_3d.mean()],
        'mean_blurred_w2': [w2_1d.mean(), w2_2d.mean(), w2_3d.mean()],
        'mean_difference': [
            (sinkhorn_1d - w2_1d).mean(),
            (sinkhorn_2d - w2_2d).mean(),
            (sinkhorn_3d - w2_3d).mean(),
        ],
        'max_abs_difference': [
            np.abs(sinkhorn_1d - w2_1d).max(),
            np.abs(sinkhorn_2d - w2_2d).max(),
            np.abs(sinkhorn_3d - w2_3d).max(),
        ],
    }
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(save_dir / "data" / "summary.csv", index=False)
    print(f"\nSummary saved to {save_dir / 'data' / 'summary.csv'}")

    print("\n" + "=" * 70)
    print("  ALL EXPERIMENTS COMPLETED!")
    print("=" * 70)
    print(f"\nFinished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nResults saved to: {save_dir}")
    print(f"  - Figures: {save_dir / 'figures'}")
    print(f"  - Data: {save_dir / 'data'}")

    # Print summary table
    print("\n" + "-" * 50)
    print("SUMMARY:")
    print("-" * 50)
    print(summary_df.to_string(index=False))

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run Sinkhorn vs Blurred W2 experiments"
    )
    parser.add_argument(
        '--n_samples', type=int, default=1000,
        help='Number of samples per measure (default: 1000)'
    )
    parser.add_argument(
        '--n_intervals', type=int, default=5,
        help='Number of intervals for random measure (default: 5)'
    )
    parser.add_argument(
        '--n_blur_steps', type=int, default=30,
        help='Number of blur values to test (default: 30)'
    )
    parser.add_argument(
        '--blur_min', type=float, default=0.01,
        help='Minimum blur value (default: 0.01)'
    )
    parser.add_argument(
        '--blur_max', type=float, default=2.0,
        help='Maximum blur value (default: 2.0)'
    )
    parser.add_argument(
        '--n_noise', type=int, default=100,
        help='Monte Carlo samples for Blurred W2 (default: 100)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--device', type=str, default='cuda',
        choices=['cuda', 'cpu'],
        help='Device for Sinkhorn computation (default: cuda)'
    )
    parser.add_argument(
        '--save_dir', type=str, default='results',
        help='Directory to save results (default: results)'
    )

    args = parser.parse_args()
    run_all_experiments(**vars(args))


if __name__ == "__main__":
    main()
