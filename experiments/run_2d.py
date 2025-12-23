"""
2D experiment: Sinkhorn divergence vs Blurred Wasserstein distance.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data_generation import generate_pair_of_measures
from src.sinkhorn import compute_sinkhorn_divergence
from src.wasserstein import blurred_wasserstein2_squared_for_blur_range
from src.visualization import plot_comparison, plot_difference, plot_pointcloud_2d


def run_2d_experiment(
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
    Run 2D experiment comparing Sinkhorn OT and Blurred W2.

    Parameters
    ----------
    n_samples : int
        Number of samples per measure.
    n_intervals : int
        Number of intervals for random measure generation.
    n_blur_steps : int
        Number of blur values to test.
    blur_min : float
        Minimum blur value.
    blur_max : float
        Maximum blur value.
    n_noise : int
        Number of Monte Carlo samples for Blurred W2.
    seed : int
        Random seed.
    device : str
        Device for Sinkhorn computation.
    save_dir : str
        Directory to save results.
    """
    print("=" * 60)
    print("2D Experiment: Sinkhorn Divergence vs Blurred W2")
    print("=" * 60)

    save_dir = Path(save_dir)
    (save_dir / "figures").mkdir(parents=True, exist_ok=True)
    (save_dir / "data").mkdir(parents=True, exist_ok=True)

    # Generate blur values (log scale)
    blur_values = np.logspace(np.log10(blur_min), np.log10(blur_max), n_blur_steps)

    print(f"\nParameters:")
    print(f"  - Samples per measure: {n_samples}")
    print(f"  - Intervals: {n_intervals}")
    print(f"  - Blur range: [{blur_min}, {blur_max}]")
    print(f"  - Blur steps: {n_blur_steps}")
    print(f"  - Monte Carlo samples: {n_noise}")
    print(f"  - Seed: {seed}")

    # Generate data
    print("\nGenerating 2D point clouds...")
    x, y = generate_pair_of_measures(n_samples, dim=2, n_intervals=n_intervals, seed=seed)
    print(f"  - X shape: {x.shape}")
    print(f"  - Y shape: {y.shape}")

    # Visualize point clouds
    plot_pointcloud_2d(
        x, y,
        save_path=str(save_dir / "figures" / "2d_pointcloud.png"),
        title="2D Point Clouds (Gaussian Mixture)"
    )
    print(f"Point cloud visualization saved.")

    # Compute Sinkhorn OT (debias=False to compare with blurred W2)
    print("\nComputing Sinkhorn OT (debias=False)...")
    sinkhorn_values = []
    for blur in tqdm(blur_values, desc="Sinkhorn"):
        val = compute_sinkhorn_divergence(x, y, blur, device=device, debias=False)
        sinkhorn_values.append(val)
    sinkhorn_values = np.array(sinkhorn_values)

    # Compute Blurred W2^2
    print("\nComputing Blurred W2^2 distance...")
    blurred_w2_values = blurred_wasserstein2_squared_for_blur_range(
        x, y, blur_values, n_noise=n_noise, seed=seed, show_progress=True
    )

    # Save results
    results_df = pd.DataFrame({
        'blur': blur_values,
        'sinkhorn': sinkhorn_values,
        'blurred_w2': blurred_w2_values,
        'difference': sinkhorn_values - blurred_w2_values,
    })
    results_df.to_csv(save_dir / "data" / "results_2d.csv", index=False)
    print(f"\nResults saved to {save_dir / 'data' / 'results_2d.csv'}")

    # Plot results
    print("\nGenerating plots...")
    plot_comparison(
        blur_values, sinkhorn_values, blurred_w2_values, dim=2,
        save_path=str(save_dir / "figures" / "2d_comparison.png")
    )
    plot_difference(
        blur_values, sinkhorn_values, blurred_w2_values, dim=2,
        save_path=str(save_dir / "figures" / "2d_difference.png")
    )
    print(f"Plots saved to {save_dir / 'figures'}")

    print("\n2D experiment completed!")
    return blur_values, sinkhorn_values, blurred_w2_values


if __name__ == "__main__":
    run_2d_experiment()
