"""
Exact Wasserstein distance computation using POT library.
"""
import numpy as np
import ot
from tqdm import tqdm
from typing import Optional
from concurrent.futures import ProcessPoolExecutor, as_completed


def compute_exact_wasserstein2_squared(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute exact squared 2-Wasserstein distance (W_2^2) using POT's emd2.

    This returns W_2^2, NOT W_2, to match the output of GeomLoss SamplesLoss.

    Parameters
    ----------
    x : np.ndarray
        First point cloud of shape (N, D).
    y : np.ndarray
        Second point cloud of shape (M, D).

    Returns
    -------
    float
        W_2^2 (squared Wasserstein distance).
    """
    # Compute squared Euclidean distance matrix
    M = ot.dist(x, y, metric='sqeuclidean')

    # Uniform weights
    a = np.ones(len(x)) / len(x)
    b = np.ones(len(y)) / len(y)

    # Compute exact EMD (returns W_2^2)
    W2_squared = ot.emd2(a, b, M)

    return W2_squared


def _compute_single_blurred_wasserstein(args):
    """Helper function for parallel computation."""
    x, y, blur, seed = args
    np.random.seed(seed)
    # Note: noise std = 0.5 * blur to match the original experiment
    noise_std = 0.5 * blur
    x_noisy = x + np.random.randn(*x.shape) * noise_std
    y_noisy = y + np.random.randn(*y.shape) * noise_std
    return compute_exact_wasserstein2_squared(x_noisy, y_noisy)


def blurred_wasserstein2_squared(
    x: np.ndarray,
    y: np.ndarray,
    blur: float,
    n_noise: int = 100,
    seed: Optional[int] = None,
    n_jobs: int = 1,
    show_progress: bool = False,
) -> float:
    """
    Compute blurred squared 2-Wasserstein distance (W_2^2) via Monte Carlo.

    This adds Gaussian noise with std=0.5*blur to both point clouds,
    computes the exact W_2^2 distance, and takes the average.

    The noise standard deviation is 0.5*blur to match the original GeomLoss
    experiment: https://www.kernel-operations.io/geomloss/_auto_examples/sinkhorn_multiscale/plot_transport_blur.html

    Parameters
    ----------
    x : np.ndarray
        First point cloud of shape (N, D).
    y : np.ndarray
        Second point cloud of shape (M, D).
    blur : float
        Blur parameter (noise std = 0.5 * blur).
    n_noise : int
        Number of Monte Carlo samples (default: 100).
    seed : int, optional
        Random seed for reproducibility.
    n_jobs : int
        Number of parallel jobs (default: 1, sequential).
    show_progress : bool
        Whether to show progress bar.

    Returns
    -------
    float
        Mean blurred W_2^2 distance.
    """
    if seed is not None:
        np.random.seed(seed)

    seeds = np.random.randint(0, 2**31, size=n_noise)
    noise_std = 0.5 * blur  # Match original experiment

    if n_jobs == 1:
        # Sequential computation
        distances = []
        iterator = range(n_noise)
        if show_progress:
            iterator = tqdm(iterator, desc=f"Blurred W2^2 (blur={blur:.3f})")

        for i in iterator:
            np.random.seed(seeds[i])
            x_noisy = x + np.random.randn(*x.shape) * noise_std
            y_noisy = y + np.random.randn(*y.shape) * noise_std
            W2_sq = compute_exact_wasserstein2_squared(x_noisy, y_noisy)
            distances.append(W2_sq)
    else:
        # Parallel computation
        args_list = [(x, y, blur, seeds[i]) for i in range(n_noise)]
        distances = []

        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            futures = [executor.submit(_compute_single_blurred_wasserstein, args)
                       for args in args_list]

            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(iterator, total=n_noise,
                                desc=f"Blurred W2^2 (blur={blur:.3f})")

            for future in iterator:
                distances.append(future.result())

    return np.mean(distances)


def blurred_wasserstein2_squared_for_blur_range(
    x: np.ndarray,
    y: np.ndarray,
    blur_values: np.ndarray,
    n_noise: int = 100,
    seed: Optional[int] = None,
    n_jobs: int = 1,
    show_progress: bool = True,
) -> np.ndarray:
    """
    Compute blurred W_2^2 distance for a range of blur values.

    Parameters
    ----------
    x : np.ndarray
        First point cloud of shape (N, D).
    y : np.ndarray
        Second point cloud of shape (M, D).
    blur_values : np.ndarray
        Array of blur values to test.
    n_noise : int
        Number of Monte Carlo samples per blur value.
    seed : int, optional
        Base random seed.
    n_jobs : int
        Number of parallel jobs.
    show_progress : bool
        Whether to show progress bar.

    Returns
    -------
    np.ndarray
        Array of blurred W_2^2 distances for each blur.
    """
    results = []

    iterator = blur_values
    if show_progress:
        iterator = tqdm(blur_values, desc="Computing blurred W2^2")

    for i, blur in enumerate(iterator):
        blur_seed = seed + i * 1000 if seed is not None else None
        W2_sq = blurred_wasserstein2_squared(
            x, y, blur,
            n_noise=n_noise,
            seed=blur_seed,
            n_jobs=n_jobs,
            show_progress=False,
        )
        results.append(W2_sq)

    return np.array(results)
