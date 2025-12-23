"""
Random measure generation matching the original GeomLoss experiment.
https://www.kernel-operations.io/geomloss/_auto_examples/sinkhorn_multiscale/plot_transport_blur.html
"""
import numpy as np
from typing import Optional, Tuple


def generate_random_measure_1d(
    n_samples: int,
    n_intervals: int = 5,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a 1D random measure matching the original GeomLoss experiment.

    Creates K random intervals on [0,1] with random scales and offsets:
    X = cat([rweight^2 * t + rweight - 0.5 for k in range(K)])
    where t = linspace(0, 1, N//K)

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    n_intervals : int
        Number of intervals to combine (default: 5).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Array of shape (n_samples, 1) containing the generated points.
    """
    if seed is not None:
        np.random.seed(seed)

    samples_per_interval = n_samples // n_intervals
    t = np.linspace(0, 1, samples_per_interval).reshape(-1, 1)

    points = []
    for _ in range(n_intervals):
        scale = np.random.rand() ** 2  # rweight^2
        offset = np.random.rand() - 0.5  # rweight - 0.5
        interval_points = scale * t + offset
        points.append(interval_points)

    return np.vstack(points).astype(np.float32)


def generate_random_measure_nd(
    n_samples: int,
    dim: int,
    n_intervals: int = 5,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a random measure in arbitrary dimension.

    For 1D, uses the original GeomLoss experiment method.
    For higher dimensions, extends the 1D method independently per dimension.

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    dim : int
        Dimension of the space (1, 2, 3, etc.).
    n_intervals : int
        Number of intervals/components to combine (default: 5).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Array of shape (n_samples, dim) containing the generated points.
    """
    if seed is not None:
        np.random.seed(seed)

    if dim == 1:
        return generate_random_measure_1d(n_samples, n_intervals, seed=None)

    # For higher dimensions, generate each dimension independently
    samples_per_interval = n_samples // n_intervals
    t = np.linspace(0, 1, samples_per_interval)

    all_points = []
    for d in range(dim):
        dim_points = []
        for _ in range(n_intervals):
            scale = np.random.rand() ** 2
            offset = np.random.rand() - 0.5
            interval_points = scale * t + offset
            dim_points.append(interval_points)
        all_points.append(np.concatenate(dim_points))

    return np.column_stack(all_points).astype(np.float32)


def generate_pair_of_measures(
    n_samples: int,
    dim: int,
    n_intervals: int = 5,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a pair of random measures for comparison.

    Parameters
    ----------
    n_samples : int
        Number of samples per measure.
    dim : int
        Dimension of the space.
    n_intervals : int
        Number of intervals/components per measure.
    seed : int, optional
        Random seed (seeds will be seed and seed+1 for the two measures).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Two arrays of shape (n_samples, dim).
    """
    seed1 = seed if seed is not None else None
    seed2 = seed + 1 if seed is not None else None

    x = generate_random_measure_nd(n_samples, dim, n_intervals, seed1)
    y = generate_random_measure_nd(n_samples, dim, n_intervals, seed2)

    return x, y
