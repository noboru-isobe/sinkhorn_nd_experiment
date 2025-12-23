"""
Visualization functions for the experiment results.
"""
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List
from pathlib import Path


def plot_comparison(
    blur_values: np.ndarray,
    sinkhorn_values: np.ndarray,
    blurred_w2_values: np.ndarray,
    dim: int,
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    """
    Plot Sinkhorn divergence vs Blurred W2 distance for different blur values.

    Parameters
    ----------
    blur_values : np.ndarray
        Array of blur (sigma) values.
    sinkhorn_values : np.ndarray
        Sinkhorn divergence values.
    blurred_w2_values : np.ndarray
        Blurred Wasserstein-2 distance values.
    dim : int
        Dimension of the experiment.
    save_path : str, optional
        Path to save the figure.
    title : str, optional
        Custom title for the plot.
    figsize : tuple
        Figure size.

    Returns
    -------
    plt.Figure
        The matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.semilogx(blur_values, sinkhorn_values, 'b-', linewidth=2,
                label='Sinkhorn Divergence', marker='o', markersize=4)
    ax.semilogx(blur_values, blurred_w2_values, 'r--', linewidth=2,
                label='Blurred W2 Distance', marker='s', markersize=4)

    ax.set_xlabel('Blur (sigma)', fontsize=12)
    ax.set_ylabel('Distance', fontsize=12)

    if title is None:
        title = f'Sinkhorn Divergence vs Blurred W2 Distance ({dim}D)'
    ax.set_title(title, fontsize=14)

    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_pointcloud_2d(
    x: np.ndarray,
    y: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "2D Point Clouds",
    figsize: Tuple[int, int] = (8, 8),
) -> plt.Figure:
    """
    Visualize two 2D point clouds.

    Parameters
    ----------
    x : np.ndarray
        First point cloud of shape (N, 2).
    y : np.ndarray
        Second point cloud of shape (M, 2).
    save_path : str, optional
        Path to save the figure.
    title : str
        Title for the plot.
    figsize : tuple
        Figure size.

    Returns
    -------
    plt.Figure
        The matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(x[:, 0], x[:, 1], c='blue', alpha=0.5, s=10, label='Measure X')
    ax.scatter(y[:, 0], y[:, 1], c='red', alpha=0.5, s=10, label='Measure Y')

    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_pointcloud_3d(
    x: np.ndarray,
    y: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "3D Point Clouds",
    figsize: Tuple[int, int] = (10, 8),
    elev: float = 20,
    azim: float = 45,
) -> plt.Figure:
    """
    Visualize two 3D point clouds.

    Parameters
    ----------
    x : np.ndarray
        First point cloud of shape (N, 3).
    y : np.ndarray
        Second point cloud of shape (M, 3).
    save_path : str, optional
        Path to save the figure.
    title : str
        Title for the plot.
    figsize : tuple
        Figure size.
    elev : float
        Elevation angle for 3D view.
    azim : float
        Azimuth angle for 3D view.

    Returns
    -------
    plt.Figure
        The matplotlib figure.
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(x[:, 0], x[:, 1], x[:, 2], c='blue', alpha=0.5, s=10, label='Measure X')
    ax.scatter(y[:, 0], y[:, 1], y[:, 2], c='red', alpha=0.5, s=10, label='Measure Y')

    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    ax.set_zlabel('z', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_dimension_comparison(
    blur_values: np.ndarray,
    results_dict: dict,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5),
) -> plt.Figure:
    """
    Plot comparison across different dimensions.

    Parameters
    ----------
    blur_values : np.ndarray
        Array of blur values.
    results_dict : dict
        Dictionary with dimension as key and tuple of (sinkhorn, blurred_w2) as value.
        Example: {1: (sinkhorn_1d, w2_1d), 2: (sinkhorn_2d, w2_2d), ...}
    save_path : str, optional
        Path to save the figure.
    figsize : tuple
        Figure size.

    Returns
    -------
    plt.Figure
        The matplotlib figure.
    """
    n_dims = len(results_dict)
    fig, axes = plt.subplots(1, n_dims, figsize=figsize)

    if n_dims == 1:
        axes = [axes]

    colors = ['blue', 'red']

    for ax, (dim, (sinkhorn, w2)) in zip(axes, sorted(results_dict.items())):
        ax.semilogx(blur_values, sinkhorn, 'b-', linewidth=2,
                    label='Sinkhorn', marker='o', markersize=3)
        ax.semilogx(blur_values, w2, 'r--', linewidth=2,
                    label='Blurred W2', marker='s', markersize=3)

        ax.set_xlabel('Blur (sigma)', fontsize=11)
        ax.set_ylabel('Distance', fontsize=11)
        ax.set_title(f'{dim}D', fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Sinkhorn Divergence vs Blurred W2: Dimension Comparison',
                 fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_difference(
    blur_values: np.ndarray,
    sinkhorn_values: np.ndarray,
    blurred_w2_values: np.ndarray,
    dim: int,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    """
    Plot the difference between Sinkhorn and Blurred W2.

    Parameters
    ----------
    blur_values : np.ndarray
        Array of blur values.
    sinkhorn_values : np.ndarray
        Sinkhorn divergence values.
    blurred_w2_values : np.ndarray
        Blurred W2 distance values.
    dim : int
        Dimension of the experiment.
    save_path : str, optional
        Path to save the figure.
    figsize : tuple
        Figure size.

    Returns
    -------
    plt.Figure
        The matplotlib figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Absolute difference
    diff = sinkhorn_values - blurred_w2_values
    axes[0].semilogx(blur_values, diff, 'g-', linewidth=2, marker='o', markersize=4)
    axes[0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[0].set_xlabel('Blur (sigma)', fontsize=12)
    axes[0].set_ylabel('Sinkhorn - Blurred W2', fontsize=12)
    axes[0].set_title(f'Absolute Difference ({dim}D)', fontsize=13)
    axes[0].grid(True, alpha=0.3)

    # Relative difference
    rel_diff = (sinkhorn_values - blurred_w2_values) / blurred_w2_values * 100
    axes[1].semilogx(blur_values, rel_diff, 'm-', linewidth=2, marker='s', markersize=4)
    axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Blur (sigma)', fontsize=12)
    axes[1].set_ylabel('Relative Difference (%)', fontsize=12)
    axes[1].set_title(f'Relative Difference ({dim}D)', fontsize=13)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig
