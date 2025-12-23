"""
Sinkhorn divergence computation using GeomLoss.
"""
import torch
import numpy as np
from geomloss import SamplesLoss
from typing import Union


def compute_sinkhorn_divergence(
    x: Union[np.ndarray, torch.Tensor],
    y: Union[np.ndarray, torch.Tensor],
    blur: float,
    p: int = 2,
    scaling: float = 0.99,
    backend: str = "multiscale",
    device: str = "cuda",
    debias: bool = True,
) -> float:
    """
    Compute Sinkhorn divergence between two point clouds using GeomLoss.

    Parameters
    ----------
    x : np.ndarray or torch.Tensor
        First point cloud of shape (N, D).
    y : np.ndarray or torch.Tensor
        Second point cloud of shape (M, D).
    blur : float
        Blur parameter (standard deviation sigma).
        For p=2, epsilon = blur^2.
    p : int
        Power for the ground cost (default: 2 for squared Euclidean).
    scaling : float
        Epsilon-scaling ratio (default: 0.99 for high accuracy).
    backend : str
        Computation backend ("multiscale", "online", or "tensorized").
    device : str
        Device to use ("cuda" or "cpu").

    Returns
    -------
    float
        Sinkhorn divergence value.
    """
    # Convert to torch tensors if needed
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).float()
    if isinstance(y, np.ndarray):
        y = torch.from_numpy(y).float()

    # Move to device
    if device == "cuda" and torch.cuda.is_available():
        x = x.cuda()
        y = y.cuda()
    else:
        x = x.cpu()
        y = y.cpu()

    # Create loss function
    loss = SamplesLoss(
        loss="sinkhorn",
        p=p,
        blur=blur,
        scaling=scaling,
        backend=backend,
        debias=debias,
    )

    # Compute divergence
    # Note: GeomLoss returns W2^2 / 2, so we multiply by 2
    with torch.no_grad():
        div = loss(x, y)

    return div.item() * 2


def compute_sinkhorn_for_blur_range(
    x: np.ndarray,
    y: np.ndarray,
    blur_values: np.ndarray,
    p: int = 2,
    scaling: float = 0.99,
    backend: str = "multiscale",
    device: str = "cuda",
) -> np.ndarray:
    """
    Compute Sinkhorn divergence for a range of blur values.

    Parameters
    ----------
    x : np.ndarray
        First point cloud of shape (N, D).
    y : np.ndarray
        Second point cloud of shape (M, D).
    blur_values : np.ndarray
        Array of blur values to test.
    p : int
        Power for the ground cost.
    scaling : float
        Epsilon-scaling ratio.
    backend : str
        Computation backend.
    device : str
        Device to use.

    Returns
    -------
    np.ndarray
        Array of Sinkhorn divergence values for each blur.
    """
    results = []
    for blur in blur_values:
        div = compute_sinkhorn_divergence(
            x, y, blur, p=p, scaling=scaling, backend=backend, device=device
        )
        results.append(div)
    return np.array(results)
