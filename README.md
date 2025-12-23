# Sinkhorn vs Blurred Wasserstein: Multi-dimensional Comparison

This project extends the [GeomLoss blur experiment](https://www.kernel-operations.io/geomloss/_auto_examples/sinkhorn_multiscale/plot_transport_blur.html) to higher dimensions (2D and 3D), comparing **Sinkhorn OT** with **Blurred Wasserstein distance**.

## Key Finding

**Both methods converge to the true W₂² as blur → 0, across all dimensions.**

| Dimension | blur=0.001 Diff | blur=1.0 Diff |
|-----------|-----------------|---------------|
| 1D        | 8.34×10⁻⁶       | 0.14          |
| 2D        | 2.16×10⁻⁵       | 0.28          |
| 3D        | 1.50×10⁻⁵       | 0.38          |

## Results

### Convergence Comparison (1D, 2D, 3D)

![Convergence Comparison](results/figures/convergence_comparison.png)

### Difference Analysis

![Difference Plot](results/figures/difference_plot.png)

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended)
- [uv](https://docs.astral.sh/uv/) package manager

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/sinkhorn_nd_experiment.git
cd sinkhorn_nd_experiment

# Install dependencies with uv
uv sync
```

### Run Experiments

```bash
# Run all dimensions (1D, 2D, 3D)
uv run python experiments/run_all.py

# Run with custom parameters
uv run python experiments/run_all.py \
    --n_samples 1000 \
    --n_noise 100 \
    --n_blur_steps 30 \
    --blur_min 0.001 \
    --blur_max 1.0

# Run individual dimensions
uv run python experiments/run_1d.py
uv run python experiments/run_2d.py
uv run python experiments/run_3d.py
```

### Generate Report

```bash
uv run python experiments/generate_report.py
```

## Methods

### Sinkhorn OT (GeomLoss)

```python
from geomloss import SamplesLoss

loss = SamplesLoss(
    loss="sinkhorn",
    p=2,
    blur=blur,
    scaling=0.99,
    backend="multiscale",
    debias=False  # Raw Sinkhorn OT cost
)
# Note: GeomLoss returns W₂²/2, so multiply by 2
```

### Blurred Wasserstein (POT)

```python
import ot
import numpy as np

def blurred_wasserstein2_squared(x, y, blur, n_noise=100):
    """Monte Carlo approximation of blurred W₂²."""
    distances = []
    noise_std = 0.5 * blur

    for _ in range(n_noise):
        x_noisy = x + np.random.randn(*x.shape) * noise_std
        y_noisy = y + np.random.randn(*y.shape) * noise_std

        M = ot.dist(x_noisy, y_noisy, metric='sqeuclidean')
        a, b = np.ones(len(x)) / len(x), np.ones(len(y)) / len(y)
        W2_sq = ot.emd2(a, b, M)
        distances.append(W2_sq)

    return np.mean(distances)
```

## Project Structure

```
sinkhorn_nd_experiment/
├── src/
│   ├── data_generation.py   # Random measure generation
│   ├── sinkhorn.py          # Sinkhorn divergence (GeomLoss)
│   ├── wasserstein.py       # Exact EMD (POT)
│   └── visualization.py     # Plotting functions
├── experiments/
│   ├── run_1d.py            # 1D experiment
│   ├── run_2d.py            # 2D experiment
│   ├── run_3d.py            # 3D experiment
│   ├── run_all.py           # Run all dimensions
│   └── generate_report.py   # Generate report
├── results/
│   ├── figures/             # Generated plots
│   └── data/                # CSV results
├── pyproject.toml           # Dependencies (uv)
└── REPORT.md                # Detailed experiment report
```

## Dependencies

- [GeomLoss](https://www.kernel-operations.io/geomloss/) - Sinkhorn divergence
- [POT](https://pythonot.github.io/) - Exact EMD solver
- [PyTorch](https://pytorch.org/) - GPU acceleration
- [KeOps](https://www.kernel-operations.io/keops/) - Efficient kernel operations

## References

- Original experiment: [GeomLoss - Scalable Sinkhorn Divergences](https://www.kernel-operations.io/geomloss/_auto_examples/sinkhorn_multiscale/plot_transport_blur.html)
- [Feydy et al., "Interpolating between Optimal Transport and MMD using Sinkhorn Divergences" (2019)](https://arxiv.org/abs/1810.08278)
- [Computational Optimal Transport](https://optimaltransport.github.io/)

## License

MIT License
