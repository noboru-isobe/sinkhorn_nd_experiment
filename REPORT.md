# Sinkhorn Divergence vs Blurred Wasserstein Distance: Multi-dimensional Analysis

## Overview

This experiment compares two methods for computing optimal transport distances:
1. **Sinkhorn OT** (via GeomLoss): Entropic regularization with `debias=False`
2. **Blurred W₂²** (via POT): Exact EMD with Gaussian noise (Monte Carlo)

## Key Finding

**Both methods converge to the same value (true W₂²) as blur → 0.**

| Dimension | blur=0.001 Difference | blur=1.0 Difference |
|-----------|----------------------|--------------------|
| 1D | 8.34e-06 | 0.1407 |
| 2D | 2.16e-05 | 0.2795 |
| 3D | 1.50e-05 | 0.3814 |

## Results

### Convergence Comparison

![Convergence Comparison](results/figures/convergence_comparison.png)

At small blur values, Sinkhorn OT and Blurred W₂² converge to nearly identical values,
confirming that both methods correctly approximate the true Wasserstein distance.

### Difference Analysis

![Difference Plot](results/figures/difference_plot.png)

The difference between the two methods increases with blur,
which is expected since larger regularization causes greater deviation from exact OT.

## Technical Details

### Sinkhorn OT (GeomLoss)
- `loss='sinkhorn'`, `p=2`, `debias=False`
- `backend='multiscale'`, `scaling=0.99`
- Output multiplied by 2 (GeomLoss returns W₂²/2)

### Blurred W₂² (POT)
- Add Gaussian noise with std = 0.5 × blur to both point clouds
- Compute exact EMD using `ot.emd2()` with squared Euclidean cost
- Average over Monte Carlo samples

### Data Generation
- Matches original GeomLoss experiment
- K=5 random intervals: `scale × t + offset` where t ∈ [0,1]
- Extended to 2D/3D by generating each coordinate independently

## Conclusion

The experiment confirms that Sinkhorn OT and Blurred Wasserstein distance
are equivalent formulations at the blur→0 limit, across 1D, 2D, and 3D.
This validates the theoretical connection between entropic regularization
and Gaussian convolution in optimal transport.
