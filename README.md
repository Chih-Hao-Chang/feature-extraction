# MNIST Unsupervised Learning Pipeline

A from-scratch implementation of unsupervised learning techniques applied to the MNIST handwritten digit dataset. The pipeline covers dimensionality reduction via PCA, clustering via K-Means, and kernel-based clustering via Kernel K-Means (RBF).

---

## Contents

| File | Description |
|------|-------------|
| `mnist-1.zip` | Compressed dataset — contains `mnist-1.csv` (~117 MB, ~5000 samples) |
| `mnist-unsupervised-pipeline.ipynb` | Jupyter notebook with full pipeline implementation |

---

## Dataset

`mnist-1.csv` is a flat CSV (no header) where:
- **Column 0** — class label (digit 0–9)
- **Columns 1–784** — pixel values for a 28×28 grayscale image (flattened)

Extract before use:

```bash
unzip mnist-1.zip
```

---

## Pipeline Overview

### 1 — PCA (Principal Component Analysis)

A `pca` class is implemented from scratch using NumPy:

1. **Standardisation** — zero-centres the data by subtracting the column means.
2. **Covariance matrix** — computed via `np.cov`.
3. **Eigen-decomposition** — eigenvalues and eigenvectors are sorted in descending order.
4. **Projection** — data is projected onto the top-*k* principal components.

The notebook reduces 784-dimensional images to 10 components and verifies the result by inspecting the covariance structure of the transformed data.

### 2 — K-Means Clustering

A `k_means` function is implemented from scratch:

- Centroids are randomly initialised from *k* unique data points.
- **E-step** — each sample is assigned to its nearest centroid (Euclidean distance).
- **M-step** — centroids are recomputed as the mean of their assigned points.
- Convergence is detected when centroids no longer move; otherwise runs for up to 600 epochs.
- A cumulative distance loss `J` is tracked per epoch.

### 3 — Convergence Analysis

Training loss (sum of distances to nearest centroid) is plotted against epoch number to verify convergence.

### 4 — Elbow Method for Optimal *k*

The dataset is split into a training set (first 4 000 samples) and a validation set (remaining samples). K-Means is run for *k* = 1 to 50, and the validation loss is plotted against *k*. The elbow point (~*k* = 15) is identified as the optimal number of clusters, balancing model complexity against performance.

### 5 — Kernel K-Means (RBF Kernel)

A `cal_RBF` function computes the Radial Basis Function (RBF) kernel matrix:

$$K(x_i, x_j) = \exp\!\left(-\frac{\|x_i - x_j\|^2}{\sigma^2}\right)$$

where σ² is estimated from the mean pairwise squared distance. K-Means is then applied to the kernel matrix (first 500 samples), enabling non-linear cluster boundaries in the original feature space.

---

## Requirements

```
numpy
pandas
matplotlib
```

Install with:

```bash
pip install numpy pandas matplotlib
```

---

## Usage

1. Unzip the dataset into the same directory as the notebook:
   ```bash
   unzip mnist-1.zip
   ```
2. Open the notebook:
   ```bash
   jupyter notebook mnist-unsupervised-pipeline.ipynb
   ```
3. Run all cells in order. Each question (`Q1`–`Q5`) is clearly marked with a comment.

---

## Key Results

| Stage | Output |
|-------|--------|
| PCA (k=10) | 784-dim → 10-dim; covariance matrix of projected data is approximately diagonal |
| K-Means (k=10) | Clusters converge within 600 epochs; loss tracked per epoch |
| Elbow method | Optimal k ≈ 15 on the validation split |
| Kernel K-Means (k=5) | Applied to 500-sample subset using RBF kernel matrix |

---

## Notes

- A global random seed (`seed = 10`) is set for reproducibility; K-Means itself uses `np.random.seed(2024)`.
- The RBF kernel computation runs in O(n²) time. For n = 500 this is manageable; for larger subsets, expect significant runtime.
- Eigenvalues from `np.linalg.eig` may be returned as complex numbers (due to floating-point symmetry errors in the covariance matrix). The notebook handles this by taking the `.real` component where needed.
