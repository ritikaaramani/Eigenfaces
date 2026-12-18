**NOT FINAL.** Made with temporary np.linalg stubs or in quick mode. Draw no conclusions from these timings or slopes.

## Comparison of the three methods

| Method | Olivetti accuracy | LFW accuracy | Time | Time big-O | Peak memory | Memory big-O | Slope vs d: measured / theory | Slope vs n: measured / theory | Iterations or sweeps |
|---|---|---|---|---|---|---|---|---|---|
| 1 Covariance | 91.7% ± 0.0% | 50.6% ± 0.9% | 2.7482 s | O(nd²) + O(d²k) per iteration | 44.2 MB | O(d²) | 2.80 / 2 (R² 0.999) | 0.06 / 1 (R² 0.493) | not recorded |
| 2 Direct SVD | 91.7% ± 0.0% | 50.6% ± 0.9% | 0.0960 s | O(n²d) per sweep | 6.1 MB | O(nd + n²) | 0.87 / 1 (R² 0.990) | 2.09 / 2 (R² 1.000) | not recorded |
| 3 Snapshot | 91.7% ± 0.0% | 50.6% ± 0.9% | 0.0303 s | O(n²d) + O(n²k) per iteration | 4.3 MB | O(n² + nd) | 0.39 / 1 (R² 0.844) | 2.13 / 2 (R² 1.000) | 1 |

Accuracy: k = 50, Euclidean 1-NN, mean ± std over seeds. Majority baseline: Olivetti 2.5%, LFW 41.2%. Time, memory and iterations: n = 200, d = 1600, k = 50. Memory is what the method allocates beyond X.

## Accuracy at k = 50, all metrics

| Dataset | Metric | Method | Accuracy | Majority baseline | Balanced accuracy |
|---|---|---|---|---|---|
| olivetti | euclidean | 1 Covariance | 91.7% ± 0.0% | 2.5% | - |
| olivetti | euclidean | 2 Direct SVD | 91.7% ± 0.0% | 2.5% | - |
| olivetti | euclidean | 3 Snapshot | 91.7% ± 0.0% | 2.5% | - |
| olivetti | cosine | 1 Covariance | 90.0% ± 1.2% | 2.5% | - |
| olivetti | cosine | 2 Direct SVD | 90.0% ± 1.2% | 2.5% | - |
| olivetti | cosine | 3 Snapshot | 90.0% ± 1.2% | 2.5% | - |
| olivetti | whitened | 1 Covariance | 91.2% ± 0.6% | 2.5% | - |
| olivetti | whitened | 2 Direct SVD | 91.2% ± 0.6% | 2.5% | - |
| olivetti | whitened | 3 Snapshot | 91.2% ± 0.6% | 2.5% | - |
| lfw | euclidean | 1 Covariance | 50.6% ± 0.9% | 41.2% | 41.2% ± 1.9% |
| lfw | euclidean | 2 Direct SVD | 50.6% ± 0.9% | 41.2% | 41.2% ± 1.9% |
| lfw | euclidean | 3 Snapshot | 50.6% ± 0.9% | 41.2% | 41.2% ± 1.9% |
| lfw | cosine | 1 Covariance | 53.1% ± 0.7% | 41.2% | 42.8% ± 0.2% |
| lfw | cosine | 2 Direct SVD | 53.1% ± 0.7% | 41.2% | 42.8% ± 0.2% |
| lfw | cosine | 3 Snapshot | 53.1% ± 0.7% | 41.2% | 42.8% ± 0.2% |
| lfw | whitened | 1 Covariance | 65.5% ± 1.5% | 41.2% | 56.8% ± 0.2% |
| lfw | whitened | 2 Direct SVD | 65.5% ± 1.5% | 41.2% | 56.8% ± 0.2% |
| lfw | whitened | 3 Snapshot | 65.5% ± 1.5% | 41.2% | 56.8% ± 0.2% |

## Sizes that were skipped

None.

## Measured on

Intel(R) Core(TM) Ultra 7 256V, 8 cores, 16.8 GB RAM, Windows 11, Python 3.9.2, BLAS: openblas 0.3.23.dev, 1 thread(s); openblas 0.3.27, 1 thread(s), numpy 1.26.4, scipy 1.13.1, scikit-learn 1.6.1, scikit-image 0.24.0, matplotlib 3.9.4
