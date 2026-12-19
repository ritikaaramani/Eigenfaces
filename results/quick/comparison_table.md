**NOT FINAL.** Made with temporary stubs or in quick mode.

## Comparison of the three methods

| Method | Olivetti accuracy | LFW accuracy | Time | Peak memory | Slope vs d: measured / theory | Slope vs n: measured / theory |
|---|---|---|---|---|---|---|
| 1 Covariance | 91.7% ± 0.0% | 50.6% ± 0.9% | 0.8288 s | 44.2 MB | 2.64 / 2 | -0.04 / 1 |
| 2 Direct SVD | 91.7% ± 0.0% | 50.6% ± 0.9% | 0.0356 s | 6.1 MB | 0.82 / 1 | 1.79 / 2 |
| 3 Snapshot | 91.7% ± 0.0% | 50.6% ± 0.9% | 0.0094 s | 4.3 MB | 0.32 / 1 | 2.04 / 2 |

Accuracy: k = 50, Euclidean 1-NN, mean ± std over seeds. Time and memory: n = 200, d = 1600. Memory is what the method allocates beyond X.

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

cpu: Intel64 Family 6 Model 189 Stepping 1, GenuineIntel, cores: 8, ram_gb: 16.8, os: Windows 10.0.26100, python: 3.9.2, numpy: 1.26.4, blas_threads: 1, k: 50, stubs_in_use: ['A: subspace iteration', 'A: Method 1 (covariance PCA)', 'B: Method 2 (direct SVD PCA)'], benchmark: short
