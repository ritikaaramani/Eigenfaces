## Comparison of the three methods

| Method | Olivetti accuracy | LFW accuracy | Time | Time big-O | Peak memory | Memory big-O | Slope vs d: measured / theory | Slope vs n: measured / theory |
|---|---|---|---|---|---|---|---|---|
| 1 Covariance | 91.7% ± 0.0% | 49.8% ± 1.6% | 15.3945 s | O(nd²) + O(d²k) per iteration | 275.0 MB | O(d²) | 0.60 / 2 | 0.06 / 1 |
| 2 Direct SVD | 91.7% ± 0.0% | 49.8% ± 1.6% | 84.9687 s | O(n²d) per sweep | 40.0 MB | O(nd + n²) | 1.62 / 1 | 2.96 / 2 |
| 3 Snapshot | 91.7% ± 0.0% | 49.8% ± 1.6% | 4.1499 s | O(n²d) + O(n²k) per iteration | 10.3 MB | O(n² + nd) | 0.28 / 1 | 0.18 / 2 |

Accuracy: k = 50, Euclidean 1-NN, mean ± std over seeds. Time and memory: n = 200, d = 4096. Memory is what the method allocates beyond X.

## Accuracy at k = 50, all metrics

| Dataset | Metric | Method | Accuracy | Majority baseline | Balanced accuracy |
|---|---|---|---|---|---|
| olivetti | euclidean | 1 Covariance | 91.7% ± 0.0% | 2.5% | - |
| olivetti | euclidean | 2 Direct SVD | 91.7% ± 0.0% | 2.5% | - |
| olivetti | euclidean | 3 Snapshot | 91.7% ± 0.0% | 2.5% | - |
| olivetti | cosine | 1 Covariance | 91.4% ± 2.5% | 2.5% | - |
| olivetti | cosine | 2 Direct SVD | 91.4% ± 2.5% | 2.5% | - |
| olivetti | cosine | 3 Snapshot | 91.4% ± 2.5% | 2.5% | - |
| olivetti | whitened | 1 Covariance | 90.8% ± 0.8% | 2.5% | - |
| olivetti | whitened | 2 Direct SVD | 90.8% ± 0.8% | 2.5% | - |
| olivetti | whitened | 3 Snapshot | 90.8% ± 0.8% | 2.5% | - |
| lfw | euclidean | 1 Covariance | 49.8% ± 1.6% | 41.2% | 40.0% ± 2.4% |
| lfw | euclidean | 2 Direct SVD | 49.8% ± 1.6% | 41.2% | 40.0% ± 2.4% |
| lfw | euclidean | 3 Snapshot | 49.8% ± 1.6% | 41.2% | 40.0% ± 2.4% |
| lfw | cosine | 1 Covariance | 52.2% ± 1.6% | 41.2% | 42.6% ± 0.4% |
| lfw | cosine | 2 Direct SVD | 52.2% ± 1.6% | 41.2% | 42.6% ± 0.4% |
| lfw | cosine | 3 Snapshot | 52.2% ± 1.6% | 41.2% | 42.6% ± 0.4% |
| lfw | whitened | 1 Covariance | 65.0% ± 1.4% | 41.2% | 56.5% ± 0.5% |
| lfw | whitened | 2 Direct SVD | 65.0% ± 1.4% | 41.2% | 56.5% ± 0.5% |
| lfw | whitened | 3 Snapshot | 65.0% ± 1.4% | 41.2% | 56.5% ± 0.5% |

## Sizes that were skipped

None.

## Settings

reduced for runtime: 3 seeds (not 5), k up to 50 (not 150), 2 timing repeats (not 5), d sweep to 64 x 64 (not 128 x 128), n sweep to 400 at d = 744 (not 1200 at d = 2914).

## Measured on

cpu: AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD, cores: 8, ram_gb: 25.4, os: Windows 10.0.26300, python: 3.11.0, numpy: 1.26.4, blas_threads: 1, k: 50, stubs_in_use: [], seeds: [0, 1, 2], k_values: [1, 5, 10, 20, 30, 40, 50], settings: reduced for runtime: 3 seeds (not 5), k up to 50 (not 150), 2 timing repeats (not 5), d sweep to 64 x 64 (not 128 x 128), n sweep to 400 at d = 744 (not 1200 at d = 2914), benchmark: full
