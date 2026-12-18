# Face Recognition with Eigenfaces

The same PCA computed three ways, used in one face-recognition pipeline, and compared
on accuracy, time, memory and numerical stability.

| Method | Idea | Owner | Status |
|---|---|---|---|
| 1 Covariance | eigenvectors of C = XᵀX/(n−1), d × d | A | **temporary stub** |
| 2 Direct SVD | one-sided Jacobi SVD of X | B | **temporary stub** |
| 3 Snapshot | eigenvectors of G = XXᵀ, n × n, mapped back | C | done, but uses A's solver (**stub**) |

While any stub is in use, every table and plot is marked **NOT FINAL**. To see what is
still missing, run `python tests/check_handoff.py`.

## Setup

Python 3.9, in this folder (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activate script, skip it and write `.venv\Scripts\python`
instead of `python` in every command below.

The first run downloads Olivetti and LFW (about 200 MB) into `scikit_learn_data` in
your home folder. If a download fails the program stops; it never uses substitute data.

## Commands

| What | Command |
|---|---|
| Demo | `python -m streamlit run demo.py` |
| Quick check of everything | `python run_all.py --quick` (saves in `results/quick/`) |
| Full run | `python run_all.py` (saves in `results/`) |
| Tests | `python -m pytest tests` |
| Check A's and B's code | `python tests/check_handoff.py` |

## Adding A's and B's code

### Step 1: add the files

| Owner | New file | Function |
|---|---|---|
| A | `eigenfaces/subspace.py` | `top_k_eigh(A, k, tol, max_iter) -> (vals, vecs, n_iter, residuals)` |
| A | `eigenfaces/covariance.py` | `pca_covariance(X, k) -> (mu, W, lam)` |
| B | `eigenfaces/jacobi_svd.py` | B's own SVD function |
| B | `eigenfaces/direct_svd.py` | `pca_svd(X, k) -> (mu, W, lam)` |

Rules for these files:

- No `np.linalg`, scipy or sklearn. For a norm, use `np.sqrt(np.sum(x * x))`.
- No `np.sign`: `np.sign(0)` is 0, which breaks Jacobi. Use `1.0 if x >= 0 else -1.0`.
- Return `vals` and `lam` largest first. `lam` is σ²/(n−1). Keep the dtype of the input.
- Drop components that are only rounding error, and call `warn_if_fewer(kept, k)`.
  Method 1: keep λᵢ > eps·λ₁. Method 2: keep σᵢ > max(n, d)·eps·σ₁.
- The solver must never use more than n vectors (k + p ≤ n), and must stop when
  `residuals <= config.residual_limits(vals, tol, A.dtype)` for all k pairs.
- **Do not import `interfaces`** in these files (circular import). Use `shared`.

Each PCA method records its timing and iterations for the benchmark:

```python
from . import config
from .data import center
from .shared import record_iterations, stage, warn_if_fewer
from .subspace import top_k_eigh            # Method 1 only

def pca_covariance(X, k):
    mu, Xc = center(X)
    with stage("form"):
        ...                                 # build C
    with stage("solve"):
        ...                                 # ask for at most min(k, n - 1, d) pairs
    record_iterations(n_iter)               # Method 2: the number of sweeps
    ...
    return mu, W, lam
```

Method 2 only needs `stage("solve")`, because it forms no matrix.

### Step 2: change the SWAP lines

At the bottom of `eigenfaces/interfaces.py`, replace each whole line with the import
written beside it:

```python
from .subspace import top_k_eigh
from .covariance import pca_covariance
from .direct_svd import pca_svd
```

You can do one at a time. Nothing else needs to change.

### Step 3: check it

```powershell
python tests/check_handoff.py
python -m pytest tests
```

The first command must end with `READY`. If it doesn't, each `FAIL` line says what is
wrong. Send that text to the owner.

### Step 4: rehearse

```powershell
python run_all.py --quick
```

It should say nothing about stubs. Look at how long the fits take before starting Step 5.

### Step 5: the final run

1. Plug in the laptop, close other programs and restart if you can. Free memory decides
   which sizes Method 1 can run: d = 16384 needs about 4.4 GB, and the limit is 60% of
   free RAM. Skipped sizes are listed in the table.
2. Turn off sleep in the Windows power settings.
3. Run `python run_all.py`.
4. It must end with `No stubs in use, full run: these results are final.` Check that
   no file in `results/` says NOT FINAL.
5. Check that the accuracy step prints `Curves overlap` for both datasets. If it prints
   `FLAG`, the methods disagree, so there is a bug.

**The final run may take hours.** The slowest part is fitting at k = 150 in "Accuracy
against k". Convergence depends on λₖ₊ₚ₊₁/λₖ. From the real eigenvalues, with p = 10
extra vectors, we estimate about 180 iterations per fit at k = 150, and the 160 × 160
Jacobi solve took about 4.5 s on a random matrix (less once nearly diagonal). With
p = 50 the estimate drops to about 35 to 45 iterations. Try both in Step 4. If it is
still too slow, remove 150 (and 100) from `K_VALUES` in `config.py`. Keep 50.

The steps that fit every component (some unit tests, "Eigenfaces and orthogonality" and
"1/sigma amplification") will be slow too: on LFW they solve a 901 × 901 problem with
the hand-written Jacobi solver, including in quick mode.

## Reading the results

- **Headline accuracy is always at k = 50**, fixed before looking at results. Where an
  accuracy curve peaks is only a trend: it was read off test accuracy, not tuned on
  separate data.
- On LFW, always compare with the majority baseline: 41% of the images are one person.
  Balanced accuracy, the average of each person's own accuracy, is reported too.
- Olivetti is natively 64 × 64. Larger sizes are upsampled and used only for timing.
- Theoretical slopes are 2, 1, 1 against d and 1, 2, 2 against n for Methods 1, 2, 3.
  They describe the work per iteration or sweep at large sizes. The measured slope can
  differ because iteration counts change with size, and because at small d the fixed
  n × n solve flattens the snapshot slope. `slopes.csv` has each part separately.
- All methods use one BLAS thread. `environment.json` records the CPU, RAM, thread
  count and library versions.
- Memory comes from `tracemalloc`, which counts NumPy arrays. It cannot see workspace
  inside LAPACK, so it is too low for the `np.linalg` stubs. Hand-written code has no
  such hidden workspace.

## Files

```
eigenfaces/   config.py       all shared settings
              data.py         loading, resizing, splits, centring
              qr.py           Householder QR
              jacobi_eig.py   Jacobi eigenvalue algorithm
              lsfit.py        least-squares slope fit
              snapshot.py     Method 3
              recognition.py  projection, distances, 1-NN
              shared.py       helpers for every PCA method
              interfaces.py   the shared functions, stubs and SWAP lines
experiments/  accuracy_vs_k.py  robustness.py  amplification.py
              benchmark.py      make_table.py  common.py
tests/        unit tests, and check_handoff.py
demo.py       run_all.py
```

## Sources

- Olivetti faces: AT&T Laboratories Cambridge, loaded with `sklearn.datasets`.
- LFW: Huang et al., "Labeled Faces in the Wild", 2007, loaded with `sklearn.datasets`.
- Snapshot PCA and eigenfaces: Sirovich and Kirby, 1987; Turk and Pentland, 1991.
- Libraries are used only for loading data, resizing, plotting, the demo and
  measurement, and in `tests/` for reference answers. See `AI_USE_LOG.md` for AI use.
