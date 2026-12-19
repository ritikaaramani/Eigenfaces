# Eigenfaces Project: Full Walkthrough

This document goes through everything built so far and explains why each piece works
the way it does. Use it to prepare for the viva, to review the code, or to get a new
teammate up to speed. For Person C's maths in full (derivations, costs, viva
answers), see `DERIVATIONS_C.md`.

> **Status: NOT FINAL.** Parts C and D are complete. Parts A (subspace iteration and
> Method 1) and B (one-sided Jacobi SVD and Method 2) are still covered by temporary
> `np.linalg` stubs. Every number in this document comes from a run that used those
> stubs, so it shows that the pipeline works, but it is not a result we can report.
> Section 12 lists what is still missing.

---

## Contents

1. [What the project is](#1-what-the-project-is)
2. [Repository layout](#2-repository-layout)
3. [Commit history](#3-commit-history)
4. [Shared settings (`config.py`)](#4-shared-settings-configpy)
5. [The numerical core: Householder QR and Jacobi](#5-the-numerical-core-householder-qr-and-jacobi)
6. [Data: loading, splits and centring](#6-data-loading-splits-and-centring)
7. [The three PCA methods and the shared interface](#7-the-three-pca-methods-and-the-shared-interface)
8. [Recognition: projection, distances and 1-NN](#8-recognition-projection-distances-and-1-nn)
9. [Experiments](#9-experiments)
10. [Benchmark, slope fitting and the comparison table](#10-benchmark-slope-fitting-and-the-comparison-table)
11. [Delivery: demo, `run_all`, hand-off checker](#11-delivery-demo-run_all-hand-off-checker)
12. [What's left before submission](#12-whats-left-before-submission)
13. [Tests](#13-tests)
14. [Design decisions, and who made them](#14-design-decisions-and-who-made-them)
15. [Likely viva questions](#15-likely-viva-questions)

---

## 1. What the project is

**Goal:** compute PCA ("eigenfaces") three different ways, use each one in the same
face-recognition pipeline, and compare them on accuracy, time, memory and
numerical stability.

| Method | What it decomposes | Matrix size | Owner | Status |
|---|---|---|---|---|
| 1 Covariance | eigenvectors of C = XᵀX / (n−1) | d × d | A | temporary stub |
| 2 Direct SVD | one-sided Jacobi SVD of X itself | n × d (never squared) | B | temporary stub |
| 3 Snapshot | eigenvectors of G = XXᵀ, mapped back to pixel space | n × n | C | done (calls A's solver, currently a stub) |

Here n is the number of training images and d the number of pixels. For faces
d ≫ n (Olivetti: d = 4096, n = 280), which is why the snapshot trick matters.

**Hard rule:** the linear algebra is written by hand in NumPy. `np.linalg`, scipy and
sklearn may be used only to load data and, in `tests/`, to produce reference answers.
`np.sign` is banned in the solvers, because `np.sign(0) == 0` breaks both Householder
and Jacobi (see §5).

**Pipeline:**

```
load faces → per-person train/test split → centre with the TRAINING mean
  → PCA (method 1, 2 or 3) → W (d × k eigenfaces), λ (variances)
  → project: z = Wᵀ(x − μ) → 1-nearest-neighbour in z-space
      (euclidean / cosine / whitened) → accuracy
```

---

## 2. Repository layout

```
eigenfaces/
  config.py        all shared settings: seeds, splits, k values, tolerances
  qr.py            Householder QR (D)
  jacobi_eig.py    Jacobi eigenvalue algorithm for small symmetric matrices (C)
  data.py          loading, resizing, splits, centring (C)
  shared.py        helpers every PCA method uses: timing stages, warnings
  interfaces.py    the shared functions, the temporary stubs, the SWAP lines,
                   and the USING_STUBS flag
  snapshot.py      Method 3: pca_fit only (C)
  recognition.py   projection, distances, 1-NN, accuracy (C)
  lsfit.py         least-squares log-log slope fit via QR (D)
experiments/
  common.py        saving CSVs/plots, quick mode, shared plot colours
  accuracy_vs_k.py accuracy against k, every method × metric × dataset (C)
  robustness.py    accuracy when test images are damaged (C)
  amplification.py 1/σ error amplification in snapshot PCA, the synthetic
                   test matrix, and the eigenfaces picture (C)
  benchmark.py     time and memory as d and n grow (D)
  make_table.py    comparison table, slopes and scaling plots (D)
tests/             unit tests (45 test functions, 50 test cases) and check_handoff.py (D)
demo.py            Streamlit live demo (D)
run_all.py         regenerates every result with one command (D)
results/           output of the last full (stubbed) run, made before the simplifications
results/quick/     output of the last --quick run
README.md          setup, commands, hand-off steps
DERIVATIONS_C.md   Person C's hand derivations and viva notes
BASELINE_NUMBERS.txt  quick-mode numbers from before C's code was simplified
BASELINE_NUMBERS_D.txt  QR, slope-fit, table and benchmark numbers from before D's
                   code was simplified
AI_USE_LOG.md      what the AI wrote and what people decided
Eigenfaces_Project_Architecture.pdf   the team's original design document
```

---

## 3. Commit history

On `main`, eight commits, each one a self-contained stage:

| # | Commit | What it added |
|---|---|---|
| 1 | `251ac7c` | Project setup: `config.py`, pinned `requirements.txt`, `.gitignore`, the architecture PDF |
| 2 | `bdeaa48` | Householder QR and the Jacobi eigenvalue solver, with tests |
| 3 | `8d35584` | Data loading, per-person splits, leakage checks, centring, sample face grids |
| 4 | `6bc0e88` | Snapshot PCA (Method 3), `shared.py`, `interfaces.py` with temporary stubs |
| 5 | `42bf123` | Projection, three distance metrics, 1-NN, accuracy and balanced accuracy |
| 6 | `3b126ce` | Accuracy-vs-k, robustness and 1/σ amplification experiments (NOT FINAL) |
| 7 | `8527259` | Log-log slope fit, benchmark harness, comparison table and plots (NOT FINAL) |
| 8 | `7b747cd` | Streamlit demo, `run_all.py`, hand-off checker, README, AI use log |

On branch `simplify-c`, Person C's files were rewritten to be as simple as possible,
one commit per file (`C: simplify ...`). Commits before and after record the baseline
numbers, the regenerated quick results, `DERIVATIONS_C.md`, and the AI-log entry.
The quick-mode accuracy, robustness and amplification numbers are **identical**
before and after (see `BASELINE_NUMBERS.txt`). It was merged into `main` (PR #1).

On branch `simplify-d`, Person D's files were rewritten the same way (`D: simplify
...`), after recording `BASELINE_NUMBERS_D.txt`. QR and the slope fit agree with the
baseline to rounding level (1e-15 and 1e-14), the table accuracies are identical and
the quick benchmark ran the same sizes. It is open as PR #2 and not merged yet.

---

## 4. Shared settings (`config.py`)

Everything the team has to agree on lives in one file, so no two methods can quietly
use different settings.

| Setting | Value | Why |
|---|---|---|
| `SEEDS` | 0–4 | every result is mean ± std over 5 splits |
| `TEST_FRACTION` | 0.3 | taken **per person**, so everyone is in both parts |
| `LFW_MIN_FACES` | 70 | keeps 7 people with enough images to split |
| `LFW_RESIZE` | 0.5 | sklearn's default; 62 × 47, d = 2914 |
| `K_VALUES` | 1, 2, 5, 10, 20, 30, 50, 75, 100, 150 | accuracy curve |
| `HEADLINE_K` | 50 | **fixed in advance**, not picked from test accuracy |
| `METRICS` | euclidean, cosine, whitened | |
| `SCALING_SIDES` | 16 … 128 | d sweep; above 64 is upsampled (timing only) |
| `BLAS_THREADS` | 1 | so measured slopes reflect the algorithm, not threading |
| `MEMORY_FRACTION` | 0.6 | skip sizes needing more than 60% of free RAM |
| `TOL`, `MAX_ITER` | 1e-10, 1000 | one stopping rule for every eigensolver |
| `JACOBI_TOL` | 1e-12 | tighter than `TOL`, so the inner solve is never the bottleneck |

### The shared stopping rule: `residual_limits`

Every eigensolver stops when, for each pair, the relative residual
‖Avᵢ − λᵢvᵢ‖ / |λᵢ| is at most

```
max(tol, RESIDUAL_FLOOR · eps · λ₁ / λᵢ)
```

**Why the floor:** just computing Av in floating point leaves an error of about
eps·λ₁, however good v is. Divided by λᵢ, that is eps·λ₁/λᵢ. For small trailing
eigenvalues, asking for 1e-10 can never be met, and the solver would just run to
`MAX_ITER`. The floor (factor 10) makes the target achievable. For λᵢ ≤ 0 the limit is
infinite, since such a pair is pure rounding error.

---

## 5. The numerical core: Householder QR and Jacobi

### 5.1 Householder QR (`qr.py`, owner D, 46 lines)

Factors Z (m × p, m ≥ p) as Z = QR, with thin Q (m × p) and upper-triangular R. It is
used by A's subspace iteration (to re-orthonormalise), by `lsfit.py`, and to build the
synthetic test matrix in `amplification.py`. Two plain functions:

- **`householder_qr(Z)`** makes R. For each column j it takes x, the part on and below
  the diagonal, and the mirror H = I − 2vvᵀ (‖v‖ = 1) that sends x onto a multiple of
  e₁. Then H_p ⋯ H₁ Z = R, so Z = (H₁ ⋯ H_p) R = QR.
- **`build_q(mirrors, m, dtype)`** makes Q = H₁ ⋯ H_p times the first p columns of I.
  The product acts right to left, so H_p is applied first (`reversed`).

Details that matter:

- **Sign choice without `np.sign`:** v = x + s‖x‖e₁ with `s = 1.0 if x[0] >= 0 else
  -1.0`. That adds two numbers of the same sign, so no digits are lost to
  cancellation. `np.sign(0) = 0` would give v = x, which reflects x to −x and creates
  no zeros. A test shows this on x = (0, 3, 4).
- **Zero column:** ‖x‖ = 0 means there is nothing to zero out, so H = I. This also
  avoids dividing by vᵀv = 0.
- **Never form H:** HB = B − 2v(vᵀB) costs O(mp) per column, whereas the m × m
  matrix would cost O(m²p).
- The entries below the diagonal are set to exactly 0 (rounding leaves about 1e-16).
- **dtype is preserved** (float32 stays float32).

Dropped on purpose for simplicity: the old scaling of x by its largest entry (so
values around 1e-200 now underflow and count as a zero column, which cannot happen
with face data) and the input checks.

Cost: O(mp²) time, O(mp) memory.

### 5.2 Jacobi eigenvalue algorithm (`jacobi_eig.py`, owner C, 67 lines)

Solves T = V diag(λ) Vᵀ for a small symmetric matrix: the (k+p) × (k+p) Rayleigh–Ritz
problem inside A's subspace iteration. Three plain functions:

- **`off_norm(T)`**: √(sum of squared off-diagonal entries).
- **`rotate(T, V, p, q)`**: one rotation that zeroes T[p,q].
  τ = (T_qq − T_pp)/(2T_pq), t = sgn(τ)/(|τ| + √(1+τ²)), c = 1/√(1+t²), s = t·c.
  It then rotates columns p, q of T, rows p, q of T and columns p, q of V, written
  out as three explicit 2-line blocks, and sets T[p,q] = T[q,p] = 0.
- **`jacobi_eigh(T, tol, max_sweeps)`**: copies T, starts V = I, and sweeps over
  all pairs p < q until off(T) < tol·‖T‖_F. It then sorts largest first and returns
  (vals, V).

Why it works: a rotation keeps ‖T‖_F but moves 2T_pq² onto the diagonal, so
off(JᵀTJ)² = off(T)² − 2T_pq². The smaller root keeps |θ| ≤ 45°. The full derivation
is in `DERIVATIONS_C.md` §2.

The only safety details kept, each mathematically motivated:

- **`sgn(0) = +1`** (`1.0 if tau >= 0 else -1.0`). With equal diagonal entries
  τ = 0 and a 45° rotation is needed; `np.sign(0) = 0` would give no rotation.
- **tol is raised to machine eps** if smaller, because no precision can get below
  its own rounding error. This matters for float32.
- **Pairs with |T_pq| ≤ eps·‖T‖_F are skipped**, since they are already at rounding
  level.

The old scaling-by-max, symmetry check and non-convergence warning were removed.

Cost: O(p³) per sweep, usually 5–10 sweeps. Memory O(p²).

---

## 6. Data: loading, splits and centring

(`data.py`, owner C, 154 lines)

**A dataset is a `SimpleNamespace`**, a plain box of named fields: `name`, `images`
(n × h × w), `X` (n × d), `labels`, `people`, `native_shape`. D's demo and benchmark
use `faces.X`, `faces.images` and so on, so this keeps them working without a class.

### Loading

- **`load_olivetti()`:** 40 people × 10 images, 64 × 64, so d = 4096 and n = 400.
- **`load_lfw()`:** people with ≥ 70 images, resized to 62 × 47, so d = 2914. That
  leaves 7 people and 1288 images, and it is **imbalanced**: George W Bush is 41% of
  the images.
- sklearn already scales pixels to [0, 1]. If a download fails, the error is simply
  raised; there is no substitute data.

### Resizing

`resize_faces(faces, shape)` uses skimage with `anti_aliasing=True`. Sizes above the
native 64 × 64 are **upsampled**: more pixels but no new information.
`require_valid_for_accuracy(faces)` refuses upsampled data, so it can be used only for
timing.

### Splits

`split_per_person(labels, seed)` shuffles each person's rows with
`np.random.default_rng(seed)`, puts `round(0.3 · count)` in test, and keeps at least
1 in test and 1 in train. `check_split(labels, train, test)` makes three checks
with plain `if … raise`:

1. no row is in both train and test;
2. every row is used exactly once;
3. every person is in both parts.

`checked_split(faces, seed)` makes the split and then checks it; every experiment
uses it. The splits are identical, row for row, to those of the earlier code.

### Majority baseline

The accuracy of always guessing the most common training person: 2.5% on Olivetti
and 41.2% on LFW. Every LFW accuracy must be read against it.

### Centring

`center(X)` returns (μ, X − μ). **It is called on training rows only**, and test faces
are centred with the same μ. Centred rows sum to zero, so the rank is at most n − 1.
B's `pca_svd` can import it.

`python -m eigenfaces.data [out]` prints n, d, the number of people, the split sizes
and the majority baseline for each dataset, and saves `samples_olivetti.png` and
`samples_lfw.png`: 6 faces of each of the first 4 people, one person per row.

---

## 7. The three PCA methods and the shared interface

### 7.1 The interface (`interfaces.py`, `shared.py`)

Two signatures that everyone agreed on:

```python
top_k_eigh(A, k, tol, max_iter) -> (vals, vecs, n_iter, residuals)   # owner A
pca_fit(X, k) -> (mu, W, lam)                                        # every method
```

- `W` is d × r with **r ≤ k**. Components destroyed by rounding are dropped with a
  `FewerComponentsWarning`, so callers always take r from `W.shape[1]`.
- `lam` is σ²/(n−1), largest first. dtype matches the input.

**Temporary stubs:** `_stub_top_k_eigh`, `_stub_pca_covariance` and `_stub_pca_svd`
use `np.linalg` and emit a `TemporaryStubWarning`. At the bottom of the file are
three **SWAP lines**:

```python
top_k_eigh = _stub_top_k_eigh          # SWAP: from .subspace import top_k_eigh
pca_covariance = _stub_pca_covariance  # SWAP: from .covariance import pca_covariance
pca_svd = _stub_pca_svd                # SWAP: from .direct_svd import pca_svd
```

Changing one line swaps in the real code.

- **`stubs_in_use()`** lists the stubs still active. D's demo, benchmark, `run_all`
  and `common.py` use it.
- **`USING_STUBS`** is a single True/False flag derived from it. C's experiments use
  it to add " (NOT FINAL: stubs)" to their plot titles.

`shared.py` imports nothing else from the package, so A's and B's files can import it
without a circular import. It provides `stage("form")` / `stage("solve")` (timing for
the benchmark), `record_iterations(n)` and `warn_if_fewer(kept, k)`.

### 7.2 Method 3: snapshot PCA (`snapshot.py`, owner C, 44 lines)

The file holds only `pca_fit(X, k)`:

1. `mu, Xc = center(X)`.
2. `G = Xc @ Xc.T`, the n × n matrix (inside `stage("form")`).
3. `k = min(k, n − 1)`, because centred data has rank ≤ n − 1.
4. `interfaces.top_k_eigh(G, k, config.TOL, config.MAX_ITER)`. This is A's shared
   solver, the same one Method 1 uses, inside `stage("solve")`. Then
   `record_iterations(n_iter)`.
5. σ = √max(vals, 0), since a negative eigenvalue of a PSD matrix is rounding error.
6. **Keep only σ > √eps · σ₁.** Forming G squares the condition number, so smaller σ
   are rounding noise and 1/σ would blow it up. Then `warn_if_fewer`.
7. `W = Xc.T @ V / sigma` (back-projection u = Xcᵀv/σ), and `lam = sigma**2 / (n − 1)`.

**W is deliberately not re-orthonormalised.** The 1/σ error that remains in the
trailing columns is what `experiments/amplification.py` measures. The derivation
(Xcᵀ applied to Gv = σ²v, ‖Xcᵀv‖ = σ, error ≈ eps·(σ₁/σᵢ)²) is in `DERIVATIONS_C.md` §3.

The synthetic test matrix, the orthogonality printout and the eigenfaces picture
used to live in `snapshot.py`. They are now in `experiments/amplification.py`. The
`python -m eigenfaces.snapshot` command no longer exists.

### 7.3 Methods 1 and 2 (stubbed; what A and B must deliver)

| | Method 1 (A) | Method 2 (B) |
|---|---|---|
| Files | `subspace.py` (`top_k_eigh`), `covariance.py` (`pca_covariance`) | `jacobi_svd.py`, `direct_svd.py` (`pca_svd`) |
| Forms | C = XcᵀXc/(n−1), d × d | nothing: works on Xc directly |
| Keep rule | λᵢ > eps·λ₁ | σᵢ > max(n, d)·eps·σ₁ |
| Stages | `form` + `solve` | `solve` only |
| Records | iterations | sweeps |

Rules for their code: no `np.linalg`/scipy/sklearn; no `np.sign`; largest first; keep
dtype; never more than n vectors in the subspace (k + p ≤ n); stop via
`config.residual_limits`; import from `shared`, not `interfaces`.

---

## 8. Recognition: projection, distances and 1-NN

(`recognition.py`, owner C, 63 lines: nine short functions)

| Function | What it computes |
|---|---|
| `project(X, mu, W)` | z = (X − μ)W, a k-number code per face |
| `euclidean(A, B)` | all ‖a − b‖ via ‖a‖² + ‖b‖² − 2aᵀb in three named lines, clipped at 0 before √ |
| `cosine(A, B)` | 1 − aᵀb/(‖a‖‖b‖); a zero norm is replaced by 1, so a zero code gets distance 1, never NaN |
| `whitened(A, B, lam)` | Euclidean after dividing coordinate i by √λᵢ (Mahalanobis in eigenspace) |
| `distances(A, B, metric, lam)` | picks one of the three: euclidean, cosine, otherwise whitened |
| `predict_1nn(query, gallery, labels, metric, lam)` | label of the closest gallery code (`argmin` per row) |
| `nearest_matches(query, gallery, metric, lam, m)` | the m closest gallery codes and their distances (used by the demo) |
| `accuracy(y_true, y_pred)` | correct / total |
| `balanced_accuracy(y_true, y_pred)` | mean of each person's own accuracy |

There are no input checks. Tests compare the code with a hand-made 4-point example and
with sklearn's `KNeighborsClassifier`, and check that a zero vector gives no NaN.

---

## 9. Experiments

All C experiments use the shared `experiments/common.py` for:

- `start(quick)`;
- `load_datasets()`, which refuses upsampled data;
- `results_dir()`, so `--quick` writes to `results/quick/`;
- `mean_std`;
- `save_csv`, which adds the `final` column that D's `make_table.py` reads.

Plot titles get " (NOT FINAL: stubs)" while `USING_STUBS` is True.

### 9.1 Accuracy against k (`accuracy_vs_k.py`, 129 lines)

For each dataset, seed and method: split, fit **once** at max(k), project, then for
every k take the first k columns and run 1-NN with each metric. Each CSV row holds
dataset, seed, method, metric, k, accuracy, balanced_accuracy and baseline.

The script prints a table of mean accuracy per method and the headline at k = 50.
`check_overlap(name, rows)` prints `Curves overlap.` or `FLAG` if any two methods'
mean accuracies differ by more than 0.5%. The plot `accuracy_vs_k.png` has one row of
panels per dataset and one panel per metric, with the 3 methods overlaid and the
majority baseline dotted.

Snapshot-method means over 5 seeds, from the last full stubbed run in `results/`
(**NOT FINAL**):

| k | Olivetti eucl. | Olivetti whitened | LFW eucl. | LFW cosine | LFW whitened |
|---|---|---|---|---|---|
| 5 | 73.2% | 72.5% | 29.9% | 30.2% | 30.3% |
| 20 | 90.8% | **93.7%** | 46.1% | 47.6% | 55.0% |
| 50 | 92.3% | 91.0% | 49.9% | 52.2% | 64.1% |
| 100 | 93.5% | 87.0% | 51.4% | 54.6% | 63.6% |
| 150 | 93.0% | 82.0% | 51.7% | 55.6% | 62.7% |

That full run was made with the earlier code. The simplified code reproduces the
quick-mode numbers exactly (2 seeds, k = 5, 20, 50: e.g. Olivetti 91.7%, LFW
whitened 65.5% at k = 50).

Trends (not conclusions):

- Olivetti saturates around 90% by k ≈ 20–30.
- **Whitening helps a lot on LFW** (+14 points at k = 50) but **gets worse on
  Olivetti as k grows**, because it scales up the low-variance, noisy components.
- Plain LFW Euclidean accuracy (~50%) is only ~9 points above the 41% majority
  baseline, which is why balanced accuracy is reported too.
- The headline is k = 50 because it was fixed in advance. Where each curve peaks is
  read off test data, so it is a trend, not a tuned result.

### 9.2 Robustness (`robustness.py`, 155 lines)

Train on clean images, then damage **only the test images**. Method 3 only, at
k = 50.

| Function | Damage | Severities |
|---|---|---|
| `add_noise(images, sigma, rng)` | add Gaussian noise, clip to [0, 1] | σ = 0 … 0.4 |
| `add_occlusion(images, fraction, rng)` | one black rectangle covering that fraction of the area, random position (a plain loop over images) | 0 … 0.4 |
| `change_lighting(images, strength, rng)` | multiply by a left-to-right ramp from 1−s to 1+s, side chosen at random | 0 … 1.0 |

`corrupt(images, kind, severity, seed)` creates `np.random.default_rng(seed)`, so
the same random pattern is used at every severity, and calls one of the three.
`SEVERITIES` and `corrupt` are also used by the demo. Outputs are `robustness.csv`,
`robustness.png` (one row of panels per dataset, one panel per kind of damage) and
`corruption_examples.png`.

Findings at k = 50 (NOT FINAL):

- **Noise** barely matters up to σ = 0.2. Projection keeps only k/d of the noise.
- **Occlusion is devastating.** On Olivetti, 20% covered drops accuracy from about
  92% to about 17–34%. Eigenfaces are global, so one block moves every coefficient.
- **Lighting: whitened distance is far more robust.** Olivetti at s = 1.0: whitened
  46% vs 8–12% for Euclidean and cosine (quick run). The light gradient mostly
  shifts the high-variance coordinates, and whitening down-weights them.

### 9.3 1/σ amplification and the eigenfaces picture (`amplification.py`, 137 lines)

- **`synthetic_ill_conditioned(n, d, smallest, seed)`** builds a SYNTHETIC
  X = A diag(σ) Bᵀ with σ from 1 down to 1e-7, using D's QR. D's
  `check_handoff.py` also imports it.
- **`component_errors(W)`** gives, for each i, ‖W[:, :i+1]ᵀ uᵢ − eᵢ‖, computed in a
  plain loop.
- **`measure()`** fits Method 3 on real Olivetti, real LFW and the synthetic matrix,
  in float64 and float32, and records each component's error next to the theory
  eps·(σ₁/σᵢ)².
- **`plot_eigenfaces()`** saves `eigenfaces_olivetti.png`: the mean face and the
  top 16 eigenfaces with their share of variance.

Worst component per case, quick run (NOT FINAL):

| Data | dtype | kept | σ₁/σ_last | worst error | eps·(σ₁/σ_last)² |
|---|---|---|---|---|---|
| Olivetti | float64 | 279 | 88 | 8.3e-14 | 1.7e-12 |
| Olivetti | float32 | 279 | 88 | 3.0e-5 | 9.3e-4 |
| LFW | float64 | 901 | 350 | 3.4e-12 | 2.7e-11 |
| LFW | float32 | 901 | 350 | 2.3e-4 | 1.4e-2 |
| Synthetic | float64 | 59 | 1.0e7 | 1.8e-3 | 2.2e-2 |
| Synthetic | float32 | 29 of 59 | 2.4e3 | 2.6e-2 | 0.69 |

What this shows:

- Real faces are well conditioned, so even float32 snapshot PCA is fine for
  recognition.
- The error grows with σ₁/σᵢ and stays below the bound.
- On the synthetic matrix the effect is large, and in float32 the √eps cut-off drops
  half the components. This is the cost of forming G, which Method 2 avoids.

---

## 10. Benchmark, slope fitting and the comparison table

(owner D; simplified on `simplify-d`)

### 10.1 Slope fitting (`lsfit.py`, 30 lines)

Fit log t = intercept + slope · log(size) by least squares. If t = c · sizeᵇ, the
slope is the exponent b, so it can be compared with the big-O analysis.

- **`back_substitution(R, y)`** solves Rb = y from the last row up:
  bᵢ = (yᵢ − Σ_{j>i} Rᵢⱼbⱼ) / Rᵢᵢ. Cost O(p²).
- **`fit_loglog(sizes, times)`** builds A = [1, log size], factors A = QR **with our
  own Householder QR**, and solves Rb = Qᵀy. This avoids forming AᵀA, whose condition
  number is the square of A's. It returns the tuple
  `(slope, intercept, residuals, r2)`, with R² = 1 − Σ residual² / Σ (y − ȳ)².

It has no input checks. The tests compare it with `np.linalg.solve` and `np.polyfit`.

### 10.2 Benchmark (`benchmark.py`, 141 lines)

- **d sweep:** Olivetti resized to each side in `SCALING_SIDES`, n fixed at 200.
  Upsampled sizes are fine here, because only time and memory are measured.
- **n sweep:** LFW, n ∈ {100 … 1200}, d = 2914.
- k = 50 and **one BLAS thread** (`threadpool_limits`) for every method. A method
  returning fewer than k columns is an error here, so timings stay comparable.
- **`time_fit`:** one warm-up fit, then the median of `BENCH_REPEATS` fits with
  `time.perf_counter`. It also takes the median of the `form` and `solve` stage times
  and the iteration count that each method records through `shared.py`.
- **`peak_memory_mb`:** a separate `tracemalloc` run, because tracemalloc slows the
  code down.
- **`memory_guard(method, n, d)`:** estimates the bytes needed (8 · (4nd + 2n²), plus
  8 · 5d² for Method 1's d × d matrices). If that is above `MEMORY_FRACTION` (60%) of
  the free RAM, it returns the reason, and the size is recorded as skipped.
- `environment.json` is short: CPU, cores, RAM, OS, Python and NumPy versions, BLAS
  threads, k and the stubs in use.
- While stubs remain (or with `--quick`), it runs the **short** version.

### 10.3 The comparison table (`make_table.py`, 182 lines)

Made only from saved results (`accuracy_vs_k.csv`, `benchmark.csv`,
`environment.json`):

- **`slopes.csv`:** one fit per sweep, method and part (`total`, `form`, `solve`). Only
  `total` is compared with the theory (2, 1, 1 against d; 1, 2, 2 against n); the
  stages explain any difference.
- **`comparison_table.md`:** the main table (accuracy at k = 50 for Olivetti and LFW,
  time and peak memory at the largest d that every method ran, measured / theoretical
  slope against d and n). Then accuracy for every metric with the majority baseline
  and LFW balanced accuracy, the skipped sizes, and the machine.
- **`scaling.png`:** log-log time against d and n, measured dots and fitted lines.
- **`stages.png`:** form and solve times for Methods 1 and 3.
- The output is marked final only if the code is final **and** every saved row says
  `final`, so old stub numbers can never become final.

In the committed quick table, all three methods give the same accuracy, as they
should. The n slopes of Methods 2 and 3 are close to the theoretical 2. The d slope
of Method 3 is flattened at small d by the fixed n × n solve, which `stages.png`
shows. These are stub timings: NOT FINAL.

---

## 11. Delivery: demo, `run_all`, hand-off checker

### `demo.py` (Streamlit, owner D, 101 lines)

`python -m streamlit run demo.py`. You pick a dataset, a person, one of their test
photos, a metric and optional damage (`robustness.corrupt`). The page shows the photo,
its reconstruction μ + Wz from the 50 eigenfaces, the top 5 training matches with
their distances, a correct/wrong verdict from 1-NN, and the mean face with 11
eigenfaces. `prepare(dataset)` fits snapshot PCA on the **training images only** and
keeps the result in `st.session_state`, so the fit runs once per dataset. A NOT FINAL
banner is shown while stubs are in use.

### `run_all.py` (owner D, 40 lines)

One command regenerates everything. It is a plain list of 7 commands:

1. unit tests
2. sample faces and split checks (`eigenfaces.data`)
3. accuracy against k
4. robustness
5. 1/σ amplification, which also saves the eigenfaces picture
6. benchmark
7. comparison table and plots

Each step runs in its own process (`subprocess.run` with the same Python), and the
run stops at the first failure. `--quick` is passed through (2 seeds, k ∈ {5, 20, 50},
short benchmark sizes, output in `results/quick/`). The last line says `final`, or
`NOT FINAL` with the stubs in use and/or quick mode.

### `tests/check_handoff.py` (owner D, 156 lines)

Run it after A or B change a SWAP line. Stubs are reported as `STUB`; every real part
is checked and gets `PASS` or one `FAIL` line per problem. Exit codes: 0 = ready,
1 = a problem, 2 = nothing wrong, but a stub is still in use.

- **Banned calls:** a plain text search of the file for `np.linalg`, `numpy.linalg`,
  scipy, sklearn, `np.sign` and `polyfit`, ignoring `#` comments.
- **`top_k_eigh`:** on a seeded 30 × 30 symmetric matrix, k = 5: values sorted largest
  first and equal to `np.linalg.eigh`'s, vectors orthonormal and spanning the same
  space (‖VVᵀ − UUᵀ‖, which ignores signs).
- **Each `pca_fit`:** returns (μ, W, λ) with μ the mean row, W d × r with **r read from
  `W.shape[1]`** (the interface allows r ≤ k), orthonormal columns, λ = σ²/(n−1) and
  the same subspace as `np.linalg.svd`. It runs on a normal case and on k = 20 with
  12 rows (rank 11).
- **Method 2 only:** on the synthetic matrix with σ down to 1e-9, the trailing
  singular values must be recovered to 0.1%. Forming XᵀX squares the condition
  number, so σ² = 1e-18 is lost below its rounding error; this catches a Method 2
  that is secretly Method 1.

Dropped in the simplification: the float32, `max_iter`, k-near-n and
residual-honesty checks of the solver, and the timing-record checks.

---

## 12. What's left before submission

1. **A** adds `subspace.py` and `covariance.py`; **B** adds `jacobi_svd.py` and
   `direct_svd.py`. Neither is in the repo yet.
2. Swap the three lines at the bottom of `interfaces.py`.
3. Run `python tests/check_handoff.py` until it says `READY`, then
   `python -m pytest tests`.
4. Rehearse with `python run_all.py --quick`. Check how long the k = 150 fits take.
5. **Final run:** `python run_all.py`. Confirm it prints the "final" line, that no
   file in `results/` says NOT FINAL, and that both datasets print `Curves overlap.`
6. A and B add their own entries to `AI_USE_LOG.md`.
7. Re-read the trends in §9–10 against the **final** numbers before writing anything
   up.

---

## 13. Tests

`python -m pytest tests` runs 45 test functions (50 test cases with
parametrisation), in a few seconds:

| File | Tests | Covers |
|---|---|---|
| `test_jacobi_eig.py` (C) | 5 | matches `np.linalg.eigvalsh` on a 6 × 6; VᵀV = I; VΛVᵀ = T; equal diagonal (τ = 0); input not changed |
| `test_data.py` (C) | 5 | no overlap and every row used; everyone in both parts; same seed same split; leak detected; centred rows sum to 0 |
| `test_snapshot.py` (C) | 5 | same subspace as `np.linalg.svd` (compares WWᵀ, since signs flip); λ = σ²/(n−1); unit-length columns; μ; k capped at n−1 |
| `test_recognition.py` (C) | 6 | hand-checked 3-4-5 example; whitened scaling; projection; agrees with sklearn KNN; zero vector gives no NaN; balanced accuracy |
| `test_experiments.py` | 4 | each damage kind; occlusion area; component errors; the overlap `FLAG` check |
| `test_qr.py` (D) | 4 | vs `np.linalg.qr` (3 shapes); zero column and first entry 0; `np.sign` breaks the mirror on x = (0, 3, 4); float32 kept and input unchanged |
| `test_lsfit.py` (D) | 3 | back-substitution vs `np.linalg.solve`; exact power law; noisy fit vs `np.polyfit` (slope, intercept, residuals, R²) |
| `test_benchmark.py` (D) | 5 | every method measured; tracemalloc sees a known 8 MB; skipped sizes recorded; slopes recover the theory; the table uses k = 50 and lists skipped sizes |
| `test_handoff.py` (D) | 6 | the stubs pass; a broken solver and broken methods are caught; a stand-in that forms XᵀX is caught; banned calls found; exit code 2 while stubs remain |
| `test_demo.py` (D) | 2 | the page runs with every metric and damage kind; LFW works |

All pass.

---

## 14. Design decisions, and who made them

From `AI_USE_LOG.md`:

**Decided by the student / architecture PDF:** the algorithms, formulas, interfaces
and experiments; the 30% per-person test split; the 62 × 47 LFW size; **not
re-orthonormalising** snapshot W; k = 50 as the headline, with the best k called only
a trend; balanced accuracy and the majority baseline on LFW; theoretical slopes 2, 1,
1 (d) and 1, 2, 2 (n). Persons C and D also decided that their code should favour
**simplicity over efficiency and robustness**, so that every line can be defended in
the viva. For D that meant dropping QR's scaling and input checks and several
hand-off checks, but keeping the check that Method 2 recovers tiny singular values.

**Suggested by the AI and approved by the student:** slope 2 for Method 1 instead of
the PDF's "2–3"; returning fewer than k columns with a warning; the floor on the
stopping tolerance; a `SimpleNamespace` for datasets, to keep D's code working without
a class.

**Defaults chosen by the AI:** image sizes, k values, damage severities, benchmark
sizes, the 60% memory limit, one BLAS thread, black rectangles for occlusion.

**How the output was checked:** unit tests against `np.linalg`, `np.polyfit` and
sklearn; the `np.sign` bug introduced on purpose to confirm the Jacobi test catches
it; the simplified C code compared with `BASELINE_NUMBERS.txt`, with identical
accuracy, robustness and amplification numbers and identical splits; the simplified
D code compared with `BASELINE_NUMBERS_D.txt` (QR to 1e-15, slope fits to 1e-14 on the
same saved timings, identical table accuracies, the same benchmark sizes).

---

## 15. Likely viva questions

Person C's full list, with derivations, is in `DERIVATIONS_C.md` §6. The lines to be
able to explain, in reading order (C's files first, then D's):

| File | Lines |
|---|---|
| `data.py` | `:81` 30% of each person to test; `:96` everyone in both parts; `:121` `mu` from training rows only |
| `jacobi_eig.py` | `:26` the smaller root, \|θ\| ≤ 45°; `:32` the column rotation; `:57` the stopping rule |
| `snapshot.py` | `:20` G is n × n; `:35` the √eps cut-off; `:42` W = Xcᵀ V / σ |
| `recognition.py` | `:15` ‖a‖² + ‖b‖² − 2aᵀb; `:30` whitened = Mahalanobis; `:44` the 1-NN `argmin` |
| `accuracy_vs_k.py` | `:33` fit once at max k; `:39` first k columns; `:82` the 0.5% overlap check |
| `robustness.py` | `:28` noise; `:41` the occlusion loop; `:76` fit on clean images only |
| `amplification.py` | `:46` the error of eigenface i; `:64` σ₁/σᵢ; `:70` the theory line |
| `qr.py` (D) | `:25` the sign without `np.sign`; `:30` HB = B − 2v(vᵀB) without forming H; `:42` apply the mirrors in reverse for Q |
| `lsfit.py` (D) | `:24` A = [1, log size]; `:26` solve Rb = Qᵀy (no AᵀA); `:14` back-substitution |
| `benchmark.py` (D) | `:54` the warm-up fit; `:63` the median time; `:43` Method 1's d × d memory |
| `make_table.py` (D) | `:22` the theoretical slopes; `:95` compare at the largest d all methods ran; `:168` final only if the saved rows are final |
| `check_handoff.py` (D) | `:73` r from `W.shape[1]`; `:38` subspaces compared without signs; `:104` tiny σ catch a hidden XᵀX |
| `demo.py` (D) | `:22` fit on training images only; `:88` reconstruction μ + Wz; `:91` the 1-NN decision |
| `run_all.py` (D) | `:33` each step in its own process; `:34` stop at the first failure; `:37` final or NOT FINAL |

**Why does snapshot PCA give the same eigenfaces as covariance PCA?**
If Gv = σ²v then XcᵀXc(Xcᵀv) = σ²(Xcᵀv). Normalise by ‖Xcᵀv‖ = σ.

**When is each method best?**
Snapshot when n ≪ d (faces). Covariance when d ≪ n. Direct SVD is the most accurate
because it never squares the condition number.

**Why not re-orthonormalise W in Method 3?**
That would hide the 1/σ error we measure. On real faces it is tiny anyway.

**Why is `np.sign` banned?**
`np.sign(0) = 0`. In Householder that gives v = x and no zeros; in Jacobi it gives no
rotation when τ = 0.

**Why centre only with training data?**
Using test rows in μ leaks information about the test set into the model.

**Why is LFW accuracy so much lower?**
It is uncontrolled and imbalanced: 41% is one person. Compare with the baseline and
look at balanced accuracy.

**Why one BLAS thread?**
So that measured slopes reflect the algorithm rather than threading.
