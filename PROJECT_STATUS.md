# Project Status: Face Recognition with Eigenfaces

State of branch `integrate-final`, 2026-12-19, after the final run and the clean-up.
Course: Mathematical Algorithms for AI (AI255TBC), Experiential Learning, Topic 5.

Checks run on this state:

- `python tests/check_handoff.py`: PASS for `top_k_eigh`, `pca_covariance` and
  `pca_svd`, then READY (exit code 0).
- `python -m pytest tests -q`: **56 passed**.
- Every row of every CSV in `results/` (not `results/quick/`) has `final = True`, and
  no plot or table says NOT FINAL.
- The accuracy curves of the three methods overlap: the largest gap is 0.00% on both
  datasets.

Every number below comes from the files in `results/`. None were typed in by hand.

---

## 1. Summary

The project computes PCA ("eigenfaces") in three ways, uses each one in the same
face-recognition pipeline, and compares them on accuracy, time, memory and stability.
All the linear algebra is written by hand in NumPy.

| Area | Status |
|---|---|
| All hand-written maths (QR, Jacobi eigen, subspace iteration, Jacobi SVD, 3 PCA methods, recognition, slope fit, validation) | **Done and integrated.** No stubs left; the stand-ins were deleted |
| Tests | **Done.** 56 pass, including sklearn PCA checks of all three methods |
| Data, accuracy against k, robustness, 1/σ amplification | **Final** |
| Benchmark, comparison table with big-O, log-log slopes, scaling plots | **Final.** No sizes skipped |
| Validation (principal angles, Eckart–Young) | **Final.** `validation.csv`, `eckart_young.png` |
| README, walkthrough | **Up to date** |
| Method 1 stress tests (κ², rank deficiency, float32) | **Final** (A, merged from `stability-a`): `stability.csv`, `stability.png` |
| Failure case and recommendation | **Missing** (team) |
| Report, Beamer slides, poster | **Not in the repo** (team) |
| Merge into `main` | **Not done.** The pull request is waiting for review |

---

## 2. Status by owner

| Owner | Done and final | Still open |
|---|---|---|
| **A** | `subspace.py` (subspace iteration with Rayleigh–Ritz), `covariance.py` (Method 1), `experiments/stability.py` (stress tests); passes the hand-off check and the sklearn check | AI-log entry (placeholder added); eigen-gap convergence derivation |
| **B** | `jacobi_svd.py`, `direct_svd.py` (Method 2), `validation.py`, `validation_plot.py`; 14 sweeps on full LFW | – |
| **C** (Niladri) | `jacobi_eig.py`, `snapshot.py` (Method 3), `recognition.py`, `data.py`; accuracy, robustness and amplification experiments | Decide whether `DERIVATIONS_C.md` stays |
| **D** (Ritika) | `qr.py`, `lsfit.py`, benchmark (saves each row as it goes), table with big-O, demo, `run_all.py` (9 steps), hand-off checker, README | The Person D row in the AI log's review table is blank |
| **Team** | Integration and final run on `integrate-final`, pushed | Failure case and recommendation; report, slides, poster; review and merge the PR; name the member behind three "the student" decisions in the AI log |

---

## 3. What has been built

### 3.1 Numerical core: no `np.linalg`, scipy or sklearn

| File | Owner | What it does |
|---|---|---|
| `qr.py` | D | Householder QR: reflectors applied without forming H, thin Q, zero columns handled, sign chosen without `np.sign` |
| `jacobi_eig.py` | C | Cyclic Jacobi for the small Rayleigh–Ritz matrix; stops when off(T) < tol·‖T‖_F |
| `subspace.py` | A | Subspace iteration: random block (k + 10 vectors) → AQ → Rayleigh–Ritz with C's Jacobi → residual test → QR. Shared by Methods 1 and 3 |
| `jacobi_svd.py` | B | One-sided Hestenes Jacobi SVD with round-robin pairs, one vectorised step per round; XᵀX is never formed |
| `lsfit.py` | D | log t = a + b·log(size) by own QR and back-substitution; slope, intercept, residuals, R² |

### 3.2 The three PCA methods: `pca_fit(X, k) → (μ, W, λ)`

| Method | File | Idea | Keep rule |
|---|---|---|---|
| 1 Covariance | `covariance.py` (A) | C = X̃ᵀX̃/(n−1), d × d, then `top_k_eigh` | λ > eps·λ₁ |
| 2 Direct SVD | `direct_svd.py` (B) | Jacobi SVD of X̃ᵀ, λ = σ²/(n−1) | σ > max(n,d)·eps·σ₁ |
| 3 Snapshot | `snapshot.py` (C) | G = X̃X̃ᵀ, n × n, then `top_k_eigh`, uᵢ = X̃ᵀvᵢ/σᵢ (not re-orthonormalised, so the 1/σ error can be measured) | σ > √eps·σ₁ |

`interfaces.py` now holds only the SWAP lines (pointing at the real code),
`stubs_in_use()` (returns `[]`), `USING_STUBS` (False) and `pca_methods()`. One stopping
rule for every method lives in `config.py`.

### 3.3 Data, recognition, validation, delivery

- **Data** (C):
  - Olivetti: 40 people × 10 images, 64 × 64, d = 4096.
  - LFW: 7 people with at least 70 images, 1288 images, 62 × 47, d = 2914. George W
    Bush is 41% of them.
  - Splits hold out 30% of each person's images, with fixed seeds and a leak check.
- **Recognition** (C): projection; Euclidean, cosine and whitened distances,
  vectorised; 1-NN; accuracy and balanced accuracy.
- **Validation** (B): principal angles with B's own SVD; Eckart–Young errors.
- **Stability** (A): `experiments/stability.py` runs three stress tests on all three
  methods: a condition-number sweep, rank-deficient data, and float32 against
  float64 on real faces.
- **Delivery** (D):
  - `run_all.py` runs 9 steps, each in its own process: tests, data, accuracy,
    robustness, amplification, stability, validation, benchmark, table.
  - The Streamlit demo; `check_handoff.py`; README; `requirements.txt` (Python 3.11.0
    and the exact package versions of the `.venv`); `AI_USE_LOG.md`.
  - `PROJECT_WALKTHROUGH.md` (explains all four parts, A's and B's in §7.4–7.5) and
    `DERIVATIONS_C.md`.

### 3.4 Tests: 56 cases, all pass

QR, Jacobi, slope fit, data splits, snapshot PCA, recognition (against sklearn KNN),
experiments, benchmark and table, hand-off checker (with its own `np.linalg`
references), demo, A's stability helpers (`test_stability.py`), and **all three
methods against sklearn PCA** (`test_validation.py`).

---

## 4. Final results (reduced settings, real code)

### 4.1 Accuracy at k = 50 (mean over 3 seeds)

All three methods give exactly the same accuracy in every one of the 378 rows.

| Dataset | Euclidean | Cosine | Whitened | Majority baseline |
|---|---|---|---|---|
| Olivetti | **91.7%** ± 0.0 | 91.4% ± 2.5 | 90.8% ± 0.8 | 2.5% |
| LFW | 49.8% ± 1.6 | 52.2% ± 1.6 | **65.0%** ± 1.4 | 41.2% |

- LFW balanced accuracy: 40.0 / 42.6 / 56.5%. **Only the whitened metric clearly
  beats the baseline on LFW.**
- Olivetti levels off around k = 20–30. LFW is still rising at k = 50.

### 4.2 Comparison table (`results/comparison_table.md`)

Time and memory are measured at n = 200, d = 4096. No sizes were skipped.

| Method | Time | Time big-O | Peak memory | Memory big-O | Slope vs d (theory) | Slope vs n (theory) |
|---|---|---|---|---|---|---|
| 1 Covariance | 15.39 s | O(nd²) + O(d²k) per iteration | 275.0 MB | O(d²) | 0.60 (2) | 0.06 (1) |
| 2 Direct SVD | 84.97 s | O(n²d) per sweep | 40.0 MB | O(nd + n²) | 1.62 (1) | 2.96 (2) |
| 3 Snapshot | 4.15 s | O(n²d) + O(n²k) per iteration | 10.3 MB | O(n² + nd) | 0.28 (1) | 0.18 (2) |

How to read the slopes:

- **The form stages match theory:** forming C has slope 2.20 against d; forming G has
  1.03 against d and 1.80 against n.
- **The total times of Methods 1 and 3 are dominated by size-independent work.** The
  60 × 60 Jacobi and the QR inside each subspace iteration run as Python loops, so the
  total is roughly the iteration count (54–98) times a constant.
- **Method 2 is too steep against n:** V is updated at every rotation, an O(n³) cost
  per sweep that the formula leaves out. It is too steep against d too, probably from
  cache effects once the d × n array outgrows the cache.
- **Memory matches theory:** Method 1 grows like d², from 2.2 MB to 275 MB.

The benchmark took 18.5 minutes. Since Method 2 throws V away, it could skip updating
it, which would remove that O(n³) cost.

### 4.3 Validation (`results/validation.csv`, `eckart_young.png`)

- **Principal angles** (n = 80, k = 20): the largest angle between any two methods is
  about 3e-8 rad, which is the smallest angle arccos can resolve. The eigenvalues
  differ by at most 4e-13.
- **Eckart–Young:** measured equals theoretical for k = 5…100, to about 1e-13
  relative.
- **Method 2 sweep count:** on the full LFW training set (seed 0, n = 902,
  d = 2914) it needed **14 sweeps**, below the old 30-sweep limit, so B's change to
  `config.MAX_ITER` did not affect the final CSVs. The benchmark needed 11–14 sweeps
  at every size.

### 4.4 Robustness (Method 3, k = 50)

| Damage (strongest) | Olivetti Eucl. / Cos. / Whit. | LFW Eucl. / Cos. / Whit. |
|---|---|---|
| None | 91.7 / 91.4 / 90.8 | 49.8 / 52.2 / 65.0 |
| Noise σ = 0.4 | 80.8 / 87.2 / 79.2 | 43.1 / 51.1 / 51.2 |
| Occlusion 40% | 5.3 / 6.1 / 14.7 | 26.6 / 28.2 / 25.0 |
| Side lighting 1.0 | 6.7 / 10.0 / **43.3** | 33.7 / 34.6 / **50.1** |

- Noise does little harm.
- Occlusion is the worst damage.
- Whitening copes best with lighting, because it down-weights the leading,
  lighting-heavy components.

### 4.5 1/σ amplification (snapshot PCA)

| Data | dtype | Largest σ₁/σᵢ | Worst component error |
|---|---|---|---|
| Olivetti | float64 / float32 | 88 | 2.5e-12 / 1.1e-3 |
| LFW | float64 / float32 | 349 | 5.5e-11 / **3.7e-2** |
| Synthetic (σ to 1e-7) | float64 / float32 | 1e7 / 2.7e3 | 2.2e-2 / **0.71** |

- The error grows like eps·(σ₁/σᵢ)², within a factor of about 3.
- Float32 visibly damages the trailing LFW eigenfaces, which makes this a good
  candidate for the failure case.

### 4.6 Numerical stability (A, `results/stability.csv`, `stability.png`; full run took 7.5 min)

| κ(Xc) | Method 1 kept / worst σ error (float64) | Method 2 | Method 3 |
|---|---|---|---|
| 1e6 | 59 / 9.9e-7 | 59 / 2.5e-12 | 59 / 1.0e-6 |
| 1e8 | **58** / 0.34 | 59 / 2.9e-10 | **57** / 5.5e-3 |
| 1e12 | 37 / 1.7e-2 | 59 / 4.4e-6 | 38 / 1.8e-2 |

- **κ²:** Methods 1 and 3 lose components from κ = 1e8 ≈ 1/√eps, while Method 2
  keeps all 59 up to κ = 1e12. Their error grows like κ², Method 2's like κ.
- **float32:** Methods 1 and 3 break down from κ ≈ 1e3–1e4 (1–6% error, then lost
  components). Method 2's kept values stay within 5e-5. On real Olivetti all three
  keep 50 of 50 with eigenvalue errors of 6e-7 to 5e-6.
- **Rank deficiency:** all three find the true rank (20 of 40, 39 of 60), warn, and
  are accurate to about 1e-14.

### 4.7 Reduced settings (recorded in `config.py`, README, `environment.json`, the table)

| Setting | Used | Brief |
|---|---|---|
| Seeds | 3 | 5 |
| k values | 1–50 | up to 150 |
| Timing repeats | 2 | 5 |
| d sweep | up to 64 × 64 (d = 4096) | up to 128 × 128 |
| n sweep | 100–400 at d = 744 | up to 1200 at d = 2914 |

Nothing else was reduced: both datasets, all the maths, the splits, the metrics, and
the robustness and amplification studies are as in the brief.

---

## 5. Fixed since the first status report

1. **The three code changes from `HANDOVER.md`:**
   - The benchmark saves each row as it goes and resumes after a crash.
   - The comparison table has its big-O columns back.
   - `run_all.py` runs B's validation step (commit `ac7c5f1`).
2. **The final benchmark, table and validation plot**, run and committed (`a18ccf4`).
3. **Method 2's sweep count** confirmed: 14 on full LFW.
4. **README:** the methods are shown as done, the hand-off steps marked done, A's and
   B's files listed, and a "Final results" section added.
5. **Python version:** README and `requirements.txt` now say 3.11.0, matching the
   `.venv`. The package pins already matched.
6. **`interfaces.py`:** the unused `np.linalg` stand-ins were deleted.
   `stubs_in_use()` and `USING_STUBS` still work and report none. The hand-off tests
   now use their own `np.linalg` references.
7. **Comments corrected** in `subspace.py` (extra vectors) and `config.py` (upsampled
   sizes).
8. **`validation_plot.py`** saves `results/validation.csv`, with the usual `final`
   column.
9. **sklearn PCA checks** added for Methods 1 and 3, alongside Method 2.
10. **A's stress tests** merged from `stability-a` and run in full (§4.6).
11. **`PROJECT_WALKTHROUGH.md`** updated:
    - The banner, the settings and §7.1.
    - §7.3–7.5: A's and B's code explained.
    - Final numbers in §9–10, plus §11, §12 and §13.
    - §9.4: A's stability experiment and its results.

---

## 6. Still open (needs a person)

1. **A: entry in `AI_USE_LOG.md`.** A clearly marked placeholder is there; only A can
   fill it in.
2. **A: the eigen-gap convergence derivation** (PDF step 6 for subspace iteration).
3. **Person D's review row** in the `AI_USE_LOG.md` table is blank.
4. **Three decisions in `AI_USE_LOG.md`** ("What people decided") still say "the
   student". Each needs the right team member's name.
5. **Failure case and recommendation** (whole team). Evidence available:
   - κ² for Method 1: loses components from κ = 1e8, while Method 2 does not (§4.6);
   - float32 1/σ amplification for Method 3 (§4.5);
   - Method 1's d² memory and the timing results (§4.2).
6. **C:** decide whether `DERIVATIONS_C.md` stays (its §6 still has "Likely viva
   questions").
7. **Review and merge** the pull request from `integrate-final` into `main`.
8. **Report, Beamer slides and poster.**
