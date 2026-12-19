# Face Recognition with Eigenfaces

The same PCA computed three ways, used in one face-recognition pipeline, and compared
on accuracy, time, memory and numerical stability.

| Method | Idea | Owner | Status |
|---|---|---|---|
| 1 Covariance | eigenvectors of C = XᵀX/(n−1), d × d, with A's subspace iteration | A | done |
| 2 Direct SVD | one-sided Jacobi SVD of X; XᵀX is never formed | B | done |
| 3 Snapshot | eigenvectors of G = XXᵀ, n × n, mapped back; uses A's solver | C | done |

All linear algebra is hand-written; no temporary stubs remain. A table or plot made
in quick mode is marked **NOT FINAL**.

## Final results

The main table is `results/comparison_table.md`: accuracy at k = 50, time, time big-O,
peak memory, memory big-O and the measured against the theoretical log-log slopes.
Every row of every CSV in `results/` has `final = True`. In short:

- All three methods give the same accuracy at every k (the curves overlap exactly).
  At k = 50, Olivetti scores 91.7% (Euclidean); LFW scores 65.0% with the whitened
  metric, against a 41.2% majority baseline.
- Memory follows the theory: Method 1 grows like d² (275 MB at d = 4096).
- The time to form C or G follows the theoretical slopes; total time does not,
  because the size-independent work inside each solver iteration dominates at these
  sizes. `slopes.csv` has every fit.
- `stability.csv` and `stability.png`: in float64, Methods 1 and 3 start losing
  components at κ(X) = 1e8 ≈ 1/√eps, because forming XᵀX or XXᵀ squares κ; Method 2
  keeps all of them up to κ(X) = 1e12.
- `validation.csv` and `eckart_young.png`: the three methods' subspaces agree to about
  3e-8 rad, and the reconstruction error matches Eckart–Young.

## Setup

Python 3.11, in this folder (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activate script, write `.venv\Scripts\python` instead of
`python` in every command below. The first run downloads Olivetti and LFW (about
200 MB) into `scikit_learn_data` in your home folder. If a download fails, the
program stops; it never uses substitute data.

## Regenerate everything

```powershell
python run_all.py            # full run, saved in results/
python run_all.py --quick    # short check, saved in results/quick/
```

It runs these steps, each in its own process, and stops at the first failure:

1. `pytest tests`: the unit tests
2. `eigenfaces.data`: sample faces and split checks
3. `experiments.accuracy_vs_k`
4. `experiments.robustness`
5. `experiments.amplification`
6. `experiments.stability`: A's stress tests (condition number, rank deficiency,
   float32 vs float64)
7. `experiments.validation_plot`: B's principal angles and Eckart–Young plot (has no
   quick mode, so it always writes `results/eckart_young.png`)
8. `experiments.benchmark`
9. `experiments.make_table`

The last line says `final` or `NOT FINAL`.

Other commands:

| What | Command |
|---|---|
| Demo | `python -m streamlit run demo.py` |
| Tests | `python -m pytest tests` |
| Check A's and B's code | `python tests/check_handoff.py` |

## What each results file is

| File | What it shows |
|---|---|
| `samples_olivetti.png`, `samples_lfw.png` | a few faces of each dataset |
| `accuracy_vs_k.csv` / `.png` | 1-NN accuracy against k, all methods and metrics |
| `robustness.csv` / `.png`, `corruption_examples.png` | accuracy when test photos are damaged |
| `amplification.csv` / `.png`, `eigenfaces_olivetti.png` | snapshot PCA's 1/σ error growth; the eigenfaces |
| `stability.csv` / `.png` | A's stress tests: components kept and their error as κ(X) grows, rank-deficient data, float32 vs float64 on real faces |
| `validation.csv` | largest principal angle and eigenvalue difference between each pair of methods |
| `eckart_young.png` | measured reconstruction error against Eckart–Young's Σ_{i>k} σᵢ² |
| `benchmark.csv`, `environment.json` | time, stage times, iterations and peak memory per size; the machine |
| `comparison_table.md` | the main table: accuracy at k = 50, time, memory, slopes |
| `slopes.csv` | every fitted log-log slope, with intercept and R² |
| `scaling.png` | time against d and n, log-log, with the fitted lines |
| `stages.png` | form vs solve time for Methods 1 and 3 |

Every CSV row has a `final` column. Headline accuracy is always at k = 50. On LFW,
compare with the majority baseline (41% of the images are one person) and the
balanced accuracy. Theoretical slopes are 2, 1, 1 against d and 1, 2, 2 against n
for Methods 1, 2, 3.

## Settings used for the reported results

The full settings from the brief would take an estimated 7-10 hours on our laptop.
Almost all of that time goes to B's hand-written Jacobi SVD, whose cost does not depend
on k, and to the benchmark sizes. The reported results therefore use these
**reduced** settings, set in `eigenfaces/config.py`. Every reduced line there says
`REDUCED from ...`:

- Seeds: 3 (0, 1, 2) instead of 5.
- k values: 1, 5, 10, 20, 30, 40, 50 instead of 1 ... 150. The headline k = 50 is
  unchanged.
- Benchmark timing: median of 2 timed fits (after a warm-up) instead of 5.
- d sweep: Olivetti at 16, 24, 32, 48 and 64 pixels square (d up to 4096) instead of
  up to 128 × 128. All 5 sizes are real resolutions, none upsampled.
- n sweep: n = 100, 150, 200, 300, 400 on LFW resized to 31 × 24 (d = 744) instead
  of n up to 1200 at d = 2914.

Not reduced: both datasets, every method's maths and stopping rule, the splits, the
metrics and the robustness and amplification studies. `environment.json` and
`comparison_table.md` repeat this list. To run the brief's full settings, put the
`REDUCED from` values back.

## Hand-off steps for A and B (done)

These steps were completed on branch `integrate-final`: A's and B's files are in, the
SWAP lines point at them, `tests/check_handoff.py` prints `READY`, and the final run
was made. They are kept for reference, in case a method is ever replaced.

1. **Add the files.** A: `eigenfaces/subspace.py` with
   `top_k_eigh(A, k, tol, max_iter) -> (vals, vecs, n_iter, residuals)` and
   `eigenfaces/covariance.py` with `pca_covariance(X, k) -> (mu, W, lam)`.
   B: `eigenfaces/jacobi_svd.py` and `eigenfaces/direct_svd.py` with
   `pca_svd(X, k) -> (mu, W, lam)`.
   - No `np.linalg`, scipy, sklearn or `np.sign` (use `1.0 if x >= 0 else -1.0`).
   - Values largest first; `lam = σ²/(n−1)`; W is d × r with r ≤ k (call
     `warn_if_fewer(r, k)` from `eigenfaces/shared.py` if r < k).
   - Wrap building C in `with stage("form"):` and the solver in
     `with stage("solve"):`, and call `record_iterations(count)`. Import these from
     `shared`, not from `interfaces` (that would be a circular import).
2. **Change the SWAP lines** at the bottom of `eigenfaces/interfaces.py`: replace each
   whole line with the import written beside it. One at a time is fine.
3. **Check:** `python tests/check_handoff.py` must end with `READY` (exit code 0).
   Each `FAIL` line says what is wrong; send it to the owner. Then
   `python -m pytest tests`.
4. **Rehearse:** `python run_all.py --quick`. It should not mention stubs.
5. **Final run:** plug in the laptop, close other programs, turn off sleep, then
   `python run_all.py`. It may take hours. It must end with `final`, and no file in
   `results/` may say NOT FINAL. Sizes that need more than 60% of the free RAM are
   skipped and listed in `comparison_table.md`.

## Files

```
eigenfaces/   config.py  data.py  qr.py  jacobi_eig.py  lsfit.py
              subspace.py  covariance.py            (A)
              jacobi_svd.py  direct_svd.py  validation.py   (B)
              snapshot.py  recognition.py            (C)
              shared.py  interfaces.py (SWAP lines)
experiments/  accuracy_vs_k.py  robustness.py  amplification.py
              stability.py  validation_plot.py  benchmark.py  make_table.py
              common.py
tests/        unit tests, and check_handoff.py
demo.py       run_all.py
```

## Sources

- Olivetti faces: AT&T Laboratories Cambridge, loaded with `sklearn.datasets`.
- LFW: Huang et al., "Labeled Faces in the Wild", 2007, loaded with `sklearn.datasets`.
- Snapshot PCA and eigenfaces: Sirovich and Kirby, 1987; Turk and Pentland, 1991.
- Libraries are used only for loading data, resizing, plotting, the demo and
  measurement, and in `tests/` for reference answers. See `AI_USE_LOG.md` for AI use.
