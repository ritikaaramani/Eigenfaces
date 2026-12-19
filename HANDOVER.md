# Handover: finishing the final run

Written 2026-12-19 by Claude Code at Ritika's request, for whoever finishes the run.
Branch: `integrate-final` (not merged into `main`). Nothing below has been run since
B's latest changes were merged (commit `d6befaf`).

## 1. Status

### Done and final (real A, B, C and D code, reduced settings, every row `final = True`)

| `run_all.py` step | Result files in `results/` | Commit |
|---|---|---|
| 1. Tests | 50 passed (before B's merge) | — |
| 2. Sample faces, split checks | `samples_olivetti.png`, `samples_lfw.png` | `87c4ce0` |
| 3. Accuracy against k | `accuracy_vs_k.csv` (378 rows), `accuracy_vs_k.png` | `87c4ce0` |
| 4. Robustness | `robustness.csv` (324 rows), `robustness.png`, `corruption_examples.png` | `87c4ce0` |
| 5. 1/σ amplification | `amplification.csv` (2446 rows), `amplification.png`, `eigenfaces_olivetti.png` | `87c4ce0` |

Steps 1–5 were run with the code as of `dde0c10` (reduced settings) plus `d6a2a39`;
B's later change (`d6befaf`) only affects Method 2's sweep limit (see section 4).

### Not done

- **Step 6, benchmark:** stopped part-way (see section 4). No `benchmark.csv` exists.
- **Step 7, comparison table:** never ran. No `comparison_table.md`, `slopes.csv`,
  `scaling.png`, `stages.png` or `environment.json` from the final run.
- **B's validation plot:** `experiments/validation_plot.py` has not been run on
  `integrate-final`. `results/eckart_young.png` currently in the repo was made on B's
  machine (commit `3d0c600`), not by this run.
- `results/quick/` holds the earlier quick rehearsal (NOT FINAL). Do not report it.

## 2. Steps to finish, in order

Run everything from the project root, in PowerShell, one step at a time. Run nothing
else at the same time: timings must not be disturbed.

1. Get the branch:
   ```
   git fetch origin
   git checkout integrate-final
   git pull origin integrate-final
   ```
2. Make the pending code changes in section 3 first (they are not made yet).
3. Close other programs (browser, IDE indexers, other Python processes).
4. Check free memory; continue only if it is at least 2 GB:
   ```
   (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
   ```
   (prints free memory in GB).
5. Activate the environment: `.venv\Scripts\activate`
6. Check the hand-off and the tests:
   ```
   python tests/check_handoff.py
   python -m pytest tests -q
   ```
   Expected: `check_handoff.py` prints `PASS` for `top_k_eigh`, `pca_covariance` and
   `pca_svd`, then `READY`, exit code 0. pytest: 50 passed before B's merge; B added
   `tests/test_validation.py` (1 test), so expect 51 passed. About 1 minute in total.
   If anything fails, stop and send the FAIL lines to the file's owner.
7. Benchmark:
   ```
   python -m experiments.benchmark
   ```
   Expected run time: roughly 20–40 minutes (estimate; the stopped run took about
   4 minutes to reach d = 2304, and the largest sizes are the slowest). It prints one
   line per method and size, then writes `results/benchmark.csv` (30 rows: 5 image
   sizes × 3 methods for the d sweep, 5 values of n × 3 methods for the n sweep) and
   `results/environment.json`. A size that would use more than 60% of free memory is
   written as `skipped` with the reason, not run.
8. Comparison table:
   ```
   python -m experiments.make_table
   ```
   Expected: under 1 minute. Writes `results/comparison_table.md`, `results/slopes.csv`,
   `results/scaling.png` and `results/stages.png`. The table's header must not say
   NOT FINAL.
9. B's validation plot:
   ```
   python -m experiments.validation_plot
   ```
   Expected: a few minutes (not yet timed; it runs a full Jacobi SVD on the Olivetti
   training set). It prints the largest principal angle between each pair of methods
   (n = 80, k = 20), the eigenvalue differences, measured vs theoretical Eckart–Young
   errors for k = 5 … 100, and writes `results/eckart_young.png`.
10. Commit and push (no force-push, no merge into `main`):
    ```
    git add results
    git commit -m "Final results: benchmark, comparison table, validation plot"
    git push origin integrate-final
    ```
11. Open or update the pull request "Integrate A and B, final results" from
    `integrate-final` into `main`; the team merges it after review.

## 3. Pending code changes (not made yet)

These are described, not made. Make them before step 7 above, then run the tests.

1. **`experiments/benchmark.py`: save each row as soon as it is measured, and resume.**
   Today `main()` collects all rows and calls `common.save_csv("benchmark.csv", rows)`
   only at the very end, so a crash loses every finished timing. Change it so that:
   - each row from `run_case` is appended to `results/benchmark.csv` right after it
     is measured (write the header only when the file is new; keep the same columns,
     including `final`);
   - on start, the existing file is read (`common.load_csv`) and any
     (`sweep`, `method`, `n`, `d`) already present is skipped;
   - what is measured does not change: same sizes, warm-up, median of
     `BENCH_REPEATS` timed fits, separate tracemalloc run, memory guard, one BLAS
     thread.
   - Delete `results/benchmark.csv` by hand before a deliberate fresh run, so rows
     from different code or settings are never mixed.
2. **`experiments/make_table.py`: put the big-O column back.** The comparison table
   lost its written complexity columns when the file was simplified. The earlier
   version (commit `7b747cd`, lines 26–29 and 95–112) had:
   ```
   BIG_O = {
       "covariance": ("O(nd²) + O(d²k) per iteration", "O(d²)"),
       "svd": ("O(n²d) per sweep", "O(nd + n²)"),
       "snapshot": ("O(n²d) + O(n²k) per iteration", "O(n² + nd)"),
   }
   ```
   with a "Time big-O" column after "Time" and a "Memory big-O" column after
   "Peak memory". Add the same two columns to `main_rows()` and the matching
   headers in `comparison()`.
3. **`run_all.py`: add B's validation plot.** Add
   `["-m", "experiments.validation_plot"],` to the list of steps after
   `experiments.amplification` and before `experiments.benchmark`. It takes no
   `--quick` option, so do not pass `*QUICK` to it. Update the step list in the
   README ("Regenerate everything") to match.

## 4. Known issues

- **Low-memory crash.** The final `run_all.py` was stopped at 15:08 on 2026-12-19,
  about 1 h 37 min in, because the computer was critically low on memory (Claude Code
  stops background jobs in that case). It was in the benchmark's d sweep, right
  after timing Method 1 at d = 2304. The next size, d = 4096, needs the most memory
  (Method 1 forms a 4096 × 4096 matrix). This is why steps 3–4 in section 2 matter.
- **Method 2 sweep limit changed after steps 3–5 ran.** Steps 3–5 used B's earlier
  `jacobi_svd` with a limit of 30 sweeps. B has since changed it to
  `config.MAX_ITER` (`d6befaf`). The final CSVs do not record sweep counts, so it
  cannot be proven from saved files that 30 was never reached. Evidence: the quick
  rehearsal's benchmark (`results/quick/benchmark.csv`) needed 11–14 sweeps at every
  size up to n = 400 and d = 1600, and in the final run Method 2's accuracy equals
  Methods 1 and 3 at every k on both datasets. The results are therefore expected to
  be unchanged. To confirm, record `n_sweeps` for one full-size LFW fit.
- **np.linalg / scipy / sklearn search (read only, 2026-12-19, after `d6befaf`).**
  - A's files (`subspace.py`, `covariance.py`): none.
  - B's files (`jacobi_svd.py`, `direct_svd.py`, `validation.py`,
    `experiments/validation_plot.py`): none. sklearn is now only in
    `tests/test_validation.py` (line 4), which is allowed (tests only).
  - Elsewhere in `eigenfaces/` and `experiments/`: `data.py` line 23 imports
    sklearn's dataset downloaders (loading data, not a solver: allowed);
    `interfaces.py` lines 51, 66, 79 are inside the temporary stubs, which are no
    longer used (`stubs_in_use()` is empty); the other hits are comments or strings.
- The test-suite count above (51) is expected, not measured: nothing was run after
  B's merge.

## 5. Open team items

- **A:** the Method 1 stress tests from the architecture PDF (κ² loss, rank
  deficiency, float32 vs float64) do not exist yet.
- **A:** A's entry in `AI_USE_LOG.md` is missing.
- **C (Niladri):** decide whether `DERIVATIONS_C.md` stays in the repo.
- **Whole team:** the failure case and recommendation, to be handwritten by the team.
- **Whole team:** merge `integrate-final` into `main` after the final run is
  committed and reviewed (not done by Claude).
- **Ritika:** three decisions in `AI_USE_LOG.md` ("What people decided") still say
  "the student"; assign them to the right member.

## 6. Reduced settings used

To fit the run into the available time, these settings were reduced (no method's
maths was changed; both datasets are kept):

| Setting | Used | Full |
|---|---|---|
| Seeds | 3 (0, 1, 2) | 5 |
| k values | 1, 5, 10, 20, 30, 40, 50 | 1, 2, 5, 10, 20, 30, 50, 75, 100, 150 |
| Timing repeats | 2 | 5 |
| d sweep (image sides) | 16, 24, 32, 48, 64 | up to 128 |
| n sweep | 100, 150, 200, 300, 400 at d = 744 (LFW at 31 × 24) | up to 1200 at d = 2914 |

Recorded in: `eigenfaces/config.py` (each line marked REDUCED, and
`REDUCED_SETTINGS`), the README section "Settings used for the reported results",
`results/environment.json` (written by the benchmark) and the "Settings" section of
`results/comparison_table.md` (written by `make_table`).
