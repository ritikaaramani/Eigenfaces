# AI use log

Tool: Claude Code (model: Claude Opus 5.5), December 2026. The Claude Code entries cover
the first versions of parts C and D, their simplification, and the integration and
final run on branch `integrate-final`. A's code (`subspace.py`, `covariance.py`,
`experiments/stability.py`) and B's code (`jacobi_svd.py`, `direct_svd.py`,
`validation.py`, `experiments/validation_plot.py`) were written by A and B and are
integrated; Claude did not change their maths. B's own entry is below. A's entry is a
placeholder that A must fill in.

## What the AI wrote

The AI wrote the first version of every file listed here, including comments and tests.

| Stage | Files |
|---|---|
| 1 Numerical core | `qr.py`, `jacobi_eig.py`, `test_qr.py`, `test_jacobi_eig.py` |
| 2 Data | `data.py`, `test_data.py` |
| 3 Snapshot PCA | `snapshot.py`, `interfaces.py` with the temporary stubs, `test_snapshot.py` |
| 4 Recognition | `recognition.py`, `test_recognition.py` |
| 5 Experiments | `accuracy_vs_k.py`, `robustness.py`, `amplification.py`, `common.py`, `test_experiments.py` |
| 6 Benchmarks | `lsfit.py`, `benchmark.py`, `make_table.py`, `shared.py`, `test_lsfit.py`, `test_benchmark.py` |
| 7 Delivery | `demo.py`, `run_all.py`, `check_handoff.py`, `README.md`, `requirements.txt`, this log, `test_demo.py`, `test_handoff.py` |

It also wrote draft viva notes in the chat.

## What people decided

The architecture PDF and the student's prompts set the algorithms, formulas,
interfaces, hard rules and experiments. The student also decided:

- to keep the 30% test split and the 62 × 47 LFW size;
- not to re-orthonormalise W in snapshot PCA, so the 1/σ effect can be measured;
- to use k = 50 for headline results, and to call the best k only a trend;
- to report balanced accuracy and the majority baseline on LFW;
- the theoretical slopes 2, 1, 1 and 1, 2, 2.

The AI suggested these, and the student approved them: using slope 2 for Method 1
instead of the PDF's "2–3", returning fewer than k columns with a warning, and the
floor on the stopping tolerance.

The AI chose these defaults: image sizes, k values, damage severities, benchmark sizes,
the memory limit, one BLAS thread, and black rectangles for occlusion.

## How the output was checked

- Unit tests compare the hand-written code with `np.linalg`, `np.polyfit` and sklearn.
- The AI broke the code on purpose in a scratch copy (using `np.sign`, and
  re-orthonormalising W) and confirmed that the tests failed.
- It rehearsed adding A's and B's code in a scratch copy, with throwaway stand-ins.
- All numbers come from real runs. None were typed in by hand.

## Final results

No temporary `np.linalg` stubs remain; they were deleted on 2026-12-19. Every CSV in
`results/` (not `results/quick/`) was made with the real code of all four parts and
has `final = True`. They use reduced settings for runtime, listed in the README.

## 2026-12-18: Claude rewrote Person C's files for simplicity; Niladri reviewed every line

Tool: Claude Code (Claude Opus 5.5), on branch `simplify-c`. At Niladri's request
Claude rewrote Person C's files to be as simple as possible, so that every line can
be explained in the viva: plain functions, short docstrings with the formula and
big-O cost, and no defensive checks beyond those that matter mathematically.

- Rewritten: `data.py`, `jacobi_eig.py`, `snapshot.py`, `recognition.py`,
  `accuracy_vs_k.py`, `robustness.py`, `amplification.py`, and the tests
  `test_data.py`, `test_jacobi_eig.py`, `test_snapshot.py`, `test_recognition.py`.
- New: `DERIVATIONS_C.md` (Niladri's viva notes), `BASELINE_NUMBERS.txt`.
- Moved: the synthetic test matrix and the eigenfaces picture went from
  `snapshot.py` to `amplification.py`.
- Small edits outside C's files: `interfaces.py` (one `USING_STUBS` flag),
  `check_handoff.py` (one import), `run_all.py` (one step removed),
  `test_experiments.py` (one call updated).
- How it was checked: the quick-mode accuracy and robustness numbers before and
  after the rewrite are identical (`BASELINE_NUMBERS.txt`); the splits were compared
  row by row with the old code; the Jacobi test was confirmed to fail with `np.sign`.

## 2026-12-17 to 2026-12-18: Person B (Method 2 — Direct SVD & Validation)

Tool: Gemini, on branch `simplify-b`.

- **2026-12-17:** Used Gemini to clarify the mathematical concepts behind Method 2 (one-sided Jacobi SVD, condition numbers, principal angles, and Eckart-Young).
- **2026-12-18:** Used Gemini for NumPy syntax help, aligning `direct_svd.py` with the repo's shared interface (`stage`, `record_iterations`, `warn_if_fewer`)
- **Files added/edited:** `eigenfaces/jacobi_svd.py`, `eigenfaces/direct_svd.py`, `eigenfaces/validation.py`, `experiments/validation_plot.py`, and the `pca_svd` swap line in `eigenfaces/interfaces.py`.
- **How it was checked:** Verified all Part B checks pass in `python tests/check_handoff.py` and ran `python -m pytest tests`.  

## 2026-12-18: Claude rewrote Person D's files for simplicity

Tool: Claude Code (Claude Opus 5.5), on branch `simplify-d`. At Ritika's request
Claude rewrote Person D's files to be as simple as possible, so that every line can
be explained in the viva: plain functions (no classes, decorators or lambdas), short
docstrings with the formula and big-O cost. No file outside D's was edited.

- Rewritten: `qr.py`, `lsfit.py`, `benchmark.py`, `make_table.py`, `demo.py`,
  `run_all.py`, `tests/check_handoff.py`, and the tests `test_qr.py`,
  `test_lsfit.py`, `test_benchmark.py`, `test_handoff.py`, `test_demo.py`; also
  `README.md`.
- Dropped on purpose: QR's scaling by the largest entry and its input checks; the
  hand-off checker's AST scan (now a plain text search) and its float32, max_iter
  and residual checks.
- Fixed: `test_correct_code_passes` now reads the number of columns r from
  `W.shape[1]`, as the interface allows r <= k, instead of expecting exactly 11.
- How it was checked: `BASELINE_NUMBERS_D.txt` was recorded before any edit. After
  the rewrite the QR diagonals and errors agree to 1e-15, the lsfit slopes,
  intercepts and R^2 on the saved timings to 1e-14, the table accuracies are
  identical, and the quick benchmark ran the same sizes. All tests pass,
  `python run_all.py --quick` runs to the end (NOT FINAL: stubs), the banned-call
  search finds nothing in `qr.py` and `lsfit.py`, and the demo starts without errors.

## 2026-12-19: viva section removed from the walkthrough

At Ritika's request Claude removed section 15 ("Likely viva questions",
including the "lines to explain" study table) from `PROJECT_WALKTHROUGH.md`, and its
entry in the contents list. `DERIVATIONS_C.md` is kept for now, pending Niladri (C).

## 2026-12-19: A's and B's code integrated (Claude Code, at Ritika's request)

On branch `integrate-final`, Claude merged B's branch `simplify-b` and D's branch
`simplify-d` onto `main` (which already had A's code), pointed the three SWAP lines in
`interfaces.py` at the real code, and resolved two merge conflicts (the SWAP lines, and
this log, keeping every entry). It did not change A's or B's maths. In D's files it
made the hand-off checker ignore docstrings (A's docstring "No np.linalg is used here"
was a false alarm) and updated the exit-code test for the no-stub case. With Ritika's
approval it reduced the run settings for time; every reduction is listed in the README.
`check_handoff.py` prints READY; 50 tests pass.

## 2026-12-19: HANDOVER.md written (Claude Code, at Ritika's request)

Claude merged B's latest `simplify-b` changes into `integrate-final` (two conflicts
resolved without changing code) and wrote `HANDOVER.md`: the status of the final run,
the steps and commands to finish it, three code changes still to be made, known
issues, open team items and the reduced settings. No Python or tests were run for this.

## TO BE COMPLETED BY A: Person A (Method 1, subspace iteration, stability)

> **Placeholder, not yet written.** To be completed by A: how AI was used in
> `subspace.py`, `covariance.py` and `experiments/stability.py` (which tools, for
> what, and how the output was checked). Nothing here has been filled in on A's
> behalf.

## 2026-12-19: final run, clean-up and stability merge (Claude Code, at Niladri's request)

On branch `integrate-final`, Claude:

- made the three code changes listed in `HANDOVER.md` (the benchmark saves each row as
  it goes, the big-O columns are back in the table, `run_all.py` runs B's validation);
- ran the final benchmark, comparison table and validation plot, and checked that
  Method 2 needed 14 sweeps on the full LFW training set;
- deleted the unused `np.linalg` stubs from `interfaces.py` (the hand-off tests now
  carry their own `np.linalg` references); fixed two comments; made
  `validation_plot.py` save `results/validation.csv`; added sklearn PCA tests for
  Methods 1 and 3; updated README, `requirements.txt` (Python 3.11.0),
  `PROJECT_WALKTHROUGH.md` and `PROJECT_STATUS.md`;
- merged A's branch `stability-a` (one conflict in `run_all.py`, both lines kept),
  ran `experiments/stability.py` in full, and described its results in the docs.

It did not change A's or B's maths. Checked by: `check_handoff.py` (READY),
`pytest` (56 passed), and every `results/` CSV having `final = True`. All numbers come
from real runs.

## To be completed by the students

| Date | Who | What I reviewed, changed or can explain |
|---|---|---|
| 2026-12-18 | Person C | reviewed all rewritten C files line by line; can explain the study-order lines in each file |
| | Person A | *to be completed by A* |
| 2026-12-18 | Person B | implemented and verified `jacobi_svd.py`, `direct_svd.py`, `validation.py`, and `validation_plot.py` against `check_handoff.py` and `pytest` |
| 2026-12-18 | Person D | |
| December 2026 | Ritika (D) | Used a separate Claude chat (claude.ai, not Claude Code) for planning the work, writing the prompts given to Claude Code, checking Claude Code's output, and explaining the brief |
| | | |
