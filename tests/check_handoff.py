"""Check A's and B's code before using it in the final run.

Run:  python tests/check_handoff.py

Tests whatever is on the SWAP lines of eigenfaces/interfaces.py against the agreed
interface and np.linalg, and explains each problem it finds.

Exit code: 0 = everything real and correct, 1 = something is wrong,
           2 = nothing wrong, but a stub is still in use.

This file is in tests/ because it uses np.linalg for reference answers.
"""

import ast
import inspect
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eigenfaces import config, data, interfaces, shared            # noqa: E402
from eigenfaces.snapshot import synthetic_ill_conditioned          # noqa: E402

# The solver stops at a relative residual of 1e-10. An eigenvector's error can be
# larger than that by 1/(gap between eigenvalues), so subspaces get more room.
VALUE_TOL = 1e-8
SUBSPACE_TOL = 1e-6
ORTHO_TOL = 1e-8


class Problem(Exception):
    """A check failed; the message says what is wrong and what to do."""


def need(condition, message):
    if not condition:
        raise Problem(message)


# ---------------------------------------------------------------- helpers

def subspace_gap(W1, W2):
    """Sine of the largest principal angle; ignores the signs of the columns."""
    W1, W2 = np.linalg.qr(W1)[0], np.linalg.qr(W2)[0]
    return np.linalg.norm(W2 - W1 @ (W1.T @ W2), 2)


def known_symmetric(n=40, dtype=np.float64, rank=None, seed=0):
    """Symmetric matrix with eigenvalues 1, 1/2, 1/4, ... (0 beyond `rank`)."""
    Q = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))[0]
    vals = 0.5 ** np.arange(n)
    vals[rank or n:] = 0
    A = (Q * vals) @ Q.T
    return ((A + A.T) / 2).astype(dtype), vals, Q


def small_faces():
    """280 real training faces at 24 x 24, so d x d stays small."""
    faces = data.resize_faces(data.load_olivetti(), (24, 24))
    return faces.X[data.checked_split(faces, config.SEEDS[0])[0]]


def check_array(a, name, shape, dtype):
    need(isinstance(a, np.ndarray), f"{name} must be a NumPy array, got {type(a).__name__}")
    need(a.shape == shape, f"{name} has shape {a.shape}, expected {shape}")
    need(np.all(np.isfinite(a)), f"{name} contains NaN or infinity")
    need(a.dtype == dtype, f"{name} has dtype {a.dtype}, expected {dtype} (keep the "
                           "dtype of the input; the float32 study depends on it)")


def check_source(func):
    """Look for banned calls in the file that defines func."""
    path = inspect.getsourcefile(inspect.unwrap(func))
    found = []
    for node in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8"))):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Attribute) and node.attr in ("linalg", "polyfit"):
            found.append(f"line {line} uses np.{node.attr}: not allowed in the pipeline "
                         "(for a norm, use np.sqrt(np.sum(x * x)))")
        if isinstance(node, ast.Attribute) and node.attr == "sign":
            found.append(f"line {line} uses np.sign: np.sign(0) is 0, which breaks "
                         "Jacobi and Householder; use 1.0 if x >= 0 else -1.0")
        names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                 [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
                 if isinstance(node, ast.ImportFrom) else [])
        if any(n.split(".")[0] in ("scipy", "sklearn") or n == "numpy.linalg"
               for n in names):
            found.append(f"line {line} imports a library solver: not allowed")
    need(not found, f"{Path(path).name}: " + "; ".join(found))


# -------------------------------------------------------------- the solver

def solve(func, A, k, max_iter=config.MAX_ITER):
    """Call the solver and check everything that must always be true."""
    before = A.copy()
    result = func(A, k, config.TOL, max_iter)
    need(isinstance(result, tuple) and len(result) == 4,
         "must return the tuple (vals, vecs, n_iter, residuals)")
    vals, vecs, n_iter, residuals = result
    n = len(A)
    check_array(vals, "vals", (k,), A.dtype)
    check_array(vecs, "vecs", (n, k), A.dtype)
    need(np.shape(residuals) == (k,), f"residuals has shape {np.shape(residuals)}, "
                                      f"expected ({k},): one per eigenvalue")
    need(isinstance(n_iter, (int, np.integer)) and 1 <= n_iter <= max_iter,
         f"n_iter must be a whole number from 1 to max_iter={max_iter}, got {n_iter!r}")
    need(np.all(np.diff(vals) <= 0), "vals must be sorted largest first")
    need(np.array_equal(A, before), "the input matrix was modified; work on a copy")
    tol = ORTHO_TOL if A.dtype == np.float64 else 1e-4
    error = np.linalg.norm(vecs.T @ vecs - np.eye(k))
    need(error < tol, f"vecs are not orthonormal: ||V^T V - I|| = {error:.1e}")
    return vals, vecs, n_iter, np.asarray(residuals)


def solver_matches_numpy(func):
    A, true_vals, Q = known_symmetric()
    vals, vecs, _, _ = solve(func, A, 8)
    error = np.max(np.abs(vals - true_vals[:8]))
    need(error < VALUE_TOL, f"eigenvalues are wrong by up to {error:.1e}")
    gap = subspace_gap(vecs, Q[:, :8])
    need(gap < SUBSPACE_TOL, f"eigenvectors span the wrong subspace (sin angle {gap:.1e})")


def solver_converges_on_faces(func):
    _, Xc = data.center(small_faces())
    G = Xc @ Xc.T
    k = config.HEADLINE_K
    vals, vecs, n_iter, residuals = solve(func, G, k)
    true_vals, true_vecs = np.linalg.eigh(G)
    error = np.max(np.abs(vals - true_vals[::-1][:k])) / vals[0]
    need(error < VALUE_TOL, f"eigenvalues of the Gram matrix are wrong by {error:.1e} "
                            f"relative to the largest, after {n_iter} iterations")
    gap = subspace_gap(vecs, true_vecs[:, ::-1][:, :k])
    need(gap < SUBSPACE_TOL, f"wrong subspace on real faces (sin angle {gap:.1e}) "
                             f"after {n_iter} iterations")
    # The residuals it reports must be true, and must meet the shared limit.
    r = G @ vecs - vecs * vals
    true_residuals = np.sqrt(np.sum(r * r, axis=0)) / vals
    limits = config.residual_limits(vals, config.TOL, G.dtype)
    need(np.all(true_residuals <= 2 * limits),
         f"stopped too early: the worst residual is {np.max(true_residuals):.1e}; every "
         "one must be below config.residual_limits(vals, tol, A.dtype)")
    need(np.all(np.abs(residuals - true_residuals) <= 2 * limits),
         "the reported residuals are not ||A v - lam v|| / |lam|")


def solver_float32(func):
    A, true_vals, _ = known_symmetric(dtype=np.float32)
    vals, _, n_iter, _ = solve(func, A, 5)
    need(n_iter < config.MAX_ITER,
         "ran to max_iter in float32; stop at config.residual_limits(vals, tol, A.dtype), "
         "because a residual of 1e-10 is impossible in float32")
    need(np.max(np.abs(vals - true_vals[:5])) < 1e-5, "eigenvalues are wrong in float32")


def solver_k_close_to_n(func):
    for k in (11, 12):
        A, true_vals, _ = known_symmetric(12)
        vals, *_ = solve(func, A, k)
        need(np.max(np.abs(vals - true_vals[:k])) < VALUE_TOL,
             f"wrong eigenvalues for k={k}, n=12. Limit the extra vectors so that "
             "k + p is never more than n")


def solver_rank_deficient(func):
    A, true_vals, _ = known_symmetric(30, rank=3)
    vals, *_ = solve(func, A, 6)
    need(np.max(np.abs(vals - true_vals[:6])) < VALUE_TOL,
         "wrong eigenvalues when some are exactly 0")


def solver_respects_max_iter(func):
    A, *_ = known_symmetric()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # warning about this is welcome
        solve(func, A, 8, max_iter=1)


SOLVER_CHECKS = {
    "matches np.linalg.eigh": solver_matches_numpy,
    "converges on real faces, honest residuals": solver_converges_on_faces,
    "works in float32": solver_float32,
    "k close to or equal to n": solver_k_close_to_n,
    "some eigenvalues are 0": solver_rank_deficient,
    "stops at max_iter": solver_respects_max_iter,
}


# --------------------------------------------------------- Methods 1 and 2

def fit(func, X, k, kept=None, ortho_tol=ORTHO_TOL):
    """Call pca_fit and check everything that must always be true."""
    kept = k if kept is None else kept
    before = X.copy()
    result = func(X, k)
    need(isinstance(result, tuple) and len(result) == 3,
         "must return the tuple (mu, W, lam)")
    mu, W, lam = result
    d = X.shape[1]
    check_array(mu, "mu", (d,), X.dtype)
    check_array(W, "W", (d, kept), X.dtype)
    check_array(lam, "lam", (kept,), X.dtype)
    need(np.all(np.diff(lam) <= 0), "lam must be sorted largest first")
    need(np.array_equal(X, before), "X was modified; work on a copy")
    need(np.allclose(mu, X.mean(axis=0), atol=1e-5 if X.dtype == np.float32 else 1e-12),
         "mu is not the mean of the rows of X; use data.center(X)")
    error = np.linalg.norm(W.T @ W - np.eye(kept))
    need(error < ortho_tol, f"the columns of W are not orthonormal: {error:.1e}")
    return mu, W, lam


def reference(X, k):
    _, s, Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    return s[:k] ** 2 / (len(X) - 1), Vt[:k].T


def compare(W, lam, X, where):
    k = len(lam)
    true_lam, true_W = reference(X, k)
    ratio = lam[0] / true_lam[0]
    need(abs(ratio - 1) < 1e-6, f"{where}: lam is {ratio:.4g} times the correct value; "
                                "lam must be sigma^2 / (n - 1)")
    error = np.max(np.abs(lam - true_lam)) / true_lam[0]
    need(error < VALUE_TOL, f"{where}: eigenvalues are wrong by {error:.1e}")
    gap = subspace_gap(W, true_W)
    need(gap < SUBSPACE_TOL, f"{where}: W spans the wrong subspace (sin angle {gap:.1e})")


def method_matches_numpy(func):
    rng = np.random.default_rng(1)
    for n, d in ((30, 80), (80, 30)):
        X = rng.standard_normal((n, d)) * 0.7 ** np.arange(d) + 5
        _, W, lam = fit(func, X, 6)
        compare(W, lam, X, f"random data, n={n}, d={d}")


def method_matches_on_faces(func):
    X = small_faces()
    _, W, lam = fit(func, X, config.HEADLINE_K)
    compare(W, lam, X, "real faces")


def method_k_above_rank(func):
    X = np.random.default_rng(2).standard_normal((12, 30))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit(func, X, 20, kept=11)       # centred data has rank n - 1 = 11
    need(any(issubclass(w.category, shared.FewerComponentsWarning) for w in caught),
         "returned fewer than k columns without warning; call shared.warn_if_fewer(kept, k)")


def method_float32(func):
    X = small_faces().astype(np.float32)
    _, _, lam = fit(func, X, 10, ortho_tol=1e-3)
    true_lam, _ = reference(X.astype(np.float64), 10)
    need(np.max(np.abs(lam - true_lam)) / true_lam[0] < 1e-4,
         "eigenvalues are wrong in float32")


def svd_keeps_small_singular_values(func):
    # sigma goes down to 1e-10. A true SVD finds it. Any method that forms X^T X or
    # X X^T cannot: sigma^2 = 1e-20 is far below the rounding error of 1e-16.
    X, sigma = synthetic_ill_conditioned(smallest=1e-10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", shared.FewerComponentsWarning)
        _, W, lam = func(X, len(X) - 1)
    hint = ("so it behaves as if X^T X or X X^T was formed. Work on X directly, and only "
            "drop sigma below about max(n, d) * eps * sigma_1")
    need(W.shape[1] == len(sigma), f"kept {W.shape[1]} of {len(sigma)} components, {hint}")
    error = np.max(np.abs(np.sqrt(lam * (len(X) - 1)) / sigma - 1))
    need(error < 1e-3, f"small singular values are wrong by {error:.0%}, {hint}")


def method_records(func, needs_form):
    """The benchmark needs these; see shared.py."""
    shared.reset_last_fit()
    func(small_faces(), 10)
    seconds = shared.last_fit["seconds"]
    need("solve" in seconds, 'wrap the solver call in: with stage("solve"):')
    need(not needs_form or "form" in seconds, 'wrap building C in: with stage("form"):')
    need(shared.last_fit["iterations"] is not None,
         "call record_iterations(...) with the number of iterations or sweeps")


METHOD_CHECKS = {
    "matches np.linalg.svd on random data": method_matches_numpy,
    "matches np.linalg.svd on real faces": method_matches_on_faces,
    "k larger than the rank": method_k_above_rank,
    "works in float32": method_float32,
}


# ----------------------------------------------------------------- running

def run_checks(func, checks):
    """Return {check name: None if it passed, else what is wrong}."""
    results = {}
    for name, check in checks.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", interfaces.TemporaryStubWarning)
                check(func)
            results[name] = None
        except Problem as problem:
            results[name] = str(problem)
        except Exception as error:      # a crash inside their code
            last = traceback.extract_tb(error.__traceback__)[-1]
            results[name] = (f"crashed with {type(error).__name__}: {error} "
                             f"({Path(last.filename).name}, line {last.lineno})")
    return results


def all_checks():
    """What to test, as (interface name, owner and part, checks)."""
    source = {"no library solvers, no np.sign": check_source}
    return [
        ("top_k_eigh", "A: subspace iteration", {**source, **SOLVER_CHECKS}),
        ("pca_covariance", "A: Method 1", {
            **source, **METHOD_CHECKS,
            "records timing and iterations": lambda f: method_records(f, True)}),
        ("pca_svd", "B: Method 2", {
            **source, **METHOD_CHECKS,
            "keeps tiny singular values": svd_keeps_small_singular_values,
            "records timing and sweeps": lambda f: method_records(f, False)}),
    ]


def main():
    failed = stubs = 0
    for name, owner, checks in all_checks():
        func = getattr(interfaces, name)
        print(f"\n{owner} ({name})")
        if hasattr(func, "stub_for"):
            stubs += 1
            print("  STUB  not delivered yet; change its SWAP line in "
                  "eigenfaces/interfaces.py")
            continue
        for check, problem in run_checks(func, checks).items():
            print(f"  {'PASS' if problem is None else 'FAIL'}  {check}", flush=True)
            if problem:
                failed += 1
                print(f"        {problem}")
    print()
    if failed:
        print(f"NOT READY: {failed} check(s) failed. Fix these before the final run.")
        return 1
    if stubs:
        print(f"NOT READY: {stubs} of 3 parts are still stubs. Nothing else is wrong.")
        return 2
    print("READY: all three parts are real and pass. Do the final run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
