"""Check A's and B's code before the final run (owner: D).

Run:  python tests/check_handoff.py

Checks whatever is on the SWAP lines of eigenfaces/interfaces.py and prints one
FAIL line per problem. Exit code: 0 = ready, 1 = a problem, 2 = a stub is still in use.
This file is in tests/ because it uses np.linalg for the reference answers.
"""

import inspect
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eigenfaces import interfaces       # noqa: E402
from experiments.amplification import synthetic_ill_conditioned   # noqa: E402

BANNED = ("np.linalg", "numpy.linalg", "scipy", "sklearn", "np.sign", "polyfit")
TOL = 1e-8          # eigenvalues, relative to the largest, and orthonormality
SUBSPACE_TOL = 1e-6  # an eigenvector error can be 1/(eigenvalue gap) times larger


def banned_calls(func):
    """Text search of the file that defines func, ignoring # comments and docstrings
    (a docstring saying "no np.linalg is used" is not a call)."""
    path = Path(inspect.getsourcefile(func))
    problems = []
    in_docstring = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        quotes = line.count('"""')
        if quotes == 1:                         # a docstring opens or closes here
            in_docstring = not in_docstring
        if quotes or in_docstring:
            continue
        code = line.split("#")[0]
        for word in BANNED:
            if word in code:
                problems.append(f"{path.name} line {number} uses {word}, which is banned")
    return problems


def same_subspace(V, U):
    """|| V V^T - U U^T ||: 0 when the columns span the same space, whatever
    their signs. Cost O(d^2 k)."""
    return np.linalg.norm(V @ V.T - U @ U.T)


def check_solver(top_k_eigh):
    """top_k_eigh(A, k, tol, max_iter) on a small symmetric matrix: values sorted
    largest first and equal to np.linalg.eigh's, vectors orthonormal and right."""
    B = np.random.default_rng(0).standard_normal((30, 30))
    A, k = B @ B.T, 5
    vals, vecs = top_k_eigh(A, k, 1e-10, 1000)[:2]
    true_vals, true_vecs = np.linalg.eigh(A)
    true_vals, true_vecs = true_vals[::-1][:k], true_vecs[:, ::-1][:, :k]
    problems = []
    if np.shape(vals) != (k,) or np.shape(vecs) != (30, k):
        return [f"shapes {np.shape(vals)} and {np.shape(vecs)}, expected ({k},) and (30, {k})"]
    if np.any(np.diff(vals) > 0):
        problems.append("eigenvalues are not sorted largest first")
    if np.linalg.norm(vecs.T @ vecs - np.eye(k)) > TOL:
        problems.append("eigenvectors are not orthonormal")
    if np.max(np.abs(vals - true_vals)) > TOL * true_vals[0]:
        problems.append("eigenvalues differ from np.linalg.eigh")
    if same_subspace(vecs, true_vecs) > SUBSPACE_TOL:
        problems.append("eigenvectors span the wrong space")
    return problems


def check_method(pca_fit, X, k):
    """pca_fit(X, k) -> (mu, W, lam): mu is the mean row, W (d x r, r <= k) has
    orthonormal columns spanning the same space as the SVD's, lam = sigma^2/(n-1)."""
    n, d = X.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # fewer than k columns is allowed
        mu, W, lam = pca_fit(X, k)
    r = W.shape[1]                              # the interface allows r <= k
    _, sigma, Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    true_lam, true_W = sigma ** 2 / (n - 1), Vt.T
    m = min(r, n - 1)                           # centred data has rank n - 1 at most
    problems = []
    if not 1 <= r <= min(k, n) or W.shape[0] != d or np.shape(lam) != (r,):
        return [f"W is {W.shape} and lam {np.shape(lam)}: expected ({d}, r), (r,), r <= {k}"]
    if np.max(np.abs(mu - X.mean(axis=0))) > 1e-12:
        problems.append("mu is not the mean of the rows of X")
    if np.linalg.norm(W.T @ W - np.eye(r)) > TOL:
        problems.append("the columns of W are not orthonormal")
    if np.max(np.abs(lam[:m] - true_lam[:m])) > TOL * true_lam[0]:
        problems.append("lam is wrong: it must be sigma^2 / (n - 1), largest first")
    if same_subspace(W[:, :m], true_W[:, :m]) > SUBSPACE_TOL:
        problems.append("W spans the wrong space")
    return problems


def check_both_methods(pca_fit):
    """A normal case, and k above the rank (12 rows give rank 11, but k = 20)."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((40, 60)) * 0.8 ** np.arange(60) + 5
    small = rng.standard_normal((12, 30))
    return check_method(pca_fit, X, 5) + check_method(pca_fit, small, 20)


def check_small_singular_values(pca_svd):
    """Method 2 only. sigma falls from 1 to 1e-9. Forming X^T X squares the condition
    number: sigma^2 = 1e-18 is far below its rounding error eps * sigma_1^2 = 2e-16,
    so a Method 2 that is secretly Method 1 loses the trailing values. A true SVD of X
    keeps them to about 7 digits."""
    X, sigma = synthetic_ill_conditioned(smallest=1e-9)        # seeded, 60 x 500
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # dropping components is the failure
        lam = pca_svd(X, len(sigma))[2]
    found = np.sqrt(np.maximum(lam, 0) * (len(X) - 1))         # back from lam to sigma
    if len(found) < len(sigma) or np.max(np.abs(found / sigma - 1)) > 1e-3:
        return ["tiny singular values were lost, as if X^T X had been formed"]
    return []


def check_method_2(pca_svd):
    """Everything Method 1 must pass, plus the tiny singular values."""
    return check_both_methods(pca_svd) + check_small_singular_values(pca_svd)


def run(name, func, check):
    """Print PASS or one FAIL line per problem. Returns the number of problems."""
    try:
        problems = banned_calls(func) + check(func)
    except Exception as error:                  # their code crashed
        problems = [f"crashed: {type(error).__name__}: {error}"]
    for problem in problems:
        print(f"  FAIL {name}: {problem}")
    if not problems:
        print(f"  PASS {name}")
    return len(problems)


def main():
    """Check every SWAP line that is no longer a stub."""
    parts = (("top_k_eigh", "A", check_solver),
             ("pca_covariance", "A", check_both_methods),
             ("pca_svd", "B", check_method_2))
    failed = stubs = 0
    for name, owner, check in parts:
        func = getattr(interfaces, name)
        if hasattr(func, "stub_for"):           # still the temporary stand-in
            print(f"  STUB {name} ({owner}): change its SWAP line in interfaces.py")
            stubs += 1
        else:
            failed += run(name, func, check)
    if failed:
        print(f"NOT READY: {failed} problem(s).")
        return 1
    if stubs:
        print(f"NOT READY: {stubs} stub(s) still in use, nothing else wrong.")
        return 2
    print("READY: all three parts are real and pass. Do the final run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
