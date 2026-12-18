"""The functions the team shares, and temporary stand-ins for missing ones.

    top_k_eigh(A, k, tol, max_iter) -> (vals, vecs, n_iter, residuals)   owner A
    pca_fit(X, k) -> (mu, W, lam)                                        all methods

top_k_eigh stops when residuals[i] <= config.residual_limits(vals, tol, dtype)[i]
for every i, or after max_iter iterations.

W is d x r with r <= k: components that rounding error has destroyed are dropped
with a warning. Always take the number of components from W.shape[1], not from k.

TO SWAP IN REAL CODE: change the one line marked SWAP at the bottom, then run
tests/check_handoff.py. The README has the full steps.
Always call these as `interfaces.name(...)`, so that one line is enough.
"""

import functools
import warnings

import numpy as np

from .data import center
from .shared import FewerComponentsWarning, stage, warn_if_fewer  # noqa: F401


class TemporaryStubWarning(UserWarning):
    """Results using this code are NOT final."""


# ======================================================================
# TEMPORARY STUBS. These use np.linalg and must be gone before submission.
# ======================================================================

def _temporary_stub(owner, replaces):
    """Mark a function as a stub and make it warn whenever it is used."""
    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            warnings.warn(f"*** TEMPORARY STUB *** np.linalg is standing in for "
                          f"{owner}'s {replaces}. RESULTS ARE NOT FINAL.",
                          TemporaryStubWarning, stacklevel=2)
            return func(*args, **kwargs)
        wrapper.stub_for = f"{owner}: {replaces}"
        return wrapper
    return decorate


@_temporary_stub("A", "subspace iteration")
def _stub_top_k_eigh(A, k, tol, max_iter):
    """TEMPORARY. Top-k eigenpairs of symmetric A, largest first."""
    vals, vecs = np.linalg.eigh(A)
    vals, vecs = vals[::-1][:k], vecs[:, ::-1][:, :k]
    r = A @ vecs - vecs * vals
    tiny = np.finfo(A.dtype).tiny           # avoids 0/0 when an eigenvalue is 0
    residuals = np.sqrt(np.sum(r * r, axis=0)) / np.maximum(np.abs(vals), tiny)
    return vals, vecs, 1, residuals         # a direct solver: no real iterations


@_temporary_stub("A", "Method 1 (covariance PCA)")
def _stub_pca_covariance(X, k):
    """TEMPORARY. Forms the d x d covariance, so it needs O(d^2) memory."""
    mu, Xc = center(X)
    with stage("form"):
        C = Xc.T @ Xc / (len(X) - 1)
    with stage("solve"):
        lam, W = np.linalg.eigh(C)
    lam, W = lam[::-1][:k], W[:, ::-1][:, :k]
    # lam is sigma^2, so its rounding floor is eps * lam_1.
    keep = lam > np.finfo(C.dtype).eps * lam[0]
    warn_if_fewer(int(np.sum(keep)), k)
    return mu, W[:, keep], lam[keep]


@_temporary_stub("B", "Method 2 (direct SVD PCA)")
def _stub_pca_svd(X, k):
    """TEMPORARY. SVD of the centred data; X^T X is never formed."""
    mu, Xc = center(X)
    with stage("solve"):
        _, sigma, Ut = np.linalg.svd(Xc, full_matrices=False)
    sigma, W = sigma[:k], Ut[:k].T
    # The condition number is not squared here, so the floor is eps * sigma_1.
    keep = sigma > max(Xc.shape) * np.finfo(Xc.dtype).eps * sigma[0]
    warn_if_fewer(int(np.sum(keep)), k)
    return mu, W[:, keep], sigma[keep] ** 2 / (len(X) - 1)


# ======================================================================
# SWAP LINES: replace a whole line with the import written beside it.
# ======================================================================
top_k_eigh = _stub_top_k_eigh          # SWAP: from .subspace import top_k_eigh
pca_covariance = _stub_pca_covariance  # SWAP: from .covariance import pca_covariance
from .direct_svd import pca_svd        # SWAP: from .direct_svd import pca_svd --> swapped


def stubs_in_use():
    """Names of the stubs still active. Updates itself when a line is swapped."""
    return [f.stub_for for f in (top_k_eigh, pca_covariance, pca_svd)
            if hasattr(f, "stub_for")]


# True while any stub above is still in use: every result is then NOT FINAL.
USING_STUBS = len(stubs_in_use()) > 0


def pca_methods():
    """All three methods by name, each with the signature pca_fit(X, k)."""
    from .snapshot import pca_fit as pca_snapshot   # here to avoid a circular import
    return {"covariance": pca_covariance, "svd": pca_svd, "snapshot": pca_snapshot}
