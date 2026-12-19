"""The functions the team shares.

    top_k_eigh(A, k, tol, max_iter) -> (vals, vecs, n_iter, residuals)   owner A
    pca_fit(X, k) -> (mu, W, lam)                                        all methods

top_k_eigh stops when residuals[i] <= config.residual_limits(vals, tol, dtype)[i]
for every i, or after max_iter iterations.

W is d x r with r <= k: components that rounding error has destroyed are dropped
with a warning. Always take the number of components from W.shape[1], not from k.

Always call these as `interfaces.name(...)`, so that the SWAP lines below are the
only place that says which code is used.
"""

from .shared import FewerComponentsWarning  # noqa: F401  (used as interfaces.FewerComponentsWarning)

# ======================================================================
# SWAP LINES: the real code of A and B. During development these lines
# pointed at temporary np.linalg stand-ins; none is left.
# ======================================================================
from .subspace import top_k_eigh
from .covariance import pca_covariance
from .direct_svd import pca_svd


def stubs_in_use():
    """Names of any temporary stand-ins on the SWAP lines. A stand-in is marked
    with a `stub_for` attribute; none is left, so this returns []. Every result
    made while it is not empty is marked NOT FINAL."""
    return [f.stub_for for f in (top_k_eigh, pca_covariance, pca_svd)
            if hasattr(f, "stub_for")]


# True while any stand-in is in use: every result is then NOT FINAL.
USING_STUBS = len(stubs_in_use()) > 0


def pca_methods():
    """All three methods by name, each with the signature pca_fit(X, k)."""
    from .snapshot import pca_fit as pca_snapshot   # here to avoid a circular import
    return {"covariance": pca_covariance, "svd": pca_svd, "snapshot": pca_snapshot}
