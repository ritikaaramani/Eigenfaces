"""Small-case validation of all three methods against sklearn PCA (owner: B).
sklearn is used here only as the reference answer."""

import numpy as np
import pytest
from sklearn.decomposition import PCA

from eigenfaces.covariance import pca_covariance
from eigenfaces.direct_svd import pca_svd
from eigenfaces.snapshot import pca_fit as pca_snapshot
from eigenfaces.validation import principal_angles


@pytest.mark.parametrize("pca_fit", [pca_covariance, pca_svd, pca_snapshot],
                         ids=["method1_covariance", "method2_svd", "method3_snapshot"])
def test_method_matches_sklearn(pca_fit):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 60))
    k = 10

    mu, W_ours, eig_ours = pca_fit(X, k)

    sk_pca = PCA(n_components=k)
    sk_pca.fit(X)
    W_sk = sk_pca.components_.T
    eig_sk = sk_pca.explained_variance_

    max_angle = float(np.max(principal_angles(W_ours, W_sk)))
    max_eig_diff = float(np.max(np.abs(eig_ours - eig_sk)))

    assert W_ours.shape == (60, k)
    assert np.allclose(mu, sk_pca.mean_)
    assert max_angle < 1e-6
    assert max_eig_diff < 1e-6
