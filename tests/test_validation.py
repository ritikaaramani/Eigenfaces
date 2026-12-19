"""Small-case validation of Method 2 against sklearn PCA (owner: B)."""

import numpy as np
from sklearn.decomposition import PCA

from eigenfaces.direct_svd import pca_svd
from eigenfaces.validation import principal_angles


def test_pca_svd_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 60))
    k = 10

    _, W_ours, eig_ours = pca_svd(X, k)

    sk_pca = PCA(n_components=k)
    sk_pca.fit(X)
    W_sk = sk_pca.components_.T
    eig_sk = sk_pca.explained_variance_

    max_angle = float(np.max(principal_angles(W_ours, W_sk)))
    max_eig_diff = float(np.max(np.abs(eig_ours - eig_sk)))

    assert max_angle < 1e-6
    assert max_eig_diff < 1e-6