"""Projection, distances and the 1-NN classifier (owner: C).

Works with any PCA method, because it only needs (mu, W, lam). The number of
components is always taken from the arrays, never assumed to be k.
"""

import numpy as np


def project(X, mu, W):
    """z = W^T (x - mu) for every row of X. Returns n x r codes. Cost O(ndr).

    The columns of W are orthonormal, so z holds the coordinates of the closest
    point to x - mu inside the face space: d pixels become r numbers.
    """
    return (X - mu) @ W


def distances(A, B, metric, lam=None):
    """All distances between rows of A (a x r) and rows of B (b x r): a x b.

    euclidean: ||a - b||
    cosine:    1 - a.b / (||a|| ||b||). Uses direction only, not length.
    whitened:  Euclidean after dividing coordinate i by sqrt(lam_i), its standard
               deviation. Every eigenface then counts equally (Mahalanobis
               distance in the face space).

    Cost: O(a b r).
    """
    if A.shape[1] == 0 or A.shape[1] != B.shape[1]:
        raise ValueError("codes must have the same, non-zero number of components")

    if metric == "whitened":
        lam = np.asarray(lam)
        if lam.shape != (A.shape[1],) or np.any(lam <= 0):
            raise ValueError("whitening needs one positive eigenvalue per component")
        scale = np.sqrt(lam)
        return distances(A / scale, B / scale, "euclidean")

    if metric == "cosine":
        # A zero-length code (a face equal to the mean face) has no direction.
        # We define its cosine with anything as 0, so its distance is 1: neither
        # similar nor opposite. This also avoids 0/0 = NaN.
        similarity = _unit_rows(A) @ _unit_rows(B).T
        return 1 - np.clip(similarity, -1, 1)

    if metric == "euclidean":
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b turns the double loop over
        # pairs into one matrix product. For nearly equal a and b the terms
        # cancel and rounding can give a tiny negative, hence the clip at 0.
        a2 = np.sum(A * A, axis=1)[:, None]
        b2 = np.sum(B * B, axis=1)[None, :]
        return np.sqrt(np.maximum(a2 + b2 - 2 * (A @ B.T), 0))

    raise ValueError(f"unknown metric {metric!r}")


def _unit_rows(Z):
    length = np.sqrt(np.sum(Z * Z, axis=1, keepdims=True))
    return Z / np.where(length == 0, 1, length)     # zero rows stay zero


def nearest_matches(query, gallery, metric, lam=None, m=5):
    """The m closest gallery rows for each query row, closest first.

    Returns (indices, distances), each (number of queries) x m. The first column
    is the 1-NN match.
    """
    D = distances(query, gallery, metric, lam)
    order = np.argsort(D, axis=1, kind="stable")[:, :m]
    return order, np.take_along_axis(D, order, axis=1)


def predict_1nn(query, gallery, gallery_labels, metric, lam=None):
    """Give each query face the label of its closest gallery face."""
    nearest = np.argmin(distances(query, gallery, metric, lam), axis=1)
    return np.asarray(gallery_labels)[nearest]


def accuracy(y_true, y_pred):
    """Fraction correct (the main metric)."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def balanced_accuracy(y_true, y_pred):
    """Average of each person's own accuracy, so everyone counts equally.

    Always guessing one person scores 1 / (number of people), however many
    images that person has.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean([np.mean(y_pred[y_true == person] == person)
                          for person in np.unique(y_true)]))
