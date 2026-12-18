"""Projection, distances and 1-nearest-neighbour recognition (owner: C)."""

import numpy as np


def project(X, mu, W):
    """Codes z = W^T (x - mu), one row per face. Cost O(ndk)."""
    return (X - mu) @ W


def euclidean(A, B):
    """||a - b|| for all row pairs, via ||a||^2 + ||b||^2 - 2 a.b. Cost O(abk)."""
    A_squared = np.sum(A * A, axis=1)[:, None]      # column of ||a||^2
    B_squared = np.sum(B * B, axis=1)[None, :]      # row of ||b||^2
    D_squared = A_squared + B_squared - 2 * (A @ B.T)
    return np.sqrt(np.maximum(D_squared, 0))        # rounding can give -1e-16


def cosine(A, B):
    """1 - a.b / (||a|| ||b||) for all row pairs. A zero code gets distance 1."""
    norm_A = np.sqrt(np.sum(A * A, axis=1))
    norm_B = np.sqrt(np.sum(B * B, axis=1))
    norm_A[norm_A == 0] = 1                         # avoid 0/0: cosine becomes 0
    norm_B[norm_B == 0] = 1
    return 1 - (A @ B.T) / np.outer(norm_A, norm_B)


def whitened(A, B, lam):
    """Euclidean after dividing coordinate i by sqrt(lam_i) (Mahalanobis)."""
    return euclidean(A / np.sqrt(lam), B / np.sqrt(lam))


def distances(A, B, metric, lam=None):
    """All distances between rows of A and rows of B with the named metric."""
    if metric == "euclidean":
        return euclidean(A, B)
    if metric == "cosine":
        return cosine(A, B)
    return whitened(A, B, lam)


def predict_1nn(query, gallery, gallery_labels, metric, lam=None):
    """Label of the closest gallery code for each query code."""
    closest = np.argmin(distances(query, gallery, metric, lam), axis=1)
    return gallery_labels[closest]


def nearest_matches(query, gallery, metric, lam=None, m=5):
    """Indices and distances of the m closest gallery codes, closest first."""
    D = distances(query, gallery, metric, lam)
    order = np.argsort(D, axis=1)[:, :m]
    return order, np.take_along_axis(D, order, axis=1)


def accuracy(y_true, y_pred):
    """Correct / total."""
    return np.mean(y_true == y_pred)


def balanced_accuracy(y_true, y_pred):
    """Mean over people of each person's own accuracy."""
    return np.mean([np.mean(y_pred[y_true == person] == person)
                    for person in np.unique(y_true)])
