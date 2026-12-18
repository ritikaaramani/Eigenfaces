"""Projection, distances and the 1-nearest-neighbour classifier (owner: C).

Works with any PCA method, because it only needs (mu, W, lam).
"""

import numpy as np


def project(X, mu, W):
    """Codes z = W^T (x - mu) for every row x of X: n x d -> n x k. Cost O(ndk)."""
    return (X - mu) @ W


def euclidean(A, B):
    """All distances ||a - b|| between rows of A (a x k) and B (b x k): a x b.

    Uses ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b, so it is one matrix
    product instead of a double loop over pairs. Cost O(abk).
    """
    A_squared = np.sum(A * A, axis=1)[:, None]      # a x 1 column of ||a||^2
    B_squared = np.sum(B * B, axis=1)[None, :]      # 1 x b row of ||b||^2
    D_squared = A_squared + B_squared - 2 * (A @ B.T)
    # Rounding can make a tiny negative when a and b are nearly equal.
    return np.sqrt(np.maximum(D_squared, 0))


def cosine(A, B):
    """All distances 1 - a.b / (||a|| ||b||): 0 = same direction. Cost O(abk)."""
    norm_A = np.sqrt(np.sum(A * A, axis=1))
    norm_B = np.sqrt(np.sum(B * B, axis=1))
    # A zero code (a face equal to the mean face) has no direction. Dividing by
    # 1 instead of 0 makes its cosine 0, so its distance is 1, never 0/0 = NaN.
    norm_A[norm_A == 0] = 1
    norm_B[norm_B == 0] = 1
    return 1 - (A @ B.T) / np.outer(norm_A, norm_B)


def whitened(A, B, lam):
    """Euclidean distance after dividing coordinate i by sqrt(lam_i).

    Every eigenface then has variance 1 and counts equally: this is the
    Mahalanobis distance inside the face space. Cost O(abk).
    """
    return euclidean(A / np.sqrt(lam), B / np.sqrt(lam))


def distances(A, B, metric, lam=None):
    """All distances between rows of A and rows of B with the named metric."""
    if metric == "euclidean":
        return euclidean(A, B)
    if metric == "cosine":
        return cosine(A, B)
    if metric == "whitened":
        return whitened(A, B, lam)
    raise ValueError(f"unknown metric {metric}")


def predict_1nn(query, gallery, gallery_labels, metric, lam=None):
    """Label of the closest gallery code, for each query code. Cost O(abk)."""
    D = distances(query, gallery, metric, lam)
    closest = np.argmin(D, axis=1)          # one gallery row per query row
    return gallery_labels[closest]


def nearest_matches(query, gallery, metric, lam=None, m=5):
    """The m closest gallery rows for each query, closest first (for the demo).

    Returns (indices, distances), each (number of queries) x m.
    """
    D = distances(query, gallery, metric, lam)
    order = np.argsort(D, axis=1)[:, :m]
    return order, np.take_along_axis(D, order, axis=1)


def accuracy(y_true, y_pred):
    """Fraction of faces given the right person: correct / total."""
    return np.mean(y_true == y_pred)


def balanced_accuracy(y_true, y_pred):
    """Mean over people of each person's own accuracy, so everyone counts equally.

    On LFW one person is 41% of the images; always guessing them scores 41%
    accuracy but only 1/7 = 14% balanced accuracy.
    """
    per_person = []
    for person in np.unique(y_true):
        mine = y_true == person
        per_person.append(np.mean(y_pred[mine] == person))
    return np.mean(per_person)
