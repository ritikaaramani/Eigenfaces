"""Tests for projection, distances and 1-NN. sklearn is used only to check."""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from eigenfaces import recognition as rec

# Hand-made example: 4 gallery codes in 2-D, people 0, 1, 2, 3.
GALLERY = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [3.0, 4.0]])
LABELS = np.array([0, 1, 2, 3])


def test_hand_checked_distances():
    D = rec.euclidean(GALLERY[:1], GALLERY)         # from (0, 0) to each point
    np.testing.assert_allclose(D, [[0, 3, 4, 5]])   # 3-4-5 triangle
    query = np.array([[2.9, 0.2], [0.1, 3.0]])      # near person 1, near person 2
    np.testing.assert_array_equal(rec.predict_1nn(query, GALLERY, LABELS, "euclidean"),
                                  [1, 2])


def test_whitened_scales_each_coordinate():
    # lam = (9, 16): (3, 0) becomes (1, 0) and (0, 4) becomes (0, 1).
    D = rec.whitened(GALLERY[:1], GALLERY, np.array([9.0, 16.0]))
    np.testing.assert_allclose(D, [[0, 1, 1, np.sqrt(2)]])


def test_projection():
    X = np.array([[1.0, 2.0, 3.0]])
    mu = np.array([1.0, 1.0, 1.0])
    W = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    np.testing.assert_allclose(rec.project(X, mu, W), [[0, 1]])


def test_agrees_with_sklearn_knn():
    rng = np.random.default_rng(0)
    gallery, query = rng.standard_normal((40, 5)), rng.standard_normal((15, 5))
    labels = rng.integers(0, 4, size=40)
    for metric in ("euclidean", "cosine"):
        knn = KNeighborsClassifier(n_neighbors=1, metric=metric).fit(gallery, labels)
        np.testing.assert_array_equal(rec.predict_1nn(query, gallery, labels, metric),
                                      knn.predict(query))


def test_cosine_with_a_zero_vector_is_not_nan():
    D = rec.cosine(np.zeros((1, 2)), GALLERY)
    assert not np.any(np.isnan(D))
    np.testing.assert_allclose(D, 1)


def test_balanced_accuracy():
    y_true = np.array([0, 0, 0, 1])
    y_pred = np.array([0, 0, 0, 0])                 # always guess person 0
    assert rec.accuracy(y_true, y_pred) == 0.75
    assert rec.balanced_accuracy(y_true, y_pred) == 0.5
