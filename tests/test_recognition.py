"""Tests for recognition.py and the shared stopping rule. sklearn is used here
for checking only."""
import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from eigenfaces import config, interfaces, recognition as rec
from eigenfaces.data import checked_split, load_lfw, load_olivetti
from eigenfaces.snapshot import pca_fit

pytestmark = pytest.mark.filterwarnings(
    "ignore::eigenfaces.interfaces.TemporaryStubWarning")


def test_hand_checked_example():
    # mu = (1, 1, 1), W = first two axes of 3-D space.
    mu, W = np.array([1.0, 1.0, 1.0]), np.eye(3)[:, :2]
    gallery = rec.project(np.array([[4.0, 5, 9], [1, 2, 0]]), mu, W)
    np.testing.assert_array_equal(gallery, [[3, 4], [0, 1]])
    query = rec.project(np.array([[1.0, 3, 7]]), mu, W)
    np.testing.assert_array_equal(query, [[0, 2]])
    # Euclidean: sqrt(9 + 4) and 1. Cosine: 1 - 8/(2*5) = 0.2 and 0.
    # Whitened with lam = (9, 1): (0,2) to (1,4) is sqrt(5), and to (0,1) is 1.
    lam = np.array([9.0, 1.0])
    for metric, want in (("euclidean", [13 ** 0.5, 1]), ("cosine", [0.2, 0]),
                         ("whitened", [5 ** 0.5, 1])):
        got = rec.distances(query, gallery, metric, lam)
        np.testing.assert_allclose(got, [want], atol=1e-15)
        assert rec.predict_1nn(query, gallery, [7, 8], metric, lam)[0] == 8


def test_metrics_can_disagree():
    # (10, 0) points the same way as (1, 0) but is far from it.
    query, gallery = np.array([[1.0, 0.0]]), np.array([[10.0, 0.0], [0.0, 1.0]])
    assert rec.predict_1nn(query, gallery, [0, 1], "cosine")[0] == 0
    assert rec.predict_1nn(query, gallery, [0, 1], "euclidean")[0] == 1


def test_distances_match_a_plain_loop():
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((6, 4)), rng.standard_normal((5, 4))
    loop = [[np.sqrt(np.sum((a - b) ** 2)) for b in B] for a in A]
    np.testing.assert_allclose(rec.distances(A, B, "euclidean"), loop, atol=1e-12)


def test_identical_points_do_not_give_nan():
    # Without the clip, rounding can make the squared distance negative.
    A = np.random.default_rng(1).standard_normal((200, 30)) * 1e3
    D = rec.distances(A, A, "euclidean")
    assert np.all(np.isfinite(D)) and np.all(np.diag(D) < 1e-3)


def test_zero_vectors_in_cosine():
    A = np.array([[0.0, 0.0], [1.0, 0.0]])
    with np.errstate(all="raise"):
        D = rec.distances(A, A, "cosine")
    np.testing.assert_array_equal(D, [[1, 1], [1, 0]])


@pytest.mark.parametrize("load", [load_olivetti, load_lfw])
@pytest.mark.parametrize("metric", config.METRICS)
def test_matches_sklearn_knn_on_real_faces(load, metric):
    faces = load()
    train, test = checked_split(faces, 0)
    mu, W, lam = pca_fit(faces.X[train], 30)
    G, Q = (rec.project(faces.X[i], mu, W) for i in (train, test))
    y = faces.labels
    pred = rec.predict_1nn(Q, G, y[train], metric, lam)
    scale = np.sqrt(lam) if metric == "whitened" else 1
    knn = KNeighborsClassifier(1, algorithm="brute",
                               metric="cosine" if metric == "cosine" else "euclidean")
    np.testing.assert_array_equal(
        pred, knn.fit(G / scale, y[train]).predict(Q / scale))
    assert rec.balanced_accuracy(y[test], pred) == pytest.approx(
        balanced_accuracy_score(y[test], pred))


def test_accuracy_and_balanced_accuracy():
    y, always_zero = np.array([0, 0, 0, 1]), np.zeros(4, int)
    assert rec.accuracy(y, always_zero) == 0.75
    assert rec.balanced_accuracy(y, always_zero) == 0.5


def test_works_with_fewer_components_than_k():
    X = np.random.default_rng(2).random((6, 20))
    with pytest.warns(interfaces.FewerComponentsWarning, match="only 5"):
        mu, W, lam = pca_fit(X, 50)
    Z = rec.project(X, mu, W)
    for metric in config.METRICS:
        np.testing.assert_array_equal(
            rec.predict_1nn(Z, Z, np.arange(6), metric, lam), np.arange(6))


def test_bad_input_rejected():
    Z = np.ones((2, 2))
    for args in ((Z, Z, "manhattan"), (Z, np.ones((2, 3)), "cosine"),
                 (np.ones((2, 0)), np.ones((2, 0)), "cosine"),
                 (Z, Z, "whitened", np.array([1.0, 0.0]))):
        with pytest.raises(ValueError):
            rec.distances(*args)


# -------------------------------------------------- shared stopping rule

def test_residual_limits():
    eps = np.finfo(float).eps
    got = config.residual_limits([1.0, 1e-9, 0.0], 1e-10, np.float64)
    np.testing.assert_allclose(got, [1e-10, 10 * eps * 1e9, np.inf])
    assert config.residual_limits([1.0], 1e-10, np.float32)[0] > 1e-7


def test_snapshot_warns_if_solver_misses_the_tolerance(monkeypatch):
    real = interfaces.top_k_eigh

    def sloppy(A, k, tol, max_iter):
        vals, vecs, n_iter, _ = real(A, k, tol, max_iter)
        return vals, vecs, n_iter, np.full(k, 1e-3)

    monkeypatch.setattr(interfaces, "top_k_eigh", sloppy)
    with pytest.warns(RuntimeWarning, match="shared tolerance"):
        pca_fit(np.random.default_rng(3).random((10, 20)), 3)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("load", [load_olivetti, load_lfw])
def test_floor_is_reachable_on_real_faces(load, dtype):
    # Every component, including the hardest trailing ones, must be able to meet
    # the rule; otherwise the solver would always run to MAX_ITER.
    faces = load()
    X = faces.X[checked_split(faces, 0)[0]].astype(dtype)
    pca_fit(X, len(X) - 1)
