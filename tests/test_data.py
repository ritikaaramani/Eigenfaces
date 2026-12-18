"""Tests for data.py. Loader and split tests use the real datasets; the tiny
arrays below only check the logic of individual functions."""
import numpy as np
import pytest

from eigenfaces import config, data as D


@pytest.fixture(scope="module", params=["olivetti", "lfw"])
def faces(request):
    return {"olivetti": D.load_olivetti, "lfw": D.load_lfw}[request.param]()


@pytest.fixture(scope="module")
def olivetti():
    return D.load_olivetti()


def test_loaded_data(faces):
    n = len(faces.labels)
    assert faces.X.shape == (n, faces.images[0].size)
    assert faces.X.dtype == np.float64
    assert faces.X.min() >= 0 and faces.X.max() <= 1
    assert not faces.upsampled
    counts = np.bincount(faces.labels)
    assert len(counts) == len(faces.people)
    if faces.name == "olivetti":
        assert faces.X.shape == (400, 4096) and np.all(counts == 10)
    else:
        assert counts.min() >= config.LFW_MIN_FACES


def test_row_is_the_flattened_image(olivetti):
    np.testing.assert_array_equal(olivetti.X[7].reshape(64, 64), olivetti.images[7])


def test_real_splits_are_valid(faces):
    splits = [D.checked_split(faces, seed) for seed in config.SEEDS]
    for _, test in splits:
        share = np.bincount(faces.labels[test]) / np.bincount(faces.labels)
        assert np.all(np.abs(share - config.TEST_FRACTION) < 0.01)
    # Same seed gives the same split; different seeds give different ones.
    again = D.checked_split(faces, config.SEEDS[0])
    np.testing.assert_array_equal(again[1], splits[0][1])
    assert len({tuple(test) for _, test in splits}) == len(config.SEEDS)


def test_check_split_catches_each_fault():
    X = np.arange(8.0).reshape(4, 2)
    y = np.array([0, 0, 1, 1])
    D.check_split(X, y, np.array([0, 2]), np.array([1, 3]))
    with pytest.raises(AssertionError, match="same row"):
        D.check_split(X, y, np.array([0, 1, 2]), np.array([1, 3]))
    with pytest.raises(AssertionError, match="every row"):
        D.check_split(X, y, np.array([0, 2]), np.array([1]))
    with pytest.raises(AssertionError, match="missing"):
        D.check_split(X, y, np.array([0, 1, 2]), np.array([3]))
    X[1] = X[0]
    with pytest.raises(AssertionError, match="identical image"):
        D.check_split(X, y, np.array([0, 2]), np.array([1, 3]))


def test_split_needs_two_images_per_person():
    with pytest.raises(ValueError):
        D.split_per_person([0, 0, 1], seed=0)


def test_resizing(olivetti):
    assert len(config.SCALING_SIDES) >= 5
    few = D.replace(olivetti, images=olivetti.images[:3], labels=olivetti.labels[:3])
    for side in config.SCALING_SIDES:
        out = D.resize_faces(few, (side, side))
        assert out.X.shape == (3, side * side)
        assert out.X.min() >= 0 and out.X.max() <= 1
        # Resizing should roughly keep each picture's brightness.
        np.testing.assert_allclose(out.X.mean(axis=1), few.X.mean(axis=1), atol=0.01)
        assert out.upsampled == (side > 64)
        if side > 64:
            with pytest.raises(ValueError, match="upsampled"):
                D.require_valid_for_accuracy(out)
        else:
            D.require_valid_for_accuracy(out)


def test_center():
    X = np.array([[1.0, 2.0], [3.0, 6.0]])
    before = X.copy()
    mu, Xc = D.center(X)
    np.testing.assert_array_equal(mu, [2, 4])
    np.testing.assert_array_equal(Xc, [[-1, -2], [1, 2]])
    np.testing.assert_array_equal(X, before)


def test_center_uses_training_rows_only(olivetti):
    train, test = D.checked_split(olivetti, 0)
    mu, Xc = D.center(olivetti.X[train])
    np.testing.assert_allclose(Xc.mean(axis=0), 0, atol=1e-14)
    # The test faces have a different mean, so a leak would be visible.
    assert np.abs(mu - olivetti.X.mean(axis=0)).max() > 1e-4


def test_majority_baseline():
    assert D.majority_baseline([0, 0, 1], [0, 1, 1, 1]) == 0.25


def test_failed_download_stops():
    def broken():
        raise OSError("no network")
    with pytest.raises(RuntimeError, match="No substitute data"):
        D._fetch("Olivetti", broken)
