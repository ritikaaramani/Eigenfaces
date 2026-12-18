"""Tests for splits and centring."""
import numpy as np
import pytest

from eigenfaces.data import center, check_split, split_per_person

# 3 people with 10, 4 and 2 images: an imbalanced, made-up dataset.
LABELS = np.array([0] * 10 + [1] * 4 + [2] * 2)


def test_split_has_no_overlap_and_uses_every_row():
    train, test = split_per_person(LABELS, seed=0)
    assert len(set(train) & set(test)) == 0
    assert sorted(list(train) + list(test)) == list(range(len(LABELS)))


def test_everyone_is_in_both_parts():
    train, test = split_per_person(LABELS, seed=0)
    assert set(LABELS[train]) == {0, 1, 2}
    assert set(LABELS[test]) == {0, 1, 2}
    assert np.sum(LABELS[test] == 0) == 3           # 30% of 10


def test_same_seed_same_split():
    first, second = split_per_person(LABELS, 1), split_per_person(LABELS, 1)
    np.testing.assert_array_equal(first[0], second[0])


def test_check_split_catches_a_leak():
    train, test = split_per_person(LABELS, seed=0)
    with pytest.raises(AssertionError):
        check_split(LABELS, np.append(train, test[0]), test)


def test_centred_rows_sum_to_zero():
    X = np.random.default_rng(0).random((5, 3))
    mu, Xc = center(X)
    np.testing.assert_allclose(Xc.sum(axis=0), 0, atol=1e-14)
    np.testing.assert_allclose(mu + Xc, X)
