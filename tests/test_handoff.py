"""Tests for check_handoff.py: it must accept correct code and explain each kind of
mistake. Correct code here means the np.linalg stubs."""
import numpy as np
import pytest

import check_handoff as ch
from eigenfaces import interfaces

pytestmark = pytest.mark.filterwarnings(
    "ignore::eigenfaces.interfaces.TemporaryStubWarning")

good_solver = interfaces._stub_top_k_eigh
good_method = interfaces._stub_pca_svd


def problems(func, checks):
    return " | ".join(p for p in ch.run_checks(func, checks).values() if p)


def test_correct_code_passes():
    assert problems(good_solver, ch.SOLVER_CHECKS) == ""
    assert problems(good_method, ch.METHOD_CHECKS) == ""
    assert problems(interfaces._stub_pca_covariance, ch.METHOD_CHECKS) == ""
    ch.svd_keeps_small_singular_values(good_method)


def change_solver(edit):
    return lambda A, k, tol, max_iter: edit(*good_solver(A, k, tol, max_iter))


@pytest.mark.parametrize("edit,message", [
    (lambda v, V, i, r: (v, V), "must return the tuple"),
    (lambda v, V, i, r: (v[::-1], V[:, ::-1], i, r), "sorted largest first"),
    (lambda v, V, i, r: (v, 2 * V, i, r), "not orthonormal"),
    (lambda v, V, i, r: (v, V.T, i, r), "vecs has shape"),
    (lambda v, V, i, r: (v * 1.01, V, i, r), "eigenvalues are wrong"),
    (lambda v, V, i, r: (v, V, 0, r), "n_iter must be"),
    (lambda v, V, i, r: (v, V, i, r + 1), "reported residuals"),
    (lambda v, V, i, r: (v.astype(float), V.astype(float), i, r), "expected float32"),
    (lambda v, V, i, r: 1 / 0, "crashed with ZeroDivisionError"),
])
def test_solver_mistakes_are_explained(edit, message):
    assert message in problems(change_solver(edit), ch.SOLVER_CHECKS)


def change_method(edit):
    return lambda X, k: edit(X, *good_method(X, k))


@pytest.mark.parametrize("edit,message", [
    (lambda X, m, W, l: (m, W.T, l), "W has shape"),
    (lambda X, m, W, l: (m, W, l * (len(X) - 1)), "sigma^2 / (n - 1)"),
    (lambda X, m, W, l: (m * 0, W, l), "mu is not the mean"),
    (lambda X, m, W, l: (m, np.roll(W, 1, axis=0), l), "wrong subspace"),
])
def test_method_mistakes_are_explained(edit, message):
    assert message in problems(change_method(edit), ch.METHOD_CHECKS)


def test_hidden_gram_matrix_is_caught():
    # Method 1 gives correct answers on faces, but it is not a direct SVD.
    with pytest.raises(ch.Problem, match="as if X.T X"):
        ch.svd_keeps_small_singular_values(interfaces._stub_pca_covariance)


def test_missing_records_are_caught():
    with pytest.raises(ch.Problem, match="record_iterations"):
        ch.method_records(good_method, needs_form=False)


def test_banned_calls_are_caught():
    with pytest.raises(ch.Problem, match="np.linalg"):
        ch.check_source(good_solver)
    from eigenfaces.jacobi_eig import jacobi_eigh
    from eigenfaces.qr import householder_qr
    ch.check_source(jacobi_eigh)
    ch.check_source(householder_qr)


def test_our_own_pipeline_uses_no_banned_calls():
    from eigenfaces import lsfit, recognition, snapshot
    for func in (lsfit.fit_loglog, recognition.distances, snapshot.pca_fit):
        ch.check_source(func)
