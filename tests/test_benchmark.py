"""Tests for the benchmark harness and the table made from it."""
import numpy as np
import pytest

from eigenfaces import config
from experiments import benchmark, make_table

pytestmark = pytest.mark.filterwarnings(
    "ignore::eigenfaces.interfaces.TemporaryStubWarning")


def test_one_case_measures_every_method():
    X = np.random.default_rng(0).standard_normal((80, 100))
    rows = benchmark.run_case("d", X, repeats=2, k=10)
    assert [r["method"] for r in rows] == list(make_table.METHODS)
    for r in rows:
        assert r["status"] == "ok" and (r["n"], r["d"]) == (80, 100)
        assert 0 < r["solve_seconds"] <= r["seconds"] and r["peak_mb"] > 0
    assert rows[2]["form_seconds"] > 0 and rows[2]["iterations"] >= 1   # snapshot


def test_peak_memory_sees_a_known_allocation():
    # np.ones(1_000_000) is 8 MB of float64.
    def allocate(X, k):
        return np.ones(1_000_000)
    assert benchmark.peak_memory_mb(allocate, None, 1) == pytest.approx(8, rel=0.05)


def test_too_big_sizes_are_skipped_and_recorded(monkeypatch):
    monkeypatch.setattr(config, "MEMORY_FRACTION", 0.0)       # no memory at all
    rows = benchmark.run_case("d", np.ones((20, 30)), repeats=1, k=5)
    assert all(r["status"] == "skipped" and "MB" in r["reason"] for r in rows)
    assert all(r["seconds"] is None for r in rows)


def fake_bench():
    """Made-up times that follow the theory exactly, to test the arithmetic.
    Method 1 at d = 1600 is recorded as skipped."""
    rows = []
    for sweep, sizes in (("d", (100, 200, 400, 800, 1600)), ("n", (60, 120, 240, 480))):
        for method in make_table.METHODS:
            for size in sizes:
                t = 1e-6 * size ** make_table.THEORY[sweep, method]
                skip = method == "covariance" and size == 1600
                rows.append(dict(sweep=sweep, method=method, k=50,
                                 n=size if sweep == "n" else 200,
                                 d=size if sweep == "d" else 900,
                                 status="skipped" if skip else "ok",
                                 reason="too big" if skip else "",
                                 seconds=t, form_seconds=t / 4, solve_seconds=t / 2,
                                 peak_mb=1.0))
    return rows


def test_slopes_recover_the_theory():
    totals = [s for s in make_table.fit_slopes(fake_bench()) if s["part"] == "total"]
    assert len(totals) == 6
    for s in totals:
        assert s["slope"] == pytest.approx(s["theory"])


def test_table_uses_k_50_and_lists_skipped_sizes():
    acc = [dict(dataset=d, seed=s, method=m, metric=metric, k=k, baseline=0.1,
                accuracy=0.5 if k == config.HEADLINE_K else 0.99, balanced_accuracy=0.4)
           for d in ("olivetti", "lfw") for s in (0, 1) for m in make_table.METHODS
           for metric in config.METRICS for k in (20, config.HEADLINE_K)]
    bench = fake_bench()
    text = make_table.comparison(acc, bench, make_table.fit_slopes(bench))
    assert "50.0% ± 0.0%" in text and "99" not in text    # the better k = 20 is unused
    assert "d = 1600: too big" in text and "d = 800" in text
    assert "2.00 / 2" in text
