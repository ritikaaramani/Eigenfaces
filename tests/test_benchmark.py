"""Tests for the benchmark harness and the table made from it."""
import numpy as np
import pytest

from eigenfaces import config, interfaces, shared
from experiments import benchmark, common, make_table

pytestmark = pytest.mark.filterwarnings(
    "ignore::eigenfaces.interfaces.TemporaryStubWarning")


@pytest.fixture
def X():
    return np.random.default_rng(0).standard_normal((80, 100))


def test_one_case_measures_every_method(X):
    rows = benchmark.run_case("d", X, repeats=2, k=10)
    assert [r["method"] for r in rows] == list(make_table.METHODS)
    for r in rows:
        assert r["status"] == "ok" and r["n"] == 80 and r["d"] == 100
        assert 0 < r["seconds_min"] <= r["seconds"] <= r["seconds_max"]
        assert 0 < r["solve_seconds"] <= r["seconds_max"] and r["peak_mb"] > 0
    by_name = {r["method"]: r for r in rows}
    assert by_name["snapshot"]["form_seconds"] > 0
    assert by_name["snapshot"]["iterations"] >= 1


def test_peak_memory_sees_a_known_allocation():
    result = benchmark.measure(lambda X, k: np.ones(1_000_000), None, 1, repeats=1)
    assert result["peak_mb"] == pytest.approx(8, rel=0.05)


def test_sizes_that_do_not_fit_are_skipped_and_recorded(X, monkeypatch):
    needs = {m: benchmark.estimated_memory(m, 80, 100) for m in make_table.METHODS}
    assert needs["covariance"] > needs["snapshot"]
    monkeypatch.setattr(benchmark, "memory_limit", lambda: needs["covariance"] - 1)
    rows = {r["method"]: r for r in benchmark.run_case("d", X, repeats=1, k=10)}
    assert rows["covariance"]["status"] == "skipped"
    assert "MB" in rows["covariance"]["reason"] and rows["covariance"]["seconds"] is None
    assert rows["svd"]["status"] == rows["snapshot"]["status"] == "ok"
    assert len({tuple(r) for r in rows.values()}) == 1      # same columns for the CSV


def test_memory_estimate_for_method_1_is_not_too_low():
    X = np.random.default_rng(1).standard_normal((60, 700))
    row = benchmark.run_case("d", X, repeats=1, k=10)[0]
    assert row["peak_mb"] <= row["estimated_mb"]


def test_benchmark_sizes_allow_the_fixed_k():
    k = config.HEADLINE_K
    assert k in config.K_VALUES and k in config.QUICK_K_VALUES
    for sides, ns in ((config.SCALING_SIDES, config.BENCH_N_VALUES),
                      (config.BENCH_SHORT_SIDES, config.BENCH_SHORT_N_VALUES)):
        assert len(sides) >= 5 and len(ns) >= 5
        assert min(sides) ** 2 > k and min(ns) > k and config.BENCH_FIXED_N > k


def test_stage_adds_up_and_resets():
    shared.reset_last_fit()
    with shared.stage("solve"):
        pass
    first = shared.last_fit["seconds"]["solve"]
    with shared.stage("solve"):
        pass
    assert shared.last_fit["seconds"]["solve"] > first
    shared.reset_last_fit()
    assert shared.last_fit == {"seconds": {}, "iterations": None}


def fake_bench():
    """Made-up timings that follow the theory exactly, to test the arithmetic."""
    rows = []
    for sweep, sizes in (("d", (100, 200, 400, 800, 1600)), ("n", (60, 120, 240, 480, 960))):
        for method in make_table.METHODS:
            for size in sizes:
                t = 1e-6 * size ** make_table.THEORY[sweep, method]
                skip = method == "covariance" and size == 1600
                rows.append(dict(
                    sweep=sweep, method=method, k=50, iterations=None if skip else 4,
                    n=size if sweep == "n" else 200, d=size if sweep == "d" else 900,
                    status="skipped" if skip else "ok", reason="too big" if skip else "",
                    seconds=None if skip else t, peak_mb=None if skip else 1.0,
                    form_seconds=None if skip else t / 4,
                    solve_seconds=None if skip else t / 2))
    return rows


def test_slopes_recover_the_theory_and_ignore_skipped_sizes():
    rows = make_table.slope_rows(make_table.fit_slopes(fake_bench()))
    totals = [r for r in rows if r["part"] == "total"]
    assert len(totals) == 6
    for r in totals:
        assert r["slope"] == pytest.approx(r["theory"])
        assert r["sizes"] == (4 if (r["sweep"], r["method"]) == ("d", "covariance") else 5)


def test_table_uses_headline_k_and_lists_skipped_sizes():
    accuracy = [dict(dataset=d, seed=0, method=m, metric=metric, k=k, baseline=0.1,
                     accuracy=0.5 if k == config.HEADLINE_K else 0.99,
                     balanced_accuracy=0.4)
                for d in ("olivetti", "lfw") for m in make_table.METHODS
                for metric in config.METRICS for k in (20, config.HEADLINE_K)]
    bench = fake_bench()
    text = make_table.comparison(accuracy, bench, make_table.fit_slopes(bench))
    assert "50.0%" in text and "99" not in text     # the better k = 20 is not used
    assert "d = 1600: too big" in text
    assert "d = 800" in text                        # largest d every method ran
    assert "2.00 / 2" in text


def test_csv_round_trip_and_final_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "results_dir", lambda: tmp_path)
    common.save_csv("x.csv", [dict(a=1.5, b="text", c=None)])
    assert common.load_csv("x.csv") == [dict(a=1.5, b="text", c=None,
                                             final=not interfaces.stubs_in_use())]
    common.save_csv("x.csv", [dict(a=1)], data_final=False)
    assert common.load_csv("x.csv")[0]["final"] is False
