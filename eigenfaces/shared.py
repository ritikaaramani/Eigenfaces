"""Small helpers that every PCA method uses, whoever owns it.

This file imports nothing from the rest of the package, so A's and B's files
can import it without circular imports:

    from .shared import record_iterations, stage, warn_if_fewer
"""

import warnings
from contextlib import contextmanager
from time import perf_counter


class FewerComponentsWarning(UserWarning):
    """A PCA method returned fewer than k components."""


def warn_if_fewer(kept, k):
    """Every PCA method calls this, so they all report it the same way."""
    if kept < k:
        warnings.warn(f"only {kept} of the {k} requested components are "
                      "numerically reliable; the rest were dropped",
                      FewerComponentsWarning, stacklevel=3)


# ------------------------------------------------ measurements of one fit
#
# pca_fit must return only (mu, W, lam), so timings of its parts and iteration
# counts are noted here instead. The benchmark clears this before each fit and
# reads it afterwards.
last_fit = {"seconds": {}, "iterations": None}


def reset_last_fit():
    last_fit["seconds"] = {}
    last_fit["iterations"] = None


@contextmanager
def stage(name):
    """Time one part of a fit. Use "form" for building C or G, and "solve" for
    the eigensolver or SVD:

        with stage("form"):
            C = ...
    """
    start = perf_counter()
    yield
    seconds = last_fit["seconds"]
    seconds[name] = seconds.get(name, 0.0) + perf_counter() - start


def record_iterations(count):
    """Note the number of solver iterations (Methods 1, 3) or sweeps (Method 2)."""
    last_fit["iterations"] = int(count)
