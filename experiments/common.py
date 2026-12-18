"""Saving results and drawing plots the same way in every experiment."""

import csv
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eigenfaces import config, data, interfaces

_ROOT = Path(__file__).resolve().parent.parent
_quick = False
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"    # colour-blind-safe order

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False,
})


def load_datasets():
    """Both datasets, after checking that neither is upsampled."""
    sets = [data.load_olivetti(), data.load_lfw()]
    for faces in sets:
        data.require_valid_for_accuracy(faces)
    return sets


def results_dir():
    """Quick runs go in their own folder, so they never overwrite real results."""
    path = _ROOT / config.RESULTS_DIR / ("quick" if _quick else "")
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_final():
    return not interfaces.stubs_in_use() and not _quick


def start(quick=False):
    """Call first in every experiment."""
    global _quick
    _quick = quick
    sys.stdout.reconfigure(encoding="utf-8")    # Windows consoles need this
    announce_stubs()
    # Said once, clearly, above: don't repeat it on every fit.
    warnings.simplefilter("ignore", interfaces.TemporaryStubWarning)


def announce_stubs():
    stubs = interfaces.stubs_in_use()
    if stubs:
        print("*** RESULTS ARE NOT FINAL. Temporary np.linalg stubs in use for:")
        for s in stubs:
            print(f"***   {s}")
    if _quick:
        print("*** QUICK MODE: fewer seeds, k values and sizes. NOT FINAL.")


def save_figure(fig, name, title, data_final=True):
    """Add the title, stamp the figure if it is not final, and save it.

    data_final=False means it was drawn from saved numbers that were not final.
    """
    stubs = interfaces.stubs_in_use()
    if not is_final() or not data_final:
        reasons = ["temporary stubs in use for " + "; ".join(stubs)] if stubs else []
        reasons += ["quick mode"] if _quick else []
        reasons = reasons or ["drawn from saved results that were not final"]
        title += "\nNOT FINAL - " + ", and ".join(reasons)
        fig.text(0.5, 0.5, "NOT FINAL", fontsize=70, color=MUTED, alpha=0.13,
                 ha="center", va="center", rotation=25, zorder=10)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    path = results_dir() / name
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")


def save_csv(name, rows, data_final=True):
    """Save a list of dicts. Every row records whether the result is final."""
    final = is_final() and data_final
    path = results_dir() / name
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], "final"])
        writer.writeheader()
        writer.writerows({**row, "final": final} for row in rows)
    print(f"saved {path}")


def load_csv(name):
    """Read a saved file back, turning numbers into numbers and blanks into None."""
    def value(text):
        if text in ("", "None"):
            return None
        if text in ("True", "False"):
            return text == "True"
        try:
            return float(text)
        except ValueError:
            return text
    with open(results_dir() / name, newline="", encoding="utf-8") as f:
        return [{k: value(v) for k, v in row.items()} for row in csv.DictReader(f)]


def mean_std(rows, value, **match):
    """Mean and sample standard deviation, over seeds, of the matching rows."""
    v = [r[value] for r in rows if all(r[key] == want for key, want in match.items())]
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def draw_baseline(ax, title, value, rows, n_people):
    """Dashed line for the score you get without looking at the image at all.

    Its value goes in the panel title, where it cannot cover any data.
    """
    if value == "accuracy":
        base, name = mean_std(rows, "baseline")[0], "majority baseline"
    else:
        base, name = 1 / n_people, "always one person"
    ax.axhline(base, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.set_title(f"{title}\n(dashed: {name} {base:.1%})")
