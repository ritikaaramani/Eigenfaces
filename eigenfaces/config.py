"""Settings shared by the whole team: data, seeds, k values, stopping rule."""

import numpy as np

# Inner Jacobi solver: stop when off(T) < JACOBI_TOL * ||T||_F.
# Keep this tighter than the outer eigensolver's tolerance, so the small k x k
# solve never limits the accuracy of the large problem.
JACOBI_TOL = 1e-12
JACOBI_MAX_SWEEPS = 50

# Data. Every method uses exactly these seeds and splits.
SEEDS = (0, 1, 2, 3, 4)
TEST_FRACTION = 0.3             # taken from each person separately
LFW_MIN_FACES = 70              # keep only people with at least this many images
LFW_RESIZE = 0.5                # sklearn's default: 125x94 crops become 62x47

# Side lengths of the square Olivetti images for the scaling study (d = side^2).
# Olivetti is natively 64x64. Anything larger is upsampled: it has more pixels
# but no new information, so it is for timing and memory only, never accuracy.
SCALING_SIDES = (16, 24, 32, 48, 64, 96, 128)

RESULTS_DIR = "results"

# Recognition experiments. Each method is fitted once at max(K_VALUES); smaller
# k uses the leading columns.
K_VALUES = (1, 2, 5, 10, 20, 30, 50, 75, 100, 150)
METRICS = ("euclidean", "cosine", "whitened")
# The k used for every headline number, the robustness study, the benchmark and
# the demo. Fixed in advance, NOT chosen by which k scores best on test images.
HEADLINE_K = 50

# Quick mode: enough to check that everything runs, not enough for results.
QUICK_SEEDS = (0, 1)
QUICK_K_VALUES = (5, 20, 50)

# Benchmark. Every n and d below must be larger than HEADLINE_K.
BLAS_THREADS = 1                # one thread for all: slopes show the algorithm
MEMORY_FRACTION = 0.6           # skip a size needing more of the free RAM
BENCH_REPEATS = 5
BENCH_FIXED_N = 200             # images used while d varies over SCALING_SIDES
BENCH_N_VALUES = (100, 200, 400, 800, 1200)     # LFW images, d = 62 * 47 = 2914
# Short version, used with --quick or while any stub remains.
BENCH_SHORT_REPEATS = 3
BENCH_SHORT_SIDES = (16, 20, 24, 32, 40)
BENCH_SHORT_N_VALUES = (100, 150, 200, 300, 400)
BENCH_SHORT_LFW_SHAPE = (31, 24)

# One stopping rule for every method: ||A v_i - lam_i v_i|| / |lam_i| must be
# at most residual_limits(...)[i]. TOL is the target; the function adds a floor.
TOL = 1e-10
MAX_ITER = 1000
RESIDUAL_FLOOR = 10


def residual_limits(vals, tol, dtype):
    """Largest acceptable relative residual for each eigenvalue in vals.

    Computing A v in floating point already leaves an error of about
    eps * lam_1, however good v is. Divided by |lam_i|, that is
    eps * lam_1 / lam_i. Asking for less can never succeed, so the limit is
        max(tol, RESIDUAL_FLOOR * eps * lam_1 / lam_i).
    For lam_i <= 0 the limit is infinite: such a pair is pure rounding error.
    """
    vals = np.asarray(vals, dtype=np.float64)
    eps = float(np.finfo(dtype).eps)
    limits = np.full(vals.shape, np.inf)
    positive = vals > 0
    if np.any(positive):
        limits[positive] = np.maximum(
            tol, RESIDUAL_FLOOR * eps * np.max(vals) / vals[positive])
    return limits
