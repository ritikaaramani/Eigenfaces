"""Run Part B validation: cross-method principal angles & Eckart-Young plot (owner: B).

Writes results/validation.csv (largest principal angle and largest eigenvalue
difference for each pair of methods) and results/eckart_young.png.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eigenfaces import interfaces, snapshot
from eigenfaces.data import checked_split, load_olivetti
from eigenfaces.validation import eckart_young_errors, principal_angles
from experiments import common


def main():
    common.start()                      # final-flag convention, as in every experiment
    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)

    faces = load_olivetti()
    train, _ = checked_split(faces, seed=0)
    X_train = faces.X[train]

    # Cross-method validation: principal angles between Methods 1, 2, and 3
    k_val = 20
    X_small = X_train[:80]  # small subset so Method 1 + 2 + 3 run quickly

    fits = {"covariance": interfaces.pca_covariance(X_small, k_val),
            "svd": interfaces.pca_svd(X_small, k_val),
            "snapshot": snapshot.pca_fit(X_small, k_val)}

    print(f"Cross-method principal angles (n={len(X_small)}, k={k_val}):")
    rows = []
    for a, b in (("covariance", "svd"), ("svd", "snapshot"), ("covariance", "snapshot")):
        _, Wa, lam_a = fits[a]
        _, Wb, lam_b = fits[b]
        angle = float(np.max(principal_angles(Wa, Wb)))
        eig_diff = float(np.max(np.abs(lam_a - lam_b)))
        print(f"  {a:10s} vs {b:8s}: max angle = {angle:.2e} rad, "
              f"max eigenvalue diff = {eig_diff:.2e}")
        rows.append(dict(method_a=a, method_b=b, n=len(X_small), k=k_val,
                         max_angle_rad=angle, max_eigenvalue_diff=eig_diff))
    common.save_csv("validation.csv", rows)

    # Eckart-Young measured vs theoretical reconstruction error
    k_values = [5, 10, 20, 30, 50, 75, 100]
    measured, theoretical = eckart_young_errors(X_train, k_values)

    print("\nEckart-Young reconstruction error (Olivetti):")
    for k, m, t in zip(k_values, measured, theoretical):
        print(f"  k={k:3d}: measured={m:.4f}, theoretical={t:.4f}, diff={abs(m - t):.2e}")

    plt.figure(figsize=(6, 4))
    plt.plot(k_values, theoretical, "k-", linewidth=2, label="Theoretical (Eckart-Young)")
    plt.plot(k_values, measured, "ro", markersize=6, label="Measured (Direct SVD)")
    plt.xlabel("Number of eigenfaces (k)")
    plt.ylabel("Squared Frobenius reconstruction error")
    plt.title("Eckart-Young Reconstruction Error vs k (Olivetti)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = out / "eckart_young.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\nSaved plot to {plot_path}")


if __name__ == "__main__":
    main()