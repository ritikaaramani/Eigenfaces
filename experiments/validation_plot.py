"""Run Part B validation: cross-method principal angles & Eckart-Young plot (owner: B)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eigenfaces import interfaces, snapshot
from eigenfaces.data import checked_split, load_olivetti
from eigenfaces.validation import eckart_young_errors, principal_angles


def main():
    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)

    faces = load_olivetti()
    train, _ = checked_split(faces, seed=0)
    X_train = faces.X[train]

    # Cross-method validation: principal angles between Methods 1, 2, and 3
    k_val = 20
    X_small = X_train[:80]  # small subset so Method 1 + 2 + 3 run quickly

    _, W1, lam1 = interfaces.pca_covariance(X_small, k_val)
    _, W2, lam2 = interfaces.pca_svd(X_small, k_val)
    _, W3, lam3 = snapshot.pca_fit(X_small, k_val)

    ang_12 = float(np.max(principal_angles(W1, W2)))
    ang_23 = float(np.max(principal_angles(W2, W3)))
    ang_13 = float(np.max(principal_angles(W1, W3)))

    print(f"Cross-method principal angles (n=80, k={k_val}):")
    print(f"  Method 1 (Covariance) vs Method 2 (Direct SVD): max angle = {ang_12:.2e} rad")
    print(f"  Method 2 (Direct SVD) vs Method 3 (Snapshot)  : max angle = {ang_23:.2e} rad")
    print(f"  Method 1 (Covariance) vs Method 3 (Snapshot)  : max angle = {ang_13:.2e} rad")
    print(f"  Max eigenvalue diff (M1 vs M2): {float(np.max(np.abs(lam1 - lam2))):.2e}")
    print(f"  Max eigenvalue diff (M2 vs M3): {float(np.max(np.abs(lam2 - lam3))):.2e}")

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