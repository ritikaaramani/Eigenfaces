"""Running Part B validation: sklearn check and Eckart-Young reconstruction plot (owner: B)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eigenfaces.data import checked_split, load_olivetti
from eigenfaces.direct_svd import pca_svd
from eigenfaces.validation import eckart_young_errors, validate_against_sklearn


def main():
    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)

    faces = load_olivetti()
    train, _ = checked_split(faces, seed=0)
    X_train = faces.X[train]

    # small-case check against sklearn PCA
    max_angle, max_eig_diff = validate_against_sklearn(X_train[:60], pca_svd, k=10)
    print(f"vs sklearn (n=60, k=10): max principal angle = {max_angle:.2e} rad, "
          f"max eigenvalue diff = {max_eig_diff:.2e}")

    # Eckart-Young measured vs theoretical reconstruction error
    k_values = [5, 10, 20, 30, 50, 75, 100]
    measured, theoretical = eckart_young_errors(X_train, k_values)

    for k, m, t in zip(k_values, measured, theoretical):
        print(f"k={k:3d}: measured={m:.4f}, theoretical={t:.4f}, diff={abs(m - t):.2e}")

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
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()