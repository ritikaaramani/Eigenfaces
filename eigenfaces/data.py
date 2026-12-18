"""Datasets, resizing, train/test splits and mean-centring (owner: C).

Run `python -m eigenfaces.data` to print a summary and save sample faces.

A dataset is a SimpleNamespace: a plain box of named fields, used like faces.X.
    name          "olivetti" or "lfw"
    images        n x height x width, pixels in [0, 1]
    X             n x d, one flattened face per row (d = height * width)
    labels        n person ids
    people        people[label] is that person's name
    native_shape  (height, width) as downloaded
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")                   # save pictures to files, no window
import matplotlib.pyplot as plt
import numpy as np
from skimage.transform import resize
from sklearn.datasets import fetch_lfw_people, fetch_olivetti_faces

from . import config


def make_faces(name, images, labels, people, native_shape):
    """Put the arrays of one dataset in one box. X is images flattened to rows."""
    images = images.astype(np.float64)
    X = images.reshape(len(images), -1)
    return SimpleNamespace(name=name, images=images, X=X, labels=labels,
                           people=people, native_shape=native_shape)


def load_olivetti():
    """40 people x 10 images, 64 x 64. sklearn already scales pixels to [0, 1]."""
    bunch = fetch_olivetti_faces()
    people = [f"person {i}" for i in range(40)]
    return make_faces("olivetti", bunch.images, bunch.target, people,
                      bunch.images.shape[1:])


def load_lfw():
    """LFW people with at least 70 images, 62 x 47, pixels in [0, 1]."""
    bunch = fetch_lfw_people(min_faces_per_person=config.LFW_MIN_FACES,
                             resize=config.LFW_RESIZE)
    return make_faces("lfw", bunch.images, bunch.target, list(bunch.target_names),
                      bunch.images.shape[1:])


def resize_faces(faces, shape):
    """The same dataset with every image resized to shape = (height, width).

    anti_aliasing blurs before shrinking, so fine detail is averaged out
    instead of turning into false patterns.
    """
    images = np.stack([resize(image, shape, anti_aliasing=True)
                       for image in faces.images])
    return make_faces(faces.name, images, faces.labels, faces.people,
                      faces.native_shape)


def require_valid_for_accuracy(faces):
    """Upsampled images have more pixels but no new information: timing only."""
    height, width = faces.images.shape[1:]
    if height > faces.native_shape[0] or width > faces.native_shape[1]:
        raise ValueError(f"{faces.name} is upsampled: use it for timing only")


def split_per_person(labels, seed, test_fraction=config.TEST_FRACTION):
    """Return (train_idx, test_idx): each person's rows shuffled and split apart.

    About 30% of each person goes to test, at least 1 to test and 1 to train,
    so everyone is in both parts. Cost O(n).
    """
    rng = np.random.default_rng(seed)
    train, test = [], []
    for person in np.unique(labels):
        rows = rng.permutation(np.flatnonzero(labels == person))
        n_test = round(test_fraction * len(rows))
        n_test = max(n_test, 1)                 # at least 1 test image
        n_test = min(n_test, len(rows) - 1)     # at least 1 training image
        test += list(rows[:n_test])
        train += list(rows[n_test:])
    return np.sort(train), np.sort(test)


def check_split(labels, train, test):
    """Stop if the split is wrong: a leak, a missing row, or a missing person."""
    if len(set(train) & set(test)) > 0:
        raise AssertionError("a row is in both train and test")
    if sorted(list(train) + list(test)) != list(range(len(labels))):
        raise AssertionError("train and test do not use every row exactly once")
    everyone = set(labels)
    if set(labels[train]) != everyone or set(labels[test]) != everyone:
        raise AssertionError("someone is missing from train or test")


def checked_split(faces, seed):
    """The split every experiment uses: make it, then check it."""
    train, test = split_per_person(faces.labels, seed)
    check_split(faces.labels, train, test)
    return train, test


def majority_baseline(y_train, y_test):
    """Accuracy of always guessing the person with most training images."""
    people, counts = np.unique(y_train, return_counts=True)
    most_common = people[np.argmax(counts)]
    return np.mean(y_test == most_common)


def center(X):
    """Return (mu, Xc) with mu = mean of the rows and Xc = X - mu. Cost O(nd).

    Pass TRAINING rows only, and centre test faces with this same mu, so no
    information about the test faces leaks into the model. The rows of Xc
    sum to zero, so rank(Xc) <= n - 1.
    """
    mu = np.mean(X, axis=0)
    return mu, X - mu


def save_sample_grid(faces, path):
    """6 faces of each of 4 people, one person per row, to check labels by eye."""
    fig, axes = plt.subplots(4, 6, figsize=(9, 7.6))
    for person in range(4):
        rows = np.flatnonzero(faces.labels == person)[:6]
        for column in range(6):
            axes[person, column].imshow(faces.images[rows[column]], cmap="gray",
                                        vmin=0, vmax=1)
            axes[person, column].axis("off")
        axes[person, 0].set_title(faces.people[person], fontsize=8)
    fig.suptitle(f"{faces.name}: one person per row")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    for faces in (load_olivetti(), load_lfw()):
        n, d = faces.X.shape
        train, test = checked_split(faces, config.SEEDS[0])
        baseline = majority_baseline(faces.labels[train], faces.labels[test])
        print(f"{faces.name}: n = {n} images, d = {d} pixels, "
              f"{len(faces.people)} people, {len(train)} train / {len(test)} test, "
              f"majority baseline {baseline:.1%}")
        save_sample_grid(faces, out / f"samples_{faces.name}.png")
        print(f"  saved {out / f'samples_{faces.name}.png'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(config.RESULTS_DIR))
