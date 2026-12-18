"""Datasets, resizing, train/test splits and mean-centring (owner: C).

Run `python -m eigenfaces.data` to print a summary and save sample faces.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from skimage.transform import resize as sk_resize
from sklearn.datasets import fetch_lfw_people, fetch_olivetti_faces

from . import config


@dataclass(frozen=True)
class FaceData:
    name: str
    images: np.ndarray          # (n, height, width), float64 in [0, 1]
    labels: np.ndarray          # (n,), integer person id
    people: tuple               # people[label] is that person's name
    native_shape: tuple         # (height, width) as originally loaded

    @property
    def X(self):
        """Data matrix, n x d: one flattened face per row."""
        return self.images.reshape(len(self.images), -1)

    @property
    def upsampled(self):
        """True if the images are larger than the originals."""
        h, w = self.images.shape[1:]
        return h > self.native_shape[0] or w > self.native_shape[1]


# ---------------------------------------------------------------- loading

def load_olivetti():
    """40 people x 10 images, 64x64."""
    bunch = _fetch("Olivetti", fetch_olivetti_faces)
    # Olivetti has no names, only ids 0..39.
    people = tuple(f"person {i}" for i in range(int(bunch.target.max()) + 1))
    return _make("olivetti", bunch, people)


def load_lfw():
    """People from Labeled Faces in the Wild with at least LFW_MIN_FACES images."""
    bunch = _fetch("LFW", fetch_lfw_people,
                   min_faces_per_person=config.LFW_MIN_FACES,
                   resize=config.LFW_RESIZE)
    return _make("lfw", bunch, tuple(str(p) for p in bunch.target_names))


def _fetch(name, loader, **kwargs):
    """Call a sklearn loader. On failure stop: never fall back to fake data."""
    try:
        return loader(**kwargs)
    except Exception as err:
        raise RuntimeError(
            f"Could not load the {name} dataset ({err}). "
            "No substitute data will be used.") from err


def _make(name, bunch, people):
    # sklearn already scales both datasets to [0, 1]. Check that rather than
    # dividing by 255 a second time.
    images = np.asarray(bunch.images, dtype=np.float64)
    if images.min() < 0 or images.max() > 1 or images.max() < 0.5:
        raise ValueError(f"{name}: pixels are not scaled to [0, 1]")
    return FaceData(name, images, np.asarray(bunch.target), people,
                    images.shape[1:])


# --------------------------------------------------------------- resizing

def resize_faces(data, shape):
    """Return a copy of data with every image resized to shape = (height, width).

    Shrinking blurs first (anti-aliasing), so fine detail is averaged instead
    of turning into false patterns.
    """
    shape = tuple(shape)
    if shape == data.images.shape[1:]:
        return data
    images = np.stack([sk_resize(im, shape, order=1, anti_aliasing=True)
                       for im in data.images])
    return replace(data, images=np.clip(images, 0.0, 1.0))


def require_valid_for_accuracy(data):
    """Accuracy experiments call this, so upsampled images can't slip in."""
    if data.upsampled:
        raise ValueError(f"{data.name} at {data.images.shape[1:]} is upsampled "
                         f"from {data.native_shape}: use it for timing only")


# ----------------------------------------------------------------- splits

def split_per_person(labels, seed, test_fraction=config.TEST_FRACTION):
    """Return (train_idx, test_idx), sorted row numbers.

    Each person's images are shuffled and divided separately, so everyone is in
    both parts and an imbalanced dataset keeps its proportions in each part.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train, test = [], []
    for person in np.unique(labels):
        rows = rng.permutation(np.flatnonzero(labels == person))
        if len(rows) < 2:
            raise ValueError(f"person {person} needs at least 2 images")
        n_test = min(max(round(test_fraction * len(rows)), 1), len(rows) - 1)
        test.append(rows[:n_test])
        train.append(rows[n_test:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(test))


def check_split(X, labels, train, test):
    """Raise AssertionError if a split leaks images or misses a person.

    Written as explicit raises because `assert` is switched off by python -O.
    """
    if np.intersect1d(train, test).size:
        raise AssertionError("the same row is in both train and test")
    if not np.array_equal(np.sort(np.concatenate([train, test])),
                          np.arange(len(labels))):
        raise AssertionError("train and test do not use every row exactly once")
    # Two different rows could still hold identical pictures, so compare pixels.
    train_pixels = {X[i].tobytes() for i in train}
    if any(X[i].tobytes() in train_pixels for i in test):
        raise AssertionError("an identical image is in both train and test")
    everyone = np.unique(labels)
    for part, rows in (("train", train), ("test", test)):
        if not np.array_equal(np.unique(labels[rows]), everyone):
            raise AssertionError(f"someone is missing from {part}")


def checked_split(data, seed):
    """The split every experiment should use: made, then verified."""
    train, test = split_per_person(data.labels, seed)
    check_split(data.X, data.labels, train, test)
    return train, test


def majority_baseline(y_train, y_test):
    """Accuracy of always guessing the most common person in the training set.

    Report this next to every accuracy: on imbalanced data a high-looking score
    may be no better than this guess.
    """
    people, counts = np.unique(y_train, return_counts=True)
    return float(np.mean(np.asarray(y_test) == people[np.argmax(counts)]))


# -------------------------------------------------------------- centring

def center(X):
    """Return (mu, X - mu), where mu is the mean of the rows of X.

    Pass TRAINING rows only, and centre test faces with the same mu. Using test
    rows to compute mu would leak information about them into the model.

    Why centre: PCA looks for directions of largest variance, and variance is
    measured about the mean. Without this, the first direction would mostly
    point at the average face. The centred rows sum to zero, which is one linear
    dependency, so the rank is at most n - 1.

    Cost: O(nd) time and memory.
    """
    mu = np.sum(X, axis=0) / X.shape[0]
    return mu, X - mu


# --------------------------------------------------------------- summary

def save_sample_grid(data, path, rows=4, per_person=6):
    """One person per row, so wrong labels or broken reshaping show up by eye."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Spread the chosen people evenly across the dataset.
    n_rows = min(rows, len(data.people))
    chosen = np.linspace(0, len(data.people) - 1, n_rows).astype(int)
    fig, axes = plt.subplots(n_rows, per_person,
                             figsize=(1.5 * per_person, 1.9 * n_rows), squeeze=False)
    for row, person in zip(axes, chosen):
        indices = np.flatnonzero(data.labels == person)[:per_person]
        for ax in row:
            ax.axis("off")
        for ax, i in zip(row, indices):
            ax.imshow(data.images[i], cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"#{i}", fontsize=8)
        row[0].set_title(f"{data.people[person]}\n#{indices[0]}", fontsize=8)
    h, w = data.images.shape[1:]
    fig.suptitle(f"{data.name}, {h}x{w}: one person per row")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_size_grid(data, path, sides=config.SCALING_SIDES):
    """The same face at every size used in the scaling study."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    one = replace(data, images=data.images[:1], labels=data.labels[:1])
    fig, axes = plt.subplots(1, len(sides), figsize=(1.7 * len(sides), 2.3))
    for ax, side in zip(axes, sides):
        small = resize_faces(one, (side, side))
        ax.imshow(small.images[0], cmap="gray", vmin=0, vmax=1)
        note = "\nupsampled: timing only" if small.upsampled else ""
        ax.set_title(f"{side}x{side}{note}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(out=None):
    out = out or Path(__file__).resolve().parent.parent / config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    for data in (load_olivetti(), load_lfw()):
        h, w = data.images.shape[1:]
        counts = np.bincount(data.labels)
        print(f"\n{data.name}: n={len(data.labels)}, {h}x{w}, d={h * w}, "
              f"pixels in [{data.images.min():.3f}, {data.images.max():.3f}]")
        if counts.min() == counts.max():
            print(f"  balanced: {len(counts)} people x {counts[0]} images")
        else:
            for name, c in sorted(zip(data.people, counts), key=lambda pair: -pair[1]):
                print(f"  {name:20s}{c:5d} images  {c / counts.sum():6.1%}")
        baselines = []
        for seed in config.SEEDS:
            train, test = checked_split(data, seed)
            baselines.append(majority_baseline(data.labels[train], data.labels[test]))
        print(f"  {len(config.SEEDS)} seeds, each {len(train)} train / {len(test)} "
              "test: all split checks passed")
        print(f"  majority-class baseline accuracy: {np.mean(baselines):.1%}")
        path = out / f"samples_{data.name}.png"
        save_sample_grid(data, path)
        print(f"  saved {path}")
        if data.name == "olivetti":
            path = out / "sizes_olivetti.png"
            save_size_grid(data, path)
            print(f"  saved {path}")


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
