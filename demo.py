"""Live demo (owner: D).

Run:  streamlit run demo.py
"""

import warnings

import numpy as np
import streamlit as st

from eigenfaces import config, data, interfaces, recognition as rec
from eigenfaces.snapshot import pca_fit
from experiments.robustness import SEVERITIES, corrupt

TOP_MATCHES = 5
LOADERS = {"Olivetti": data.load_olivetti, "LFW": data.load_lfw}
METRIC_HELP = {
    "euclidean": "Straight-line distance between the two codes.",
    "cosine": "1 - cosine of the angle between the codes: 0 is the same direction, 2 opposite.",
    "whitened": "Euclidean after giving every eigenface equal weight (Mahalanobis).",
}


@st.cache_resource(show_spinner="Computing eigenfaces...")
def prepare(dataset):
    """Load the faces and fit snapshot PCA on the training images only."""
    faces = LOADERS[dataset]()
    train, test = data.checked_split(faces, config.SEEDS[0])
    with warnings.catch_warnings():
        # The page itself shows a banner about stubs.
        warnings.simplefilter("ignore", interfaces.TemporaryStubWarning)
        mu, W, lam = pca_fit(faces.X[train], config.HEADLINE_K)
    gallery = rec.project(faces.X[train], mu, W)
    return faces, train, test, mu, W, lam, gallery


def as_picture(u, shape):
    """Scale an eigenface to 0..1 for display, keeping zero at mid-grey."""
    return (0.5 + 0.5 * u / np.max(np.abs(u))).reshape(shape)


def main():
    st.set_page_config(page_title="Eigenfaces demo", layout="wide")
    st.title("Face recognition with eigenfaces")
    if interfaces.stubs_in_use():
        st.warning("NOT FINAL: temporary np.linalg stubs are in use for "
                   + "; ".join(interfaces.stubs_in_use()))

    with st.sidebar:
        dataset = st.selectbox("Dataset", list(LOADERS))
        faces, train, test, mu, W, lam, gallery = prepare(dataset)
        person = st.selectbox("Person", sorted(set(faces.labels[test])),
                              format_func=lambda p: faces.people[p])
        photos = test[faces.labels[test] == person]
        photo = st.selectbox("Test photo", photos, format_func=lambda i: f"image #{i}")
        metric = st.radio("Distance metric", config.METRICS)
        st.caption(METRIC_HELP[metric])
        damage = st.radio("Damage the test photo", ["none", *SEVERITIES])
        severity = 0
        if damage != "none":
            severity = st.select_slider("Severity", SEVERITIES[damage],
                                        value=SEVERITIES[damage][2])

    image = faces.images[photo]
    if damage != "none":
        image = corrupt(image[None], damage, severity, seed=0)[0]
    code = rec.project(image.reshape(1, -1), mu, W)
    matches, dist = rec.nearest_matches(code, gallery, metric, lam, TOP_MATCHES)
    matches, dist = train[matches[0]], dist[0]
    predicted = faces.labels[matches[0]]        # 1-NN: the closest face decides

    truth, guess = faces.people[person], faces.people[predicted]
    if predicted == person:
        st.success(f"Correct: predicted {guess}")
    else:
        st.error(f"Wrong: predicted {guess}, but this is {truth}")

    columns = st.columns(TOP_MATCHES + 1)
    columns[0].image(image, caption=f"Test photo: {truth}", use_container_width=True)
    for rank, (column, i, value) in enumerate(zip(columns[1:], matches, dist), 1):
        name = faces.people[faces.labels[i]]
        mark = "✓" if faces.labels[i] == person else "✗"
        column.image(faces.images[i], caption=f"{name} {mark}",
                     use_container_width=True)
        column.metric(f"#{rank} distance", f"{value:.3f}")
    st.caption("Matches come only from training photos. Distances from different "
               "metrics use different scales, so don't compare them.")

    st.subheader("Mean face and top eigenfaces")
    shape = faces.images.shape[1:]
    pictures = [(mu.reshape(shape), "mean face")]
    pictures += [(as_picture(W[:, i], shape), f"eigenface {i + 1}")
                 for i in range(min(11, W.shape[1]))]
    for start in range(0, len(pictures), 6):
        for column, (picture, caption) in zip(st.columns(6), pictures[start:start + 6]):
            column.image(picture, caption=caption, use_container_width=True)
    st.caption(f"Snapshot PCA, {W.shape[1]} eigenfaces, {len(train)} training photos. "
               "Eigenface signs are arbitrary.")


if __name__ == "__main__":
    main()
