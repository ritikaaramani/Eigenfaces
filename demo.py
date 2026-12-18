"""Live eigenfaces demo (owner: D).

Run:  python -m streamlit run demo.py
"""

import numpy as np
import streamlit as st

from eigenfaces import config, data, interfaces, recognition
from eigenfaces.snapshot import pca_fit
from experiments.robustness import SEVERITIES, corrupt

LOADERS = {"Olivetti": data.load_olivetti, "LFW": data.load_lfw}


def prepare(dataset):
    """Load the faces, split them (seed 0) and fit snapshot PCA with k = 50 on the
    training images only. Kept in st.session_state, so it runs once per dataset."""
    if dataset not in st.session_state:
        faces = LOADERS[dataset]()
        train, test = data.checked_split(faces, config.SEEDS[0])
        mu, W, lam = pca_fit(faces.X[train], config.HEADLINE_K)
        gallery = recognition.project(faces.X[train], mu, W)    # codes of train faces
        st.session_state[dataset] = (faces, train, test, mu, W, lam, gallery)
    return st.session_state[dataset]


def controls(faces, test):
    """Sidebar choices: person, one of their test photos, metric, optional damage."""
    people = np.unique(faces.labels[test])
    names = [faces.people[p] for p in people]
    person = people[names.index(st.sidebar.selectbox("Person", names))]
    photo = st.sidebar.selectbox("Test photo (image number)",
                                 test[faces.labels[test] == person])
    metric = st.sidebar.radio("Distance metric", config.METRICS)
    damage = st.sidebar.radio("Damage the test photo", ["none", *SEVERITIES])
    severity = 0
    if damage != "none":
        levels = SEVERITIES[damage]
        severity = st.sidebar.select_slider("Severity", levels, value=levels[2])
    return person, photo, metric, damage, severity


def as_picture(u, shape):
    """Scale an eigenface to 0..1 for display, with 0 at mid-grey."""
    return (0.5 + 0.5 * u / np.max(np.abs(u))).reshape(shape)


def show_matches(faces, image, rebuilt, person, matches, dist):
    """The photo, its reconstruction mu + W z, and the 5 closest training faces."""
    columns = st.columns(7)
    columns[0].image(image, caption="test photo", use_container_width=True)
    columns[1].image(np.clip(rebuilt, 0, 1), caption="rebuilt from 50 eigenfaces",
                     use_container_width=True)
    for rank, (column, i, value) in enumerate(zip(columns[2:], matches, dist), 1):
        mark = "right person" if faces.labels[i] == person else "other person"
        column.image(faces.images[i], caption=f"{faces.people[faces.labels[i]]}, {mark}",
                     use_container_width=True)
        column.metric(f"#{rank} distance", f"{value:.3f}")


def show_eigenfaces(faces, mu, W):
    """The mean face and the first 11 eigenfaces (their signs are arbitrary)."""
    st.subheader("Mean face and top eigenfaces")
    shape = faces.images.shape[1:]
    pictures = [mu.reshape(shape)] + [as_picture(W[:, i], shape)
                                      for i in range(min(11, W.shape[1]))]
    captions = ["mean face"] + [f"eigenface {i + 1}" for i in range(len(pictures) - 1)]
    for start in (0, 6):
        for column, picture, caption in zip(st.columns(6), pictures[start:start + 6],
                                            captions[start:start + 6]):
            column.image(picture, caption=caption, use_container_width=True)


def main():
    st.set_page_config(page_title="Eigenfaces demo", layout="wide")
    st.title("Face recognition with eigenfaces")
    if interfaces.stubs_in_use():
        st.warning("NOT FINAL: temporary np.linalg stubs are in use for "
                   + "; ".join(interfaces.stubs_in_use()))
    dataset = st.sidebar.selectbox("Dataset", list(LOADERS))
    faces, train, test, mu, W, lam, gallery = prepare(dataset)
    person, photo, metric, damage, severity = controls(faces, test)
    image = faces.images[photo]
    if damage != "none":
        image = corrupt(image[None], damage, severity, seed=0)[0]
    code = recognition.project(image.reshape(1, -1), mu, W)        # z = W^T (x - mu)
    rebuilt = (mu + code[0] @ W.T).reshape(image.shape)            # x ~ mu + W z
    index, dist = recognition.nearest_matches(code, gallery, metric, lam, 5)
    matches = train[index[0]]
    guess = faces.labels[matches[0]]            # 1-NN: the closest face decides
    if guess == person:
        st.success(f"Correct: {faces.people[guess]}")
    else:
        st.error(f"Wrong: predicted {faces.people[guess]}, but this is "
                 f"{faces.people[person]}")
    show_matches(faces, image, rebuilt, person, matches, dist[0])
    show_eigenfaces(faces, mu, W)


main()
