"""Live eigenfaces demo (owner: D).

Run:  python -m streamlit run demo.py
"""

import time

import numpy as np
import streamlit as st

from eigenfaces import config, data, interfaces, recognition
from eigenfaces.covariance import pca_covariance
from eigenfaces.direct_svd import pca_svd
from eigenfaces.snapshot import pca_fit
from eigenfaces.validation import principal_angles
from experiments.robustness import SEVERITIES, corrupt

LOADERS = {"Olivetti": data.load_olivetti, "LFW": data.load_lfw}
METHODS = {"Method 1 · Covariance (A)": pca_covariance,
           "Method 2 · Direct SVD (B)": pca_svd,
           "Method 3 · Snapshot (C)": pca_fit}

DATASET_NOTES = {
    "Olivetti": "40 people, 10 photos each, taken in a lab under controlled light.",
    "LFW": "7 public figures, news photos with varied light, pose and expression.",
}
METRIC_LABELS = {"euclidean": "Euclidean", "cosine": "Cosine", "whitened": "Whitened"}
METRIC_NOTES = {
    "euclidean": "Straight-line distance between the two codes.",
    "cosine": "Angle between the two codes; ignores their length.",
    "whitened": "Each eigenface's amount is divided by its typical spread, "
                "so all eigenfaces count equally.",
}
DAMAGE_LABELS = {"none": "None", "noise": "Random noise",
                 "occlusion": "Black patch (occlusion)", "lighting": "Side lighting"}
SHOWN_EIGENFACES = 11
DISPLAY_HEIGHT = 240        # faces are tiny (64 or 62 pixels high): enlarge for display

STYLE = """
<style>
[data-testid="stMetricValue"] { font-size: 1.35rem; }
[data-testid="stMetricLabel"] p { font-size: 0.8rem; }
.block-container { padding-top: 2.5rem; max-width: 1200px; }
</style>
"""


@st.cache_resource(show_spinner="Loading the photos...")
def load(dataset):
    """Load the faces and split them (seed 0). Cached once per dataset."""
    faces = LOADERS[dataset]()
    train, test = data.checked_split(faces, config.SEEDS[0])
    return faces, train, test


@st.cache_resource
def fitted():
    """W of every fit done so far, by (dataset, method), for the comparison."""
    return {}


@st.cache_resource(show_spinner=False)
def fit(dataset, method):
    """Fit the chosen method with k = 50 on the training images only. Cached once
    per dataset and method, so switching back is instant."""
    faces, train, _ = load(dataset)
    start = time.perf_counter()
    mu, W, lam = METHODS[method](faces.X[train], config.HEADLINE_K)
    seconds = time.perf_counter() - start
    gallery = recognition.project(faces.X[train], mu, W)      # codes of train faces
    fitted()[dataset, method] = W
    return mu, W, lam, gallery, seconds


def prepare(dataset, method):
    faces, train, test = load(dataset)
    with st.spinner(f"Fitting {method.split(' ·')[0]}…"):
        mu, W, lam, gallery, seconds = fit(dataset, method)
    return faces, train, test, mu, W, lam, gallery, seconds


def method_summary(method, faces, train, seconds):
    """One line: fit time and the size of the matrix the method works on."""
    n, d = len(train), faces.X.shape[1]
    size = {"Method 1": f"covariance matrix C is d × d = {d} × {d}",
            "Method 2": f"works on X̃ directly ({n} × {d}), no product matrix",
            "Method 3": f"Gram matrix G is n × n = {n} × {n}"}[method.split(" ·")[0]]
    st.caption(f"**{method}**: fit took {seconds:.1f} s; {size}.")


def compare(dataset, method, W):
    """Largest principal angle to every other method already fitted on this dataset."""
    if not st.sidebar.checkbox("Compare with the other methods"):
        return
    for other in METHODS:
        if other == method:
            continue
        W_other = fitted().get((dataset, other))
        if W_other is None:
            st.sidebar.caption(f"{other}: fit it first.")
        else:
            r = min(W.shape[1], W_other.shape[1])
            angle = np.max(principal_angles(W[:, :r], W_other[:, :r]))
            st.sidebar.caption(f"{other}: largest principal angle {angle:.1e} rad.")


def choose_dataset():
    """Sidebar step 1: the dataset (the first sidebar selectbox)."""
    st.sidebar.header("1. Choose a face")
    dataset = st.sidebar.selectbox("Dataset", list(LOADERS))
    st.sidebar.caption(DATASET_NOTES[dataset])
    method = st.sidebar.radio("PCA method", list(METHODS), index=2)
    return dataset, method


def controls(faces, test):
    """Rest of the sidebar: person and test photo, distance metric, optional damage."""
    people = np.unique(faces.labels[test])
    names = [faces.people[p] for p in people]
    person = people[names.index(st.sidebar.selectbox(
        "Person", names, help="Whose photo to recognise."))]
    photos = test[faces.labels[test] == person]
    photo = st.sidebar.selectbox(
        "Test photo", photos, format_func=lambda i: f"Photo {list(photos).index(i) + 1} "
                                                    f"of {len(photos)}",
        help="Only held-out photos are offered: the model never saw them in training.")

    st.sidebar.header("2. How to compare faces")
    metric = st.sidebar.radio(
        "Distance metric", config.METRICS, format_func=METRIC_LABELS.get,
        help="How the distance between two face codes is measured. "
             "Smaller distance means more similar faces.")
    st.sidebar.caption(METRIC_NOTES[metric])

    st.sidebar.header("3. Stress test (optional)")
    damage = st.sidebar.radio(
        "Damage the test photo", ["none", *SEVERITIES], format_func=DAMAGE_LABELS.get,
        help="Corrupt the photo before recognising it, to see how robust the method is.")
    severity = 0
    if damage != "none":
        levels = SEVERITIES[damage]
        severity = st.sidebar.select_slider("Strength", levels, value=levels[2])
    return person, photo, metric, damage, severity


def enlarged(picture):
    """Blow a small face up with whole-pixel blocks so it shows sharp, not blurred."""
    factor = max(1, DISPLAY_HEIGHT // picture.shape[0])
    return np.repeat(np.repeat(picture, factor, axis=0), factor, axis=1)


def as_picture(u, shape):
    """Scale an eigenface to 0..1 for display, with 0 at mid-grey."""
    return (0.5 + 0.5 * u / np.max(np.abs(u))).reshape(shape)


def header():
    st.title("Face recognition with eigenfaces")
    st.markdown(
        "Every face is turned into a short code of **"
        f"{config.HEADLINE_K} numbers**: how much of each *eigenface* (a basic face "
        "pattern learned from the training photos) it contains. A new photo is "
        "recognised by finding the training photo with the **closest code**.")


def dataset_summary(dataset, faces, train, test):
    st.caption(f"{dataset}: {len(faces.people)} people, {len(train)} training photos, "
               f"{len(test)} held-out test photos. Use the sidebar to pick a photo.")


def verdict(faces, guess, person):
    """The answer: the one success or error box of the page, then who is who."""
    st.markdown("**Answer**")
    if guess == person:
        st.success("Recognised correctly")
    else:
        st.error("Recognised wrongly")
    st.markdown(f"Predicted: **{faces.people[guess]}**  \n"
                f"Actually: **{faces.people[person]}**")
    st.caption("The prediction is the person in Match 1, the closest training "
               "photo below.")


def show_input(faces, photo, image, rebuilt, damage, severity, guess, person):
    """Step 1: the photo that goes in, what its code keeps of it, and the answer."""
    st.subheader("1 · The photo to recognise")
    pictures = [(faces.images[photo], "Test photo",
                 "Held out from training: the model has never seen it.")]
    if damage != "none":
        pictures.append((image, "Damaged photo",
                         f"{DAMAGE_LABELS[damage]}, strength {severity}. "
                         "This is what gets recognised."))
    pictures.append((np.clip(rebuilt, 0, 1), f"Rebuilt from its {config.HEADLINE_K}-number code",
                     "Mean face plus the eigenfaces in the code's amounts. "
                     "This is all the model knows about the photo."))
    columns = st.columns([1] * len(pictures) + [1.2])
    for column, (picture, title, note) in zip(columns, pictures):
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.image(enlarged(picture), width="content")
            st.caption(note)
    with columns[len(pictures)].container(border=True, height="stretch"):
        verdict(faces, guess, person)


def show_matches(faces, person, matches, dist, metric):
    """Step 2: the 5 closest training photos, closest first, with their distances."""
    st.subheader("2 · The closest training photos")
    st.caption(f"Ranked by {METRIC_LABELS[metric].lower()} distance "
               "between codes; smaller is more similar. Match 1 decides the answer.")
    for rank, (column, i, value) in enumerate(zip(st.columns(5), matches, dist), 1):
        same = faces.labels[i] == person
        with column.container(border=True):
            st.markdown(f"**Match {rank}**" + (" (decides)" if rank == 1 else ""))
            st.image(enlarged(faces.images[i]), width="content")
            st.markdown(f"**{faces.people[faces.labels[i]]}**")
            st.markdown(":green-badge[Same person]" if same
                        else ":red-badge[Different person]")
            st.metric("Distance", f"{value:.3f}")


def show_eigenfaces(faces, mu, W):
    """Under the hood: the mean face and the first eigenfaces (signs are arbitrary)."""
    st.subheader("3 · The building blocks: mean face and eigenfaces")
    st.caption("Every code describes a face as the mean face plus amounts of these "
               "eigenfaces. They come from the training photos only, ordered from "
               "the pattern that varies most between faces to the one that varies "
               "least. Grey is zero, light and dark are opposite signs, and the "
               "sign of each one is arbitrary.")
    shape = faces.images.shape[1:]
    count = min(SHOWN_EIGENFACES, W.shape[1])
    pictures = [mu.reshape(shape)] + [as_picture(W[:, i], shape) for i in range(count)]
    titles = ["Mean face"] + [f"Eigenface {i + 1}" for i in range(count)]
    for start in range(0, len(pictures), 6):
        for column, picture, title in zip(st.columns(6), pictures[start:start + 6],
                                          titles[start:start + 6]):
            column.image(enlarged(picture), caption=title, width="stretch")


def main():
    st.set_page_config(page_title="Eigenfaces demo", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    if interfaces.stubs_in_use():
        st.warning("NOT FINAL: temporary np.linalg stubs are in use for "
                   + "; ".join(interfaces.stubs_in_use()))
    header()
    dataset, method = choose_dataset()
    faces, train, test, mu, W, lam, gallery, seconds = prepare(dataset, method)
    method_summary(method, faces, train, seconds)
    compare(dataset, method, W)
    person, photo, metric, damage, severity = controls(faces, test)
    dataset_summary(dataset, faces, train, test)

    image = faces.images[photo]
    if damage != "none":
        image = corrupt(image[None], damage, severity, seed=0)[0]
    code = recognition.project(image.reshape(1, -1), mu, W)        # z = W^T (x - mu)
    rebuilt = (mu + code[0] @ W.T).reshape(image.shape)            # x ~ mu + W z
    index, dist = recognition.nearest_matches(code, gallery, metric, lam, 5)
    matches = train[index[0]]
    guess = faces.labels[matches[0]]            # 1-NN: the closest face decides

    show_input(faces, photo, image, rebuilt, damage, severity, guess, person)
    show_matches(faces, person, matches, dist[0], metric)
    st.divider()
    show_eigenfaces(faces, mu, W)


main()
