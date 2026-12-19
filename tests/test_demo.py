"""Runs the Streamlit page without a browser and uses its controls."""
from pathlib import Path

import pytest

from eigenfaces import config, interfaces
from experiments.robustness import SEVERITIES

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
DEMO = str(Path(__file__).resolve().parent.parent / "demo.py")


def check_page(app):
    """No crash, five distances in increasing order, one verdict, banner if stubs."""
    assert not app.exception
    distances = [float(m.value) for m in app.metric]
    assert len(distances) == 5 and distances == sorted(distances)
    assert len(app.success) + len(app.error) == 1
    assert len(app.warning) == bool(interfaces.stubs_in_use())


def test_demo_controls():
    app = AppTest.from_file(DEMO, default_timeout=120).run()
    check_page(app)
    _, metric, damage = app.sidebar.radio
    for choice in config.METRICS:
        check_page(metric.set_value(choice).run())
    for choice in SEVERITIES:
        check_page(damage.set_value(choice).run())


def test_demo_method_selector():
    """Method 1 fits and the page works; Method 2 is left out, it takes minutes."""
    app = AppTest.from_file(DEMO, default_timeout=300).run()
    method = app.sidebar.radio[0]
    assert method.value.startswith("Method 3")
    check_page(method.set_value("Method 1 · Covariance (A)").run())
    check_page(app.sidebar.checkbox[0].check().run())


def test_demo_lfw():
    app = AppTest.from_file(DEMO, default_timeout=120).run()
    check_page(app.sidebar.selectbox[0].set_value("LFW").run())
