"""Lets the tests import `eigenfaces` whichever folder pytest is run from."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
