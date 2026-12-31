import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def _private_library(tmp_path, monkeypatch):
    """Tests never touch a real library in the home folder."""
    monkeypatch.setenv("PLAB_LIBRARY", str(tmp_path / "plab-library"))
