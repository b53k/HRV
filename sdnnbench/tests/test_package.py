"""Smoke test: the package and the reused ``src`` helpers import."""


def test_import_package():
    import sdnnbench

    assert sdnnbench.__version__
    assert (sdnnbench.REPO_ROOT / "src" / "metrics.py").exists()


def test_src_helpers_importable():
    from src.metrics import compute_rr_intervals
    from src.splits import grouped_kfold  # noqa: F401

    import numpy as np

    assert compute_rr_intervals(np.array([0.0, 1000.0, 2000.0]), []) == [1000.0, 1000.0]
