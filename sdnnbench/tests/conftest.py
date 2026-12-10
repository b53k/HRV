"""Shared fixtures. Dataset fixtures are session-scoped: loading all six rows takes a few seconds."""

import pytest

from sdnnbench.records import DATASETS, load_dataset


@pytest.fixture(scope="session")
def records_by_dataset():
    return {name: list(load_dataset(name)) for name in DATASETS}


@pytest.fixture(scope="session")
def reference_build(tmp_path_factory):
    """One reference build into a temporary directory, shared by the reference tests."""
    from sdnnbench.references.build import REF_VERSION, build_references

    out = tmp_path_factory.mktemp("ref")
    return build_references(out_dir=out / REF_VERSION, plots=False)
