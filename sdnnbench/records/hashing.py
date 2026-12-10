"""Curated-input hash check (task 2.4).

Lists every curated file the loaders read, without loading them, and hashes each with
SHA-256. A build compares the hashes before and after it runs; the reference manifest
stores them so a later build can tell exactly which inputs changed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .. import REPO_ROOT
from . import DATASETS


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(REPO_ROOT))


def curated_input_files(datasets=DATASETS) -> list[Path]:
    """Every curated file read for the given datasets, sorted and de-duplicated.

    HRV-Lab: each ``.npz`` the loader opens, plus its ``hrv_log.txt`` (read only by the
    label check, never as a reference source). Public rows: the files
    ``visualize_updated.load`` reads for each record.
    """
    files: set[Path] = set()
    if "HRV-Lab" in datasets:
        from .lab import lab_npz_files
        for npz in lab_npz_files():
            files.add(npz)
            if (npz.parent / "hrv_log.txt").exists():
                files.add(npz.parent / "hrv_log.txt")
    from .public import CORPUS, source_files, vu
    for corpus in sorted({CORPUS[d] for d in datasets if d in CORPUS}):
        for rec in vu().records(corpus):
            files.update(source_files(corpus, rec))
    return sorted(files)


def hash_inputs(paths) -> dict[str, str]:
    return {rel(p): sha256_file(p) for p in paths}


def changed(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Paths whose hash differs, or that appeared or disappeared."""
    return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
