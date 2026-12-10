"""Subject and family identity for the project's own corpus.

Recording paths look like::

    data/raw_data/Day_1_Mom/HRV102M/anticipatory/anticipatory.npz
                  ^cohort   ^subject ^condition

The same person is recorded on both days, so ``HRV102M`` under ``Day_1_Mom``
and under ``Day_2_Mom`` is one subject, not two. Mother and teen of a household
share a numeric stem (``HRV102M`` / ``HRV102T``) and form a family.
"""

from __future__ import annotations

import re
from pathlib import Path

_SUBJECT_RE = re.compile(r"^HRV\d+[MT]$", re.IGNORECASE)
_COHORT_RE = re.compile(r"^Day_\d+_(Mom|Teen)$", re.IGNORECASE)


class IdentityError(ValueError):
    """Raised when a recording path carries no recoverable subject identity."""


def subject_id(path: str | Path) -> str:
    """Subject id for a recording path, stable across days and conditions."""
    parts = Path(path).parts
    for part in parts:
        if _SUBJECT_RE.match(part):
            return part.upper()
    raise IdentityError(f"no subject id (HRV<digits><M|T>) in path: {path}")


def family_id(path: str | Path) -> str:
    """Household id shared by the mother and teen of a dyad."""
    return re.sub(r"[MT]$", "", subject_id(path))


def cohort_id(path: str | Path) -> str:
    """Day/role cohort, e.g. ``Day_1_Mom``."""
    for part in Path(path).parts:
        if _COHORT_RE.match(part):
            return part
    raise IdentityError(f"no cohort (Day_<n>_<Mom|Teen>) in path: {path}")


def condition_id(path: str | Path) -> str:
    """Recording condition, e.g. ``mental_stress`` - the parent directory."""
    return Path(path).parent.name
