"""Data exclusion rules and the exclusion report.

Two guards cover the At-Home corpus, which must never reach training:

* an **allowlist** - the project's own recordings live under ``Day_<n>_<Mom|Teen>``
  cohorts, and only those are discovered;
* a **denylist** - any path mentioning "at home" in any spelling is rejected even
  if it somehow reaches a loader.

The allowlist is the primary guard. A denylist alone is fragile: the original
filter tested ``"At_Home" not in path.parts``, which silently stopped excluding
anything once the directory was renamed to
``At_Home_DO_NOT_USE_THIS_FOR_TRAINING`` - letting 931 recordings through.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

_COHORT_DIR_RE = re.compile(r"^Day_\d+_(Mom|Teen)$", re.IGNORECASE)
_FORBIDDEN_RE = re.compile(r"at[\s_\-]*home", re.IGNORECASE)


class ForbiddenDataError(RuntimeError):
    """Raised when an excluded corpus is about to be read."""


def is_forbidden(path: str | Path) -> bool:
    """True if the path belongs to a corpus that must never be loaded."""
    return bool(_FORBIDDEN_RE.search(str(path)))


def assert_allowed(path: str | Path) -> None:
    """Raise :class:`ForbiddenDataError` if the path is excluded."""
    if is_forbidden(path):
        raise ForbiddenDataError(
            f"refusing to read excluded At-Home data: {path}"
        )


def is_project_cohort_dir(path: str | Path) -> bool:
    """True for a ``Day_<n>_<Mom|Teen>`` cohort directory."""
    return bool(_COHORT_DIR_RE.match(Path(path).name))


def find_project_recordings(root: str | Path) -> list[Path]:
    """Discover the project's own ``.npz`` recordings under ``root``.

    Allowlist-based: only ``Day_*`` cohort directories are searched, so a new
    sibling corpus cannot be picked up by accident.
    """
    root = Path(root)
    found: list[Path] = []
    for cohort in sorted(p for p in root.iterdir() if p.is_dir()):
        if not is_project_cohort_dir(cohort):
            continue
        for npz in sorted(cohort.rglob("*.npz")):
            assert_allowed(npz)
            found.append(npz)
    return found


@dataclass
class ExclusionReport:
    """Counts of what was dropped and why, per dataset."""

    dataset: str
    reasons: Counter = field(default_factory=Counter)
    examples: dict[str, str] = field(default_factory=dict)

    def record(self, reason: str, path: str | Path | None = None) -> None:
        self.reasons[reason] += 1
        if path is not None:
            self.examples.setdefault(reason, str(path))

    @property
    def total(self) -> int:
        return sum(self.reasons.values())

    def as_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "total_excluded": self.total,
            "reasons": dict(sorted(self.reasons.items())),
            "examples": dict(sorted(self.examples.items())),
        }

    def render(self) -> str:
        if not self.reasons:
            return f"{self.dataset}: no exclusions"
        lines = [f"{self.dataset}: {self.total} excluded"]
        for reason, n in sorted(self.reasons.items()):
            lines.append(f"  {n:5d}  {reason}")
        return "\n".join(lines)
