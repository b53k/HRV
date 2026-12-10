"""The evaluation protocol: one versioned JSON file holds every setting (design D4).

The harness reads settings only through :func:`load_protocol`. A file missing any
required key is rejected, so a protocol cannot silently fall back to a default.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROTOCOL_DIR = Path(__file__).resolve().parent
DEFAULT_VERSION = "protocol-v1"

# Every setting named in design D4, as (section, key) pairs.
REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "grid": ("rate_hz", "gap_ms", "lab_interpolation", "public_interpolation", "lab_bandpass_hz"),
    "window": ("length_s", "min_coverage", "sensitivity_lengths_s", "whole_recording_sensitivity"),
    "nn_rule": ("min_ms", "max_ms", "max_rel_deviation", "median_length", "median_edge_mode"),
    "upslope": ("search_ms",),
    "folds": ("n_folds", "seed"),
    "bootstrap": ("n_resamples", "seed"),
    "calibration": ("type",),
}


class ProtocolError(ValueError):
    """Raised when a protocol file is missing a setting or is malformed."""


def protocol_path(version: str = DEFAULT_VERSION) -> Path:
    name = version if version.startswith("protocol-") else f"protocol-{version}"
    return PROTOCOL_DIR / f"{name}.json"


def validate(cfg: dict) -> dict:
    """Return ``cfg`` unchanged, or raise :class:`ProtocolError` listing every missing key."""
    missing = []
    if "protocol_version" not in cfg:
        missing.append("protocol_version")
    for section, keys in REQUIRED_KEYS.items():
        sub = cfg.get(section)
        if not isinstance(sub, dict):
            missing.append(section)
            continue
        missing += [f"{section}.{k}" for k in keys if k not in sub]
    if missing:
        raise ProtocolError(f"protocol is missing required settings: {', '.join(missing)}")
    return cfg


def load_protocol(source: str | Path = DEFAULT_VERSION) -> dict:
    """Load and validate a protocol by version name (``protocol-v1``) or file path."""
    path = Path(source)
    if not path.suffix:
        path = protocol_path(str(source))
    try:
        cfg = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"{path}: not valid JSON ({exc})") from exc
    return validate(cfg)


def config_hash(cfg: dict) -> str:
    """SHA-256 of the canonical JSON form, for embedding in results."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
