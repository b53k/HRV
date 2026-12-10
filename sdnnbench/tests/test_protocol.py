"""Task 1.3: the protocol file loads and a file with a key removed is rejected."""

import copy
import json

import pytest

from sdnnbench.protocol import REQUIRED_KEYS, ProtocolError, load_protocol, protocol_path


def test_protocol_v1_loads_with_design_values():
    cfg = load_protocol("protocol-v1")
    assert cfg["protocol_version"] == "protocol-v1"
    assert cfg["grid"]["rate_hz"] == 100 and cfg["grid"]["gap_ms"] == 250
    assert cfg["window"]["length_s"] == 120 and cfg["window"]["min_coverage"] == 0.8
    nn = cfg["nn_rule"]
    assert (nn["min_ms"], nn["max_ms"], nn["max_rel_deviation"], nn["median_length"]) == (250, 2000, 0.30, 5)
    assert cfg["upslope"]["search_ms"] == 350
    assert cfg["folds"]["n_folds"] == 5 and "seed" in cfg["folds"]
    assert cfg["bootstrap"]["n_resamples"] == 2000 and "seed" in cfg["bootstrap"]
    assert cfg["calibration"]["type"] == "affine"


def _all_key_paths():
    yield ("protocol_version",)
    for section, keys in REQUIRED_KEYS.items():
        yield (section,)
        for k in keys:
            yield (section, k)


@pytest.mark.parametrize("path", list(_all_key_paths()), ids=lambda p: ".".join(p))
def test_missing_key_is_rejected(tmp_path, path):
    cfg = copy.deepcopy(json.loads(protocol_path("protocol-v1").read_text()))
    node = cfg
    for k in path[:-1]:
        node = node[k]
    del node[path[-1]]
    f = tmp_path / "protocol-broken.json"
    f.write_text(json.dumps(cfg))
    with pytest.raises(ProtocolError, match=path[-1]):
        load_protocol(f)
