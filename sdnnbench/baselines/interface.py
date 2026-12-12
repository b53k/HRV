"""The method interface (design D5).

Every method run through the harness, baseline or later model, is an object with:

* ``name``: the column name in the results table;
* ``version``: a string that changes whenever the method's behaviour changes
  (include pinned third-party versions, e.g. ``"1 (neurokit2 0.2.12)"``);
* ``citation``: where the method comes from;
* ``trained_on``: ``{"designed" | "pretrained" | "trained": [dataset, ...]}``, the
  datasets the method was designed or tuned on, pre-trained on, or trained on. Names
  must be exactly those in :data:`sdnnbench.records.DATASETS`. The table's
  not-held-out flags come only from this declaration;
* ``trainable``: ``False`` if ``fit`` does nothing, so the harness predicts once
  instead of once per fold;
* ``fit(train_windows)``: called with the training units of one plan (four lab folds,
  or all lab units before the public rows). Each window carries ``target_sdnn_ms``;
* ``predict(window)``: returns :class:`BeatTimes`, :class:`Sdnn` or ``None`` (abstain).

The harness's own contract types are re-exported here so a method needs one import.
"""

from __future__ import annotations

from typing import Sequence

from ..protocol import load_protocol
from ..protocol.harness import BeatTimes, Sdnn, Window
from ..records import DATASETS

__all__ = ["BeatTimes", "Sdnn", "Window", "Method", "DATASETS", "protocol_setting"]


class Method:
    """Base class for a method. Subclasses set the class attributes and override
    :meth:`predict` (and :meth:`fit` if ``trainable``)."""

    name: str = ""
    version: str = "1"
    citation: str = ""
    trained_on: dict[str, list[str]] = {}
    trainable: bool = False
    human_in_the_loop: bool = False     # uses the hand-curated PPG beats

    def fit(self, train_windows: Sequence[Window]) -> None:
        """No-op for training-free methods."""

    def predict(self, window: Window) -> BeatTimes | Sdnn | None:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, version={self.version!r})"


def protocol_setting(section: str, key: str, protocol: str = "protocol-v1"):
    """One setting of a protocol version, for methods that use a protocol value (for
    example the upslope search window)."""
    return load_protocol(protocol)[section][key]
