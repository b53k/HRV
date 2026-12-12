"""Baselines (design D5, D6). Each is a :class:`~.interface.Method`; the harness runs them.

``BASELINES`` lists the import paths of the baseline set in table column order, in the
form the evaluation CLI takes (``--method sdnnbench.baselines.curated:CuratedUpslope``).
"""

BASELINES = (
    "sdnnbench.baselines.anchors:TrainingMean",
    "sdnnbench.baselines.anchors:HeartRateOnly",
    "sdnnbench.baselines.detectors:ElgendiPeak",
    "sdnnbench.baselines.detectors:ElgendiUpslope",
    "sdnnbench.baselines.detectors:MSPTDfastUpslope",
    "sdnnbench.baselines.detectors:HeartPy",
    "sdnnbench.baselines.curated:CuratedAsIs",
    "sdnnbench.baselines.curated:CuratedUpslope",
    "sdnnbench.baselines.papagei:PaPaGeiS",
    "sdnnbench.baselines.features:PulseIntervalRegression",
)

BAR = "sdnnbench.baselines.curated:CuratedUpslope"
"""The bar later methods are compared against (paired differences)."""
