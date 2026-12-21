"""Model 3 - PIT SOON. Will this driver pit within the next 3 laps?

Binary classification, very imbalanced (a stop is rare). One row = one lap of one driver, described by what
is known at the end of that lap. Laps of the same race are strongly related, so the split keeps whole races
together (StratifiedGroupKFold) instead of shuffling laps. The metric is average precision (area under the
precision-recall curve): it does not reward answering "no" all the time.
"""
from sklearn.linear_model import LogisticRegression

import config
import features
from .common import Spec

DRY_WET = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]


def _options(df):
    return {"circuit": sorted(df.circuit.dropna().unique().tolist()), "compound": DRY_WET,
            "track_temp": round(float(df.track_temp.median()), 1), "max_lap": int(df.lap_number.max()),
            "horizon": config.PIT_SOON_HORIZON}


SPEC = Spec(
    name="pit_soon", title="Pit within 3 laps", question="Will this driver pit within the next 3 laps?",
    task="classification", dataset=features.pit_soon_table, target="pit_soon",
    num=["lap_number", "laps_remaining", "tyre_age", "stint_number", "position", "track_temp", "rain", "lap_delta"],
    cat=["compound", "circuit"],
    estimator=lambda: LogisticRegression(max_iter=3000, random_state=config.RANDOM_STATE),
    grid={"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},        # 4 x 2 = 8 candidates
    scoring="average_precision", split="stratified_group", labels={0: "no stop soon", 1: "stop within 3 laps"},
    example={"circuit": "Suzuka", "compound": "MEDIUM", "lap_number": 18, "laps_remaining": 35, "tyre_age": 18,
             "stint_number": 1, "position": 6, "track_temp": 32.0, "rain": 0, "lap_delta": 0.4},
    options=_options)
