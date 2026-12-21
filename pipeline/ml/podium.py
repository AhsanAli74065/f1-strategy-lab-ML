"""Model 1 - PODIUM. Will this driver finish on the podium (official position 1-3)?

Binary classification. One row = one driver in one race. Only facts known BEFORE the start are used.
About 3 of every ~20 starters reach the podium, so the classes are imbalanced: that is why accuracy is a
poor yardstick (always answering "no podium" scores ~85 %) and the search maximises F1 instead.
"""
from sklearn.linear_model import LogisticRegression

import config
import features
from .common import Spec, race_options

SPEC = Spec(
    name="podium", title="Podium finish", question="Will this driver finish on the podium (top 3)?",
    task="classification", dataset=features.driver_race_table, target="podium",
    num=["grid_position", "year", "track_temp", "rain"], cat=["driver", "team", "circuit"],
    estimator=lambda: LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
    grid={"model__C": [0.01, 0.1, 1, 10, 100], "model__class_weight": [None, "balanced"]},   # 5 x 2 = 10 candidates
    scoring="f1", split="stratified", labels={0: "no podium", 1: "podium"},
    example={"driver": "VER", "team": "Red Bull Racing", "circuit": "Suzuka", "grid_position": 2, "year": 2026,
             "track_temp": 32.0, "rain": 0},
    options=race_options)
