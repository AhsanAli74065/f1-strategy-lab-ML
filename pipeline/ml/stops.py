"""Model 2 - STOPS. How many pit stops will this driver make: 0-1, 2 or 3+?

Multi-class classification. One row = one driver who finished the race (a retirement would make fewer
stops and corrupt the label). Same pre-race features as the podium model.
"""
from sklearn.linear_model import LogisticRegression

import config
import features
from .common import Spec, race_options

SPEC = Spec(
    name="stops", title="Number of pit stops", question="How many pit stops will this driver make?",
    task="classification", dataset=features.driver_race_table, target="stops_class",
    prepare=lambda df: df[df.stops_class.notna()],
    num=["grid_position", "year", "track_temp", "rain"], cat=["driver", "team", "circuit"],
    estimator=lambda: LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
    grid={"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},        # 4 x 2 = 8 candidates
    scoring="f1_macro", split="stratified",
    example={"driver": "VER", "team": "Red Bull Racing", "circuit": "Suzuka", "grid_position": 2, "year": 2026,
             "track_temp": 32.0, "rain": 0},
    options=race_options)
