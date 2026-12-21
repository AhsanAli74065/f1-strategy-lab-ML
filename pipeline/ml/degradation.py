"""Model 4 - DEGRADATION. How many seconds slower than his normal pace is a lap at this tyre age?

Regression. One row = one clean, dry lap. The target (lap_delta) is the lap time minus that driver's median
clean lap time in the race, so it is about the tyres, not about the car. Features: tyre age, compound, lap number
(fuel burn and track evolution), track temperature, circuit and year. The split keeps whole races together.
Gradient boosting is used because tyre wear is not a straight line (the tyres can fall off a cliff).
"""
from sklearn.ensemble import HistGradientBoostingRegressor

import config
import features
from .common import Spec


def _options(df):
    return {"circuit": sorted(df.circuit.dropna().unique().tolist()), "compound": list(features.DRY),
            "years": sorted(int(y) for y in df.year.unique()), "track_temp": round(float(df.track_temp.median()), 1),
            "max_age": int(df.tyre_age.max())}


def _extra(df):
    base = df.groupby("circuit").lap_duration.median().round(3).to_dict()
    return {"base_lap": base, "default_base_lap": round(float(df.lap_duration.median()), 3),
            "max_age": int(df.tyre_age.max()), "max_lap": int(df.lap_number.max()),
            "default_year": int(df.year.max()), "default_temp": round(float(df.track_temp.median()), 1)}


SPEC = Spec(
    name="degradation", title="Tyre degradation", question="How much slower is a lap at this tyre age?",
    task="regression", dataset=features.degradation_table, target="lap_delta",
    num=["tyre_age", "lap_number", "track_temp", "year"], cat=["compound", "circuit"],
    estimator=lambda: HistGradientBoostingRegressor(random_state=config.RANDOM_STATE),
    grid={"model__learning_rate": [0.05, 0.1], "model__max_iter": [100, 300], "model__max_depth": [3, None]},  # 8 candidates
    scoring="neg_mean_absolute_error", split="group",
    example={"circuit": "Suzuka", "compound": "MEDIUM", "tyre_age": 15, "lap_number": 25, "track_temp": 32.0, "year": 2026},
    options=_options, extra_meta=_extra)
