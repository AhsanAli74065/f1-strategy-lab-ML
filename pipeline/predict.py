"""
predict.py - reload a saved Pipeline with joblib and predict.

Command line (the live demo):
    python pipeline/predict.py podium --example                  predict the example row stored with the model
    python pipeline/predict.py podium --json "{...one row...}"   predict a row you type
The website's Prediction and Strategy tabs call predict() through server.py (POST /api/predict/<model>).

Every request is checked with pydantic first, so a wrong value (grid position 99, an unknown tyre compound,
stop laps out of order) is refused with a clear message instead of reaching the model.
"""
import argparse
import json
import sys
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from pydantic import BaseModel, Field, ValidationError, model_validator

import config

MIN_STINT = 3
Dry = Literal["SOFT", "MEDIUM", "HARD"]
AnyCompound = Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]


class ModelMissing(Exception):
    """The model has not been trained yet."""


# ===================================================================== request schemas
class RaceInput(BaseModel):
    """Podium and stops models: one driver in one race, known before the start."""
    driver: str = Field(min_length=1, max_length=8)
    team: str = Field(min_length=1, max_length=60)
    circuit: str = Field(min_length=1, max_length=60)
    grid_position: int = Field(ge=1, le=30)
    year: int = Field(ge=2018, le=2100)
    track_temp: float = Field(ge=0, le=80)
    rain: int = Field(ge=0, le=1)


class PitSoonInput(BaseModel):
    """Pit-soon model: one lap, as known at the end of that lap."""
    circuit: str = Field(min_length=1, max_length=60)
    compound: AnyCompound
    lap_number: int = Field(ge=1, le=100)
    laps_remaining: int = Field(ge=0, le=100)
    tyre_age: int = Field(ge=0, le=70)
    stint_number: int = Field(ge=1, le=8)
    position: int = Field(ge=1, le=30)
    track_temp: float = Field(ge=0, le=80)
    rain: int = Field(ge=0, le=1)
    lap_delta: Optional[float] = Field(default=None, ge=-30, le=60)


class DegradationRow(BaseModel):
    """Degradation model, one lap (used by the command-line demo)."""
    circuit: str = Field(min_length=1, max_length=60)
    compound: Dry
    tyre_age: int = Field(ge=1, le=config.ML_MAX_STINT)
    lap_number: int = Field(ge=1, le=100)
    track_temp: float = Field(ge=0, le=80)
    year: int = Field(ge=2018, le=2100)


class StrategyPlan(BaseModel):
    """A whole race plan chosen by the user: stop laps and one compound per stint."""
    circuit: str = Field(min_length=1, max_length=60)
    year: int = Field(ge=2018, le=2100)
    track_temp: float = Field(ge=0, le=80)
    laps: int = Field(ge=20, le=80)
    pit_loss: float = Field(ge=5, le=60)
    stops: list[int] = Field(min_length=1, max_length=4)       # a stop at the END of each listed lap
    compounds: list[Dry]                                        # one per stint = stops + 1

    @model_validator(mode="after")
    def _check(self):
        if len(self.compounds) != len(self.stops) + 1:
            raise ValueError("compounds must have exactly one more entry than stops (one per stint)")
        edges = [0, *self.stops, self.laps]
        if any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError("stop laps must be increasing and inside the race")
        for i, (a, b) in enumerate(zip(edges, edges[1:]), 1):
            if b - a < MIN_STINT:
                raise ValueError(f"stint {i} is {b - a} laps; the minimum is {MIN_STINT}")
            if b - a > config.ML_MAX_STINT:
                raise ValueError(f"stint {i} is {b - a} laps; the model only knows tyres up to {config.ML_MAX_STINT} laps")
        if len(set(self.compounds)) < 2:
            raise ValueError("a dry race must use at least two different compounds")
        return self


INPUTS = {"podium": RaceInput, "stops": RaceInput, "pit_soon": PitSoonInput}


# ========================================================================== loading
_cache = {}


def load_model(name):
    """Reload the saved Pipeline (cached until the file changes). Returns (pipeline, metadata)."""
    path, meta_path = config.MODELS_DIR / f"{name}.joblib", config.MODELS_DIR / f"{name}.meta.json"
    if not path.exists() or not meta_path.exists():
        raise ModelMissing(f"The {name} model has not been trained yet. Run: python pipeline/train.py {name}")
    stamp = path.stat().st_mtime
    hit = _cache.get(name)
    if hit and hit[0] == stamp:
        return hit[1], hit[2]
    pipe, meta = joblib.load(path), json.loads(meta_path.read_text())
    _cache[name] = (stamp, pipe, meta)
    return pipe, meta


def _warnings(meta):
    trained = meta["versions"]["scikit-learn"]
    if trained != sklearn.__version__:
        return [f"Model trained with scikit-learn {trained}, running {sklearn.__version__}: results may differ."]
    return []


# ======================================================================= predicting
def _classify(name, inp):
    pipe, meta = load_model(name)
    cols = meta["features"]["num"] + meta["features"]["cat"]
    row = pd.DataFrame([inp.model_dump()])[cols].astype({c: object for c in meta["features"]["cat"]})
    proba = pipe.predict_proba(row)[0]
    classes = list(pipe.named_steps["model"].classes_)
    label = lambda c: meta["labels"].get(str(c), str(c))                 # noqa: E731
    probs = {label(c): round(float(p), 4) for c, p in zip(classes, proba)}
    out = {"model": name, "prediction": label(classes[int(np.argmax(proba))]), "probabilities": probs,
           "warnings": _warnings(meta)}
    known = meta["options"]
    for field in ("driver", "team", "circuit"):                           # unseen category = ignored by the encoder
        if field in known and getattr(inp, field) not in known[field]:
            out["warnings"].append(f"{field} '{getattr(inp, field)}' was not in the training data; it is ignored.")
    return out


def _degradation_frame(circuit, year, temp, compounds_by_lap, ages, laps):
    return pd.DataFrame({"tyre_age": ages, "lap_number": laps, "track_temp": temp, "year": year,
                         "compound": compounds_by_lap, "circuit": circuit})


def predict_plan(plan):
    """Predicted lap time of every lap of a user-chosen strategy."""
    pipe, meta = load_model("degradation")
    extra = meta["extra"]
    edges = [0, *plan.stops, plan.laps]
    compounds, ages, stint_of = [], [], []
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        for lap in range(a + 1, b + 1):
            compounds.append(plan.compounds[i])
            ages.append(lap - a)
            stint_of.append(i)
    laps = list(range(1, plan.laps + 1))
    cols = meta["features"]["num"] + meta["features"]["cat"]
    X = _degradation_frame(plan.circuit, plan.year, plan.track_temp, compounds, ages, laps)[cols]
    delta = pipe.predict(X)
    warns = _warnings(meta)
    base = extra["base_lap"].get(plan.circuit)
    if base is None:
        base = extra["default_base_lap"]
        warns.append(f"No lap-time data for '{plan.circuit}'; the average of all circuits is used as the base lap time.")
    if max(ages) > extra["max_age"]:
        warns.append(f"Tyre ages above {extra['max_age']} laps were never seen in training: those laps are extrapolated.")
    out_laps, stints = [], []
    for i, (lap, comp, age, d) in enumerate(zip(laps, compounds, ages, delta)):
        stop = lap in plan.stops
        out_laps.append({"lap": lap, "stint": stint_of[i] + 1, "compound": comp, "tyre_age": age,
                         "delta": round(float(d), 3), "lap_time": round(base + float(d) + (plan.pit_loss if stop else 0), 3),
                         "stop": stop})
    for s in range(len(edges) - 1):
        part = [r for r in out_laps if r["stint"] == s + 1]
        stints.append({"stint": s + 1, "compound": plan.compounds[s], "from_lap": edges[s] + 1, "to_lap": edges[s + 1],
                       "laps": len(part), "time": round(sum(r["lap_time"] for r in part), 3)})
    return {"model": "degradation", "base_lap": round(base, 3), "laps": out_laps, "stints": stints,
            "total_time": round(sum(r["lap_time"] for r in out_laps), 3), "stops": len(plan.stops), "warnings": warns}


def predict(name, payload):
    """Validate the request with pydantic, then predict. Raises ValidationError / ModelMissing."""
    if name in INPUTS:
        return _classify(name, INPUTS[name].model_validate(payload))
    if name == "degradation":
        if "stops" in payload:
            return predict_plan(StrategyPlan.model_validate(payload))
        row = DegradationRow.model_validate(payload)
        pipe, meta = load_model(name)
        cols = meta["features"]["num"] + meta["features"]["cat"]
        delta = float(pipe.predict(pd.DataFrame([row.model_dump()])[cols])[0])
        return {"model": name, "prediction": round(delta, 3), "unit": "seconds slower than the driver's median lap",
                "warnings": _warnings(meta)}
    raise KeyError(name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["podium", "stops", "pit_soon", "degradation"])
    ap.add_argument("--json", help="one row as JSON, e.g. '{\"driver\": \"VER\", ...}'")
    ap.add_argument("--example", action="store_true", help="use the example row saved with the model")
    a = ap.parse_args(argv)
    try:
        _, meta = load_model(a.model)
        payload = json.loads(a.json) if a.json else meta["example"]
        print(f"Reloaded models/{a.model}.joblib (trained {meta['trained_at']}, scikit-learn {meta['versions']['scikit-learn']})")
        print("Input :", json.dumps(payload))
        print("Output:", json.dumps(predict(a.model, payload), indent=1))
    except (ModelMissing, ValidationError) as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
