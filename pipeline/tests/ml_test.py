"""
ml_test.py - end-to-end test of the four scikit-learn models, with NO internet.

Run:  python pipeline/tests/ml_test.py

It loads 17 fake races through the real ETL (fake_api), builds the feature tables, trains all four models
and checks the guarantees the marking rubric asks about:

  A. problem and split   target / task / class balance reported; test set split off first (stratified,
                         fixed random_state; whole races kept together for the lap models); baseline named
  B. preprocessing       the saved object is ONE Pipeline whose first step is a ColumnTransformer
  C. cross-validated     step__param names, folds, scoring, total fits = candidates x folds, best params + score
  D. test evaluation     test set touched exactly once; confusion matrix / residuals; CV-vs-test gap explained
  E. saved model         reloaded with joblib, predicts one new row; wrong input is refused; server endpoints
"""
import json
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config                 # noqa: E402
import extract                # noqa: E402
import fake_api               # noqa: E402
import features               # noqa: E402
import joblib                 # noqa: E402
import ml                     # noqa: E402
import predict                # noqa: E402
import run                    # noqa: E402
import server                 # noqa: E402
from ml.common import train   # noqa: E402
from sklearn.compose import ColumnTransformer   # noqa: E402
from sklearn.pipeline import Pipeline            # noqa: E402

CIRCUITS = ["Sakhir", "Jeddah", "Melbourne", "Suzuka"]


def main():
    tmp = Path(tempfile.mkdtemp())
    config.CACHE_DIR, config.DB_PATH, config.OUT_DIR = tmp / "cache", tmp / "f1.db", tmp / "out"
    config.MODELS_DIR = tmp / "models"
    config.YEARS, config.INCLUDE_CURRENT_YEAR, config.LOCATION_YEARS = [2024], False, []
    config.ML_MIN_ROWS = 50
    fake_api.WITH_LOCATION = False
    extract.get = fake_api.get
    for i in range(14):                                       # 3 default races + 14 more = 17 races
        fake_api.RACES[9100 + i] = (200 + i, f"Country {i}", CIRCUITS[i % 4],
                                    datetime(2024, 1 + i // 2 if i < 22 else 12, 5 + 7 * (i % 2), 14, 0, tzinfo=timezone.utc))
    quiet = lambda *a, **k: None                              # noqa: E731
    res = run.refresh(progress=quiet)
    assert len(res["new"]) == 17 and not res["errors"], res
    print("ok 0  17 fake races loaded through the ETL (incl. starting grid and official results)")

    # ---------------------------------------------------------------- features
    races = features.driver_race_table()
    assert len(races) >= 100 and races.podium.isin([0, 1]).all()
    assert races.stops_class.dropna().isin(["0-1", "2", "3+"]).all()
    assert races[races.position.isna()].podium.eq(0).all(), "a disqualified driver (no position) is not a podium"
    for spec in ml.MODELS.values():                           # leakage rule: the target is never a feature
        assert spec.target not in spec.num + spec.cat, spec.name
    assert not {"position", "podium", "stops_class"} & set(ml.MODELS["podium"].num + ml.MODELS["podium"].cat)
    assert not {"position", "podium", "stops_class"} & set(ml.MODELS["stops"].num + ml.MODELS["stops"].cat)
    print("ok 1  feature tables built; no target or in-race result is used as a race-level feature")

    # ------------------------------------------------------------------ train
    reports = {name: train(spec, progress=quiet) for name, spec in ml.MODELS.items()}
    print("ok 2  all four models trained")

    for name, r in reports.items():
        spec = ml.MODELS[name]
        # A. problem and split
        assert r["task"] in ("classification", "regression") and r["target"] == spec.target
        sp = r["split"]
        assert sp["train_rows"] + sp["test_rows"] == r["data"]["rows"]
        assert sp["random_state"] == config.RANDOM_STATE and abs(sp["test_rows"] / r["data"]["rows"] - config.TEST_SIZE) < 0.12
        if spec.split == "stratified":
            assert sp["stratify"] is True
            tr, te = sp["train_balance"]["shares"], sp["test_balance"]["shares"]
            assert all(abs(a - b) < 0.1 for a, b in zip(tr, te)), (name, tr, te)
        else:
            assert sp["grouped_by"] and sp["train_races"] + sp["test_races"] == r["data"]["races"], "a race is on both sides"
        if spec.task == "classification":
            assert r["data"]["balance"]["counts"] and abs(sum(r["data"]["balance"]["shares"]) - 1) < 1e-3
        assert r["baseline"]["strategy"] and r["baseline"]["cv_score"] is not None
        # B. preprocessing
        steps = r["pipeline"]["steps"]
        assert steps[0]["type"] == "ColumnTransformer" and {b["name"] for b in steps[0]["branches"]} == {"num", "cat"}
        assert "leak" in r["pipeline"]["leakage_note"].lower() or "never" in r["pipeline"]["leakage_note"].lower()
        # C. search
        se = r["search"]
        n = 1
        for values in spec.grid.values():
            n *= len(values)
        assert se["n_candidates"] == n == len(list(product(*spec.grid.values())))
        assert se["total_fits"] == se["n_candidates"] * se["folds"] == n * config.CV_FOLDS
        assert all("__" in key for key in se["param_grid"]), "parameters must be step__param names"
        assert set(se["best_params"]) == set(spec.grid) and se["best_cv_score"] is not None and se["scoring"] == spec.scoring
        # D. test evaluation
        te = r["test"]
        assert te["touched"] == 1 and te["first_touched_at"]
        assert te["gap"]["reading"] and abs(te["gap"]["difference"] - (te["score"] - te["gap"]["cv"])) < 1e-9
        if spec.task == "classification":
            cm = te["confusion"]["matrix"]
            assert sum(map(sum, cm)) == sp["test_rows"] and len(cm) == len(te["confusion"]["labels"])
            assert te["baseline_metrics"]["accuracy"] is not None
        else:
            assert sum(te["residuals"]["hist_counts"]) == sp["test_rows"]
            assert te["metrics"]["mae"] < te["baseline_metrics"]["mae"], "the model must beat the mean baseline"
    print("ok 3  rubric A-D: split first (stratified / by race), baseline, ColumnTransformer, search maths, test used once")

    # ----------------------------------------------------- the test set is single-use
    import ml.common as common
    spec = ml.MODELS["podium"]
    again = train(spec, progress=quiet)                       # same seed + same data -> the same split and results
    assert again["split"]["test_rows"] == reports["podium"]["split"]["test_rows"]
    assert again["search"]["best_params"] == reports["podium"]["search"]["best_params"]
    assert abs(again["test"]["score"] - reports["podium"]["test"]["score"]) < 1e-9
    print("ok 4  reproducible: same seed and data give the same split, best parameters and test score")

    # ----------------------------------------------------------- E. saved model
    for name in ml.MODELS:
        pipe = joblib.load(config.MODELS_DIR / f"{name}.joblib")
        assert isinstance(pipe, Pipeline) and isinstance(pipe.steps[0][1], ColumnTransformer) and pipe.steps[0][0] == "prep"
    out = predict.predict("podium", ml.MODELS["podium"].example)
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-3 and out["prediction"] in ("podium", "no podium")
    assert predict.predict("stops", ml.MODELS["stops"].example)["prediction"] in ("0-1", "2", "3+")
    assert 0 <= sum(predict.predict("pit_soon", ml.MODELS["pit_soon"].example)["probabilities"].values()) <= 1.001
    one = predict.predict("degradation", ml.MODELS["degradation"].example)
    assert isinstance(one["prediction"], float)
    plan = {"circuit": "Suzuka", "year": 2024, "track_temp": 32, "laps": 50, "pit_loss": 22, "stops": [17, 34],
            "compounds": ["MEDIUM", "HARD", "SOFT"]}
    p = predict.predict("degradation", plan)
    assert len(p["laps"]) == 50 and sum(1 for r in p["laps"] if r["stop"]) == 2 and len(p["stints"]) == 3
    assert abs(p["total_time"] - sum(r["lap_time"] for r in p["laps"])) < 0.05
    assert p["laps"][17]["tyre_age"] == 1 and p["laps"][16]["tyre_age"] == 17     # fresh tyres after the stop at lap 17
    print("ok 5  rubric E: Pipelines reload with joblib and predict one new row (and a whole race plan)")

    # ---------------------------------------------------------- bad input is refused
    bad = [("podium", {**ml.MODELS["podium"].example, "grid_position": 99}),
           ("pit_soon", {**ml.MODELS["pit_soon"].example, "compound": "BUTTER"}),
           ("degradation", {**plan, "stops": [30, 20]}),
           ("degradation", {**plan, "compounds": ["SOFT", "SOFT", "SOFT"]}),
           ("degradation", {**plan, "stops": [2, 34]})]
    for name, payload in bad:
        try:
            predict.predict(name, payload)
            raise AssertionError(f"{name} accepted {payload}")
        except predict.ValidationError:
            pass
    print("ok 6  pydantic refuses impossible inputs (grid 99, unknown tyre, stops out of order, one compound, 2-lap stint)")

    # ---------------------------------------------------------------- server
    srv = server.make_server(0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(path, payload=None):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST" if payload is not None else "GET",
                                     data=None if payload is None else json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    code, body = call("/api/ml/status")
    assert code == 200 and all(body["models"][n] for n in ml.MODELS)
    assert call("/api/predict/podium", ml.MODELS["podium"].example)[0] == 200
    code, body = call("/api/predict/degradation", plan)
    assert code == 200 and len(body["laps"]) == 50
    code, body = call("/api/predict/podium", {**ml.MODELS["podium"].example, "grid_position": 99})
    assert code == 422 and body["details"][0]["field"] == "grid_position"
    assert call("/api/predict/degradation", {**plan, "stops": [30, 20]})[0] == 422
    assert call("/api/predict/nothing", {})[0] == 404
    config.MODELS_DIR = tmp / "empty"
    assert call("/api/predict/podium", ml.MODELS["podium"].example)[0] == 404      # model file missing
    srv.shutdown()
    print("ok 7  server: /api/ml/status, /api/predict/<model> 200 / 422 / 404")
    print("\nALL ML TESTS PASSED")


if __name__ == "__main__":
    main()
