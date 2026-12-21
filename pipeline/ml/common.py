"""
ml/common.py - the ONE training routine that all four models run through.

The order of steps is fixed on purpose (this is what the report and the viva walk through):

  1. Look at the target and the class balance of the whole dataset (counting only; nothing is learned).
  2. SPLIT OFF THE TEST SET FIRST, with a fixed random_state (and stratify for classification).
  3. Name the baseline: a model that ignores the features, scored with cross-validation on TRAINING data only.
  4. Build ONE sklearn Pipeline: ColumnTransformer (impute, scale, one-hot) + the model.
  5. Cross-validated grid search on the TRAINING data only (parameter names look like model__C).
  6. Evaluate the best Pipeline on the test set ONCE (the test set is touched exactly one time).
  7. Save the whole Pipeline with joblib, plus a metadata file and a JSON report for the website.

Each model file (podium.py, stops.py, pit_soon.py, degradation.py) only supplies a small Spec.
"""
import json
import platform
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, median_absolute_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit, StratifiedGroupKFold,
                                     StratifiedKFold, cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

REPORT_VERSION = 1


class NotEnoughData(Exception):
    """Raised instead of training a model on too little data."""


@dataclass
class Spec:
    name: str                  # file names and API names: podium, stops, pit_soon, degradation
    title: str
    question: str              # the question the model answers, in plain words
    task: str                  # "classification" or "regression"
    dataset: object            # () -> DataFrame (features.py)
    target: str                # name of the target column
    num: list                  # numeric feature columns
    cat: list                  # categorical feature columns
    estimator: object          # () -> a fresh scikit-learn estimator
    grid: dict                 # the search space, keys are step__param names such as model__C
    scoring: str               # the metric the search maximises
    split: str                 # "stratified" | "stratified_group" | "group"
    labels: dict = None        # class value -> display text
    prepare: object = None     # optional (df) -> df, e.g. keep only finishers
    example: dict = None       # one new row for the live-prediction demo
    options: object = None     # (df) -> dropdown options saved for the website
    extra_meta: object = None  # (df) -> extra facts the predictor needs


# ================================================================ building blocks
def make_preprocessor(num, cat):
    """
    The ColumnTransformer. It becomes the first step of the Pipeline, which is what prevents leakage:
    the imputers, the scaler and the encoder are re-fitted on each training fold only.
    """
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", numeric, num), ("cat", categorical, cat)], sparse_threshold=0.0)


def make_split(spec, X, y, groups):
    """Row positions of the TRAIN and TEST sets. The test set is split off before anything else."""
    idx, rs = np.arange(len(X)), config.RANDOM_STATE
    if spec.split == "stratified":                    # rows are independent: shuffle, keep class shares equal
        return train_test_split(idx, test_size=config.TEST_SIZE, random_state=rs, stratify=y)
    if spec.split == "stratified_group":              # whole races stay together AND class shares stay similar
        n = round(1 / config.TEST_SIZE)
        return next(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=rs).split(X, y, groups))
    return next(GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=rs).split(X, y, groups))


def make_cv(spec):
    """The cross-validation splitter used INSIDE the search (training data only)."""
    n, rs = config.CV_FOLDS, config.RANDOM_STATE
    return {"stratified": StratifiedKFold(n, shuffle=True, random_state=rs),
            "stratified_group": StratifiedGroupKFold(n, shuffle=True, random_state=rs),
            "group": GroupKFold(n)}[spec.split]


def _py(o):
    """Make numpy/pandas values JSON-safe."""
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return _py(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return o


def balance(y, labels=None):
    """Class counts and shares."""
    vc = y.value_counts().sort_index()
    name = lambda c: (labels or {}).get(c, str(c))                       # noqa: E731
    return {"classes": [name(c) for c in vc.index], "counts": [int(n) for n in vc.values],
            "shares": [round(float(n) / len(y), 4) for n in vc.values]}


def race_options(df):
    """Dropdown values for the website forms (driver, team, circuit, year...)."""
    latest = df.sort_values("date").groupby("driver").team.last() if "date" in df else None
    return {"driver": sorted(df.driver.dropna().unique().tolist()), "team": sorted(df.team.dropna().unique().tolist()),
            "circuit": sorted(df.circuit.dropna().unique().tolist()), "years": sorted(int(y) for y in df.year.unique()),
            "driver_team": latest.to_dict() if latest is not None else {},
            "track_temp": round(float(df.track_temp.median()), 1) if df.track_temp.notna().any() else 30.0}


# ================================================================== evaluation
def classification_metrics(est, X, y, classes, macro=False):
    """Metrics of a fitted classifier (the same function scores the model and the baseline)."""
    pred = est.predict(X)
    out = {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if len(classes) == 2 and not macro:          # binary: the positive class is the second one
            pos = classes[1]
            out.update(precision=precision_score(y, pred, pos_label=pos, zero_division=0),
                       recall=recall_score(y, pred, pos_label=pos, zero_division=0),
                       f1=f1_score(y, pred, pos_label=pos, zero_division=0))
            try:
                p = est.predict_proba(X)[:, 1]
                out.update(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p, pos_label=pos))
            except Exception:
                pass
        else:
            out.update(precision_macro=precision_score(y, pred, average="macro", zero_division=0),
                       recall_macro=recall_score(y, pred, average="macro", zero_division=0),
                       f1_macro=f1_score(y, pred, average="macro", zero_division=0))
            try:
                out["roc_auc_ovr"] = roc_auc_score(y, est.predict_proba(X), multi_class="ovr", labels=classes)
            except Exception:
                pass
    return _py(out)


def regression_metrics(est, X, y):
    pred = est.predict(X)
    return _py({"mae": mean_absolute_error(y, pred), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
                "median_ae": median_absolute_error(y, pred), "r2": r2_score(y, pred)})


def explain_gap(cv_mean, cv_std, test, higher_is_better, metric):
    """A short, number-based reading of the CV-versus-test gap."""
    diff = test - cv_mean
    worse = (diff < 0) if higher_is_better else (diff > 0)
    size = abs(diff)
    if size <= max(cv_std, 1e-9):
        return (f"The test {metric} ({test:.3f}) is within one standard deviation ({cv_std:.3f}) of the cross-validated "
                f"score ({cv_mean:.3f}): the model behaves on unseen data about as it did in validation.")
    if worse:
        return (f"The test {metric} ({test:.3f}) is worse than the cross-validated score ({cv_mean:.3f}) by more than its "
                f"fold-to-fold spread ({cv_std:.3f}). Likely causes: the search picked settings that suited the validation folds "
                "by luck (selection optimism), or the small test set is a harder draw.")
    return (f"The test {metric} ({test:.3f}) is better than the cross-validated score ({cv_mean:.3f}) by more than its "
            f"fold-to-fold spread ({cv_std:.3f}). Likely cause: the test set is small, so it is a noisy, easier draw; "
            "cross-validation trained on less data per fold than the final model.")


def top_features(pipe, limit=12):
    """Largest coefficients of a linear model (names come from the ColumnTransformer)."""
    model = pipe.named_steps["model"]
    if not hasattr(model, "coef_"):
        return []
    names = pipe.named_steps["prep"].get_feature_names_out()
    coef = np.abs(model.coef_).mean(axis=0) if model.coef_.shape[0] > 1 else model.coef_[0]
    order = np.argsort(-np.abs(coef))[:limit]
    return [{"feature": str(names[i]), "weight": round(float(coef[i]), 4)} for i in order]


def baseline_estimator(spec):
    return DummyClassifier(strategy="prior") if spec.task == "classification" else DummyRegressor(strategy="mean")


# ===================================================================== training
def train(spec, progress=print):
    """Run the whole routine for one model. Returns the report dict (also written to disk)."""
    classification = spec.task == "classification"
    higher_is_better = not spec.scoring.startswith("neg_")
    df = spec.dataset()
    if spec.prepare is not None and df is not None and len(df):
        df = spec.prepare(df)
    if df is None or len(df) < config.ML_MIN_ROWS:
        raise NotEnoughData(f"{spec.name}: {0 if df is None else len(df)} rows, need at least {config.ML_MIN_ROWS}. "
                            "Load more races (run.py / the Refresh button) and try again.")
    df = df.reset_index(drop=True)
    for c in spec.cat:                                         # one missing-value marker for the imputer
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    X, y = df[spec.num + spec.cat], df[spec.target]
    groups = df["session_key"] if spec.split != "stratified" else None
    if classification and y.value_counts().min() < config.CV_FOLDS + 2:
        raise NotEnoughData(f"{spec.name}: the smallest class has only {int(y.value_counts().min())} rows; "
                            f"cross-validation with {config.CV_FOLDS} folds needs more.")
    np.random.seed(config.RANDOM_STATE)
    progress(f"[{spec.name}] {len(df)} rows, {df.session_key.nunique()} races. Target: {spec.target} ({spec.task})")

    # ---- 1. target and class balance of the whole dataset -------------------------------
    full_balance = balance(y, spec.labels) if classification else None

    # ---- 2. SPLIT FIRST ------------------------------------------------------------------
    tr, te = make_split(spec, X, y, groups)
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    g_tr = groups.iloc[tr] if groups is not None else None
    if groups is not None:
        assert not set(groups.iloc[tr]) & set(groups.iloc[te]), "a race is on both sides of the split"
    split_info = {
        "method": {"stratified": "train_test_split(stratify=y)", "stratified_group": "StratifiedGroupKFold, first fold = test",
                   "group": "GroupShuffleSplit (whole races)"}[spec.split],
        "test_size": config.TEST_SIZE, "random_state": config.RANDOM_STATE, "stratify": spec.split != "group" and classification,
        "grouped_by": "session_key (race)" if groups is not None else None,
        "train_rows": len(tr), "test_rows": len(te), "train_races": int(df.session_key.iloc[tr].nunique()),
        "test_races": int(df.session_key.iloc[te].nunique()),
        "train_balance": balance(y_tr, spec.labels) if classification else None,
        "test_balance": balance(y_te, spec.labels) if classification else None}

    # ---- 3. baseline (training data only) -------------------------------------------------
    cv = make_cv(spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base_scores = cross_val_score(baseline_estimator(spec), np.zeros((len(y_tr), 1)), y_tr, cv=cv,
                                      scoring=spec.scoring, groups=g_tr)
    sign = 1 if higher_is_better else -1
    base_cv = float(sign * base_scores.mean())
    progress(f"[{spec.name}] baseline CV {spec.scoring}: {base_cv:.3f}")

    # ---- 4 and 5. the Pipeline and the cross-validated search (training data only) ------------
    pipe = Pipeline([("prep", make_preprocessor(spec.num, spec.cat)), ("model", spec.estimator())])
    search = GridSearchCV(pipe, spec.grid, cv=cv, scoring=spec.scoring, refit=True, n_jobs=config.ML_N_JOBS,
                          error_score="raise")
    search.fit(X_tr, y_tr, groups=g_tr)
    n_cand, folds = len(search.cv_results_["params"]), cv.get_n_splits(X_tr, y_tr, g_tr)
    best = search.best_estimator_
    cv_mean = float(sign * search.cv_results_["mean_test_score"][search.best_index_])
    cv_std = float(search.cv_results_["std_test_score"][search.best_index_])
    results = [{"params": p, "mean": float(sign * m), "std": float(s), "rank": int(r)}
               for p, m, s, r in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"],
                                     search.cv_results_["std_test_score"], search.cv_results_["rank_test_score"])]
    progress(f"[{spec.name}] best {search.best_params_}  CV {spec.scoring}: {cv_mean:.3f} +/- {cv_std:.3f}  "
             f"({n_cand} candidates x {folds} folds = {n_cand * folds} fits)")

    # ---- 6. the test set, touched ONCE ----------------------------------------------------------
    touched = {"count": 0, "first_at": None}

    def evaluate_test_once():
        touched["count"] += 1
        if touched["count"] > 1:
            raise RuntimeError("the test set may only be used once")
        touched["first_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        base = baseline_estimator(spec).fit(np.zeros((len(y_tr), 1)), y_tr)
        X0 = np.zeros((len(y_te), 1))
        if classification:
            classes = list(best.named_steps["model"].classes_)
            pred = best.predict(X_te)
            name = lambda c: (spec.labels or {}).get(c, str(c))                  # noqa: E731
            rep = classification_report(y_te, pred, labels=classes, target_names=[name(c) for c in classes],
                                        output_dict=True, zero_division=0)
            macro = spec.scoring.endswith("_macro")
            return {"metrics": classification_metrics(best, X_te, y_te, classes, macro),
                    "baseline_metrics": classification_metrics(base, X0, y_te, classes, macro),
                    "confusion": {"labels": [name(c) for c in classes],
                                  "matrix": confusion_matrix(y_te, pred, labels=classes).tolist()},
                    "report": rep}
        pred = best.predict(X_te)
        res = (y_te.values - pred)
        counts, edges = np.histogram(res, bins=24)
        rng = np.random.default_rng(config.RANDOM_STATE)
        pick = rng.choice(len(y_te), size=min(400, len(y_te)), replace=False)
        return {"metrics": regression_metrics(best, X_te, y_te), "baseline_metrics": regression_metrics(base, X0, y_te),
                "residuals": {"mean": float(res.mean()), "std": float(res.std()),
                              "p05": float(np.percentile(res, 5)), "p95": float(np.percentile(res, 95)),
                              "hist_counts": counts.tolist(), "hist_edges": edges.tolist()},
                "scatter": {"actual": y_te.values[pick].tolist(), "predicted": pred[pick].tolist()}}

    test = evaluate_test_once()
    key = {"f1": "f1", "f1_macro": "f1_macro", "average_precision": "average_precision",
           "neg_mean_absolute_error": "mae"}.get(spec.scoring)
    test_score = test["metrics"].get(key)
    base_test = test["baseline_metrics"].get(key)
    progress(f"[{spec.name}] TEST {key}: {test_score:.3f}  (baseline {base_test:.3f}, CV {cv_mean:.3f})")

    # ---- 7. save: the whole Pipeline, its metadata, and the report for the website ----------------
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path, meta_path = config.MODELS_DIR / f"{spec.name}.joblib", config.MODELS_DIR / f"{spec.name}.meta.json"
    joblib.dump(best, model_path)
    versions = {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                "numpy": np.__version__}
    options = spec.options(df) if spec.options else {}
    meta = {"name": spec.name, "task": spec.task, "target": spec.target, "features": {"num": spec.num, "cat": spec.cat},
            "classes": [str(c) for c in best.named_steps["model"].classes_] if classification else None,
            "labels": {str(k): v for k, v in (spec.labels or {}).items()}, "options": options,
            "example": spec.example, "versions": versions, "random_state": config.RANDOM_STATE,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rows": len(df),
            "extra": spec.extra_meta(df) if spec.extra_meta else {}}
    meta_path.write_text(json.dumps(_py(meta), indent=1))

    report = {
        "report_version": REPORT_VERSION, "name": spec.name, "title": spec.title, "question": spec.question,
        "task": spec.task, "target": spec.target, "trained_at": meta["trained_at"], "versions": versions,
        "seeds": {"random_state": config.RANDOM_STATE, "used_in": ["the train/test split", "the cross-validation folds",
                                                                  "the estimator", "numpy.random.seed"]},
        "data": {"rows": len(df), "races": int(df.session_key.nunique()), "years": sorted(int(v) for v in df.year.unique()),
                 "balance": full_balance, "target_summary": None if classification else {
                     "mean": float(y.mean()), "std": float(y.std()), "min": float(y.min()), "max": float(y.max())},
                 "features": {"num": spec.num, "cat": spec.cat}},
        "split": split_info,
        "baseline": {"strategy": "DummyClassifier(strategy='prior'): always the most common class" if classification
                     else "DummyRegressor(strategy='mean'): always the training average",
                     "metric": spec.scoring, "cv_score": base_cv, "test_score": base_test,
                     "test_metrics": test["baseline_metrics"]},
        "pipeline": {"steps": [
            {"name": "prep", "type": "ColumnTransformer", "branches": [
                {"name": "num", "columns": spec.num, "steps": ["SimpleImputer(strategy='median')", "StandardScaler()"]},
                {"name": "cat", "columns": spec.cat, "steps": ["SimpleImputer(strategy='most_frequent')",
                                                               "OneHotEncoder(handle_unknown='ignore')"]}]},
            {"name": "model", "type": repr(spec.estimator())}],
            "leakage_note": "All preprocessing is a step INSIDE the Pipeline. GridSearchCV re-fits the whole Pipeline on "
                            "each training fold, so the imputer medians, the scaler mean and spread and the encoder "
                            "categories are learned from that fold's training rows only, never from its validation rows "
                            "or from the test set."},
        "search": {"type": "GridSearchCV", "param_grid": spec.grid, "n_candidates": n_cand, "cv": repr(cv), "folds": folds,
                   "scoring": spec.scoring, "higher_is_better": higher_is_better, "total_fits": n_cand * folds,
                   "refit_fits": 1, "best_params": search.best_params_, "best_cv_score": cv_mean, "best_cv_std": cv_std,
                   "results": sorted(results, key=lambda r: r["rank"])},
        "test": {"touched": touched["count"], "first_touched_at": touched["first_at"], "metric": key,
                 "score": test_score, **{k: v for k, v in test.items()},
                 "gap": {"cv": cv_mean, "test": test_score, "difference": test_score - cv_mean,
                         "reading": explain_gap(cv_mean, cv_std, test_score, higher_is_better, key)}},
        "top_features": top_features(best),
        "saved": {"model_file": f"models/{spec.name}.joblib", "meta_file": f"models/{spec.name}.meta.json",
                  "reload": f"python pipeline/predict.py {spec.name} --example"},
        "options": options, "example": spec.example, "extra": meta["extra"]}
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (config.OUT_DIR / f"ml_{spec.name}.json").write_text(json.dumps(_py(report), separators=(",", ":")))
    return report
