"""
train.py - train the four scikit-learn models.

    python pipeline/train.py all                 train every model (one after the other)
    python pipeline/train.py podium              or just one: podium | stops | pit_soon | degradation
    python pipeline/train.py --freeze            write pipeline/requirements.txt with the EXACT versions installed now

What a run does is explained step by step in ml/common.py. Each model writes
    models/<name>.joblib       the whole fitted Pipeline (preprocessing + model)
    models/<name>.meta.json    features, classes, dropdown options, versions, seed
    public/data/ml_<name>.json the report the website's "Model report" tab shows
Training is manual on purpose: refreshing data does NOT retrain, because every training run makes its own
train/test split and uses its own test set exactly once.
"""
import argparse
import sys
from importlib import metadata

import config
import ml
from ml.common import NotEnoughData, train


def freeze():
    """requirements.txt with exact versions: a saved .joblib file is only guaranteed to load with the same scikit-learn."""
    pins = [f"{pkg}=={metadata.version(pkg)}" for pkg in ("requests", "pandas", "numpy", "pydantic", "scikit-learn", "joblib")]
    path = config.ROOT / "pipeline" / "requirements.txt"
    path.write_text("\n".join(pins) + "\n")
    print(f"wrote {path}:\n" + "\n".join(pins))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", choices=[*ml.MODELS, "all"], help="which model to train")
    ap.add_argument("--freeze", action="store_true", help="pin the installed library versions in requirements.txt")
    a = ap.parse_args(argv)
    if a.freeze:
        return freeze()
    if not a.model:
        ap.print_help()
        return 1
    failed = 0
    for name in (ml.MODELS if a.model == "all" else [a.model]):
        try:
            train(ml.MODELS[name])
        except NotEnoughData as exc:
            failed += 1
            print(f"[{name}] skipped: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
