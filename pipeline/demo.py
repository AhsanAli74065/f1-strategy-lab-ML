"""
demo.py - build SAMPLE dashboard data AND sample models with no internet connection.

Run:  python pipeline/demo.py
Then: python pipeline/server.py        ->  open http://localhost:8000

It runs the real pipeline (extract -> validate -> load -> features -> train) against fake_api.py: 17 synthetic
2024 races with 6 drivers (3 of them with a track map). The numbers only LOOK like F1 data; the point is to
preview every tab: charts, Expand windows, track map, Refresh button, Prediction, Strategy lab, Model report.

It overwrites public/data/. It trains the four models into models/ ONLY if no model is there yet, so a model you
trained on real data is never replaced (pass --force to replace it).
"""
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import config
import extract
import fake_api
import run


def main(force=False):
    tmp = Path(tempfile.mkdtemp())
    config.CACHE_DIR, config.DB_PATH = tmp / "cache", tmp / "demo.db"
    config.YEARS, config.INCLUDE_CURRENT_YEAR, config.LOCATION_YEARS = [2024], False, [2024]
    config.ML_MIN_ROWS = 50
    if config.OUT_DIR.exists():
        shutil.rmtree(config.OUT_DIR)
    extract.get = fake_api.get
    build = fake_api._build

    def build_no_track(key):                         # only the 3 default races get (large) location data
        d = build(key)
        if key >= 9100:
            d["location"] = []
        return d
    fake_api._build = build_no_track
    circuits = ["Sakhir", "Jeddah", "Melbourne", "Suzuka"]
    for i in range(14):
        fake_api.RACES[9100 + i] = (200 + i, f"Country {i}", circuits[i % 4],
                                    datetime(2024, 1 + i // 2, 5 + 7 * (i % 2), 14, 0, tzinfo=timezone.utc))
    print(run.refresh())

    if list(config.MODELS_DIR.glob("*.joblib")) and not force:
        print(f"\nModels already exist in {config.MODELS_DIR}: not replaced (use --force). "
              "Note: the dashboard data is now the demo data, the models are yours.")
    else:
        import ml
        from ml.common import train
        for spec in ml.MODELS.values():
            train(spec)
    print(f"\nDemo data written to {config.OUT_DIR}")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
