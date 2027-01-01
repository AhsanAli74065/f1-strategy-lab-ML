# F1 Strategy Lab

An **ETL pipeline* for Formula 1 race data from the free [OpenF1](https://openf1.org) API, **four scikit-learn
machine-learning models** trained on that data, and a dashboard on top: Year → Grand Prix → Driver, plus a
Prediction tab, a Strategy lab driven by the tyre-degradation model, and a Model report tab.

| Stage | What happens | Library |
|---|---|---|
| **Extract** | Download sessions, laps, stints, pit stops, weather, positions, car locations, the starting grid and the official results. Throttled, cached, retried. | `requests` |
| **Validate + Transform** | Every record is checked against a schema (bad ones are kept with the reason); laps are cleaned and statistics computed. | `pydantic`, `pandas`, `numpy` |
| **Load** | Validated data goes to SQLite; the website reads JSON files. | `sqlite3`, `json` |
| **Learn** | Feature tables → four separate scikit-learn Pipelines → saved with joblib. | `scikit-learn`, `joblib` |
| **Serve** | The dashboard, a Refresh button and the prediction API. | `http.server` |

*Unofficial project; not affiliated with Formula 1 or the FIA.*

---

## 1. Quick start

Python 3.10+ is needed (Node 18+ only for the optional JavaScript tests).

```bash
pip install -r pipeline/requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env   (holds the OpenF1 address)

# A) sample data AND sample models, no internet (about 20 seconds)
python pipeline/demo.py
python pipeline/server.py         # open http://localhost:8000

# B) real data
python pipeline/run.py --limit 3  # the 3 newest missing races; repeat, or omit --limit for everything
python pipeline/train.py all      # train the four models on the stored data (needs the official results)
python pipeline/server.py
```

A race costs about 8 requests plus ~20 more if it has track-map data (OpenF1 allows roughly 27 a minute), so
the first full load is slow; afterwards everything is cached and incremental.

**Tests (no internet needed)**

```bash
python pipeline/tests/offline_test.py   # ETL, refresh, 401 handling, caching, backfill, server
python pipeline/tests/ml_test.py        # the four models, split/leakage/search/test-once, joblib reload, prediction API
node tests/helpers.test.js              # pure JavaScript helpers
npm install jsdom                       # optional frontend smoke test (needs demo data + server running):
node tests/frontend_smoke.js 8000
```

---

## 2. The four models (each one is a small, separate scikit-learn Pipeline)

| Model | Question | Task | One row is | Split (test set FIRST) | CV search | Metric | Baseline |
|---|---|---|---|---|---|---|---|
| `podium` | Will this driver finish top 3? | binary classification | a driver in a race | `train_test_split(stratify=y, random_state=42)` | `model__C` × `model__class_weight` = 10 candidates × 5 folds = 50 fits | F1 | always "no podium" |
| `stops` | 0-1, 2 or 3+ stops? | multi-class | a finisher in a race | stratified | `model__C` × `model__class_weight` = 8 × 5 = 40 fits | macro F1 | most common class |
| `pit_soon` | Pit within the next 3 laps? | binary, very imbalanced | one lap | whole races kept together (`StratifiedGroupKFold`) | 8 × 5 = 40 fits | average precision | class prior |
| `degradation` | How many seconds slower is a lap at this tyre age? | regression | one clean dry lap | whole races kept together (`GroupShuffleSplit`) | learning rate × iterations × depth = 8 × 5 = 40 fits | MAE | training mean |

Race-level models use only what is known **before the start** (grid slot, driver, team, circuit, season, track
temperature and rain at the start). Using anything from inside the race (pace, stops) would leak the answer.
The official grid and classification come from OpenF1's `starting_grid` and `session_result` endpoints (beta;
check their availability for your seasons). Races stored before these existed are backfilled automatically by
the next refresh with just those two calls.

### What `train.py` does, in order (ml/common.py)

1. Count the target and class balance of the whole dataset (nothing is learned).
2. **Split off the test set first** with `random_state=42`.
3. Name the **baseline** (dummy model scored with cross-validation on training data only).
4. Build one **Pipeline**: `ColumnTransformer` (numbers: median imputer + `StandardScaler`; categories: most-frequent
   imputer + `OneHotEncoder(handle_unknown="ignore")`) → the model.
5. `GridSearchCV` on the training data only; parameter names look like `model__C` (step name, two underscores, parameter).
6. Evaluate the best Pipeline on the test set **once** (a guard raises if it is used twice) and write the confusion matrix or residuals.
7. Save the whole Pipeline with `joblib` to `models/<name>.joblib`, metadata to `models/<name>.meta.json`, and the report to `public/data/ml_<name>.json`.

**Why preprocessing lives inside the Pipeline:** during cross-validation `GridSearchCV` re-fits the *whole* Pipeline on
each training fold, so the imputer medians, scaler mean/spread and encoder categories come from that fold's training rows
only. Fitting a scaler on all training rows first would let each validation fold influence its own scaling: a leak.

**Seeds and versions:** one `RANDOM_STATE = 42` (config.py) feeds the split, the CV folds, the estimators and
`numpy.random.seed`, so a re-run on the same data reproduces the same split, best parameters and test score.
`python pipeline/train.py --freeze` writes `requirements.txt` with the exact installed versions, because a `.joblib`
file is only guaranteed to load with the same scikit-learn.

**Reload and predict one new row live:**

```bash
python pipeline/predict.py podium --example
python pipeline/predict.py podium --json "{\"driver\":\"VER\",\"team\":\"Red Bull Racing\",\"circuit\":\"Suzuka\",\"grid_position\":2,\"year\":2026,\"track_temp\":32,\"rain\":0}"
```

Retraining is **manual** (the Refresh button never retrains): each training run makes its own split and uses its own
test set exactly once.

---

## 3. The dashboard

| Tab | Content |
|---|---|
| **Race / Driver / Track map** | As before: charts with Expand → Chart / Data / Method / Rejected, driver filter, animated track map. |
| **Prediction** | Three forms (podium, stops, pit soon) → `POST /api/predict/<model>` → probabilities. |
| **Strategy lab** | Replaces the old simulator. Choose 1-4 stops with a slider, move each stop lap, pick a compound per stint; the degradation model predicts every lap's time loss (sawtooth chart, predicted race time, stint table). |
| **Model report** | For each model: problem and class balance, split, baseline, Pipeline steps, search grid and total fits, all candidates, test metrics, confusion matrix / residuals, the CV-vs-test gap, saved-model details. Works without the server. |
| **Data quality** | Rejected / excluded / used counts per table and race. |

Predictions need the Python server (`python pipeline/server.py`); on a static host (plain Vercel) the Model report still works, the forms say they need the server.

The prediction API validates every request with pydantic: `200` prediction, `404` model not trained, `422` invalid input
(e.g. grid position 99, stop laps out of order, one compound only, a stint shorter than 3 laps), `503` scikit-learn missing.

---

## 4. The Refresh button, caching and the 401 case

`python pipeline/server.py` serves the dashboard and `POST /api/refresh`, which runs a refresh in the background (one at a
time, with a cooldown, a per-click limit and an optional `REFRESH_KEY` password).

* Session and meeting **lists are never cached**; empty replies are never cached; everything else is cached in `cache/`.
* A race is loaded once it ended + 2 h; races loaded empty are retried, and given up on after 14 days.
* A race that already has its `race_<key>.json` counts as loaded, so a fresh clone downloads only new races.
* OpenF1 may refuse every request (HTTP 401/403) while a session is live. The refresh then stops cleanly, keeps your data and shows the server's message.
* The API address lives in `.env` (`OPENF1_BASE_URL`), not in the code.

---

## 5. Project layout

| File | Job |
|---|---|
| `pipeline/config.py` | All settings: scope, thresholds, ML seed / split / folds. |
| `pipeline/models.py` | pydantic schemas for every OpenF1 table (incl. `starting_grid`, `session_result`). |
| `pipeline/extract.py`, `transform.py`, `load.py`, `run.py` | Extract · validate + clean + chart rows · SQLite + JSON · orchestrator and CLI. |
| `pipeline/features.py` | Database → the driver-race table and the lap table the models learn from. |
| `pipeline/ml/common.py` | The one training routine (split first, baseline, Pipeline, search, test once, save). |
| `pipeline/ml/podium.py`, `stops.py`, `pit_soon.py`, `degradation.py` | One small spec per model. |
| `pipeline/train.py`, `predict.py` | Train the models · reload and predict (CLI and API). |
| `pipeline/server.py` | Dashboard + Refresh + prediction API. |
| `pipeline/fake_api.py`, `demo.py` | Fake OpenF1 for the demo and the tests. |
| `models/` | Saved Pipelines (`.joblib`) and metadata: **commit these**. |
| `public/` | The dashboard (`index.html`, `style.css`, `app.js`, and `data/` written by the pipeline). |

---

## 6. Cleaning rules (transform.py)

Adjusted time = lap time + 0.03 s × lap number (an assumption). A lap is removed by the first rule it fails:
`LAP_NULL_DURATION`, `LAP_PIT_OUT`, `LAP_SLOW` (adjusted time > 1.07 × the driver's median; also catches safety-car laps),
`PIT_TOO_LONG` (≥ 40 s), `LOC_ZERO_POSITION`. For every table: received = rejected (pydantic) + excluded (cleaning) + used.

---

## 7. Hosting and teamwork

* **Locally:** `python pipeline/server.py`: everything works.
* **A host that runs Python with a persistent disk:** build `pip install -r pipeline/requirements.txt`, start `python pipeline/server.py`,
  set `F1_STATE_DIR` to the disk, `OPENF1_BASE_URL` and ideally `REFRESH_KEY`. Check the host's current plans.
* **Static Vercel (read-only):** commit `public/data/` (including `ml_*.json`); keep Vercel's Root Directory at `public`.
  Charts and the Model report work; Refresh and the prediction forms are disabled.
* **Teams:** `data/f1.db` and `cache/` are git-ignored; commit `public/data/` and `models/`. Because the seed is fixed, the same data
  and library versions reproduce the same models. Training needs the database, so one person trains and commits.

## 8. Known limitations

* Podium and stops from pre-race features are mostly team strength and grid slot: expect modest skill. Datasets are small
  (about 20 rows per race), so scores swing between seeds, and the stratified row split puts drivers of one race on both sides (a mild leak the report cannot remove).
* The degradation model mixes tyre wear with fuel burn and track evolution (lap number is a feature, not a physical model) and ignores traffic and safety cars.
* The strategy chart is a what-if, not a forecast. Ages beyond those seen in training are extrapolated and flagged.
* `starting_grid` / `session_result` are OpenF1 beta endpoints: older seasons may be empty, in which case fewer rows are available.
* The frontend smoke test stubs Chart.js and the canvas; the real drawing has not been checked in a real browser.
## Project Update
Repository documentation updated.

