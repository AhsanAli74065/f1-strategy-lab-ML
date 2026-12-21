"""
features.py - turns the SQLite database into the tables the four models learn from.

This is the bridge between the ETL pipeline and the machine-learning pipeline. It reuses the same
pandas cleaning rules as the dashboard (transform.flag_laps, attach_stints, ...) so the models and the
charts always agree about what a "clean lap" is.

Two kinds of table
------------------
driver_race_table()    ONE ROW = ONE DRIVER IN ONE RACE   (podium model, stops model)
lap_table()            ONE ROW = ONE LAP OF ONE DRIVER    (pit-soon model, degradation model)

LEAKAGE RULE: a feature must be known BEFORE the thing being predicted happens.
 * race-level models use only what is known before the lights go out: grid slot, driver, team,
   circuit, year, track temperature and rain at the start. Nothing from inside the race.
 * lap-level models use only what is known at the end of that lap (tyre age, lap number, position...).
"""
import numpy as np
import pandas as pd

import config
import load
import transform

DRY = ("SOFT", "MEDIUM", "HARD")
RACE_COLS = ["session_key", "date", "year", "circuit", "driver", "team", "grid_position", "track_temp", "rain",
             "position", "podium", "stops_class"]


def _flag(v):
    """SQLite gives 0/1/NaN for booleans: NaN must mean False (bool(nan) would be True)."""
    return bool(v) if pd.notna(v) else False


def _sessions():
    """Stored sessions that really have race data."""
    done = load.complete_sessions()
    return [s for s in load.all_sessions().to_dict("records") if int(s["session_key"]) in done]


def _stops_class(stops):
    """Stops -> the three classes of the stops model."""
    return "0-1" if stops <= 1 else ("2" if stops == 2 else "3+")


def _start_weather(wx, date_start):
    """Track temperature and rain flag of the weather sample nearest to the session start."""
    if wx.empty:
        return np.nan, 0
    t = transform.dt(wx.date)
    target = transform.dt(pd.Series([date_start])).iloc[0]
    i = (t - target).abs().idxmin()
    return float(wx.track_temperature[i]), int((wx.rainfall.fillna(0) > 0)[i])


# ===================================================== one row per driver per race
def driver_race_table():
    """
    Columns: identifiers + grid_position, track_temp, rain (features) + position (official finish),
    podium (target of the podium model) and stops_class (target of the stops model, finishers only).
    Drivers who did not start are left out. A disqualified driver has no position: podium = 0.
    """
    rows = []
    for s in _sessions():
        k = int(s["session_key"])
        T = load.read_session(k, ["drivers", "stints", "weather", "starting_grid", "session_result"])
        if T["session_result"].empty:
            continue                                            # no official result stored for this race
        drv = T["drivers"].drop_duplicates("driver_number").set_index("driver_number")
        grid = T["starting_grid"].drop_duplicates("driver_number").set_index("driver_number").position
        stops = (T["stints"].groupby("driver_number").stint_number.nunique() - 1).clip(lower=0)
        temp, rain = _start_weather(T["weather"], s["date_start"])
        for r in T["session_result"].drop_duplicates("driver_number").itertuples():
            n = int(r.driver_number)
            if _flag(r.dns):
                continue
            finished = pd.notna(r.position) and not _flag(r.dnf) and not _flag(r.dsq)
            st = stops.get(n, np.nan)
            rows.append({
                "session_key": k, "date": s["date_start"], "year": int(s["year"]), "circuit": s["circuit"],
                "driver": drv.name_acronym.get(n, str(n)) if n in drv.index else str(n),
                "team": drv.team_name.get(n, "Unknown") if n in drv.index else "Unknown",
                "grid_position": grid.get(n, np.nan), "track_temp": temp, "rain": rain,
                "position": r.position, "podium": int(pd.notna(r.position) and r.position <= 3),
                "stops_class": _stops_class(st) if finished and pd.notna(st) else None})
    df = pd.DataFrame(rows, columns=RACE_COLS)
    return df.sort_values(["date", "driver"]).reset_index(drop=True) if len(df) else df


# ============================================================ one row per lap
def _attach_weather(L, wx):
    """Track temperature and rain flag nearest to each lap's start."""
    L["track_temp"], L["rain"] = np.nan, 0
    if wx.empty or L.t0.isna().all():
        return L
    W = wx.assign(wt=transform.dt(wx.date)).dropna(subset=["wt"]).sort_values("wt")[["wt", "track_temperature", "rainfall"]]
    left = L.dropna(subset=["t0"]).sort_values("t0")[["driver_number", "lap_number", "t0"]]
    m = pd.merge_asof(left, W, left_on="t0", right_on="wt", direction="nearest")
    L = L.drop(columns=["track_temp", "rain"]).merge(
        m[["driver_number", "lap_number", "track_temperature", "rainfall"]], on=["driver_number", "lap_number"], how="left")
    L = L.rename(columns={"track_temperature": "track_temp", "rainfall": "rain"})
    L["rain"] = L["rain"].fillna(0)
    return L


def _lap_frame(s, T):
    """All laps of one race with the clean-lap flag, tyre info, position, weather and the pace delta."""
    k = int(s["session_key"])
    L = T["laps"].copy()
    L["t0"] = transform.dt(L.date_start)
    L["adj"] = L.lap_duration + config.FUEL_CORR_S_PER_LAP * L.lap_number
    L, _ = transform.flag_laps(L, k)                           # the same cleaning rules as the dashboard
    L = transform.attach_stints(L, T["stints"])
    L = transform.attach_position(L, T["position"])
    L = _attach_weather(L, T["weather"])
    clean = L.status == "clean"
    med = L[clean].groupby("driver_number").lap_duration.transform("median")
    L["lap_delta"] = (L.lap_duration - med).where(clean)      # seconds vs the driver's own median clean lap
    drv = T["drivers"].drop_duplicates("driver_number").set_index("driver_number").name_acronym
    L["driver"] = L.driver_number.map(lambda n: drv.get(n, str(n)))
    L["session_key"], L["year"], L["circuit"] = k, int(s["year"]), s["circuit"]
    return L


def _tables(names):
    for s in _sessions():
        T = load.read_session(int(s["session_key"]), names)
        if not T["laps"].empty:
            yield s, T


def degradation_table():
    """
    One row per DRY, CLEAN lap. Target lap_delta = seconds slower than that driver's median clean lap.
    Wet compounds and rainy laps are left out: wet-weather wear is a different problem.
    """
    out = []
    for s, T in _tables(["laps", "stints", "weather", "position", "drivers"]):
        L = _lap_frame(s, T)
        d = L[(L.status == "clean") & L.compound.isin(DRY) & L.age.notna() & L.lap_delta.notna() & (L.rain == 0)
              & L.track_temp.notna() & (L.age >= 1) & (L.age <= config.ML_MAX_STINT)]
        out.append(d.rename(columns={"age": "tyre_age"})[
            ["session_key", "year", "circuit", "driver", "compound", "tyre_age", "lap_number", "track_temp",
             "lap_delta", "lap_duration"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def pit_soon_table():
    """
    One row per lap. Target pit_soon = 1 when the driver makes a pit stop within the next
    config.PIT_SOON_HORIZON laps (laps L+1 ... L+N). Features are known at the end of lap L.
    """
    out = []
    for s, T in _tables(["laps", "stints", "pit", "weather", "position", "drivers"]):
        L = _lap_frame(s, T)
        stops = T["pit"][T["pit"].pit_duration < config.PIT_MAX_S]
        by_driver = {int(n): set(g.lap_number.astype(int)) for n, g in stops.groupby("driver_number")}
        total = int(L.lap_number.max())
        horizon = range(1, config.PIT_SOON_HORIZON + 1)
        L["pit_soon"] = [int(any((int(lap) + h) in by_driver.get(int(n), ()) for h in horizon))
                         for n, lap in zip(L.driver_number, L.lap_number)]
        L["laps_remaining"] = total - L.lap_number
        out.append(L.rename(columns={"age": "tyre_age"})[
            ["session_key", "year", "circuit", "driver", "lap_number", "laps_remaining", "tyre_age", "stint_number",
             "compound", "position", "track_temp", "rain", "lap_delta", "pit_soon"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
