"""Round 5: leak checks on the real data.

1. **Report cut-off.** Every report a star row reads was published at
   least an hour before that game's tip; the "day before" report on an
   earlier day.
2. **Walk-forward order.** Every weekly fit's newest training row is from
   an earlier week than the week it predicts, and flipping the labels of
   a week and everything after it changes no chance up to that week.
3. **Hide one game.** With a game's result and box score removed, the raw
   files are rebuilt from scratch. That game's star rows, every input on
   them, the swing estimates, the chances from models refitted for its
   week and the game-model features built from them must not change.
4. **Hide everything from a date on.** Stronger: with every game on or
   after a date hidden, every star row dated up to and including that
   date must be unchanged (inputs and swing). This catches a feature that
   reads a LATER game, which hiding one game cannot.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import star_data as SD
from . import star_inputs as SI
from . import star_play as SP
from . import star_swing as SW

HIDE_GAMES = 6
CUT_DATES = ("2026-01-15", "2026-11-20")
KEY = ["game_id", "team", "athlete_id"]
SWING_COLS = ["rating_swing", "raw", "n_swing", "prior", "swing", "sat_before", "played_before"]


def hide_from(raw: dict, date: pd.Timestamp) -> dict:
    """The raw files as if no game on or after `date` (US eastern) had been played."""
    out = dict(raw)
    s = raw["schedule"].copy()
    day = pd.to_datetime(s["game_date_time"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    gone = set(s.loc[day >= date, "game_id"].astype("int64"))
    s.loc[day >= date, "status_type_completed"] = False
    out["schedule"] = s
    out["box"] = raw["box"][~raw["box"]["game_id"].astype("int64").isin(gone)]
    return out


def rebuild(raw: dict, tuned: dict, rule: str = "rating") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(star table, swing estimates on the star rows) from raw files."""
    base = SD.build_base(raw)
    mem = SD.members(base["tg"], SD.evidence(base))
    lines, teams = SD.game_reports(base["reports"], base["tg"])
    table = SI.build(SD.star_rows(base, mem, rule=rule), base, lines, teams)
    rows = SW.build_rows(base, mem, rule, decays=(tuned["decay"],))
    est = SW.estimate(rows, SW.segments(rows, decays=(tuned["decay"],)), tuned["decay"], tuned["k"])
    return table, est[(est["rank"] <= SD.STARS) & (est["season"] >= SD.ROW_FIRST)][KEY + SWING_COLS]


def compare(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> dict:
    """Are `cols` identical on the rows of `a` and `b` (matched on the key)?"""
    if len(a) != len(b):
        return {"rows": len(a), "rows_after": len(b), "changed": ["the rows themselves"], "max_abs_change": None}
    m = a[KEY + cols].merge(b[KEY + cols], on=KEY, how="outer", suffixes=("", "_b"), indicator=True)
    if not (m["_merge"] == "both").all():
        return {"rows": len(a), "rows_after": len(b), "changed": ["the rows themselves"], "max_abs_change": None}
    x, y = m[cols].to_numpy(float), m[[f"{c}_b" for c in cols]].to_numpy(float)
    same = np.isclose(x, y, rtol=0, atol=1e-9, equal_nan=True)
    diff = np.nan_to_num(np.abs(x - y), nan=0.0)
    return {"rows": int(len(a)), "checked": len(cols), "changed": [c for c, ok in zip(cols, same.all(axis=0)) if not ok],
            "max_abs_change": float(diff.max()) if diff.size else 0.0}


def cutoff_check(base: dict) -> dict:
    lines, teams = SD.game_reports(base["reports"], base["tg"])
    t = teams.merge(base["tg"][["game_id", "team", "tip", "date"]], on=["game_id", "team"])
    gap = (t["tip"] - t["final_time"]).dropna() / pd.Timedelta(minutes=1)
    day_before = (t["date"] - t["pd_time"]).dropna() / pd.Timedelta(minutes=1)
    return {"team_games_with_a_report": int(len(gap)), "closest_report_minutes_before_tip": float(gap.min()),
            "reports_inside_the_hour": int((gap < 60).sum()),
            "day_before_reports_not_on_an_earlier_day": int((day_before <= 0).sum())}


def order_check(table: pd.DataFrame) -> dict:
    """The weekly loop on the real table, with the report-only logistic model."""
    cols = SP.version_columns("report")
    x, y, week = SP.design(table, cols), table["played"].to_numpy(float), table["week"].to_numpy()
    weeks = np.unique(week[(table["season"] >= min(SP.TRAIN_SEASONS)).to_numpy()])
    fits = []
    p = SP.walk_forward(x, y, week, weeks, lambda: SP.make_model("logistic"),
                        on_fit=lambda w, last, n: fits.append((w, last, n)))
    cut = weeks[len(weeks) * 2 // 3]
    flipped = y.copy()
    late = week >= cut
    flipped[late] = 1 - flipped[late]
    q = SP.walk_forward(x, flipped, week, weeks, lambda: SP.make_model("logistic"))
    early = week <= cut
    return {"weekly_fits": len(fits), "fits_with_a_training_row_from_the_same_week_or_later":
            int(sum(last >= w for w, last, _ in fits)),
            "first_fit_rows": int(fits[0][2]), "last_fit_rows": int(fits[-1][2]),
            "labels_flipped_from_week": str(pd.Timestamp(cut).date()),
            "chances_changed_up_to_that_week": int((~np.isclose(p[early], q[early], equal_nan=True)).sum()),
            "chances_changed_after_it": int((~np.isclose(p[~early], q[~early], equal_nan=True)).sum())}


def week_chance(table: pd.DataFrame, game_id: int, kind: str, version: str = "full") -> np.ndarray:
    """One version's chance for one game's star rows, from a model fitted
    on the labelled rows of earlier weeks (what the loop does)."""
    cols = SP.version_columns(version)
    x, y, week = SP.design(table, cols), table["played"].to_numpy(float), table["week"].to_numpy()
    rows = (table["game_id"] == game_id).to_numpy()
    w = week[rows][0]
    train = (week < w) & ~np.isnan(y)
    return SP.make_model(kind).fit(x[train], y[train]).predict_proba(x[rows])[:, 1]


def game_features(table: pd.DataFrame, swing: pd.DataFrame, game_id: int, chances: dict[str, np.ndarray]) -> pd.Series:
    """The new game-model columns of one game (home, away and difference)."""
    rows = table[table["game_id"] == game_id]
    feats = SW.team_features(rows, chances, swing[swing["game_id"] == game_id])
    return feats.drop(columns="game_id").iloc[0].astype(float)


def pick_games(table: pd.DataFrame, games: pd.DataFrame, n: int = HIDE_GAMES) -> list[int]:
    """Test games spread over both seasons, half of them with a star out."""
    rng = np.random.default_rng(5)
    picks = []
    for season in sorted(games["season"].unique()):
        g = games[games["season"] == season]
        for out in (True, False):
            pool = g[(g["trait_star_out"] != "no star out") == out]["game_id"].to_numpy()
            take = n // 4 + (1 if season == games["season"].min() and len(picks) < n - 4 * (n // 4) else 0)
            picks += rng.choice(pool, size=min(max(take, 1), len(pool)), replace=False).tolist()
    return [int(g) for g in picks][:n]


def run(cache: Path, out: Path, rule: str = "rating") -> dict:
    from . import round5 as R5
    p = R5.paths(cache, rule)
    tuned = json.loads((p["rule"] / "swing_tune.json").read_text())
    kinds = {v: c["kind"] for v, c in json.loads((p["rule"] / "play_results.json").read_text())["choice"].items()}
    choice = kinds["full"]
    raw = SD.load_raw(cache)
    table, swing = rebuild(raw, tuned, rule)
    stored = pd.read_parquet(p["stars"])
    inputs = SI.ALL_INPUTS + [SI.TEAM_LABEL]
    result = {"cutoff": cutoff_check(R5.load_base(cache)), "walk_forward": order_check(stored),
              "rebuild_matches_stored_table": compare(stored, table, inputs)["changed"] == [],
              "inputs_checked": len(inputs), "swing_columns_checked": SWING_COLS}
    print(json.dumps({k: result[k] for k in ("cutoff", "walk_forward", "rebuild_matches_stored_table")}, indent=1), flush=True)

    games = R5.test_games(out)
    hidden = []
    for gid in pick_games(stored, games):
        alt_table, alt_swing = rebuild(SD.hide(raw, gid), tuned, rule)
        a, b = table[table["game_id"] == gid], alt_table[alt_table["game_id"] == gid]
        row = {"game_id": gid, "date": str(a["date"].iloc[0].date()),
               "star_out": games.loc[games["game_id"] == gid, "trait_star_out"].iloc[0],
               "label_hidden": bool(b["played"].isna().all()),
               "inputs": compare(a, b, inputs),
               "swing": compare(swing[swing["game_id"] == gid], alt_swing[alt_swing["game_id"] == gid], SWING_COLS)}
        versions = ("full", "history", "report")
        before = {v: week_chance(table, gid, kinds[v], v) for v in versions}
        after = {v: week_chance(alt_table, gid, kinds[v], v) for v in versions}
        row["chance_max_abs_change"] = float(max(np.abs(before[v] - after[v]).max() for v in versions))
        fa, fb = game_features(table, swing, gid, before), game_features(alt_table, alt_swing, gid, after)
        row["game_features_checked"] = int(len(fa))
        row["game_features_max_abs_change"] = float(np.nan_to_num(np.abs(fa - fb.reindex(fa.index)).to_numpy()).max())
        row["game_features_changed"] = [c for c in fa.index if not np.isclose(fa[c], fb.get(c, np.nan), rtol=0, atol=1e-9,
                                                                             equal_nan=True)]
        hidden.append(row)
        print(f"hide {gid}: inputs changed {row['inputs']['changed']}, swing changed {row['swing']['changed']}, "
              f"chances moved {row['chance_max_abs_change']:.2e}, game features changed {row['game_features_changed']}",
              flush=True)
    result["hide_one_game"] = hidden

    cuts = []
    for date in CUT_DATES:
        day = pd.Timestamp(date)
        alt_table, alt_swing = rebuild(hide_from(raw, day), tuned, rule)
        a, b = table[table["date"] <= day], alt_table[alt_table["date"] <= day]
        on_day = set(table.loc[table["date"] == day, "game_id"])
        early = set(a["game_id"])
        row = {"date": date, "games_on_the_day": len(on_day),
               "labels_hidden_on_the_day": bool(alt_table.loc[alt_table["date"] == day, "played"].isna().all()),
               "inputs": compare(a, b, inputs),
               "swing": compare(swing[swing["game_id"].isin(early)], alt_swing[alt_swing["game_id"].isin(early)],
                                SWING_COLS)}
        cuts.append(row)
        print(f"cut at {date}: {row['inputs']['rows']} rows, inputs changed {row['inputs']['changed']}, "
              f"swing changed {row['swing']['changed']}", flush=True)
    result["hide_from_a_date"] = cuts
    result["clean"] = bool(
        result["cutoff"]["reports_inside_the_hour"] == 0
        and result["cutoff"]["day_before_reports_not_on_an_earlier_day"] == 0
        and result["walk_forward"]["fits_with_a_training_row_from_the_same_week_or_later"] == 0
        and result["walk_forward"]["chances_changed_up_to_that_week"] == 0
        and all(not r["inputs"]["changed"] and not r["swing"]["changed"] and r["chance_max_abs_change"] < 1e-9
                and not r["game_features_changed"] for r in hidden)
        and all(not r["inputs"]["changed"] and not r["swing"]["changed"] for r in cuts))
    (p["rule"] / "leak.json").write_text(json.dumps(result, indent=1))
    print("clean" if result["clean"] else "LEAK FOUND")
    return result
