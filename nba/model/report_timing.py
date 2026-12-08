"""Round 6: what does an early injury report cost the game model?

The round 2 best forest reads the injury report in twelve of its 43
columns: the availability family (expected All-Stars playing, share of
the rotation's minutes available) and the player-value family (which
players count as available, and how the minutes are shared). Everything
else in it (Elo, efficiency, matchup products) never reads a report.

This module rebuilds those twelve columns as they would have been at an
earlier time of day, and re-scores the forest on the same 1,511 test
games as every earlier round.

**Timing arms.** One forest, fitted once on 2022-23 to 2024-25 exactly
as round 2 fitted it (every training game sees the report an hour before
its tip). Only the test games' report changes:

* 10:00 PM eastern the night before
* 5:00 AM eastern on game day
* 1:30 PM eastern
* 4:30 PM eastern
* one hour before tip (the baseline every earlier round used)
* no report at all

That is what the live pipeline does: it refits on finished games, whose
final reports are on file, and predicts tonight from whatever has been
published when it runs. A clock time later than the hour before tip is
held at the hour before tip, so no arm ever reads more than the baseline.

**Matched arms (mine).** The same early report, with the forest and the
play-chance model refitted on training games that saw the report at the
same time of day. They show how much of an early report's cost is the
missing information and how much is the forest having been taught on
final reports.

**Sub-model arms.** The round 5 star play model stands in for the late
report: its expected points lost are added to the forest the way round
5's best arm of the brief did (`home_epl`, `away_epl`). Both are built in
``night_before.py`` from reports published by 10:00 PM the night before
and nothing later.

Nothing here reads a closing line as an input; it is carried for scoring.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import features as F
from . import forest as FO
from . import player_value as PV
from . import star_game as SG
from . import tournament as T

HOUR = pd.Timedelta(minutes=F.REPORT_CUTOFF_MIN)
# id: (label, time of day as an offset from midnight of the game's eastern date)
CLOCKS: dict[str, tuple[str, pd.Timedelta | None]] = {
    "eve": ("10:00 PM ET the night before", pd.Timedelta(hours=-2)),
    "5am": ("5:00 AM ET", pd.Timedelta(hours=5)),
    "130pm": ("1:30 PM ET", pd.Timedelta(hours=13, minutes=30)),
    "430pm": ("4:30 PM ET", pd.Timedelta(hours=16, minutes=30)),
    "final": ("1 hour before tip", None),
    "none": ("No report at all", None),
}
TIMED = ["eve", "5am", "130pm", "430pm", "final"]
ROTATION_TOP = F.ROTATION        # the eight highest-minute players
BASELINE = "final"
AVAILABILITY = ["home_all_stars_exp", "home_avail", "away_all_stars_exp", "away_avail"]
SEEDS = SG.SEEDS
GROUPS = SG.GROUPS + ["any star out", "all games"]
GROUP_LABEL = {**SG.GROUP_LABEL, "any star out": "Any star out", "all games": "All lined games"}


# --------------------------------------------------------------------------
# cut-offs
# --------------------------------------------------------------------------
def cutoff(spine: pd.DataFrame, arm: str) -> pd.Series:
    """For every game in `spine`, the eastern time after which `arm`
    reads no report. Never later than the hour before tip; blank (NaT)
    for the arm that reads no report at all."""
    final = spine["tip"] - HOUR
    if arm == "final":
        return final
    if arm == "none":
        return pd.Series(pd.NaT, index=spine.index, dtype="datetime64[ns]")
    clock = spine["date"] + CLOCKS[arm][1]
    return clock.where(clock < final, final)


def cutoff_for(spine: pd.DataFrame, arm: str, seasons=None) -> pd.Series:
    """`cutoff`, applied to the games of `seasons` only; every other game
    keeps the hour before tip. With no `seasons`, every game."""
    cut = cutoff(spine, arm)
    if seasons is None:
        return cut
    return cut.where(spine["season"].isin(list(seasons)), spine["tip"] - HOUR)


# --------------------------------------------------------------------------
# how complete the report is at each time of day
# --------------------------------------------------------------------------
def team_game_reports(reports: pd.DataFrame, spine: pd.DataFrame) -> pd.DataFrame:
    """Every report line joined to the team game it is about."""
    r = reports.drop(columns=[c for c in ("game_id", "season") if c in reports.columns]).copy()
    r["team"] = r["team"].map(data.team_name)
    r["date"] = pd.to_datetime(r["game_date"]).dt.normalize()
    r["submitted"] = ~r["reason"].fillna("").str.upper().str.contains("NOT YET SUBMITTED")
    games = pd.concat([spine[["game_id", "season", "date", "tip", side]].rename(columns={side: "team"})
                       for side in ("home", "away")])
    return r.merge(games, on=["date", "team"], how="inner")


def snapshot(joined: pd.DataFrame, cut: pd.Series) -> pd.DataFrame:
    """The lines of the newest report per team game published by `cut`
    (a time per row of `joined`)."""
    x = joined[joined["report_datetime"] <= cut]
    newest = x.groupby(["game_id", "team"])["report_datetime"].transform("max")
    return x[x["report_datetime"] == newest]


def _lines(snap: pd.DataFrame) -> pd.DataFrame:
    keep = snap[snap["person_id"].notna() & snap["current_status"].isin(F.STATUSES)]
    keep = keep.drop_duplicates(["game_id", "team", "person_id"], keep="last")
    return keep[["game_id", "team", "person_id", "current_status"]]


def completeness(reports: pd.DataFrame, spine: pd.DataFrame, arms=TIMED) -> list[dict]:
    """One row per time of day, over the team games of `spine`: the share
    of teams that have filed, the share of the players Out in the final
    report who were already listed Out, the share of the final report's
    lines whose status was already the final one, and the share of team
    games in which a player moved to Out afterwards."""
    joined = team_game_reports(reports, spine)
    key = joined["game_id"].map(spine.set_index("game_id")["date"])
    final_cut = joined["tip"] - HOUR
    final = _lines(snapshot(joined, final_cut))
    team_games = 2 * len(spine)
    rows = []
    for arm in arms:
        clock = final_cut if arm == "final" else key + CLOCKS[arm][1]
        snap = snapshot(joined, clock.where(clock < final_cut, final_cut))
        filed = snap.groupby(["game_id", "team"])["submitted"].max()
        j = final.merge(_lines(snap), on=["game_id", "team", "person_id"], how="left", suffixes=("", "_then"))
        out = j[j["current_status"] == "Out"]
        late = out[out["current_status_then"] != "Out"]
        was = late["current_status_then"].fillna("Not listed").value_counts(normalize=True)
        rows.append({
            "arm": arm, "label": CLOCKS[arm][0], "team_games": team_games,
            "filed": float(filed.sum() / team_games),
            "out_already_out": float((out["current_status_then"] == "Out").mean()),
            "status_matches_final": float((j["current_status"] == j["current_status_then"]).mean()),
            "final_lines": int(len(j)), "final_out_lines": int(len(out)),
            "team_games_with_a_later_out": float(late.groupby(["game_id", "team"]).ngroups / team_games),
            "later_out_was": {str(k): float(v) for k, v in was.items()},
        })
    return rows


def report_rates(inp: dict, games: set[int], arms=TIMED) -> list[dict]:
    """How wrong the official report is, by time of day, on the players
    who matter. Per arm, over the roster rows of `games`:

    * of the players listed Out, the share who played;
    * of each team's eight highest-minute players the report had NOT
      listed Out or Doubtful, the share who sat;
    * the same for each team's three highest-minute players.

    These are the yardsticks the live tracker holds ESPN's feed against
    (``nba.daily.tracker``): the same three shares, measured the same way."""
    sub = inp["sub"]
    rows = []
    for arm in arms:
        listed = F.last_reports(inp["reports"], sub, inp["ids"], cutoff(sub, arm))
        cand = F.candidates(sub, inp["pg"], listed, inp["exp"], inp["stars"], inp["sched"])
        c = cand[cand["game_id"].isin(games) & cand["played"].notna()]
        rows.append({"arm": arm, "label": CLOCKS[arm][0], **rates(c)})
    return rows


def rates(c: pd.DataFrame, ruled_out=("Out", "Doubtful")) -> dict:
    """The three shares of ``report_rates`` from roster rows carrying
    `status`, `mpg` and `played` (one row per game, team and player)."""
    out = c[c["status"] == "Out"]
    res = {"out_listed": int(len(out)), "out_played": int(out["played"].sum()),
           "out_played_share": float(out["played"].mean()) if len(out) else None}
    order = c.sort_values(["game_id", "team", "mpg"], ascending=[True, True, False])
    rank = order.groupby(["game_id", "team"]).cumcount()
    for name, n in (("rotation", ROTATION_TOP), ("top3", 3)):
        top = order[(rank < n) & (order["mpg"] > 0)]
        open_ = top[~top["status"].isin(ruled_out)]
        res[f"{name}_not_ruled_out"] = int(len(open_))
        res[f"{name}_sat_unlisted"] = int((open_["played"] == 0).sum())
        res[f"{name}_sat_unlisted_share"] = float((open_["played"] == 0).mean()) if len(open_) else None
        sat = top[top["played"] == 0]
        res[f"{name}_sat"] = int(len(sat))
        res[f"{name}_sat_share_unlisted"] = float((~sat["status"].isin(ruled_out)).mean()) if len(sat) else None
    return res


# --------------------------------------------------------------------------
# the twelve report columns at any cut-off
# --------------------------------------------------------------------------
def load_inputs(cache: Path, hide_game: int | None = None) -> dict:
    """Everything ``forest.build`` uses to make the availability and
    player-value columns, loaded once. The steps and their order are
    ``forest.build``'s own; `hide_game` is its leak-check switch."""
    spine = data.build_spine(data.schedules(range(FO.ELO_FIRST, max(FO.FEATURE_SEASONS) + 1), cache))
    schedule = data.schedules(FO.FEATURE_SEASONS, cache)
    box = data.player_boxes(FO.FEATURE_SEASONS, cache)
    if hide_game is not None:
        hit = spine["game_id"] == hide_game
        spine.loc[hit, ["home_score", "away_score", "home_win"]] = np.nan
        spine.loc[hit, "played"] = False
        box = box[box["game_id"].astype("int64") != hide_game]
    sub = spine[spine["season"].isin(FO.FEATURE_SEASONS)].reset_index(drop=True)
    cross = {y: data.fetch("nba_crosswalk", f"nba_player_crosswalk_{y}.parquet", cache)
             for y in FO.FEATURE_SEASONS}
    ids = F.id_map(cross)
    reports = pd.concat([r for y in FO.FEATURE_SEASONS if (r := data.fetch(
        "nba_stats_injury_report", f"injury_report_{y}.parquet", cache)) is not None], ignore_index=True)
    impact = {y: data.fetch("nba_player_impact", f"nba_player_impact_{y}.parquet", cache)
              for y in FO.FEATURE_SEASONS}
    starts = {int(s): g["date"].min() for s, g in sub.groupby("season")}
    return {"sub": sub, "sched": F.schedule_features(sub), "ids": ids, "reports": reports,
            "pg": F.player_games(box, sub), "stars": data.all_stars(box, schedule),
            "exp": FO.experience_table(FO.FEATURE_SEASONS, cross, cache),
            "dated": PV.as_of(PV.prior_season_bpm(impact, ids, starts), sub["date"])}


def report_columns(inp: dict, cut: pd.Series, reports: pd.DataFrame | None = None,
                   only: set[int] | None = None) -> pd.DataFrame:
    """One row per game with every column of the frame that reads the
    injury report, built from reports published by `cut` (a time per game
    of ``inp["sub"]``). The same calls ``forest.build`` makes.

    `only` keeps the rows of those games (the roster walk and the
    play-chance model still run over every game, so the kept rows are
    the ones a full build would give)."""
    sub = inp["sub"]
    listed = F.last_reports(inp["reports"] if reports is None else reports, sub, inp["ids"], cut)
    cand = F.candidates(sub, inp["pg"], listed, inp["exp"], inp["stars"], inp["sched"])
    p_play = FO.play_probabilities(cand)
    if only is not None:
        keep = cand["game_id"].isin(only).to_numpy()
        cand, p_play = cand[keep], p_play[keep]
    team = F.team_features(cand, p_play)
    values = PV.team_values(cand, p_play, inp["dated"], sub[["game_id", "date"]], FO.PREFIX)
    return team.merge(values, on="game_id", how="outer")


def report_reading(frame: pd.DataFrame, cols: pd.DataFrame) -> list[str]:
    """The frame's columns that ``report_columns`` rebuilds."""
    return [c for c in cols.columns if c != "game_id" and c in frame.columns]


def swap(frame: pd.DataFrame, cols: pd.DataFrame) -> pd.DataFrame:
    """`frame` with its report-reading columns replaced by `cols` on the
    games `cols` has; a game it does not have keeps the frame's own."""
    names = report_reading(frame, cols)
    new = frame[["game_id"]].merge(cols[["game_id"] + names], on="game_id", how="left", indicator=True)
    hit = (new["_merge"] == "both").to_numpy()
    out = frame.copy()
    for c in names:
        out[c] = np.where(hit, new[c].to_numpy(), frame[c].to_numpy())
    return out


def split(frame: pd.DataFrame, games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test) as round 5 split them: the three training seasons,
    and exactly the games of ``round4_games.csv`` with the saved round 2
    probability, the closing line and round 4's star-out trait."""
    # The training rows stay in the frame's own order: a forest's bootstrap
    # draws depend on it, and this is the order round 5 refitted in.
    train = frame[frame["season"].isin(FO.TRAIN)].reset_index(drop=True)
    keep = games[["game_id", "trait_star_out", "p_single_ref_r2_best", "p_closing_line"]].rename(
        columns={"p_single_ref_r2_best": "p_r2", "p_closing_line": "p_close"})
    test = frame.merge(keep, on="game_id", how="inner").sort_values(["date", "game_id"]).reset_index(drop=True)
    return train, test


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - y) ** 2)) if len(y) else np.nan


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) >= 0.5) == (y > 0.5))) if len(y) else np.nan


def paired_brier(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, seed: int = 1) -> tuple[float, float]:
    d = (np.asarray(pa, float) - y) ** 2 - (np.asarray(pb, float) - y) ** 2
    if not len(d):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    return float(d.mean()), float(d[rng.integers(0, len(d), size=(SG.BOOT, len(d)))].mean(axis=1).std())


def score(test: pd.DataFrame, p: np.ndarray, base: np.ndarray) -> dict:
    """One arm's numbers: all test games, the lined games against the
    closing line, and round 4's star-out groups (lined games), each with
    the paired difference from `base` (the hour-before-tip arm)."""
    y = test["home_win"].to_numpy(float)
    lined = test["p_close"].notna().to_numpy()
    close = test["p_close"].to_numpy(float)
    trait = test["trait_star_out"].to_numpy()

    def block(m: np.ndarray, with_line: bool) -> dict:
        row = {"games": int(m.sum()), "log_loss": SG.log_loss(y[m], p[m]), "brier": brier(y[m], p[m]),
               "accuracy": accuracy(y[m], p[m])}
        for name, fn in (("log_loss", SG.paired), ("accuracy", SG.paired_hits), ("brier", paired_brier)):
            row[f"{name}_vs_base"], row[f"{name}_vs_base_se"] = fn(y[m], p[m], base[m])
        if with_line:
            row["line_log_loss"], row["line_accuracy"] = SG.log_loss(y[m], close[m]), accuracy(y[m], close[m])
            row["log_loss_vs_line"], row["log_loss_vs_line_se"] = SG.paired(y[m], p[m], close[m])
            row["accuracy_vs_line"], row["accuracy_vs_line_se"] = SG.paired_hits(y[m], p[m], close[m])
        return row

    out = {"all": block(np.ones(len(y), bool), False), "lined": block(lined, True), "groups": {}}
    for season, label in SG.SEASON_LABEL.items():
        out[label] = block((test["season"] == season).to_numpy(), False)
    for group in GROUPS:
        if group == "all games":
            m = lined
        elif group == "any star out":
            m = lined & (trait != "no star out")
        else:
            m = lined & (trait == group)
        out["groups"][group] = block(m, True)
    return out


def moved(test: pd.DataFrame, p: np.ndarray, base: np.ndarray) -> dict:
    """How far an arm's probabilities sit from the baseline's."""
    d = np.abs(p - base)
    return {"mean_abs": float(d.mean()), "max_abs": float(d.max()), "over_5_points": float((d > 0.05).mean()),
            "picks_flipped": float(((p >= 0.5) != (base >= 0.5)).mean())}


# --------------------------------------------------------------------------
# the arms
# --------------------------------------------------------------------------
def fit(train: pd.DataFrame, cols: list[str], jobs: int, seed: int = FO.SEED) -> FO.MarginModel:
    return FO.MarginModel(cols, FO.TREES_FINAL, jobs, seed).fit(train)


def timing_arms(frame: pd.DataFrame, games: pd.DataFrame, inp: dict, ref: list[str], jobs: int = 4,
                log=print) -> tuple[dict, dict, dict]:
    """The six timing arms and their matched twins.

    Returns (probabilities by arm on the test games, the report columns
    of every arm, the check that the rebuilt hour-before-tip columns are
    the frame's own)."""
    sub = inp["sub"]
    scored = set(games["game_id"])
    cols = {arm: report_columns(inp, cutoff_for(sub, arm, FO.TEST), only=scored)
            for arm in CLOCKS if arm != BASELINE}
    cols[BASELINE] = report_columns(inp, cutoff(sub, BASELINE))
    own = swap(frame, cols[BASELINE])
    names = report_reading(frame, cols[BASELINE])
    gap = float(np.nanmax(np.abs(own[names].to_numpy(float) - frame[names].to_numpy(float))))
    check = {"columns_rebuilt": names, "largest_gap_from_the_frame": gap,
             "of_the_43": [c for c in ref if c in names]}
    log(f"rebuilt {len(names)} report columns; largest gap from the saved frame {gap:.2e}")

    train, test = split(frame, games)
    model = fit(train, ref, jobs)
    probs = {}
    for arm in CLOCKS:
        _, part = split(swap(frame, cols[arm]), games)
        assert (part["game_id"].to_numpy() == test["game_id"].to_numpy()).all()
        probs[arm] = model.predict_proba(part)
        log(f"{arm:8s} log loss {SG.log_loss(test['home_win'].to_numpy(float), probs[arm]):.4f}")

    # Matched twins: the same time of day for the training games too.
    matched = {}
    for arm in ("eve", "5am", "130pm", "430pm", "none"):
        matched[arm] = report_columns(inp, cutoff(sub, arm))
        tr, te = split(swap(frame, matched[arm]), games)
        seeds = [fit(tr, ref, jobs, s).predict_proba(te) for s in SEEDS]
        probs[f"{arm}_matched"] = seeds[0]
        probs[f"{arm}_matched_seeds"] = np.column_stack(seeds)
        log(f"{arm:8s} matched log loss {SG.log_loss(test['home_win'].to_numpy(float), seeds[0]):.4f}")
    cols.update({f"{k}_matched": v for k, v in matched.items()})
    return probs, cols, check


def write_games(path: Path, test: pd.DataFrame, probs: dict[str, np.ndarray]) -> None:
    keep = test[["game_id", "date", "season", "home_win", "trait_star_out", "p_close", "p_r2"]].copy()
    for name, p in probs.items():
        if not name.endswith("_seeds"):
            keep[f"p_{name}"] = p
    keep.to_csv(path, index=False, float_format="%.5f")


def results(test: pd.DataFrame, probs: dict[str, np.ndarray]) -> dict:
    base = probs[BASELINE]
    y = test["home_win"].to_numpy(float)
    out = {}
    for name, p in probs.items():
        if name.endswith("_seeds"):
            continue
        out[name] = {**score(test, p, base), "moved": moved(test, p, base)}
        seeds = probs.get(f"{name}_seeds")
        if seeds is not None:
            ll = [SG.log_loss(y, seeds[:, i]) for i in range(seeds.shape[1])]
            out[name]["seed_mean"], out[name]["seed_sd"] = float(np.mean(ll)), float(np.std(ll))
    return out


def reference_columns(out: Path = data.ARTIFACTS) -> list[str]:
    return SG.reference_columns(out)


def load_frame(cache: Path) -> pd.DataFrame:
    return pd.read_parquet(T.frame_path(cache))


def dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=1, default=float))
