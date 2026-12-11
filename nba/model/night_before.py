"""Round 6: the star play model as it could run the night before.

Round 5 built the star table as of an hour before tip. This rebuilds it
as of 10:00 PM eastern the night before, so that a play model can be
taught on what a night-before run would actually have in front of it:

* **Rosters.** Who is on a team, and so who its three stars are, is
  decided from evidence dated by the cut-off: a report line published
  after it does not put a player on the roster.
* **Night-before status.** The round 5 "tonight" inputs, read from the
  last report published by the cut-off instead of the last one before
  tip (`star_inputs.EVE_INPUTS`): status, whether the team had filed at
  all, reason and body part, days in the current stint, other stars Out
  or Questionable.
* **History inputs** are round 5's, unchanged. They read reports for
  EARLIER games only (each earlier game's own final report), so they are
  already known the night before.

Three play models are walked forward on that table, weekly, exactly as
round 5 walked its own:

* **history**       every history input, no report for tonight (79 inputs)
* **night_before**  history plus the night-before status inputs (106)
* **eve_status**    the night-before status alone (6), as a yardstick

Their chances become expected points lost with round 5's swing
estimates (decay and shrinkage as round 5 tuned them; nothing is retuned
here), and those feed the game model in ``report_timing``.

Box scores are read as round 5 read them: every game that tipped before
this one counts as known. A real 10 PM run would not yet have the result
of a game still being played that night, which matters for the second
night of a back-to-back; the brief changes only the report, and so does
this. The live tracker measures the real thing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import report_timing as RT
from . import star_data as SD
from . import star_inputs as SI
from . import star_play as SP
from . import star_swing as SW

VERSIONS: dict[str, tuple[str, list[str]]] = {
    "history": ("History only", list(SI.HISTORY_INPUTS)),
    "night_before": ("Night-before aware", list(SI.NIGHT_BEFORE_INPUTS)),
    "eve_status": ("Night-before status alone", ["ev_reported"] + list(SI.EVE_STATUS)),
}
SWING_KEEP = ["game_id", "team", "athlete_id", "season", "rank", "value", "mpg_recent", "rating_swing", "scale",
              "prior", "raw", "n_swing", "swing", "sat_before", "played_before", "adj", "on", "valid"]
EVE_STATUS_LABEL = {"Out": "Out", "Doubtful": "Doubtful", "Questionable": "Questionable", "Probable": "Probable",
                    "Available": "Available", "None": "Not listed", "unfiled": "Team had not filed"}


def eve_cutoffs(tg: pd.DataFrame) -> dict[int, pd.Timestamp]:
    """{game_id: 10:00 PM eastern on the day before the game}."""
    g = tg.drop_duplicates("game_id")
    return dict(zip(g["game_id"].astype("int64"), g["date"] + RT.CLOCKS["eve"][1]))


def build(base: dict, dur: pd.DataFrame | None = None, rule: str = "rating",
          reports: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(star table as of the night before, the rosters behind it).

    `reports` replaces the report lines, for the leak check that deletes
    everything published after a moment and expects nothing to move."""
    if reports is not None:
        base = {**base, "reports": reports}
    tg = base["tg"]
    cuts = eve_cutoffs(tg)
    mem = SD.members(tg, SD.evidence(base), cutoffs=cuts)
    stars = SD.star_rows(base, mem, rule=rule)
    lines, teams = SD.game_reports(base["reports"], tg)
    table = SI.build(stars, base, lines, teams, dur, eve=SD.game_reports(base["reports"], tg, cutoffs=cuts))
    return table, mem


def swing_rows(base: dict, mem: pd.DataFrame, tuned: dict, rule: str = "rating") -> pd.DataFrame:
    """Round 5's swing estimate on every star row, on its tuned settings."""
    rows = SW.build_rows(base, mem, rule, decays=(tuned["decay"],))
    est = SW.estimate(rows, SW.segments(rows, decays=(tuned["decay"],)), tuned["decay"], tuned["k"])
    return est[(est["rank"] <= SD.STARS) & (est["season"] >= SD.ROW_FIRST)][SWING_KEEP]


# --------------------------------------------------------------------------
# the play models
# --------------------------------------------------------------------------
def specs() -> list[dict]:
    return [{"id": f"{v}/{kind}/pooled", "version": v, "kind": kind, "scope": "pooled", "cols": cols, "team": False}
            for v, (_, cols) in VERSIONS.items() for kind in SP.KINDS]


def walk(table_path: Path, out_dir: Path, jobs: int = 4) -> None:
    """Weekly walk-forward chances for every version and learner. Each
    run writes its own file, so a stopped run resumes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in specs() if not (out_dir / (s["id"].replace("/", "__") + ".parquet")).exists()]
    Parallel(n_jobs=min(jobs, max(len(todo), 1)))(
        delayed(SP.run_spec)(s, str(table_path), str(out_dir)) for s in todo)


def chances(table: pd.DataFrame, out_dir: Path) -> tuple[dict[str, np.ndarray], dict]:
    """({version: walk-forward chance per row}, the learner chosen for
    each on the training seasons, as round 5 chose its own)."""
    preds = SP.load_predictions(out_dir, len(table), [s["id"] for s in specs()])
    choice = SP.choose_learners(table, preds, list(VERSIONS))
    return {v: preds[f"{v}/{c['kind']}/pooled"] for v, c in choice.items()}, choice


def eve_status(table: pd.DataFrame) -> np.ndarray:
    """The night-before status of each row, with "the team had not filed
    yet" split from "filed, and he was not on it"."""
    return np.where(table["ev_reported"].to_numpy() == 1, table["ev_status"].to_numpy(), "unfiled")


def play_scores(table: pd.DataFrame, p: dict[str, np.ndarray], games: set[int]) -> dict:
    """Each version on the star rows of the test games: by rank, by what
    the report said the night before, and by what the final report said."""
    rows = SP.test_rows(table, games)
    y, rank, who = table["played"].to_numpy(float), table["rank"].to_numpy(), table["athlete_id"].to_numpy()
    out: dict = {"rows": int(rows.sum()), "games": int(table.loc[rows, "game_id"].nunique()), "by_rank": [],
                 "by_eve_status": [], "by_final_status": [], "calibration": {}, "versus": []}
    for label, m in (("Top player", rank == 1), ("Second player", rank == 2), ("Third player", rank == 3),
                     ("All three", rank <= 3)):
        for v, q in p.items():
            ok = rows & m & ~np.isnan(q)
            out["by_rank"].append({"rows": label, "version": v, **SP.score(y[ok], q[ok])})
    for key, status, labels in (("by_eve_status", eve_status(table), EVE_STATUS_LABEL),
                                ("by_final_status", table["status"].to_numpy(), SP.STATUS_LABEL)):
        for s, label in labels.items():
            m = rows & (status == s)
            if not m.any():
                continue
            row = {"status": label, "n": int(m.sum()), "play_rate": float(y[m].mean())}
            for v, q in p.items():
                ok = m & ~np.isnan(q)
                row[v] = SP.log_loss(y[ok], q[ok])
            out[key].append(row)
    for v, q in p.items():
        ok = rows & ~np.isnan(q)
        out["calibration"][v] = SP.calibration(y[ok], q[ok])
    for a, b in (("night_before", "history"), ("night_before", "eve_status")):
        ok = rows & ~np.isnan(p[a]) & ~np.isnan(p[b])
        d, se = SP.clustered(y[ok], p[a][ok], p[b][ok], who[ok])
        out["versus"].append({"a": a, "b": b, "difference": d, "se": se})
    return out


# --------------------------------------------------------------------------
# features for the game model
# --------------------------------------------------------------------------
def team_features(table: pd.DataFrame, p: dict[str, np.ndarray], swing: pd.DataFrame) -> pd.DataFrame:
    """One row per game: expected points lost for each side from each
    version's chances (`home_epl_<version>`, `away_epl_<version>`), by
    round 5's own sum (chance he sits times his swing, over the three
    stars)."""
    wide = SW.team_features(table, {"full": p["night_before"], "history": p["history"], "report": p["eve_status"]},
                            swing)
    names = {"epl": "epl_night_before", "epl_history": "epl_history", "epl_report": "epl_eve_status"}
    out = wide[["game_id"]].copy()
    for src, dst in names.items():
        for side in ("home", "away"):
            out[f"{side}_{dst}"] = wide[f"{side}_{src}"].to_numpy()
    return out


def with_epl(frame: pd.DataFrame, feats: pd.DataFrame, version: str) -> pd.DataFrame:
    """`frame` with `home_epl` and `away_epl` taken from one version."""
    part = feats[["game_id", f"home_epl_{version}", f"away_epl_{version}"]].rename(
        columns={f"home_epl_{version}": "home_epl", f"away_epl_{version}": "away_epl"})
    return frame.drop(columns=[c for c in ("home_epl", "away_epl") if c in frame.columns]).merge(
        part, on="game_id", how="left")


def game_arms(frame: pd.DataFrame, games: pd.DataFrame, ref: list[str], cols: dict[str, pd.DataFrame],
              feats: pd.DataFrame, round5_feats: pd.DataFrame | None, jobs: int = 4, log=print) -> dict:
    """The sub-model arms: the forest refitted with expected points lost
    beside the report columns each arm is allowed to see.

    * `history`       no report anywhere, plus points lost from the history-only play model
    * `night_before`  the 10 PM report everywhere, plus points lost from the night-before-aware model
    * `final_epl`     round 5's "+ expected points lost" arm an hour before tip, for scale
    """
    epl = ["home_epl", "away_epl"]
    plan = {"history": (cols["none_matched"], feats, "history"),
            "night_before": (cols["eve_matched"], feats, "night_before"),
            "eve_status": (cols["eve_matched"], feats, "eve_status")}
    probs = {}
    for name, (report_cols, f, version) in plan.items():
        tr, te = RT.split(with_epl(RT.swap(frame, report_cols), f, version), games)
        for part in (tr, te):
            assert not part[epl].isna().any().any(), (name, part[epl].isna().sum().to_dict())
        seeds = [RT.fit(tr, ref + epl, jobs, s).predict_proba(te) for s in RT.SEEDS]
        probs[f"sub_{name}"], probs[f"sub_{name}_seeds"] = seeds[0], np.column_stack(seeds)
        log(f"sub-model {name:13s} log loss {RT.SG.log_loss(te['home_win'].to_numpy(float), seeds[0]):.4f}")
    if round5_feats is not None:
        r5 = frame.merge(round5_feats[["game_id"] + epl], on="game_id", how="left")
        tr, te = RT.split(r5, games)
        seeds = [RT.fit(tr, ref + epl, jobs, s).predict_proba(te) for s in RT.SEEDS]
        probs["final_epl"], probs["final_epl_seeds"] = seeds[0], np.column_stack(seeds)
        log(f"round 5 '+ expected points lost' log loss "
            f"{RT.SG.log_loss(te['home_win'].to_numpy(float), seeds[0]):.4f}")
    return probs


def load_tuned(cache: Path) -> dict:
    """Round 5's swing settings (decay and k), as its swing step saved them."""
    t = json.loads((cache / "round5" / "rating" / "swing_tune.json").read_text())
    return {"decay": t["decay"], "k": t["k"]}
