"""Round 5: every input of the star play model, each known before tip.

`build` takes the star rows from ``star_data`` and attaches six groups of
inputs. A value on a row comes from games that tipped earlier, or from an
injury report published at least an hour before this game's tip. The one
group that reads tonight's report is kept apart (`GROUPS["tonight"]`) so
the "history only" model can leave it out whole.

Column names are short; `LABELS` holds the plain-language name of each
for charts and tables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data
from . import features as F
from . import playmodel as PM
from . import star_data as SD

CAP_MISSED = 82
CAP_REST = 60
CAP_DAYS = 400
RECENT_GAMES = 20
RULE_65_FIRST = 2024                 # the 65-game awards rule began in 2023-24
HEALTHY_MINUTES = 20.0               # "healthy" on the first night of a back-to-back
EAST = {"Atlanta Hawks", "Boston Celtics", "Brooklyn Nets", "Charlotte Hornets", "Chicago Bulls",
        "Cleveland Cavaliers", "Detroit Pistons", "Indiana Pacers", "Miami Heat", "Milwaukee Bucks",
        "New York Knicks", "Orlando Magic", "Philadelphia 76ers", "Toronto Raptors", "Washington Wizards"}
ALTITUDE = {"Denver Nuggets", "Utah Jazz"}
STATUS_COLS = {"Out": "st_out", "Doubtful": "st_doubtful", "Questionable": "st_questionable",
               "Probable": "st_probable", "Available": "st_available"}
WINDOWS = (7, 14, 30, 60)

GROUPS: dict[str, list[str]] = {
    "player": ["age", "value", "rank", "seasons_team", "exp", "pos_g", "pos_f", "pos_c", "height",
               "weight", "weight_per_inch", "career_min", "missed_last"],
    "report history": ["listed_7d", "listed_14d", "listed_30d", "listed_60d", "listed_season",
                       "listed_last_season", "listed_2_seasons", "out_30d", "quest_30d", "prob_30d",
                       "out_last_season", "quest_last_season", "prob_last_season", "stints_30d",
                       "stints_last_season", "stints_2_seasons", "listed_played_share",
                       "quest_played_share", "days_since_listed", "listed_streak", "last_status"],
    "tonight": ["st_out", "st_doubtful", "st_questionable", "st_probable", "st_available",
                "pd_reported", "pd_status", "st_change", "upgraded", "downgraded",
                "rsn_injury", "rsn_illness", "rsn_rest", "rsn_other", "rsn_severe", "rsn_mild"]
               + [f"part_{p}" for p in SD.PART_NAMES if p != "illness"]
               + ["days_since_same_part", "days_in_stint", "other_stars_out", "other_stars_quest"],
    "workload": ["played_last", "missed_row", "streak", "min_7d", "min_14d", "mpg_season", "mpg10",
                 "last_min", "min_drop", "sharp_drop", "player_rest", "share_season", "share_recent",
                 "durability"],
    "schedule": ["b2b", "b2b_first", "home", "b2b_road", "three_in_four", "four_in_six", "team_rest",
                 "miles_home", "miles_last", "zones_crossed", "altitude", "altitude_visitor"],
    "team": ["team_rest_rate", "conf_rank", "win_pct", "games_back_10", "national_tv", "major_tv",
             "to_65", "slack_65", "can_65", "games_left", "other_stars_missed_last", "clinched_6",
             "clinched_10", "eliminated_10", "lottery_pos", "progress", "late_losing", "elo_edge",
             "elo_abs"],
}
GROUP_LABEL = {"player": "Player", "report history": "Injury-report history", "tonight": "Tonight's report",
               "workload": "Recent workload", "schedule": "Schedule", "team": "Team and incentives"}
STATUS_ONLY = ["st_out", "st_doubtful", "st_questionable", "st_probable", "st_available"]
PREVIOUS_DAY = ["pd_reported", "pd_status"]
COUNT_VARIANTS = GROUPS["report history"][:18]            # the counts the brief asks to compare
ALL_INPUTS = [c for cols in GROUPS.values() for c in cols]
HISTORY_INPUTS = [c for g, cols in GROUPS.items() if g != "tonight" for c in cols]
TEAM_LABEL = "team_code"
# Round 6: what the report said at an EARLIER time than the hour before
# tip (10 PM eastern the night before). The same columns as the "tonight"
# group, read from that earlier report, without the day-before columns
# (they would be the same report, or a later one). Not part of ALL_INPUTS:
# the round 5 versions are unchanged.
EVE_STATUS = ["ev_out", "ev_doubtful", "ev_questionable", "ev_probable", "ev_available"]
EVE_INPUTS = (["ev_reported"] + EVE_STATUS
              + ["ev_rsn_injury", "ev_rsn_illness", "ev_rsn_rest", "ev_rsn_other", "ev_rsn_severe", "ev_rsn_mild"]
              + [f"ev_part_{p}" for p in SD.PART_NAMES if p != "illness"]
              + ["ev_days_since_same_part", "ev_days_in_stint", "ev_other_stars_out", "ev_other_stars_quest"])
NIGHT_BEFORE_INPUTS = HISTORY_INPUTS + EVE_INPUTS

LABELS = {
    "age": "Age", "value": "Rating", "rank": "Rank on team", "seasons_team": "Seasons with team",
    "exp": "Seasons in league", "pos_g": "Guard", "pos_f": "Forward", "pos_c": "Center",
    "height": "Height", "weight": "Weight", "weight_per_inch": "Weight per inch",
    "career_min": "Career minutes", "missed_last": "Games missed last season",
    "listed_7d": "Listed, last 7 days", "listed_14d": "Listed, last 14 days",
    "listed_30d": "Listed, last 30 days", "listed_60d": "Listed, last 60 days",
    "listed_season": "Listed, this season", "listed_last_season": "Listed, last season",
    "listed_2_seasons": "Listed, last two seasons", "out_30d": "Listed Out, last 30 days",
    "quest_30d": "Listed Questionable, last 30 days", "prob_30d": "Listed Probable, last 30 days",
    "out_last_season": "Listed Out, last season", "quest_last_season": "Listed Questionable, last season",
    "prob_last_season": "Listed Probable, last season", "stints_30d": "Separate stints, last 30 days",
    "stints_last_season": "Separate stints, last season", "stints_2_seasons": "Separate stints, last two seasons",
    "listed_played_share": "Share of listed games played", "quest_played_share": "Share of Questionable games played",
    "days_since_listed": "Days since last listed", "listed_streak": "Games in a row listed",
    "last_status": "Status for the last game",
    "st_out": "Tonight: Out", "st_doubtful": "Tonight: Doubtful", "st_questionable": "Tonight: Questionable",
    "st_probable": "Tonight: Probable", "st_available": "Tonight: Available",
    "pd_reported": "Team had reported the day before", "pd_status": "Status the day before",
    "st_change": "Change since the day before", "upgraded": "Upgraded", "downgraded": "Downgraded",
    "rsn_injury": "Reason: injury", "rsn_illness": "Reason: illness", "rsn_rest": "Reason: rest or management",
    "rsn_other": "Reason: other", "rsn_severe": "Reason mentions surgery, tear or fracture",
    "rsn_mild": "Reason mentions soreness or management",
    "part_head": "Body part: head", "part_back": "Body part: back or neck", "part_knee": "Body part: knee",
    "part_ankle": "Body part: ankle", "part_foot": "Body part: foot or Achilles", "part_hip": "Body part: hip or core",
    "part_leg_muscle": "Body part: leg muscle", "part_lower_leg": "Body part: lower leg",
    "part_hand": "Body part: hand or wrist", "part_arm": "Body part: shoulder or arm",
    "part_other": "Body part: other", "days_since_same_part": "Days since same body part listed",
    "days_in_stint": "Days on the report in this stint", "other_stars_out": "Other stars Out tonight",
    "other_stars_quest": "Other stars Questionable tonight",
    "played_last": "Played the last game", "missed_row": "Games missed in a row", "streak": "Games since returning",
    "min_7d": "Minutes, last 7 days", "min_14d": "Minutes, last 14 days", "mpg_season": "Season minutes per game",
    "mpg10": "Minutes per game, last 10", "last_min": "Minutes in the last game",
    "min_drop": "Minutes change in the last game", "sharp_drop": "Sharp minutes drop last game",
    "player_rest": "Days since he last played", "share_season": "Share of season games played",
    "share_recent": "Share of the team's last 20 games played", "durability": "Durability rating",
    "b2b": "Second night of a back-to-back", "b2b_first": "First night of a back-to-back", "home": "Home game",
    "b2b_road": "Second night, on the road", "three_in_four": "Third game in four nights",
    "four_in_six": "Fourth game in six nights", "team_rest": "Team days of rest", "miles_home": "Miles from home arena",
    "miles_last": "Miles since the last game", "zones_crossed": "Time zones crossed", "altitude": "Game at altitude",
    "altitude_visitor": "Visiting at altitude",
    "team_rest_rate": "Team's back-to-back rest rate last season", "conf_rank": "Conference standing",
    "win_pct": "Team win rate", "games_back_10": "Games behind tenth place", "national_tv": "National TV",
    "major_tv": "Major national TV", "to_65": "Games still needed for 65", "slack_65": "Games he can still miss for 65",
    "can_65": "65 games still reachable", "games_left": "Team games left",
    "other_stars_missed_last": "Other stars missed the last game", "clinched_6": "Clinched a top-six seed",
    "clinched_10": "Clinched the top ten", "eliminated_10": "Eliminated from the top ten",
    "lottery_pos": "Lottery position", "progress": "Share of season played", "late_losing": "Late and losing",
    "elo_edge": "Elo edge", "elo_abs": "Elo gap, either way", "team_code": "Team label",
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _asof(left: pd.DataFrame, timeline: pd.DataFrame, at: pd.Series, cols: list[str],
          by: str = "athlete_id") -> pd.DataFrame:
    """For every row of `left`, the last row of `timeline` (same `by`)
    strictly before `at`."""
    q = pd.DataFrame({by: left[by].to_numpy(), "t": _ns(at), "row": np.arange(len(left))}).sort_values("t")
    right = timeline[[by, "t"] + cols].assign(t=_ns(timeline["t"])).sort_values("t")
    got = pd.merge_asof(q, right, on="t", by=by, allow_exact_matches=False)
    return got.sort_values("row")[cols].reset_index(drop=True)


def _ns(times) -> np.ndarray:
    return pd.to_datetime(pd.Series(np.asarray(times))).to_numpy().astype("datetime64[ns]")


def zone(lon: float) -> int:
    """US time zone band from longitude: 0 Eastern, 1 Central, 2 Mountain, 3 Pacific."""
    return 0 if lon > -87.0 else 1 if lon > -101.0 else 2 if lon > -115.0 else 3


class Counter:
    """Counts of one player's dated events inside a window, for many rows
    at once: events and queries are turned into one sortable key each
    (player, then day), so a window is two binary searches."""

    def __init__(self, athlete: np.ndarray, day: np.ndarray):
        self.ids = {a: i for i, a in enumerate(np.unique(athlete))}
        key = self._key(athlete, day)
        self.order = np.argsort(key, kind="stable")
        self.key = key[self.order]

    def _key(self, athlete, day) -> np.ndarray:
        idx = np.array([self.ids.get(a, -1) for a in athlete], dtype=np.int64)
        return idx * 100_000 + np.asarray(day, dtype=np.int64)

    def prefix(self, weight: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(np.asarray(weight, float)[self.order])])

    def between(self, athlete, lo_day, hi_day, prefix: np.ndarray) -> np.ndarray:
        """Sum of the weight over events with lo_day <= day < hi_day."""
        lo = np.searchsorted(self.key, self._key(athlete, lo_day), side="left")
        hi = np.searchsorted(self.key, self._key(athlete, hi_day), side="left")
        known = np.array([a in self.ids for a in athlete])
        return np.where(known, prefix[hi] - prefix[lo], 0.0)


def _day(dates) -> np.ndarray:
    return (pd.to_datetime(pd.Series(dates)).dt.normalize() - pd.Timestamp("2000-01-01")).dt.days.to_numpy()


# --------------------------------------------------------------------------
# listings: one row per player per team game he was listed for
# --------------------------------------------------------------------------
def listings(lines: pd.DataFrame, tg: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Every (player, team game) the team listed in the last report before
    the cut-off, with the parsed reason, whether he then played, and how
    long the run of listed games had been going."""
    fin = lines[lines["status"].notna()].copy()
    fin = fin.merge(tg[["game_id", "team", "season", "date", "tip", "sched_no", "played"]], on=["game_id", "team"])
    parsed = fin["reason"].map(SD.parse_reason)
    fin["cat"], fin["part"] = parsed.str[0], parsed.str[1]
    fin["severe"], fin["mild"] = parsed.str[2], parsed.str[3]
    reg = box[(box["season_type"] == 2) & (box["minutes"] > 0)][["game_id", "athlete_id"]].assign(did_play=1.0)
    fin = fin.merge(reg, on=["game_id", "athlete_id"], how="left")
    fin["did_play"] = fin["did_play"].fillna(0.0).where(fin["played"])
    fin = fin.sort_values(["athlete_id", "tip"]).reset_index(drop=True)
    prev_team = fin.groupby("athlete_id")["team"].shift(1)
    prev_season = fin.groupby("athlete_id")["season"].shift(1)
    prev_no = fin.groupby("athlete_id")["sched_no"].shift(1)
    cont = (prev_team == fin["team"]) & (prev_season == fin["season"]) & (fin["sched_no"] - prev_no == 1)
    fin["stint_start"] = (~cont).astype(int)
    run = fin["stint_start"].cumsum()
    fin["run_len"] = fin.groupby(run).cumcount() + 1
    fin["run_start"] = fin.groupby(run)["date"].transform("min")
    return fin


def report_history(s: pd.DataFrame, lst: pd.DataFrame, starts: dict[int, pd.Timestamp]) -> pd.DataFrame:
    """Counts of earlier listings for each star row (strictly before the
    day of the game), and what the report said for his team's last game."""
    out = pd.DataFrame(index=s.index)
    c = Counter(lst["athlete_id"].to_numpy(), _day(lst["date"]))
    one = c.prefix(np.ones(len(lst)))
    is_out = c.prefix(lst["status"].isin(["Out", "Doubtful"]))
    is_q = c.prefix(lst["status"] == "Questionable")
    is_p = c.prefix(lst["status"].isin(["Probable", "Available"]))
    stint = c.prefix(lst["stint_start"])
    known = lst["did_play"].notna()
    played = c.prefix(lst["did_play"].fillna(0.0))
    counted = c.prefix(known)
    q_played = c.prefix(((lst["status"] == "Questionable") & (lst["did_play"] == 1)))
    q_counted = c.prefix(((lst["status"] == "Questionable") & known))

    a, d = s["athlete_id"].to_numpy(), _day(s["date"])
    far = pd.Timestamp("1990-01-01")
    this = _day(s["season"].map(starts))
    last = _day(s["season"].map(lambda y: starts.get(y - 1, far)))
    two = _day(s["season"].map(lambda y: starts.get(y - 2, starts.get(y - 1, far))))
    for w in WINDOWS:
        out[f"listed_{w}d"] = c.between(a, d - w, d, one)
    out["listed_season"] = c.between(a, this, d, one)
    out["listed_last_season"] = c.between(a, last, this, one)
    out["listed_2_seasons"] = c.between(a, two, this, one)
    out["out_30d"], out["quest_30d"], out["prob_30d"] = (c.between(a, d - 30, d, p) for p in (is_out, is_q, is_p))
    out["out_last_season"], out["quest_last_season"], out["prob_last_season"] = (
        c.between(a, last, this, p) for p in (is_out, is_q, is_p))
    out["stints_30d"] = c.between(a, d - 30, d, stint)
    out["stints_last_season"] = c.between(a, last, this, stint)
    out["stints_2_seasons"] = c.between(a, two, this, stint)
    n, n_q = c.between(a, last, d, counted), c.between(a, last, d, q_counted)
    out["listed_played_share"] = np.where(n > 0, c.between(a, last, d, played) / np.maximum(n, 1), np.nan)
    out["quest_played_share"] = np.where(n_q > 0, c.between(a, last, d, q_played) / np.maximum(n_q, 1), np.nan)
    # Seasons the report files do not reach are unknown, not zero.
    first = min(starts[y] for y in starts if y >= SD.REPORT_FIRST)
    no_last = (s["season"].map(lambda y: starts.get(y - 1, far)) < first).to_numpy()
    no_two = (s["season"].map(lambda y: starts.get(y - 2, far)) < first).to_numpy()
    for col in ("listed_last_season", "out_last_season", "quest_last_season", "prob_last_season", "stints_last_season"):
        out.loc[no_last, col] = np.nan
    for col in ("listed_2_seasons", "stints_2_seasons"):
        out.loc[no_two, col] = np.nan

    tl = lst[["athlete_id", "tip", "date"]].rename(columns={"tip": "t", "date": "last_listed"})
    seen = _asof(s, tl, s["date"], ["last_listed"])
    out["days_since_listed"] = (s["date"].to_numpy() - seen["last_listed"].to_numpy()) / np.timedelta64(1, "D")
    out["days_since_listed"] = out["days_since_listed"].clip(upper=CAP_DAYS)

    prev = lst[["athlete_id", "game_id", "status", "run_len", "run_start"]].rename(
        columns={"game_id": "prev_game", "status": "prev_status"})
    m = s[["athlete_id"]].assign(prev_game=s["prev_game"].fillna(-1).astype("int64")).merge(
        prev, on=["athlete_id", "prev_game"], how="left")
    out["listed_streak"] = m["run_len"].fillna(0).to_numpy()
    out["last_status"] = m["prev_status"].map(SD.STATUS_ORDER).fillna(SD.STATUS_ORDER["None"]).to_numpy()
    out.loc[s["prev_game"].isna().to_numpy(), "last_status"] = np.nan
    out["run_start"] = m["run_start"].to_numpy()
    return out


def tonight(s: pd.DataFrame, lines: pd.DataFrame, teams: pd.DataFrame, lst: pd.DataFrame,
            hist: pd.DataFrame) -> pd.DataFrame:
    """What the last report before the cut-off says about tonight."""
    m = s[["game_id", "team", "athlete_id", "date"]].merge(
        lines, on=["game_id", "team", "athlete_id"], how="left").merge(teams, on=["game_id", "team"], how="left")
    out = pd.DataFrame(index=s.index)
    status = m["status"].fillna("None")
    out["status"] = status.to_numpy()
    for name, col in STATUS_COLS.items():
        out[col] = (status == name).astype(int).to_numpy()
    out["st_ord"] = status.map(SD.STATUS_ORDER).to_numpy()
    reported = m["pd_submitted"].fillna(False).astype(bool).to_numpy()
    out["pd_reported"] = reported.astype(int)
    pd_ord = m["pd_status"].map(SD.STATUS_ORDER).fillna(SD.STATUS_ORDER["None"]).to_numpy(float)
    out["pd_status"] = np.where(reported, pd_ord, np.nan)
    out["st_change"] = np.where(reported, out["st_ord"] - pd_ord, np.nan)
    out["upgraded"] = (out["st_change"] > 0).astype(int)
    out["downgraded"] = (out["st_change"] < 0).astype(int)
    parsed = m["reason"].map(SD.parse_reason)
    cat, part = parsed.str[0].to_numpy(), parsed.str[1].to_numpy()
    listed = (status != "None").to_numpy()
    for c in ("injury", "illness", "rest", "other"):
        out[f"rsn_{c}"] = ((cat == c) & listed).astype(int)
    out["rsn_severe"] = (parsed.str[2].to_numpy() * listed).astype(int)
    out["rsn_mild"] = (parsed.str[3].to_numpy() * listed).astype(int)
    for p in SD.PART_NAMES:
        if p != "illness":
            out[f"part_{p}"] = ((part == p) & listed & np.isin(cat, ["injury", "rest"])).astype(int)
    out["reason_text"] = m["reason"].where(listed).to_numpy()
    out["body_part"] = np.where(listed, part, "none")

    # Days since the same body part was last listed, before the current run of listings began.
    start = pd.to_datetime(pd.Series(hist["run_start"].to_numpy())).fillna(pd.Series(s["date"].to_numpy()))
    named = listed & ~np.isin(part, ["none", "other"])
    ev = lst[~lst["part"].isin(["none", "other"])]
    keyed = ev.assign(who=ev["athlete_id"].astype(str) + "|" + ev["part"])[["who", "tip", "date"]]
    keyed = keyed.rename(columns={"tip": "t", "date": "same_part"})
    q = pd.DataFrame({"who": pd.Series(s["athlete_id"].to_numpy()).astype(str) + "|" + pd.Series(part)})
    same = _asof(q, keyed, start, ["same_part"], by="who")["same_part"].to_numpy()
    days = (s["date"].to_numpy() - same) / np.timedelta64(1, "D")
    out["days_since_same_part"] = np.where(named, np.minimum(days, CAP_DAYS), np.nan)
    out["days_in_stint"] = np.where(listed, (s["date"].to_numpy() - start.to_numpy()) / np.timedelta64(1, "D"), 0.0)

    key = s[["game_id", "team"]].assign(o=out["st_ord"].to_numpy() <= 1, q=out["st_ord"].to_numpy() == 2)
    tot = key.groupby(["game_id", "team"])[["o", "q"]].transform("sum")
    out["other_stars_out"] = (tot["o"] - key["o"]).to_numpy()
    out["other_stars_quest"] = (tot["q"] - key["q"]).to_numpy()
    return out


def eve_inputs(s: pd.DataFrame, lines: pd.DataFrame, teams: pd.DataFrame, lst: pd.DataFrame,
               hist: pd.DataFrame) -> pd.DataFrame:
    """The `EVE_INPUTS`: `tonight` run on an earlier report. `lines` and
    `teams` come from ``star_data.game_reports`` with the earlier cut-off;
    their day-before columns are blanked first, because "the last report
    of an earlier day" can be newer than a 10 PM cut-off."""
    lines = lines.assign(pd_status=np.nan, pd_reason=np.nan)
    teams = teams.assign(pd_submitted=False)
    now = tonight(s, lines, teams, lst, hist)
    filed = s[["game_id", "team"]].merge(teams[["game_id", "team", "final_submitted"]], on=["game_id", "team"],
                                         how="left")["final_submitted"]
    out = pd.DataFrame(index=s.index)
    out["ev_reported"] = filed.fillna(False).astype(bool).astype(int).to_numpy()
    out["ev_status"] = now["status"].to_numpy()
    for col in EVE_INPUTS[1:]:
        src = col[3:]
        out[col] = now[src if src in now.columns else f"st_{src}"].to_numpy()
    return out


# --------------------------------------------------------------------------
# player, workload, schedule, team
# --------------------------------------------------------------------------
def player_inputs(s: pd.DataFrame, base: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=s.index)
    b = s[["athlete_id"]].merge(base["bios"], on="athlete_id", how="left")
    out["age"] = ((s["date"].to_numpy() - b["birth"].to_numpy()) / np.timedelta64(1, "D")) / 365.25
    out["exp"] = (s["season"].to_numpy() - b["rookie_season"].to_numpy()).clip(min=0)
    out["value"], out["rank"] = s["value"].to_numpy(), s["rank"].to_numpy()

    ph = base["physical"].sort_values(["athlete_id", "season"])
    exact = s[["athlete_id", "season"]].merge(ph, on=["athlete_id", "season"], how="left")
    latest = ph.drop_duplicates("athlete_id", keep="last").drop(columns="season")
    fill = s[["athlete_id"]].merge(latest, on="athlete_id", how="left")
    for col in ("height", "weight"):
        out[col] = exact[col].fillna(fill[col]).to_numpy()
    pos = exact["position"].fillna(fill["position"]).fillna("").to_numpy()
    for p in ("G", "F", "C"):
        out[f"pos_{p.lower()}"] = (pos == p).astype(int)
    out["weight_per_inch"] = out["weight"] / out["height"]

    box = base["box"].sort_values(["athlete_id", "tip"])
    every = box[box["minutes"] > 0].copy()
    every["career_min"] = every.groupby("athlete_id")["minutes"].cumsum()
    every["t"] = every["tip"]
    out["career_min"] = _asof(s, every, s["tip"], ["career_min"])["career_min"].fillna(0.0).to_numpy()

    reg = every[every["season_type"] == 2].copy()
    change = reg["team"] != reg.groupby("athlete_id")["team"].shift(1)
    reg["stint_season"] = reg["season"].where(change).groupby(reg["athlete_id"]).ffill()
    reg["last_team"] = reg["team"]
    got = _asof(s, reg, s["tip"], ["last_team", "stint_season"])
    same = (got["last_team"].to_numpy() == s["team"].to_numpy())
    out["seasons_team"] = np.where(same, s["season"].to_numpy() - got["stint_season"].to_numpy(), 0.0)

    per = reg.groupby(["athlete_id", "season"]).size().rename("gp").reset_index()
    per["season"] += 1
    spine = base["spine"]
    length = (spine[spine["played"]].groupby("season").size() * 2 / spine.groupby("season")["home"].nunique())
    gp = s[["athlete_id", "season"]].merge(per, on=["athlete_id", "season"], how="left")["gp"].to_numpy()
    full = s["season"].map(lambda y: length.get(y - 1, np.nan)).to_numpy(float)
    missed = np.clip(full - np.nan_to_num(gp, nan=0.0), 0, None)
    out["missed_last"] = np.where(out["exp"].to_numpy() >= 1, missed, np.nan)
    return out


def durability_timeline(base: dict) -> pd.DataFrame:
    """Round 3's durability rating after each of a player's candidate
    games, on the settings round 3 tuned (``round3_data.json``)."""
    import json
    info = json.loads((data.ARTIFACTS / "round3_data.json").read_text())["durability"]
    box = base["box"][base["box"]["season_type"] == 2].rename(columns={"team": "team_display_name"})
    c = PM.candidates(base["spine"], box[["game_id", "athlete_id", "team_display_name", "minutes"]])
    b2b = pd.concat([base["sched"][["game_id", f"{side}_b2b"]].rename(columns={f"{side}_b2b": "b2b"}).assign(side=side)
                     for side in ("home", "away")])
    c = c.merge(b2b, on=["game_id", "side"], how="left")
    c = c.sort_values(["tip", "game_id", "team", "athlete_id"]).reset_index(drop=True)
    before = PM.durability(c["athlete_id"].to_numpy(), c["played"].to_numpy(), c["b2b"].to_numpy(),
                           info["k"], info["b2b_mult"])
    y = c["played"].to_numpy()
    step = np.minimum(1.0, info["k"] * np.where(c["b2b"].to_numpy() == 1, info["b2b_mult"], 1.0))
    after = np.where(np.isnan(y), before, before + step * (np.nan_to_num(y) - before))
    return pd.DataFrame({"athlete_id": c["athlete_id"], "t": c["tip"], "durability": after})


def workload(s: pd.DataFrame, base: dict, dur: pd.DataFrame | None = None) -> pd.DataFrame:
    out = pd.DataFrame(index=s.index)
    tg = base["tg"]
    box = base["box"]
    app = box[(box["season_type"] == 2) & (box["minutes"] > 0)].merge(
        tg[["game_id", "team", "gno"]], on=["game_id", "team"]).sort_values(["athlete_id", "tip"]).reset_index(drop=True)
    g = app.groupby("athlete_id")
    app["cum_min"] = g["minutes"].cumsum()
    app["mpg10"] = g["minutes"].transform(lambda v: v.rolling(10, min_periods=1).mean())
    app["prev10"] = g["minutes"].transform(lambda v: v.shift(1).rolling(10, min_periods=3).mean())
    sg = app.groupby(["athlete_id", "season"])
    app["season_gp"], app["season_min"] = sg.cumcount() + 1, sg["minutes"].cumsum()
    qualifies = (app["minutes"] >= 20).astype(int)
    near = ((app["minutes"] >= 15) & (app["minutes"] < 20)).astype(int)
    app["gp20"] = qualifies.groupby([app["athlete_id"], app["season"]]).cumsum()
    app["gp15"] = near.groupby([app["athlete_id"], app["season"]]).cumsum()
    cont = (g["team"].shift(1) == app["team"]) & (app["gno"] - g["gno"].shift(1) == 1)
    app["run"] = app.groupby((~cont).cumsum()).cumcount() + 1
    app["t"], app["last_t"], app["last_game"] = app["tip"], app["tip"], app["game_id"]
    app = app.rename(columns={"minutes": "last_min", "season": "last_season", "team": "last_team"})
    last = _asof(s, app, s["tip"], ["last_t", "last_game", "last_min", "mpg10", "prev10", "cum_min",
                                    "last_season", "season_gp", "season_min", "gp20", "gp15", "run", "last_team"])
    out["last_min"], out["mpg10"] = last["last_min"].to_numpy(), last["mpg10"].to_numpy()
    out["min_drop"] = (last["last_min"] - last["prev10"]).to_numpy()
    out["sharp_drop"] = (out["min_drop"] <= -8).astype(int)
    rest = (s["tip"].to_numpy() - last["last_t"].to_numpy()) / np.timedelta64(1, "D")
    out["player_rest"] = np.minimum(np.floor(rest), CAP_REST)
    for days in (7, 14):
        before = _asof(s, app, s["tip"] - pd.Timedelta(days=days), ["cum_min"])["cum_min"].fillna(0.0)
        out[f"min_{days}d"] = (last["cum_min"].fillna(0.0) - before).to_numpy()
    this = (last["last_season"].to_numpy() == s["season"].to_numpy())
    gp = np.where(this, last["season_gp"].to_numpy(), 0.0)
    out["mpg_season"] = np.where(gp > 0, last["season_min"].to_numpy() / np.maximum(gp, 1), np.nan)
    sgno = s["sgno"].to_numpy()
    out["share_season"] = np.where(sgno > 0, np.minimum(gp / np.maximum(sgno, 1), 1.0), np.nan)
    played_last = (last["last_game"].to_numpy() == s["prev_played"].to_numpy())
    out["played_last"] = played_last.astype(int)
    out["streak"] = np.where(played_last, np.minimum(last["run"].to_numpy(), PM.ROSTER_GAMES), 0.0)

    # Team games since he last played anywhere, and how many of the team's last 20 he played.
    tips = {team: grp["tip"].to_numpy() for team, grp in tg[tg["played"]].sort_values("tip").groupby("team")}
    since = np.empty(len(s))
    for i, (team, gno, lt) in enumerate(zip(s["team"].to_numpy(), s["gno"].to_numpy(), last["last_t"].to_numpy())):
        since[i] = gno if pd.isna(lt) else gno - np.searchsorted(tips[team], lt, side="right")
    out["missed_row"] = np.clip(since, 0, CAP_MISSED)
    team_ids = {t: i for i, t in enumerate(sorted(tg["team"].unique()))}
    c = Counter(app["athlete_id"].to_numpy() * 100 + app["last_team"].map(team_ids).to_numpy(), app["gno"].to_numpy())
    who = s["athlete_id"].to_numpy() * 100 + s["team"].map(team_ids).to_numpy()
    n = c.between(who, s["gno"].to_numpy() - RECENT_GAMES, s["gno"].to_numpy(), c.prefix(np.ones(len(app))))
    out["share_recent"] = n / np.maximum(np.minimum(s["gno"].to_numpy(), RECENT_GAMES), 1)

    # The 65-game awards rule: 20 minutes counts, and up to two games of 15 to 20.
    counted = np.where(this, last["gp20"].to_numpy() + np.minimum(last["gp15"].to_numpy(), 2), 0.0)
    in_force = (s["season"].to_numpy() >= RULE_65_FIRST)
    need = np.clip(65 - counted, 0, None)
    out["to_65"] = np.where(in_force, need, np.nan)
    out["slack_65"] = np.where(in_force, np.clip(s["games_left"].to_numpy() - need, -20, 82), np.nan)
    out["can_65"] = (in_force & (s["games_left"].to_numpy() >= need)).astype(int)

    if dur is None:
        dur = durability_timeline(base)
    out["durability"] = _asof(s, dur, s["tip"], ["durability"])["durability"].fillna(PM.DURABILITY_START).to_numpy()
    return out


def schedule_inputs(s: pd.DataFrame, base: dict) -> pd.DataFrame:
    tg = base["tg"].sort_values(["team", "tip"]).reset_index(drop=True)
    where = [data.venue({"neutral": n, "city": c, "home": (t if sd == "home" else o), "season": y})
             for n, c, t, o, sd, y in zip(tg["neutral"], tg["city"], tg["team"], tg["opp"], tg["side"], tg["season"])]
    tg["lat"], tg["lon"] = [w[0] for w in where], [w[1] for w in where]
    home = [data.arena(t, y) for t, y in zip(tg["team"], tg["season"])]
    tg["miles_home"] = [data.miles(h, w) for h, w in zip(home, where)]
    same = tg.groupby(["team", "season"])
    prev_lon = same["lon"].shift(1)
    start_lon = pd.Series([h[1] for h in home], index=tg.index)
    tg["zones_crossed"] = [abs(zone(a) - zone(b)) for a, b in zip(prev_lon.fillna(start_lon), tg["lon"])]
    day = _day(tg["date"])
    c = Counter(tg["team"].map({t: i for i, t in enumerate(sorted(tg["team"].unique()))}).to_numpy(), day)
    one = c.prefix(np.ones(len(tg)))
    key = tg["team"].map({t: i for i, t in enumerate(sorted(tg["team"].unique()))}).to_numpy()
    tg["three_in_four"] = (c.between(key, day - 3, day, one) >= 2).astype(int)
    tg["four_in_six"] = (c.between(key, day - 5, day, one) >= 3).astype(int)
    host = np.where(tg["side"] == "home", tg["team"], tg["opp"])
    tg["altitude"] = (np.isin(host, list(ALTITUDE)) & ~tg["neutral"].to_numpy()).astype(int)
    tg["altitude_visitor"] = (tg["altitude"].to_numpy() * (tg["side"] == "away").to_numpy()).astype(int)
    m = s[["game_id", "team"]].merge(tg[["game_id", "team", "miles_home", "zones_crossed", "three_in_four",
                                         "four_in_six", "altitude", "altitude_visitor"]],
                                     on=["game_id", "team"], how="left")
    out = m.drop(columns=["game_id", "team"])
    out.index = s.index
    out["b2b"], out["b2b_first"] = s["b2b"].to_numpy(), s["b2b_first"].to_numpy()
    out["home"] = ((s["side"] == "home") & ~s["neutral"].astype(bool)).astype(int).to_numpy()
    road = ((s["side"] == "away") & ~s["neutral"].astype(bool)).astype(int).to_numpy()
    out["b2b_road"] = out["b2b"].to_numpy() * road
    out["team_rest"], out["miles_last"] = s["team_rest"].to_numpy(), s["miles_last"].to_numpy()
    return out


def rest_rates(base: dict) -> pd.DataFrame:
    """team, season, team_rest_rate: of the players who logged 20 or more
    minutes on the first night of a back-to-back, the share who sat the
    second night. Measured over a whole season; used for the NEXT one."""
    tg = base["tg"]
    t = tg[tg["played"]].sort_values(["team", "tip"])
    prev_game = t.groupby(["team", "season"])["game_id"].shift(1)
    keep = (t["b2b"] == 1) & prev_game.notna()
    second = t[keep].assign(first_game=prev_game[keep].astype("int64"))
    box = base["box"][base["box"]["season_type"] == 2]
    first = box[box["minutes"] >= HEALTHY_MINUTES][["game_id", "team", "athlete_id"]].rename(
        columns={"game_id": "first_game"})
    rows = second[["game_id", "team", "season", "first_game"]].merge(first, on=["first_game", "team"])
    again = box[box["minutes"] > 0][["game_id", "athlete_id"]].assign(again=1.0)
    rows = rows.merge(again, on=["game_id", "athlete_id"], how="left")
    rate = (1 - rows["again"].fillna(0.0)).groupby([rows["team"], rows["season"]]).mean().rename("team_rest_rate")
    rate = rate.reset_index()
    rate["season"] += 1
    return rate


def standings(base: dict) -> pd.DataFrame:
    """game_id, team and where the team stood before the game: conference
    rank, games behind tenth, what it has clinched or lost, and its
    lottery position. Ties and tiebreakers are ignored, so "clinched" and
    "eliminated" are the plain arithmetic versions."""
    tg = base["tg"][base["tg"]["season"] >= SD.ROW_FIRST]
    rows = []
    for season, g in tg.groupby("season"):
        g = g.sort_values("tip")
        teams = sorted(g["team"].unique())
        east = np.array([t in EAST for t in teams])
        total = g.groupby("team")["game_id"].size().reindex(teams).to_numpy()
        pos = {t: i for i, t in enumerate(teams)}
        w, n = np.zeros(len(teams)), np.zeros(len(teams))
        for date, day in g.groupby("date", sort=True):
            left = total - n
            pct = np.where(n > 0, w / np.maximum(n, 1), 0.5)
            most = w + left
            league_low = pd.Series(pct).rank(method="min").to_numpy()
            for team, game in zip(day["team"], day["game_id"]):
                i = pos[team]
                conf = east == east[i]
                others = conf.copy(); others[i] = False
                rank = 1 + int((pct[conf] > pct[i]).sum())
                tenth = np.sort(w[conf] - (n[conf] - w[conf]))[::-1][min(9, conf.sum() - 1)]
                can_catch = int((most[others] >= w[i]).sum())
                ahead_for_good = int((w[others] > most[i]).sum())
                rows.append((game, team, rank if n[i] > 0 else np.nan,
                             ((tenth - (w[i] - (n[i] - w[i]))) / 2) if n[i] > 0 else np.nan,
                             int(can_catch <= 5), int(can_catch <= 9), int(ahead_for_good >= 10),
                             league_low[i] if (league_low[i] <= 14 and n[i] > 0) else 0.0))
            for team, won, played in zip(day["team"], day["team_margin"] > 0, day["played"]):
                if played:
                    w[pos[team]] += float(won); n[pos[team]] += 1
    return pd.DataFrame(rows, columns=["game_id", "team", "conf_rank", "games_back_10", "clinched_6",
                                       "clinched_10", "eliminated_10", "lottery_pos"])


def team_inputs(s: pd.DataFrame, base: dict, work: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=s.index)
    rate = s[["team", "season"]].merge(rest_rates(base), on=["team", "season"], how="left")
    out["team_rest_rate"] = rate["team_rest_rate"].to_numpy()
    st = s[["game_id", "team"]].merge(standings(base), on=["game_id", "team"], how="left")
    for col in ("conf_rank", "games_back_10", "clinched_6", "clinched_10", "eliminated_10", "lottery_pos"):
        out[col] = st[col].to_numpy()
    tv = s[["game_id"]].merge(base["tv"], on="game_id", how="left")
    out["national_tv"], out["major_tv"] = tv["national_tv"].fillna(0).to_numpy(), tv["major_tv"].fillna(0).to_numpy()
    out["win_pct"] = s["win_pct"].to_numpy()
    out["games_left"] = s["games_left"].to_numpy()
    for col in ("to_65", "slack_65", "can_65"):
        out[col] = work[col].to_numpy()
    out["progress"] = (s["sgno"] / s["season_games"]).clip(upper=1.0).to_numpy()
    out["late_losing"] = out["progress"] * (0.5 - s["win_pct"].fillna(0.5).to_numpy())
    out["elo_edge"] = (s["elo"] - s["opp_elo"]).to_numpy()
    out["elo_abs"] = np.abs(out["elo_edge"])
    key = s[["game_id", "team"]].assign(m=1 - work["played_last"].to_numpy())
    out["other_stars_missed_last"] = (key.groupby(["game_id", "team"])["m"].transform("sum") - key["m"]).to_numpy()
    out[TEAM_LABEL] = s["team"].map({t: i for i, t in enumerate(sorted(data.ARENAS))}).to_numpy()
    return out


# --------------------------------------------------------------------------
# everything together
# --------------------------------------------------------------------------
def build(stars: pd.DataFrame, base: dict, lines: pd.DataFrame, teams: pd.DataFrame,
          dur: pd.DataFrame | None = None,
          eve: tuple[pd.DataFrame, pd.DataFrame] | None = None) -> pd.DataFrame:
    """The star rows with every input attached, one column each. With
    `eve` (the lines and teams of an earlier report, round 6) the
    `EVE_INPUTS` are attached as well."""
    tg = base["tg"].sort_values(["team", "tip"]).reset_index(drop=True)
    tg["prev_game"] = tg.groupby("team")["game_id"].shift(1)
    done = tg["game_id"].where(tg["played"])
    tg["prev_played"] = done.groupby(tg["team"]).shift(1).groupby(tg["team"]).ffill()
    s = stars.drop(columns=[c for c in ("season", "date", "tip", "opp", "side", "played_game") if c in stars.columns])
    s = s.merge(tg.drop(columns=["played"]), on=["game_id", "team"], how="left").reset_index(drop=True)
    lst = listings(lines, tg, base["box"])
    hist = report_history(s, lst, base["starts"])
    now = tonight(s, lines, teams, lst, hist)
    work = workload(s, base, dur)
    parts = [player_inputs(s, base), hist.drop(columns=["run_start"]), now,
             work.drop(columns=["to_65", "slack_65", "can_65"]), schedule_inputs(s, base),
             team_inputs(s, base, work)]
    if eve is not None:
        parts.append(eve_inputs(s, eve[0], eve[1], lst, hist))
    keep = ["game_id", "season", "date", "tip", "team", "opp", "side", "athlete_id", "played", "seen", "rated"]
    out = pd.concat([s[keep]] + parts, axis=1)
    out["week"] = PM.week_of(out["date"])
    missing = [c for c in ALL_INPUTS + [TEAM_LABEL] if c not in out.columns]
    assert not missing, missing
    return out.sort_values(["tip", "game_id", "team", "rank"]).reset_index(drop=True)
