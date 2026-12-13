"""
Pre-game features for the NBA model, beyond the two Elo ratings.

Three families, each known before tip-off:

**Schedule and travel** (from the spine alone). Per side: days of rest,
back-to-back flag, games in the previous six days, miles flown since the
previous game, miles flown in the last seven days. Plus `away_b2b_road`,
the second night of a back-to-back played on the road - the one schedule
spot the injury research Tom Haberstroh reported on (Teramoto et al.)
singles out.

**Roster.** Per side: veterans on the roster (players with `VETERAN_YEARS`
or more seasons of experience) and All-Stars on the roster (players who
appeared in the previous season's All-Star game - last season's, so the
count is fixed before the season starts and cannot leak).

**Availability.** Per side: how much of the rotation, and how many of
those All-Stars, are expected to play. A player's chance of playing comes
from `PlayModel`, a small logistic model of "did he play" on the last
official NBA injury-report status before the cut-off (Out, Doubtful,
Questionable, Probable, Available, or not listed), whether it is the
second night of a back-to-back, his experience, whether he is an
All-Star, and his recent minutes. It is fitted on earlier seasons only.

A team's roster for a game is built without looking at that game: the
players in its recent box scores (the previous `ROSTER_WINDOW` games,
reaching into last season's final games for the first `CARRY_GAMES` of a
new one) plus anyone the team listed on that game's injury report.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nba.model import data

REST_CAP = 7
VETERAN_YEARS = 8
ROSTER_WINDOW = 10          # team games of box scores that define the roster
CARRY_GAMES = 5             # games into a season that last season's roster still counts
MPG_WINDOW = 10             # a player's recent games played, for his minutes
ROTATION = 8                # players whose availability is weighed
REPORT_CUTOFF_MIN = 60      # use the last injury report at least this long before tip
STATUSES = ["Out", "Doubtful", "Questionable", "Probable", "Available"]


# --------------------------------------------------------------------------
# schedule and travel
# --------------------------------------------------------------------------
def schedule_features(spine: pd.DataFrame) -> pd.DataFrame:
    """Rest, density and travel for both sides of every game in the spine
    (played or not), computed in schedule order within each season."""
    last: dict[tuple[int, str], dict] = {}
    rows = []
    for g in spine.itertuples(index=False):
        here = data.venue({"neutral": g.neutral, "city": g.city, "home": g.home,
                           "season": g.season})
        row = {"game_id": g.game_id}
        for side, team in (("home", g.home), ("away", g.away)):
            st = last.get((g.season, team))
            if st is None:
                # Season opener: rested, and travelling from home.
                st = {"date": None, "loc": data.arena(team, g.season), "legs": deque()}
                last[(g.season, team)] = st
            days = REST_CAP if st["date"] is None else min(REST_CAP, (g.date - st["date"]).days)
            leg = data.miles(st["loc"], here)
            recent = [(d, m) for d, m in st["legs"] if (g.date - d).days <= 6]
            row[f"{side}_rest"] = days
            row[f"{side}_b2b"] = int(days == 1)
            row[f"{side}_games_6d"] = len(recent)
            row[f"{side}_miles"] = round(leg, 1)
            row[f"{side}_miles_7d"] = round(leg + sum(m for _, m in recent), 1)
            st["legs"] = deque(recent + [(g.date, leg)])
            st["date"], st["loc"] = g.date, here
        row["away_b2b_road"] = int(row["away_b2b"] == 1 and not g.neutral)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# who is on the team, and what the injury report said
# --------------------------------------------------------------------------
def experience(rosters: dict[int, pd.DataFrame]) -> dict[tuple[int, int], float]:
    """{(season, ESPN athlete id): years of experience}."""
    out = {}
    for season, df in rosters.items():
        if df is None:
            continue
        ids = pd.to_numeric(df["athlete_id"], errors="coerce")
        yrs = pd.to_numeric(df["experience_years"], errors="coerce")
        for a, y in zip(ids, yrs):
            if pd.notna(a) and pd.notna(y):
                out[(season, int(a))] = float(y)
    return out


def id_map(crosswalks: dict[int, pd.DataFrame]) -> dict[tuple[int, int], int]:
    """{(season, NBA person id): ESPN athlete id}."""
    out = {}
    for season, df in crosswalks.items():
        if df is None:
            continue
        nba = pd.to_numeric(df["nba_player_id"], errors="coerce")
        espn = pd.to_numeric(df["espn_athlete_id"], errors="coerce")
        for n, e in zip(nba, espn):
            if pd.notna(n) and pd.notna(e):
                out[(season, int(n))] = int(e)
    return out


def last_reports(reports: pd.DataFrame, spine: pd.DataFrame,
                 ids: dict[tuple[int, int], int],
                 cutoff: pd.Series | None = None) -> dict[tuple[int, str], dict[int, str]]:
    """{(game_id, team): {ESPN athlete id: status}} from the last official
    injury report published at least REPORT_CUTOFF_MIN before tip-off.
    Reports are joined to games on (eastern date, team name).

    `cutoff` (round 6) replaces the hour-before-tip rule with a time per
    game: a Series of eastern timestamps aligned with `spine`. A report
    published after a game's time is not read for it; a game whose time
    is blank reads no report at all. The default is unchanged."""
    r = reports[reports["current_status"].isin(STATUSES) & reports["person_id"].notna()].copy()
    r["team"] = r["team"].map(data.team_name)
    r["date"] = pd.to_datetime(r["game_date"]).dt.normalize()
    spine = spine.assign(cut=(spine["tip"] - pd.Timedelta(minutes=REPORT_CUTOFF_MIN)) if cutoff is None
                         else pd.to_datetime(pd.Series(np.asarray(cutoff), index=spine.index)))
    games = pd.concat([
        spine[["game_id", "season", "date", "tip", "cut", "home"]].rename(columns={"home": "team"}),
        spine[["game_id", "season", "date", "tip", "cut", "away"]].rename(columns={"away": "team"}),
    ])
    r = r.merge(games, on=["date", "team"], how="inner", suffixes=("_report", ""))
    r = r[r["report_datetime"] <= r["cut"]]
    # The newest qualifying report per team-game, then each player's line in it.
    newest = r.groupby(["game_id", "team"])["report_datetime"].transform("max")
    r = r[r["report_datetime"] == newest]
    out: dict[tuple[int, str], dict[int, str]] = defaultdict(dict)
    for g, team, season, person, status in zip(r["game_id"], r["team"], r["season"],
                                               r["person_id"], r["current_status"]):
        athlete = ids.get((int(season), int(person)))
        if athlete is not None:
            out[(int(g), team)][athlete] = status
    return out


def player_games(box: pd.DataFrame, spine: pd.DataFrame) -> pd.DataFrame:
    """Box-score lines for spine games: game, team, athlete, minutes."""
    b = box[box["athlete_id"].notna()].copy()
    b["game_id"] = b["game_id"].astype("int64")
    b["team"] = b["team_display_name"].map(data.team_name)
    b = b.merge(spine[["game_id", "season", "tip"]], on="game_id", suffixes=("_box", ""))
    b["athlete_id"] = b["athlete_id"].astype(int)
    b["minutes"] = pd.to_numeric(b["minutes"], errors="coerce").fillna(0.0)
    return b[["game_id", "season", "tip", "team", "athlete_id", "minutes"]]


def candidates(spine: pd.DataFrame, pg: pd.DataFrame,
               reports: dict[tuple[int, str], dict[int, str]],
               exp: dict[tuple[int, int], float], stars: dict[int, set[int]],
               sched: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, team, player on that team's pre-game roster):
    his injury-report status, recent minutes, experience, All-Star flag,
    the schedule spot, and - for played games - whether he played.

    Walks the spine once in order, so every value on a row is built from
    games strictly before it."""
    by_game: dict[tuple[int, str], list[tuple[int, float]]] = defaultdict(list)
    for g, team, a, m in zip(pg["game_id"], pg["team"], pg["athlete_id"], pg["minutes"]):
        by_game[(int(g), team)].append((int(a), float(m)))
    b2b = {(int(g), side): int(v) for side in ("home", "away")
           for g, v in zip(sched["game_id"], sched[f"{side}_b2b"])}

    # Each team's last ROSTER_WINDOW box scores as (season, athlete ids).
    window: dict[str, deque] = defaultdict(lambda: deque(maxlen=ROSTER_WINDOW))
    games_this_season: dict[tuple[int, str], int] = defaultdict(int)
    recent_minutes: dict[int, deque] = defaultdict(lambda: deque(maxlen=MPG_WINDOW))
    current_team: dict[int, str] = {}
    rows = []
    for g in spine.itertuples(index=False):
        for side, team in (("home", g.home), ("away", g.away)):
            # Last season's box scores only count for the first CARRY_GAMES
            # games of a new one; after that the roster is this season's.
            carry = games_this_season[(g.season, team)] < CARRY_GAMES
            roster = {a for season, ids in window[team] if season == g.season or carry
                      for a in ids if current_team.get(a) == team}
            listed = reports.get((g.game_id, team), {})
            roster |= set(listed)
            line = dict(by_game.get((g.game_id, team), []))
            for a in roster:
                mins = recent_minutes[a]
                rows.append({
                    "game_id": g.game_id, "season": g.season, "team": team, "side": side,
                    "athlete_id": a,
                    "status": listed.get(a, "None"),
                    "mpg": float(np.mean(mins)) if mins else 0.0,
                    "exp": exp.get((g.season, a), np.nan),
                    "all_star": int(a in stars.get(g.season - 1, ())),
                    "b2b": b2b.get((g.game_id, side), 0),
                    "road": int(side == "away" and not g.neutral),
                    "played": (float(line.get(a, 0.0) > 0) if g.played else np.nan),
                })
        if not g.played:
            continue
        for team in (g.home, g.away):
            line = by_game.get((g.game_id, team), [])
            window[team].append((g.season, {a for a, _ in line}))
            games_this_season[(g.season, team)] += 1
            for a, m in line:
                current_team[a] = team
                if m > 0:
                    recent_minutes[a].append(m)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# likelihood of playing
# --------------------------------------------------------------------------
PLAY_FEATURES = ([f"st_{s}" for s in STATUSES]
                 + ["b2b", "road", "b2b_road", "mpg", "veteran", "all_star", "b2b_veteran",
                    "b2b_all_star"])


def play_design(c: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame({f"st_{s}": (c["status"] == s).astype(int) for s in STATUSES})
    x["b2b"], x["road"] = c["b2b"].to_numpy(), c["road"].to_numpy()
    x["b2b_road"] = x["b2b"] * x["road"]
    x["mpg"] = c["mpg"].to_numpy()
    x["veteran"] = (c["exp"].fillna(0) >= VETERAN_YEARS).astype(int).to_numpy()
    x["all_star"] = c["all_star"].to_numpy()
    # Rest nights are a veteran's and a star's privilege: let the model say so.
    x["b2b_veteran"] = x["b2b"] * x["veteran"]
    x["b2b_all_star"] = x["b2b"] * x["all_star"]
    return x[PLAY_FEATURES]


@dataclass
class PlayModel:
    """P(a rostered player plays tonight), fitted on past seasons."""
    clf: object

    @classmethod
    def fit(cls, c: pd.DataFrame) -> "PlayModel":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        known = c[c["played"].notna()]
        clf = Pipeline([("scale", StandardScaler()),
                        ("clf", LogisticRegression(C=1.0, max_iter=2000))])
        clf.fit(play_design(known), known["played"].astype(int))
        return cls(clf)

    def predict(self, c: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(play_design(c))[:, 1]

    def coefficients(self) -> dict[str, float]:
        return dict(zip(PLAY_FEATURES, self.clf.named_steps["clf"].coef_[0].round(3)))


def status_table(c: pd.DataFrame) -> pd.DataFrame:
    """How often players actually played, by last-report status, for
    rotation players (15+ recent minutes) - the plain-language version of
    the play model."""
    k = c[c["played"].notna() & (c["mpg"] >= 15)]
    t = k.groupby("status")["played"].agg(["mean", "size"]).rename(
        columns={"mean": "played_share", "size": "n"})
    order = ["None"] + STATUSES[::-1]
    return t.reindex([s for s in order if s in t.index])


# --------------------------------------------------------------------------
# team-level roster and availability features
# --------------------------------------------------------------------------
def team_features(c: pd.DataFrame, p_play: np.ndarray) -> pd.DataFrame:
    """Collapse the candidate rows to one row per game with home_/away_
    columns: veterans, All-Stars, expected All-Stars playing, and the
    share of the rotation's minutes expected to be available."""
    c = c.assign(p=p_play, veteran=(c["exp"].fillna(0) >= VETERAN_YEARS).astype(int))
    out: dict[int, dict] = defaultdict(dict)
    for (game, side), g in c.groupby(["game_id", "side"], sort=False):
        rotation = g.nlargest(ROTATION, "mpg")
        weight = rotation["mpg"].sum()
        stars = g[g["all_star"] == 1]
        row = out[int(game)]
        row[f"{side}_veterans"] = int(g["veteran"].sum())
        row[f"{side}_all_stars"] = int(len(stars))
        row[f"{side}_all_stars_exp"] = float(stars["p"].sum())
        row[f"{side}_avail"] = (float((rotation["mpg"] * rotation["p"]).sum() / weight)
                                if weight > 0 else np.nan)
    df = pd.DataFrame.from_dict(out, orient="index")
    df.index.name = "game_id"
    return df.reset_index()
