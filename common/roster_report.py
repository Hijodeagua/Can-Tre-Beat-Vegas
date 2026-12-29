"""Weekly roster report: `reports/roster_tracker/latest.md`.

    python -m common.roster_report

Reads the two committed tracker tables and lists this week's games by how
far apart the opponents are: linemen out, best players out, and the biggest
rookie or freshman roles. The NFL daily workflow writes it, so the college
part is as fresh as the last college run; each part carries its own time.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from common import roster_tracker as rt

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "reports" / "roster_tracker" / "latest.md"
NFL_CSV = REPO_ROOT / "data" / "nfl" / "roster_tracker.csv"
CFB_CSV = REPO_ROOT / "data" / "college_football" / "roster_tracker.csv"
TOP = 20


def this_week(table: pd.DataFrame, now: pd.Timestamp, whole_week: bool) -> pd.DataFrame:
    """Rows for the week being played: every game of the first week with a
    kickoff still ahead (`whole_week`), or just the games ahead."""
    t = table.assign(ko=pd.to_datetime(table["kickoff"], utc=True))
    ahead = t[t["ko"] > now]
    if ahead.empty or not whole_week:
        return ahead
    first = ahead.sort_values("ko").iloc[0]
    return t[(t["season"] == first["season"]) & (t["week"] == first["week"])]


def pairs(rows: pd.DataFrame) -> list[tuple[pd.Series, pd.Series]]:
    out = []
    for _, g in rows.groupby("game_id"):
        if len(g) == 2:
            out.append((g.iloc[0], g.iloc[1]))
    return out


def _cell(v, kind: str) -> str:
    if v is None or pd.isna(v):
        return "unknown"
    return f"{v:.0%}" if kind == "pct" else f"{v:g}"


def gap_table(rows: pd.DataFrame, value: str, names: str | None, kind: str, title: str,
              note: str) -> list[str]:
    """One section: games where either side has something to show, sorted by
    the gap. A game with one side unknown goes last, never as a zero gap."""
    games = []
    for a, b in pairs(rows):
        va, vb = a[value], b[value]
        if pd.isna(va) and pd.isna(vb) or (max(va if va == va else 0, vb if vb == vb else 0) == 0
                                           and va == va and vb == vb):
            continue
        both = va == va and vb == vb
        if both and vb > va:
            a, b, va, vb = b, a, vb, va
        gap = abs(va - vb) if both else -1.0
        games.append((gap, a, b))
    lines = [f"### {title}", "", note, ""]
    if not games:
        return lines + ["Nothing to show for these games.", ""]
    games.sort(key=lambda x: (-x[0], x[1]["team"]))
    head = ["Team", "", "Opponent", "", "Gap"] + (["Who"] if names else [])
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for gap, a, b in games[:TOP]:
        cells = [a["team"], _cell(a[value], kind), b["team"], _cell(b[value], kind),
                 "unknown" if gap < 0 else _cell(gap, kind)]
        if names:
            who = [f"{r['team']}: {r[names]}" for r in (a, b) if isinstance(r[names], str) and r[names]]
            cells.append("<br>".join(who))
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    if len(games) > TOP:
        lines.append(f"\n{len(games) - TOP} more games with smaller gaps are in the data file.")
    return lines + [""]


def section(name: str, rows: pd.DataFrame, parts: list[tuple]) -> list[str]:
    if rows.empty:
        return [f"## {name}", "", "No games ahead.", ""]
    live = rows[rows["as_of_basis"] == rt.LIVE]
    stamp = (live if len(live) else rows)["as_of"].max()
    blank = sorted(rows.loc[~rows["source_ok"].astype(bool), "team"].unique())
    lines = [f"## {name}", "", f"{rows['game_id'].nunique()} games. Data as of {stamp}.", ""]
    if blank:
        shown = "all teams" if len(blank) == rows["team"].nunique() else ", ".join(blank)
        lines += [f"Incomplete, so treat as unknown and not as healthy: {shown}.", ""]
    for p in parts:
        lines += gap_table(rows, *p)
    return lines


def reserve_note(rows: pd.DataFrame, players: pd.DataFrame | None) -> list[str]:
    """Before the injury report is filed, the reserve lists still count."""
    if players is None or rows.empty:
        return []
    waiting = rows[rows["ol_out"].isna()][["season", "week", "team"]]
    p = players.merge(waiting, on=["season", "week", "team"])
    p = p[p["out"].astype(str).str.lower().eq("true")].drop_duplicates(["team", "player_id"])
    if p.empty:
        return []
    who = [f"- {t}: {', '.join(g['name'])}" for t, g in p.groupby("team")]
    return ["### Already on a reserve list", "", "These teams have not filed a final report yet.", ""] + who + [""]


def biggest_roles(rows: pd.DataFrame, players: pd.DataFrame | None, role: str, by: str,
                  title: str, note: str, show) -> list[str]:
    """The TOP / 2 players in `role` on this week's teams, by name."""
    if players is None or rows.empty:
        return []
    keys = [k for k in ("game_id", "season", "week", "team") if k in players]
    p = players[players["role"] == role].merge(rows[keys].drop_duplicates(), on=keys)
    p = p.dropna(subset=[by]).sort_values([by, "player_id"], ascending=[False, True])
    p = p.drop_duplicates(["team", "player_id"]).head(TOP // 2)
    if p.empty:
        return []
    return [f"### {title}", "", note, ""] + [f"- {r.name_} ({r.team}, {r.pos}): {show(getattr(r, by))}"
                                             for r in p.rename(columns={"name": "name_"}).itertuples()] + [""]


def render(nfl: pd.DataFrame, cfb: pd.DataFrame, now: pd.Timestamp,
           nfl_players: pd.DataFrame | None = None, cfb_players: pd.DataFrame | None = None) -> str:
    n, c = this_week(nfl, now, True), this_week(cfb, now, False)
    label = f"NFL week {int(n.iloc[0]['week'])}" if len(n) else "NFL"
    lines = ["# Roster tracker", "", "Tracking only. No live pick uses these numbers.", ""]
    lines += section(label, n, [
        ("ol_out", "ol_out_names", "n", "Regular linemen out",
         "Out, Doubtful or on a reserve list, from the five who played most over the last three games."),
        ("stars_out", "stars_out_names", "n", "Best players out", "From each team's top five."),
        ("young_snap_share", None, "pct", "Rookie snap share", "Share of offensive and defensive snaps, last three games."),
    ]) + biggest_roles(n, nfl_players, "ROOKIE", "value", "Biggest rookie roles",
                       "Average share of the team's snaps, last three games.", "{:.0%}".format) \
        + reserve_note(n, nfl_players)
    lines += section("College football", c, [
        ("ol_out", "ol_out_names", "n", "Regular linemen who missed the last game",
         "There is no public college injury report in the data. Starter lists are missing for many games."),
        ("stars_out", "stars_out_names", "n", "Best players who missed the last game",
         "Quarterbacks, runners and receivers with no touch last game. Could be injury, benching or an opt-out."),
        ("fr_starters", None, "n", "Freshman starters", "In the last game, redshirt freshmen included."),
        ("fr_touch_share", None, "pct", "True freshman share of touches", "Last three games."),
    ]) + biggest_roles(c, cfb_players, "FR_STARTER", "grade", "Top-rated freshman starters",
                       "247Sports recruiting grade, for freshmen who started the last game.", "{:.1f}".format)
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    now = rt.utc_now()
    nfl, cfb = pd.read_csv(NFL_CSV), pd.read_csv(CFB_CSV, low_memory=False)
    players = []
    for csv, table in ((NFL_CSV, nfl), (CFB_CSV, cfb)):
        path = csv.parent / "roster_tracker_players" / f"{int(table['season'].max())}.csv"
        players.append(pd.read_csv(path, low_memory=False) if path.exists() else None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(nfl, cfb, now, *players), encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
