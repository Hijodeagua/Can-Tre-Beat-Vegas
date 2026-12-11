"""Time and peak memory of every sport's season simulation, at several sizes.

    python -m data_jobs.sim_benchmark --sport nba [--sizes 10000,50000,100000,250000]
    python -m data_jobs.sim_benchmark --report        # docs/SIMULATION_SIZES.md from the saved numbers

One process per sport: the sport's state is built once, then each size
is run in a forked child, so a size's peak memory is that child's own
high-water mark and nothing a larger or earlier size left behind. The
child reports the wall time of the simulation call alone and its peak
resident memory; the memory the simulation added is that peak minus the
resident memory just before the call.

Each sport is timed on the work its pipeline actually does in a run: the
soccer number is all five league simulations together, with the MLS and
Champions League forecasts timed on their own. Where a season is over
(college football's regular season, baseball) the state is wound back to
a date with a full workload, named in the output.

Results go to `docs/simulation_benchmark.json`; nothing else is written.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "docs" / "simulation_benchmark.json"
OUT_MD = REPO_ROOT / "docs" / "SIMULATION_SIZES.md"
SIZES = [10_000, 50_000, 100_000, 250_000]
BUDGET_SECONDS = 300          # a sport's whole pipeline step must stay inside this on a GitHub runner
TARGET = 100_000
# How long each sport's "Run daily pipeline" step took on GitHub in its
# latest scheduled run before these sizes changed (the Actions API,
# 2026-12-07 and 08), and the sizes it ran at. That time already holds a
# simulation of the old size, so what is left of the five minutes is what
# the simulations may ADD. This machine is taken to be no faster than a
# runner: the NBA step takes 58 seconds there and about three minutes
# here, so a time measured here is a safe one. The baseball pipeline
# fails at its first step out of season, so it has no step time: its
# simulation is small enough for that not to matter.
STEP_ON_GITHUB = {"nba": 58, "nfl": 55, "cfb": 81, "soccer": 217, "mlb": 60}
OLD_SIZES = {("nba", "season"): 10_000, ("nba", "NBA Cup"): 10_000, ("nfl", "season"): 10_000,
             ("nfl", "season, from week 1"): 10_000, ("cfb", "season, from week 1"): 10_000,
             ("soccer", "leagues"): 30_000, ("soccer", "leagues, from opening day"): 30_000,
             ("soccer", "MLS forecast"): 20_000, ("soccer", "MLS forecast, a month in"): 20_000,
             ("soccer", "Champions League forecast"): 10_000, ("mlb", "season, from opening day"): 2_000}
# A simulation is sized on the heaviest workload it ever has (the start of
# a season), not on today's. Heaviest -> the same step as it ran today,
# which is the one whose time is inside the GitHub step time above.
TODAY_OF = {("nfl", "season, from week 1"): "season", ("soccer", "leagues, from opening day"): "leagues",
            ("soccer", "MLS forecast, a month in"): "MLS forecast"}


def _rss_mb() -> float:
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6


def measure(fn, n: int, limit: float | None = None) -> dict:
    """Run `fn(n)` in a forked child; {seconds, peak_mb, base_mb}."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            base = _rss_mb()
            t0 = time.perf_counter()
            fn(n)
            out = {"sims": n, "seconds": round(time.perf_counter() - t0, 2), "base_mb": round(base),
                   "peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
        except BaseException as exc:  # noqa: BLE001 - the parent reports it
            out = {"sims": n, "error": f"{type(exc).__name__}: {exc}"}
        os.write(w, json.dumps(out).encode())
        os._exit(0)
    os.close(w)
    data = b""
    while chunk := os.read(r, 65536):
        data += chunk
    os.waitpid(pid, 0)
    out = json.loads(data) if data else {"sims": n, "error": "the child died (out of memory?)"}
    if "peak_mb" in out:
        out["added_mb"] = max(0, out["peak_mb"] - out["base_mb"])
    return out


def run_sizes(name: str, fn, sizes: list[int], note: str = "", per_sim: bool = False) -> dict:
    """Time `fn` at each size. A simulation that loops over replays in
    Python (`per_sim`) is linear in the size, so a size that would take
    longer than the whole five-minute budget on its own is extrapolated
    from the ones before it, not run."""
    rows, rate = [], None
    for n in sizes:
        if per_sim and rate is not None and rate * n > BUDGET_SECONDS:
            rows.append({"sims": n, "seconds": round(rate * n, 1), "extrapolated": True})
            print(f"  {name:28s} {n:>8,}  ~{rate * n:7.1f}s (extrapolated)", flush=True)
            continue
        row = measure(fn, n)
        rows.append(row)
        if "seconds" in row:
            rate = row["seconds"] / n
            print(f"  {name:28s} {n:>8,}  {row['seconds']:7.1f}s  peak {row['peak_mb']:>6,} MB "
                  f"(+{row['added_mb']:,})", flush=True)
        else:
            print(f"  {name:28s} {n:>8,}  {row['error']}", flush=True)
    return {"step": name, "note": note, "rows": rows}


# --------------------------------------------------------------------------
# one function per sport: [(step name, fn(n_sims), note, per_sim)]
# --------------------------------------------------------------------------
def nba_steps() -> list[tuple]:
    from types import SimpleNamespace

    from nba.daily import cup, simulate, sources
    from nba.daily.config import CACHE
    from nba.daily.state import current_ratings
    from nba.model import data
    from nba.model import forest as FO
    day = time.strftime("%Y-%m-%d")
    season = sources.season_of(day)
    raw = sources.as_of(sources.load_release(CACHE, season), day)
    spine = data.build_spine(raw["schedule"])
    params = FO.elo_params()
    ratings = current_ratings(spine, params, season)
    left = int((~spine[spine["season"] == season]["played"]).sum())
    state = SimpleNamespace(spine=spine, elo_params=params, ratings=ratings, season=season, run_date=day,
                            schedule=raw["schedule"][raw["schedule"]["season"] == season], use_forest=False,
                            model=None)
    return [("season", lambda n: simulate.simulate(spine, params, ratings, season, n, as_of=day),
             f"{left} games left as of {day}, then the play-in and four rounds", False),
            ("NBA Cup", lambda n: cup.simulate_state(state, None, n), "the knockout rounds", False)]


def nfl_steps() -> list[tuple]:
    from NFL.daily import simulate
    from NFL.daily.state import build_state
    day = time.strftime("%Y-%m-%d")
    state = build_state(run_date=day)
    g = state.games[(state.games["season"] == state.season) & (state.games["game_type"] == "REG")]
    left = int((~g["completed"].astype(bool)).sum())
    early = build_state(run_date=f"{state.season}-09-01")
    return [("season", lambda n: simulate.simulate_season(state, n_sims=n, as_of=day),
             f"{left} regular-season games left as of {day}, then the bracket", False),
            ("season, from week 1", lambda n: simulate.simulate_season(early, n_sims=n, as_of=f"{state.season}-09-01"),
             "all 272 games: the most a run ever does", False)]


def cfb_steps() -> list[tuple]:
    from CFB.daily import simulate
    from CFB.daily.state import build_state
    season = int(time.strftime("%Y"))
    day = f"{season}-09-01"
    state = build_state(run_date=day)
    g = state.games[state.games["season"] == state.season]
    left = int((~g["completed"].astype(bool)).sum())
    return [("season, from week 1", lambda n: simulate.simulate_season(state, n_sims=n, as_of=day),
             f"{left} games left as of {day}: the most a run ever does", False)]


def soccer_steps() -> list[tuple]:
    from soccer.clubs.daily import simulate
    from soccer.clubs.daily.state import build_state
    from soccer.clubs.data import mls as mls_struct
    from soccer.clubs.data.leagues import TIER1, current_season_for
    from soccer.clubs.model import mls_forecast, ucl_forecast
    day = time.strftime("%Y-%m-%d")
    state = build_state()
    leagues = []
    for league in TIER1:
        season = current_season_for(league, day)
        r = state.results
        left = int((r["home_score"].isna() & (r["league"] == league) & (r["season"] == season)).sum())
        if left:
            leagues.append((league, season, left))

    def every_league(st, n) -> dict:
        """All five league simulations; the clubs of every league in one list."""
        clubs = []
        for league, season, _ in leagues:
            sim = simulate.simulate_league(st, league, season, n_sims=n, as_of=day)
            clubs += [{**c, "team": f"{league}: {c['team']}"} for c in sim["clubs"]]
        return {"clubs": clubs}

    def all_leagues(n):
        return every_league(state, n)

    steps = [("leagues", all_leagues, ", ".join(f"{lg} {left}" for lg, _, left in leagues) + " matches left", True)]

    # The same five leagues with every match of the season still to play:
    # what the step costs on opening day, the most it ever does.
    import dataclasses

    import numpy as np
    r = state.results.copy()
    cur = np.zeros(len(r), bool)
    for league, season, _ in leagues:
        cur |= ((r["league"] == league) & (r["season"] == season)).to_numpy()
    r.loc[cur, ["home_score", "away_score"]] = np.nan
    opening = dataclasses.replace(state, results=r)

    def all_leagues_opening(n):
        return every_league(opening, n)

    steps.append(("leagues, from opening day", all_leagues_opening,
                  f"all {int(cur.sum()):,} matches of the five seasons: the most a run ever does", True))

    mls_season = current_season_for("mls", day)
    if not mls_struct.verify_structure(state.results, mls_season):
        steps.append(("MLS forecast", lambda n: mls_forecast.forecast(
            state.results, mls_season, engine=state.engines["mls"], score_params=state.score_params,
            history=state.history, n_sims=n), f"{mls_season}: only what is left of the MLS Cup bracket", True))
        # The MLS season with only its first month played: nearly the whole
        # schedule and the full bracket in every replay.
        m = (state.results["league"] == "mls") & (state.results["season"] == mls_season)
        first = state.results.loc[m, "date"].min()
        cut = str((np.datetime64(str(first)[:10]) + np.timedelta64(30, "D")))
        early = state.results[~(m & (state.results["date"].astype(str) > cut))]
        if not mls_struct.verify_structure(early, mls_season):
            left = int(m.sum() - (m & (state.results["date"].astype(str) <= cut)).sum())
            steps.append(("MLS forecast, a month in", lambda n: mls_forecast.forecast(
                early, mls_season, engine=state.engines["mls"], score_params=state.score_params,
                history=state.history, n_sims=n),
                f"{mls_season} as it stood on {cut}: {left} matches and the whole bracket still to play", True))
    fixtures = ucl_forecast.load_fixtures()
    steps.append(("Champions League forecast", lambda n: ucl_forecast.forecast(
        fixtures, state.engines, state.history, state.score_params, n_sims=n),
        "league phase and the knockout bracket", True))
    return steps


def mlb_steps() -> list[tuple]:
    """Out of season there is no schedule on file, so the workload is a
    made-up full season: 2,430 games in which every team plays 162, from
    a 0-0 start, on the ratings as they stand."""
    import numpy as np
    import pandas as pd

    from mlb.daily import simulate
    from mlb.daily.ratings import build_state
    state = build_state()
    teams = list(simulate.ALL_TEAMS)
    rng = np.random.default_rng(7)
    schedule = []
    for _ in range(81):                                  # 81 rounds of 15 games, then the same with the sides swapped
        order = rng.permutation(len(teams))
        for i in range(0, len(teams), 2):
            h, a = teams[order[i]], teams[order[i + 1]]
            schedule += [{"home_fr": h, "away_fr": a}, {"home_fr": a, "away_fr": h}]
    standings = pd.DataFrame({"team": teams, "wins": 0, "losses": 0, "run_diff": 0})
    return [("season, from opening day",
             lambda n: simulate.simulate_season(state.ratings, schedule, standings, n_sims=n),
             f"a made-up full season of {len(schedule):,} games from 0-0 (no schedule is published out of season): "
             "the most a run ever does", False)]


SPORTS = {"nba": nba_steps, "nfl": nfl_steps, "cfb": cfb_steps, "soccer": soccer_steps, "mlb": mlb_steps}


# --------------------------------------------------------------------------
# do the big runs say what the small ones said?
# --------------------------------------------------------------------------
def probabilities(out) -> dict[tuple[str, str], float]:
    """Every published probability of a simulation's output, keyed by
    (team, field): the `p_*` fields of its team or club rows, or the
    `*_pct` columns of a frame."""
    import pandas as pd
    found = {}
    if isinstance(out, pd.DataFrame):
        for row in out.to_dict("records"):
            for k, v in row.items():
                if k.endswith("_pct") and v is not None:
                    found[(str(row["team"]), k)] = float(v)
        return found
    for rows in ((out or {}).get("teams"), (out or {}).get("clubs")):
        for row in rows or []:
            for k, v in row.items():
                if k.startswith("p_") and isinstance(v, (int, float)):
                    found[(str(row.get("team")), k)] = float(v)
    return found


def agreement(fn, small: int, big: int) -> dict:
    """Run `fn` at both sizes and compare every published probability.
    The two runs are different samples of the same thing: a vectorized
    simulation of another size draws different replays, and for the
    simulations that loop over replays the small run's replays are the
    first of the big run's, which only makes the two agree more. Either
    way each difference should sit inside a few standard errors,
    sqrt(p(1-p)/small + p(1-p)/big)."""
    import math
    a, b = probabilities(fn(small)), probabilities(fn(big))
    keys = sorted(set(a) & set(b))
    z, worst = [], None
    sums: dict[str, float] = {}
    for key in keys:
        p = (a[key] + b[key]) / 2
        # Published to four decimals: allow for the rounding as well.
        se = math.sqrt(p * (1 - p) * (1 / small + 1 / big) + 2 * (0.00005 ** 2) / 3)
        zi = abs(a[key] - b[key]) / se if se > 0 else 0.0
        z.append(zi)
        if worst is None or zi > worst[0]:
            worst = (zi, key, a[key], b[key])
        sums[key[1]] = sums.get(key[1], 0.0) + b[key]
    n = len(z)
    return {"small": small, "big": big, "probabilities": n,
            "within_2_se": round(sum(x <= 2 for x in z) / n, 4) if n else None,
            "within_3_se": round(sum(x <= 3 for x in z) / n, 4) if n else None,
            "largest_gap_in_se": round(worst[0], 2) if worst else None,
            "largest_gap": ({"team": worst[1][0], "field": worst[1][1], "small": worst[2], "big": worst[3]}
                            if worst else None),
            "largest_abs_gap": round(max((abs(a[k] - b[k]) for k in keys), default=0.0), 4),
            "sums_at_the_big_size": {k: round(v, 3) for k, v in sorted(sums.items())}}


# --------------------------------------------------------------------------
# choosing a size, and the write-up
# --------------------------------------------------------------------------
def seconds_at(rows: list[dict], n: int) -> float:
    """The step's time at size `n`: a straight line between the sizes
    that were timed (through zero below the smallest, and on along the
    last segment above the largest)."""
    pts = [(0, 0.0)] + sorted((r["sims"], r["seconds"]) for r in rows if "seconds" in r)
    for (n0, t0), (n1, t1) in zip(pts, pts[1:]):
        if n <= n1:
            return t0 + (t1 - t0) * (n - n0) / (n1 - n0)
    (n0, t0), (n1, t1) = pts[-2], pts[-1]
    return t1 + (t1 - t0) * (n - n1) / (n1 - n0)


def choose_sport(sport: str, steps: list[dict]) -> dict:
    """Size every simulation step of a sport, in place (`step["chosen"]`).

    Every simulation grows by the same factor from the size it runs at
    today, as far as the five-minute pipeline step allows and never past
    the target. The step on GitHub already holds today's simulations at
    their old sizes; swap those for the heaviest workloads at the new
    sizes and the whole must still fit:

        heaviest workloads at the new sizes
            <=  five minutes - step on GitHub + today's workloads at the old sizes
    """
    by = {s["step"]: s for s in steps}
    old = {name: OLD_SIZES[(sport, name)] for name in by}
    twins = {heavy: today for (sp, heavy), today in TODAY_OF.items() if sp == sport and heavy in by}
    sizing = [name for name in by if name not in twins.values()]          # one per simulation, its heaviest
    today_old = sum(seconds_at(by[twins.get(name, name)]["rows"], old[name]) for name in sizing)
    allowance = BUDGET_SECONDS - STEP_ON_GITHUB[sport] + today_old

    def sizes(k: float) -> dict[str, int]:
        return {name: int(min(TARGET, k * old[name]) // 5000 * 5000) or old[name] for name in sizing}

    def cost(k: float) -> float:
        to = sizes(k)
        return sum(seconds_at(by[name]["rows"], to[name]) for name in sizing)

    top = max(TARGET / old[name] for name in sizing)
    k = top
    if cost(top) > allowance:
        lo, hi = 0.0, top
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if cost(mid) <= allowance else (lo, mid)
        k = lo
    to = sizes(k)
    for name in sizing:
        for step in (name, twins.get(name)):
            if step is None:
                continue
            n = to[name]
            by[step]["chosen"] = {
                "sims": n, "was": old[step], "seconds": round(seconds_at(by[step]["rows"], n), 1),
                "seconds_before": round(seconds_at(by[step]["rows"], old[step]), 1),
                "reason": ("the target fits" if n >= TARGET else
                           "the largest size the five-minute step leaves room for" if n > old[step] else
                           "the five-minute step leaves no room to grow" if n == old[step] else
                           "cut back: at the old size the heaviest run would overrun five minutes")}
    return {"step_on_github": STEP_ON_GITHUB[sport], "todays_sims_at_old_sizes": round(today_old, 1),
            "allowance": round(allowance, 1), "heaviest_at_new_sizes": round(cost(k), 1),
            "heaviest_at_old_sizes": round(sum(seconds_at(by[n]["rows"], old[n]) for n in sizing), 1)}


def report(results: dict) -> str:
    lines = ["# Simulation sizes", "",
             "_Generated by `python -m data_jobs.sim_benchmark --report`. Do not edit by hand._", "",
             "Every forecast on the site is a count over replays of a season, so each percentage carries "
             "sampling noise of sqrt(p(1-p)/n): one standard error is at most 0.5/sqrt(n). Ten thousand replays "
             "leave ±0.50 points on a 50% number; one hundred thousand leave ±0.16.", "",
             f"**The rule.** Each sport's simulations are as large as its pipeline step can afford: the whole "
             f"\"Run daily pipeline\" step must stay inside {BUDGET_SECONDS // 60} minutes on a GitHub runner, and "
             f"nothing is run larger than the target of {TARGET:,}. The step's time on GitHub before this change "
             "comes from the Actions log, and it already holds a simulation of the old size; the time the larger "
             "simulations add is measured here, on a machine slower than a runner (the NBA step takes 58 seconds "
             "there and about three minutes here), so it is a safe figure. Where a sport has several "
             "simulations they grow by the same factor.", "",
             "A simulation is sized on the heaviest workload it ever has (the first day of a season), not on "
             "today's. So the test for a sport is: take its step on GitHub, take out today's simulations at their "
             "old sizes, put in the heaviest workloads at the new sizes, and the total must not pass five "
             "minutes.", "",
             "| Sport | Pipeline step on GitHub before | of which simulations, old sizes | Room for simulations "
             "| Heaviest workloads, old sizes | Heaviest workloads, new sizes |",
             "|---|---|---|---|---|---|"]
    for sport, info in results.items():
        b = info.get("budget")
        if b:
            lines.append(f"| {sport.upper() if len(sport) == 3 else sport.title()} | {b['step_on_github']}s | "
                         f"{b['todays_sims_at_old_sizes']:.0f}s | {b['allowance']:.0f}s | "
                         f"{b['heaviest_at_old_sizes']:.0f}s | {b['heaviest_at_new_sizes']:.0f}s |")
    lines += ["", "**Timings.** Wall time of the simulation call, and the memory it added, at four sizes:", ""]
    head = "| Sport | Step | " + " | ".join(f"{n:,}" for n in SIZES) + " | Chosen | Max standard error |"
    lines += [head, "|---|---|" + "---|" * (len(SIZES) + 2)]
    for sport, info in results.items():
        for step in info["steps"]:
            cells = []
            by = {r["sims"]: r for r in step["rows"]}
            for n in SIZES:
                r = by.get(n)
                if r is None:
                    cells.append("")
                elif "error" in r:
                    cells.append("failed")
                elif r.get("extrapolated"):
                    cells.append(f"~{r['seconds']:.0f}s")
                else:
                    cells.append(f"{r['seconds']:.1f}s, +{r['added_mb']:,} MB")
            c = step["chosen"]
            se = 50.0 / (c["sims"] ** 0.5) if c.get("sims") else float("nan")
            lines.append(f"| {sport.upper() if len(sport) == 3 else sport.title()} | {step['step']} | "
                         + " | ".join(cells) + f" | **{c['sims']:,}** (was {c['was']:,}; {c['seconds']:.0f}s) "
                         f"| ±{se:.2f} points |")
    lines += ["", "\"~\" marks a time extrapolated from the smaller sizes: those simulations loop over replays one "
              "at a time in Python, so their time is a straight line in the size and there was no call to wait "
              "for it.", ""]
    for sport, info in results.items():
        for step in info["steps"]:
            if step.get("note"):
                lines.append(f"* **{sport.upper() if len(sport) == 3 else sport.title()}, {step['step']}**: "
                             f"{step['note']}. {step['chosen']['reason'].capitalize()}.")
    checked = [(sport, step) for sport, info in results.items() for step in info["steps"] if step.get("check")]
    if checked:
        lines += ["", "## Do the big runs agree with the small ones?", "",
                  "Each step run at 10,000 and at its chosen size. Every published "
                  "probability is compared; the gap is measured in its own standard errors "
                  "(sqrt(p(1-p)/10,000 + p(1-p)/n)). About 95% should be inside two and nearly all inside three. "
                  "The sums are what a correct forecast must add up to (one champion, and so on).", "",
                  "| Sport | Step | Probabilities compared | Inside 2 SE | Inside 3 SE | Largest gap (SE) | "
                  "Largest gap (points) | Sums at the chosen size |", "|---|---|---|---|---|---|---|---|"]
        for sport, step in checked:
            c = step["check"]
            sums = ", ".join(f"{k} {v:g}" for k, v in c["sums_at_the_big_size"].items())
            if c["small"] == c["big"]:
                lines.append(f"| {sport.upper() if len(sport) == 3 else sport.title()} | {step['step']} | "
                             f"{c['probabilities']:,} | size unchanged at {c['big']:,}: nothing to compare | | | | "
                             f"{sums} |")
                continue
            lines.append(f"| {sport.upper() if len(sport) == 3 else sport.title()} | {step['step']} | "
                         f"{c['probabilities']:,} | {100 * c['within_2_se']:.1f}% | {100 * c['within_3_se']:.1f}% | "
                         f"{c['largest_gap_in_se']:.2f} | {100 * c['largest_abs_gap']:.2f} | {sums} |")
    lines += ["", f"Benchmarked {max(i['date'] for i in results.values())} on {os.cpu_count()} cores. Timings on a "
              "shared machine move by ten or twenty percent from run to run; soccer's two opening-day rows were "
              "taken while another job was running, so they are on the high side. Soccer stays where it is "
              "either way: its simulations loop over replays one at a time in Python, and growing them means "
              "vectorizing that loop first."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sport", choices=sorted(SPORTS))
    ap.add_argument("--sizes", default=",".join(str(n) for n in SIZES))
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--steps", default="", help="step names separated by semicolons: time only these, keep the others")
    ap.add_argument("--check", action="store_true",
                    help="instead of timing: run each step at 10,000 and at its chosen size and compare")
    args = ap.parse_args(argv)
    results = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    if args.sport and args.check:
        print(f"== {args.sport}: 10,000 against the chosen size", flush=True)
        saved = {s["step"]: s for s in results[args.sport]["steps"]}
        for name, fn, _, _ in SPORTS[args.sport]():
            big = saved[name]["chosen"]["sims"]
            saved[name]["check"] = agreement(fn, 10_000, big)
            c = saved[name]["check"]
            print(f"  {name:28s} {c['probabilities']:>5} probabilities, {100 * c['within_2_se']:.1f}% inside 2 SE, "
                  f"largest gap {c['largest_gap_in_se']} SE ({100 * c['largest_abs_gap']:.2f} points)", flush=True)
        OUT_JSON.write_text(json.dumps(results, indent=1) + "\n")
        args.sport = None
    if args.sport:
        sizes = [int(x) for x in args.sizes.split(",")]
        print(f"== {args.sport}", flush=True)
        only = {x.strip() for x in args.steps.split(";") if x.strip()}
        kept = {s["step"]: s for s in results.get(args.sport, {}).get("steps", [])}
        steps = []
        for name, fn, note, per_sim in SPORTS[args.sport]():
            if only and name not in only and name in kept:
                steps.append({**kept[name], "note": note})
            else:
                steps.append(run_sizes(name, fn, sizes, note, per_sim))
        results[args.sport] = {"date": time.strftime("%Y-%m-%d"), "steps": steps}
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=1) + "\n")
    for sport, info in results.items():
        if all("check" not in s or "chosen" in s for s in info["steps"]):
            info["budget"] = choose_sport(sport, info["steps"])
    if results:
        OUT_JSON.write_text(json.dumps(results, indent=1) + "\n")
    if args.report and results:
        OUT_MD.write_text(report(results))
        print(f"wrote {OUT_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
