"""
Monte Carlo of the 2027 FIFA Women's World Cup (Brazil, 32 teams).

Inputs:
- soccer_women/tournament/fixtures-2027.json  (48 group matches, groups, play-offs)
- soccer_women/tournament/bracket-2027.json   (matches 49-64 by FIFA number)
- soccer_women/tournament/reference-2027.json (FIFA ranking + market snapshots, display only)
- tuned Elo (artifacts/tuned_config.json) + goal model (artifacts/params.json)

Each simulation:
1. Resolves the three inter-confederation play-off slots with a one-off
   neutral match (extra time, then a 50/50 shootout).
2. Samples every group score from the Poisson + Dixon-Coles model. Brazil
   gets home advantage in every match; everything else is neutral.
3. Ranks groups by points, goal difference, goals scored, then head-to-head
   points / GD / goals among the tied teams, then lots. Fair-play points
   aren't modelled.
4. Plays the bracket: 90 minutes, then extra time (a third of the 90-minute
   scoring rate), then a 50/50 shootout.

Ratings are frozen at the latest data (no in-tournament updates).

Writes web/public/data/soccer/womens_wc_2027.json.

Usage:
    python -m soccer_women.model.simulate [--sims 50000] [--seed 2027]
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from soccer_women.data.clean import confederations, load_clean
from soccer_women.model.elo import run_history
from soccer_women.model.goals import MAX_GOALS, PARAMS_PATH, score_matrix, wdl
from soccer_women.model.tuned import tuned_config

ROOT = Path(__file__).resolve().parents[2]
TOURNAMENT = ROOT / "soccer_women" / "tournament"
REPORTS = ROOT / "soccer_women" / "reports"
OUT = ROOT / "web" / "public" / "data" / "soccer" / "womens_wc_2027.json"
HOST = "Brazil"
G = MAX_GOALS + 1


def load_inputs():
    fx = json.loads((TOURNAMENT / "fixtures-2027.json").read_text())
    br = json.loads((TOURNAMENT / "bracket-2027.json").read_text())
    ref = json.loads((TOURNAMENT / "reference-2027.json").read_text())
    return fx, br, ref


class Model:
    """Precomputed score distributions for every ordered pair of teams."""

    def __init__(self, teams, elo, params, home_adv):
        self.teams = teams
        self.idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        e = np.array([elo[t] for t in teams])
        host = np.array([t == HOST for t in teams], dtype=float)
        diff = (e[:, None] + home_adv * host[:, None]) - (e[None, :] + home_adv * host[None, :])
        self.cum = np.empty((n, n, G * G))
        self.lam = np.empty((n, n, 2))
        for i in range(n):
            for j in range(n):
                d = diff[i, j] / 100.0
                lh = np.exp(params["a"] + params["b"] * d)
                la = np.exp(params["a"] - params["b"] * d)
                self.lam[i, j] = (lh, la)
                self.cum[i, j] = np.cumsum(score_matrix(lh, la, params["rho"]).ravel())
        self.cum[:, :, -1] = 1.0
        self.diff = diff

    def scores(self, rng, h, a):
        u = rng.random(len(h))
        k = (self.cum[h, a] < u[:, None]).sum(axis=1)
        return k // G, k % G

    def knockout(self, rng, h, a):
        hg, ag = self.scores(rng, h, a)
        lam = self.lam[h, a]
        tied = hg == ag
        hg = hg + np.where(tied, rng.poisson(lam[:, 0] / 3), 0)
        ag = ag + np.where(tied, rng.poisson(lam[:, 1] / 3), 0)
        still = hg == ag
        coin = rng.random(len(h)) < 0.5
        home_wins = (hg > ag) | (still & coin)
        return np.where(home_wins, h, a), np.where(home_wins, a, h)


def rank_group(rng, slots, results):
    """slots: (N, 4) team indices; results: list of (si, sj, hg, ag) with slot
    positions si, sj and (N,) goal arrays. Returns (N, 4) slot order."""
    n = slots.shape[0]
    pts = np.zeros((n, 4)); gf = np.zeros((n, 4)); ga = np.zeros((n, 4))
    for si, sj, hg, ag in results:
        gf[:, si] += hg; ga[:, si] += ag; gf[:, sj] += ag; ga[:, sj] += hg
        pts[:, si] += np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
        pts[:, sj] += np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
    gd = gf - ga
    primary = pts * 1e6 + (gd + 100) * 1e3 + gf
    jitter = rng.random((n, 4))
    key = primary + jitter * 1e-3  # lots, refined by head-to-head below
    # Head-to-head among teams level on points, GD and goals.
    sp = np.sort(primary, axis=1)
    tie_rows = np.where((np.diff(sp, axis=1) == 0).any(axis=1))[0]
    for r in tie_rows:
        vals = primary[r]
        for v in np.unique(vals):
            tied = np.where(vals == v)[0]
            if len(tied) < 2:
                continue
            tset = set(tied.tolist())
            hp = np.zeros(4); hgd = np.zeros(4); hgf = np.zeros(4)
            for si, sj, hg, ag in results:
                if si in tset and sj in tset:
                    x, y = hg[r], ag[r]
                    hgf[si] += x; hgf[sj] += y; hgd[si] += x - y; hgd[sj] += y - x
                    hp[si] += 3 if x > y else (1 if x == y else 0)
                    hp[sj] += 3 if y > x else (1 if x == y else 0)
            for t in tied:
                key[r, t] = v + (hp[t] * 1e4 + (hgd[t] + 50) * 1e2 + hgf[t]) * 1e-7 + jitter[r, t] * 1e-9
    return np.argsort(-key, axis=1)


GROUP_END = "2027-07-09"


def played_results(df=None, shootouts=None) -> dict:
    """Played 2027 matches (play-offs from 2027-01-01, finals from June),
    keyed by (stage, frozenset of teams). stage is "playoff", "group" or the
    match date for knockouts. Value: {team: goals, "winner": team or None}."""
    from soccer_women.data.clean import load_shootouts
    df = load_clean() if df is None else df
    so = load_shootouts() if shootouts is None else shootouts
    so_win = {(d, frozenset((h, a))): w for d, h, a, w in
              zip(so["date"], so["home_team"], so["away_team"], so["winner"])}
    rows = df[((df["tournament"] == "FIFA World Cup qualification") & (df["date"] >= "2027-01-01")) |
              ((df["tournament"] == "FIFA World Cup") & (df["date"] >= "2027-06-01"))]
    out = {}
    for d, h, a, hs, as_, t in zip(rows["date"], rows["home_team"], rows["away_team"],
                                   rows["home_score"], rows["away_score"], rows["tournament"]):
        pair = frozenset((h, a))
        if t != "FIFA World Cup":
            stage = "playoff"
        elif d < GROUP_END:
            stage = "group"
        else:
            stage = d
        winner = h if hs > as_ else a if as_ > hs else so_win.get((d, pair))
        out[(stage, pair)] = {h: int(hs), a: int(as_), "winner": winner, "date": d}
    return out


def simulate(fx, br, model: Model, n_sims: int, seed: int, played: dict | None = None):
    """`played` (from played_results) locks in real results: play-off
    winners, group scores and knockout winners replace sampled ones."""
    played = played or {}
    rng = np.random.default_rng(seed)
    idx = model.idx
    n_teams = len(model.teams)
    counts = {k: np.zeros(n_teams) for k in
              ("qualify", "group_win", "r16", "qf", "sf", "final", "champion")}

    def bump(key, arr):
        np.add.at(counts[key], arr, 1)

    slot = {}
    for code, po in fx["playoffs"].items():
        h = np.full(n_sims, idx[po["teams"][0]]); a = np.full(n_sims, idx[po["teams"][1]])
        w, _ = model.knockout(rng, h, a)
        real = played.get(("playoff", frozenset(po["teams"])))
        if real and real["winner"]:
            w = np.full(n_sims, idx[real["winner"]])
        slot[code] = w
        bump("qualify", w)

    def team_arr(name):
        return slot[name] if name in slot else np.full(n_sims, idx[name])

    pos = {}
    for g, members in fx["groups"].items():
        arrs = np.stack([team_arr(m) for m in members], axis=1)
        for m in members:
            if m not in slot:
                bump("qualify", np.full(n_sims, idx[m]))
        results = []
        for f in fx["fixtures"]:
            if f["group"] != g:
                continue
            si, sj = members.index(f["home"]), members.index(f["away"])
            hg, ag = model.scores(rng, arrs[:, si], arrs[:, sj])
            hi, ai = arrs[0, si], arrs[0, sj]
            if (arrs[:, si] == hi).all() and (arrs[:, sj] == ai).all():
                real = played.get(("group", frozenset((model.teams[hi], model.teams[ai]))))
                if real:
                    hg = np.full(n_sims, real[model.teams[hi]])
                    ag = np.full(n_sims, real[model.teams[ai]])
            results.append((si, sj, hg, ag))
        order = rank_group(rng, arrs, results)
        rows = np.arange(n_sims)
        pos[f"1{g}"] = arrs[rows, order[:, 0]]
        pos[f"2{g}"] = arrs[rows, order[:, 1]]
        bump("group_win", pos[f"1{g}"])
        bump("r16", pos[f"1{g}"]); bump("r16", pos[f"2{g}"])

    stage_key = {"round_of_16": "qf", "quarter_final": "sf", "semi_final": "final"}
    for m in sorted(br["matches"], key=lambda m: m["match"]):
        h, a = pos[m["home"]], pos[m["away"]]
        w, l = model.knockout(rng, h, a)
        for (stage, pair), real in played.items():
            if stage != m["date"] or not real["winner"]:
                continue
            t1, t2 = (idx[t] for t in pair)
            mask = ((h == t1) & (a == t2)) | ((h == t2) & (a == t1))
            win = idx[real["winner"]]
            lose = t1 if win == t2 else t2
            w = np.where(mask, win, w)
            l = np.where(mask, lose, l)
        pos[f"W{m['match']}"] = w
        pos[f"L{m['match']}"] = l
        if m["stage"] in stage_key:
            bump(stage_key[m["stage"]], w)
        if m["stage"] == "final":
            bump("champion", w)
    return {k: v / n_sims for k, v in counts.items()}


def match_probs(fx, model: Model, params, qualify):
    """W/D/L per group fixture; play-off slots averaged over both candidates
    weighted by their chance of qualifying."""
    out = []
    for f in fx["fixtures"]:
        def options(name):
            if name in fx["playoffs"]:
                ts = fx["playoffs"][name]["teams"]
                ws = np.array([qualify[t] for t in ts])
                return ts, ws / ws.sum()
            return [name], np.array([1.0])

        hs, hw = options(f["home"]); as_, aw = options(f["away"])
        p = np.zeros(3)
        for h, wh in zip(hs, hw):
            for a, wa in zip(as_, aw):
                d = model.diff[model.idx[h], model.idx[a]]
                p += wh * wa * wdl(params, [d])[0]
        out.append({**{k: f[k] for k in ("match", "group", "matchday", "date", "home", "away", "city")},
                    "p_home": round(float(p[0]), 4), "p_draw": round(float(p[1]), 4),
                    "p_away": round(float(p[2]), 4)})
    return out


def build_forecast(sims: int = 50_000, seed: int = 2027, as_of: str | None = None) -> dict:
    """The forecast payload. With `as_of`, only results before that date are
    used, for ratings and for locked-in 2027 results alike (freeze.py uses it
    so a late pre-tournament snapshot never sees World Cup matches)."""
    args = argparse.Namespace(sims=sims, seed=seed)
    fx, br, ref = load_inputs()
    cfg = tuned_config()
    params = json.loads(PARAMS_PATH.read_text())
    engine, hist, _ = run_history(cfg, end=as_of)
    conf = confederations()

    field = [m for g in fx["groups"].values() for m in g if m not in fx["playoffs"]]
    field += [t for po in fx["playoffs"].values() for t in po["teams"]]
    missing = [t for t in field if t not in engine.ratings]
    if missing:
        raise SystemExit(f"No Elo rating for {missing}: check aliases.json")
    elo = {t: engine.ratings[t] for t in field}
    model = Model(field, elo, params, cfg.home_advantage)
    played = played_results()
    if as_of:
        played = {k: v for k, v in played.items() if v["date"] < as_of}
    probs = simulate(fx, br, model, args.sims, args.seed, played)

    group_of = {}
    for g, ms in fx["groups"].items():
        for m in ms:
            if m in fx["playoffs"]:
                for t in fx["playoffs"][m]["teams"]:
                    group_of[t] = (g, m)
            else:
                group_of[m] = (g, None)

    fifa = ref["fifa_ranking"]["teams"]
    espn = ref["markets"]["espn_post_draw"]["teams"]
    kalshi = ref["markets"]["kalshi"]["teams"]
    teams = []
    for i, t in enumerate(model.teams):
        g, po = group_of[t]
        teams.append({
            "team": t, "group": g, "playoff_slot": po,
            "confederation": conf.get(t),
            "elo": round(elo[t], 1), "matches": engine.matches[t],
            "provisional": engine.is_provisional(t),
            "recent_matches": int(((hist.home_team == t) | (hist.away_team == t))[hist.date >= "2024-12-05"].sum()),
            "last_match": max(hist.loc[(hist.home_team == t) | (hist.away_team == t), "date"]),
            "fifa_rank": fifa.get(t, {}).get("rank"), "fifa_points": fifa.get(t, {}).get("points"),
            "market_espn": espn.get(t, {}).get("implied"), "market_kalshi": kalshi.get(t),
            **{f"p_{k}": round(float(v[i]), 4) for k, v in probs.items()},
        })
    teams.sort(key=lambda r: (-r["p_champion"], -r["elo"]))
    qualify = {r["team"]: r["p_qualify"] for r in teams}
    stale = [r["team"] for r in teams if r["recent_matches"] < 12]

    backtest_md = (REPORTS / "backtest_women.md")
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tournament": fx["tournament"], "host": HOST,
        "dates": {"start": "2027-06-24", "final": "2027-07-25"},
        "sims": args.sims, "seed": args.seed,
        "data_through": hist["date"].max(),
        "matches_rated": int(len(hist)),
        "elo_config": {"start_date": cfg.start_date, "home_advantage": cfg.home_advantage,
                       "k": cfg.k, "mov": cfg.mov, "mov_cap": cfg.mov_cap,
                       "provisional_matches": cfg.provisional_matches,
                       "inactivity_regress": cfg.inactivity_regress},
        "goal_model": {k: params[k] for k in ("a", "b", "rho", "base_goals_per_team_even",
                                              "observed_draw_rate", "predicted_draw_rate")},
        "backtest": json.loads((ROOT / "soccer_women/model/artifacts/tuned_config.json").read_text()),
        "fifa_release": ref["fifa_ranking"]["release"],
        "markets_note": {"espn": ref["markets"]["espn_post_draw"]["as_of"] + ": " + ref["markets"]["espn_post_draw"]["note"],
                         "kalshi": ref["markets"]["kalshi"]["as_of"] + ": " + ref["markets"]["kalshi"]["note"]},
        "stale_teams": stale,
        "played_2027": len(played),
        "notes": [
            "Brazil gets home advantage in every match; all other matches are neutral.",
            "Play-off slots (Austria v El Salvador, Venezuela v South Africa, Haiti v Ghana) are simulated until the February 2027 play-offs are played.",
            "Group match numbers 17-48 and two Group A venues are inferred until FIFA's schedule PDF is checked.",
            "Provisional = fewer than 15 rated matches. Sparse = fewer than 12 matches in the two years before the latest data.",
        ],
        "teams": teams,
        "group_matches": match_probs(fx, model, params, qualify),
    }
    if as_of:
        payload["as_of"] = as_of
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    payload = build_forecast(args.sims, args.seed)
    teams = payload["teams"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    print(f"{args.sims:,} sims -> {OUT}\n")
    print(f"{'team':<22}{'elo':>7}{'R16':>7}{'QF':>7}{'SF':>7}{'Final':>7}{'Champ':>7}  FIFA  ESPN")
    for r in teams:
        print(f"{r['team']:<22}{r['elo']:>7.0f}{r['p_r16']*100:>7.1f}{r['p_qf']*100:>7.1f}"
              f"{r['p_sf']*100:>7.1f}{r['p_final']*100:>7.1f}{r['p_champion']*100:>7.1f}"
              f"  {r['fifa_rank'] or '':>4}  {'' if r['market_espn'] is None else round(r['market_espn']*100, 1)}")


if __name__ == "__main__":
    main()
