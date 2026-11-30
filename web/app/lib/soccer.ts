/**
 * The daily club-soccer pipeline's output.
 *
 * `public/data/soccer/latest.json` is rewritten and committed by
 * `soccer/clubs/daily/run.py`; the site redeploys with each commit, so this
 * is imported at build time like the rest of the static data. Kept apart
 * from `mlb.ts` for the same reason that one is kept apart from `data.ts` —
 * the soccer page pulls in only this file.
 */
import latest from '@/public/data/soccer/latest.json';

export interface SoccerClubRating {
  team: string;
  elo: number;
  matches: number;
}

export interface SoccerLeagueRatings {
  name: string;
  tier: number;
  asOfSeason: string;
  clubs: SoccerClubRating[];
}

export interface SoccerSlateRow {
  date: string;
  league: string;
  season: string;
  home_team: string;
  away_team: string;
  elo_home_pre: number;
  elo_away_pre: number;
  p_H: number;
  p_D: number;
  p_A: number;
  pick: 'H' | 'D' | 'A';
  lambda_home: number;
  lambda_away: number;
  /** Likeliest scoreline consistent with `pick`, not the unconditional
   * modal score — see soccer/clubs/daily/scoring.py. */
  score_home: number;
  score_away: number;
  /** Unconditional probability of exactly that scoreline. */
  score_prob?: number;
  /** Every per-side number the prediction was built from, keyed by the
   * `key` of a SoccerSlateMetric. A metric with no reading for a side —
   * a club short of the rolling window's warm-up, or whose feed has gone
   * stale — is absent rather than zero. The model itself only ever sees
   * the home-minus-away differences; these are the two halves each
   * difference was made from. */
  sides?: { home: Record<string, number>; away: Record<string, number> };
}

/** What a per-side key means, published by the pipeline so the site does
 * not keep a second copy of the definitions that can drift. */
export interface SoccerSlateMetric {
  key: string;
  label: string;
  group: string;
  /** true when up is good, false when down is good (goals conceded,
   * PPDA), null where the direction carries no judgement (rest days,
   * squad value). */
  higherIsBetter: boolean | null;
}

export interface SoccerFuturesClub {
  team: string;
  elo: number;
  points: number;
  exp_points: number;
  /** Mean finishing position across sims — the Opta-style projected spot. */
  exp_position: number;
  p_title: number;
  /** P(top 4) = the UCL places. */
  p_top4: number;
  /** P(5th–6th) = the Europa League band. */
  p_uel: number;
  p_relegation: number;
}

export interface SoccerFuturesLeague {
  season: string;
  sims: number;
  remaining_matches: number;
  /** Present (with no clubs) when the season's fixtures aren't published. */
  status?: string;
  clubs?: SoccerFuturesClub[];
}

/** One club's row in the MLS forecast. MLS asks different questions
 * from the European leagues — there is no relegation and no European
 * place, but there is a conference, a seed that decides who hosts every
 * playoff round, and a bracket — so it gets its own shape rather than
 * being bent into SoccerFuturesClub. */
export interface SoccerMlsClub {
  team: string;
  conference: 'East' | 'West';
  elo: number;
  /** Regular-season matches played (at most 34). */
  played: number;
  /** Playoff matches on top of `played`. The chart's history for the
   * club is played + playoff_played + 1 points long. */
  playoff_played?: number;
  /** Where the club stands in the real bracket; null or absent while the
   * regular season is still running. */
  playoff_status?: 'champion' | 'alive' | 'eliminated' | 'missed' | null;
  /** A club the site stars wherever it appears. */
  tracked?: boolean;
  points: number;
  wins: number;
  goal_diff: number;
  remaining: number;
  exp_points: number;
  /** Expected finishing position within the club's own conference (1-15). */
  exp_conf_seed: number;
  /** Best regular-season record in the whole league. */
  p_shield: number;
  /** Top 9 in the conference. */
  p_playoffs: number;
  /** Finishing 8th or 9th, i.e. having to win a Wild Card match first. */
  p_wild_card: number;
  p_top_seed: number;
  p_conf_semi: number;
  p_conf_final: number;
  /** Winning the conference = reaching MLS Cup. */
  p_conf_title: number;
  p_cup: number;
  /** Probability of each conference seed 1-9, with a final bucket for
   * missing the playoffs; sums to 1. */
  seed_distribution: number[];
}

/** One conference seed slot in the bracket: the clubs most likely to
 * hold it, best first. A bracket is a picture of one season and the
 * forecast is thousands, so a slot names candidates with probabilities
 * rather than an occupant. */
export interface SoccerMlsSeedSlot {
  seed: number;
  candidates: { team: string; p: number }[];
}

export interface SoccerMlsBracket {
  conferences: Record<'East' | 'West', {
    seeds: SoccerMlsSeedSlot[];
    favorite: string;
    p_favorite: number;
  }>;
  /** The MLS Cup matchups the sim produces most often. */
  finals: { east: string; west: string; p: number }[];
}

/** One tie of the real bracket: a single match, or Round One's
 * best-of-3. */
export interface SoccerMlsTie {
  round: 'wild_card' | 'round_one' | 'conf_semi' | 'conf_final' | 'cup';
  slot: number;
  format: 'single' | 'best_of_3';
  /** Both sides, better seed (the host) first; empty until both are known. */
  teams: { team: string; seed: number }[];
  games: {
    date: string;
    home: string;
    away: string;
    home_score: number;
    away_score: number;
    /** Level on the logged score, so settled on penalties the results
     * feed does not record. */
    shootout: boolean;
  }[];
  /** [higher seed's wins, lower seed's wins]; null for a single match or
   * while an unrecorded shootout leaves the count open. */
  series: [number, number] | null;
  winner: string | null;
  /** Share of simulations each club wins this tie in, best first. */
  advance: { team: string; p: number }[];
}

/** The playoffs as actually played. Once the regular season is over the
 * odds are conditioned on this: real results are kept and only the
 * matches still to come are simulated. */
export interface SoccerMlsPlayoffs {
  status: 'regular_season' | 'not_started' | 'in_progress' | 'complete' | 'unparsed';
  matches_played?: number;
  champion?: string | null;
  problems?: string[];
  /** Per conference: seeds 1-9, then eight ties in bracket order — the
   * Wild Card, four Round One series (1v8, 4v5, 2v7, 3v6), two
   * Conference Semifinals and the Conference Final. */
  conferences?: Record<'East' | 'West', { seeds: string[]; ties: SoccerMlsTie[] }>;
  cup?: SoccerMlsTie;
}

/** MLS chart data. The x axis is matches played, not dates: MLS's
 * upstream carries no fixture list, so the remaining matches have no
 * dates to plot against — and clubs sit up to three games apart, which a
 * date axis hides and this one shows. */
export interface SoccerMlsChart {
  x_axis: string;
  season_matches: number;
  /** [matches played, Elo] per club, closing on the live rating. Runs
   * through the playoffs: an x past `season_matches` is a playoff match. */
  history: Record<string, [number, number][]>;
  /** [matches played, median run, 10th pct, 90th pct], opening on the
   * live rating so it continues the history line. */
  projection: Record<string, {
    points: [number, number, number, number][];
    samples: number[][];
  }>;
}

/** One club's row in the Champions League forecast. */
export interface SoccerUclClub {
  team: string;
  /** Three-letter association code. */
  country: string;
  /** The tracked league its rating comes from; null for a club rated
   * from its European results alone. */
  league: string | null;
  /** False for a club with no European history: it sits on a prior. */
  rated: boolean;
  elo: number;
  /** Current league-phase position. */
  position: number;
  played: number;
  points: number;
  wins: number;
  goal_diff: number;
  goals_for: number;
  remaining: number;
  exp_points: number;
  exp_position: number;
  /** Finishing 1st-8th: straight to the round of 16. */
  p_top8: number;
  /** Finishing 9th-24th: into the knockout play-off. */
  p_playoff: number;
  p_eliminated: number;
  p_r16: number;
  p_qf: number;
  p_sf: number;
  p_final: number;
  p_title: number;
}

/** The Champions League forecast. Like MLS it sits outside `futures`:
 * one table of 36 clubs from many leagues, then a knockout bracket. */
export interface SoccerUclForecast {
  season: string;
  sims: number;
  /** Set (with no clubs) when a club in the fixture list could not be
   * matched to a rating, so nothing was published. */
  status?: string;
  problems?: string[];
  matches_played: number;
  remaining_matches: number;
  matchdays_played: number;
  results_through: string | null;
  ratings: {
    outsider_prior: number;
    outsider_k: number;
    unrated: string[];
  };
  bracket: {
    /** League positions that feed each round-of-16 pairing, in bracket
     * order: the first two paths meet in one quarterfinal group. */
    paths: { top: number[]; seeded: number[]; unseeded: number[] }[];
    slots: { position: number; candidates: { team: string; p: number }[] }[];
    finals: { teams: string[]; p: number }[];
  };
  clubs?: SoccerUclClub[];
}

export interface SoccerMlsForecast {
  season: string;
  sims: number;
  remaining_matches: number;
  /** Set (with no clubs) when the season stopped matching the format the
   * remaining schedule is reconstructed from — an expansion club, a
   * longer season — so no odds were published. */
  status?: string;
  problems?: string[];
  schedule: {
    intra_conference: number;
    cross_conference: number;
    note: string;
  };
  format: Record<string, string | number>;
  bracket?: SoccerMlsBracket;
  playoffs?: SoccerMlsPlayoffs;
  /** Clubs starred across the page. */
  tracked?: string[];
  chart?: SoccerMlsChart;
  clubs?: SoccerMlsClub[];
}

/** One club's current-season Elo trajectory: pre-match rating at each
 * match date, closed with the live rating on the run date — so the last
 * point moves every day the pipeline runs. */
export interface SoccerEloHistoryLeague {
  season: string;
  clubs: Record<string, [string, number][]>;
}

/** Where the rest-of-season sim expects each club's rating to go:
 * [ISO date, median run, 10th pct, 90th pct] per checkpoint, opening on
 * today's actual rating so the chart can continue the history line. The
 * middle value is one real simulated season (the one that finished
 * mid-distribution), not an average — averaging returns today's rating
 * for everyone. A league with no fixtures left to simulate has no
 * entry. */
export interface SoccerEloProjectionLeague {
  season: string;
  sims: number;
  from_date: string;
  clubs: Record<string, [string, number, number, number][]>;
  /** A few whole simulated seasons per club, one rating per checkpoint.
   * Unlike the median runs above, path `i` of every club comes from the
   * same simulated season, so their crossings are one coherent league. */
  samples: Record<string, number[][]>;
}

/**
 * One league's cross-league ranking row. Current Elo always has a value
 * once the league has played matches; the squad-economics fields are each
 * null until a `market_values` upload exists for that league, and the two
 * "as of" seasons (`valueSeason` vs `squadStatsSeason`) can legitimately
 * differ — value/wage coverage is far ahead of the newer squad-size/age/
 * foreigners columns, which are still being backfilled league by league.
 */
export interface SoccerLeagueRanking {
  name: string;
  tier: number;
  /** Whether this pool trades Elo points with the others via UEFA
   * cross-play — false means `avgElo` sits on its own scale and the
   * `anchored*` fields (if any) are what's cross-league comparable. */
  glued: boolean;
  avgElo: number | null;
  /** Elo bands: mean of the league's 4 strongest clubs, the 10 clubs
   * centered on the median rank, and the 4 weakest — ceiling, midtable,
   * floor. Null where a band doesn't fit the league size. On the pool's
   * own scale — for an unglued league, not cross-league comparable. */
  top4Elo: number | null;
  mid10Elo: number | null;
  bottom4Elo: number | null;
  eloClubCount: number;
  /** Squad-value-implied Elo on the glued scale (see value_anchor.py),
   * for an unglued league only — null for a glued one (its avgElo above
   * is already comparable) and null for an unglued one with no fitted
   * anchor yet (too little value data). Never a substitute for a
   * measured rating: `anchorMethod` names how it was estimated, and
   * `anchorR2`/`anchorResidualStdElo` say how loose it is. */
  anchoredElo: number | null;
  anchoredTop4Elo: number | null;
  anchoredMid10Elo: number | null;
  anchoredBottom4Elo: number | null;
  anchorMethod: string | null;
  anchorFitClubs: number | null;
  anchorR2: number | null;
  anchorResidualStdElo: number | null;
  anchorValueSeason: string | null;
  valueSeason: string | null;
  avgSquadValueEurM: number | null;
  top3SquadValueEurM: number | null;
  avgWageBillEurM: number | null;
  top3WageBillEurM: number | null;
  /** Wage figures fall back to the newest season that has them, which can
   * trail valueSeason — null until any wage upload exists. */
  wageSeason: string | null;
  valueClubCount: number | null;
  squadStatsSeason: string | null;
  avgSquadSize: number | null;
  avgAge: number | null;
  avgForeigners: number | null;
  avgValuePerPlayerEurM: number | null;
  top3ValuePerPlayerEurM: number | null;
  squadStatsClubCount: number | null;
}

/** One league's results freshness, from `state.results_status` in the
 * pipeline. `stale` means more fixtures than a postponement or two are
 * past their date with no score: the league's ratings, grades and
 * forecasts stop at `newest_played`. */
export interface SoccerLeagueFreshness {
  name: string;
  tier: number;
  season: string;
  newest_played: string | null;
  newest_played_age_days: number | null;
  played_season: number;
  fixtures_season: number;
  overdue: number;
  oldest_overdue: string | null;
  overdue_fixtures?: string[];
  stale: boolean;
  reason: string | null;
}

export interface SoccerResultsFreshness {
  run_date: string;
  /** Newest final across the openfootball leagues: the "results as of" date. */
  as_of: string | null;
  stale_leagues: string[];
  thresholds?: { grace_days: number; overdue_max: number };
  leagues: Record<string, SoccerLeagueFreshness>;
}

export interface SoccerLatest {
  generated_at: string;
  run_date: string;
  /** Absent on a latest.json written before the freshness export existed. */
  results_freshness?: SoccerResultsFreshness;
  ratings: Record<string, SoccerLeagueRatings>;
  league_rankings: Record<string, SoccerLeagueRanking>;
  slate: SoccerSlateRow[];
  /** Labels and grouping for the per-side stats on each slate row. */
  slate_metrics?: SoccerSlateMetric[];
  graded_today: unknown[];
  ledger: { graded: number };
  futures: Record<string, SoccerFuturesLeague>;
  /** MLS lives outside `futures`: see SoccerMlsForecast. Null on a run
   * that published no MLS forecast. */
  mls_forecast?: SoccerMlsForecast | null;
  /** Null on a run that could not build it, absent in older files. */
  ucl_forecast?: SoccerUclForecast | null;
  elo_history?: Record<string, SoccerEloHistoryLeague>;
  elo_projection?: Record<string, SoccerEloProjectionLeague>;
}

const data = latest as unknown as SoccerLatest;

export function getSoccerLatest(): SoccerLatest {
  return data;
}

/**
 * League display order: top flights first (by rough Elo-average pedigree),
 * each immediately followed by its own second division — so the rankings
 * table reads country-pool by country-pool rather than alphabetically. MLS
 * goes last: it's on its own Elo scale (no UEFA glue, different
 * confederation), not one more country pool in the same sequence.
 */
export const LEAGUE_ORDER = [
  'epl', 'championship',
  'bundesliga', 'bundesliga_2',
  'la_liga', 'la_liga_2',
  'serie_a', 'serie_b',
  'ligue_1', 'ligue_2',
  'mls',
];

/** The UEFA-glued leagues share one Elo scale; an unglued league (MLS
 * today — see `glued` on each ranking row, sourced from the pipeline's
 * League registry) does not. Read from data rather than hardcoded, so a
 * future unglued league needs no change here. Cross-league *club* Elo
 * comparisons (the global top/bottom-club list) only mean something
 * within this set — the league table itself can still place an unglued
 * league via its value anchor; see `comparableElo`. */
export const GLUED_LEAGUES = LEAGUE_ORDER.filter(
  (k) => (data.league_rankings?.[k]?.glued ?? true) !== false,
);

export function orderedLeagueRankings(): [string, SoccerLeagueRanking][] {
  const rankings = data.league_rankings ?? {};
  return LEAGUE_ORDER.filter((k) => k in rankings).map((k) => [k, rankings[k]]);
}

/**
 * The Elo figure that's actually comparable across leagues: a glued
 * league's own average/bands, or an unglued league's squad-value anchor
 * when one has been fit. Null means "not placeable on the shared scale
 * yet" — never fall back to an unglued league's own average here, since
 * that number isn't on the same scale (that's the whole reason it's
 * unglued).
 */
export function comparableElo(r: SoccerLeagueRanking): number | null {
  return r.glued ? r.avgElo : r.anchoredElo;
}

export function comparableEloBands(
  r: SoccerLeagueRanking,
): { top4: number | null; mid10: number | null; bottom4: number | null } {
  return r.glued
    ? { top4: r.top4Elo, mid10: r.mid10Elo, bottom4: r.bottom4Elo }
    : { top4: r.anchoredTop4Elo, mid10: r.anchoredMid10Elo, bottom4: r.anchoredBottom4Elo };
}
