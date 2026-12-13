/**
 * The NBA daily pipeline's output.
 *
 * `public/data/nba/latest.json` is rewritten and committed twice a day by
 * `nba/daily/export_site.py`; the site redeploys with each commit, so this is
 * imported at build time like the rest of the static data. Kept apart from
 * `nfl.ts`, `cfb.ts`, `mlb.ts` and `soccer.ts` for the same reason those are
 * kept apart from `data.ts`: the NBA page pulls in only this file.
 *
 * Almost every field below the top level is optional or nullable on
 * purpose. Early in a season the ledger is empty, the market columns are
 * null until the odds feed has the game, the season forecast is a
 * `{season, status}` stub once nothing is left to play, and the Cup block is
 * null outside the tournament. The page guards each one.
 */
import latest from '@/public/data/nba/latest.json';
import { DASH, missing } from '@/app/lib/format';

/** Which model made a pick: the 43-feature forest, or Elo as the fallback. */
export type NbaModelName = 'forest' | 'elo' | string;

export interface NbaBacktest {
  games?: number;
  log_loss?: number;
  accuracy?: number;
  elo_log_loss?: number;
  closing_line_log_loss?: number;
  closing_line_games?: number;
  on_line_games_log_loss?: number;
}

export interface NbaModelInfo {
  /** The model behind tonight's slate; "elo" means the forest was off. */
  on_slate?: NbaModelName;
  name?: string;
  families?: string[];
  features?: string[];
  train_games?: number;
  /** Why the run fell back to Elo; null on a normal run. */
  fallback_reason?: string | null;
  injury_source?: string;
  backtest?: NbaBacktest;
}

export interface NbaRating {
  team: string;
  abbr: string;
  conference: string;
  division: string;
  elo: number;
  wins: number;
  losses: number;
  elo_change_7d: number | null;
  rank: number;
}

export interface NbaSlateRow {
  game_id: number | string;
  date: string;
  /** Tip time, US Eastern, 24-hour "HH:MM". */
  tip_et: string | null;
  home_team: string;
  away_team: string;
  home_abbr: string;
  away_abbr: string;
  neutral?: boolean;
  /** "NBA Cup - Quarterfinals" on a Cup game, empty otherwise. */
  cup_round?: string | null;
  run?: string;
  model: NbaModelName;
  p_home: number;
  p_home_elo: number | null;
  /** Full team name of the picked side. */
  pick: string;
  pick_prob: number;
  /** Expected HOME margin in points: positive = home favoured. */
  model_line: number | null;
  elo_line?: number | null;
  /** No-vig home win probability from the market; null until priced. */
  market_p_home: number | null;
  /** The market's expected home margin, same sign as `model_line`. */
  market_line: number | null;
  market_pulled?: string | null;
  home_star_status?: string | null;
  away_star_status?: string | null;
  star_status_placeholder?: boolean;
  /** The morning run's pick, kept beside the afternoon re-prediction. */
  p_home_am?: number | null;
  pick_am?: string | null;
  model_am?: NbaModelName | null;
}

export interface NbaGradedRow {
  game_id: number | string;
  date: string;
  home_team: string;
  away_team: string;
  home_abbr: string;
  away_abbr: string;
  cup_round?: string | null;
  /** "am", "pm", or "backfill" for a pick made after the fact. */
  run?: string;
  model: NbaModelName;
  pick: string;
  pick_prob: number;
  p_home?: number;
  p_home_elo?: number | null;
  close_p_home?: number | null;
  model_line?: number | null;
  market_line?: number | null;
  home_score: number | null;
  away_score: number | null;
  pick_correct: boolean;
  log_loss?: number | null;
}

/** A paired per-game log-loss difference: model minus the other forecast. */
export interface NbaPaired {
  n?: number;
  mean?: number;
  se?: number | null;
}

/** The same grades restricted to games that had a closing line. */
export interface NbaOnLineStats {
  accuracy?: number;
  log_loss?: number;
  brier?: number;
  elo_accuracy?: number;
  elo_log_loss?: number;
  close_accuracy?: number;
  close_log_loss?: number;
  close_brier?: number;
}

export interface NbaWindowStats {
  graded?: number;
  correct?: number;
  accuracy?: number;
  log_loss?: number;
  brier?: number;
  elo_accuracy?: number;
  elo_log_loss?: number;
  elo_brier?: number;
  avg_margin_err?: number;
  forest_games?: number;
  /** Negative = the model beat Elo alone. */
  vs_elo?: NbaPaired;
  /** Graded games that had a closing line. */
  with_line?: number;
  on_line_games?: NbaOnLineStats;
  /** Positive = the closing line was better than the model. */
  vs_close?: NbaPaired;
}

export interface NbaLedger extends NbaWindowStats {
  first_date?: string;
  last_date?: string;
  by_month?: Record<string, NbaWindowStats>;
  rolling?: Record<string, NbaWindowStats>;
}

export interface NbaFuturesTeam {
  team: string;
  abbr: string;
  conference: string;
  wins: number;
  losses: number;
  elo?: number;
  exp_wins: number;
  wins_p10: number;
  wins_p90: number;
  avg_seed: number;
  p_top6: number;
  p_playin: number;
  p_playoffs: number;
  p_one_seed: number;
  p_conf: number;
  p_title: number;
}

export interface NbaFutures {
  season?: number;
  sims?: number;
  played_games?: number;
  remaining_games?: number;
  /** "no_games" when there is nothing left to simulate. */
  status?: string;
  teams?: NbaFuturesTeam[];
  tiebreakers?: string;
}

export interface NbaCupTeam {
  team: string;
  abbr: string;
  conference: string;
  seed: number;
  elo?: number;
  p_semis: number;
  p_final: number;
  p_title: number;
}

export interface NbaCupGame {
  round: string;
  conference?: string | null;
  home: string;
  away: string;
  date?: string | null;
  final?: boolean;
  winner?: string | null;
  home_score?: number | null;
  away_score?: number | null;
  p_home?: number | null;
  model?: NbaModelName | null;
  game_id?: number | string;
}

export interface NbaCup {
  season?: number;
  sims?: number;
  teams?: NbaCupTeam[];
  /** The four quarter-finals, in bracket order: East 1 v 4 and 2 v 3,
   * then the same in the West. */
  bracket?: NbaCupGame[];
  /** The semi-finals and the final as scheduled, with the score once
   * played. Absent in older files. */
  later?: NbaCupGame[];
  live?: boolean;
  next_round?: string | null;
  final_site?: string;
  semifinal_site?: string;
  champion?: string | null;
}

export interface NbaFeed {
  source?: string;
  newest?: string | null;
  age_days?: number | null;
  tolerance_days?: number | null;
  rows?: number;
  fresh?: boolean;
}

/** Every team's projected Elo from the season simulation:
 * `[ISO date, median run, 10th pct, 90th pct]` per checkpoint, opening on
 * today's actual rating, keyed by abbreviation like `elo_history`. The
 * middle value is one real simulated season, not an average. */
export interface NbaEloProjection {
  season?: number;
  sims: number;
  from_date?: string;
  teams: Record<string, [string, number, number, number][]>;
  /** Whole simulated seasons per team, one rating per checkpoint. Path `i`
   * of every team comes from the same simulated season. */
  samples?: Record<string, number[][]>;
}

export interface NbaTrackerArm {
  arm: string;
  label: string;
  games: number;
  log_loss?: number;
  accuracy?: number;
  brier?: number;
  /** Paired log-loss difference from the last pick before tip, on the
   * games both were graded on. Positive = worse. */
  vs_last?: { games: number; mean: number; se?: number | null };
}

export interface NbaTrackerShare {
  n: number;
  share: number | null;
  se: number | null;
}

export interface NbaTrackerFeed {
  when: string;
  team_games: number;
  median_minutes_to_tip?: number;
  out_played: NbaTrackerShare;
  rotation_sat_unlisted: NbaTrackerShare;
  top3_sat_unlisted: NbaTrackerShare;
  official_agreement: NbaTrackerShare;
}

export interface NbaStarArm {
  arm: string;
  label: string;
  log_loss: number;
  brier: number;
}

/** The injury-timing tracker (`nba/daily/tracker.py`): every kind of
 * pick graded on the same games, how accurate the live injury feed has
 * been, the star play model's scorecard and the switch rule's status. */
export interface NbaTracker {
  as_of?: string;
  games?: {
    graded: number;
    first_date?: string;
    last_date?: string;
    arms?: NbaTrackerArm[];
    last_pick_came_from?: Record<string, number>;
    median_minutes_to_tip?: number;
    blend_weight_on_last_pick?: number;
  };
  feed?: NbaTrackerFeed[];
  official_report_backtest?: {
    when: string; out_played: number; rotation_sat_unlisted: number; top3_sat_unlisted: number;
  }[];
  stars?: {
    graded: number;
    first_date?: string;
    last_date?: string;
    arms?: NbaStarArm[];
    last_night?: { date: string; stars: number; played: number; arms: NbaStarArm[] };
    blend_weight_on_report?: number;
  };
  switch?: { games: number; needed: number; ready: boolean; verdict: string; text: string };
  runs?: { scheduled_runs: number; median_delay_min?: number | null; max_delay_min?: number | null };
}

export interface NbaLatest {
  generated_at?: string;
  run_date?: string;
  /** "eve", "am" or "pm": what the run was by the Eastern clock when it started. */
  run?: string;
  run_info?: { started_utc?: string; label?: string; delay_min?: number | null } | null;
  season?: number;
  season_label?: string;
  model?: NbaModelInfo;
  params?: Record<string, number>;
  availability?: { provider?: string; star_status_note?: string };
  ratings?: NbaRating[];
  slate?: NbaSlateRow[];
  graded_today?: NbaGradedRow[];
  graded_recent?: NbaGradedRow[];
  ledger?: NbaLedger;
  futures?: NbaFutures;
  cup?: NbaCup | null;
  feeds?: Record<string, NbaFeed>;
  /** Each team's Elo through the season: `{ abbr: [[ISO date, elo], ...] }`. */
  elo_history?: Record<string, [string, number][]>;
  elo_projection?: NbaEloProjection | Record<string, never>;
  tracker?: NbaTracker | null;
}

const data = latest as unknown as NbaLatest;

export function getNbaLatest(): NbaLatest {
  return data;
}

/** "19:00" -> "7:00 PM". The feed is already in US Eastern. */
export function fmtTip(tip: string | null | undefined): string {
  if (!tip) return DASH;
  const m = /^(\d{1,2}):(\d{2})/.exec(tip);
  if (!m) return tip;
  const hour = Number(m[1]);
  const suffix = hour >= 12 ? 'PM' : 'AM';
  return `${hour % 12 === 0 ? 12 : hour % 12}:${m[2]} ${suffix}`;
}

/**
 * An expected home margin the way a bettor reads it: the favoured side and
 * the points it gives, so a home margin of +3.0 reads "ATL -3.0" and one of
 * -9.4 reads "SAS -9.4". A dead-even line reads PK.
 */
export function fmtTeamLine(
  homeMargin: number | null | undefined,
  homeAbbr: string,
  awayAbbr: string,
): string {
  if (missing(homeMargin)) return DASH;
  const m = homeMargin as number;
  if (Math.abs(m) < 0.05) return 'PK';
  return `${m > 0 ? homeAbbr : awayAbbr} -${Math.abs(m).toFixed(1)}`;
}

/** The abbreviation of whichever side a full team name refers to. */
export function sideAbbr(
  team: string | null | undefined,
  row: { home_team: string; away_team: string; home_abbr: string; away_abbr: string },
): string {
  if (!team) return DASH;
  if (team === row.home_team) return row.home_abbr;
  if (team === row.away_team) return row.away_abbr;
  return team;
}

/** A home win probability turned to the picked side's point of view. */
export function forSide(pHome: number | null | undefined, pickedHome: boolean): number | null {
  if (missing(pHome)) return null;
  return pickedHome ? (pHome as number) : 1 - (pHome as number);
}

/** "NBA Cup - Quarterfinals" -> "Quarterfinals"; empty when not a Cup game. */
export function cupRoundLabel(round: string | null | undefined): string {
  return (round ?? '').replace(/^NBA Cup\s*[-:]\s*/i, '').trim();
}

/** "forest" -> "Forest", "elo" -> "Elo". */
export function modelLabel(model: string | null | undefined): string {
  if (!model) return DASH;
  return model.charAt(0).toUpperCase() + model.slice(1);
}

/** Abbreviation for a full team name, from the ratings table. */
export function abbrFor(team: string | null | undefined): string {
  if (!team) return DASH;
  return (data.ratings ?? []).find((r) => r.team === team)?.abbr ?? team;
}
