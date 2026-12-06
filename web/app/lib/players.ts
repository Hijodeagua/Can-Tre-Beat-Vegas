/**
 * Player-comparison data and maths.
 *
 * The files under `public/data/soccer/players/` are written by the
 * exporters in `soccer/clubs/data/` (`understat_players.py` owns the
 * format; `espn_players.py`, `asa_players.py` and `players_from_mirrors.py`
 * fill it): an `index.json` listing the seasons and one `<year>.json` per
 * season, each a column list plus rows. A row may be shorter than the
 * column list - trailing blanks are not written.
 * Unlike every other data file on the site these are fetched in the
 * browser rather than imported at build time - a season is a few hundred
 * kB and the page only ever needs the seasons someone actually picks.
 *
 * Everything below the loaders is pure: a stat catalogue, the value of a
 * stat for a player in either display mode, and percentile rank inside a
 * peer pool. The page is those three things and a table.
 */

/** Must match `basePath` in next.config.mjs - `fetch` does not get it for free. */
const BASE = '/vegas';
const DIR = `${BASE}/data/soccer/players`;

export type PositionGroup = 'GK' | 'DF' | 'MF' | 'FW';

export interface PlayerSeason {
  /** `<season key>:<league>:<understat id>` - unique across the whole dataset. */
  key: string;
  season: number;
  seasonLabel: string;
  id: string;
  name: string;
  team: string;
  league: string;
  /** Understat's raw role string, e.g. "F M S". */
  pos: string;
  group: PositionGroup | null;
  games: number | null;
  min: number;
  goals: number | null;
  assists: number | null;
  shots: number | null;
  key_passes: number | null;
  xg: number | null;
  xa: number | null;
  npg: number | null;
  npxg: number | null;
  xgchain: number | null;
  xgbuildup: number | null;
  yellow: number | null;
  red: number | null;
  /* Defending, pressing and goalkeeping come from other sources and are
     blank wherever those sources have nothing (see the page footnote). */
  tackles?: number | null;
  interceptions?: number | null;
  clearances?: number | null;
  blocks?: number | null;
  recoveries?: number | null;
  pressures?: number | null;
  pressures_won?: number | null;
  pressures_att3?: number | null;
  saves?: number | null;
  ga?: number | null;
  goals_prevented?: number | null;
  /* Shots on target, fouls and passing: ESPN box scores, Opta and ASA. */
  sot?: number | null;
  fouls?: number | null;
  fouled?: number | null;
  passes?: number | null;
  pass_cmp?: number | null;
  /** Passes completed over what ASA's xPass model expected (MLS only). */
  pass_oe?: number | null;
  /* ASA goals added above the positional average (MLS only). */
  gplus?: number | null;
  gp_shoot?: number | null;
  gp_receive?: number | null;
  gp_pass?: number | null;
  gp_dribble?: number | null;
  gp_interrupt?: number | null;
  gp_foul?: number | null;
}

/** Where a league-season's rows came from (understat_players.SOURCE_LABELS). */
export type SourceKey = 'understat' | 'opta' | 'espn' | 'asa';

export interface SeasonEntry {
  key: number;
  label: string;
  file: string;
  players: number;
  leagues: string[];
  /** League -> source of its rows in this season file. */
  sources?: Record<string, SourceKey>;
}

/** The source of one league's rows in one season, when the index says. */
export function sourceOf(index: PlayerIndex, season: number, league: string): SourceKey | null {
  return index.seasons.find((s) => s.key === season)?.sources?.[league] ?? null;
}

/**
 * How a season reads in a picker. MLS plays a calendar year, so the file
 * for 2026-27 also holds MLS 2026 - say so, or an MLS reader has no way
 * to know which entry is "this season".
 */
export function seasonOptionLabel(s: SeasonEntry): string {
  return s.leagues.includes('mls') ? `${s.label} · MLS ${s.key}` : s.label;
}

export interface PlayerIndex {
  generated_at: string;
  source: string;
  leagues: Record<string, string>;
  seasons: SeasonEntry[];
}

/** null when the export has never run (no index.json yet) - not an error. */
export async function loadIndex(): Promise<PlayerIndex | null> {
  const res = await fetch(`${DIR}/index.json`);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`index.json: HTTP ${res.status}`);
  return (await res.json()) as PlayerIndex;
}

const seasonCache = new Map<number, Promise<PlayerSeason[]>>();

export function loadSeason(entry: SeasonEntry): Promise<PlayerSeason[]> {
  let hit = seasonCache.get(entry.key);
  if (!hit) {
    hit = fetch(`${DIR}/${entry.file}`)
      .then((res) => {
        if (!res.ok) throw new Error(`${entry.file}: HTTP ${res.status}`);
        return res.json();
      })
      .then((body: { columns: string[]; rows: unknown[][] }) =>
        body.rows.map((values) => {
          const row: Record<string, unknown> = {};
          // A row stops at its last known value; the rest are blanks.
          body.columns.forEach((c, i) => {
            row[c] = values[i] ?? null;
          });
          return {
            ...(row as unknown as PlayerSeason),
            key: `${entry.key}:${row.league}:${row.id}`,
            season: entry.key,
            // MLS plays a calendar year: its rows in the 2026-27 file are MLS 2026.
            seasonLabel: row.league === 'mls' ? String(entry.key) : entry.label,
            min: Number(row.min) || 0,
          };
        }),
      );
    hit.catch(() => seasonCache.delete(entry.key));
    seasonCache.set(entry.key, hit);
  }
  return hit;
}

/* ------------------------------------------------------------------ */
/* stat catalogue                                                      */
/* ------------------------------------------------------------------ */

export type Mode = 'p90' | 'total';

export interface StatDef {
  key: string;
  label: string;
  /** Column header in the similar-players table; defaults to `label`. */
  short?: string;
  /** Longer explanation, shown as the row's tooltip. */
  hint?: string;
  section:
    | 'Playing time' | 'Shooting' | 'Creation' | 'Passing' | 'Possession chains'
    | 'Goals added' | 'Defending' | 'Pressing' | 'Goalkeeping' | 'Discipline';
  /**
   * `count` divides by 90s in per-90 mode; `raw` is shown as-is in both
   * (minutes, appearances, and ratios that are already rates).
   */
  kind: 'count' | 'raw';
  value: (p: PlayerSeason) => number | null;
  digits: { p90: number; total: number };
  /** Lower is better (cards): the percentile is flipped so a long bar is always good. */
  lowerBetter?: boolean;
  /** Left out of the similarity distance (volume and discipline say little about style). */
  noSimilarity?: boolean;
  /** No percentile: the number is context, not a skill (appearances). */
  noRank?: boolean;
}

type Num = number | null | undefined;
const sum = (a: Num, b: Num) => (a == null || b == null ? null : a + b);
const sub = (a: Num, b: Num) => (a == null || b == null ? null : a - b);
const ratio = (a: Num, b: Num) => (a == null || b == null || b <= 0 ? null : a / b);
const pctOf = (a: Num, b: Num) => {
  const r = ratio(a, b);
  return r === null ? null : r * 100;
};

export const STATS: StatDef[] = [
  { key: 'games', label: 'Appearances', section: 'Playing time', kind: 'raw',
    value: (p) => p.games, digits: { p90: 0, total: 0 }, noSimilarity: true, noRank: true },
  { key: 'min', label: 'Minutes', section: 'Playing time', kind: 'raw',
    value: (p) => p.min, digits: { p90: 0, total: 0 }, noSimilarity: true },

  { key: 'goals', label: 'Goals', section: 'Shooting', kind: 'count',
    value: (p) => p.goals, digits: { p90: 2, total: 0 }, noSimilarity: true },
  { key: 'npg', short: 'npG', label: 'Non-penalty goals', section: 'Shooting', kind: 'count',
    value: (p) => p.npg, digits: { p90: 2, total: 0 } },
  { key: 'xg', label: 'xG', hint: 'Expected goals, penalties included', section: 'Shooting',
    kind: 'count', value: (p) => p.xg, digits: { p90: 2, total: 1 }, noSimilarity: true },
  { key: 'npxg', label: 'npxG', hint: 'Non-penalty expected goals', section: 'Shooting',
    kind: 'count', value: (p) => p.npxg, digits: { p90: 2, total: 1 } },
  { key: 'shots', label: 'Shots', section: 'Shooting', kind: 'count',
    value: (p) => p.shots, digits: { p90: 2, total: 0 } },
  { key: 'sot', short: 'SoT', label: 'Shots on target', section: 'Shooting', kind: 'count',
    value: (p) => p.sot ?? null, digits: { p90: 2, total: 0 }, noSimilarity: true },
  { key: 'sot_pct', short: 'SoT%', label: 'Shot accuracy %',
    hint: 'Shots on target as a share of all shots', section: 'Shooting', kind: 'raw',
    value: (p) => pctOf(p.sot, p.shots), digits: { p90: 1, total: 1 }, noSimilarity: true },
  { key: 'npxg_shot', short: 'npxG/Sh', label: 'npxG per shot',
    hint: 'Average chance quality. Uses all shots, so penalty takers read slightly low.',
    section: 'Shooting', kind: 'raw', value: (p) => ratio(p.npxg, p.shots),
    digits: { p90: 2, total: 2 } },
  { key: 'g_minus_xg', label: 'npG − npxG',
    hint: 'Finishing over or under expectation. Noisy inside one season.',
    section: 'Shooting', kind: 'count', value: (p) => sub(p.npg, p.npxg),
    digits: { p90: 2, total: 1 }, noSimilarity: true },

  { key: 'assists', label: 'Assists', section: 'Creation', kind: 'count',
    value: (p) => p.assists, digits: { p90: 2, total: 0 }, noSimilarity: true },
  { key: 'xa', label: 'xA', hint: 'Expected assists: the xG of the shots a player set up',
    section: 'Creation', kind: 'count', value: (p) => p.xa, digits: { p90: 2, total: 1 } },
  { key: 'key_passes', short: 'KP', label: 'Key passes', hint: 'Passes leading directly to a shot',
    section: 'Creation', kind: 'count', value: (p) => p.key_passes, digits: { p90: 2, total: 0 } },
  { key: 'npxg_xa', label: 'npxG + xA', section: 'Creation', kind: 'count',
    value: (p) => sum(p.npxg, p.xa), digits: { p90: 2, total: 1 }, noSimilarity: true },

  { key: 'passes', short: 'Pass', label: 'Passes attempted', section: 'Passing', kind: 'count',
    value: (p) => p.passes ?? null, digits: { p90: 1, total: 0 } },
  { key: 'pass_pct', short: 'Pass%', label: 'Pass completion %', section: 'Passing', kind: 'raw',
    value: (p) => pctOf(p.pass_cmp, p.passes), digits: { p90: 1, total: 1 } },
  { key: 'pass_oe', short: 'Pass+', label: 'Passes over expected per 100',
    hint: 'Completed passes beyond what American Soccer Analysis’s xPass model expected of '
      + 'the passes he tried, per 100 attempts. Credits hard passes, not safe ones.',
    section: 'Passing', kind: 'raw', value: (p) => pctOf(p.pass_oe, p.passes),
    digits: { p90: 2, total: 2 } },

  { key: 'xgchain', label: 'xGChain',
    hint: 'xG of every possession the player touched that ended in a shot',
    section: 'Possession chains', kind: 'count', value: (p) => p.xgchain,
    digits: { p90: 2, total: 1 } },
  { key: 'xgbuildup', short: 'xGBuild', label: 'xGBuildup',
    hint: 'xGChain without the shot and the key pass: involvement earlier in the move',
    section: 'Possession chains', kind: 'count', value: (p) => p.xgbuildup,
    digits: { p90: 2, total: 1 } },

  { key: 'gplus', short: 'g+', label: 'Goals added (g+)',
    hint: 'American Soccer Analysis: how much every touch changed his team’s chance of '
      + 'scoring and conceding, above the average player at his position',
    section: 'Goals added', kind: 'count', value: (p) => p.gplus ?? null,
    digits: { p90: 2, total: 2 }, noSimilarity: true },
  { key: 'gp_shoot', short: 'g+ Sh', label: 'g+ shooting', section: 'Goals added', kind: 'count',
    value: (p) => p.gp_shoot ?? null, digits: { p90: 2, total: 2 } },
  { key: 'gp_receive', short: 'g+ Rec', label: 'g+ receiving',
    hint: 'Getting on the ball in dangerous places', section: 'Goals added', kind: 'count',
    value: (p) => p.gp_receive ?? null, digits: { p90: 2, total: 2 } },
  { key: 'gp_pass', short: 'g+ Pas', label: 'g+ passing', section: 'Goals added', kind: 'count',
    value: (p) => p.gp_pass ?? null, digits: { p90: 2, total: 2 } },
  { key: 'gp_dribble', short: 'g+ Dri', label: 'g+ dribbling', section: 'Goals added',
    kind: 'count', value: (p) => p.gp_dribble ?? null, digits: { p90: 2, total: 2 } },
  { key: 'gp_interrupt', short: 'g+ Def', label: 'g+ interrupting',
    hint: 'Tackles, interceptions, blocks, clearances and recoveries: ASA’s defending',
    section: 'Goals added', kind: 'count', value: (p) => p.gp_interrupt ?? null,
    digits: { p90: 2, total: 2 } },
  { key: 'gp_foul', short: 'g+ Foul', label: 'g+ fouling',
    hint: 'Fouls won minus fouls given away, in goals', section: 'Goals added', kind: 'count',
    value: (p) => p.gp_foul ?? null, digits: { p90: 2, total: 2 } },

  { key: 'tackles', label: 'Tackles', section: 'Defending', kind: 'count',
    value: (p) => p.tackles ?? null, digits: { p90: 2, total: 0 } },
  { key: 'interceptions', short: 'Int', label: 'Interceptions', section: 'Defending',
    kind: 'count', value: (p) => p.interceptions ?? null, digits: { p90: 2, total: 0 } },
  { key: 'tkl_int', label: 'Tackles + interceptions', section: 'Defending', kind: 'count',
    value: (p) => sum(p.tackles, p.interceptions), digits: { p90: 2, total: 0 },
    noSimilarity: true },
  { key: 'clearances', short: 'Clr', label: 'Clearances', section: 'Defending', kind: 'count',
    value: (p) => p.clearances ?? null, digits: { p90: 2, total: 0 } },
  { key: 'blocks', label: 'Blocks', hint: 'Shots blocked', section: 'Defending', kind: 'count',
    value: (p) => p.blocks ?? null, digits: { p90: 2, total: 0 } },
  { key: 'recoveries', short: 'Rec', label: 'Recoveries', hint: 'Loose balls won',
    section: 'Defending', kind: 'count', value: (p) => p.recoveries ?? null,
    digits: { p90: 2, total: 0 } },

  { key: 'pressures', short: 'Press', label: 'Pressures',
    hint: 'Times the player closed down an opponent on the ball (StatsBomb, 2017-18 to 2021-22)',
    section: 'Pressing', kind: 'count', value: (p) => p.pressures ?? null,
    digits: { p90: 1, total: 0 } },
  { key: 'pressures_won', label: 'Successful pressures',
    hint: 'Pressures where the team won the ball back within five seconds',
    section: 'Pressing', kind: 'count', value: (p) => p.pressures_won ?? null,
    digits: { p90: 1, total: 0 }, noSimilarity: true },
  { key: 'press_pct', short: 'Press%', label: 'Pressure success %', section: 'Pressing',
    kind: 'raw', value: (p) => pctOf(p.pressures_won, p.pressures),
    digits: { p90: 1, total: 1 } },
  { key: 'pressures_att3', short: 'Press A3', label: 'Final-third pressures',
    hint: 'Pressures in the attacking third: the high press', section: 'Pressing',
    kind: 'count', value: (p) => p.pressures_att3 ?? null, digits: { p90: 1, total: 0 } },

  { key: 'saves', label: 'Saves', section: 'Goalkeeping', kind: 'count',
    value: (p) => p.saves ?? null, digits: { p90: 2, total: 0 } },
  { key: 'save_pct', short: 'Save%', label: 'Save %',
    hint: 'Saves as a share of saves plus goals conceded', section: 'Goalkeeping',
    kind: 'raw', value: (p) => pctOf(p.saves, sum(p.saves, p.ga)),
    digits: { p90: 1, total: 1 } },
  { key: 'ga', short: 'GA', label: 'Goals conceded', section: 'Goalkeeping', kind: 'count',
    value: (p) => p.ga ?? null, digits: { p90: 2, total: 0 }, lowerBetter: true,
    noSimilarity: true },
  { key: 'goals_prevented', short: 'GPrev', label: 'Goals prevented',
    hint: 'Expected goals from the shots on target faced, minus goals conceded',
    section: 'Goalkeeping', kind: 'count', value: (p) => p.goals_prevented ?? null,
    digits: { p90: 2, total: 1 } },

  { key: 'yellow', label: 'Yellow cards', section: 'Discipline', kind: 'count',
    value: (p) => p.yellow, digits: { p90: 2, total: 0 }, lowerBetter: true, noSimilarity: true },
  { key: 'red', label: 'Red cards', section: 'Discipline', kind: 'count',
    value: (p) => p.red, digits: { p90: 2, total: 0 }, lowerBetter: true, noSimilarity: true },
  { key: 'fouls', label: 'Fouls committed', section: 'Discipline', kind: 'count',
    value: (p) => p.fouls ?? null, digits: { p90: 2, total: 0 }, lowerBetter: true,
    noSimilarity: true },
  { key: 'fouled', label: 'Fouls drawn', section: 'Discipline', kind: 'count',
    value: (p) => p.fouled ?? null, digits: { p90: 2, total: 0 } },
];

/** A stat's value for a player in the chosen display mode; null when unknown. */
export function statValue(stat: StatDef, p: PlayerSeason, mode: Mode): number | null {
  const v = stat.value(p);
  if (v === null || v === undefined || Number.isNaN(v)) return null;
  if (stat.kind === 'raw' || mode === 'total') return v;
  return p.min > 0 ? (v * 90) / p.min : null;
}

/** Stats that are a difference from a baseline: a positive one reads better with its plus. */
const SIGNED: ReadonlySet<string> = new Set([
  'g_minus_xg', 'goals_prevented', 'pass_oe', 'gplus', 'gp_shoot', 'gp_receive', 'gp_pass',
  'gp_dribble', 'gp_interrupt', 'gp_foul',
]);

export function fmtStat(stat: StatDef, value: number | null, mode: Mode): string {
  if (value === null) return '—';
  const digits = stat.kind === 'raw' ? stat.digits.total : stat.digits[mode];
  const s = value.toFixed(digits);
  // "-0.00" is a zero; and a signed stat reads better with its plus.
  const clean = Number(s) === 0 ? (0).toFixed(digits) : s;
  return SIGNED.has(stat.key) && Number(clean) > 0 ? `+${clean}` : clean;
}

/* ------------------------------------------------------------------ */
/* peer pools and percentiles                                          */
/* ------------------------------------------------------------------ */

export type MinutesRule = 'auto' | number;
export type Scope = 'top5' | 'league';

/** The leagues the "Top 5 leagues" pool is made of. */
const TOP5 = new Set(['epl', 'la_liga', 'bundesliga', 'serie_a', 'ligue_1']);

/**
 * The scope a player is actually ranked in. A player outside the five
 * (MLS) is always ranked inside his own league: he is not a top-5 player,
 * and his numbers come from a different provider's xG model.
 */
export function effectiveScope(subject: PlayerSeason, scope: Scope): Scope {
  return TOP5.has(subject.league) ? scope : 'league';
}

/**
 * The minutes floor for a season's pool. `auto` is 900 for a finished
 * season and a third of the most-used player's minutes for one in
 * progress (rounded to 50), so a November comparison is not a pool of
 * nobody.
 */
export function minutesFloor(rule: MinutesRule, season: PlayerSeason[]): number {
  if (rule !== 'auto') return rule;
  let max = 0;
  for (const p of season) if (p.min > max) max = p.min;
  return Math.min(900, Math.max(90, Math.round(max / 3 / 50) * 50));
}

/**
 * The players a subject is ranked against: same season, same position
 * group, at or above the minutes floor, in all five leagues or only the
 * subject's own. The subject is always a member, so a player under the
 * floor still gets a rank (the page marks it as a small sample).
 */
export function peerPool(
  subject: PlayerSeason,
  season: PlayerSeason[],
  opts: { group: PositionGroup | null; floor: number; scope: Scope },
): PlayerSeason[] {
  const scope = effectiveScope(subject, opts.scope);
  const pool = season.filter(
    (p) =>
      p.group === opts.group &&
      p.min >= opts.floor &&
      (scope === 'top5' ? TOP5.has(p.league) : p.league === subject.league),
  );
  if (!pool.some((p) => p.key === subject.key)) pool.push(subject);
  return pool;
}

/**
 * Percentile rank, 0-100: the share of the pool strictly below the value
 * plus half of those level with it (mid-rank, so a pool where everyone
 * has zero red cards reads 50, not 0 or 100). Flipped for lower-is-better
 * stats. null when the subject has no value or the pool is too small to
 * mean anything.
 */
export function percentile(
  stat: StatDef,
  subject: PlayerSeason,
  pool: PlayerSeason[],
  mode: Mode,
): number | null {
  if (stat.noRank) return null;
  const v = statValue(stat, subject, mode);
  if (v === null) return null;
  let below = 0;
  let level = 0;
  let n = 0;
  for (const p of pool) {
    const x = statValue(stat, p, mode);
    if (x === null) continue;
    n += 1;
    if (x < v) below += 1;
    else if (x === v) level += 1;
  }
  if (n < MIN_POOL) return null;
  const pct = ((below + level / 2) / n) * 100;
  return Math.round(stat.lowerBetter ? 100 - pct : pct);
}

/** Below this many ranked peers a percentile is not shown. */
export const MIN_POOL = 10;

/** The stats a playing-style profile is made of (everything not flagged `noSimilarity`). */
export const PROFILE_STATS = STATS.filter((s) => !s.noSimilarity);

export interface SimilarPlayer {
  player: PlayerSeason;
  /** 0-100: 100 minus the typical percentile gap to the subject across the profile. */
  score: number;
  /** Percentile per PROFILE_STATS entry, same order. */
  profile: (number | null)[];
}

/**
 * Similar players, found from the percentiles themselves: every player in
 * the pool gets a profile (their per-90 percentile in each PROFILE_STATS
 * entry, ranked in that same pool), and the closest profiles to the
 * subject's win. "Closest" is the root-mean-square percentile gap, so two
 * players who are 90th/85th/40th in the same places match, whatever their
 * raw numbers. Returns the subject's own profile alongside.
 */
const GK_IGNORED_SECTIONS: ReadonlySet<string> = new Set(['Shooting', 'Creation', 'Pressing']);
/** Share of the subject's profile stats a candidate must also have to be matched. */
const MIN_PROFILE_OVERLAP = 0.75;
/**
 * Fewer profile stats than this and "most similar" is not shown: a
 * box-score season (goals, shots, fouls drawn) says who shoots as often,
 * not who plays alike.
 */
export const MIN_PROFILE_STATS = 5;

export function similarPlayers(
  subject: PlayerSeason,
  pool: PlayerSeason[],
  count = 10,
): { subject: (number | null)[]; similar: SimilarPlayer[] } {
  // A keeper's shooting and chance-creation percentiles are ranks among
  // zeros; matching on them pairs keepers at random. Leave them out.
  const skip = subject.group === 'GK' ? GK_IGNORED_SECTIONS : null;
  const profile = (p: PlayerSeason) =>
    PROFILE_STATS.map((stat) =>
      skip?.has(stat.section) ? null : percentile(stat, p, pool, 'p90'));
  const me = profile(subject);
  const mine = me.filter((x) => x !== null).length;
  const similar = pool
    .filter((p) => p.key !== subject.key && p.id !== subject.id)
    .map((player) => {
      const theirs = profile(player);
      let total = 0;
      let n = 0;
      theirs.forEach((x, i) => {
        const mine = me[i];
        if (x === null || mine === null) return;
        total += (x - mine) ** 2;
        n += 1;
      });
      // A candidate missing most of what the subject is measured on (the
      // defending and keeping feeds only cover regulars) is not comparable:
      // matching on the few stats left would rank them above real matches.
      const comparable = n > 0 && n >= Math.ceil(mine * MIN_PROFILE_OVERLAP);
      return { player, profile: theirs, gap: comparable ? Math.sqrt(total / n) : null };
    })
    .filter((c): c is typeof c & { gap: number } => c.gap !== null)
    .sort((a, b) => a.gap - b.gap)
    .slice(0, count)
    .map(({ player, profile: theirs, gap }) => ({
      player, profile: theirs, score: Math.max(0, Math.round(100 - gap)),
    }));
  return { subject: me, similar };
}

/** 1 -> "1st", 92 -> "92nd", 13 -> "13th". */
export function ordinal(n: number): string {
  const tens = n % 100;
  if (tens >= 11 && tens <= 13) return `${n}th`;
  return `${n}${['th', 'st', 'nd', 'rd'][n % 10] ?? 'th'}`;
}

/** "José Giménez" matches "jose gim". */
export function fold(text: string): string {
  return text.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();
}

export const GROUP_LABEL: Record<PositionGroup, string> = {
  GK: 'Goalkeepers',
  DF: 'Defenders',
  MF: 'Midfielders',
  FW: 'Forwards',
};

/* ------------------------------------------------------------------ */
/* profile page: bios, fixed pools, section order, colour scale        */
/* ------------------------------------------------------------------ */

/**
 * Who a player is, from `bio.json` (soccer/clubs/data/player_bio.py).
 * Every field is optional: what no source publishes is simply absent and
 * the page prints a dash for it.
 */
export interface PlayerBio {
  dob?: string | null;
  height_cm?: number | null;
  weight_kg?: number | null;
  foot?: string | null;
  nation?: string | null;
  /** Detailed position: CF, CB, DM… (Transfermarkt) or ASA's ST, W, FB… */
  position?: string | null;
  /** FotMob player id; the headshot URL is built from it at render time. */
  fotmob_id?: number | null;
  /** Shirt number by season key. */
  shirts?: Record<string, number> | null;
}

export interface BioFile {
  bios: Record<string, PlayerBio>;
  /** Player id -> the `<season key>:<league>` rows he has, oldest first. */
  careers: Record<string, { season: number; league: string }[]>;
}

let bioCache: Promise<BioFile> | null = null;

/** Never rejects: a missing or broken bio.json is an empty one, and the
 * page still shows every stat. */
export function loadBios(): Promise<BioFile> {
  if (!bioCache) {
    bioCache = fetch(`${DIR}/bio.json`)
      .then((res) => (res.ok ? res.json() : null))
      .then((body: {
        columns: string[];
        players: Record<string, unknown[]>;
        career_leagues?: string[];
        careers?: Record<string, number[]>;
      } | null) => {
        const out: BioFile = { bios: {}, careers: {} };
        if (!body) return out;
        for (const [id, values] of Object.entries(body.players ?? {})) {
          const bio: Record<string, unknown> = {};
          body.columns.forEach((c, i) => {
            if (values[i] !== null && values[i] !== undefined) bio[c] = values[i];
          });
          out.bios[id] = bio as PlayerBio;
        }
        const leagues = body.career_leagues ?? [];
        for (const [id, codes] of Object.entries(body.careers ?? {})) {
          out.careers[id] = codes.map((code) => ({
            season: Math.floor(code / 10),
            league: leagues[code % 10],
          }));
        }
        return out;
      })
      .catch(() => ({ bios: {}, careers: {} }));
  }
  return bioCache;
}

export function headshotUrl(bio: PlayerBio | undefined): string | null {
  return bio?.fotmob_id
    ? `https://images.fotmob.com/image_resources/playerimages/${bio.fotmob_id}.png`
    : null;
}

/** Whole years between an ISO date of birth and `on`; null for a bad date. */
export function ageOn(dob: string | null | undefined, on: Date): number | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(dob ?? '');
  if (!m) return null;
  const [y, mo, d] = [Number(m[1]), Number(m[2]), Number(m[3])];
  let age = on.getUTCFullYear() - y;
  if (on.getUTCMonth() + 1 < mo || (on.getUTCMonth() + 1 === mo && on.getUTCDate() < d)) age -= 1;
  return age >= 0 && age < 100 ? age : null;
}

/**
 * The date a player's age is quoted for. The current season is "today";
 * a past one is its midpoint - 1 January for a European season, 1 July
 * for an MLS calendar year - so a 2017-18 page shows how old he was then.
 */
export function ageDate(player: PlayerSeason, isCurrent: boolean, today: Date): Date {
  if (isCurrent) return today;
  return player.league === 'mls'
    ? new Date(Date.UTC(player.season, 6, 1))
    : new Date(Date.UTC(player.season + 1, 0, 1));
}

export function isTop5(league: string): boolean {
  return TOP5.has(league);
}

/**
 * Section order for one player's table. Keepers lead with goalkeeping
 * and drop the sections that are ranks among zeros for them.
 */
export function sectionsFor(group: PositionGroup | null): StatDef['section'][] {
  const all = Array.from(new Set(STATS.map((s) => s.section)));
  if (group !== 'GK') return all;
  const skip = new Set<string>(['Shooting', 'Creation', 'Pressing', 'Goalkeeping']);
  return ['Goalkeeping', ...all.filter((s) => !skip.has(s))];
}

/**
 * Percentile -> colour: red at 0, yellow at 50, green at 100, blended
 * smoothly in between. The three anchors are light enough that the dark
 * ink below clears 4.5:1 on every step, and the chip carries its own
 * background, so it reads the same on the light and the dark theme.
 */
const SCALE: [number, number, number][] = [[229, 96, 79], [242, 210, 75], [76, 184, 114]];
export const PCT_INK = '#0f172a';

export function pctColor(pct: number): string {
  const t = Math.min(100, Math.max(0, pct)) / 50;
  const [a, b] = t <= 1 ? [SCALE[0], SCALE[1]] : [SCALE[1], SCALE[2]];
  const f = t <= 1 ? t : t - 1;
  const mix = a.map((x, i) => Math.round(x + (b[i] - x) * f));
  return `rgb(${mix[0]}, ${mix[1]}, ${mix[2]})`;
}

/** Badge colours per league: a fixed identity, not a theme colour. */
export const LEAGUE_BADGE: Record<string, { bg: string; ink: string }> = {
  epl: { bg: '#3d195b', ink: '#ffffff' },
  la_liga: { bg: '#b3261e', ink: '#ffffff' },
  bundesliga: { bg: '#1f2937', ink: '#ffffff' },
  serie_a: { bg: '#0b5ea8', ink: '#ffffff' },
  ligue_1: { bg: '#0d6b4f', ink: '#ffffff' },
  mls: { bg: '#8a5a00', ink: '#ffffff' },
};
