/**
 * The player-profile engine shared by the NFL, NBA and college football
 * pages. It is the soccer page's logic (app/lib/players.ts) with the
 * sport taken out: a sport is a `SportPlayersConfig` - its position
 * groups, stat catalogue, rate modes and sample floors - and everything
 * here works from that. Soccer keeps its own module untouched.
 *
 * Data is the same three files per sport under `public/data/<sport>/players/`
 * (see common/player_pages.py): `index.json`, one `<season>.json` of
 * columns + rows, and `bio.json`. They are fetched in the browser on
 * demand, never imported at build time.
 */
import { fold, MIN_POOL, ordinal, pctColor, PCT_INK } from '@/app/lib/players';

export { fold, MIN_POOL, ordinal, pctColor, PCT_INK };

/** Must match `basePath` in next.config.mjs - `fetch` does not get it for free. */
const BASE = '/vegas';

/* eslint-disable @typescript-eslint/no-explicit-any */
export type Row = {
  /** `<season key>:<id>` */
  key: string;
  season: number;
  seasonLabel: string;
  id: string;
  name: string;
  team: string | null;
  pos: string | null;
  group: string | null;
  jersey?: string | number | null;
} & Record<string, any>;
export type Bio = Record<string, any>;
/* eslint-enable @typescript-eslint/no-explicit-any */

export interface SeasonEntry {
  key: number;
  label: string;
  file: string;
  players: number;
}
export interface SportIndex {
  generated_at: string;
  source: string;
  seasons: SeasonEntry[];
}
export interface BioFile {
  bios: Record<string, Bio>;
  careers: Record<string, number[]>;
}

/** How a counting stat is shown: per game, per 36 minutes, as a total… */
export interface RateMode {
  key: string;
  label: string;
  /** Column header for the value. */
  header: string;
  /** What a count is divided by; omit for totals. */
  denom?: (r: Row) => number | null;
}

export interface Stat {
  key: string;
  label: string;
  /** Column header in the similar-players table. */
  short?: string;
  hint?: string;
  section: string;
  /** Position groups the stat is shown and ranked for. */
  groups: string[];
  /** `count` is divided by the rate mode's denominator; `rate` is shown as is. */
  kind: 'count' | 'rate';
  get: (r: Row) => number | null;
  /** Decimals: [in a rate mode, as a total]. */
  digits: [number, number];
  /** Appended to the value ("%"). */
  unit?: string;
  /** Lower is better: the percentile is flipped so green is always good. */
  lowerBetter?: boolean;
  /** A matter of style or role, not quality: ranked (it feeds similarity)
   * but shown on a grey chip instead of the red-green scale. */
  neutral?: boolean;
  /** Left out of the similarity profile. */
  noSim?: boolean;
  /** Signed stat: positive values get a leading plus. */
  signed?: boolean;
}

export interface GroupDef {
  key: string;
  /** Plural, lower case: "quarterbacks". */
  label: string;
  /** What a player needs enough of to be in the pool. */
  sample: { label: string; get: (r: Row) => number | null; floor: number };
  /** The line of numbers under the header. */
  headline: { label: string; get: (r: Row) => string }[];
  /** Shown above the table when the group has a caveat (no public OL stats). */
  note?: string;
}

export interface PoolOption {
  key: string;
  label: string;
  /** Whether `candidate` belongs in `subject`'s pool under this option. */
  keep: (candidate: Row, subject: Row) => boolean;
  /** Completes "vs 86 quarterbacks with 150+ dropbacks, …". */
  describe: (subject: Row) => string;
  /** Noun for the pool's members; defaults to the subject's group label. */
  noun?: string;
}

export interface SportPlayersConfig {
  key: string;
  /** `public/data/<dataDir>/players`. */
  dataDir: string;
  /** Games in a full regular season, to scale sample floors mid-season. */
  fullGames: number;
  gamesField: string;
  modes: RateMode[];
  groups: GroupDef[];
  stats: Stat[];
  poolOptions: PoolOption[];
  poolOptionLabel: string;
  defaultPlayer: string;
  headshot: (row: Row, bio: Bio | undefined) => string | null;
  /** The small coloured tag beside a player: team or conference. */
  badge: (row: Row) => { text: string; bg: string; ink: string } | null;
  /** A second line under the badge in similar-player rows. */
  sub: (row: Row) => string;
  dob: (bio: Bio | undefined) => string | null;
  /** The date a past season's age is quoted for. */
  ageDate: (season: number) => Date;
  facts: (row: Row, bio: Bio | undefined) => { label: string; value: string | null }[];
  /** Footnote under the page. */
  notes: string;
}

/* ------------------------------------------------------------------ */
/* loading                                                             */
/* ------------------------------------------------------------------ */

const dir = (cfg: SportPlayersConfig) => `${BASE}/data/${cfg.dataDir}/players`;

export async function loadIndex(cfg: SportPlayersConfig): Promise<SportIndex | null> {
  const res = await fetch(`${dir(cfg)}/index.json`);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`index.json: HTTP ${res.status}`);
  return (await res.json()) as SportIndex;
}

const seasonCache = new Map<string, Promise<Row[]>>();

export function loadSeason(cfg: SportPlayersConfig, entry: SeasonEntry): Promise<Row[]> {
  const cacheKey = `${cfg.key}:${entry.key}`;
  let hit = seasonCache.get(cacheKey);
  if (!hit) {
    hit = fetch(`${dir(cfg)}/${entry.file}`)
      .then((res) => {
        if (!res.ok) throw new Error(`${entry.file}: HTTP ${res.status}`);
        return res.json();
      })
      .then((body: { columns: string[]; rows: unknown[][] }) =>
        body.rows.map((values) => {
          // Rows are written with trailing blanks dropped: a missing cell is null.
          const row: Record<string, unknown> = {};
          body.columns.forEach((c, i) => {
            row[c] = i < values.length ? values[i] : null;
          });
          row.id = String(row.id);
          return {
            ...row,
            key: `${entry.key}:${row.id}`,
            season: entry.key,
            seasonLabel: entry.label,
          } as Row;
        }),
      );
    hit.catch(() => seasonCache.delete(cacheKey));
    seasonCache.set(cacheKey, hit);
  }
  return hit;
}

const bioCache = new Map<string, Promise<BioFile>>();

/** Never rejects: a missing bio.json is an empty one and the stats still show. */
export function loadBios(cfg: SportPlayersConfig): Promise<BioFile> {
  let hit = bioCache.get(cfg.key);
  if (!hit) {
    hit = fetch(`${dir(cfg)}/bio.json`)
      .then((res) => (res.ok ? res.json() : null))
      .then((body: {
        columns: string[];
        players: Record<string, unknown[]>;
        careers?: Record<string, number[]>;
      } | null) => {
        const out: BioFile = { bios: {}, careers: body?.careers ?? {} };
        for (const [id, values] of Object.entries(body?.players ?? {})) {
          const bio: Bio = {};
          body!.columns.forEach((c, i) => {
            if (values[i] !== null && values[i] !== undefined) bio[c] = values[i];
          });
          out.bios[id] = bio;
        }
        return out;
      })
      .catch(() => ({ bios: {}, careers: {} }));
    bioCache.set(cfg.key, hit);
  }
  return hit;
}

/* ------------------------------------------------------------------ */
/* values, pools, percentiles, similarity                              */
/* ------------------------------------------------------------------ */

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

export function groupDef(cfg: SportPlayersConfig, key: string | null): GroupDef | undefined {
  return cfg.groups.find((g) => g.key === key);
}

/** The stats shown for a position group, in catalogue order. */
export function statsFor(cfg: SportPlayersConfig, group: string | null): Stat[] {
  return group ? cfg.stats.filter((s) => s.groups.includes(group)) : [];
}

export function statValue(stat: Stat, r: Row, mode: RateMode): number | null {
  const v = stat.get(r);
  if (!finite(v)) return null;
  if (stat.kind === 'rate' || !mode.denom) return v;
  const d = mode.denom(r);
  return finite(d) && d > 0 ? v / d : null;
}

export function fmtStat(stat: Stat, value: number | null, mode: RateMode): string {
  if (value === null) return '—';
  const digits = stat.kind === 'rate' || mode.denom ? stat.digits[0] : stat.digits[1];
  const s = value.toFixed(digits);
  const clean = Number(s) === 0 ? (0).toFixed(digits) : s;
  return `${stat.signed && Number(clean) > 0 ? '+' : ''}${clean}${stat.unit ?? ''}`;
}

/**
 * How far through its schedule a season is, 0-1, from the most games any
 * player in it has: a sample floor set for a full season is scaled by
 * this, so a November page is not a pool of nobody.
 */
export function seasonProgress(cfg: SportPlayersConfig, season: Row[]): number {
  let max = 0;
  for (const r of season) {
    const g = r[cfg.gamesField];
    if (finite(g) && g > max) max = g;
  }
  return Math.min(1, max / cfg.fullGames);
}

export function sampleFloor(cfg: SportPlayersConfig, group: GroupDef, season: Row[]): number {
  if (group.sample.floor <= 0) return 0;
  return Math.max(1, Math.round(group.sample.floor * seasonProgress(cfg, season)));
}

export interface Ranked {
  player: Row;
  group: GroupDef | undefined;
  floor: number;
  pool: Row[];
  /** Whether the player himself clears the floor. */
  qualified: boolean;
  option: PoolOption;
}

/**
 * The players a subject is ranked against: same season, the pool option's
 * filter (same position group, same level…), at or above the group's
 * sample floor. The subject is always a member.
 */
export function rank(
  cfg: SportPlayersConfig, player: Row, season: Row[], option: PoolOption,
): Ranked {
  const group = groupDef(cfg, player.group);
  if (!group) return { player, group, floor: 0, pool: [player], qualified: false, option };
  const floor = sampleFloor(cfg, group, season);
  const enough = (r: Row) => {
    const g = groupDef(cfg, r.group);
    if (!g) return false;
    // In an all-positions pool each player answers to his own group's floor.
    const f = g.key === group.key ? floor : sampleFloor(cfg, g, season);
    return (g.sample.get(r) ?? 0) >= f;
  };
  const pool = season.filter((r) => option.keep(r, player) && enough(r));
  const qualified = pool.some((r) => r.key === player.key);
  if (!qualified) pool.push(player);
  return { player, group, floor, pool, qualified, option };
}

/**
 * Percentile rank, 0-100, mid-rank for ties, flipped for lower-is-better
 * stats. null when the subject has no value or fewer than MIN_POOL peers do.
 */
export function percentile(stat: Stat, subject: Row, pool: Row[], mode: RateMode): number | null {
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

export interface Similar {
  player: Row;
  score: number;
  profile: (number | null)[];
}

/** Share of the subject's profile stats a candidate must also have. */
const MIN_PROFILE_OVERLAP = 0.75;

/**
 * Similar players by root-mean-square percentile gap over the subject's
 * profile stats (his group's stats minus the `noSim` ones), in the first
 * rate mode. Same method as the soccer page.
 */
export function similarPlayers(
  cfg: SportPlayersConfig, ranked: Ranked, count = 10,
): { stats: Stat[]; subject: (number | null)[]; similar: Similar[] } {
  const stats = statsFor(cfg, ranked.player.group).filter((s) => !s.noSim);
  const mode = cfg.modes[0];
  const profile = (p: Row) => stats.map((s) => percentile(s, p, ranked.pool, mode));
  const me = profile(ranked.player);
  const mine = me.filter((x) => x !== null).length;
  const similar = ranked.pool
    .filter((p) => p.id !== ranked.player.id)
    .map((player) => {
      const theirs = profile(player);
      let total = 0;
      let n = 0;
      theirs.forEach((x, i) => {
        const m = me[i];
        if (x === null || m === null) return;
        total += (x - m) ** 2;
        n += 1;
      });
      const ok = n > 0 && n >= Math.ceil(mine * MIN_PROFILE_OVERLAP);
      return { player, profile: theirs, gap: ok ? Math.sqrt(total / n) : null };
    })
    .filter((c): c is typeof c & { gap: number } => c.gap !== null)
    .sort((a, b) => a.gap - b.gap)
    .slice(0, count)
    .map(({ player, profile: theirs, gap }) => ({
      player, profile: theirs, score: Math.max(0, Math.round(100 - gap)),
    }));
  return { stats, subject: me, similar };
}

/* ------------------------------------------------------------------ */
/* small formatters the configs share                                  */
/* ------------------------------------------------------------------ */

export function ageOn(dob: string | null | undefined, on: Date): number | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(dob ?? '');
  if (!m) return null;
  const [y, mo, d] = [Number(m[1]), Number(m[2]), Number(m[3])];
  let age = on.getUTCFullYear() - y;
  if (on.getUTCMonth() + 1 < mo || (on.getUTCMonth() + 1 === mo && on.getUTCDate() < d)) age -= 1;
  return age >= 0 && age < 100 ? age : null;
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
export function fmtDate(iso: string | null | undefined): string | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso ?? '');
  return m ? `${Number(m[3])} ${MONTHS[Number(m[2]) - 1]} ${m[1]}` : null;
}
export function fmtDay(d: Date): string {
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
}
export function fmtHeightIn(inches: unknown): string | null {
  return finite(inches) && inches > 0
    ? `${Math.floor(inches / 12)}′${Math.round(inches % 12)}″ (${Math.round(inches * 2.54)} cm)`
    : null;
}
export function fmtWeightLb(lb: unknown): string | null {
  return finite(lb) && lb > 0 ? `${Math.round(lb)} lb (${Math.round(lb / 2.2046226)} kg)` : null;
}
