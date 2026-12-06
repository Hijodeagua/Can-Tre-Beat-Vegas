'use client';

/**
 * The soccer player profile page, read top to bottom like a reference
 * site's player page: who he is (header), how he ranks (percentile
 * table), who he plays like (similar players), and an optional
 * side-by-side comparison.
 *
 * State lives in the URL: `?p=<key>` is the subject and `&c=<key>,<key>`
 * the comparison players, where a key is `<season>:<league>:<id>`. The
 * older `?p=a,b,c` form still loads - first key is the subject, the rest
 * go to the comparison. Season files and bio.json are fetched on demand
 * (see app/lib/players.ts).
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ageDate, ageOn, fmtStat, fold, GROUP_LABEL, headshotUrl, isTop5, LEAGUE_BADGE, loadBios,
  loadIndex, loadSeason, MIN_POOL, MIN_PROFILE_STATS, minutesFloor, ordinal, pctColor, PCT_INK,
  peerPool, percentile, PROFILE_STATS, seasonOptionLabel, sectionsFor, similarPlayers, sourceOf,
  STATS, statValue,
  type BioFile, type MinutesRule, type Mode, type PlayerBio, type PlayerIndex, type PlayerSeason,
  type StatDef,
} from '@/app/lib/players';

/** Subject plus up to four comparison players. */
const MAX_PLAYERS = 5;
const MAX_COMPARE = MAX_PLAYERS - 1;
const MINUTES_OPTIONS: MinutesRule[] = ['auto', 300, 600, 900, 1500];
/**
 * Shown when the page is opened with no player in the URL: this player's
 * row in the newest season, so the page always lands on the current
 * season rather than on whichever one was current when this was written.
 * If he has no row there, the season's top scorer stands in.
 */
const DEFAULT_PLAYER = { league: 'epl', id: '8260' };

function defaultSubject(rows: PlayerSeason[]): PlayerSeason | null {
  const named = rows.find((p) => p.league === DEFAULT_PLAYER.league && p.id === DEFAULT_PLAYER.id);
  if (named) return named;
  return rows.reduce<PlayerSeason | null>(
    (best, p) => (best === null || (p.goals ?? 0) > (best.goals ?? 0) ? p : best), null);
}
const DASH = '—';

function readUrl(): { subject: string | null; compare: string[] } {
  if (typeof window === 'undefined') return { subject: null, compare: [] };
  const q = new URLSearchParams(window.location.search);
  const split = (v: string | null) => (v ? v.split(',').filter(Boolean) : []);
  const [subject, ...legacy] = split(q.get('p'));
  const compare = [...split(q.get('c')), ...legacy].filter((k) => k !== subject);
  return { subject: subject ?? null, compare: Array.from(new Set(compare)).slice(0, MAX_COMPARE) };
}

function writeUrl(subject: string, compare: string[]) {
  const url = new URL(window.location.href);
  url.searchParams.set('p', subject);
  if (compare.length) url.searchParams.set('c', compare.join(','));
  else url.searchParams.delete('c');
  // The keys are plain [0-9a-z_:,] - keep them readable rather than %-encoded.
  window.history.replaceState(null, '', url.toString().replace(/%3A/gi, ':').replace(/%2C/gi, ','));
}

const seasonOf = (key: string) => Number(key.split(':')[0]);

function plain(label: string): string {
  return /^[A-Z][a-z %+-]+$/.test(label) ? label.toLowerCase() : label;
}

function Notice({ children }: { children: React.ReactNode }) {
  return (
    <div
      className="mt-6 rounded-lg border border-dashed p-8 text-center text-[14px]"
      style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)', color: 'var(--th-muted)' }}
    >
      {children}
    </div>
  );
}

function Segmented<T extends string | number>({
  label, options, value, onChange,
}: {
  label: string;
  options: { value: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="text-[12px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>
        {label}
      </span>
      <div className="flex flex-wrap gap-1" role="group" aria-label={label}>
        {options.map((o) => {
          const on = o.value === value;
          return (
            <button
              key={String(o.value)}
              type="button"
              aria-pressed={on}
              onClick={() => onChange(o.value)}
              className="rounded-md border px-2.5 py-1 text-[13px]"
              style={{
                borderColor: on ? 'var(--th-ink)' : 'var(--th-border)',
                background: on ? 'var(--th-ink)' : 'var(--th-card)',
                color: on ? '#ffffff' : 'var(--th-muted)',
                fontWeight: on ? 600 : 400,
              }}
            >
              {o.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

/** Season picker + typeahead. Picking a result hands the player to `onAdd`. */
function PlayerSearch({
  index, disabled, taken, onAdd,
}: {
  index: PlayerIndex;
  disabled: boolean;
  taken: Set<string>;
  onAdd: (p: PlayerSeason) => void;
}) {
  // Open on the newest season that has every league, not a newer one that
  // only some leagues have started: a search there would miss most players.
  const [seasonKey, setSeasonKey] = useState(() => {
    const most = Math.max(...index.seasons.map((s) => s.leagues.length));
    return (index.seasons.find((s) => s.leagues.length === most) ?? index.seasons[0]).key;
  });
  const [players, setPlayers] = useState<PlayerSeason[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [query, setQuery] = useState('');
  const [open, setOpen] = useState(false);
  const [cursor, setCursor] = useState(0);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const entry = index.seasons.find((s) => s.key === seasonKey);
    if (!entry) return;
    let live = true;
    setPlayers(null);
    setFailed(false);
    loadSeason(entry).then(
      (rows) => live && setPlayers(rows),
      () => live && setFailed(true),
    );
    return () => {
      live = false;
    };
  }, [index, seasonKey]);

  useEffect(() => {
    const away = (e: MouseEvent) => {
      if (box.current && !box.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('mousedown', away);
    return () => document.removeEventListener('mousedown', away);
  }, []);

  const matches = useMemo(() => {
    const q = fold(query.trim());
    if (!players || q.length < 2) return [];
    const words = q.split(/\s+/);
    return players
      .filter((p) => {
        const hay = `${fold(p.name)} ${fold(p.team)}`;
        return words.every((w) => hay.includes(w));
      })
      .slice(0, 8); // rows arrive sorted by minutes, so regulars come first
  }, [players, query]);

  const pick = (p: PlayerSeason) => {
    if (taken.has(p.key)) return;
    onAdd(p);
    setQuery('');
    setOpen(false);
  };

  return (
    <div className="flex flex-wrap items-center gap-2">
      <select
        aria-label="Season"
        value={seasonKey}
        onChange={(e) => setSeasonKey(Number(e.target.value))}
        className="rounded-md border px-2 py-2 text-[14px]"
        style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)', color: 'var(--th-ink)' }}
      >
        {index.seasons.map((s) => (
          <option key={s.key} value={s.key}>{seasonOptionLabel(s)}</option>
        ))}
      </select>

      <div ref={box} className="relative min-w-[220px] flex-1">
        <input
          type="search"
          role="combobox"
          aria-expanded={open && matches.length > 0}
          aria-controls="player-results"
          aria-label="Search players"
          disabled={disabled || failed}
          value={query}
          placeholder={
            disabled ? `Remove a player to add another (max ${MAX_PLAYERS})`
              : failed ? 'This season failed to load'
                : players ? 'Search a player or club…' : 'Loading season…'
          }
          onChange={(e) => {
            setQuery(e.target.value);
            setOpen(true);
            setCursor(0);
          }}
          onFocus={() => setOpen(true)}
          onKeyDown={(e) => {
            if (e.key === 'ArrowDown') {
              e.preventDefault();
              setCursor((c) => Math.min(c + 1, matches.length - 1));
            } else if (e.key === 'ArrowUp') {
              e.preventDefault();
              setCursor((c) => Math.max(c - 1, 0));
            } else if (e.key === 'Enter' && matches[cursor]) {
              e.preventDefault();
              pick(matches[cursor]);
            } else if (e.key === 'Escape') {
              setOpen(false);
            }
          }}
          className="w-full rounded-md border px-3 py-2 text-[14px]"
          style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)', color: 'var(--th-ink)' }}
        />
        {open && query.trim().length >= 2 && players && (
          <ul
            id="player-results"
            role="listbox"
            className="absolute left-0 right-0 z-20 m-0 mt-1 max-h-[340px] list-none overflow-y-auto rounded-md border p-1"
            style={{ borderColor: 'var(--th-border)', background: 'var(--th-bar)' }}
          >
            {matches.length === 0 && (
              <li className="px-3 py-2 text-[13px]" style={{ color: 'var(--th-muted)' }}>
                No player matches “{query.trim()}” in this season.
              </li>
            )}
            {matches.map((p, i) => {
              const used = taken.has(p.key);
              return (
                <li key={p.key} role="option" aria-selected={i === cursor}>
                  <button
                    type="button"
                    disabled={used}
                    onMouseEnter={() => setCursor(i)}
                    onClick={() => pick(p)}
                    className="flex w-full items-baseline justify-between gap-3 rounded-sm px-3 py-2 text-left text-[14px]"
                    style={{
                      background: i === cursor ? 'var(--th-chip)' : 'transparent',
                      color: used ? 'var(--th-faint)' : 'var(--th-ink)',
                    }}
                  >
                    <span className="font-semibold">{p.name}</span>
                    <span className="text-[12px]" style={{ color: 'var(--th-muted)' }}>
                      {p.team} · {index.leagues[p.league] ?? p.league} · {p.group ?? 'sub'} ·{' '}
                      {p.min.toLocaleString()}′{used ? ' · added' : ''}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );
}


/* ------------------------------------------------------------------ */
/* small pieces                                                        */
/* ------------------------------------------------------------------ */

/** The percentile on its red-yellow-green colour, optionally with a bar. */
function PctChip({ pct, bar, title }: { pct: number | null; bar?: boolean; title?: string }) {
  if (pct === null) {
    return (
      <span className="text-[13px]" style={{ color: 'var(--th-faint)' }} title={title}>
        {DASH}
      </span>
    );
  }
  const color = pctColor(pct);
  const chip = (
    <span
      className="inline-block min-w-[34px] rounded-sm px-1.5 py-0.5 text-center text-[13px] font-semibold tabular-nums"
      style={{ background: color, color: PCT_INK }}
      title={title ?? `${ordinal(pct)} percentile`}
    >
      {pct}
    </span>
  );
  if (!bar) return chip;
  return (
    <div className="flex items-center gap-2">
      {chip}
      <div
        className="h-[8px] min-w-[40px] flex-1 overflow-hidden rounded-full"
        style={{ background: 'var(--th-row)' }}
        aria-hidden
      >
        <div className="h-full rounded-full" style={{ width: `${Math.max(pct, 2)}%`, background: color }} />
      </div>
    </div>
  );
}

function LeagueBadge({ league, name }: { league: string; name: string }) {
  const c = LEAGUE_BADGE[league] ?? { bg: '#475569', ink: '#ffffff' };
  return (
    <span
      className="inline-block whitespace-nowrap rounded-sm px-1.5 py-0.5 text-[11px] font-semibold"
      style={{ background: c.bg, color: c.ink }}
    >
      {name}
    </span>
  );
}

/** Headshot, or the player's initials on his league's colour. Never a broken image. */
function Headshot({ player, bio }: { player: PlayerSeason; bio: PlayerBio | undefined }) {
  const url = headshotUrl(bio);
  const [failed, setFailed] = useState<string | null>(null);
  const c = LEAGUE_BADGE[player.league] ?? { bg: '#475569', ink: '#ffffff' };
  const initials = player.name
    .split(/\s+/)
    .filter(Boolean)
    .map((w) => w[0])
    .filter((_, i, a) => i === 0 || i === a.length - 1)
    .join('')
    .toUpperCase();
  const box = 'h-[104px] w-[104px] shrink-0 rounded-full';
  if (url && failed !== url) {
    return (
      // eslint-disable-next-line @next/next/no-img-element
      <img
        src={url}
        alt={`${player.name} headshot`}
        width={104}
        height={104}
        referrerPolicy="no-referrer"
        onError={() => setFailed(url)}
        className={`${box} border object-cover`}
        style={{ borderColor: 'var(--th-border)', background: 'var(--th-inset)' }}
      />
    );
  }
  return (
    <div
      role="img"
      aria-label={`${player.name} (no photo)`}
      className={`${box} flex items-center justify-center text-[32px] font-semibold`}
      style={{ background: c.bg, color: c.ink }}
    >
      {initials}
    </div>
  );
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
function fmtDob(dob: string | null | undefined): string | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(dob ?? '');
  return m ? `${Number(m[3])} ${MONTHS[Number(m[2]) - 1]} ${m[1]}` : null;
}
function fmtHeight(cm: number | null | undefined): string {
  if (!cm) return DASH;
  const inches = Math.round(cm / 2.54);
  return `${cm} cm (${Math.floor(inches / 12)}′${inches % 12}″)`;
}
function fmtWeight(kg: number | null | undefined): string {
  return kg ? `${kg} kg (${Math.round(kg * 2.2046226)} lb)` : DASH;
}

function Fact({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <dt className="text-[11px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>{label}</dt>
      <dd className="m-0 text-[14px]" style={{ color: 'var(--th-ink)' }}>{children}</dd>
    </div>
  );
}

function stat(key: string): StatDef {
  const s = STATS.find((x) => x.key === key);
  if (!s) throw new Error(`unknown stat ${key}`);
  return s;
}

/** One ranked player: his row, the pool he is ranked in and its minutes floor. */
interface Ranked {
  player: PlayerSeason;
  floor: number;
  pool: PlayerSeason[];
}

function poolLine(r: Ranked, leagueName: (k: string) => string): string {
  if (!r.player.group) return 'No position group on record, so not ranked.';
  const where = isTop5(r.player.league) ? 'top 5 leagues' : leagueName(r.player.league);
  return `vs ${r.pool.length} ${GROUP_LABEL[r.player.group].toLowerCase()} with ${r.floor}+ min, ${where}, ${r.player.seasonLabel}`;
}

/* ------------------------------------------------------------------ */
/* B. header                                                           */
/* ------------------------------------------------------------------ */

function ProfileHeader({
  player, bio, career, index, isCurrent, onSeason,
}: {
  player: PlayerSeason;
  bio: PlayerBio | undefined;
  career: { season: number; league: string }[];
  index: PlayerIndex;
  isCurrent: boolean;
  onSeason: (key: string) => void;
}) {
  const leagueName = (k: string) => index.leagues[k] ?? k;
  const shirt = bio?.shirts?.[String(player.season)];
  const on = ageDate(player, isCurrent, new Date());
  const age = ageOn(bio?.dob, on);
  const dob = fmtDob(bio?.dob);
  const label = (season: number, league: string) =>
    league === 'mls' ? String(season) : index.seasons.find((s) => s.key === season)?.label ?? String(season);
  const options = career.length ? career : [{ season: player.season, league: player.league }];
  const keeper = player.group === 'GK';
  const headline: { label: string; value: string }[] = keeper
    ? [
      { label: 'Apps', value: player.games == null ? DASH : String(player.games) },
      { label: 'Minutes', value: player.min.toLocaleString() },
      ...['saves', 'save_pct', 'ga', 'goals_prevented'].map((k) => ({
        label: stat(k).label, value: fmtStat(stat(k), statValue(stat(k), player, 'total'), 'total'),
      })),
    ]
    : [
      { label: 'Apps', value: player.games == null ? DASH : String(player.games) },
      { label: 'Minutes', value: player.min.toLocaleString() },
      // A box-score season has no xG: show what it does have.
      ...['goals', 'assists', ...(player.xg == null ? ['shots', 'sot'] : ['xg', 'xa'])].map((k) => ({
        label: stat(k).label, value: fmtStat(stat(k), statValue(stat(k), player, 'total'), 'total'),
      })),
    ];

  return (
    <section
      className="mt-5 rounded-lg border p-4 sm:p-5"
      style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)' }}
      aria-label="Player profile"
    >
      <div className="flex flex-wrap items-start gap-4 sm:gap-5">
        <Headshot player={player} bio={bio} />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <h3 className="m-0 text-[26px] font-semibold leading-tight" style={{ color: 'var(--th-ink)' }}>
              {player.name}
            </h3>
            <span
              className="text-[26px] font-semibold tabular-nums leading-tight"
              style={{ color: shirt ? 'var(--th-muted)' : 'var(--th-faint)' }}
              title={shirt ? `Shirt number, ${player.seasonLabel}` : 'Shirt number not published for this season'}
            >
              #{shirt ?? DASH}
            </span>
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-[14px]" style={{ color: 'var(--th-muted)' }}>
            <span className="font-semibold" style={{ color: 'var(--th-ink)' }}>{player.team || DASH}</span>
            <LeagueBadge league={player.league} name={leagueName(player.league)} />
            <label className="flex items-center gap-1.5">
              <span className="sr-only">Season</span>
              <select
                value={`${player.season}:${player.league}`}
                onChange={(e) => onSeason(`${e.target.value}:${player.id}`)}
                className="rounded-md border px-2 py-1 text-[14px]"
                style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)', color: 'var(--th-ink)' }}
              >
                {[...options].reverse().map((o) => (
                  <option key={`${o.season}:${o.league}`} value={`${o.season}:${o.league}`}>
                    {label(o.season, o.league)} · {leagueName(o.league)}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <dl className="m-0 mt-3 grid grid-cols-2 gap-x-5 gap-y-2 sm:grid-cols-3 lg:grid-cols-4">
            <Fact label={isCurrent ? 'Age' : `Age (${on.getUTCDate()} ${MONTHS[on.getUTCMonth()]} ${on.getUTCFullYear()})`}>
              {age ?? DASH}
            </Fact>
            <Fact label="Born">{dob ?? DASH}</Fact>
            <Fact label="Position">
              {player.group ?? DASH}
              {bio?.position && bio.position !== player.group ? ` · ${bio.position}` : ''}
              {player.pos ? <span style={{ color: 'var(--th-muted)' }}> ({player.pos})</span> : null}
            </Fact>
            <Fact label="Nationality">{bio?.nation ?? DASH}</Fact>
            <Fact label="Height">{fmtHeight(bio?.height_cm)}</Fact>
            <Fact label="Weight">{fmtWeight(bio?.weight_kg)}</Fact>
            <Fact label="Foot">{bio?.foot ? bio.foot[0].toUpperCase() + bio.foot.slice(1) : DASH}</Fact>
          </dl>
        </div>
      </div>

      <dl className="m-0 mt-4 grid grid-cols-3 gap-2 sm:grid-cols-6">
        {headline.map((h) => (
          <div key={h.label} className="rounded-md px-3 py-2" style={{ background: 'var(--th-inset)' }}>
            <dt className="text-[11px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>{h.label}</dt>
            <dd className="m-0 text-[18px] font-semibold tabular-nums" style={{ color: 'var(--th-ink)' }}>{h.value}</dd>
          </div>
        ))}
      </dl>
      <p className="m-0 mt-2 text-[11px]" style={{ color: 'var(--th-faint)' }}>
        {player.seasonLabel} league matches, season totals. A dash means no source publishes that detail.
      </p>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* C. percentile table                                                 */
/* ------------------------------------------------------------------ */

function PercentileTable({ subject, mode }: { subject: Ranked; mode: Mode }) {
  const { player, pool } = subject;
  const border = { borderColor: 'var(--th-border)' };
  const small = !player.group || pool.length < MIN_POOL;
  const why = !player.group
    ? 'Not ranked: no position group on record'
    : `Not ranked: fewer than ${MIN_POOL} peers have this number`;
  const sections = sectionsFor(player.group)
    .map((section) => ({
      section,
      rows: STATS.filter((s) => s.section === section)
        .map((s) => ({ s, v: statValue(s, player, mode) }))
        .filter((r) => r.v !== null),
    }))
    .filter((x) => x.rows.length > 0);

  return (
    <div className="overflow-x-auto rounded-lg border" style={{ ...border, background: 'var(--th-card)' }}>
      <table className="w-full border-collapse text-[14px]" style={{ color: 'var(--th-ink)' }}>
        <thead>
          <tr style={{ color: 'var(--th-faint)' }}>
            <th scope="col" className="border-b px-3 py-2 text-left text-[12px] font-medium" style={border}>Stat</th>
            <th scope="col" className="border-b px-3 py-2 text-right text-[12px] font-medium" style={border}>
              {mode === 'p90' ? 'Per 90' : 'Total'}
            </th>
            <th scope="col" className="w-[46%] border-b px-3 py-2 text-left text-[12px] font-medium" style={border}>
              Percentile
            </th>
          </tr>
        </thead>
        <tbody>
          {sections.map(({ section, rows }) => (
            <SectionBlock key={section} title={section} span={3}>
              {rows.map(({ s, v }) => {
                const pct = player.group ? percentile(s, player, pool, mode) : null;
                return (
                  <tr key={s.key}>
                    <th
                      scope="row"
                      title={s.hint}
                      className="border-b px-3 py-2 text-left text-[13px] font-medium"
                      style={{ ...border, color: 'var(--th-muted)' }}
                    >
                      {s.label}
                    </th>
                    <td className="border-b px-3 py-2 text-right tabular-nums" style={border}>
                      {fmtStat(s, v, mode)}
                    </td>
                    <td className="border-b px-3 py-2" style={border}>
                      {s.noRank ? null : <PctChip pct={pct} bar title={pct === null ? why : undefined} />}
                    </td>
                  </tr>
                );
              })}
            </SectionBlock>
          ))}
        </tbody>
      </table>
      {small && (
        <p className="m-0 px-3 py-2 text-[12px]" style={{ color: 'var(--th-muted)' }}>
          {why}, so percentiles show “{DASH}”.
        </p>
      )}
    </div>
  );
}

function SectionBlock({ title, span, children }: { title: string; span: number; children: React.ReactNode }) {
  return (
    <>
      <tr style={{ background: 'var(--th-head-bg)' }}>
        <th
          scope="colgroup"
          colSpan={span}
          className="pixel px-3 py-2 text-left text-[8px] font-normal"
          style={{ color: 'var(--th-head-ink)' }}
        >
          {title.toUpperCase()}
        </th>
      </tr>
      {children}
    </>
  );
}

/* ------------------------------------------------------------------ */
/* page                                                                */
/* ------------------------------------------------------------------ */

export default function ProfileClient() {
  const [index, setIndex] = useState<PlayerIndex | null | undefined>(undefined);
  const [bioFile, setBioFile] = useState<BioFile>({ bios: {}, careers: {} });
  const [error, setError] = useState<string | null>(null);
  const [subjectKey, setSubjectKey] = useState<string | null>(null);
  const [needsDefault, setNeedsDefault] = useState(false);
  const [compareKeys, setCompareKeys] = useState<string[]>([]);
  const [seasons, setSeasons] = useState<Record<number, PlayerSeason[]>>({});
  const [mode, setMode] = useState<Mode>('p90');
  const [minutes, setMinutes] = useState<MinutesRule>('auto');
  const [compareOpen, setCompareOpen] = useState(false);
  const top = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const url = readUrl();
    setSubjectKey(url.subject);
    setNeedsDefault(url.subject === null);
    setCompareKeys(url.compare);
    setCompareOpen(url.compare.length > 0);
    loadIndex().then(setIndex, (e: Error) => setError(e.message));
    loadBios().then(setBioFile);
  }, []);

  // No player in the URL: open the default one in the newest season.
  useEffect(() => {
    if (!needsDefault || !index || index.seasons.length === 0) return;
    let live = true;
    loadSeason(index.seasons[0]).then(
      (rows) => {
        if (!live) return;
        const pick = defaultSubject(rows);
        if (pick) setSubjectKey((prev) => prev ?? pick.key);
        setNeedsDefault(false);
      },
      (e: Error) => live && setError(e.message),
    );
    return () => {
      live = false;
    };
  }, [needsDefault, index]);

  useEffect(() => {
    if (subjectKey) writeUrl(subjectKey, compareKeys);
  }, [subjectKey, compareKeys]);

  // Every season a selected player belongs to has to be in memory.
  const wantedKeys = useMemo(
    () => (subjectKey ? [subjectKey, ...compareKeys] : compareKeys),
    [subjectKey, compareKeys],
  );
  useEffect(() => {
    if (!index) return;
    new Set(wantedKeys.map(seasonOf)).forEach((key) => {
      if (seasons[key]) return;
      const entry = index.seasons.find((s) => s.key === key);
      if (!entry) return;
      loadSeason(entry).then(
        (rows) => setSeasons((prev) => (prev[key] ? prev : { ...prev, [key]: rows })),
        (e: Error) => setError(e.message),
      );
    });
  }, [index, wantedKeys, seasons]);

  const rank = useMemo(() => {
    const one = (key: string): Ranked | null => {
      const season = seasons[seasonOf(key)];
      const player = season?.find((p) => p.key === key);
      if (!season || !player) return null;
      const floor = minutesFloor(minutes, season);
      // 'top5' is narrowed to the player's own league for anyone outside the five (MLS).
      const pool = peerPool(player, season, { group: player.group, floor, scope: 'top5' });
      return { player, floor, pool };
    };
    return {
      subject: subjectKey ? one(subjectKey) : null,
      compare: compareKeys.map(one).filter((r): r is Ranked => r !== null),
    };
  }, [subjectKey, compareKeys, seasons, minutes]);
  const subject = rank.subject;

  const report = useMemo(() => {
    if (!subject || !subject.player.group || subject.pool.length < MIN_POOL) return null;
    const keeper = subject.player.group === 'GK';
    const ranked = STATS
      .filter((s) => !s.noRank && s.key !== 'min' &&
        (keeper ? s.section === 'Goalkeeping' : !s.lowerBetter && s.section !== 'Goalkeeping'))
      .map((s) => ({ stat: s, pct: percentile(s, subject.player, subject.pool, 'p90') }))
      .filter((r): r is { stat: StatDef; pct: number } => r.pct !== null)
      .sort((a, b) => b.pct - a.pct);
    return { top: ranked.slice(0, 3), low: ranked[ranked.length - 1] };
  }, [subject]);

  const similar = useMemo(() => {
    if (!subject || !subject.player.group || subject.pool.length < MIN_POOL) return null;
    return similarPlayers(subject.player, subject.pool);
  }, [subject]);

  if (error) return <Notice>Could not load the player data ({error}). Reload to try again.</Notice>;
  if (index === undefined) return <Notice>Loading player data…</Notice>;
  if (index === null || index.seasons.length === 0) {
    return (
      <Notice>
        <b>No player data has been published yet.</b>
        <br />
        This page reads the season files under <code>public/data/soccer/players/</code>.
      </Notice>
    );
  }

  const leagueName = (k: string) => index.leagues[k] ?? k;
  const open = (key: string) => {
    setCompareKeys((prev) => prev.filter((k) => k !== key));
    setSubjectKey(key);
    top.current?.scrollIntoView({ block: 'start' });
  };
  const addCompare = (p: PlayerSeason) => {
    setCompareKeys((prev) =>
      prev.includes(p.key) || p.key === subjectKey || prev.length >= MAX_COMPARE ? prev : [...prev, p.key]);
    setCompareOpen(true);
  };
  const taken = new Set(wantedKeys);
  const subjectSeasonKnown = subjectKey !== null && index.seasons.some((s) => s.key === seasonOf(subjectKey));
  const subjectLoading = needsDefault ||
    (subjectKey !== null && subjectSeasonKnown && !seasons[seasonOf(subjectKey)]);
  const currentSeason = (league: string) =>
    Math.max(...index.seasons.filter((s) => s.leagues.includes(league)).map((s) => s.key));
  const profileCols = similar
    ? PROFILE_STATS.map((_, i) => i).filter((i) => similar.subject[i] !== null)
    : [];
  const thinProfile = similar !== null && profileCols.length < MIN_PROFILE_STATS;
  const boxScore = subject !== null &&
    sourceOf(index, subject.player.season, subject.player.league) === 'espn';
  const border = { borderColor: 'var(--th-border)' };

  return (
    <div className="mt-5" ref={top}>
      <PlayerSearch index={index} disabled={false} taken={new Set(subjectKey ? [subjectKey] : [])} onAdd={(p) => open(p.key)} />

      {!subject && (
        <Notice>
          {subjectLoading
            ? 'Loading player…'
            : 'That player link does not match anyone in the data. Search above to open a profile.'}
        </Notice>
      )}

      {subject && (
        <>
          <ProfileHeader
            player={subject.player}
            bio={bioFile.bios[subject.player.id]}
            career={bioFile.careers[subject.player.id] ?? []}
            index={index}
            isCurrent={subject.player.season === currentSeason(subject.player.league)}
            onSeason={open}
          />

          {/* C. percentile table */}
          <section className="mt-8" aria-label="Percentile ranks">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <h3 className="pixel m-0 text-[10px]" style={{ color: 'var(--th-ink)' }}>HOW HE RANKS</h3>
              <div className="flex flex-wrap gap-x-5 gap-y-2">
                <Segmented
                  label="Numbers"
                  value={mode}
                  onChange={setMode}
                  options={[{ value: 'p90', label: 'Per 90' }, { value: 'total', label: 'Totals' }]}
                />
                <Segmented
                  label="Min. minutes"
                  value={minutes}
                  onChange={setMinutes}
                  options={MINUTES_OPTIONS.map((m) => ({ value: m, label: m === 'auto' ? 'Auto' : String(m) }))}
                />
              </div>
            </div>

            {report && report.top.length > 0 && subject.player.group && (
              <p className="mt-3 text-[15px] leading-normal" style={{ color: 'var(--th-ink)' }}>
                <b>{subject.player.name}</b> is in the{' '}
                {report.top.map((r, i) => (
                  <span key={r.stat.key}>
                    {i > 0 && (i === report.top.length - 1 ? ' and ' : ', ')}
                    <b>{ordinal(r.pct)}{i === 0 ? ' percentile' : ''}</b>
                    {i === 0 ? ` of ${GROUP_LABEL[subject.player.group!].toLowerCase()}` : ''} for{' '}
                    {plain(r.stat.label)}
                  </span>
                ))}
                {report.low && report.low.pct < report.top[report.top.length - 1].pct
                  ? `; lowest is ${plain(report.low.stat.label)} (${ordinal(report.low.pct)}).`
                  : '.'}
              </p>
            )}
            <p className="mb-3 mt-1 text-[13px]" style={{ color: 'var(--th-muted)' }}>
              Ranked {poolLine(subject, leagueName)}
              {subject.player.min < subject.floor ? ' · he is under the minutes cutoff, so treat it as a small sample' : ''}.
              Red is low, yellow is middle, green is high; for cards, fouls and goals conceded the
              scale is flipped, so green is always good.
            </p>
            {boxScore && (
              <p
                className="mb-3 mt-0 rounded-md border px-3 py-2 text-[13px] leading-normal"
                style={{ ...border, background: 'var(--th-inset)', color: 'var(--th-muted)' }}
              >
                <b style={{ color: 'var(--th-ink)' }}>
                  {leagueName(subject.player.league)} {subject.player.seasonLabel} is box scores only.
                </b>{' '}
                Understat, the xG source for this league, is not publishing right now, so this
                season is added up from ESPN match reports: appearances, minutes, goals, shots,
                assists, cards, fouls and saves. xG and key passes return when it does.
              </p>
            )}

            <PercentileTable subject={subject} mode={mode} />
          </section>

          {/* D. similar players */}
          {thinProfile && subject.player.group && (
            <section className="mt-8" aria-label="Similar players">
              <h3 className="pixel m-0 text-[10px] leading-[1.6]" style={{ color: 'var(--th-ink)' }}>
                MOST SIMILAR {GROUP_LABEL[subject.player.group].toUpperCase()}
              </h3>
              <p className="mt-2 text-[13px] leading-normal" style={{ color: 'var(--th-muted)' }}>
                Not shown for this season: matching playing styles needs xG, chance creation and
                defending numbers, and {leagueName(subject.player.league)} {subject.player.seasonLabel}{' '}
                has box-score numbers only. Pick an earlier season above to see who he plays like.
              </p>
            </section>
          )}
          {similar && !thinProfile && similar.similar.length > 0 && subject.player.group && (
            <section className="mt-8" aria-label="Similar players">
              <h3 className="pixel m-0 text-[10px] leading-[1.6]" style={{ color: 'var(--th-ink)' }}>
                MOST SIMILAR {GROUP_LABEL[subject.player.group].toUpperCase()}
              </h3>
              <p className="mt-2 text-[13px] leading-normal" style={{ color: 'var(--th-muted)' }}>
                The ten closest statistical profiles among {GROUP_LABEL[subject.player.group].toLowerCase()} in{' '}
                <b>{isTop5(subject.player.league) ? 'the top 5 leagues' : leagueName(subject.player.league)}</b>,{' '}
                {subject.player.seasonLabel}
                {isTop5(subject.player.league) ? ' — a match can come from any of the five, so check the league badge' : ''}.
                Each chip is a per-90 percentile in that same pool; the match score is 100 minus the
                typical gap to {subject.player.name}’s row. Similar shape of game, not equal quality.
              </p>
              <div className="mt-3 overflow-x-auto rounded-lg border" style={{ ...border, background: 'var(--th-card)' }}>
                <table className="w-full border-collapse text-[13px]" style={{ color: 'var(--th-ink)' }}>
                  <thead>
                    <tr style={{ background: 'var(--th-head-bg)', color: 'var(--th-head-ink)' }}>
                      <th scope="col" className="px-3 py-2 text-left text-[12px] font-medium">Player</th>
                      <th scope="col" className="px-2 py-2 text-right text-[12px] font-medium">Match</th>
                      {profileCols.map((i) => PROFILE_STATS[i]).map((s) => (
                        <th key={s.key} scope="col" title={s.hint ?? s.label} className="px-1 py-2 text-center text-[12px] font-medium">
                          {s.short ?? s.label}
                        </th>
                      ))}
                      <th scope="col" aria-label="Compare" className="px-3 py-2" />
                    </tr>
                  </thead>
                  <tbody>
                    <SimilarRow
                      player={subject.player}
                      leagueName={leagueName}
                      subjectLeague={subject.player.league}
                      profile={profileCols.map((i) => similar.subject[i])}
                      highlight
                    />
                    {similar.similar.map(({ player, score, profile }) => {
                      const used = taken.has(player.key);
                      const full = compareKeys.length >= MAX_COMPARE;
                      return (
                        <SimilarRow
                          key={player.key}
                          player={player}
                          leagueName={leagueName}
                          subjectLeague={subject.player.league}
                          profile={profileCols.map((i) => profile[i])}
                          score={score}
                          onOpen={() => open(player.key)}
                          action={
                            <button
                              type="button"
                              disabled={used || full}
                              onClick={() => addCompare(player)}
                              className="rounded-md border px-2.5 py-1 text-[13px]"
                              style={{
                                ...border,
                                color: used || full ? 'var(--th-faint)' : 'var(--th-ink)',
                                background: 'var(--th-inset)',
                              }}
                            >
                              {used ? 'Added' : 'Compare'}
                            </button>
                          }
                        />
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* E. optional comparison */}
          <details
            className="mt-8 rounded-lg border"
            style={{ ...border, background: 'var(--th-card)' }}
            open={compareOpen}
            onToggle={(e) => setCompareOpen((e.target as HTMLDetailsElement).open)}
          >
            <summary className="cursor-pointer px-4 py-3 text-[15px] font-semibold" style={{ color: 'var(--th-ink)' }}>
              Compare with other players
              <span className="ml-2 text-[13px] font-normal" style={{ color: 'var(--th-muted)' }}>
                {compareKeys.length ? `${compareKeys.length} added` : `add up to ${MAX_COMPARE}`}
              </span>
            </summary>
            <div className="border-t px-4 pb-4 pt-3" style={border}>
              <PlayerSearch
                index={index}
                disabled={compareKeys.length >= MAX_COMPARE}
                taken={taken}
                onAdd={addCompare}
              />
              {rank.compare.length === 0 ? (
                <p className="mb-0 mt-3 text-[13px]" style={{ color: 'var(--th-muted)' }}>
                  Search above, or press Compare on a similar player, to put someone next to{' '}
                  {subject.player.name}. Add the same player from another season to see how he changed.
                </p>
              ) : (
                <CompareTable
                  columns={[subject, ...rank.compare]}
                  mode={mode}
                  leagueName={leagueName}
                  onRemove={(key) => setCompareKeys((prev) => prev.filter((k) => k !== key))}
                />
              )}
            </div>
          </details>

          <p className="mt-6 text-[12px] leading-normal" style={{ color: 'var(--th-muted)' }}>
            Top-5 players are ranked against the top 5 leagues; MLS players against MLS only
            (regular season, primary assists only). MLS numbers are American Soccer Analysis’s,
            including passing and goals added (g+); MLS cards and fouls are ESPN’s, for the
            current season. Defending and goalkeeping numbers come from FotMob for the top 5
            from 2016-17 to 2025-26 and cover the players with the most minutes; pressures are
            StatsBomb’s, 2017-18 to 2021-22 only. For 2026-27 the Premier League is Opta and the
            other four leagues are ESPN box scores with no xG. Rows with no number are hidden.
            xG comes from a different model in each source, so compare it inside a league and
            season. Weight is published by ASA and ESPN, so it is missing for most earlier
            top-5 players; shirt numbers are missing for MLS before 2026.
          </p>
        </>
      )}

      <p className="mt-6 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        Data: {index.source} · bios from Transfermarkt, FotMob, ESPN and American Soccer Analysis ·
        updated {index.generated_at.slice(0, 10)}.
      </p>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* D. similar-player row                                               */
/* ------------------------------------------------------------------ */

function SimilarRow({
  player, leagueName, subjectLeague, profile, score, onOpen, action, highlight,
}: {
  player: PlayerSeason;
  leagueName: (k: string) => string;
  subjectLeague: string;
  profile: (number | null)[];
  score?: number;
  onOpen?: () => void;
  action?: React.ReactNode;
  highlight?: boolean;
}) {
  const border = { borderColor: 'var(--th-border)' };
  const other = player.league !== subjectLeague;
  return (
    <tr style={highlight ? { background: 'var(--th-zebra)' } : undefined}>
      <th scope="row" className="min-w-[190px] border-t px-3 py-2 text-left font-normal" style={border}>
        {onOpen ? (
          <button
            type="button"
            onClick={onOpen}
            className="p-0 text-left text-[14px] font-semibold underline-offset-2 hover:underline"
            style={{ color: 'var(--th-ink)' }}
            title={`Open ${player.name}’s profile`}
          >
            {player.name}
          </button>
        ) : (
          <span className="text-[14px] font-semibold">{player.name}</span>
        )}
        <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-[12px]" style={{ color: 'var(--th-muted)' }}>
          <LeagueBadge league={player.league} name={leagueName(player.league)} />
          {other && (
            <span className="rounded-sm border px-1 text-[11px]" style={border}>Different league</span>
          )}
        </div>
        <div className="mt-0.5 text-[12px]" style={{ color: 'var(--th-muted)' }}>
          {player.team} · {player.min.toLocaleString()}′
        </div>
      </th>
      <td className="border-t px-2 py-2 text-right text-[14px] font-semibold tabular-nums" style={border}>
        {score ?? ''}
      </td>
      {profile.map((pct, i) => (
        <td key={i} className="border-t px-1 py-2 text-center" style={border}>
          <PctChip pct={pct} />
        </td>
      ))}
      <td className="border-t px-3 py-2 text-right" style={border}>{action}</td>
    </tr>
  );
}

/* ------------------------------------------------------------------ */
/* E. comparison table                                                 */
/* ------------------------------------------------------------------ */

function CompareTable({
  columns, mode, leagueName, onRemove,
}: {
  columns: Ranked[];
  mode: Mode;
  leagueName: (k: string) => string;
  onRemove: (key: string) => void;
}) {
  const border = { borderColor: 'var(--th-border)' };
  const sections = Array.from(new Set(STATS.map((s) => s.section)))
    .map((section) => ({
      section,
      rows: STATS.filter((s) => s.section === section)
        .map((s) => ({ s, values: columns.map((c) => statValue(s, c.player, mode)) }))
        .filter((r) => r.values.some((v) => v !== null)),
    }))
    .filter((x) => x.rows.length > 0);

  return (
    <div className="mt-4 overflow-x-auto rounded-lg border" style={border}>
      <table className="w-full border-collapse text-[14px]" style={{ color: 'var(--th-ink)' }}>
        <thead>
          <tr>
            <th
              scope="col"
              className="sticky left-0 z-10 min-w-[120px] border-b px-3 py-3 text-left align-bottom text-[12px] font-medium"
              style={{ ...border, background: 'var(--th-card)', color: 'var(--th-faint)' }}
            >
              {mode === 'p90' ? 'Per 90' : 'Totals'}
              <br />
              chip = percentile
            </th>
            {columns.map((c, i) => (
              <th key={c.player.key} scope="col" className="min-w-[150px] border-b border-l px-3 py-3 text-left align-top font-normal" style={border}>
                <div className="flex items-start justify-between gap-2">
                  <span className="text-[15px] font-semibold leading-tight">{c.player.name}</span>
                  {i > 0 && (
                    <button
                      type="button"
                      onClick={() => onRemove(c.player.key)}
                      aria-label={`Remove ${c.player.name}`}
                      className="rounded-sm px-1.5 text-[16px] leading-none"
                      style={{ color: 'var(--th-faint)' }}
                    >
                      ×
                    </button>
                  )}
                </div>
                <div className="mt-1 text-[12px]" style={{ color: 'var(--th-muted)' }}>
                  {c.player.team} · {c.player.seasonLabel}
                </div>
                <div className="mt-1"><LeagueBadge league={c.player.league} name={leagueName(c.player.league)} /></div>
                <div className="mt-1 text-[11px]" style={{ color: 'var(--th-faint)' }}>{poolLine(c, leagueName)}</div>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sections.map(({ section, rows }) => (
            <SectionBlock key={section} title={section} span={columns.length + 1}>
              {rows.map(({ s, values }) => {
                const known = values.filter((v): v is number => v !== null);
                const best = known.length > 1 ? (s.lowerBetter ? Math.min(...known) : Math.max(...known)) : null;
                const allLevel = known.length > 1 && known.every((v) => v === known[0]);
                return (
                  <tr key={s.key}>
                    <th
                      scope="row"
                      title={s.hint}
                      className="sticky left-0 z-10 border-b px-3 py-2 text-left text-[13px] font-medium"
                      style={{ ...border, background: 'var(--th-card)', color: 'var(--th-muted)' }}
                    >
                      {s.label}
                    </th>
                    {columns.map((c, i) => {
                      const v = values[i];
                      const pct = c.player.group ? percentile(s, c.player, c.pool, mode) : null;
                      return (
                        <td key={c.player.key} className="border-b border-l px-3 py-2" style={border}>
                          <div className="flex items-center justify-between gap-2">
                            <span className="tabular-nums" style={{ fontWeight: best !== null && !allLevel && v === best ? 700 : 400 }}>
                              {fmtStat(s, v, mode)}
                            </span>
                            {s.noRank || v === null ? null : <PctChip pct={pct} />}
                          </div>
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </SectionBlock>
          ))}
        </tbody>
      </table>
    </div>
  );
}
