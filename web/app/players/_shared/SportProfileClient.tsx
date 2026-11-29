'use client';

/**
 * The player profile page for the sports that run on the shared engine
 * (NFL, NBA, college football). Same layout as the soccer page, top to
 * bottom: header, percentile table, similar players, optional
 * side-by-side comparison. The sport is a config from
 * app/lib/sportPlayerConfigs.ts; nothing below knows which one it has.
 *
 * URL state: `?p=<season>:<id>` is the subject, `&c=<key>,<key>` the
 * comparison players.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { SPORT_PLAYER_CONFIGS } from '@/app/lib/sportPlayerConfigs';
import {
  ageOn, fmtDate, fmtDay, fmtStat, fold, groupDef, loadBios, loadIndex, loadSeason, MIN_POOL,
  ordinal, pctColor, PCT_INK, percentile, rank, similarPlayers, statsFor, statValue,
  type Bio, type BioFile, type RateMode, type Ranked, type Row, type SportIndex,
  type SportPlayersConfig, type Stat,
} from '@/app/lib/sportPlayers';

const MAX_COMPARE = 4;
const DASH = '—';
const NEUTRAL_BG = '#cbd5e1';

function readUrl(): { subject: string | null; compare: string[] } {
  if (typeof window === 'undefined') return { subject: null, compare: [] };
  const q = new URLSearchParams(window.location.search);
  const split = (v: string | null) => (v ? v.split(',').filter(Boolean) : []);
  const [subject, ...rest] = split(q.get('p'));
  const compare = [...split(q.get('c')), ...rest].filter((k) => k !== subject);
  return { subject: subject ?? null, compare: Array.from(new Set(compare)).slice(0, MAX_COMPARE) };
}

function writeUrl(subject: string, compare: string[]) {
  const url = new URL(window.location.href);
  url.searchParams.set('p', subject);
  if (compare.length) url.searchParams.set('c', compare.join(','));
  else url.searchParams.delete('c');
  window.history.replaceState(null, '', url.toString().replace(/%3A/gi, ':').replace(/%2C/gi, ','));
}

const seasonOf = (key: string) => Number(key.split(':')[0]);

/** "Completion %" -> "completion %" inside a sentence; "EPA per dropback" is left alone. */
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

function Segmented<T extends string>({
  label, options, value, onChange,
}: {
  label: string;
  options: { value: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="text-[12px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>{label}</span>
      <div className="flex flex-wrap gap-1" role="group" aria-label={label}>
        {options.map((o) => {
          const on = o.value === value;
          return (
            <button
              key={o.value}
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

function Badge({ cfg, row }: { cfg: SportPlayersConfig; row: Row }) {
  const b = cfg.badge(row);
  if (!b) return null;
  return (
    <span
      className="inline-block whitespace-nowrap rounded-sm px-1.5 py-0.5 text-[11px] font-semibold"
      style={{ background: b.bg, color: b.ink }}
    >
      {b.text}
    </span>
  );
}

/** Season picker + typeahead over one season's players. */
function PlayerSearch({
  cfg, index, disabled, taken, listId, onPick,
}: {
  cfg: SportPlayersConfig;
  index: SportIndex;
  disabled: boolean;
  taken: Set<string>;
  listId: string;
  onPick: (p: Row) => void;
}) {
  // Open on the newest finished-looking season: the one with the most
  // players among the two newest, so a season a month old is not the default.
  const [seasonKey, setSeasonKey] = useState(() => {
    const [a, b] = index.seasons;
    return b && b.players > a.players ? b.key : a.key;
  });
  const [players, setPlayers] = useState<Row[] | null>(null);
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
    loadSeason(cfg, entry).then((rows) => live && setPlayers(rows), () => live && setFailed(true));
    return () => {
      live = false;
    };
  }, [cfg, index, seasonKey]);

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
    const hits = players.filter((p) => {
      const hay = `${fold(p.name ?? '')} ${fold(p.team ?? '')}`;
      return words.every((w) => hay.includes(w));
    });
    // Regulars first: by how much of his group's sample stat he has.
    const weight = (p: Row) => {
      const g = groupDef(cfg, p.group);
      return g && g.sample.floor > 0 ? (g.sample.get(p) ?? 0) / g.sample.floor : 0;
    };
    return hits.sort((a, b) => weight(b) - weight(a)).slice(0, 8);
  }, [cfg, players, query]);

  const pick = (p: Row) => {
    if (taken.has(p.key)) return;
    onPick(p);
    setQuery('');
    setOpen(false);
  };
  const field = { borderColor: 'var(--th-border)', background: 'var(--th-card)', color: 'var(--th-ink)' };

  return (
    <div className="flex flex-wrap items-center gap-2">
      <select
        aria-label="Season"
        value={seasonKey}
        onChange={(e) => setSeasonKey(Number(e.target.value))}
        className="rounded-md border px-2 py-2 text-[14px]"
        style={field}
      >
        {index.seasons.map((s) => <option key={s.key} value={s.key}>{s.label}</option>)}
      </select>
      <div ref={box} className="relative min-w-[200px] flex-1">
        <input
          type="search"
          role="combobox"
          aria-expanded={open && matches.length > 0}
          aria-controls={listId}
          aria-label="Search players"
          disabled={disabled || failed}
          value={query}
          placeholder={
            disabled ? `Remove a player to add another (max ${MAX_COMPARE})`
              : failed ? 'This season failed to load'
                : players ? 'Search a player or team…' : 'Loading season…'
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
          style={field}
        />
        {open && query.trim().length >= 2 && players && (
          <ul
            id={listId}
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
                    className="flex w-full flex-wrap items-baseline justify-between gap-x-3 rounded-sm px-3 py-2 text-left text-[14px]"
                    style={{
                      background: i === cursor ? 'var(--th-chip)' : 'transparent',
                      color: used ? 'var(--th-faint)' : 'var(--th-ink)',
                    }}
                  >
                    <span className="font-semibold">{p.name}</span>
                    <span className="text-[12px]" style={{ color: 'var(--th-muted)' }}>
                      {[p.team, p.pos ?? p.group].filter(Boolean).join(' · ')}{used ? ' · added' : ''}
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

/** The percentile on its red-yellow-green colour (grey for a role stat), optionally with a bar. */
function PctChip({ pct, stat, bar, title }: { pct: number | null; stat: Stat; bar?: boolean; title?: string }) {
  if (pct === null) {
    return <span className="text-[13px]" style={{ color: 'var(--th-faint)' }} title={title}>{DASH}</span>;
  }
  const color = stat.neutral ? NEUTRAL_BG : pctColor(pct);
  const chip = (
    <span
      className="inline-block min-w-[34px] rounded-sm px-1.5 py-0.5 text-center text-[13px] font-semibold tabular-nums"
      style={{ background: color, color: PCT_INK }}
      title={title ?? `${ordinal(pct)} percentile${stat.neutral ? ' (role or style, not quality)' : ''}`}
    >
      {pct}
    </span>
  );
  if (!bar) return chip;
  return (
    <div className="flex items-center gap-2">
      {chip}
      <div className="h-[8px] min-w-[40px] flex-1 overflow-hidden rounded-full" style={{ background: 'var(--th-row)' }} aria-hidden>
        <div className="h-full rounded-full" style={{ width: `${Math.max(pct, 2)}%`, background: color }} />
      </div>
    </div>
  );
}

/** Headshot, or initials on the badge colour. Never a broken image. */
function Headshot({ cfg, player, bio }: { cfg: SportPlayersConfig; player: Row; bio: Bio | undefined }) {
  const url = cfg.headshot(player, bio);
  const [failed, setFailed] = useState<string | null>(null);
  const b = cfg.badge(player) ?? { bg: '#475569', ink: '#ffffff', text: '' };
  const initials = String(player.name ?? '')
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
        className={`${box} border object-cover object-top`}
        style={{ borderColor: 'var(--th-border)', background: 'var(--th-inset)' }}
      />
    );
  }
  return (
    <div
      role="img"
      aria-label={`${player.name} (no photo)`}
      className={`${box} flex items-center justify-center text-[32px] font-semibold`}
      style={{ background: b.bg, color: b.ink }}
    >
      {initials}
    </div>
  );
}

function Fact({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <dt className="text-[11px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>{label}</dt>
      <dd className="m-0 text-[14px]" style={{ color: 'var(--th-ink)' }}>{children}</dd>
    </div>
  );
}

function poolLine(r: Ranked): string {
  if (!r.group) return 'No position group on record, so not ranked';
  const noun = r.option.noun ?? r.group.label;
  const floor = r.group.sample.floor > 0 ? ` with ${r.floor}+ ${r.group.sample.label}` : '';
  return `vs ${r.pool.length} ${noun}${floor}, ${r.option.describe(r.player)}`;
}

/* ------------------------------------------------------------------ */
/* header                                                              */
/* ------------------------------------------------------------------ */

function ProfileHeader({
  cfg, player, bio, career, index, isCurrent, onSeason,
}: {
  cfg: SportPlayersConfig;
  player: Row;
  bio: Bio | undefined;
  career: number[];
  index: SportIndex;
  isCurrent: boolean;
  onSeason: (key: string) => void;
}) {
  const on = isCurrent ? new Date() : cfg.ageDate(player.season);
  const dob = cfg.dob(bio);
  const age = ageOn(dob, on);
  const label = (season: number) => index.seasons.find((s) => s.key === season)?.label ?? String(season);
  const options = (career.length ? career : [player.season]).filter((s) => index.seasons.some((x) => x.key === s));
  const group = groupDef(cfg, player.group);
  const jersey = player.jersey === null || player.jersey === undefined || player.jersey === '' ? null : String(player.jersey);

  return (
    <section
      className="mt-5 rounded-lg border p-4 sm:p-5"
      style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)' }}
      aria-label="Player profile"
    >
      <div className="flex flex-wrap items-start gap-4 sm:gap-5">
        <Headshot cfg={cfg} player={player} bio={bio} />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <h3 className="m-0 text-[26px] font-semibold leading-tight" style={{ color: 'var(--th-ink)' }}>
              {player.name}
            </h3>
            <span
              className="text-[26px] font-semibold tabular-nums leading-tight"
              style={{ color: jersey ? 'var(--th-muted)' : 'var(--th-faint)' }}
              title={jersey ? `Jersey number, ${player.seasonLabel}` : 'Jersey number not published for this season'}
            >
              #{jersey ?? DASH}
            </span>
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-[14px]" style={{ color: 'var(--th-muted)' }}>
            {/* Where the badge is the team itself (NFL, NBA) the name is not repeated. */}
            {cfg.badge(player)?.text === player.team ? null : (
              <span className="font-semibold" style={{ color: 'var(--th-ink)' }}>{player.team ?? DASH}</span>
            )}
            <Badge cfg={cfg} row={player} />
            <label className="flex items-center gap-1.5">
              <span className="sr-only">Season</span>
              <select
                value={player.season}
                onChange={(e) => onSeason(`${e.target.value}:${player.id}`)}
                className="rounded-md border px-2 py-1 text-[14px]"
                style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)', color: 'var(--th-ink)' }}
              >
                {[...options].reverse().map((s) => <option key={s} value={s}>{label(s)}</option>)}
              </select>
            </label>
          </div>
          <dl className="m-0 mt-3 grid grid-cols-2 gap-x-5 gap-y-2 sm:grid-cols-3 lg:grid-cols-4">
            <Fact label={isCurrent ? 'Age' : `Age (${fmtDay(on)})`}>{age ?? DASH}</Fact>
            <Fact label="Born">{fmtDate(dob) ?? DASH}</Fact>
            {cfg.facts(player, bio).map((x) => <Fact key={x.label} label={x.label}>{x.value ?? DASH}</Fact>)}
          </dl>
        </div>
      </div>
      {group && group.headline.length > 0 && (
        <dl className="m-0 mt-4 grid grid-cols-3 gap-2 sm:grid-cols-6">
          {group.headline.map((h) => (
            <div key={h.label} className="rounded-md px-3 py-2" style={{ background: 'var(--th-inset)' }}>
              <dt className="text-[11px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>{h.label}</dt>
              <dd className="m-0 text-[18px] font-semibold tabular-nums" style={{ color: 'var(--th-ink)' }}>{h.get(player)}</dd>
            </div>
          ))}
        </dl>
      )}
      <p className="m-0 mt-2 text-[11px]" style={{ color: 'var(--th-faint)' }}>
        {player.seasonLabel} season. A dash means no source publishes that detail.
      </p>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* tables                                                              */
/* ------------------------------------------------------------------ */

function SectionBlock({ title, span, children }: { title: string; span: number; children: React.ReactNode }) {
  return (
    <>
      <tr style={{ background: 'var(--th-head-bg)' }}>
        <th scope="colgroup" colSpan={span} className="pixel px-3 py-2 text-left text-[8px] font-normal" style={{ color: 'var(--th-head-ink)' }}>
          {title.toUpperCase()}
        </th>
      </tr>
      {children}
    </>
  );
}

function sectionsOf(stats: Stat[]): string[] {
  return Array.from(new Set(stats.map((s) => s.section)));
}

function PercentileTable({ cfg, subject, mode }: { cfg: SportPlayersConfig; subject: Ranked; mode: RateMode }) {
  const { player, pool } = subject;
  const border = { borderColor: 'var(--th-border)' };
  const stats = statsFor(cfg, player.group);
  const why = `Not ranked: fewer than ${MIN_POOL} players in the pool have this number`;
  const sections = sectionsOf(stats)
    .map((section) => ({
      section,
      rows: stats.filter((s) => s.section === section)
        .map((s) => ({ s, v: statValue(s, player, mode) }))
        .filter((r) => r.v !== null),
    }))
    .filter((x) => x.rows.length > 0);
  if (sections.length === 0) {
    return <Notice>No stats are published for this player in {player.seasonLabel}.</Notice>;
  }
  return (
    <div className="overflow-x-auto rounded-lg border" style={{ ...border, background: 'var(--th-card)' }}>
      <table className="w-full border-collapse text-[14px]" style={{ color: 'var(--th-ink)' }}>
        <thead>
          <tr style={{ color: 'var(--th-faint)' }}>
            <th scope="col" className="border-b px-3 py-2 text-left text-[12px] font-medium" style={border}>Stat</th>
            <th scope="col" className="border-b px-3 py-2 text-right text-[12px] font-medium" style={border}>Value</th>
            <th scope="col" className="w-[44%] border-b px-3 py-2 text-left text-[12px] font-medium" style={border}>Percentile</th>
          </tr>
        </thead>
        <tbody>
          {sections.map(({ section, rows }) => (
            <SectionBlock key={section} title={section} span={3}>
              {rows.map(({ s, v }) => {
                const pct = percentile(s, player, pool, mode);
                return (
                  <tr key={s.key}>
                    <th scope="row" title={s.hint} className="border-b px-3 py-2 text-left text-[13px] font-medium" style={{ ...border, color: 'var(--th-muted)' }}>
                      {s.label}
                      {s.kind === 'count' && mode.denom ? <span style={{ color: 'var(--th-faint)' }}> · {mode.label.toLowerCase()}</span> : null}
                    </th>
                    <td className="border-b px-3 py-2 text-right tabular-nums" style={border}>{fmtStat(s, v, mode)}</td>
                    <td className="border-b px-3 py-2" style={border}>
                      <PctChip pct={pct} stat={s} bar title={pct === null ? why : undefined} />
                    </td>
                  </tr>
                );
              })}
            </SectionBlock>
          ))}
        </tbody>
      </table>
      {pool.length < MIN_POOL && (
        <p className="m-0 px-3 py-2 text-[12px]" style={{ color: 'var(--th-muted)' }}>
          The pool has fewer than {MIN_POOL} players, so percentiles show “{DASH}”.
        </p>
      )}
    </div>
  );
}

function CompareTable({
  cfg, columns, mode, onRemove,
}: {
  cfg: SportPlayersConfig;
  columns: Ranked[];
  mode: RateMode;
  onRemove: (key: string) => void;
}) {
  const border = { borderColor: 'var(--th-border)' };
  // Each column shows its own group's stats; a row appears when any column has it.
  const groups = new Set(columns.map((c) => c.player.group));
  const stats = cfg.stats.filter((s) => s.groups.some((g) => groups.has(g)));
  const applies = (s: Stat, c: Ranked) => !!c.player.group && s.groups.includes(c.player.group);
  const sections = sectionsOf(stats)
    .map((section) => ({
      section,
      rows: stats.filter((s) => s.section === section)
        .map((s) => ({ s, values: columns.map((c) => (applies(s, c) ? statValue(s, c.player, mode) : null)) }))
        .filter((r) => r.values.some((v) => v !== null)),
    }))
    .filter((x) => x.rows.length > 0);

  return (
    <div className="mt-4 overflow-x-auto rounded-lg border" style={border}>
      <table className="w-full border-collapse text-[14px]" style={{ color: 'var(--th-ink)' }}>
        <thead>
          <tr>
            <th scope="col" className="sticky left-0 z-10 min-w-[120px] border-b px-3 py-3 text-left align-bottom text-[12px] font-medium" style={{ ...border, background: 'var(--th-card)', color: 'var(--th-faint)' }}>
              {mode.header}
              <br />
              chip = percentile
            </th>
            {columns.map((c, i) => (
              <th key={c.player.key} scope="col" className="min-w-[150px] border-b border-l px-3 py-3 text-left align-top font-normal" style={border}>
                <div className="flex items-start justify-between gap-2">
                  <span className="text-[15px] font-semibold leading-tight">{c.player.name}</span>
                  {i > 0 && (
                    <button type="button" onClick={() => onRemove(c.player.key)} aria-label={`Remove ${c.player.name}`} className="rounded-sm px-1.5 text-[16px] leading-none" style={{ color: 'var(--th-faint)' }}>
                      ×
                    </button>
                  )}
                </div>
                <div className="mt-1 text-[12px]" style={{ color: 'var(--th-muted)' }}>
                  {[c.player.team, c.player.pos, c.player.seasonLabel].filter(Boolean).join(' · ')}
                </div>
                <div className="mt-1"><Badge cfg={cfg} row={c.player} /></div>
                <div className="mt-1 text-[11px]" style={{ color: 'var(--th-faint)' }}>{poolLine(c)}</div>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sections.map(({ section, rows }) => (
            <SectionBlock key={section} title={section} span={columns.length + 1}>
              {rows.map(({ s, values }) => {
                const known = values.filter((v): v is number => v !== null);
                const best = known.length > 1 && !s.neutral ? (s.lowerBetter ? Math.min(...known) : Math.max(...known)) : null;
                const allLevel = known.length > 1 && known.every((v) => v === known[0]);
                return (
                  <tr key={s.key}>
                    <th scope="row" title={s.hint} className="sticky left-0 z-10 border-b px-3 py-2 text-left text-[13px] font-medium" style={{ ...border, background: 'var(--th-card)', color: 'var(--th-muted)' }}>
                      {s.label}
                    </th>
                    {columns.map((c, i) => {
                      const v = values[i];
                      return (
                        <td key={c.player.key} className="border-b border-l px-3 py-2" style={border}>
                          <div className="flex items-center justify-between gap-2">
                            <span className="tabular-nums" style={{ fontWeight: best !== null && !allLevel && v === best ? 700 : 400 }}>
                              {fmtStat(s, v, mode)}
                            </span>
                            {v === null ? null : <PctChip pct={percentile(s, c.player, c.pool, mode)} stat={s} />}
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

/* ------------------------------------------------------------------ */
/* page                                                                */
/* ------------------------------------------------------------------ */

export default function SportProfileClient({ sport }: { sport: string }) {
  const cfg = SPORT_PLAYER_CONFIGS[sport];
  const [index, setIndex] = useState<SportIndex | null | undefined>(undefined);
  const [bioFile, setBioFile] = useState<BioFile>({ bios: {}, careers: {} });
  const [error, setError] = useState<string | null>(null);
  const [subjectKey, setSubjectKey] = useState<string | null>(null);
  const [compareKeys, setCompareKeys] = useState<string[]>([]);
  const [seasons, setSeasons] = useState<Record<number, Row[]>>({});
  const [modeKey, setModeKey] = useState(cfg.modes[0].key);
  const [optionKey, setOptionKey] = useState(cfg.poolOptions[0].key);
  const [compareOpen, setCompareOpen] = useState(false);
  const top = useRef<HTMLDivElement>(null);
  const mode = cfg.modes.find((m) => m.key === modeKey) ?? cfg.modes[0];
  const option = cfg.poolOptions.find((o) => o.key === optionKey) ?? cfg.poolOptions[0];

  useEffect(() => {
    const url = readUrl();
    setSubjectKey(url.subject ?? cfg.defaultPlayer);
    setCompareKeys(url.compare);
    setCompareOpen(url.compare.length > 0);
    loadIndex(cfg).then(setIndex, (e: Error) => setError(e.message));
    loadBios(cfg).then(setBioFile);
  }, [cfg]);

  useEffect(() => {
    if (subjectKey) writeUrl(subjectKey, compareKeys);
  }, [subjectKey, compareKeys]);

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
      loadSeason(cfg, entry).then(
        (rows) => setSeasons((prev) => (prev[key] ? prev : { ...prev, [key]: rows })),
        (e: Error) => setError(e.message),
      );
    });
  }, [cfg, index, wantedKeys, seasons]);

  const ranked = useMemo(() => {
    const one = (key: string): Ranked | null => {
      const season = seasons[seasonOf(key)];
      const player = season?.find((p) => p.key === key);
      return season && player ? rank(cfg, player, season, option) : null;
    };
    return {
      subject: subjectKey ? one(subjectKey) : null,
      compare: compareKeys.map(one).filter((r): r is Ranked => r !== null),
    };
  }, [cfg, subjectKey, compareKeys, seasons, option]);
  const subject = ranked.subject;
  const rankable = !!subject && !!subject.group && subject.pool.length >= MIN_POOL;

  const report = useMemo(() => {
    if (!subject || !rankable) return null;
    const first = cfg.modes[0];
    const list = statsFor(cfg, subject.player.group)
      // The sentence is built from the stats that define the profile, so it
      // leads with what the player is, not with a side number.
      .filter((s) => !s.neutral && !s.lowerBetter && !s.noSim)
      .map((s) => ({ stat: s, pct: percentile(s, subject.player, subject.pool, first) }))
      .filter((r): r is { stat: Stat; pct: number } => r.pct !== null)
      .sort((a, b) => b.pct - a.pct);
    return list.length ? { top: list.slice(0, 3), low: list[list.length - 1] } : null;
  }, [cfg, subject, rankable]);

  const similar = useMemo(
    () => (subject && rankable ? similarPlayers(cfg, subject) : null),
    [cfg, subject, rankable],
  );

  if (error) return <Notice>Could not load the player data ({error}). Reload to try again.</Notice>;
  if (index === undefined) return <Notice>Loading player data…</Notice>;
  if (index === null || index.seasons.length === 0) {
    return (
      <Notice>
        <b>No player data has been published yet.</b>
        <br />
        This page reads the season files under <code>public/data/{cfg.dataDir}/players/</code>.
      </Notice>
    );
  }

  const open = (key: string) => {
    setCompareKeys((prev) => prev.filter((k) => k !== key));
    setSubjectKey(key);
    top.current?.scrollIntoView({ block: 'start' });
  };
  const addCompare = (p: Row) => {
    setCompareKeys((prev) =>
      prev.includes(p.key) || p.key === subjectKey || prev.length >= MAX_COMPARE ? prev : [...prev, p.key]);
    setCompareOpen(true);
  };
  const taken = new Set(wantedKeys);
  const seasonKnown = subjectKey !== null && index.seasons.some((s) => s.key === seasonOf(subjectKey));
  const loading = subjectKey !== null && seasonKnown && !seasons[seasonOf(subjectKey)];
  const profileCols = similar ? similar.stats.map((_, i) => i).filter((i) => similar.subject[i] !== null) : [];
  const border = { borderColor: 'var(--th-border)' };
  const sampleOf = (r: Row) => {
    const g = groupDef(cfg, r.group);
    const v = g && g.sample.floor > 0 ? g.sample.get(r) : null;
    return v === null || v === undefined ? '' : `${Math.round(v).toLocaleString()} ${g!.sample.label}`;
  };

  return (
    <div className="mt-5" ref={top}>
      <PlayerSearch
        cfg={cfg}
        index={index}
        disabled={false}
        taken={new Set(subjectKey ? [subjectKey] : [])}
        listId="player-results"
        onPick={(p) => open(p.key)}
      />

      {!subject && (
        <Notice>
          {loading ? 'Loading player…' : 'That player link does not match anyone in the data. Search above to open a profile.'}
        </Notice>
      )}

      {subject && (
        <>
          <ProfileHeader
            cfg={cfg}
            player={subject.player}
            bio={bioFile.bios[subject.player.id]}
            career={bioFile.careers[subject.player.id] ?? []}
            index={index}
            isCurrent={subject.player.season === index.seasons[0].key}
            onSeason={open}
          />

          <section className="mt-8" aria-label="Percentile ranks">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <h3 className="pixel m-0 text-[10px]" style={{ color: 'var(--th-ink)' }}>HOW HE RANKS</h3>
              <div className="flex flex-wrap gap-x-5 gap-y-2">
                <Segmented
                  label="Numbers"
                  value={mode.key}
                  onChange={setModeKey}
                  options={cfg.modes.map((m) => ({ value: m.key, label: m.label }))}
                />
                {cfg.poolOptions.length > 1 && (
                  <Segmented
                    label={cfg.poolOptionLabel}
                    value={option.key}
                    onChange={setOptionKey}
                    options={cfg.poolOptions.map((o) => ({ value: o.key, label: o.label }))}
                  />
                )}
              </div>
            </div>

            {subject.group?.note && (
              <p className="mt-3 rounded-md border px-3 py-2 text-[13px] leading-normal" style={{ ...border, background: 'var(--th-inset)', color: 'var(--th-ink)' }}>
                {subject.group.note}
              </p>
            )}

            {report && (
              <p className="mt-3 text-[15px] leading-normal" style={{ color: 'var(--th-ink)' }}>
                <b>{subject.player.name}</b> is in the{' '}
                {report.top.map((r, i) => (
                  <span key={r.stat.key}>
                    {i > 0 && (i === report.top.length - 1 ? ' and ' : ', ')}
                    <b>{ordinal(r.pct)}{i === 0 ? ' percentile' : ''}</b>
                    {i === 0 ? ` of ${subject.option.noun ?? subject.group!.label}` : ''} for {plain(r.stat.label)}
                  </span>
                ))}
                {report.low.pct < report.top[report.top.length - 1].pct
                  ? `; lowest is ${plain(report.low.stat.label)} (${ordinal(report.low.pct)}).`
                  : '.'}
              </p>
            )}
            {statsFor(cfg, subject.player.group).length > 0 && (
            <p className="mb-3 mt-1 text-[13px]" style={{ color: 'var(--th-muted)' }}>
              Ranked {poolLine(subject)}
              {subject.group && !subject.qualified && subject.group.sample.floor > 0
                ? ` · he has ${sampleOf(subject.player) || `no ${subject.group.sample.label}`}, under the cutoff, so treat it as a small sample`
                : ''}
              . Red is low, yellow is middle, green is high; where lower is better the scale is
              flipped, so green is always good. Grey chips are role or style, not quality.
            </p>
            )}

            {statsFor(cfg, subject.player.group).length > 0 && (
              <PercentileTable cfg={cfg} subject={subject} mode={mode} />
            )}
          </section>

          {similar && similar.similar.length > 0 && subject.group && (
            <section className="mt-8" aria-label="Similar players">
              <h3 className="pixel m-0 text-[10px] leading-[1.6]" style={{ color: 'var(--th-ink)' }}>
                MOST SIMILAR {(subject.option.noun ?? subject.group.label).toUpperCase()}
              </h3>
              <p className="mt-2 text-[13px] leading-normal" style={{ color: 'var(--th-muted)' }}>
                The ten closest statistical profiles among {subject.option.noun ?? subject.group.label},{' '}
                <b>{subject.option.describe(subject.player)}</b>. Each chip is a percentile in that same
                pool ({cfg.modes[0].label.toLowerCase()} for counting stats); the match score is 100 minus
                the typical gap to {subject.player.name}’s row. Similar shape of game, not equal quality.
              </p>
              <div className="mt-3 overflow-x-auto rounded-lg border" style={{ ...border, background: 'var(--th-card)' }}>
                <table className="w-full border-collapse text-[13px]" style={{ color: 'var(--th-ink)' }}>
                  <thead>
                    <tr style={{ background: 'var(--th-head-bg)', color: 'var(--th-head-ink)' }}>
                      <th scope="col" className="px-3 py-2 text-left text-[12px] font-medium">Player</th>
                      <th scope="col" className="px-2 py-2 text-right text-[12px] font-medium">Match</th>
                      {profileCols.map((i) => similar.stats[i]).map((s) => (
                        <th key={s.key} scope="col" title={s.hint ?? s.label} className="px-1 py-2 text-center text-[12px] font-medium">
                          {s.short ?? s.label}
                        </th>
                      ))}
                      <th scope="col" aria-label="Compare" className="px-3 py-2" />
                    </tr>
                  </thead>
                  <tbody>
                    {[{ player: subject.player, score: null as number | null, profile: similar.subject }, ...similar.similar].map((row, n) => {
                      const { player } = row;
                      const used = taken.has(player.key);
                      const full = compareKeys.length >= MAX_COMPARE;
                      return (
                        <tr key={player.key} style={n === 0 ? { background: 'var(--th-zebra)' } : undefined}>
                          <th scope="row" className="min-w-[190px] border-t px-3 py-2 text-left font-normal" style={border}>
                            {n === 0 ? (
                              <span className="text-[14px] font-semibold">{player.name}</span>
                            ) : (
                              <button type="button" onClick={() => open(player.key)} className="p-0 text-left text-[14px] font-semibold underline-offset-2 hover:underline" style={{ color: 'var(--th-ink)' }} title={`Open ${player.name}’s profile`}>
                                {player.name}
                              </button>
                            )}
                            <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-[12px]" style={{ color: 'var(--th-muted)' }}>
                              <Badge cfg={cfg} row={player} />
                              <span>{cfg.sub(player)}</span>
                            </div>
                            <div className="mt-0.5 text-[12px]" style={{ color: 'var(--th-muted)' }}>{sampleOf(player)}</div>
                          </th>
                          <td className="border-t px-2 py-2 text-right text-[14px] font-semibold tabular-nums" style={border}>{row.score ?? ''}</td>
                          {profileCols.map((i) => (
                            <td key={i} className="border-t px-1 py-2 text-center" style={border}>
                              <PctChip pct={row.profile[i]} stat={similar.stats[i]} />
                            </td>
                          ))}
                          <td className="border-t px-3 py-2 text-right" style={border}>
                            {n > 0 && (
                              <button
                                type="button"
                                disabled={used || full}
                                onClick={() => addCompare(player)}
                                className="rounded-md border px-2.5 py-1 text-[13px]"
                                style={{ ...border, color: used || full ? 'var(--th-faint)' : 'var(--th-ink)', background: 'var(--th-inset)' }}
                              >
                                {used ? 'Added' : 'Compare'}
                              </button>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}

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
                cfg={cfg}
                index={index}
                disabled={compareKeys.length >= MAX_COMPARE}
                taken={taken}
                listId="compare-results"
                onPick={addCompare}
              />
              {ranked.compare.length === 0 ? (
                <p className="mb-0 mt-3 text-[13px]" style={{ color: 'var(--th-muted)' }}>
                  Search above, or press Compare on a similar player, to put someone next to{' '}
                  {subject.player.name}. Every player is ranked inside his own position group and
                  season, so a chip is comparable across columns even when the raw numbers are not.
                </p>
              ) : (
                <CompareTable
                  cfg={cfg}
                  columns={[subject, ...ranked.compare]}
                  mode={mode}
                  onRemove={(key) => setCompareKeys((prev) => prev.filter((k) => k !== key))}
                />
              )}
            </div>
          </details>

          <p className="mt-6 text-[12px] leading-normal" style={{ color: 'var(--th-muted)' }}>{cfg.notes}</p>
        </>
      )}

      <p className="mt-6 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        Data: {index.source} · updated {index.generated_at.slice(0, 10)}.
      </p>
    </div>
  );
}
