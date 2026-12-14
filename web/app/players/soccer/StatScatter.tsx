'use client';

/**
 * Stat scatter: one season, a set of leagues, one position group and two
 * stats, every qualifying player a dot. Replaces the old one-on-one
 * comparison table - the question it answers is "who in this pool is
 * good at both", not "how do these two players line up".
 *
 * Axes are percentiles inside the plotted pool by default (so any two
 * stats share a 0-100 scale and the 50th-percentile lines split the
 * chart into quadrants), or the raw per-90 / total numbers.
 *
 * State lives in the URL next to the profile's `?p=`: `sx`, `sy` (stat
 * keys), `sl` (league set), `sg` (group), `ss` (season), `sm` (minutes),
 * `sa` (axis), so a chart can be shared.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  fmtStat, fold, GROUP_LABEL, isTop5, LEAGUE_BADGE, loadSeason, MIN_POOL, minutesFloor, percentile,
  seasonOptionLabel, STATS, statValue,
  type MinutesRule, type PlayerIndex, type PlayerSeason, type PositionGroup, type StatDef,
} from '@/app/lib/players';

type Axis = 'pct' | 'p90' | 'total';
const GROUPS: PositionGroup[] = ['FW', 'MF', 'DF', 'GK'];
const MINUTES_OPTIONS: MinutesRule[] = ['auto', 300, 600, 900, 1500];
const TOP5_KEYS = ['epl', 'la_liga', 'bundesliga', 'serie_a', 'ligue_1'];

/** A sensible first pair per position, so the chart says something before anyone touches it. */
const DEFAULT_PAIR: Record<PositionGroup, [string, string]> = {
  FW: ['xa', 'npxg'],
  MF: ['tkl_int', 'xgbuildup'],
  DF: ['xgbuildup', 'tkl_int'],
  GK: ['save_pct', 'goals_prevented'],
};

/** Stats offered on the axes: everything that is ranked. */
const AXIS_STATS = STATS.filter((s) => !s.noRank);
const statByKey = (k: string | null) => AXIS_STATS.find((s) => s.key === k) ?? null;

/* plot geometry (SVG user units; the SVG scales to its box) */
const W = 900;
const H = 620;
const M = { top: 34, right: 24, bottom: 56, left: 64 };
const PW = W - M.left - M.right;
const PH = H - M.top - M.bottom;
const LABEL_FONT = 12;

interface Point {
  p: PlayerSeason;
  xv: number;
  yv: number;
  xp: number | null;
  yp: number | null;
  /** plotted coordinates */
  x: number;
  y: number;
  sx: number;
  sy: number;
}

function readParams() {
  if (typeof window === 'undefined') return new URLSearchParams();
  return new URLSearchParams(window.location.search);
}

function writeParams(next: Record<string, string | null>) {
  const url = new URL(window.location.href);
  Object.entries(next).forEach(([k, v]) => (v === null ? url.searchParams.delete(k) : url.searchParams.set(k, v)));
  window.history.replaceState(null, '', url.toString().replace(/%3A/gi, ':').replace(/%2C/gi, ','));
}

function niceTicks(lo: number, hi: number, count = 5): number[] {
  if (!(hi > lo)) return [lo];
  if (lo === -3 && hi === 103) return [0, 20, 40, 60, 80, 100];
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Number(v.toFixed(10)));
  return out;
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function surname(name: string): string {
  const parts = name.trim().split(/\s+/);
  return parts.length > 1 ? `${parts[0][0]}. ${parts.slice(1).join(' ')}` : name;
}

function Chips<T extends string | number>({
  label, options, value, onChange,
}: {
  label: string;
  options: { value: T; label: string; disabled?: boolean }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="w-[74px] text-[12px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>{label}</span>
      <div className="flex flex-wrap gap-1" role="group" aria-label={label}>
        {options.map((o) => {
          const on = o.value === value;
          return (
            <button
              key={String(o.value)}
              type="button"
              aria-pressed={on}
              disabled={o.disabled}
              onClick={() => onChange(o.value)}
              className="rounded-md border px-2.5 py-1 text-[13px] disabled:opacity-40"
              style={{
                borderColor: on ? 'var(--th-ink)' : 'var(--th-border)',
                background: on ? 'var(--th-ink)' : 'var(--th-card)',
                color: on ? 'var(--th-card)' : 'var(--th-muted)',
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

function StatSelect({
  label, value, onChange, available,
}: {
  label: string;
  value: string;
  onChange: (k: string) => void;
  available: Set<string>;
}) {
  const sections = Array.from(new Set(AXIS_STATS.map((s) => s.section)));
  return (
    <label className="flex flex-wrap items-center gap-2">
      <span className="w-[74px] text-[12px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>{label}</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="min-w-[220px] rounded-md border px-2 py-1.5 text-[14px]"
        style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)', color: 'var(--th-ink)' }}
      >
        {sections.map((sec) => {
          const opts = AXIS_STATS.filter((s) => s.section === sec && (available.has(s.key) || s.key === value));
          if (!opts.length) return null;
          return (
            <optgroup key={sec} label={sec}>
              {opts.map((s) => (
                <option key={s.key} value={s.key}>
                  {s.label}{s.lowerBetter ? ' (lower is better)' : ''}{available.has(s.key) ? '' : ' — no data here'}
                </option>
              ))}
            </optgroup>
          );
        })}
      </select>
    </label>
  );
}

export default function StatScatter({
  index, subject, onOpen,
}: {
  index: PlayerIndex;
  subject: PlayerSeason;
  onOpen: (key: string) => void;
}) {
  const leagueName = (k: string) => index.leagues[k] ?? k;
  const init = useRef(readParams());
  const [seasonKey, setSeasonKey] = useState<number>(() => Number(init.current.get('ss')) || subject.season);
  const [leagues, setLeagues] = useState<string>(
    () => init.current.get('sl') ?? (isTop5(subject.league) ? 'top5' : subject.league));
  const [group, setGroup] = useState<PositionGroup>(() => {
    const g = init.current.get('sg') as PositionGroup | null;
    return g && GROUPS.includes(g) ? g : subject.group ?? 'FW';
  });
  const [xKey, setXKey] = useState<string>(() => statByKey(init.current.get('sx'))?.key ?? DEFAULT_PAIR[group][0]);
  const [yKey, setYKey] = useState<string>(() => statByKey(init.current.get('sy'))?.key ?? DEFAULT_PAIR[group][1]);
  const [minutes, setMinutes] = useState<MinutesRule>(() => {
    const m = init.current.get('sm');
    return m && m !== 'auto' && Number(m) > 0 ? Number(m) : 'auto';
  });
  const [axis, setAxis] = useState<Axis>(() => {
    const a = init.current.get('sa');
    return a === 'p90' || a === 'total' ? a : 'pct';
  });
  const [rows, setRows] = useState<PlayerSeason[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [hover, setHover] = useState<Point | null>(null);
  const [find, setFind] = useState('');

  // Follow the profile: a new subject moves the chart to his season and position.
  const lastSubject = useRef(subject.key);
  useEffect(() => {
    if (lastSubject.current === subject.key) return;
    lastSubject.current = subject.key;
    setSeasonKey(subject.season);
    if (subject.group && subject.group !== group) {
      setGroup(subject.group);
      setXKey(DEFAULT_PAIR[subject.group][0]);
      setYKey(DEFAULT_PAIR[subject.group][1]);
    }
    if (!isTop5(subject.league) && leagues !== subject.league) setLeagues(subject.league);
    if (isTop5(subject.league) && leagues === 'mls') setLeagues('top5');
  }, [subject, group, leagues]);

  useEffect(() => {
    writeParams({
      ss: String(seasonKey), sl: leagues, sg: group, sx: xKey, sy: yKey,
      sm: String(minutes), sa: axis, c: null,
    });
  }, [seasonKey, leagues, group, xKey, yKey, minutes, axis]);

  const entry = index.seasons.find((s) => s.key === seasonKey) ?? index.seasons[0];
  useEffect(() => {
    let live = true;
    setRows(null);
    setFailed(false);
    loadSeason(entry).then((r) => live && setRows(r), () => live && setFailed(true));
    return () => {
      live = false;
    };
  }, [entry]);

  const leagueSet = useMemo(
    () => new Set(leagues === 'top5' ? TOP5_KEYS : [leagues]),
    [leagues],
  );
  const floor = rows ? minutesFloor(minutes, rows) : 0;
  const pool = useMemo(
    () => (rows ?? []).filter((p) => p.group === group && p.min >= floor && leagueSet.has(p.league)),
    [rows, group, floor, leagueSet],
  );

  // A stat is offered when enough of the pool has it.
  const available = useMemo(() => {
    const out = new Set<string>();
    AXIS_STATS.forEach((s) => {
      let n = 0;
      for (const p of pool) if (s.value(p) != null && (n += 1) >= MIN_POOL) break;
      if (n >= MIN_POOL) out.add(s.key);
    });
    return out;
  }, [pool]);

  const xStat = statByKey(xKey) ?? AXIS_STATS[0];
  const yStat = statByKey(yKey) ?? AXIS_STATS[1];
  const mode = axis === 'total' ? 'total' : 'p90';

  const chart = useMemo(() => {
    const raw = pool
      .map((p) => ({ p, xv: statValue(xStat, p, mode), yv: statValue(yStat, p, mode) }))
      .filter((r): r is { p: PlayerSeason; xv: number; yv: number } => r.xv !== null && r.yv !== null);
    if (raw.length < MIN_POOL) return null;
    const both = raw.map((r) => r.p);
    const pts = raw.map((r) => ({
      ...r,
      xp: percentile(xStat, r.p, both, mode),
      yp: percentile(yStat, r.p, both, mode),
    }));
    let xs: number[];
    let ys: number[];
    let xDom: [number, number];
    let yDom: [number, number];
    let xMid: number;
    let yMid: number;
    if (axis === 'pct') {
      xs = pts.map((r) => r.xp ?? 0);
      ys = pts.map((r) => r.yp ?? 0);
      xDom = [-3, 103];
      yDom = [-3, 103];
      xMid = 50;
      yMid = 50;
    } else {
      xs = pts.map((r) => r.xv);
      ys = pts.map((r) => r.yv);
      const pad = (lo: number, hi: number): [number, number] => {
        const d = hi - lo || Math.abs(hi) || 1;
        return [lo - d * 0.04, hi + d * 0.04];
      };
      xDom = pad(Math.min(...xs), Math.max(...xs));
      yDom = pad(Math.min(...ys), Math.max(...ys));
      xMid = median(xs);
      yMid = median(ys);
    }
    const sx = (v: number) => M.left + ((v - xDom[0]) / (xDom[1] - xDom[0])) * PW;
    const sy = (v: number) => M.top + PH - ((v - yDom[0]) / (yDom[1] - yDom[0])) * PH;
    // Raw axes for a lower-is-better stat would put the good end on the left/bottom; percentile
    // axes are already flipped, so "up and right is good" holds in pct mode only.
    const points: Point[] = pts.map((r, i) => ({ ...r, x: xs[i], y: ys[i], sx: sx(xs[i]), sy: sy(ys[i]) }));
    return { points, xDom, yDom, xMid, yMid, sx, sy };
  }, [pool, xStat, yStat, mode, axis]);

  // Which dots get a name: the subject, search hits, the best at both, and the best at each.
  const labels = useMemo(() => {
    type Label = { pt: Point; x: number; y: number; w: number; anchor: 'start' | 'end' };
    if (!chart) return [] as Label[];
    const q = fold(find.trim());
    const hits = q.length >= 2
      ? chart.points.filter((pt) => fold(`${pt.p.name} ${pt.p.team}`).includes(q))
      : [];
    const xr = (pt: Point) => (pt.x - chart.xDom[0]) / (chart.xDom[1] - chart.xDom[0]);
    const yr = (pt: Point) => (pt.y - chart.yDom[0]) / (chart.yDom[1] - chart.yDom[0]);
    const by = (f: (pt: Point) => number) => [...chart.points].sort((a, b) => f(b) - f(a));
    const wanted: Point[] = [
      ...chart.points.filter((pt) => pt.p.key === subject.key),
      ...hits.slice(0, 12),
      ...by((pt) => Math.min(xr(pt), yr(pt))).slice(0, 10),
      ...by(xr).slice(0, 5),
      ...by(yr).slice(0, 5),
      ...by((pt) => xr(pt) - yr(pt)).slice(0, 3),
      ...by((pt) => yr(pt) - xr(pt)).slice(0, 3),
    ];
    // Greedy placement: keep a label only where it does not overlap one already placed.
    const placed: Label[] = [];
    const boxes: [number, number, number, number][] = [];
    const seen = new Set<string>();
    for (const pt of wanted) {
      if (seen.has(pt.p.key)) continue;
      seen.add(pt.p.key);
      const text = surname(pt.p.name);
      const w = text.length * LABEL_FONT * 0.56;
      const right = pt.sx + 8 + w < W - M.right;
      const x = right ? pt.sx + 8 : pt.sx - 8;
      const x0 = right ? x : x - w;
      const box: [number, number, number, number] = [x0, pt.sy - LABEL_FONT / 2 - 1, x0 + w, pt.sy + LABEL_FONT / 2 + 1];
      const forced = pt.p.key === subject.key || hits.includes(pt);
      const clash = boxes.some((b) => !(box[2] < b[0] || box[0] > b[2] || box[3] < b[1] || box[1] > b[3]));
      if (clash && !forced) continue;
      boxes.push(box);
      placed.push({ pt, x, y: pt.sy, w, anchor: right ? 'start' : 'end' });
    }
    return placed;
  }, [chart, find, subject.key]);

  const seasonLeagues = entry.leagues;
  const leagueOptions = [
    { value: 'top5', label: 'Top 5', disabled: !TOP5_KEYS.some((k) => seasonLeagues.includes(k)) },
    ...[...TOP5_KEYS, 'mls'].map((k) => ({ value: k, label: leagueName(k), disabled: !seasonLeagues.includes(k) })),
  ];
  const changeGroup = (g: PositionGroup) => {
    setGroup(g);
    setXKey(DEFAULT_PAIR[g][0]);
    setYKey(DEFAULT_PAIR[g][1]);
  };
  const axisName = (s: StatDef) =>
    `${s.label}${s.kind === 'count' && axis === 'p90' ? ' per 90' : ''}${axis === 'pct' ? ' · percentile' : ''}`;
  const fmtAxis = (s: StatDef, v: number) => (axis === 'pct' ? String(Math.round(v)) : fmtStat(s, v, mode));
  const mixedSources = leagues === 'top5' && entry.sources &&
    new Set(TOP5_KEYS.map((k) => entry.sources?.[k]).filter(Boolean)).size > 1;
  const top = chart
    ? [...chart.points]
      .filter((pt) => pt.xp !== null && pt.yp !== null)
      .sort((a, b) => (b.xp! + b.yp!) - (a.xp! + a.yp!))
      .slice(0, 15)
    : [];
  const border = { borderColor: 'var(--th-border)' };
  const shownLeagues = Array.from(leagueSet).filter((k) => chart?.points.some((pt) => pt.p.league === k));

  return (
    <section className="mt-8" aria-label="Stat scatter">
      <h3 className="pixel m-0 text-[10px] leading-[1.6]" style={{ color: 'var(--th-ink)' }}>STAT SCATTER</h3>
      <p className="mt-2 text-[13px] leading-normal" style={{ color: 'var(--th-muted)' }}>
        Pick leagues, a position and two stats to see the whole pool at once. On percentile axes up and
        right is always better (cards, fouls and goals conceded are flipped), and the dashed lines are
        the 50th percentile. Hover a dot for numbers; click it to open that player.
      </p>

      <div className="mt-3 flex flex-col gap-2 rounded-lg border p-3" style={{ ...border, background: 'var(--th-card)' }}>
        <label className="flex flex-wrap items-center gap-2">
          <span className="w-[74px] text-[12px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>Season</span>
          <select
            value={seasonKey}
            onChange={(e) => setSeasonKey(Number(e.target.value))}
            className="rounded-md border px-2 py-1.5 text-[14px]"
            style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)', color: 'var(--th-ink)' }}
          >
            {index.seasons.map((s) => <option key={s.key} value={s.key}>{seasonOptionLabel(s)}</option>)}
          </select>
        </label>
        <Chips label="Leagues" value={leagues} onChange={setLeagues} options={leagueOptions} />
        <Chips
          label="Position"
          value={group}
          onChange={changeGroup}
          options={GROUPS.map((g) => ({ value: g, label: GROUP_LABEL[g] }))}
        />
        <StatSelect label="X axis" value={xKey} onChange={setXKey} available={available} />
        <StatSelect label="Y axis" value={yKey} onChange={setYKey} available={available} />
        <div className="flex flex-wrap gap-x-5 gap-y-2">
          <Chips
            label="Axes"
            value={axis}
            onChange={setAxis}
            options={[{ value: 'pct', label: 'Percentile' }, { value: 'p90', label: 'Per 90' }, { value: 'total', label: 'Totals' }]}
          />
          <Chips
            label="Min. min"
            value={minutes}
            onChange={setMinutes}
            options={MINUTES_OPTIONS.map((m) => ({ value: m, label: m === 'auto' ? `Auto (${floor})` : String(m) }))}
          />
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="w-[74px] text-[12px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>Find</span>
          <input
            type="search"
            value={find}
            onChange={(e) => setFind(e.target.value)}
            placeholder="Label a player or club…"
            className="min-w-[220px] rounded-md border px-2 py-1.5 text-[14px]"
            style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)', color: 'var(--th-ink)' }}
          />
        </div>
      </div>

      {failed && <p className="mt-3 text-[13px]" style={{ color: 'var(--th-muted)' }}>This season failed to load.</p>}
      {!failed && !rows && <p className="mt-3 text-[13px]" style={{ color: 'var(--th-muted)' }}>Loading season…</p>}
      {rows && !chart && (
        <p className="mt-3 rounded-md border px-3 py-2 text-[13px]" style={{ ...border, color: 'var(--th-muted)' }}>
          Fewer than {MIN_POOL} {GROUP_LABEL[group].toLowerCase()} with {floor}+ minutes have both numbers here.
          Try another season, a lower minutes cutoff, or other stats (2026-27 outside the Premier League is
          box scores only, with no xG or defending).
        </p>
      )}

      {chart && (
        <>
          <p className="mb-1 mt-3 text-[13px]" style={{ color: 'var(--th-muted)' }}>
            <b style={{ color: 'var(--th-ink)' }}>{chart.points.length}</b> {GROUP_LABEL[group].toLowerCase()},{' '}
            {leagues === 'top5' ? 'top 5 leagues' : leagueName(leagues)}, {entry.label}, {floor}+ minutes
            {chart.points.length < pool.length ? ` (${pool.length - chart.points.length} more have no number for one of the stats)` : ''}.
            {mixedSources ? ' The five leagues come from different sources this season, so xG is not like for like across them.' : ''}
          </p>
          <div className="mb-2 flex flex-wrap gap-3 text-[12px]" style={{ color: 'var(--th-muted)' }} aria-label="Legend">
            {shownLeagues.map((k) => (
              <span key={k} className="flex items-center gap-1.5">
                <svg width="10" height="10" aria-hidden><circle cx="5" cy="5" r="4.5" fill={LEAGUE_BADGE[k]?.bg ?? '#475569'} /></svg>
                {leagueName(k)}
              </span>
            ))}
            {chart.points.some((pt) => pt.p.key === subject.key) && (
              <span className="flex items-center gap-1.5">
                <svg width="12" height="12" aria-hidden><circle cx="6" cy="6" r="4.5" fill="none" stroke="var(--th-ink)" strokeWidth="2" /></svg>
                {subject.name}
              </span>
            )}
          </div>

          <div className="relative overflow-hidden rounded-lg border" style={{ ...border, background: 'var(--th-card)' }}>
            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="block h-auto w-full"
              role="img"
              aria-label={`Scatter of ${axisName(xStat)} against ${axisName(yStat)} for ${chart.points.length} players`}
              onMouseLeave={() => setHover(null)}
            >
              {/* quadrant tint: both above the line */}
              <rect
                x={chart.sx(chart.xMid)} y={M.top}
                width={M.left + PW - chart.sx(chart.xMid)} height={chart.sy(chart.yMid) - M.top}
                fill="var(--th-inset)"
              />
              {niceTicks(chart.xDom[0], chart.xDom[1]).map((t) => (
                <g key={`x${t}`}>
                  <line x1={chart.sx(t)} x2={chart.sx(t)} y1={M.top} y2={M.top + PH} stroke="var(--th-border)" strokeWidth={1} />
                  <text x={chart.sx(t)} y={M.top + PH + 18} textAnchor="middle" fontSize={12} fill="var(--th-faint)">{fmtAxis(xStat, t)}</text>
                </g>
              ))}
              {niceTicks(chart.yDom[0], chart.yDom[1]).map((t) => (
                <g key={`y${t}`}>
                  <line x1={M.left} x2={M.left + PW} y1={chart.sy(t)} y2={chart.sy(t)} stroke="var(--th-border)" strokeWidth={1} />
                  <text x={M.left - 8} y={chart.sy(t) + 4} textAnchor="end" fontSize={12} fill="var(--th-faint)">{fmtAxis(yStat, t)}</text>
                </g>
              ))}
              <line x1={chart.sx(chart.xMid)} x2={chart.sx(chart.xMid)} y1={M.top} y2={M.top + PH} stroke="var(--th-muted)" strokeDasharray="5 5" />
              <line x1={M.left} x2={M.left + PW} y1={chart.sy(chart.yMid)} y2={chart.sy(chart.yMid)} stroke="var(--th-muted)" strokeDasharray="5 5" />
              <text x={M.left + PW} y={M.top - 12} textAnchor="end" fontSize={12} fontWeight={600} fill="var(--th-muted)">
                {axis === 'pct' ? 'Above average at both' : 'Above median at both'}
              </text>

              <text x={M.left + PW / 2} y={H - 12} textAnchor="middle" fontSize={14} fontWeight={600} fill="var(--th-ink)">
                {axisName(xStat)} →
              </text>
              <text
                x={18} y={M.top + PH / 2} textAnchor="middle" fontSize={14} fontWeight={600} fill="var(--th-ink)"
                transform={`rotate(-90 18 ${M.top + PH / 2})`}
              >
                {axisName(yStat)} →
              </text>

              {chart.points.map((pt) => {
                const me = pt.p.key === subject.key;
                return (
                  <g
                    key={pt.p.key}
                    style={{ cursor: 'pointer' }}
                    onMouseEnter={() => setHover(pt)}
                    onClick={() => onOpen(pt.p.key)}
                  >
                    <circle cx={pt.sx} cy={pt.sy} r={10} fill="transparent" />
                    <circle
                      cx={pt.sx} cy={pt.sy} r={me ? 7 : 5}
                      fill={LEAGUE_BADGE[pt.p.league]?.bg ?? '#475569'}
                      fillOpacity={0.85}
                      stroke={me ? 'var(--th-ink)' : 'var(--th-card)'}
                      strokeWidth={me ? 3 : 1.5}
                    />
                  </g>
                );
              })}
              {labels.map(({ pt, x, y, anchor }) => (
                <text
                  key={`l${pt.p.key}`}
                  x={x} y={y + 4} textAnchor={anchor} fontSize={LABEL_FONT}
                  fontWeight={pt.p.key === subject.key ? 700 : 500}
                  fill="var(--th-ink)" stroke="var(--th-card)" strokeWidth={3} paintOrder="stroke"
                  style={{ pointerEvents: 'none' }}
                >
                  {surname(pt.p.name)}
                </text>
              ))}
              {hover && (
                <circle cx={hover.sx} cy={hover.sy} r={9} fill="none" stroke="var(--th-ink)" strokeWidth={2} style={{ pointerEvents: 'none' }} />
              )}
            </svg>

            {hover && (
              <div
                className="pointer-events-none absolute z-10 min-w-[200px] rounded-md border px-3 py-2 text-[13px] shadow"
                style={{
                  ...border,
                  background: 'var(--th-bar)',
                  color: 'var(--th-ink)',
                  left: `${(hover.sx / W) * 100}%`,
                  top: `${(hover.sy / H) * 100}%`,
                  transform: `translate(${hover.sx > W * 0.6 ? 'calc(-100% - 12px)' : '12px'}, ${hover.sy > H * 0.6 ? 'calc(-100% - 12px)' : '12px'})`,
                }}
              >
                <div className="font-semibold">{hover.p.name}</div>
                <div className="text-[12px]" style={{ color: 'var(--th-muted)' }}>
                  {hover.p.team} · {leagueName(hover.p.league)} · {hover.p.min.toLocaleString()}′
                </div>
                {[[xStat, hover.xv, hover.xp], [yStat, hover.yv, hover.yp]].map(([s, v, p]) => (
                  <div key={(s as StatDef).key} className="mt-1 flex justify-between gap-3 tabular-nums">
                    <span style={{ color: 'var(--th-muted)' }}>{(s as StatDef).label}</span>
                    <span>
                      {fmtStat(s as StatDef, v as number, mode)}
                      {p !== null ? <span style={{ color: 'var(--th-faint)' }}> · {p as number}th</span> : null}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {axis !== 'pct' && (xStat.lowerBetter || yStat.lowerBetter) && (
            <p className="mt-2 text-[12px]" style={{ color: 'var(--th-muted)' }}>
              Raw axes are not flipped: for {[xStat, yStat].filter((s) => s.lowerBetter).map((s) => s.label.toLowerCase()).join(' and ')} lower is better.
            </p>
          )}

          <details className="mt-3 rounded-lg border" style={{ ...border, background: 'var(--th-card)' }}>
            <summary className="cursor-pointer px-4 py-2 text-[14px] font-semibold" style={{ color: 'var(--th-ink)' }}>
              Best at both: top 15 as a table
            </summary>
            <div className="overflow-x-auto border-t" style={border}>
              <table className="w-full border-collapse text-[13px]" style={{ color: 'var(--th-ink)' }}>
                <thead>
                  <tr style={{ color: 'var(--th-faint)' }}>
                    <th scope="col" className="px-3 py-2 text-left font-medium">Player</th>
                    <th scope="col" className="px-3 py-2 text-right font-medium">{xStat.label}</th>
                    <th scope="col" className="px-3 py-2 text-right font-medium">{yStat.label}</th>
                  </tr>
                </thead>
                <tbody>
                  {top.map((pt) => (
                    <tr key={pt.p.key} style={pt.p.key === subject.key ? { background: 'var(--th-zebra)' } : undefined}>
                      <th scope="row" className="border-t px-3 py-1.5 text-left font-normal" style={border}>
                        <button
                          type="button"
                          onClick={() => onOpen(pt.p.key)}
                          className="p-0 text-left font-semibold underline-offset-2 hover:underline"
                          style={{ color: 'var(--th-ink)' }}
                        >
                          {pt.p.name}
                        </button>
                        <span className="ml-2 text-[12px]" style={{ color: 'var(--th-muted)' }}>{pt.p.team} · {leagueName(pt.p.league)}</span>
                      </th>
                      <td className="border-t px-3 py-1.5 text-right tabular-nums" style={border}>
                        {fmtStat(xStat, pt.xv, mode)} <span style={{ color: 'var(--th-faint)' }}>({pt.xp})</span>
                      </td>
                      <td className="border-t px-3 py-1.5 text-right tabular-nums" style={border}>
                        {fmtStat(yStat, pt.yv, mode)} <span style={{ color: 'var(--th-faint)' }}>({pt.yp})</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      )}
    </section>
  );
}
