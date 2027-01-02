'use client';

/**
 * Every team placed at its Elo, one column per league, with the column's
 * average and median. Logos sit at their true height and are only moved
 * sideways to keep clear of each other.
 */
import { useEffect, useRef, useState } from 'react';
import SortableThemedTable from '@/app/components/SortableThemedTable';
import type { RatedGroup, RatedSport, RatedTeam } from '@/app/lib/ratings';

type Mode = 'now' | 'avg';
type Placed = { team: RatedTeam; group: string; elo: number; x: number; y: number };

const LEFT = 48;
const TOP = 12;
const PLOT = 480;
const FOOT = 74;

const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
function median(v: number[]): number {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
const fmt = (n: number) => Math.round(n).toLocaleString('en-US');

/** Sideways offset per team: the spot nearest the middle that touches nothing. */
function spread(ys: number[], size: number, half: number): number[] {
  const done: { x: number; y: number }[] = [];
  const spots = [0];
  for (let d = 4; d <= half; d += 4) spots.push(-d, d);
  return ys.map((y) => {
    const gap = (x: number) => Math.min(Infinity, ...done.map((p) => Math.hypot(p.x - x, p.y - y)));
    const x = spots.find((s) => gap(s) >= size) ?? spots.reduce((a, b) => (gap(b) > gap(a) ? b : a));
    done.push({ x, y });
    return x;
  });
}

function Choice<T extends string>({ label, value, options, onPick }: {
  label: string; value: T; options: { slug: T; label: string; off?: boolean }[]; onPick: (v: T) => void;
}) {
  return (
    <div className="flex flex-wrap gap-1" role="group" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.slug}
          onClick={() => onPick(o.slug)}
          disabled={o.off}
          aria-pressed={value === o.slug}
          className={`rounded-md px-3 py-2 text-[14px] disabled:opacity-40 ${value === o.slug ? 'font-semibold' : 'hover:bg-slate-100'}`}
          style={value === o.slug
            ? { background: 'var(--sport-accent)', color: 'var(--sport-accent-ink)' }
            : { color: 'var(--th-muted)' }}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

function Chart({ groups, mode }: { groups: RatedGroup[]; mode: Mode }) {
  const box = useRef<HTMLDivElement>(null);
  // Nothing is drawn until the width is known, so React is always listening
  // by the time a logo loads. Until it does, the team shows its initials.
  const [width, setWidth] = useState(0);
  const [ready, setReady] = useState<Set<string>>(new Set());
  const [hot, setHot] = useState<Placed | null>(null);

  useEffect(() => {
    if (!box.current) return;
    const seen = new ResizeObserver(([e]) => setWidth(e.contentRect.width));
    seen.observe(box.current);
    return () => seen.disconnect();
  }, []);
  useEffect(() => setHot(null), [groups, mode]);

  const most = Math.max(...groups.map((g) => g.teams.length));
  const size = most > 8 && groups.length > 6 ? 24 : 30;
  const least = groups.length === 1 ? 280 : most <= 6 ? 84 : groups.length > 6 ? 94 : 156;
  const full = Math.max(width, LEFT + groups.length * least);
  const col = (full - LEFT) / groups.length;
  const value = (t: RatedTeam) => (mode === 'avg' && t.avg !== null ? t.avg : t.now);
  const all = groups.flatMap((g) => g.teams.map(value));
  const step = Math.max(...all) - Math.min(...all) > 500 ? 100 : 50;
  const lo = Math.floor((Math.min(...all) - step * 0.35) / step) * step;
  const hi = Math.ceil((Math.max(...all) + step * 0.35) / step) * step;
  const y = (e: number) => TOP + ((hi - e) / (hi - lo)) * PLOT;
  const ticks = Array.from({ length: (hi - lo) / step + 1 }, (_, i) => lo + i * step);

  const placed: Placed[] = groups.flatMap((g, i) => {
    const teams = [...g.teams].sort((a, b) => value(b) - value(a));
    const dx = spread(teams.map((t) => y(value(t))), size + 2, Math.min(col / 2 - size / 2 - 3, 130));
    return teams.map((t, j) => ({
      team: t, group: g.name, elo: value(t), x: LEFT + col * (i + 0.5) + dx[j], y: y(value(t)),
    }));
  });
  const rank = (p: Placed) => 1 + groups.find((g) => g.name === p.group)!.teams.filter((t) => value(t) > p.elo).length;

  return (
    <div ref={box} className="mt-4">
      <div className="overflow-x-auto rounded-lg border" style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)' }}>
        <div className="relative" style={{ width: full, height: TOP + PLOT + FOOT }} onPointerLeave={() => setHot(null)}>
          {width > 0 && (
            <>
              <svg width={full} height={TOP + PLOT + FOOT} className="absolute left-0 top-0" aria-hidden="true">
                {ticks.map((t) => (
                  <g key={t}>
                    <line x1={LEFT} x2={full} y1={y(t)} y2={y(t)} stroke="var(--th-border)" />
                  </g>
                ))}
                {groups.map((g, i) => {
                  const v = g.teams.map(value);
                  const ink = g.color ?? 'var(--th-ink)';
                  const mid = LEFT + col * (i + 0.5);
                  const [a, b] = [LEFT + col * i + 6, LEFT + col * (i + 1) - 6];
                  return (
                    <g key={g.name}>
                      <line x1={a} x2={b} y1={y(mean(v))} y2={y(mean(v))} stroke={ink} strokeWidth="2.5" opacity=".55" />
                      <line x1={a} x2={b} y1={y(median(v))} y2={y(median(v))} stroke={ink} strokeWidth="2.5" strokeDasharray="5 4" opacity=".55" />
                      <text x={mid} y={TOP + PLOT + 26} textAnchor="middle" fontSize="14" fontWeight="700" fill={ink}>{g.name}</text>
                      <text x={mid} y={TOP + PLOT + 45} textAnchor="middle" fontSize="12" fill="var(--th-muted)">Avg {fmt(mean(v))}</text>
                      <text x={mid} y={TOP + PLOT + 61} textAnchor="middle" fontSize="12" fill="var(--th-muted)">Med {fmt(median(v))}</text>
                    </g>
                  );
                })}
              </svg>
              {/* Stays put while the columns scroll on a phone. */}
              <div className="sticky left-0 z-[3] h-full" style={{ width: LEFT - 4, background: 'var(--th-card)' }}>
                {ticks.map((t) => (
                  <span key={t} className="absolute right-1 text-[12px] leading-none" style={{ top: y(t) - 6, color: 'var(--th-muted)' }}>{fmt(t)}</span>
                ))}
              </div>
              {placed.map((p) => {
                const on = hot?.team.name === p.team.name;
                return (
                  <button
                    key={`${p.group}-${p.team.name}`}
                    aria-label={`${p.team.name}, ${fmt(p.elo)}`}
                    onPointerEnter={() => setHot(p)}
                    onFocus={() => setHot(p)}
                    onClick={() => setHot(p)}
                    className="absolute flex items-center justify-center p-0"
                    style={{ left: p.x - size / 2, top: p.y - size / 2, width: size, height: size, zIndex: on ? 2 : 1 }}
                  >
                    {!ready.has(p.team.logo ?? '') && (
                      <span
                        className="absolute inset-0 flex items-center justify-center rounded-full border font-semibold"
                        style={{
                          background: 'var(--th-card)', borderColor: 'var(--th-muted)', color: 'var(--th-ink)',
                          fontSize: p.team.abbr.length > 3 || size < 30 ? 8 : 10,
                        }}
                      >
                        {p.team.abbr}
                      </span>
                    )}
                    {p.team.logo && (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img
                        src={p.team.logo}
                        alt=""
                        width={size}
                        height={size}
                        style={{ objectFit: 'contain', width: size, height: size, opacity: ready.has(p.team.logo) ? 1 : 0 }}
                        onLoad={() => setReady((done) => new Set(done).add(p.team.logo as string))}
                      />
                    )}
                  </button>
                );
              })}
              {hot && (
                <div
                  className="pointer-events-none absolute z-10 rounded-md px-3 py-2 text-[13px] leading-snug"
                  style={{
                    background: 'var(--th-ink)', color: 'var(--th-page)', width: 214,
                    left: Math.min(Math.max(4, hot.x - 107), full - 218),
                    ...(hot.y > 110 ? { bottom: TOP + PLOT + FOOT - hot.y + size / 2 + 6 } : { top: hot.y + size / 2 + 6 }),
                  }}
                >
                  <b>{hot.team.name}</b>
                  <br />
                  #{rank(hot)} in {hot.group}
                  <br />
                  Now {fmt(hot.team.now)}
                  {hot.team.avg !== null && <> · season avg {fmt(hot.team.avg)}</>}
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

export default function RatingsBoard({ sports }: { sports: RatedSport[] }) {
  const [slug, setSlug] = useState(sports[0].slug);
  const [view, setView] = useState<string | null>(null);
  const [mode, setMode] = useState<Mode>('now');

  // Read after mount so the first sport still renders on the server.
  useEffect(() => {
    const asked = new URLSearchParams(window.location.search).get('sport');
    if (sports.some((s) => s.slug === asked)) setSlug(asked as string);
  }, [sports]);

  const sport = sports.find((s) => s.slug === slug) ?? sports[0];
  const shown = sport.views.find((v) => v.slug === view) ?? sport.views[0];
  const hasAvg = shown.groups.some((g) => g.teams.some((t) => t.avg !== null));
  const live: Mode = hasAvg ? mode : 'now';
  const pick = (s: string) => {
    setSlug(s);
    setView(null);
    window.history.replaceState(null, '', s === sports[0].slug ? window.location.pathname : `?sport=${s}`);
  };
  const rows = shown.groups
    .flatMap((g) => g.teams.map((t) => ({ ...t, group: g.name })))
    .sort((a, b) => (live === 'avg' ? (b.avg ?? b.now) - (a.avg ?? a.now) : b.now - a.now));

  return (
    <div className="mt-4">
      <div className="border-b pb-2" style={{ borderColor: 'var(--th-border)' }}>
        <Choice label="Sport" value={sport.slug} options={sports} onPick={pick} />
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-6 gap-y-2">
        <Choice<Mode>
          label="Which rating"
          value={live}
          options={[{ slug: 'now', label: 'Right now' }, { slug: 'avg', label: 'Season average', off: !hasAvg }]}
          onPick={setMode}
        />
        {sport.views.length > 1 && <Choice label="Group by" value={shown.slug} options={sport.views} onPick={setView} />}
      </div>

      <Chart groups={shown.groups} mode={live} />
      <p className="mt-2 text-[13px]" style={{ color: 'var(--th-muted)' }}>
        Solid line: average. Dashed line: median. {sport.note}
        {sport.asOf ? ` Ratings through ${sport.asOf}.` : ''} Tap a team for its numbers.
      </p>

      <div className="mt-6">
        <SortableThemedTable
          key={`${sport.slug}-${shown.slug}-${live}`}
          columns={[
            { header: '#', numeric: true }, { header: 'Team', strong: true }, { header: shown.label },
            { header: 'Now', numeric: true },
            ...(hasAvg ? [{ header: 'Season avg', numeric: true }, { header: 'Now vs avg', numeric: true }] : []),
          ]}
          rows={rows.map((t, i) => {
            const d = t.avg === null ? null : t.now - t.avg;
            const delta = d === null ? '—' : d > 0 ? `+${d}` : d < 0 ? `−${-d}` : '0';
            return {
              key: `${t.group}-${t.name}`,
              cells: [i + 1, t.name, t.group, fmt(t.now), ...(hasAvg ? [t.avg === null ? '—' : fmt(t.avg), delta] : [])],
              values: [i + 1, t.name, t.group, t.now, ...(hasAvg ? [t.avg, d] : [])],
            };
          })}
        />
      </div>
    </div>
  );
}
