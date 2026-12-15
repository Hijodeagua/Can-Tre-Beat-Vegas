'use client';

/**
 * Elo over time for the 2027 Women's World Cup field, on /soccer/womens.
 * Data: womens_elo_history.json (soccer_women.model.export_history), one
 * point per month since Dec 2018. The eight favourites by title odds get
 * coloured, labelled lines; any other team can be pinned.
 */
import { useMemo, useState } from 'react';
import EloTrendChart, { type EloSeries } from '@/app/components/EloTrendChart';
import history from '@/public/data/soccer/womens_elo_history.json';
import wc from '@/public/data/soccer/womens_wc_2027.json';

const WINDOWS = [
  { key: '8y', label: 'Since 2018', since: '2018-12-01' },
  { key: '4y', label: 'Since 2022', since: '2022-12-01' },
] as const;

const favourites = [...(wc.teams as { team: string; p_champion: number }[])]
  .sort((a, b) => b.p_champion - a.p_champion)
  .slice(0, 8)
  .map((t, i) => ({ team: t.team, rank: i + 1 }));

const allSeries = history.series as EloSeries[];
const teamNames = allSeries.map((s) => s.team).sort();

export default function WomensEloHistory() {
  const [win, setWin] = useState<(typeof WINDOWS)[number]['key']>('8y');
  const [pinned, setPinned] = useState<string[]>([]);
  const since = WINDOWS.find((w) => w.key === win)!.since;

  const series = useMemo(
    () => allSeries.map((s) => ({ team: s.team, points: s.points.filter(([d]) => String(d) >= since) })),
    [since],
  );

  const toggle = (t: string) =>
    setPinned((p) => (p.includes(t) ? p.filter((x) => x !== t) : [...p, t].slice(-3)));

  return (
    <section>
      <h3 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        ELO OVER TIME
      </h3>
      <div className="mt-3 flex flex-wrap gap-1.5">
        {WINDOWS.map((w) => (
          <button
            key={w.key}
            onClick={() => setWin(w.key)}
            aria-pressed={w.key === win}
            className="rounded-md px-2.5 py-1 text-[13px]"
            style={
              w.key === win
                ? { background: 'var(--sport-accent)', color: 'var(--sport-accent-ink)' }
                : { color: 'var(--th-muted)' }
            }
          >
            {w.label}
          </button>
        ))}
      </div>
      <div className="mt-3">
        <EloTrendChart
          series={series}
          pinned={pinned}
          labelled={{ top: favourites, basis: 'title odds' }}
        />
      </div>
      <div className="mt-3 flex flex-wrap gap-1 text-[12px]">
        <span style={{ color: 'var(--th-muted)' }}>Pin up to 3:</span>
        {teamNames
          .filter((t) => !favourites.some((f) => f.team === t))
          .map((t) => (
            <button
              key={t}
              onClick={() => toggle(t)}
              aria-pressed={pinned.includes(t)}
              className="rounded px-1.5 py-0.5"
              style={
                pinned.includes(t)
                  ? { background: 'var(--sport-accent)', color: 'var(--sport-accent-ink)' }
                  : { color: 'var(--th-muted)', border: '1px solid var(--th-border)' }
              }
            >
              {t}
            </button>
          ))}
      </div>
      <p className="mt-2 text-[12px]" style={{ color: 'var(--th-muted)' }}>
        Rating at the start of each month, through {history.data_through}. Numbered by title odds.
      </p>
    </section>
  );
}
