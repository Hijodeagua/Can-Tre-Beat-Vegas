import Link from 'next/link';

import { fmtPct } from '@/app/lib/format';

/**
 * The top of the home page: who each model has winning each competition.
 *
 * One card per sport, one row per competition, each row the favourite
 * with its probability and the next club behind it — because "Arsenal
 * 78%" and "Charlotte 14%" are both a favourite and are not the same
 * kind of claim, and the runner-up is the cheapest way to show which.
 *
 * Every number is read straight out of the forecast the sport's own page
 * publishes, so this section cannot disagree with the tables behind it.
 * A sport with nothing to forecast right now (off-season, or no title
 * simulation yet) keeps its card and says so rather than disappearing.
 */

export interface PredictionRow {
  /** The competition: "Premier League", "Super Bowl", "SEC title". */
  label: string;
  winner: string;
  p: number;
  /** The next most likely winner, when there is one worth naming. */
  next?: { team: string; p: number };
  /** Already decided rather than forecast. */
  final?: boolean;
}

export interface PredictionCard {
  key: string;
  name: string;
  emoji: string;
  accent: string;
  accentInk: string;
  /** e.g. "run 2026-11-29". */
  asOf?: string;
  rows: PredictionRow[];
  /** Shown instead of rows when the sport has no forecast to report. */
  empty?: string;
  /** One line under the rows about what they are. */
  note?: string;
  links: { href: string; label: string; primary?: boolean }[];
}

function Row({ row }: { row: PredictionRow }) {
  return (
    <div className="py-2" style={{ borderTop: '1px solid var(--th-border)' }}>
      <div className="text-[10px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>
        {row.label}
      </div>
      <div className="mt-0.5 flex items-baseline gap-2">
        <span className="text-[14px] font-semibold" style={{ color: 'var(--th-ink)' }}>
          {row.winner}
        </span>
        <span className="ml-auto text-[14px] font-semibold tabular-nums"
              style={{ color: 'var(--th-ink)' }}>
          {row.final ? 'won' : fmtPct(row.p)}
        </span>
      </div>
      {/* The share itself, as a bar: the difference between a 78%
          favourite and a 14% one should be visible before it is read. */}
      {!row.final && (
        <div className="mt-1 h-[3px] rounded-full" style={{ background: 'var(--th-chip)' }}>
          <div
            className="h-full rounded-full"
            style={{
              width: `${Math.max(2, Math.min(100, row.p * 100))}%`,
              background: 'var(--sport-accent)',
            }}
          />
        </div>
      )}
      {row.next && !row.final && (
        <div className="mt-1 text-[11.5px]" style={{ color: 'var(--th-faint)' }}>
          then {row.next.team} {fmtPct(row.next.p)}
        </div>
      )}
    </div>
  );
}

export default function ModelPredictions({ cards }: { cards: PredictionCard[] }) {
  if (cards.length === 0) return null;
  return (
    <section className="mt-6">
      <h3 className="pixel m-0 text-[12px]" style={{ color: 'var(--th-ink)' }}>
        MODEL PREDICTIONS
      </h3>
      <p className="mt-2 text-[13px]" style={{ color: 'var(--th-muted)' }}>
        Who each model has winning it all — the favourite in every competition it
        simulates, as of its latest run.
      </p>
      <div className="mt-3 grid items-start gap-4 [grid-template-columns:repeat(auto-fit,minmax(270px,1fr))]">
        {cards.map((card) => (
          <div
            key={card.key}
            className="flex flex-col rounded-lg border"
            style={{
              borderColor: 'var(--th-border)',
              background: 'var(--th-card)',
              ['--sport-accent' as string]: card.accent,
              ['--sport-accent-ink' as string]: card.accentInk,
            }}
          >
            <div
              className="flex items-center justify-between gap-2 rounded-t-lg px-4 py-2"
              style={{ background: 'var(--sport-accent)' }}
            >
              <span className="pixel text-[11px]" style={{ color: 'var(--sport-accent-ink)' }}>
                {card.emoji} {card.name.toUpperCase()}
              </span>
              {card.asOf && (
                <span className="pixel whitespace-nowrap text-[8px] tracking-[0.08em]"
                      style={{ color: 'var(--sport-accent-ink)' }}>
                  {card.asOf.toUpperCase()}
                </span>
              )}
            </div>
            <div className="flex flex-1 flex-col px-4 pb-3">
              {card.rows.length > 0 ? (
                // The first row sits flush under the header band.
                <div className="[&>*:first-child]:border-t-0">
                  {card.rows.map((row) => <Row key={row.label} row={row} />)}
                </div>
              ) : (
                <p className="mt-3 text-[13px]" style={{ color: 'var(--th-muted)' }}>
                  {card.empty}
                </p>
              )}
              {card.note && card.rows.length > 0 && (
                <p className="mt-1 text-[11.5px]" style={{ color: 'var(--th-faint)' }}>
                  {card.note}
                </p>
              )}
              {card.links.length > 0 && (
                <div className="flex flex-wrap items-center gap-x-3 gap-y-2 pt-3">
                  {card.links.map((l) => (l.primary ? (
                    <Link
                      key={l.href}
                      href={l.href}
                      className="rounded-full px-3 py-1 text-[12px] font-semibold"
                      style={{
                        background: 'var(--sport-accent)',
                        color: 'var(--sport-accent-ink)',
                      }}
                    >
                      {l.label}
                    </Link>
                  ) : (
                    <Link
                      key={l.href}
                      href={l.href}
                      className="text-[12.5px] underline-offset-2 hover:underline"
                      style={{ color: 'var(--th-muted)' }}
                    >
                      {l.label}
                    </Link>
                  )))}
                </div>
              )}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
