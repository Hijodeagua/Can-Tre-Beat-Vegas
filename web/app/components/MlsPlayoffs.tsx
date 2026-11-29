'use client';

/**
 * The MLS Cup Playoffs as they actually stand.
 *
 * `MlsBracket` draws the bracket the *table* implies, which is the right
 * picture while the regular season is running and a column of 100%s once
 * it is over. From then on the forecast is conditioned on the real
 * bracket — results already in are kept, only the matches still to come
 * are simulated — and this draws that: every tie with the games played
 * in it, and against each side the share of simulations it goes through
 * in.
 *
 * One thing the page cannot always say is who won a shootout. The
 * results feed records the score and nothing about penalties, so a level
 * match is resolved by which side plays next; until that match exists
 * the tie is shown open, at the coin flip a shootout is.
 */

import { fmtPct } from '@/app/lib/format';
import type { SoccerMlsPlayoffs, SoccerMlsTie } from '@/app/lib/soccer';

const ROUND_LABEL: Record<SoccerMlsTie['round'], string> = {
  wild_card: 'Wild Card',
  round_one: 'Round One · best of 3',
  conf_semi: 'Conference Semifinal',
  conf_final: 'Conference Final',
  cup: 'MLS Cup',
};

/** Tie indices within a conference, as the forecast exports them. */
const WILD_CARD = 0;
const ROUND_ONE = [1, 2, 3, 4];
const SEMIS = [5, 6];
const CONF_FINAL = 7;

function shortName(team: string): string {
  return team
    .replace(/^(AFC|FC|AC|CF|SC)\s+/i, '')
    .replace(/\s+(FC|AFC|CF|SC)$/i, '');
}

function shortDate(iso: string): string {
  const d = new Date(`${iso}T00:00:00Z`);
  return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
}

/** Where a tie stands, in a few words. */
function tieStatus(tie: SoccerMlsTie): string {
  if (tie.winner) return 'Final';
  if (tie.games.length === 0) return tie.teams.length === 2 ? 'To play' : 'Awaiting sides';
  if (tie.format === 'best_of_3') {
    return tie.series
      ? `Series ${tie.series[0]}–${tie.series[1]}`
      : 'Shootout result pending';
  }
  return 'Shootout result pending';
}

function Name({ team, tracked }: { team: string; tracked: Set<string> }) {
  return (
    <>
      {tracked.has(team) && (
        <span aria-label="followed club" style={{ color: 'var(--th-accent)' }}>★ </span>
      )}
      {shortName(team)}
    </>
  );
}

function TieCard({ tie, tracked }: { tie: SoccerMlsTie; tracked: Set<string> }) {
  const p = new Map(tie.advance.map((a) => [a.team, a.p]));
  const follows = tie.teams.some((t) => tracked.has(t.team));
  return (
    <div
      className="rounded border p-2"
      style={{
        borderColor: follows ? 'var(--th-accent)' : 'var(--th-border)',
        background: 'var(--th-card)',
      }}
    >
      <div className="mb-1 flex items-baseline justify-between gap-2 text-[10px] uppercase tracking-wide"
           style={{ color: 'var(--th-faint)' }}>
        <span>{ROUND_LABEL[tie.round]}</span>
        <span>{tieStatus(tie)}</span>
      </div>

      {tie.teams.length === 2 ? (
        <div className="grid gap-0.5">
          {tie.teams.map((t, i) => {
            const out = tie.winner !== null && tie.winner !== t.team;
            return (
              <div key={t.team} className="flex items-baseline gap-1.5 text-[12px]"
                   style={{ color: out ? 'var(--th-faint)' : 'var(--th-ink)' }}>
                <span className="w-3 text-[10px] tabular-nums"
                      style={{ color: 'var(--th-faint)' }}>
                  {t.seed}
                </span>
                <span className={tie.winner === t.team ? 'font-bold' : 'font-semibold'}
                      style={{ textDecoration: out ? 'line-through' : undefined }}>
                  <Name team={t.team} tracked={tracked} />
                </span>
                {tie.series && (
                  <span className="tabular-nums" style={{ color: 'var(--th-muted)' }}>
                    {tie.series[i]}
                  </span>
                )}
                <span className="ml-auto text-[11px] tabular-nums"
                      style={{ color: 'var(--th-muted)' }}>
                  {tie.winner
                    ? (tie.winner === t.team ? 'through' : 'out')
                    : fmtPct(p.get(t.team) ?? 0)}
                </span>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="text-[11.5px]" style={{ color: 'var(--th-muted)' }}>
          {tie.advance.length > 0
            ? tie.advance.map((a, i) => (
              <span key={a.team}>
                {i > 0 && ' · '}
                <Name team={a.team} tracked={tracked} /> {fmtPct(a.p)}
              </span>
            ))
            : '—'}
        </div>
      )}

      {tie.games.length > 0 && (
        <div className="mt-1 grid gap-0.5 text-[10.5px]" style={{ color: 'var(--th-faint)' }}>
          {tie.games.map((g) => (
            <div key={`${g.date}-${g.home}`} className="tabular-nums">
              {shortDate(g.date)} · {shortName(g.home)} {g.home_score}–{g.away_score}{' '}
              {shortName(g.away)}{g.shootout ? ' (pens)' : ''}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function Column({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="grid content-start gap-2">
      <div className="text-[10px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>
        {title}
      </div>
      {children}
    </div>
  );
}

export default function MlsPlayoffs({
  playoffs, tracked,
}: {
  playoffs: SoccerMlsPlayoffs;
  tracked: Set<string>;
}) {
  if (!playoffs.conferences || !playoffs.cup) return null;
  return (
    <div>
      {(['East', 'West'] as const).map((conf) => {
        const ties = playoffs.conferences![conf].ties;
        return (
          <section key={conf} className="mt-5">
            <h4 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
              {conf}ern Conference
            </h4>
            <div className="mt-2 grid items-start gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Column title="Wild Card · 8 hosts 9">
                <TieCard tie={ties[WILD_CARD]} tracked={tracked} />
              </Column>
              <Column title="Round One">
                {ROUND_ONE.map((i) => <TieCard key={i} tie={ties[i]} tracked={tracked} />)}
              </Column>
              <Column title="Conference Semifinals">
                {SEMIS.map((i) => <TieCard key={i} tie={ties[i]} tracked={tracked} />)}
              </Column>
              <Column title="Conference Final">
                <TieCard tie={ties[CONF_FINAL]} tracked={tracked} />
              </Column>
            </div>
          </section>
        );
      })}

      <section className="mt-5 max-w-sm">
        <h4 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
          MLS Cup{playoffs.champion ? ` — ${playoffs.champion}` : ''}
        </h4>
        <div className="mt-2">
          <TieCard tie={playoffs.cup} tracked={tracked} />
        </div>
      </section>

      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        Results already played are kept as they went; the percentage beside a club is
        the share of simulations in which it wins that tie, from the matches still to
        come. In each Round One column the series run top to bottom as 1 v 8, 4 v 5,
        2 v 7 and 3 v 6 — the first two feed one semifinal, the last two the other —
        and the better seed is listed first and hosts. A tie whose sides are not both
        settled lists the clubs most likely to come out of it. “(pens)” marks a match
        that finished level: the results feed does not record shootouts, so the winner
        is read off who plays next, and until then that tie is left open at even odds.
      </p>
    </div>
  );
}
