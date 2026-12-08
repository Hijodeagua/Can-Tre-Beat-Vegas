'use client';

/**
 * The MLS Cup Playoffs as they actually stand.
 *
 * `MlsBracket` draws the bracket the *table* implies, which is the right
 * picture while the regular season is running and a column of 100%s once
 * it is over. From then on the forecast is conditioned on the real
 * bracket — results already in are kept, only the matches still to come
 * are simulated — and this draws that as the tree it is: each conference
 * from its Wild Card match through to its final, then MLS Cup between
 * the two. A tie that has been played shows its score, one still to play
 * the share of simulations each side goes through in, and one whose
 * sides are not settled the clubs most likely to come out of it.
 *
 * One thing the page cannot always say is who won a shootout. The
 * results feed records the score and nothing about penalties, so a level
 * match is resolved by which side plays next; until that match exists
 * the tie is shown open, at the coin flip a shootout is.
 */

import Bracket, {
  BracketCard, BracketNote, type BracketGame, type BracketRound, type BracketRow,
} from '@/app/components/Bracket';
import { fmtPct } from '@/app/lib/format';
import type { SoccerMlsPlayoffs, SoccerMlsTie } from '@/app/lib/soccer';

/** Tie indices within a conference, as the forecast exports them. */
const WILD_CARD = 0;
const ROUND_ONE = [1, 2, 3, 4];
const SEMIS = [5, 6];
const CONF_FINAL = 7;
/** The seeds each Round One series is drawn from, in bracket order. */
const ROUND_ONE_SEEDS = ['1 v 8/9', '4 v 5', '2 v 7', '3 v 6'];

export function shortName(team: string): string {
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
  if (tie.games.length === 0) return tie.teams.length === 2 ? 'To play' : '';
  if (tie.format === 'best_of_3' && tie.series) return `Series ${tie.series[0]}–${tie.series[1]}`;
  return 'Shootout pending';
}

/** What a side has to show for a finished tie: series wins in a
 * best-of-3, goals in a single match. */
function tally(tie: SoccerMlsTie, team: string, index: number): string | undefined {
  if (tie.format === 'best_of_3') return tie.series ? String(tie.series[index]) : undefined;
  const g = tie.games[tie.games.length - 1];
  if (!g) return undefined;
  return String(g.home === team ? g.home_score : g.away_score);
}

function tieGame(
  tie: SoccerMlsTie, title: string, tracked: Set<string>, seedOf: (team: string) => number | null,
): BracketGame {
  const p = new Map(tie.advance.map((a) => [a.team, a.p]));
  const known = new Set(tie.teams.map((t) => t.team));
  const rows: BracketRow[] = tie.teams.map((t, i) => {
    const base = { seed: t.seed, name: shortName(t.team), star: tracked.has(t.team) };
    if (tie.winner) {
      return {
        ...base, value: tally(tie, t.team, i),
        state: tie.winner === t.team ? 'win' as const : 'out' as const,
      };
    }
    // Both sides known and the tie open; with one side known the other
    // rows are still possibilities.
    const chance = p.get(t.team) ?? 0;
    return { ...base, value: fmtPct(chance), p: chance };
  });
  // Sides still to be settled: whoever the simulations send here.
  if (tie.teams.length < 2) {
    for (const a of tie.advance) {
      if (known.has(a.team)) continue;
      rows.push({
        seed: seedOf(a.team), name: shortName(a.team), star: tracked.has(a.team),
        value: fmtPct(a.p), p: a.p, state: 'maybe',
      });
    }
  }
  return {
    key: `${tie.round}-${tie.slot}`,
    title,
    status: tieStatus(tie),
    rows,
    lines: tie.games.map((g) => (
      `${shortDate(g.date)} · ${shortName(g.home)} ${g.home_score}–${g.away_score} `
      + `${shortName(g.away)}${g.shootout ? ' (pens)' : ''}`
    )),
    highlight: tie.teams.some((t) => tracked.has(t.team)),
  };
}

export default function MlsPlayoffs({
  playoffs, tracked,
}: {
  playoffs: SoccerMlsPlayoffs;
  tracked: Set<string>;
}) {
  if (!playoffs.conferences || !playoffs.cup) return null;
  const seedIn = (conf: 'East' | 'West') => (team: string) => {
    const i = playoffs.conferences![conf].seeds.indexOf(team);
    return i < 0 ? null : i + 1;
  };
  const anySeed = (team: string) => seedIn('East')(team) ?? seedIn('West')(team);

  return (
    <div>
      {(['East', 'West'] as const).map((conf) => {
        const ties = playoffs.conferences![conf].ties;
        const seedOf = seedIn(conf);
        const rounds: BracketRound[] = [
          {
            key: 'wild-card',
            title: 'Wild Card',
            subtitle: 'one match · 8 hosts 9',
            narrow: true,
            games: [tieGame(ties[WILD_CARD], '8 v 9', tracked, seedOf), null, null, null],
          },
          {
            key: 'round-one',
            title: 'Round One',
            subtitle: 'best of 3',
            games: ROUND_ONE.map((i, n) => tieGame(ties[i], ROUND_ONE_SEEDS[n], tracked, seedOf)),
          },
          {
            key: 'semis',
            title: 'Conf Semifinals',
            subtitle: 'one match · higher seed hosts',
            games: SEMIS.map((i, n) => tieGame(ties[i], `Semifinal ${n + 1}`, tracked, seedOf)),
          },
          {
            key: 'final',
            title: 'Conf Final',
            subtitle: 'winner plays MLS Cup',
            games: [tieGame(ties[CONF_FINAL], `${conf}ern final`, tracked, seedOf)],
          },
        ];
        return (
          <section key={conf} className="mt-5">
            <h4 className="pixel m-0 mb-2 text-[11px]" style={{ color: 'var(--th-ink)' }}>
              {conf}ern Conference
            </h4>
            <Bracket rounds={rounds} label={`MLS Cup Playoffs, ${conf}ern Conference`} />
          </section>
        );
      })}

      <section className="mt-5">
        <h4 className="pixel m-0 mb-2 text-[11px]" style={{ color: 'var(--th-ink)' }}>
          MLS Cup{playoffs.champion ? ` — ${playoffs.champion}` : ''}
        </h4>
        <div className="max-w-sm">
          <BracketCard
            game={tieGame(playoffs.cup, 'East winner v West winner · higher seed hosts', tracked, anySeed)}
          />
        </div>
      </section>

      <BracketNote>
        A played tie shows its result — series wins in the best-of-3 Round One, goals in a
        single match — with the games underneath. An open one shows the share of
        simulations each club wins it in, and a tie whose sides are not both settled lists
        the clubs most likely to come out of it on a shaded ground. The better seed is
        listed first and hosts. “(pens)” marks a match that finished level: the results
        feed does not record shootouts, so the winner is read off who plays next, and until
        then that tie is left open at even odds.
      </BracketNote>
    </div>
  );
}
