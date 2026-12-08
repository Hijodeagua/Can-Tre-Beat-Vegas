'use client';

/**
 * The MLS Cup Playoffs bracket, drawn from the forecast's simulations.
 *
 * A bracket is a picture of *one* season and the forecast is 20,000 of
 * them, so this does not draw a prediction. It draws the bracket the
 * expected finishing positions imply, and puts against each slot how
 * often that club actually lands on that seed — so the shape is a real
 * bracket while the numbers keep it honest about being a distribution.
 *
 * Seeding by expected finish rather than by each slot's most likely
 * occupant is deliberate, and not a rounding choice. Slot modes are
 * marginals: taken independently they cheerfully put one club at the top
 * of two different slots and leave another out of the bracket entirely,
 * which is true of the marginals and nonsense as a bracket. Ordering by
 * expected finish gives every club exactly one slot, and the runners-up
 * line under each one says who else genuinely competes for it.
 *
 * Reading left to right is reading the format: seeds 8 and 9 meet in a
 * single Wild Card match, the survivor takes the 8 seed into a best-of-3
 * Round One against the 1 seed, and the three rounds after that are
 * single matches at the higher seed's ground. The top seed's reward is a
 * harder opponent than a bye, which is most of why the Shield favourite
 * is rarely the Cup favourite.
 */

import AdvanceTable from '@/app/components/AdvanceTable';
import Bracket, {
  BracketNote, type BracketGame, type BracketRound, type BracketRow,
} from '@/app/components/Bracket';
import MlsPlayoffs, { shortName } from '@/app/components/MlsPlayoffs';
import { fmtPct } from '@/app/lib/format';
import type {
  SoccerMlsBracket, SoccerMlsClub, SoccerMlsPlayoffs,
} from '@/app/lib/soccer';

/** The clubs of one conference in expected-finish order — the seeding the
 * bracket is drawn on. Index i is seed i+1. */
function seeding(clubs: SoccerMlsClub[], conference: 'East' | 'West') {
  return clubs
    .filter((c) => c.conference === conference)
    .sort((a, b) => a.exp_conf_seed - b.exp_conf_seed);
}

/** The rounds a club can reach, and the per-club field that holds how
 * often it does. `p_playoffs` is the entry condition rather than a round,
 * so the first column is qualification itself. */
const ROUNDS: { key: keyof SoccerMlsClub; label: string; short: string }[] = [
  { key: 'p_playoffs', label: 'Qualify', short: 'In' },
  { key: 'p_conf_semi', label: 'Conf Semifinal', short: 'SF' },
  { key: 'p_conf_final', label: 'Conf Final', short: 'CF' },
  { key: 'p_conf_title', label: 'MLS Cup', short: 'Cup' },
  { key: 'p_cup', label: 'Champion', short: 'Win' },
];

/** The seeds on each side of the bracket: the two Round One series whose
 * winners meet in that half's Conference Semifinal. */
const HALVES = [[1, 8, 9, 4, 5], [2, 7, 3, 6]];

function ConferenceBracket({
  bracket, conference, clubs,
}: {
  bracket: SoccerMlsBracket;
  conference: 'East' | 'West';
  clubs: SoccerMlsClub[];
}) {
  const side = bracket.conferences[conference];
  const order = seeding(clubs, conference);

  /** The club the expected finish puts on a seed, with how often it
   * really lands there and who else competes for the slot. */
  const seedRow = (slot: number, state?: 'maybe'): BracketRow => {
    const club = order[slot - 1];
    if (!club) return { key: `seed-${slot}`, seed: slot, name: '—', state };
    const held = club.seed_distribution[slot - 1] ?? 0;
    const rest = (side.seeds.find((sd) => sd.seed === slot)?.candidates ?? [])
      .filter((c) => c.team !== club.team)
      .slice(0, 2);
    return {
      key: `seed-${slot}`,
      seed: slot,
      name: shortName(club.team),
      star: club.tracked,
      sub: rest.length > 0
        ? `or ${rest.map((c) => `${shortName(c.team)} ${fmtPct(c.p)}`).join(' · ')}`
        : undefined,
      value: fmtPct(held),
      p: held,
      state,
    };
  };
  const series = (key: string, title: string, slots: number[], waiting: number[] = []): BracketGame => ({
    key,
    title,
    rows: [...slots.map((sd) => seedRow(sd)), ...waiting.map((sd) => seedRow(sd, 'maybe'))],
    splitAt: waiting.length > 0 ? slots.length : undefined,
    highlight: [...slots, ...waiting].some((sd) => order[sd - 1]?.tracked),
  });
  /** A later round: the clubs on these seeds, by how often they win it. */
  const later = (
    key: string, title: string, seeds: number[], odds: 'p_conf_final' | 'p_conf_title', max: number,
  ): BracketGame => {
    const sides = seeds
      .map((sd) => ({ seed: sd, club: order[sd - 1] }))
      .filter((x): x is { seed: number; club: SoccerMlsClub } => Boolean(x.club))
      .sort((x, y) => y.club[odds] - x.club[odds])
      .slice(0, max);
    return {
      key,
      title,
      rows: sides.map(({ seed, club }) => ({
        seed, name: shortName(club.team), star: club.tracked,
        value: fmtPct(club[odds]), p: club[odds], state: 'maybe' as const,
      })),
      highlight: sides.some(({ club }) => club.tracked),
    };
  };

  const rounds: BracketRound[] = [
    {
      key: 'wild-card',
      title: 'Wild Card',
      subtitle: 'one match · 8 hosts 9',
      narrow: true,
      games: [series('wc', '8 v 9', [8, 9]), null, null, null],
    },
    {
      key: 'round-one',
      title: 'Round One',
      subtitle: 'best of 3 · % = lands on that seed',
      games: [
        series('r1-1', '1 v 8/9', [1], [8, 9]),
        series('r1-4', '4 v 5', [4, 5]),
        series('r1-2', '2 v 7', [2, 7]),
        series('r1-3', '3 v 6', [3, 6]),
      ],
    },
    {
      key: 'semis',
      title: 'Conf Semifinals',
      subtitle: '% = wins it',
      games: HALVES.map((seeds, i) => later(`semi-${i}`, `Semifinal ${i + 1}`, seeds, 'p_conf_final', 4)),
    },
    {
      key: 'final',
      title: 'Conf Final',
      subtitle: '% = reaches MLS Cup',
      games: [later('final', `${conference}ern final`, [1, 2, 3, 4, 5, 6, 7, 8, 9], 'p_conf_title', 5)],
    },
  ];

  return (
    <section className="mt-5">
      <h4 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        {conference}ern Conference
      </h4>
      <p className="mb-2 mt-1 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        Most likely to reach MLS Cup: <b>{side.favorite}</b> {fmtPct(side.p_favorite)}
      </p>
      <Bracket rounds={rounds} label={`Projected MLS Cup Playoffs, ${conference}ern Conference`} />
    </section>
  );
}

export default function MlsBracket({
  bracket, clubs, playoffs,
}: {
  bracket: SoccerMlsBracket;
  clubs: SoccerMlsClub[];
  playoffs?: SoccerMlsPlayoffs;
}) {
  // Round-by-round survival, deepest run first — the same numbers as the
  // conference tables, read across the bracket instead of down a table.
  // A followed club is always in the table, even from outside the ten.
  const ranked = [...clubs].sort((a, b) => b.p_cup - a.p_cup);
  const byCup = ranked.filter((c, i) => i < 10 || c.tracked);
  const tracked = new Set(clubs.filter((c) => c.tracked).map((c) => c.team));
  // Once the table is final the seeds are settled, so the bracket to draw
  // is the real one with its results, not the distribution over seeds.
  const live = Boolean(playoffs?.conferences && playoffs.cup);
  return (
    <div>
      {live ? (
        <MlsPlayoffs playoffs={playoffs!} tracked={tracked} />
      ) : (
        <>
          <ConferenceBracket bracket={bracket} conference="East" clubs={clubs} />
          <ConferenceBracket bracket={bracket} conference="West" clubs={clubs} />
          <BracketNote>
            Slots are filled by expected finishing position. In the first two rounds the
            figure beside a club is how often it actually lands on that exact seed — rarely
            more than a third of the time, because a seed is a fine distinction — and the line
            underneath is who else competes for the slot. From the semifinals on it is how
            often the club wins that round, wherever it was seeded. The two semifinal winners
            meet in the Conference Final, at the higher seed&apos;s ground.
          </BracketNote>
        </>
      )}

      <section className="mt-6">
        <h4 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
          How far each club gets
        </h4>
        <div className="mt-2">
          <AdvanceTable
            lead={['Club']}
            rounds={ROUNDS.map((r) => ({ label: r.label, short: r.short }))}
            rows={byCup.map((c) => ({
              key: c.team,
              lead: [
                <span key="c" title={c.team}
                      className="inline-block max-w-[6.75rem] truncate align-bottom sm:max-w-none">
                  {c.tracked && <span style={{ color: 'var(--th-accent)' }}>★ </span>}
                  <b>{shortName(c.team)}</b>{' '}
                  <span style={{ color: 'var(--th-faint)' }}>
                    {c.conference === 'East' ? 'E' : 'W'}
                  </span>
                </span>,
              ],
              odds: ROUNDS.map((r) => c[r.key] as number),
            }))}
          />
        </div>
        <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
          Each column is the share of simulated seasons in which the club is still
          alive at that round{live ? ' — 100% for a round it has really reached, 0% once it is out' : ''}.
          The drop from Qualify to Champion is the format talking: four rounds, the
          first of them a best-of-3, and a drawn match in any of them settled by a
          shootout.
        </p>
      </section>

      {bracket.finals.length > 0 && (
        <section className="mt-6">
          <h4 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
            Most likely MLS Cup matchups
          </h4>
          <ul className="mt-2 grid gap-1 text-[12px]" style={{ color: 'var(--th-ink)' }}>
            {bracket.finals.map((f) => (
              <li key={`${f.east}-${f.west}`} className="flex gap-2">
                <span className="tabular-nums" style={{ color: 'var(--th-muted)' }}>
                  {fmtPct(f.p)}
                </span>
                <span>
                  {shortName(f.east)} <span style={{ color: 'var(--th-faint)' }}>v</span>{' '}
                  {shortName(f.west)}
                </span>
              </li>
            ))}
          </ul>
          {!live && (
            <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
              Even the likeliest single final is a long way under 10%: there are 81
              possible pairings and the bracket is short enough that most of them
              stay live.
            </p>
          )}
        </section>
      )}
    </div>
  );
}
