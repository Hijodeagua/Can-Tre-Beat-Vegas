'use client';

/**
 * The 12-team College Football Playoff under two different fields.
 *
 * The model does not pick the field — that is a committee's decision and
 * inventing one would put a made-up number beside the honest ones. So
 * the field comes from a stated source and the model does the part it
 * can: given these twelve, how far does each get. The toggle switches
 * the source:
 *
 * - **Official bracket** — the twelve the selection committee announced,
 *   seeded as it seeded them. Before the announcement this is the field
 *   its latest ranking implies, and is labelled as that.
 * - **My Elo** — the top twelve by this site's ratings, with the four
 *   power-conference champions and the best team from outside those
 *   conferences guaranteed a place. Seeded by Elo.
 *
 * Either one is drawn as the bracket it is: four on-campus first-round
 * games feeding the four quarterfinals where the top seeds wait, then
 * the semifinals and the final. A game that has been played shows its
 * score; one that has not shows each side's chance of winning it.
 */
import { useState } from 'react';
import AdvanceTable from '@/app/components/AdvanceTable';
import Bracket, {
  BracketNote, rowsFromOdds, type BracketGame, type BracketRound, type BracketRow,
} from '@/app/components/Bracket';
import { fmtPct } from '@/app/lib/format';
import type {
  CfbPlayoff, CfbPlayoffBracket, CfbPlayoffEntry, CfbPlayoffFixture, CfbPlayoffResult,
} from '@/app/lib/cfb';

type Kind = 'committee' | 'elo';
type Odds = 'p_quarterfinal' | 'p_semifinal' | 'p_final' | 'p_title';

const BID_LABEL: Record<CfbPlayoffEntry['bid'], string> = {
  auto: 'Champion',
  at_large: 'At-large',
  power_champion: 'Power champion',
  top_non_power: 'Top non-power',
};

function record(e: CfbPlayoffEntry): string {
  return e.wins == null || e.losses == null ? '' : `${e.wins}-${e.losses}`;
}

/** "2026-12-18" -> "Dec 18". */
function day(iso: string | undefined): string {
  if (!iso) return '';
  const d = new Date(`${iso}T00:00:00Z`);
  return Number.isNaN(d.getTime())
    ? ''
    : d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
}

/** The span a round is played over: "Dec 18–19", "Dec 30 – Jan 1". */
function span(fixtures: (CfbPlayoffFixture | undefined)[]): string {
  const dates = fixtures.map((f) => f?.date).filter(Boolean).sort() as string[];
  if (dates.length === 0) return '';
  const first = dates[0];
  const last = dates[dates.length - 1];
  if (first === last) return day(first);
  return first.slice(0, 7) === last.slice(0, 7)
    ? `${day(first)}–${Number(last.slice(8))}`
    : `${day(first)} – ${day(last)}`;
}

const join = (...parts: (string | undefined)[]) => parts.filter(Boolean).join(' · ');

/** One game of the bracket: the sides that can be in it, by their chance
 * of being there (`reach`) and of winning it (`win`), or the score once
 * it has been played. */
function game(
  key: string, title: string, sides: CfbPlayoffEntry[], reach: Odds | null, win: Odds,
  result: CfbPlayoffResult | null | undefined, bye?: CfbPlayoffEntry,
): BracketGame {
  if (result) {
    const rows: BracketRow[] = sides
      .filter((s) => s.team === result.winner || s.team === result.loser)
      .sort((a, b) => a.seed - b.seed)
      .map((s) => {
        const won = s.team === result.winner;
        return {
          seed: s.seed, name: s.team, meta: record(s),
          value: String(won ? result.winner_points : result.loser_points),
          state: won ? 'win' : 'out',
        };
      });
    return { key, title, status: 'Final', rows };
  }
  const rows = rowsFromOdds(sides, {
    reach: (s) => (reach ? s[reach] : 1),
    win: (s) => s[win],
    row: (s, settled) => ({
      seed: s.seed,
      name: s.team,
      meta: settled ? join(record(s), s === bye ? 'bye' : undefined) : undefined,
    }),
  });
  const settled = rows.filter((r) => r.state !== 'maybe').length;
  return {
    key, title, rows,
    splitAt: settled > 0 && settled < rows.length ? settled : undefined,
  };
}

function rounds(bracket: CfbPlayoffBracket, playoff: CfbPlayoff): BracketRound[] {
  const official = bracket.kind === 'committee' && Boolean(playoff.committee_ranking?.official);
  const schedule = official ? playoff.schedule ?? null : null;
  const bySeed = new Map(bracket.field.map((f) => [f.seed, f]));
  const pods = bracket.first_round.map((g) => ({
    g,
    bye: bySeed.get(g.winner_meets_seed)!,
    host: bySeed.get(g.high_seed)!,
    visitor: bySeed.get(g.low_seed)!,
  }));
  const fixture = {
    first: (seed: number) => schedule?.first_round?.find((f) => f.host_seed === seed),
    quarter: (seed: number) => schedule?.quarterfinals?.find((f) => f.bye_seed === seed),
    semi: (half: number) => schedule?.semifinals?.[half],
  };
  const sidesOf = (i: number) => [pods[i].bye, pods[i].host, pods[i].visitor];

  return [
    {
      key: 'first',
      title: 'First round',
      subtitle: join(span(pods.map((p) => fixture.first(p.g.high_seed))), 'on campus'),
      games: pods.map((p) => {
        const f = fixture.first(p.g.high_seed);
        return game(
          `first-${p.g.high_seed}`,
          f ? join(day(f.date), f.site) : `At ${p.host.team}`,
          [p.host, p.visitor], null, 'p_quarterfinal', p.g.result,
        );
      }),
    },
    {
      key: 'quarter',
      title: 'Quarterfinals',
      subtitle: join(span(pods.map((p) => fixture.quarter(p.g.winner_meets_seed))),
                     schedule ? undefined : 'top four seeds wait', 'neutral site'),
      games: pods.map((p, i) => {
        const f = fixture.quarter(p.g.winner_meets_seed);
        return game(
          `quarter-${p.g.winner_meets_seed}`,
          f ? join(f.name, day(f.date)) : 'Quarterfinal',
          sidesOf(i), 'p_quarterfinal', 'p_semifinal',
          bracket.games?.quarterfinals[i], p.bye,
        );
      }),
    },
    {
      key: 'semi',
      title: 'Semifinals',
      subtitle: join(span([fixture.semi(0), fixture.semi(1)]), 'neutral site'),
      games: [0, 1].map((half) => {
        const f = fixture.semi(half);
        return game(
          `semi-${half}`,
          f ? join(f.name, day(f.date)) : 'Semifinal',
          [...sidesOf(2 * half), ...sidesOf(2 * half + 1)], 'p_semifinal', 'p_final',
          bracket.games?.semifinals[half],
        );
      }),
    },
    {
      key: 'final',
      title: 'Championship',
      subtitle: join(day(schedule?.final?.date), schedule?.final?.site) || 'neutral site',
      games: [game(
        'final', schedule?.final?.name ?? 'National championship',
        bracket.field, 'p_final', 'p_title', bracket.games?.final,
      )],
    },
  ];
}

export default function PlayoffTab({ playoff }: { playoff: CfbPlayoff }) {
  const kinds = (['committee', 'elo'] as const).filter((k) => playoff.brackets[k]);
  const [kind, setKind] = useState<Kind>(kinds[0]);
  const bracket = playoff.brackets[kind]!;
  const ranking = playoff.committee_ranking;
  const official = Boolean(ranking?.official);
  const label: Record<Kind, string> = {
    committee: official ? 'Official bracket' : 'Committee ranking',
    elo: 'My Elo top 12',
  };
  const projected = bracket.field.filter((f) => f.champion_of && (f.p_champion ?? 0) < 1);
  const byTitle = [...bracket.field].sort((a, b) => b.p_title - a.p_title);
  const champion = bracket.games?.final?.winner;
  // First-round games still to play where the model likes the visitor.
  const upsets = bracket.first_round.filter((g) => !g.result && g.p_high < 0.5);

  return (
    <div>
      <div className="mt-4 flex flex-wrap gap-2" role="group" aria-label="Playoff field">
        {kinds.map((k) => {
          const active = k === kind;
          return (
            <button
              key={k}
              onClick={() => setKind(k)}
              aria-pressed={active}
              className={`rounded-full border px-3 py-1 text-[13px] ${active ? 'font-semibold' : ''}`}
              style={active
                ? { background: 'var(--sport-accent)', color: 'var(--sport-accent-ink)', borderColor: 'var(--sport-accent)' }
                : { color: 'var(--th-muted)', borderColor: 'var(--th-border)' }}
            >
              {label[k]}
            </button>
          );
        })}
      </div>

      <p className="mt-3 text-[13px]" style={{ color: 'var(--th-muted)' }}>
        {kind === 'committee' && official && (
          <>
            The official 12-team bracket, seeded as the selection committee announced it
            {ranking?.release ? ` on ${day(ranking.release)}` : ''}. The model has no say in
            the field; it prices the games.
          </>
        )}
        {kind === 'committee' && !official && (
          <>
            The field the selection committee&apos;s ranking implies
            {ranking?.release ? ` (${ranking.label ?? 'latest ranking'}, ${ranking.release})` : ''}:
            the five highest-ranked conference champions, then the highest-ranked teams
            left, seeded in ranking order.
          </>
        )}
        {kind === 'elo' && (
          <>
            The field this site&apos;s ratings would pick, ignoring the committee: the top
            twelve by Elo, with the four power-conference champions and the highest-rated
            team from outside those conferences guaranteed a place. Seeded by Elo.
          </>
        )}{' '}
        {champion ? (
          <>Champion: <b style={{ color: 'var(--th-ink)' }}>{champion}</b>.</>
        ) : (
          <>
            Title favourite: <b style={{ color: 'var(--th-ink)' }}>{bracket.favourite.team}</b>{' '}
            {fmtPct(bracket.favourite.p_title)}.
          </>
        )}
        {upsets.length > 0 && (
          <>
            {' '}First-round upset{upsets.length > 1 ? 's' : ''} the model leans to:{' '}
            {upsets.map((g, i) => (
              <span key={g.low}>
                {i > 0 && ', '}
                <b style={{ color: 'var(--th-ink)' }}>{g.low}</b> at {g.high} ({fmtPct(1 - g.p_high)})
              </span>
            ))}.
          </>
        )}
      </p>

      <div className="mt-3">
        <Bracket
          rounds={rounds(bracket, playoff)}
          label={`College Football Playoff bracket, ${label[kind]}`}
        />
      </div>
      <BracketNote>
        The figure beside a team is its chance of winning that game, so of being in the next
        column; the bar behind it is the same number. Shaded rows are teams that have to win
        their way into the game first. Seeds 1–4 have a bye, 5–8 host 9–12 on campus and
        every later round is at a neutral site.
      </BracketNote>

      <h3 className="pixel mb-2 mt-7 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        How far each side gets
      </h3>
      <AdvanceTable
        lead={[
          { label: 'Seed', short: '#' }, 'Team',
          { label: 'In as', wide: true }, { label: 'Elo rank', wide: true },
        ]}
        rounds={[
          { label: 'Quarterfinal', short: 'QF' }, { label: 'Semifinal', short: 'SF' },
          'Final', { label: 'Champion', short: 'Title' },
        ]}
        rows={byTitle.map((f) => ({
          key: f.team,
          lead: [
            <span key="s" className="tabular-nums">{f.seed}</span>,
            <span key="t">
              <b>{f.team}</b>{' '}
              <span className="hidden sm:inline" style={{ color: 'var(--th-faint)' }}>
                {[f.conference, record(f)].filter(Boolean).join(' · ')}
              </span>
            </span>,
            <span key="b" style={{ color: 'var(--th-muted)' }}>
              {BID_LABEL[f.bid]}
              {f.champion_of && (f.p_champion ?? 0) < 1 ? '*' : ''}
              {f.committee_rank ? ` · CFP ${f.committee_rank}` : ''}
            </span>,
            <span key="e" className="tabular-nums">{f.elo_rank ?? '—'}</span>,
          ],
          odds: [f.p_quarterfinal, f.p_semifinal, f.p_final, f.p_title],
        }))}
        note={
          <>
            Each column is the chance of reaching that round; the darker the cell, the
            likelier.
            {bracket.first_out.length > 0 && (
              <>
                {' '}First out: {bracket.first_out
                  .map((t) => `${t.team} (Elo #${t.elo_rank ?? '—'})`).join(', ')}.
              </>
            )}
          </>
        }
      />

      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        {projected.length > 0 && (
          <>
            * Conference champion is a projection until the title game is played:{' '}
            {projected.map((f) => `${f.team} ${fmtPct(f.p_champion ?? 0)} to win the ${f.champion_of}`).join(', ')}.
            A different champion changes the field.{' '}
          </>
        )}
        With the field fixed each game is a single Elo win probability, so these odds are
        computed exactly from today&apos;s ratings rather than simulated, and a game already
        played counts as what happened.
        {kind === 'committee' && official && (
          <>
            {' '}The bracket and its dates are entered by hand from the committee&apos;s
            announcement
            {ranking?.source ? (
              <> (<a href={ranking.source} className="underline" target="_blank" rel="noreferrer">
                {ranking.label ?? 'final ranking'}
              </a>)</>
            ) : null}.
          </>
        )}
        {kind === 'committee' && !official && ranking?.release
          ? ' The committee ranking is entered by hand and updates when a new one is released.'
          : ''}
      </p>
    </div>
  );
}
