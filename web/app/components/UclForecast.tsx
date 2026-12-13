'use client';

/**
 * The Champions League forecast: where the 36-club league phase ends up,
 * and the knockout bracket that finish implies.
 *
 * The bracket here is a projection, not a draw. Positions 1–8 skip a
 * round, 9–24 play off, and the route from there is fixed by league
 * position in pairs — so the page fills each position with the club the
 * simulations expect to finish there and shows the path those positions
 * lead down. Which of a pair lands on which side is decided by a draw
 * that has not happened, and the simulations make it at random.
 *
 * Fifteen of the clubs play in leagues this site does not follow; their
 * ratings come from their European results alone and are marked, and a
 * club with no European history at all sits on a fitted starting value.
 */

import AdvanceTable from '@/app/components/AdvanceTable';
import Bracket, {
  BracketNote, type BracketGame, type BracketRound, type BracketRow,
} from '@/app/components/Bracket';
import SortableThemedTable from '@/app/components/SortableThemedTable';
import { fmtPct, simNote } from '@/app/lib/format';
import type { SoccerUclClub, SoccerUclForecast } from '@/app/lib/soccer';

const COLUMNS = [
  { header: 'Pos', numeric: true },
  { header: 'Team', strong: true },
  { header: 'Pts', numeric: true },
  { header: 'xPts', numeric: true },
  { header: 'Top 8', numeric: true },
  { header: 'Play-off', numeric: true },
  { header: 'R16', numeric: true },
  { header: 'QF', numeric: true },
  { header: 'SF', numeric: true },
  { header: 'Final', numeric: true },
  { header: 'Title', strong: true, numeric: true },
];

/** How a club's rating was arrived at, as a mark beside its name. */
function ratingMark(c: SoccerUclClub): string {
  if (c.league) return '';
  return c.rated ? ' †' : ' ‡';
}

type UclPath = SoccerUclForecast['bracket']['paths'][number];
type UclOdds = 'p_r16' | 'p_qf' | 'p_sf' | 'p_final' | 'p_title';

/**
 * The knockout rounds as one side of the draw.
 *
 * Each pair of league positions is split across the two halves of the
 * draw, so the real bracket is this shape twice over, and which half a
 * club lands in is not known until it is drawn. Rather than invent that
 * draw, every box here stands for the same tie in both halves: a
 * play-off box is the two ties between its four positions, and a
 * round-of-16 box holds the two clubs that each wait for one of the
 * winners. From the quarterfinals on a box lists the clubs most likely
 * to win it, and the last column is the final the two halves meet in.
 */
function uclRounds(paths: UclPath[], byPos: (SoccerUclClub | undefined)[]): BracketRound[] {
  const at = (pos: number) => byPos[pos - 1];
  const row = (pos: number, odds: UclOdds, state?: 'maybe'): BracketRow => {
    const club = at(pos);
    if (!club) return { key: `pos-${pos}`, seed: pos, name: '—', state };
    return {
      key: `pos-${pos}`, seed: pos, name: club.team,
      value: fmtPct(club[odds]), p: club[odds], state,
    };
  };
  const positions = (path: UclPath) => [...path.top, ...path.seeded, ...path.unseeded];
  /** A later round: the clubs on these positions, by how often they win it. */
  const later = (key: string, title: string, pos: number[], odds: UclOdds, max: number): BracketGame => {
    const sides = pos
      .filter((n) => at(n))
      .sort((x, y) => at(y)![odds] - at(x)![odds]);
    const shown = sides.slice(0, max);
    const rest = sides.slice(max);
    const rows = shown.map((n) => row(n, odds, 'maybe'));
    if (rest.length > 0) {
      const p = rest.reduce((sum, n) => sum + at(n)![odds], 0);
      rows.push({ key: 'others', name: `${rest.length} others`, value: fmtPct(p), state: 'maybe' });
    }
    return { key, title, rows };
  };
  const groups = [0, 1].map((g) => paths.slice(2 * g, 2 * g + 2));

  return [
    {
      key: 'playoff',
      title: 'Play-offs',
      subtitle: '% = reaches the round of 16',
      games: paths.map((path) => ({
        key: `po-${path.top[0]}`,
        title: `${path.seeded.join('/')} v ${path.unseeded.join('/')}`,
        rows: [...path.seeded, ...path.unseeded].map((n) => row(n, 'p_r16')),
        splitAt: path.seeded.length,
      })),
    },
    {
      key: 'r16',
      title: 'Round of 16',
      subtitle: '% = reaches the quarterfinal',
      games: paths.map((path) => ({
        key: `r16-${path.top[0]}`,
        title: `${path.top.join(' and ')} wait for a play-off winner`,
        rows: path.top.map((n) => row(n, 'p_qf')),
      })),
    },
    {
      key: 'qf',
      title: 'Quarterfinals',
      subtitle: '% = reaches the semifinal',
      games: groups.map((group, g) => later(
        `qf-${g}`, `Quarterfinal ${g + 1}`, group.flatMap(positions), 'p_sf', 5,
      )),
    },
    {
      key: 'sf',
      title: 'Semifinals',
      subtitle: '% = reaches the final',
      games: [later('sf', 'Semifinal', paths.flatMap(positions), 'p_final', 6)],
    },
    {
      key: 'final',
      title: 'Final',
      subtitle: 'one match · % = wins it',
      games: [later('final', 'The two halves meet', paths.flatMap(positions), 'p_title', 6)],
    },
  ];
}

export default function UclForecast({ forecast }: { forecast: SoccerUclForecast }) {
  const clubs = forecast.clubs ?? [];
  // The projected table: every club in expected-finish order, one
  // position each.
  const byPos = [...clubs].sort((a, b) => a.exp_position - b.exp_position);
  const byTitle = [...clubs].sort((a, b) => b.p_title - a.p_title).slice(0, 12);
  const unrated = forecast.ratings.unrated ?? [];
  const leaguePhaseOver = forecast.remaining_matches === 0;

  return (
    <div>
      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        {forecast.season} · league phase: {forecast.matches_played} matches played,{' '}
        {forecast.remaining_matches} to go
        {forecast.results_through ? ` · results through ${forecast.results_through}` : ''} ·{' '}
        {forecast.sims.toLocaleString()} simulations of the rest of the league phase and the
        whole knockout bracket, rerun every day.
      </p>

      <div className="mt-2">
        <SortableThemedTable
          columns={COLUMNS}
          rows={byPos.map((c) => ({
            key: c.team,
            cells: [
              c.position,
              `${c.team}${ratingMark(c)}`,
              c.points,
              c.exp_points.toFixed(1),
              fmtPct(c.p_top8),
              fmtPct(c.p_playoff),
              fmtPct(c.p_r16),
              fmtPct(c.p_qf),
              fmtPct(c.p_sf),
              fmtPct(c.p_final),
              fmtPct(c.p_title),
            ],
            values: [
              c.position, c.team, c.points, c.exp_points, c.p_top8, c.p_playoff,
              c.p_r16, c.p_qf, c.p_sf, c.p_final, c.p_title,
            ],
          }))}
        />
      </div>
      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        Pos is the current league position; rows are in projected finishing order. Top 8 =
        straight to the round of 16; Play-off = finishing 9th–24th and playing two legs for
        a round-of-16 place; R16, QF, SF and Final are the share of simulations in which
        the club reaches that round. Click any header to re-sort.
      </p>
      <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        {simNote(forecast.sims, 'competition')}
      </p>
      <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        Clubs from the five leagues this site follows carry their league rating into
        Europe. † marks a club from outside them, rated from its European results since
        2014–15 alone — fewer matches, so a less certain number.
        {unrated.length > 0 && (
          <> ‡ marks a club with no European history on file ({unrated.join(', ')}): it
          starts on the fitted average for such clubs, which is closer to &ldquo;unknown&rdquo;
          than to a rating.</>
        )}
      </p>

      <section id="ucl-bracket" className="mt-8 scroll-mt-4">
        <h3 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
          Champions League bracket — {leaguePhaseOver ? 'from the final table' : 'as projected'}
        </h3>
        <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
          {leaguePhaseOver
            ? 'The league phase is complete, so each position is the club that finished there.'
            : 'The knockout rounds are not drawn yet, so each position is filled by the club the simulations expect to finish there.'}{' '}
          The route is fixed by position: 9th–24th play off, the winner meets one of the two
          clubs waiting above it, and the two quarterfinal groups below only meet in the
          semifinals.
        </p>
        <div className="mt-3">
          <Bracket
            rounds={uclRounds(forecast.bracket.paths, byPos)}
            label="Champions League knockout bracket"
            minColumn={200}
            gap={22}
          />
        </div>
        <BracketNote>
          The number left of a club is its {leaguePhaseOver ? '' : 'projected '}league
          position. Each pair of positions is split across the two halves of the draw, so
          every box here is played once in each half and the clubs in 1st and 2nd can only
          meet in the final; from the quarterfinals on a box lists the clubs most likely to
          win it. Every tie is two legs on aggregate with no away-goals rule; the final is
          one match at a neutral ground. A tie still level goes to extra time and
          penalties, which the simulations treat as a coin flip.
        </BracketNote>

        <h4 className="pixel mb-2 mt-6 text-[11px]" style={{ color: 'var(--th-ink)' }}>
          How far each club gets
        </h4>
        <AdvanceTable
          lead={['Club']}
          rounds={[
            { label: 'Round of 16', short: 'R16' }, { label: 'Quarterfinal', short: 'QF' },
            { label: 'Semifinal', short: 'SF' }, { label: 'Final', short: 'F' },
            { label: 'Champion', short: 'Win' },
          ]}
          rows={byTitle.map((c) => ({
            key: c.team,
            lead: [
              <span key="c" title={c.team}
                    className="inline-block max-w-[6.75rem] truncate align-bottom sm:max-w-none">
                <b>{c.team}</b>{' '}
                <span className="hidden sm:inline" style={{ color: 'var(--th-faint)' }}>{c.country}</span>
              </span>,
            ],
            odds: [c.p_r16, c.p_qf, c.p_sf, c.p_final, c.p_title],
          }))}
        />

        {forecast.bracket.finals.length > 0 && (
          <>
            <h4 className="pixel mb-2 mt-6 text-[11px]" style={{ color: 'var(--th-ink)' }}>
              Most likely finals
            </h4>
            <ul className="grid gap-1 text-[12.5px]" style={{ color: 'var(--th-ink)' }}>
              {forecast.bracket.finals.map((f) => (
                <li key={f.teams.join('-')} className="flex gap-2">
                  <span className="tabular-nums" style={{ color: 'var(--th-muted)' }}>
                    {fmtPct(f.p)}
                  </span>
                  <span>
                    {f.teams[0]} <span style={{ color: 'var(--th-faint)' }}>v</span> {f.teams[1]}
                  </span>
                </li>
              ))}
            </ul>
          </>
        )}
        <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
          Fixtures and results are read from the competition&apos;s Wikipedia league-phase
          article. It covers the league phase only, so once the knockout rounds begin this
          page will keep simulating ties that have been played until that is extended.
        </p>
      </section>
    </div>
  );
}
