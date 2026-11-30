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

import SortableThemedTable from '@/app/components/SortableThemedTable';
import { fmtPct } from '@/app/lib/format';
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

function ClubLine({ club, pos, value, label }: {
  club: SoccerUclClub | undefined;
  pos: number;
  value: number | undefined;
  label: string;
}) {
  return (
    <div className="flex items-baseline gap-1.5 text-[12.5px]" style={{ color: 'var(--th-ink)' }}>
      <span className="w-5 text-[10px] tabular-nums" style={{ color: 'var(--th-faint)' }}>
        {pos}
      </span>
      <span className="font-semibold">{club ? club.team : '—'}</span>
      {club && (
        <span className="ml-auto text-[11.5px] tabular-nums" style={{ color: 'var(--th-muted)' }}>
          {fmtPct(value ?? 0)} {label}
        </span>
      )}
    </div>
  );
}

function Path({ path, byPos }: {
  path: SoccerUclForecast['bracket']['paths'][number];
  byPos: (SoccerUclClub | undefined)[];
}) {
  const at = (p: number) => byPos[p - 1];
  return (
    <div className="rounded border p-2"
         style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)' }}>
      <div className="mb-1 text-[10px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>
        Round of 16 · positions {path.top[0]} and {path.top[1]} wait here
      </div>
      <div className="grid gap-1">
        {path.top.map((p) => (
          <ClubLine key={p} pos={p} club={at(p)} value={at(p)?.p_qf} label="to reach QF" />
        ))}
      </div>
      <div className="mt-1.5 rounded border border-dashed p-1.5"
           style={{ borderColor: 'var(--th-border)' }}>
        <div className="mb-1 text-[10px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>
          Play-off · {path.seeded[0]}/{path.seeded[1]} v {path.unseeded[0]}/{path.unseeded[1]} · two legs
        </div>
        <div className="grid gap-1">
          {[...path.seeded, ...path.unseeded].map((p) => (
            <ClubLine key={p} pos={p} club={at(p)} value={at(p)?.p_r16} label="to reach R16" />
          ))}
        </div>
      </div>
    </div>
  );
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
        <div className="mt-3 grid items-start gap-3 sm:grid-cols-2">
          {[0, 1].map((group) => (
            <div key={group} className="rounded-lg border p-2"
                 style={{ borderColor: 'var(--th-border)' }}>
              <div className="mb-2 text-[10px] uppercase tracking-wide"
                   style={{ color: 'var(--th-faint)' }}>
                Quarterfinal group {group + 1} · winners of these two paths meet
              </div>
              <div className="grid gap-2">
                {forecast.bracket.paths.slice(2 * group, 2 * group + 2).map((path) => (
                  <Path key={path.top[0]} path={path} byPos={byPos} />
                ))}
              </div>
            </div>
          ))}
        </div>
        <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
          Each pair of positions is split across the two halves of the draw, so the clubs
          in 1st and 2nd can only meet in the final. Every tie is two legs on aggregate with
          no away-goals rule; the final is one match at a neutral ground. A tie still level
          goes to extra time and penalties, which the simulations treat as a coin flip.
        </p>

        <h4 className="pixel mb-2 mt-6 text-[11px]" style={{ color: 'var(--th-ink)' }}>
          How far each club gets
        </h4>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-[12.5px]">
            <thead>
              <tr style={{ color: 'var(--th-muted)' }}>
                {['Club', 'Round of 16', 'Quarterfinal', 'Semifinal', 'Final', 'Champion']
                  .map((h, i) => (
                    <th key={h}
                        className={`px-2 py-1 font-semibold ${i === 0 ? 'text-left' : 'text-right'}`}>
                      {h}
                    </th>
                  ))}
              </tr>
            </thead>
            <tbody>
              {byTitle.map((c) => (
                <tr key={c.team}
                    style={{ borderTop: '1px solid var(--th-border)', color: 'var(--th-ink)' }}>
                  <td className="px-2 py-1">
                    <b>{c.team}</b>{' '}
                    <span style={{ color: 'var(--th-faint)' }}>{c.country}</span>
                  </td>
                  {[c.p_r16, c.p_qf, c.p_sf, c.p_final].map((p, i) => (
                    <td key={i} className="px-2 py-1 text-right tabular-nums">{fmtPct(p)}</td>
                  ))}
                  <td className="px-2 py-1 text-right font-semibold tabular-nums">
                    {fmtPct(c.p_title)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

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
