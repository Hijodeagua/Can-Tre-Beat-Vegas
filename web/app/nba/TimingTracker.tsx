'use client';

/**
 * The injury-timing tracker on the NBA Grades tab.
 *
 * Round 6 of the model work measured, on official reports after the
 * fact, what it costs to predict from an early injury report and whether
 * the star play model can stand in for a late one. This is the live
 * version of that question: every run's pick for every game is kept, and
 * once the game is played each kind of pick is graded on it side by
 * side. None of it changes the pick on the board.
 */
import ThemedTable from '@/app/components/ThemedTable';
import { DASH, fmtNum, fmtPctPrecise, missing } from '@/app/lib/format';
import type { NbaTracker, NbaTrackerShare } from '@/app/lib/nba';

const ARM_COLUMNS = [
  { header: 'Pick', strong: true },
  { header: 'Games' },
  { header: 'Log-loss' },
  { header: 'Accuracy' },
  { header: 'Minus the last pick before tip' },
];

const FEED_COLUMNS = [
  { header: 'Injury list', strong: true },
  { header: 'Team games' },
  { header: 'Out who played' },
  { header: 'Top 8 unwarned, sat' },
  { header: 'Top 3 unwarned, sat' },
  { header: 'Agrees with official' },
];

function share(x: NbaTrackerShare | undefined): string {
  if (!x || missing(x.share)) return DASH;
  return `${((x.share as number) * 100).toFixed(1)}% of ${x.n.toLocaleString()}`;
}

function pct(x: number | null | undefined, digits = 1): string {
  return missing(x) ? DASH : `${((x as number) * 100).toFixed(digits)}%`;
}

export default function TimingTracker({ tracker }: { tracker: NbaTracker | null | undefined }) {
  if (!tracker) return null;
  const games = tracker.games;
  const arms = games?.arms ?? [];
  const feed = tracker.feed ?? [];
  const backtest = tracker.official_report_backtest ?? [];
  const stars = tracker.stars;
  const runs = tracker.runs;
  const came = Object.entries(games?.last_pick_came_from ?? {})
    .map(([k, v]) => `${k} runs ${v}`).join(', ');

  return (
    <section className="mt-8">
      <h3 className="pixel m-3 ml-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        Injury timing: early picks, late picks and the sub-model
      </h3>
      {!games?.graded ? (
        <p className="text-[13px]" style={{ color: 'var(--th-muted)' }}>
          Starts with the first game a tracked run predicted. Every run&apos;s pick for every
          game is kept; once the game is played each kind of pick is graded on it.
        </p>
      ) : (
        <ThemedTable
          columns={ARM_COLUMNS}
          rows={arms.map((a) => ({
            key: a.arm,
            cells: [
              a.label,
              a.games.toLocaleString(),
              a.games ? fmtNum(a.log_loss, 4) : DASH,
              a.games ? fmtPctPrecise(a.accuracy) : DASH,
              a.vs_last
                ? `${a.vs_last.mean >= 0 ? '+' : ''}${a.vs_last.mean.toFixed(4)}`
                  + (missing(a.vs_last.se) ? '' : ` ± ${(a.vs_last.se as number).toFixed(4)}`)
                : DASH,
            ],
          }))}
          note={
            <>
              {games.graded.toLocaleString()} games graded
              {games.first_date ? ` since ${games.first_date}` : ''}. Each kind of pick is scored
              on the games it has a number for; the last column is its paired log-loss
              difference on the games it shares with the last pick before tip (positive means
              worse), ± one standard error.{came ? ` The last pick before tip came from: ${came}` : ''}
              {missing(games.median_minutes_to_tip)
                ? '.'
                : `, typically ${Math.round(games.median_minutes_to_tip as number)} minutes before tip.`}{' '}
              The sub-model reads no injury report for tonight&apos;s game: it is the star play
              model&apos;s expected points lost beside the forest. It is tracked here, not shown
              as a pick. The pick that counts in the tables above is unchanged.
            </>
          }
        />
      )}

      {feed.length > 0 && (
        <>
          <h3 className="pixel m-3 mt-8 ml-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
            How accurate the live injury feed has been
          </h3>
          <ThemedTable
            columns={FEED_COLUMNS}
            rows={[
              ...feed.map((f) => ({
                key: f.when,
                cells: [
                  `ESPN feed, ${f.when}`,
                  f.team_games.toLocaleString(),
                  share(f.out_played),
                  share(f.rotation_sat_unlisted),
                  share(f.top3_sat_unlisted),
                  share(f.official_agreement),
                ],
              })),
              ...backtest
                .filter((b) => /night before|1 hour/.test(b.when))
                .map((b) => ({
                  key: `official-${b.when}`,
                  cells: [
                    `Official report (backtest), ${b.when.replace(' ET', '').replace('10:00 PM the ', '')}`,
                    '3,022',
                    pct(b.out_played, 2),
                    pct(b.rotation_sat_unlisted),
                    pct(b.top3_sat_unlisted),
                    DASH,
                  ],
                })),
            ]}
            note={
              <>
                ESPN&apos;s injury list as each run read it, against who then played. Out who
                played: of the players it listed Out, the share who played. Unwarned, sat: of a
                team&apos;s eight (or three) highest-minute players it had not listed Out or
                Doubtful, the share who sat. The last column compares the feed with the official
                report as it stood at the same moment, once the report file has caught up. The
                bottom rows are the official report on the 1,511 backtest games, for scale.
              </>
            }
          />
        </>
      )}

      {stars?.graded ? (
        <p className="mt-4 text-[12px]" style={{ color: 'var(--th-faint)' }}>
          <b>Star play model</b> (will each team&apos;s three best players suit up; refitted
          every run on all games to date).{' '}
          {stars.last_night && (
            <>
              {stars.last_night.date}: {stars.last_night.played} of {stars.last_night.stars}{' '}
              stars played; log-loss{' '}
              {stars.last_night.arms.map((a) => `${a.label} ${a.log_loss.toFixed(3)}`).join(', ')}.{' '}
            </>
          )}
          Since {stars.first_date} ({stars.graded.toLocaleString()} star rows):{' '}
          {(stars.arms ?? []).map((a) => `${a.label} ${a.log_loss.toFixed(3)}`).join(', ')}.
          {missing(stars.blend_weight_on_report)
            ? ''
            : ` The blend currently puts ${Math.round((stars.blend_weight_on_report as number) * 100)}% on the report-based model.`}
        </p>
      ) : null}

      {tracker.switch && (
        <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
          {tracker.switch.text}
        </p>
      )}

      {runs && runs.scheduled_runs > 0 && !missing(runs.median_delay_min) && (
        <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
          {runs.scheduled_runs.toLocaleString()} scheduled run{runs.scheduled_runs === 1 ? '' : 's'}{' '}
          logged, started a median{' '}
          {((runs.median_delay_min as number) / 60).toFixed(1)} hours after their cron time
          (longest {((runs.max_delay_min as number) / 60).toFixed(1)}). Each run is labelled by
          the Eastern clock when it actually starts.
        </p>
      )}
    </section>
  );
}
