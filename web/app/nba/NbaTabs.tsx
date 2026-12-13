'use client';

/**
 * Tabbed view of the NBA daily pipeline output, mirroring `NflTabs.tsx`.
 * All data comes from `public/data/nba/latest.json`.
 *
 * Today is the slate with the model's line beside the market's; Grades is
 * the ledger against Elo alone and the closing line; Power Ratings is the
 * 30-team Elo board with the season's trend chart; Forecast is the
 * rest-of-season Monte Carlo; NBA Cup only appears while the export
 * carries a Cup block.
 */
import { useEffect, useState } from 'react';
import AdvanceTable from '@/app/components/AdvanceTable';
import Bracket, {
  BracketNote, rowsFromOdds, type BracketGame, type BracketRound, type BracketRow,
} from '@/app/components/Bracket';
import EloTrendChart, { type EloLabelled } from '@/app/components/EloTrendChart';
import SortableThemedTable from '@/app/components/SortableThemedTable';
import StatTile from '@/app/components/StatTile';
import ThemedTable from '@/app/components/ThemedTable';
import TimingTracker from '@/app/nba/TimingTracker';
import { DASH, fmtNum, fmtPct, fmtPctPrecise, missing, simNote } from '@/app/lib/format';
import {
  cupRoundLabel, fmtTeamLine, fmtTip, forSide, getNbaLatest, modelLabel, sideAbbr,
  type NbaCup, type NbaCupGame, type NbaCupTeam, type NbaGradedRow, type NbaPaired, type NbaSlateRow, type NbaWindowStats,
} from '@/app/lib/nba';

const data = getNbaLatest();
const HAS_CUP = Boolean(data.cup);

const TABS = [
  { slug: 'slate', label: 'Today' },
  { slug: 'grades', label: 'Grades' },
  { slug: 'ratings', label: 'Power Ratings' },
  { slug: 'forecast', label: 'Forecast' },
  ...(HAS_CUP ? [{ slug: 'cup', label: 'NBA Cup' }] : []),
];

function Empty({ children }: { children: React.ReactNode }) {
  return (
    <div
      className="mt-6 rounded-lg border border-dashed p-8 text-center text-[14px]"
      style={{
        borderColor: 'var(--th-border)',
        background: 'var(--th-card)',
        color: 'var(--th-muted)',
      }}
    >
      {children}
    </div>
  );
}

function fmtDelta(d: NbaPaired | undefined): string {
  if (!d || missing(d.mean)) return DASH;
  const m = d.mean as number;
  const head = `${m >= 0 ? '+' : ''}${m.toFixed(4)}`;
  return missing(d.se) ? head : `${head} ± ${(d.se as number).toFixed(4)}`;
}

function fmtSigned1(v: number | null | undefined): string {
  if (missing(v)) return DASH;
  const n = v as number;
  return `${n > 0 ? '+' : ''}${n.toFixed(1)}`;
}

function fmtScore(v: number | null | undefined): string {
  return missing(v) ? DASH : String(Math.round(v as number));
}

/** A small accent chip marking an NBA Cup game, naming its round. */
function CupMark({ round }: { round: string | null | undefined }) {
  const label = cupRoundLabel(round);
  if (!round) return null;
  return (
    <span
      className="ml-2 rounded-full px-2 py-[1px] text-[11px] font-semibold"
      style={{ background: 'var(--sport-accent)', color: 'var(--sport-accent-ink)' }}
      title={round}
    >
      🏆 {label || 'Cup'}
    </span>
  );
}

/** Shared pill picker: all 30, or one conference. */
function ScopePills({ active, onSelect }: { active: string; onSelect: (k: string) => void }) {
  return (
    <div className="mt-4 flex flex-wrap gap-2">
      {['All', 'East', 'West'].map((k) => (
        <button
          key={k}
          onClick={() => onSelect(k)}
          aria-pressed={active === k}
          className={`rounded-full px-3 py-1 text-[13px] ${
            active === k ? 'font-semibold' : 'hover:bg-slate-100'
          }`}
          style={
            active === k
              ? { background: 'var(--sport-accent)', color: 'var(--sport-accent-ink)' }
              : { color: 'var(--th-muted)', border: '1px solid var(--th-border)' }
          }
        >
          {k === 'All' ? 'All 30' : k}
        </button>
      ))}
    </div>
  );
}

function inScope<T extends { conference: string }>(rows: T[], scope: string): T[] {
  return scope === 'All' ? rows : rows.filter((r) => r.conference === scope);
}

const SLATE_COLUMNS = [
  { header: 'Tip (ET)' },
  { header: 'Matchup', strong: true },
  { header: 'Pick', strong: true },
  { header: 'Win chance', numeric: true },
  { header: 'Model line' },
  { header: 'Market chance', numeric: true },
  { header: 'Market line' },
  { header: 'Model' },
  { header: 'Elo alone', numeric: true },
  { header: 'Morning pick' },
  { header: 'Star status' },
];

function slateRow(r: NbaSlateRow) {
  const pickedHome = r.pick === r.home_team;
  const pick = sideAbbr(r.pick, r);
  const market = forSide(r.market_p_home, pickedHome);
  const elo = forSide(r.p_home_elo, pickedHome);
  const amHome = r.pick_am ? r.pick_am === r.home_team : null;
  const amProb = amHome === null ? null : forSide(r.p_home_am, amHome);
  return {
    key: String(r.game_id),
    cells: [
      fmtTip(r.tip_et),
      <>
        {r.away_abbr} {r.neutral ? 'vs.' : '@'} {r.home_abbr}
        <CupMark round={r.cup_round} />
      </>,
      pick,
      fmtPct(r.pick_prob),
      fmtTeamLine(r.model_line, r.home_abbr, r.away_abbr),
      market === null ? DASH : `${pick} ${fmtPct(market)}`,
      fmtTeamLine(r.market_line, r.home_abbr, r.away_abbr),
      modelLabel(r.model),
      elo === null ? DASH : `${pick} ${fmtPct(elo)}`,
      r.pick_am ? `${sideAbbr(r.pick_am, r)} ${fmtPct(amProb)}` : DASH,
      <>
        <div>{r.away_abbr}: {r.away_star_status || DASH}</div>
        <div>{r.home_abbr}: {r.home_star_status || DASH}</div>
      </>,
    ],
    values: [
      r.tip_et, `${r.away_abbr} @ ${r.home_abbr}`, pick, r.pick_prob, r.model_line,
      market, r.market_line, r.model, elo, amProb, null,
    ],
  };
}

function SlateTab() {
  const slate = data.slate ?? [];
  const fellBack = data.model?.on_slate === 'elo';
  return (
    <div className="mt-4">
      {fellBack && (
        <div
          role="status"
          className="mb-4 rounded-lg border p-4 text-[14px]"
          style={{
            borderColor: 'var(--th-border)',
            borderLeft: '4px solid var(--sport-accent)',
            background: 'var(--th-card)',
            color: 'var(--th-ink)',
          }}
        >
          <b>Elo fallback is on for this run.</b>{' '}
          {data.model?.fallback_reason
            ?? 'A data feed was stale, so the forest was switched off and the picks are plain Elo.'}
        </div>
      )}
      {slate.length === 0 ? (
        <Empty>No games today.</Empty>
      ) : (
        <>
          <p className="mb-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
            {slate.length} game{slate.length === 1 ? '' : 's'} on the {data.run_date} slate
            {data.run ? `, ${data.run === 'pm' ? 'afternoon' : 'morning'} run` : ''}.
          </p>
          <SortableThemedTable
            columns={SLATE_COLUMNS}
            rows={slate.map(slateRow)}
            note={
              <>
                Model line is the points the model expects the favoured side to win by. Market
                chance is the no-vig price for the model&apos;s picked side and Market line the
                market&apos;s own margin; both show a dash until the odds feed has the game, and
                neither is ever fed to the model. Model says which one made the pick (Forest, or
                Elo when a feed was stale) and Elo alone is what plain Elo gives the same side.
                Morning pick is the first run of the day, kept beside any afternoon update. 🏆
                marks an NBA Cup game. Star status:{' '}
                {data.availability?.star_status_note
                  ?? 'placeholder field, not a full injury report'}
                .
              </>
            }
          />
        </>
      )}
    </div>
  );
}

const COMPARE_COLUMNS = [
  { header: 'Forecast', strong: true },
  { header: 'All games' },
  { header: 'Accuracy' },
  { header: 'Log-loss' },
  { header: 'Games with a line' },
  { header: 'Accuracy (line games)' },
  { header: 'Log-loss (line games)' },
];

const TRACKER_COLUMNS = [
  { header: 'Window' },
  { header: 'Record' },
  { header: 'Accuracy', strong: true },
  { header: 'Log-loss' },
  { header: 'Elo log-loss' },
  { header: 'Closing log-loss' },
  { header: 'Model minus closing (± SE)' },
];

const GRADE_COLUMNS = [
  { header: '' },
  { header: 'Date' },
  { header: 'Game' },
  { header: 'Final' },
  { header: 'Pick' },
  { header: 'Model' },
  { header: 'Run' },
  { header: 'Log-loss' },
];

function trackerRow(label: string, s: NbaWindowStats | undefined) {
  if (!s || !s.graded) {
    return { key: label, cells: [label, DASH, DASH, DASH, DASH, DASH, DASH] };
  }
  const correct = s.correct ?? 0;
  return {
    key: label,
    cells: [
      label,
      `${correct}–${s.graded - correct}`,
      fmtPctPrecise(s.accuracy),
      fmtNum(s.log_loss, 4),
      fmtNum(s.elo_log_loss, 4),
      fmtNum(s.on_line_games?.close_log_loss, 4),
      fmtDelta(s.vs_close),
    ],
  };
}

function count(v: number | null | undefined): string {
  return missing(v) ? DASH : (v as number).toLocaleString();
}

function gradedRow(g: NbaGradedRow) {
  return {
    key: String(g.game_id),
    cells: [
      g.pick_correct ? '✅' : '❌',
      g.date,
      <>
        {g.away_abbr} @ {g.home_abbr}
        <CupMark round={g.cup_round} />
      </>,
      `${g.away_abbr} ${fmtScore(g.away_score)}, ${g.home_abbr} ${fmtScore(g.home_score)}`,
      `${sideAbbr(g.pick, g)} (${fmtPct(g.pick_prob)})`,
      modelLabel(g.model),
      g.run ?? DASH,
      fmtNum(g.log_loss, 2),
    ],
  };
}

function GradesTab() {
  const ledger = data.ledger;
  if (!ledger || !ledger.graded) {
    return (
      <Empty>
        Nothing graded yet. Grading starts the morning after the first slate&apos;s games are
        played.
      </Empty>
    );
  }
  const recent = data.graded_recent ?? [];
  const correct = recent.filter((g) => g.pick_correct).length;
  const backfilled = recent.filter((g) => g.run === 'backfill').length;
  const months = Object.entries(ledger.by_month ?? {});
  const line = ledger.on_line_games;

  return (
    <div>
      <div className="mt-4 grid gap-2 [grid-template-columns:repeat(auto-fit,minmax(120px,1fr))]">
        <StatTile label="Graded" value={count(ledger.graded)} />
        <StatTile label="Accuracy" value={fmtPctPrecise(ledger.accuracy)} />
        <StatTile label="Log-loss" value={fmtNum(ledger.log_loss, 4)} />
        <StatTile label="Brier" value={fmtNum(ledger.brier, 4)} />
      </div>

      <h3 className="pixel m-3 mt-8 ml-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        Model vs Elo vs the closing line
      </h3>
      <ThemedTable
        columns={COMPARE_COLUMNS}
        rows={[
          {
            key: 'model',
            cells: [
              'Model', count(ledger.graded), fmtPctPrecise(ledger.accuracy),
              fmtNum(ledger.log_loss, 4), count(ledger.with_line),
              fmtPctPrecise(line?.accuracy), fmtNum(line?.log_loss, 4),
            ],
          },
          {
            key: 'elo',
            cells: [
              'Elo alone', count(ledger.graded), fmtPctPrecise(ledger.elo_accuracy),
              fmtNum(ledger.elo_log_loss, 4), count(ledger.with_line),
              fmtPctPrecise(line?.elo_accuracy), fmtNum(line?.elo_log_loss, 4),
            ],
          },
          {
            key: 'close',
            cells: [
              'Closing line', DASH, DASH, DASH, count(ledger.with_line),
              fmtPctPrecise(line?.close_accuracy), fmtNum(line?.close_log_loss, 4),
            ],
          },
        ]}
        note={
          <>
            Every graded game{ledger.first_date ? ` from ${ledger.first_date}` : ''}
            {ledger.last_date ? ` to ${ledger.last_date}` : ''}. The closing line can only be
            scored on the {count(ledger.with_line)} games that had one, so the right-hand
            columns put all three on those same games. Paired per-game log-loss, model minus
            closing line: {fmtDelta(ledger.vs_close)} (positive means the line was better).
            Model minus Elo alone: {fmtDelta(ledger.vs_elo)} (negative means the model was
            better). Lower log-loss is better; 0.693 is a coin flip.
          </>
        }
      />

      <h3 className="pixel m-3 mt-8 ml-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        By window
      </h3>
      <ThemedTable
        columns={TRACKER_COLUMNS}
        rows={[
          trackerRow('Last 7 days', ledger.rolling?.['7d']),
          trackerRow('Last 30 days', ledger.rolling?.['30d']),
          trackerRow('Season to date', ledger),
          ...months.map(([label, s]) => trackerRow(label, s)),
        ]}
        note="Closing log-loss and the paired difference cover only that window's games with a closing line. A positive difference means the line was better, ± one standard error."
      />

      {recent.length > 0 && (
        <>
          <p className="mt-6 text-[14px]" style={{ color: 'var(--th-ink)' }}>
            <b>
              Recent games: {correct}/{recent.length} correct ({fmtPct(correct / recent.length)})
            </b>
          </p>
          <div className="mt-3">
            <ThemedTable
              columns={GRADE_COLUMNS}
              rows={recent.map(gradedRow)}
              note={
                <>
                  Run is which run of the day made the pick.
                  {backfilled > 0 && (
                    <>
                      {' '}
                      {backfilled === recent.length ? 'Every row here' : `${backfilled} of these rows`}{' '}
                      {backfilled === 1 ? 'is' : 'are'} marked backfill: those games were
                      predicted after the fact from a backdated run that only saw data from
                      before the game, not picked live that morning.
                    </>
                  )}
                </>
              }
            />
          </div>
        </>
      )}

      <TimingTracker tracker={data.tracker} />
    </div>
  );
}

const RATINGS_COLUMNS = [
  { header: '#', numeric: true },
  { header: 'Team', strong: true },
  { header: 'Conf' },
  { header: 'Division' },
  { header: 'W–L' },
  { header: 'Elo', strong: true, numeric: true },
  { header: '7-day change', numeric: true },
];

function RatingsTab() {
  const [scope, setScope] = useState('All');
  const ratings = data.ratings ?? [];
  if (ratings.length === 0) return <Empty>Awaiting the first daily run.</Empty>;
  const rows = inScope(ratings, scope);

  return (
    <div>
      <ScopePills active={scope} onSelect={setScope} />
      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        {scope === 'All'
          ? 'All 30 teams by Elo. Pick a conference to narrow the board.'
          : `${rows.length} teams · # is the league-wide Elo rank.`}
      </p>
      <div className="mt-2">
        <SortableThemedTable
          columns={RATINGS_COLUMNS}
          rows={rows.map((r) => ({
            key: r.abbr,
            cells: [
              r.rank,
              `${r.abbr} · ${r.team}`,
              r.conference,
              r.division,
              `${r.wins}–${r.losses}`,
              Math.round(r.elo),
              fmtSigned1(r.elo_change_7d),
            ],
            values: [
              r.rank, r.team, r.conference, r.division, r.wins, r.elo, r.elo_change_7d ?? null,
            ],
          }))}
          note="Elo after every game played through the run date; 1500 is average. Records are this season. 7-day change is the Elo gained or lost over the last week. Click any header to re-sort."
        />
      </div>

    </div>
  );
}

const FORECAST_COLUMNS = [
  { header: '#', numeric: true },
  { header: 'Team', strong: true },
  { header: 'Conf' },
  { header: 'W–L' },
  { header: 'Proj W', strong: true, numeric: true },
  { header: '10th to 90th' },
  { header: 'Avg seed', numeric: true },
  { header: 'Top 6', numeric: true },
  { header: 'Play-in', numeric: true },
  { header: 'Playoffs', numeric: true },
  { header: '#1 seed', numeric: true },
  { header: 'Conf. title', numeric: true },
  { header: 'NBA title', strong: true, numeric: true },
];

/** Labelled teams in a conference: its projected top eight, the field once
 * the play-in is done. League-wide: the projected top five, and the bottom
 * three flagged. */
const CONF_LABELLED = 8;
const LEAGUE_TOP = 5;
const LEAGUE_BOTTOM = 3;

/** The chart's labelled lines, picked by the forecast rather than by
 * current Elo: ranked on projected wins (the Proj W column), ties to the
 * better average seed. Undefined when there is no forecast, which leaves
 * the chart's own default (best and worst by Elo). */
function forecastLabels(scope: string): EloLabelled | undefined {
  const teams = inScope(data.futures?.teams ?? [], scope)
    .filter((t) => !missing(t.exp_wins))
    .sort((a, b) => (b.exp_wins as number) - (a.exp_wins as number)
      || Number(a.avg_seed ?? 99) - Number(b.avg_seed ?? 99));
  if (teams.length === 0) return undefined;
  if (scope !== 'All') {
    return {
      top: teams.slice(0, CONF_LABELLED).map((t, i) => ({ team: t.abbr, rank: i + 1 })),
      basis: `projected wins, numbered by projected finish in the ${scope}`,
    };
  }
  const n = teams.length;
  return {
    top: teams.slice(0, LEAGUE_TOP).map((t, i) => ({ team: t.abbr, rank: i + 1 })),
    bottom: teams.slice(n - LEAGUE_BOTTOM).map((t, i) => ({ team: t.abbr, rank: n - LEAGUE_BOTTOM + i + 1 })),
    basis: 'projected wins, numbered by projected finish in the league',
    bottomFlag: `the ${LEAGUE_BOTTOM} teams projected to win the fewest games`,
  };
}

/**
 * Season-to-date Elo, with the season simulation drawn as its continuation
 * (absent once there is nothing left to simulate). It sits on the Forecast
 * tab under the table, as on the NFL, college football and soccer pages.
 */
function EloTrendSection({ scope, teams }: { scope: string; teams: string[] }) {
  const inChart = new Set(teams);
  const labelled = forecastLabels(scope);
  const series = Object.entries(data.elo_history ?? {})
    .filter(([abbr, points]) => inChart.has(abbr) && Array.isArray(points) && points.length > 0)
    .map(([abbr, points]) => ({ team: abbr, points }));
  if (series.length === 0) return null;
  const projection = data.elo_projection && 'teams' in data.elo_projection
    ? data.elo_projection : undefined;
  const projectionSeries = projection
    ? Object.entries(projection.teams)
        .filter(([abbr]) => inChart.has(abbr))
        .map(([abbr, points]) => ({ team: abbr, points, samples: projection.samples?.[abbr] }))
    : undefined;

  return (
    <section className="mt-8">
      <h3 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        Elo Trend · {data.season_label ?? data.season} {scope === 'All' ? 'all 30' : scope}
      </h3>
      <div className="mt-3">
        <EloTrendChart series={series} projection={projectionSeries} labelled={labelled} />
      </div>
      <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        Each point is a team&apos;s pre-game Elo at that date; the last actual point is the
        live rating as of the {data.run_date} run, so the chart adjusts daily. The chart
        follows the conference pills above.
        {projection && (
          <>
            {' '}
            The projection is the same {projection.sims.toLocaleString()}-run
            rest-of-season simulation as the table above, read at checkpoint dates through
            the last day of the regular season. The play-in and the playoffs are not in it,
            since the postseason isn&apos;t every team&apos;s season.
          </>
        )}
      </p>
    </section>
  );
}

function ForecastTab() {
  const [scope, setScope] = useState('All');
  const futures = data.futures ?? {};
  const teams = futures.teams ?? [];
  if (teams.length === 0) {
    return (
      <div>
        <Empty>No remaining games to simulate.</Empty>
        <EloTrendSection scope="All" teams={(data.ratings ?? []).map((r) => r.abbr)} />
      </div>
    );
  }
  const rows = inScope(teams, scope);
  const sims = futures.sims ?? 0;

  return (
    <div>
      <ScopePills active={scope} onSelect={setScope} />
      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        {data.season_label ?? futures.season} · {(futures.remaining_games ?? 0).toLocaleString()}{' '}
        regular-season games left · {sims.toLocaleString()} season simulations, rerun every day.
      </p>
      <div className="mt-2">
        <SortableThemedTable
          columns={FORECAST_COLUMNS}
          rows={rows.map((t, i) => ({
            key: t.abbr,
            cells: [
              i + 1,
              `${t.abbr} · ${t.team}`,
              t.conference,
              `${t.wins}–${t.losses}`,
              fmtNum(t.exp_wins, 1),
              missing(t.wins_p10) || missing(t.wins_p90) ? DASH : `${t.wins_p10} to ${t.wins_p90}`,
              fmtNum(t.avg_seed, 1),
              fmtPct(t.p_top6),
              fmtPct(t.p_playin),
              fmtPct(t.p_playoffs),
              fmtPct(t.p_one_seed),
              fmtPct(t.p_conf),
              fmtPct(t.p_title),
            ],
            values: [
              i + 1, t.team, t.conference, t.wins, t.exp_wins, t.wins_p10, t.avg_seed,
              t.p_top6, t.p_playin, t.p_playoffs, t.p_one_seed, t.p_conf, t.p_title,
            ],
          }))}
          note={
            <>
              The remaining {(futures.remaining_games ?? 0).toLocaleString()} regular-season
              games replayed {sims.toLocaleString()} times on Elo, then the play-in for seeds 7
              to 10 and best-of-seven series through the Finals. Proj W is the average final win
              total and 10th to 90th the range most seasons land in. Top 6 is a direct playoff
              spot, Play-in is finishing 7th to 10th, and Playoffs counts both routes into the
              bracket.
              {futures.tiebreakers ? ` Standings ties break on ${futures.tiebreakers}.` : ''}{' '}
              Click any header to re-sort.
            </>
          }
        />
      </div>
      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>{simNote(sims)}</p>

      <EloTrendSection scope={scope} teams={rows.map((r) => r.abbr)} />
    </div>
  );
}

/** "2026-12-05" -> "Dec 5". */
function cupDay(iso: string | null | undefined): string {
  if (!iso) return '';
  const d = new Date(`${iso}T00:00:00Z`);
  return Number.isNaN(d.getTime())
    ? ''
    : d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
}

const cupTitle = (...parts: (string | null | undefined)[]) => parts.filter(Boolean).join(' · ');

/**
 * The knockout rounds as a bracket: four quarter-finals, the two
 * conference semi-finals they feed, and the final between the
 * conference winners.
 *
 * A game the schedule has a result for shows its score. One still to
 * play shows each team's chance of winning it; a semi-final or final
 * whose teams are not settled lists the teams that can still reach it.
 */
function cupRounds(cup: NbaCup): BracketRound[] {
  const teams = cup.teams ?? [];
  const info = new Map(teams.map((t) => [t.team, t]));
  const quarters = (cup.bracket ?? []).filter((g) => g.round === 'Quarterfinals');
  const later = cup.later ?? [];

  /** Two rows from a game the schedule knows, better seed first. */
  const fromGame = (g: NbaCupGame): BracketRow[] => [g.home, g.away]
    .map((name) => {
      const home = name === g.home;
      const t = info.get(name);
      const row = { seed: t?.seed, name, meta: t?.abbr };
      if (g.final) {
        const score = home ? g.home_score : g.away_score;
        return {
          ...row, value: missing(score) ? undefined : String(score),
          state: g.winner === name ? 'win' as const : 'out' as const,
        };
      }
      const p = missing(g.p_home) ? null : home ? (g.p_home as number) : 1 - (g.p_home as number);
      return { ...row, value: p === null ? undefined : fmtPct(p), p };
    })
    .sort((x, y) => Number(x.seed ?? 9) - Number(y.seed ?? 9));

  /** A semi-final or the final: its score if it has been played,
   * otherwise the teams that can be in it by their chance of winning. */
  const open = (
    key: string, title: string, sides: NbaCupTeam[],
    reach: (t: NbaCupTeam) => number, win: (t: NbaCupTeam) => number, round: string,
  ): BracketGame => {
    const names = new Set(sides.map((t) => t.team));
    const played = later.find((g) => g.round === round && names.has(g.home) && names.has(g.away));
    if (played?.final) {
      return {
        key, title: cupTitle(title, cupDay(played.date)), status: 'Final', rows: fromGame(played),
      };
    }
    const rows = rowsFromOdds(sides, {
      reach, win,
      row: (t) => ({ seed: t.seed, name: t.team, meta: t.abbr }),
    });
    // A winner the odds already know, before its score is in the file.
    const decided = sides.find((t) => reach(t) >= 0.9995 && win(t) >= 0.9995);
    return {
      key,
      title: cupTitle(title, cupDay(played?.date)),
      status: decided ? 'Final' : undefined,
      rows: decided
        ? rows.map((r) => ({
          ...r, p: undefined, value: undefined,
          state: r.name === decided.team ? 'win' as const : 'out' as const,
        }))
        : rows,
    };
  };

  const conferences = [...new Set(quarters.map((g) => g.conference ?? ''))];
  return [
    {
      key: 'quarters',
      title: 'Quarter-finals',
      subtitle: "at the higher seed's arena",
      games: quarters.map((g, i) => ({
        key: String(g.game_id ?? `qf-${i}`),
        title: cupTitle(g.conference, cupDay(g.date)),
        status: g.final ? 'Final' : g.model ? modelLabel(g.model) : undefined,
        rows: fromGame(g),
      })),
    },
    {
      key: 'semis',
      title: 'Semi-finals',
      subtitle: `at the ${cup.semifinal_site ?? "higher seed's arena"}`,
      games: conferences.map((conf) => open(
        `sf-${conf}`, `${conf} semi-final`, teams.filter((t) => t.conference === conf),
        (t) => t.p_semis, (t) => t.p_final, 'Semifinals',
      )),
    },
    {
      key: 'final',
      title: 'Championship',
      subtitle: `${cup.final_site ?? 'neutral'} site`,
      games: [open('final', 'NBA Cup final', teams, (t) => t.p_final, (t) => t.p_title, 'Championship')],
    },
  ];
}

function CupTab() {
  const cup = data.cup;
  if (!cup) return <Empty>The NBA Cup is not being played right now.</Empty>;
  const teams = cup.teams ?? [];
  const sims = cup.sims ?? 0;
  const drawn = (cup.bracket ?? []).length === 4;

  return (
    <div>
      <p className="mt-4 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        {cup.champion
          ? `${cup.champion} won the NBA Cup.`
          : `Knockout rounds${cup.next_round ? ` · next up: ${cup.next_round}` : ''} · ${sims.toLocaleString()} bracket simulations.`}
      </p>

      {drawn && (
        <>
          <div className="mt-2">
            <Bracket rounds={cupRounds(cup)} label="NBA Cup knockout bracket" minColumn={240} />
          </div>
          <BracketNote>
            The number left of a team is its seed within its conference. A played game
            shows its score; one still to play shows each team&apos;s chance of winning it,
            and shaded rows are teams that have to win their way into the game first. A
            quarter-final on today&apos;s slate is priced by the forest and says so; every
            other game is priced by Elo. The final does not count in the regular-season
            standings.
          </BracketNote>
        </>
      )}

      {teams.length > 0 && (
        <>
          <h3 className="pixel mb-2 mt-7 text-[11px]" style={{ color: 'var(--th-ink)' }}>
            How far each team gets
          </h3>
          <AdvanceTable
            lead={[{ label: 'Seed', short: '#' }, 'Team', { label: 'Conf', wide: true }]}
            rounds={[
              { label: 'Reach semis', short: 'Semis' }, { label: 'Reach final', short: 'Final' },
              { label: 'Win the Cup', short: 'Cup' },
            ]}
            rows={teams.map((t) => ({
              key: t.abbr,
              lead: [
                <span key="s" className="tabular-nums">{t.seed}</span>,
                <span key="t">
                  <b>{t.abbr}</b>
                  <span className="hidden sm:inline"> · {t.team}</span>
                </span>,
                t.conference,
              ],
              odds: [t.p_semis, t.p_final, t.p_title],
            }))}
            note="Seeds are within each conference: four teams per side of the knockout bracket. The darker the cell, the likelier."
          />
        </>
      )}
    </div>
  );
}

export default function NbaTabs() {
  const [tab, setTab] = useState(TABS[0].slug);

  // Same `?tab=` convention as the other sport pages: read after mount so
  // the default tab still server-renders for crawlers and no-JS readers.
  useEffect(() => {
    const requested = new URLSearchParams(window.location.search).get('tab');
    const match = TABS.find((t) => t.slug === requested);
    if (match) setTab(match.slug);
  }, []);

  const select = (slug: string) => {
    setTab(slug);
    const url = slug === TABS[0].slug ? window.location.pathname : `?tab=${slug}`;
    window.history.replaceState(null, '', url);
  };

  return (
    <div className="mt-6">
      <div
        className="flex flex-wrap gap-2 border-b pb-2"
        style={{ borderColor: 'var(--th-border)' }}
      >
        {TABS.map((t) => {
          const active = tab === t.slug;
          return (
            <button
              key={t.slug}
              onClick={() => select(t.slug)}
              aria-pressed={active}
              className={`rounded-md px-3 py-1.5 text-[14px] ${
                active ? 'font-semibold' : 'hover:bg-slate-100'
              }`}
              style={
                active
                  ? { background: 'var(--sport-accent)', color: 'var(--sport-accent-ink)' }
                  : { color: 'var(--th-muted)' }
              }
            >
              {t.label}
            </button>
          );
        })}
      </div>

      {tab === 'slate' && <SlateTab />}
      {tab === 'grades' && <GradesTab />}
      {tab === 'ratings' && <RatingsTab />}
      {tab === 'forecast' && <ForecastTab />}
      {tab === 'cup' && <CupTab />}
    </div>
  );
}
