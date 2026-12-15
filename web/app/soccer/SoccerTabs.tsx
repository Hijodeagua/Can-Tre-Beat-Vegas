'use client';

/**
 * Four-tab view of the daily club-soccer pipeline output, mirroring
 * `MlbTabs.tsx`. All data comes from `public/data/soccer/latest.json`.
 *
 * Rankings is the tab this page exists for — the cross-league table the
 * MLB page has no equivalent of, because MLB is one league and soccer is
 * ten sharing one Elo scale via the UEFA glue. Forecasts is the
 * Opta-style rest-of-season view: projected final table per top flight
 * with Title / UCL / UEL / Relegation odds, plus the daily-updating Elo
 * trend chart. MLS is a pill on that same tab but a different table —
 * no relegation and no European places, but a conference, a seed and a
 * playoff bracket instead.
 */
import { useEffect, useMemo, useState } from 'react';
import EloTrendChart from '@/app/components/EloTrendChart';
import MlsBracket from '@/app/components/MlsBracket';
import UclForecast from '@/app/components/UclForecast';
import SlateMatchCard from '@/app/components/SlateMatchCard';
import WomensWorldCup from '@/app/components/WomensWorldCup';
import ModelFeatures from '@/app/components/ModelFeatures';
import SortableThemedTable from '@/app/components/SortableThemedTable';
import ThemedTable from '@/app/components/ThemedTable';
import { DASH, fmtPct, missing, simNote } from '@/app/lib/format';
import { SOCCER_FEATURES } from '@/app/lib/modelFeatures';
import {
  getSoccerLatest, orderedLeagueRankings, LEAGUE_ORDER, GLUED_LEAGUES,
  comparableElo, comparableEloBands,
  type SoccerMlsChart, type SoccerMlsClub, type SoccerMlsForecast,
  type SoccerMlsTie, type SoccerSlateMetric,
  type SoccerSlateRow,
} from '@/app/lib/soccer';

const TABS = [
  { slug: 'rankings', label: 'League Rankings' },
  { slug: 'forecast', label: 'Forecasts' },
  { slug: 'slate', label: "Today's Slate" },
  { slug: 'ratings', label: 'Club Ratings' },
  { slug: 'womens-wc', label: "Women's World Cup" },
] as const;

type TabSlug = (typeof TABS)[number]['slug'];

const data = getSoccerLatest();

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

/** "42.7" -> "€42.7m"; null/NaN -> em dash. Squad economics are always
 * stored in EUR millions, so this is the one money formatter this page
 * needs. */
function fmtEurM(value: number | null | undefined, digits = 1): string {
  if (missing(value)) return DASH;
  return `€${(value as number).toFixed(digits)}m`;
}

function fmtNum1(value: number | null | undefined): string {
  if (missing(value)) return DASH;
  return (value as number).toFixed(1);
}

const RANKINGS_COLUMNS = [
  { header: 'League', strong: true },
  { header: 'Div' },
  { header: 'Avg Elo', strong: true, numeric: true },
  { header: 'Avg squad value', numeric: true },
  { header: 'Top-3 value', numeric: true },
  { header: 'Avg value/player', numeric: true },
  { header: 'Top-3 value/player', numeric: true },
  { header: 'Avg squad size', numeric: true },
  { header: 'Avg age', numeric: true },
  { header: 'Avg foreigners', numeric: true },
];

const ELO_RANK_COLUMNS = [
  { header: '#', numeric: true },
  { header: 'League', strong: true },
  { header: 'Div' },
  { header: 'Avg Elo', strong: true, numeric: true },
  { header: 'Top-4 Avg Elo', numeric: true },
  { header: 'Mid-10 Avg Elo', numeric: true },
  { header: 'Bottom-4 Avg Elo', numeric: true },
];

/** Every league with a cross-league-comparable Elo, highest first — the
 * flat "who's the strongest league" ranking, as opposed to the table below
 * it which stays grouped by country pool. A glued league contributes its
 * own average; an unglued one (MLS today) contributes its squad-value
 * anchor when one has been fit — see `comparableElo`. A league with
 * neither (no rated clubs yet, or an unglued league with no anchor) sorts
 * last and is marked with a dagger either way, so "anchored" and "not yet
 * placeable" never look identical to a measured row. */
function LeagueEloRank() {
  const ranked = [...orderedLeagueRankings()]
    .sort((a, b) => (comparableElo(b[1]) ?? -Infinity) - (comparableElo(a[1]) ?? -Infinity));
  return (
    <SortableThemedTable
      columns={ELO_RANK_COLUMNS}
      rows={ranked.map(([key, r], i) => {
        const elo = comparableElo(r);
        const bands = comparableEloBands(r);
        const label = r.glued ? r.name : `${r.name}†`;
        return {
          key,
          cells: [
            i + 1,
            label,
            r.tier === 1 ? '1st' : '2nd',
            elo == null ? DASH : Math.round(elo),
            bands.top4 == null ? DASH : Math.round(bands.top4),
            bands.mid10 == null ? DASH : Math.round(bands.mid10),
            bands.bottom4 == null ? DASH : Math.round(bands.bottom4),
          ],
          values: [i + 1, r.name, r.tier, elo, bands.top4, bands.mid10, bands.bottom4],
        };
      })}
      note={
        <>
          Top-4 / Mid-10 / Bottom-4 are the mean Elo of each league&apos;s four strongest
          clubs, the ten clubs centered on the median rank, and its four weakest — the
          ceiling, the midtable, and the floor next to the overall average.{' '}
          <b>†</b> = not on the glued scale by shared matches — placed here by a squad-value
          anchor (regression of glued-league club Elo on ln(squad value), applied to this
          league&apos;s own values) rather than measured, so treat it as roughly which tier
          it plays at, not a precise figure; see League Economics below for the fit&apos;s
          R² and residual spread. Click any header to re-sort.
        </>
      }
    />
  );
}

interface RankedClub {
  team: string;
  league: string;
  elo: number;
  matches: number;
}

/** Every club in every UEFA-glued league's current-season table, flattened
 * into one list — this is what "top/bottom Elo" means across the site,
 * since the UEFA glue keeps those ten leagues on one shared scale. MLS is
 * excluded — its Elo pool never exchanges points with them. */
function allClubsRanked(): RankedClub[] {
  const out: RankedClub[] = [];
  for (const key of GLUED_LEAGUES) {
    const table = data.ratings[key];
    if (!table) continue;
    for (const c of table.clubs) {
      out.push({ team: c.team, league: table.name, elo: c.elo, matches: c.matches });
    }
  }
  return out.sort((a, b) => b.elo - a.elo);
}

const CLUB_ELO_COLUMNS = [
  { header: '#' },
  { header: 'Club', strong: true },
  { header: 'League' },
  { header: 'Elo', strong: true },
];

/** Top-10 or bottom-10 club Elo, with the top/bottom 5 marked by a ★ —
 * one table covers both "top 10" and "top 5" (and the bottom pair) without
 * splitting into four near-duplicate tables. */
function ClubEloExtremes({
  title, clubs, markFirst,
}: {
  title: string;
  clubs: RankedClub[];
  markFirst: number;
}) {
  return (
    <div>
      <h4 className="pixel m-0 text-[10px]" style={{ color: 'var(--th-ink)' }}>
        {title}
      </h4>
      <div className="mt-2">
        <ThemedTable
          columns={CLUB_ELO_COLUMNS}
          rows={clubs.map((c, i) => ({
            key: `${c.team}-${c.league}`,
            cells: [
              i + 1,
              i < markFirst ? `★ ${c.team}` : c.team,
              c.league,
              Math.round(c.elo),
            ],
          }))}
        />
      </div>
    </div>
  );
}

function RankingsTab() {
  const rows = orderedLeagueRankings();
  if (rows.length === 0) return <Empty>Awaiting the first daily run.</Empty>;

  const anySquadStats = rows.some(([, r]) => r.squadStatsSeason);
  const anchoredRows = rows.filter(([, r]) => !r.glued && r.anchorMethod);
  const allClubs = allClubsRanked();
  const top10 = allClubs.slice(0, 10);
  const bottom10 = allClubs.slice(-10).reverse();

  return (
    <div>
      <h3 className="pixel m-3 mt-6 ml-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        Leagues by Avg Elo
      </h3>
      <LeagueEloRank />

      <h3 className="pixel m-3 mt-8 ml-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        League Economics
      </h3>
      <SortableThemedTable
        columns={RANKINGS_COLUMNS}
        rows={rows.map(([key, r]) => {
          const elo = comparableElo(r);
          const label = r.glued ? r.name : `${r.name}†`;
          return {
            key,
            cells: [
              label,
              r.tier === 1 ? '1st' : '2nd',
              elo == null ? DASH : Math.round(elo),
              fmtEurM(r.avgSquadValueEurM),
              fmtEurM(r.top3SquadValueEurM),
              fmtEurM(r.avgValuePerPlayerEurM, 2),
              fmtEurM(r.top3ValuePerPlayerEurM, 2),
              fmtNum1(r.avgSquadSize),
              fmtNum1(r.avgAge),
              fmtNum1(r.avgForeigners),
            ],
            values: [
              r.name,
              r.tier,
              elo,
              r.avgSquadValueEurM,
              r.top3SquadValueEurM,
              r.avgValuePerPlayerEurM,
              r.top3ValuePerPlayerEurM,
              r.avgSquadSize,
              r.avgAge,
              r.avgForeigners,
            ],
          };
        })}
        note={
          <>
            Avg Elo is each league&apos;s current club ratings, averaged — the same scale
            across all glued leagues via the Champions/Europa/Conference League cross-play, so
            a Bundesliga 1550 and a Segunda 1550 mean the same thing. Every Top-3 column
            is the mean of that league&apos;s three largest values for the metric — the
            league&apos;s ceiling next to its average. Squad-value figures are that
            league&apos;s most recent <code>market_values</code> upload; squad size, age,
            foreigners and value-per-player come from a newer, still-growing set of
            uploads and read {DASH} until a league has one.
            {anySquadStats
              ? ' "As of" season varies by league and by column — coverage is being backfilled incrementally, not all at once.'
              : ''}
            {anchoredRows.length > 0 && (
              <>
                {' '}
                <b>†</b> {anchoredRows.map(([, r]) => r.name).join(', ')} —
                {anchoredRows.length === 1 ? ' its' : ' their'} Elo above is a squad-value
                anchor, not a measured rating: a different confederation means{' '}
                {anchoredRows.length === 1 ? 'it' : 'they'} never {anchoredRows.length === 1 ? 'plays' : 'play'} the
                glued leagues, so there are no shared matches to calibrate against directly.
                Instead it&apos;s the Elo implied by regressing glued-league club Elo on
                ln(squad value) —{' '}
                {anchoredRows
                  .map(([, r]) => `R²${anchoredRows.length > 1 ? ` ${r.name}` : ''}=${r.anchorR2 ?? DASH} (±${r.anchorResidualStdElo ?? DASH} Elo, ${r.anchorFitClubs ?? DASH} clubs)`)
                  .join('; ')}{' '}
                — good for roughly which tier it plays at, not a precise figure.
              </>
            )}
          </>
        }
      />

      <h3 className="pixel m-3 mt-8 ml-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        Highest &amp; Lowest Rated Clubs
      </h3>
      <div className="grid gap-4 sm:grid-cols-2">
        <ClubEloExtremes title="Top 10 (★ = top 5)" clubs={top10} markFirst={5} />
        <ClubEloExtremes title="Bottom 10 (★ = bottom 5)" clubs={bottom10} markFirst={5} />
      </div>
      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        Every club currently rated across all {GLUED_LEAGUES.length} glued leagues, one shared
        Elo scale via the UEFA glue — not per-league, the whole pool at once. A club&apos;s
        current-season table only;
        a newly promoted or relegated side with few matches at its new level can still be noisy.
      </p>
    </div>
  );
}

/** Shared league-pill picker — Ratings and Forecasts both need one. */
function LeaguePills({
  keys, active, onSelect, labelFor,
}: {
  keys: string[];
  active: string;
  onSelect: (k: string) => void;
  labelFor: (k: string) => string;
}) {
  return (
    <div className="mt-4 flex flex-wrap gap-2">
      {keys.map((k) => (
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
          {labelFor(k)}
        </button>
      ))}
    </div>
  );
}

const FORECAST_COLUMNS = [
  { header: 'Proj', numeric: true },
  { header: 'Team', strong: true },
  { header: 'Pts', numeric: true },
  { header: 'xPts', numeric: true },
  { header: 'xPos', numeric: true },
  { header: 'Title', strong: true, numeric: true },
  { header: 'UCL', numeric: true },
  { header: 'UEL', numeric: true },
  { header: 'Rel', numeric: true },
];

/**
 * MLS's own forecast table. Split East/West because a conference is the
 * unit everything in MLS is decided in: seeding, who hosts every playoff
 * round, and which half of the bracket a club lands in. Shield is the one
 * column that spans both conferences, so it sits at the end of each.
 */
const MLS_COLUMNS = [
  { header: 'Seed', numeric: true },
  { header: 'Team', strong: true },
  { header: 'Pts', numeric: true },
  { header: 'xPts', numeric: true },
  { header: 'Playoffs', numeric: true },
  { header: '1 seed', numeric: true },
  { header: 'Conf', numeric: true },
  { header: 'Cup', strong: true, numeric: true },
  { header: 'Shield', numeric: true },
];

function MlsConferenceTable({
  forecast, conference,
}: {
  forecast: SoccerMlsForecast;
  conference: 'East' | 'West';
}) {
  const clubs = (forecast.clubs ?? [])
    .filter((c) => c.conference === conference)
    .sort((a, b) => a.exp_conf_seed - b.exp_conf_seed);
  return (
    <section className="mt-5">
      <h3 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        {conference}ern Conference
      </h3>
      <div className="mt-2">
        <SortableThemedTable
          columns={MLS_COLUMNS}
          rows={clubs.map((c) => ({
            key: c.team,
            cells: [
              c.exp_conf_seed.toFixed(1),
              c.tracked ? (
                <span>
                  <span aria-label="followed club" style={{ color: 'var(--th-accent)' }}>★</span>{' '}
                  {c.team}
                </span>
              ) : c.team,
              c.points,
              c.exp_points.toFixed(1),
              fmtPct(c.p_playoffs),
              fmtPct(c.p_top_seed),
              fmtPct(c.p_conf_title),
              fmtPct(c.p_cup),
              fmtPct(c.p_shield),
            ],
            values: [
              c.exp_conf_seed,
              c.team,
              c.points,
              c.exp_points,
              c.p_playoffs,
              c.p_top_seed,
              c.p_conf_title,
              c.p_cup,
              c.p_shield,
            ],
          }))}
        />
      </div>
    </section>
  );
}

/** MLS's x axis is matches played, not a date — see SoccerMlsChart. Both
 * are module constants so they keep a stable identity across renders. */
const mlsXLabel = (x: string | number) => `${x} GP`;
const MLS_NOW_LABEL = 'played';

function MlsEloChart({
  chart, conference, clubs, tracked,
}: {
  chart: SoccerMlsChart;
  conference: 'East' | 'West';
  clubs: Set<string>;
  tracked: string[];
}) {
  // The history runs through the playoffs, so anything right of the last
  // regular-season match count is a playoff match — worth a rule, since
  // only the clubs still playing have a line out there.
  const playoffMarker = useMemo(
    () => ({ x: chart.season_matches, label: 'playoffs →' }),
    [chart.season_matches],
  );
  const series = Object.entries(chart.history)
    .filter(([team]) => clubs.has(team))
    .map(([team, points]) => ({ team, points: points as [number, number][] }));
  if (series.length === 0) return null;
  const projection = Object.entries(chart.projection)
    .filter(([team]) => clubs.has(team))
    .map(([team, p]) => ({
      team,
      points: p.points as [number, number, number, number][],
      samples: p.samples,
    }));

  return (
    <section className="mt-6">
      <h3 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        Elo Trend — {conference}ern Conference
      </h3>
      <div className="mt-3">
        <EloTrendChart
          series={series}
          projection={projection}
          highlight={4}
          xLabel={mlsXLabel}
          nowLabel={MLS_NOW_LABEL}
          pinned={tracked}
          marker={playoffMarker}
        />
      </div>
      <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        Each point is a club&apos;s Elo going into that match of the season, closing on
        its live rating as of the {data.run_date} run. The line carries on through the
        playoffs: past {chart.season_matches} GP every match is a playoff one, so only
        the clubs that qualified have a line there and it grows with each round they
        survive. The axis is matches played
        rather than dates, for a reason that is also a fact about the table: MLS
        clubs are up to three games apart, and the club sitting further left still
        has those games to play. It is also the only axis the projection can use
        honestly — MLS publishes no machine-readable fixture list, so the matches
        still to come have no dates to plot against.
      </p>
    </section>
  );
}

const MLS_ROUND_NAME: Record<SoccerMlsTie['round'], string> = {
  wild_card: 'Wild Card',
  round_one: 'Round One',
  conf_semi: 'Conference Semifinal',
  conf_final: 'Conference Final',
  cup: 'MLS Cup',
};

/** A followed club's line of the forecast, pulled out of the tables so it
 * can be read without finding the row: where it stands, who it plays
 * next, and how far the sims carry it. */
function MlsTrackedCard({
  club, forecast,
}: {
  club: SoccerMlsClub;
  forecast: SoccerMlsForecast;
}) {
  const po = forecast.playoffs;
  const ties = po?.conferences
    ? [...po.conferences[club.conference].ties, ...(po.cup ? [po.cup] : [])]
    : [];
  const mine = ties.filter((t) => t.teams.some((x) => x.team === club.team));
  const next = mine.find((t) => !t.winner);
  const last = [...mine].reverse().find((t) => t.winner);
  const seed = po?.conferences
    ? po.conferences[club.conference].seeds.indexOf(club.team) + 1 : 0;

  let line: string;
  if (club.playoff_status === 'champion') {
    line = 'MLS Cup champions.';
  } else if (club.playoff_status === 'missed') {
    line = 'Missed the playoffs.';
  } else if (club.playoff_status === 'eliminated' && last) {
    line = `Out in the ${MLS_ROUND_NAME[last.round]}, beaten by ${last.winner}.`;
  } else if (next) {
    const rival = next.teams.find((x) => x.team !== club.team)!;
    const home = next.teams[0].team === club.team;
    const p = next.advance.find((a) => a.team === club.team)?.p ?? 0;
    const score = next.series ? `, series ${home ? next.series[0] : next.series[1]}–${home ? next.series[1] : next.series[0]}` : '';
    line = `${MLS_ROUND_NAME[next.round]} v ${rival.team} (${home ? 'hosts' : 'away'}${score}) — ${fmtPct(p)} to go through.`;
  } else if (club.playoff_status === 'alive') {
    line = `${last ? `Won the ${MLS_ROUND_NAME[last.round]}; ` : ''}next opponent still to be decided.`;
  } else {
    line = `${club.points} pts from ${club.played}, ${fmtPct(club.p_playoffs)} to make the playoffs.`;
  }

  const odds: [string, number][] = [
    ['Conf Semi', club.p_conf_semi],
    ['Conf Final', club.p_conf_final],
    ['MLS Cup', club.p_conf_title],
    ['Champion', club.p_cup],
  ];
  return (
    <section
      className="mt-4 rounded-lg border p-3"
      style={{ borderColor: 'var(--th-accent)', background: 'var(--th-card)' }}
    >
      <div className="flex flex-wrap items-baseline gap-x-2 text-[13px]"
           style={{ color: 'var(--th-ink)' }}>
        <span style={{ color: 'var(--th-accent)' }}>★</span>
        <b>{club.team}</b>
        <span className="text-[12px]" style={{ color: 'var(--th-faint)' }}>
          {seed > 0 ? `${seed} seed · ` : ''}{club.conference} · Elo {Math.round(club.elo)}
        </span>
      </div>
      <p className="mt-1 text-[12.5px]" style={{ color: 'var(--th-ink)' }}>{line}</p>
      <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-[12px]">
        {odds.map(([label, p]) => (
          <span key={label} style={{ color: 'var(--th-muted)' }}>
            {label}{' '}
            <b className="tabular-nums" style={{ color: 'var(--th-ink)' }}>{fmtPct(p)}</b>
          </span>
        ))}
      </div>
    </section>
  );
}

function MlsForecastView({ forecast }: { forecast: SoccerMlsForecast }) {
  const clubs = forecast.clubs ?? [];
  const east = new Set(clubs.filter((c) => c.conference === 'East').map((c) => c.team));
  const west = new Set(clubs.filter((c) => c.conference === 'West').map((c) => c.team));
  const tracked = clubs.filter((c) => c.tracked);
  // Stable identity, so the charts do not rebuild their model per render.
  const trackedNames = useMemo(
    () => (forecast.clubs ?? []).filter((c) => c.tracked).map((c) => c.team),
    [forecast.clubs],
  );
  const po = forecast.playoffs;
  const inPlayoffs = Boolean(po?.conferences);
  return (
    <div>
      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        {inPlayoffs ? (
          <>
            {forecast.season} · regular season complete ·{' '}
            {po!.status === 'complete'
              ? `playoffs complete (${po!.matches_played} matches)`
              : `${po!.matches_played} playoff matches played`} ·{' '}
            {forecast.sims.toLocaleString()} simulations of what is left of the bracket,
            with every result already in kept as it went, rerun every day.
          </>
        ) : (
          <>
            {forecast.season} · {forecast.remaining_matches} regular-season matches left ·{' '}
            {forecast.sims.toLocaleString()} season simulations, each one carried through the
            full playoff bracket, rerun every day.
          </>
        )}
      </p>
      {po?.status === 'unparsed' && (
        <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
          The playoff matches in the results feed do not fit the bracket the final table
          implies{po.problems?.length ? ` (${po.problems[0]})` : ''}, so these odds
          simulate the whole bracket rather than conditioning on results so far.
        </p>
      )}
      {tracked.map((c) => (
        <MlsTrackedCard key={c.team} club={c} forecast={forecast} />
      ))}
      <MlsConferenceTable forecast={forecast} conference="East" />
      <MlsConferenceTable forecast={forecast} conference="West" />
      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>{simNote(forecast.sims)}</p>
      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        Seed is the expected finish within the conference; Playoffs = top 9; 1 seed =
        finishing top of the conference; Conf = winning the conference and reaching MLS
        Cup; Shield = the best regular-season record in the league. The bracket is
        simulated match by match — 8 hosts 9 in a single Wild Card match, Round One is a
        best-of-3 with the higher seed hosting games 1 and 3, and every round after that
        is one match at the higher seed&apos;s ground, with a drawn match going to a
        shootout. Click any header to re-sort.
      </p>
      {!inPlayoffs && (
      <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        MLS publishes no machine-readable fixture list, so the run-in is rebuilt from the
        league&apos;s format: the {forecast.schedule.intra_conference} conference fixtures
        left are exact (every club plays each rival home and away), while the{' '}
        {forecast.schedule.cross_conference} cross-conference ones are known only as
        per-club home and away counts — so each simulation draws its own valid pairing of
        them rather than every run sharing one invented schedule.
      </p>
      )}

      {forecast.chart && (
        <>
          <MlsEloChart chart={forecast.chart} conference="East" clubs={east}
                       tracked={trackedNames} />
          <MlsEloChart chart={forecast.chart} conference="West" clubs={west}
                       tracked={trackedNames} />
        </>
      )}

      {forecast.bracket && (
        <section id="mls-bracket" className="mt-8 scroll-mt-4">
          <h3 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
            MLS Cup Playoffs bracket
          </h3>
          <MlsBracket bracket={forecast.bracket} clubs={clubs} playoffs={po} />
        </section>
      )}
    </div>
  );
}

function ForecastTab() {
  // MLS is a pill here like any other league, but its forecast comes
  // from its own block rather than `futures` — different questions, and
  // so a different table (see MlsForecastView).
  const mls = data.mls_forecast?.clubs?.length ? data.mls_forecast : null;
  const leagueKeys = LEAGUE_ORDER.filter(
    (k) => (k === 'mls' ? mls !== null : Boolean(data.futures[k]?.clubs?.length)),
  );
  // The Champions League is a pill too, between the leagues it draws its
  // clubs from and MLS, which shares nothing with them.
  const ucl = data.ucl_forecast?.clubs?.length ? data.ucl_forecast : null;
  const keys = ucl
    ? [...leagueKeys.filter((k) => k !== 'mls'), UCL_KEY,
       ...leagueKeys.filter((k) => k === 'mls')]
    : leagueKeys;
  const [league, setLeague] = useState<string>(keys[0] ?? '');
  // `?league=` opens a league directly, and a `#fragment` is scrolled to
  // once that league has rendered — together they are what lets the home
  // page link straight to the MLS bracket. Read after mount, like `?tab=`,
  // so the default league still server-renders.
  useEffect(() => {
    const requested = new URLSearchParams(window.location.search).get('league');
    if (requested && keys.includes(requested)) setLeague(requested);
    const anchor = window.location.hash.slice(1);
    if (anchor) {
      requestAnimationFrame(() =>
        document.getElementById(anchor)?.scrollIntoView({ block: 'start' }));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  if (keys.length === 0) {
    return <Empty>No league has published fixtures to simulate yet.</Empty>;
  }

  if (league === UCL_KEY && ucl) {
    return (
      <div>
        <LeaguePills keys={keys} active={league} onSelect={setLeague} labelFor={leagueLabel} />
        <UclForecast forecast={ucl} />
      </div>
    );
  }

  if (league === 'mls' && mls) {
    return (
      <div>
        <LeaguePills keys={keys} active={league} onSelect={setLeague} labelFor={leagueLabel} />
        <MlsForecastView forecast={mls} />
      </div>
    );
  }

  const sim = data.futures[league];
  const clubs = sim.clubs ?? [];
  const history = data.elo_history?.[league];
  const projection = data.elo_projection?.[league];

  return (
    <div>
      <LeaguePills keys={keys} active={league} onSelect={setLeague} labelFor={leagueLabel} />
      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        {sim.season} · {sim.remaining_matches} matches left ·{' '}
        {sim.sims.toLocaleString()} season simulations, rerun every day.
      </p>
      <div className="mt-2">
        <SortableThemedTable
          columns={FORECAST_COLUMNS}
          rows={clubs.map((c, i) => ({
            key: c.team,
            cells: [
              i + 1,
              c.team,
              c.points,
              c.exp_points.toFixed(1),
              c.exp_position.toFixed(1),
              fmtPct(c.p_title),
              fmtPct(c.p_top4),
              fmtPct(c.p_uel),
              fmtPct(c.p_relegation),
            ],
            values: [
              i + 1,
              c.team,
              c.points,
              c.exp_points,
              c.exp_position,
              c.p_title,
              c.p_top4,
              c.p_uel,
              c.p_relegation,
            ],
          }))}
          note={
            <>
              Rest-of-season Monte Carlo: the remaining fixtures replayed{' '}
              {sim.sims.toLocaleString()} times with live in-sim Elo. Proj orders clubs by
              expected finishing position; Pts is points already banked; xPts / xPos are the
              expected final points and position. Title = 1st, UCL = top 4, UEL = 5th–6th,
              Rel = bottom 3. Click any header to re-sort.
            </>
          }
        />
      </div>

      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>{simNote(sim.sims)}</p>

      <ModelFeatures model={SOCCER_FEATURES} sims={sim.sims} />

      {history && (
        <section className="mt-8">
          <h3 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
            Elo Trend — {history.season}
          </h3>
          <div className="mt-3">
            <EloTrendChart
              series={Object.entries(history.clubs).map(([team, points]) => ({
                team,
                points: points as [string, number][],
              }))}
              projection={
                projection
                  ? Object.entries(projection.clubs).map(([team, points]) => ({
                      team,
                      points: points as [string, number, number, number][],
                      samples: projection.samples?.[team],
                    }))
                  : undefined
              }
            />
          </div>
          <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
            Each point is a club&apos;s pre-match Elo at that date; the last actual point is
            the live rating as of the {data.run_date} run, so the chart adjusts daily.
            {projection && (
              <>
                {' '}
                The projection is the same {projection.sims.toLocaleString()}-run
                rest-of-season simulation as the table above, read at checkpoint dates
                through the final matchday.
              </>
            )}
          </p>
        </section>
      )}
    </div>
  );
}

/** The Champions League's key among the forecast pills. Not a league
 * in `ratings`, so it carries its own label. */
const UCL_KEY = 'ucl';

function leagueLabel(key: string): string {
  if (key === UCL_KEY) return 'Champions League';
  return data.ratings[key]?.name ?? key;
}

function SlateTab() {
  if (data.slate.length === 0) {
    return <Empty>No fixtures on the {data.run_date} slate.</Empty>;
  }
  const byLeague = new Map<string, SoccerSlateRow[]>();
  for (const row of data.slate) {
    const list = byLeague.get(row.league) ?? [];
    list.push(row);
    byLeague.set(row.league, list);
  }
  const orderedKeys = LEAGUE_ORDER.filter((k) => byLeague.has(k));
  const slateMetrics: SoccerSlateMetric[] = data.slate_metrics ?? [];

  return (
    <div>
      {orderedKeys.map((key) => {
        const rows = byLeague.get(key)!;
        return (
          <section key={key} className="mt-6">
            <h3 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
              {leagueLabel(key)}
            </h3>
            <div className="mt-2 grid gap-2">
              {rows.map((r) => (
                <SlateMatchCard
                  key={`${r.home_team}-${r.away_team}-${r.date}`}
                  row={r}
                  metrics={slateMetrics}
                />
              ))}
            </div>
          </section>
        );
      })}
      <p className="mt-4 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        W/D/L comes from a random forest over the venue-adjusted Elo gap, squad-economics
        differentials, rolling xG and shots-on-target form, and the Understat advanced
        layer (xG/npxG for and against, attack-vs-defence splits, xG per shot, deep
        completions, PPDA, xPts, rest and congestion) — every one of them as a
        home-minus-away difference. The simulated score is a separate model: independent
        Poisson goal rates off the Elo expectancy, showing the likeliest scoreline that
        agrees with the pick. Open a match to see both sides of every difference.
      </p>
    </div>
  );
}

const RATINGS_COLUMNS = [
  { header: '#', numeric: true },
  { header: 'Club', strong: true },
  { header: 'Elo', strong: true, numeric: true },
  { header: 'Matches', numeric: true },
];

function RatingsTab() {
  const keys = LEAGUE_ORDER.filter((k) => data.ratings[k]?.clubs?.length);
  const [league, setLeague] = useState<string>(keys[0] ?? '');
  if (keys.length === 0) return <Empty>Awaiting the first daily run.</Empty>;

  const table = data.ratings[league];
  const sorted = [...table.clubs].sort((a, b) => b.elo - a.elo);

  return (
    <div>
      <LeaguePills
        keys={keys}
        active={league}
        onSelect={setLeague}
        labelFor={(k) => data.ratings[k].name}
      />
      <p className="mt-3 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        As of {table.asOfSeason} — {sorted.length} clubs.
      </p>
      <div className="mt-2">
        <SortableThemedTable
          columns={RATINGS_COLUMNS}
          rows={sorted.map((c, i) => ({
            key: c.team,
            cells: [i + 1, c.team, Math.round(c.elo), c.matches],
            values: [i + 1, c.team, c.elo, c.matches],
          }))}
        />
      </div>
    </div>
  );
}

export default function SoccerTabs() {
  const [tab, setTab] = useState<TabSlug>(TABS[0].slug);

  // Same `?tab=` convention as MlbTabs: read after mount so the default tab
  // still server-renders for crawlers and no-JS readers.
  useEffect(() => {
    const requested = new URLSearchParams(window.location.search).get('tab');
    const match = TABS.find((t) => t.slug === requested);
    if (match) setTab(match.slug);
  }, []);

  const select = (slug: TabSlug) => {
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

      {tab === 'rankings' && <RankingsTab />}
      {tab === 'forecast' && <ForecastTab />}
      {tab === 'slate' && <SlateTab />}
      {tab === 'ratings' && <RatingsTab />}
      {tab === 'womens-wc' && <WomensWorldCup />}
    </div>
  );
}
