/**
 * Every team's Elo, grouped by league, for /ratings. Read at build time from
 * the same `latest.json` files the sport pages use, and cut down to what the
 * chart draws, so the browser never downloads the full files.
 */
import cfb from '@/public/data/cfb/latest.json';
import mlb from '@/public/data/mlb/latest.json';
import nba from '@/public/data/nba/latest.json';
import nfl from '@/public/data/nfl/latest.json';
import soccer from '@/public/data/soccer/latest.json';
import logos from './teamLogos.json';

export interface RatedTeam {
  name: string;
  abbr: string;
  logo: string | null;
  now: number;
  /** Season average; null where the site keeps no rating history. */
  avg: number | null;
}
export interface RatedGroup { name: string; teams: RatedTeam[]; color?: string }
export interface RatedView { slug: string; label: string; groups: RatedGroup[] }
export interface RatedSport {
  slug: string;
  label: string;
  asOf: string | null;
  note: string;
  /** More than one where a league splits into both conferences and divisions. */
  views: RatedView[];
}

type Point = [string, number];
type Logo = { abbr: string; logo: string };
const DAY = 86_400_000;
const COLORS: Record<string, string> = {
  epl: '#1f6f8b', la_liga: '#8e3bb5', bundesliga: '#2f7d32', serie_a: '#1b7fb0', ligue_1: '#c2601f',
};
/** ESPN resizes on request: about 5 KB a logo instead of 40. */
const small = (url: string) => url.replace('.com/i/', '.com/combiner/i?img=/i/') + '&w=80&h=80';

/**
 * Average over days, not over games: each rating counts for as long as it
 * stood. A side that plays twice a week then weighs no more than one that
 * had a fortnight off.
 */
function dailyAverage(points: Point[] | undefined, end: string | null): number | null {
  if (!points?.length) return null;
  let sum = 0;
  let days = 0;
  points.forEach(([date, elo], i) => {
    const until = points[i + 1]?.[0] ?? end ?? date;
    const held = Math.max(0, (Date.parse(until) - Date.parse(date)) / DAY);
    sum += elo * held;
    days += held;
  });
  return days > 0 ? sum / days : points[points.length - 1][1];
}

function team(sport: keyof typeof logos, name: string, now: number, points?: Point[], end: string | null = null): RatedTeam {
  const found = (logos[sport] as Record<string, Logo>)[name];
  const avg = dailyAverage(points, end);
  return {
    name,
    abbr: found?.abbr ?? name.replace(/[^A-Za-z ]/g, '').trim().slice(0, 3).toUpperCase(),
    logo: found ? small(found.logo) : null,
    now: Math.round(now),
    avg: avg === null ? null : Math.round(avg),
  };
}

function groupBy<T>(rows: T[], key: (r: T) => string, make: (r: T) => RatedTeam, order?: string[]): RatedGroup[] {
  const out = new Map<string, RatedTeam[]>();
  for (const r of rows) out.set(key(r), [...(out.get(key(r)) ?? []), make(r)]);
  const groups = [...out].map(([name, teams]) => ({ name, teams }));
  const mean = (g: RatedGroup) => g.teams.reduce((s, t) => s + t.now, 0) / g.teams.length;
  return order
    ? groups.sort((a, b) => order.indexOf(a.name) - order.indexOf(b.name))
    : groups.sort((a, b) => Number(a.name === 'Ind.') - Number(b.name === 'Ind.') || mean(b) - mean(a));
}

interface Club { team: string; elo: number }
interface SoccerFile {
  run_date: string;
  ratings: Record<string, { name: string; clubs: Club[] }>;
  elo_history: Record<string, { clubs: Record<string, Point[]> }>;
}

export function getRatings(): RatedSport[] {
  const s = soccer as unknown as SoccerFile;
  const league = (key: string): RatedGroup => ({
    name: s.ratings[key].name,
    color: COLORS[key],
    teams: s.ratings[key].clubs.map((c) => team('soccer', c.team, c.elo, s.elo_history[key]?.clubs[c.team], s.run_date)),
  });
  const top5 = ['epl', 'la_liga', 'bundesliga', 'serie_a', 'ligue_1'].filter((k) => s.ratings[k]).map(league);

  const nflHistory = nfl.elo_history.teams as unknown as Record<string, Point[]>;
  const nflTeam = (r: (typeof nfl.ratings)[number]) => team('nfl', r.name, r.elo, nflHistory[r.team], nfl.run_date);
  const nbaHistory = nba.elo_history as unknown as Record<string, Point[]>;
  const nbaTeam = (r: (typeof nba.ratings)[number]) => team('nba', r.team, r.elo, nbaHistory[r.abbr], nba.run_date);
  const cfbHistory = cfb.elo_history.teams as unknown as Record<string, Point[]>;
  const mlbTeam = (r: (typeof mlb.futures)[number]) => team('mlb', r.name, r.elo);

  return [
    {
      slug: 'europe', label: '⚽ Europe', asOf: s.run_date,
      note: 'All five leagues share one scale, tied together by Champions, Europa and Conference League games.',
      views: [{ slug: 'league', label: 'League', groups: top5 }],
    },
    {
      slug: 'nfl', label: '🏈 NFL', asOf: nfl.run_date,
      note: 'The rating alone. Our NFL win odds also use efficiency and starter grades.',
      views: [
        { slug: 'division', label: 'Division', groups: groupBy(nfl.ratings, (r) => r.division, nflTeam,
          ['AFC East', 'AFC North', 'AFC South', 'AFC West', 'NFC East', 'NFC North', 'NFC South', 'NFC West']) },
        { slug: 'conference', label: 'Conference', groups: groupBy(nfl.ratings, (r) => r.conference, nflTeam, ['AFC', 'NFC']) },
      ],
    },
    {
      slug: 'nba', label: '🏀 NBA', asOf: nba.run_date,
      note: 'The rating alone. Our NBA win odds also use efficiency and who is available.',
      views: [
        { slug: 'conference', label: 'Conference', groups: groupBy(nba.ratings, (r) => r.conference, nbaTeam, ['East', 'West']) },
        { slug: 'division', label: 'Division', groups: groupBy(nba.ratings, (r) => r.division, nbaTeam) },
      ],
    },
    {
      slug: 'cfb', label: '🎓 CFB', asOf: cfb.run_date,
      note: 'Conferences run from the highest average to the lowest, with the independents last.',
      views: [{ slug: 'conference', label: 'Conference', groups: groupBy(cfb.ratings, (r) => r.conference_short,
        (r) => team('cfb', r.team, r.elo, cfbHistory[r.team], cfb.run_date)) }],
    },
    {
      slug: 'mls', label: '⚽ MLS', asOf: s.run_date,
      note: 'MLS has its own scale. Its clubs never play the European leagues, so the numbers do not compare.',
      views: s.ratings.mls ? [{ slug: 'league', label: 'League', groups: [league('mls')] }] : [],
    },
    {
      slug: 'mlb', label: '⚾ MLB', asOf: mlb.date ?? mlb.generated_at?.slice(0, 10) ?? null,
      note: 'Off-season: these are the latest ratings the site holds. No season average is kept for MLB.',
      views: [
        { slug: 'division', label: 'Division', groups: groupBy(mlb.futures, (r) => r.division, mlbTeam,
          ['AL East', 'AL Central', 'AL West', 'NL East', 'NL Central', 'NL West']) },
        { slug: 'league', label: 'League', groups: groupBy(mlb.futures, (r) => r.division.slice(0, 2), mlbTeam, ['AL', 'NL']) },
      ],
    },
  ].filter((x) => x.views.length && x.views[0].groups.length);
}
