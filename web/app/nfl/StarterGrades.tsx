'use client';

/**
 * Every expected starter on each playoff contender, graded and laid out by
 * unit. Data: `public/data/nfl/starter_grades.json`, written by
 * `NFL/daily/playoff_grades.py`. How the grades work: docs/PLAYER_GRADES.md.
 */
import { useState } from 'react';
import SortableThemedTable from '@/app/components/SortableThemedTable';
import { fmtPct } from '@/app/lib/format';
import raw from '@/public/data/nfl/starter_grades.json';

interface Player { unit: string; name: string; status: string; grade: number }
interface Team {
  team: string; name: string; p_playoffs: number; week: number; opponent: string; home: boolean;
  qb: number; rest: number; line: number; weak: number; stars: number; players: Player[];
}
const data = raw as { as_of: string; weak_below: number; star_from: number; teams: Team[] };

const LABEL: Record<string, string> = {
  QB: 'QB', RB: 'RB', WR: 'WR', TE: 'TE', OL: 'Line', FRONT: 'Front', LB: 'LB', DB: 'DB',
};
const SIDES: { title: string; rows: string[][] }[] = [
  { title: 'Offense', rows: [['QB', 'RB'], ['WR', 'TE'], ['OL']] },
  { title: 'Defense', rows: [['FRONT'], ['LB'], ['DB']] },
];

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;
// Rounded down, so a 54.9 never reads as 55 while marked weak.
const whole = (g: number) => Math.floor(g);
const odds = (p: number) => (p > 0.99 ? '99%+' : fmtPct(p));

function tone(grade: number): React.CSSProperties {
  if (grade < data.weak_below) return { background: '#b91c1c', color: '#fff', borderColor: '#b91c1c' };
  if (grade >= data.star_from) return { background: '#ffd23f', color: '#0f172a', borderColor: '#ffd23f' };
  return { background: 'var(--th-card)', color: 'var(--th-ink)', borderColor: 'var(--th-border)' };
}

function Tile({ p }: { p: Player }) {
  return (
    <div className="rounded-md border px-2 py-1.5 text-[12px] leading-tight" style={tone(p.grade)}>
      <div className="text-[20px] font-bold leading-none">{whole(p.grade)}</div>
      <div className="mt-1">{p.name}</div>
      <div className="font-semibold">{LABEL[p.unit]}{p.status === 'fill-in' ? ' · fill-in' : ''}</div>
    </div>
  );
}

export default function StarterGrades() {
  const [pick, setPick] = useState(data.teams[0]?.team);
  const t = data.teams.find((x) => x.team === pick);
  if (!t) return null;
  const out = t.players.filter((p) => p.status === 'out');

  return (
    <div className="mt-4">
      <p className="text-[14px]" style={{ color: 'var(--th-muted)' }}>
        65 is an average starter at the position since 2018.{' '}
        <span className="rounded-sm px-1.5 font-semibold" style={tone(data.star_from)}>{data.star_from}+</span>{' '}
        is a star, about 1 in 12 starters.{' '}
        <span className="rounded-sm px-1.5 font-semibold" style={tone(0)}>Under {data.weak_below}</span>{' '}
        is a weak spot, about 1 in 6. Our win odds use the quarterback grade and the average of the other 21. Updated {data.as_of}.
      </p>

      <label htmlFor="starter-team" className="mt-4 block text-[14px] font-semibold">Team</label>
      <select
        id="starter-team"
        value={pick}
        onChange={(e) => setPick(e.target.value)}
        className="mt-1 min-h-[44px] w-full max-w-xs rounded-md border px-3 text-[16px]"
        style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)', color: 'var(--th-ink)' }}
      >
        {data.teams.map((x) => <option key={x.team} value={x.team}>{x.name}</option>)}
      </select>

      <p className="mt-3 text-[14px]">
        Week {t.week} {t.home ? 'vs' : 'at'} {t.opponent}. Quarterback {whole(t.qb)}. The other 21 average{' '}
        {t.rest.toFixed(1)}, with {plural(t.weak, 'weak spot')} and {plural(t.stars, 'star')}.
      </p>
      <p className="mt-1 text-[14px]">
        {out.length
          ? `Out: ${out.map((p) => `${p.name} (${LABEL[p.unit]}, ${whole(p.grade)})`).join(', ')}.`
          : 'No recent starter is listed out.'}
      </p>

      <div className="mt-4 grid gap-6 lg:grid-cols-2">
        {SIDES.map((side) => (
          <section key={side.title}>
            <h3 className="m-0 mb-2 text-[16px] font-semibold">{side.title}</h3>
            {side.rows.map((units) => (
              <div key={units.join()} className="mb-2 grid grid-cols-3 gap-2 sm:grid-cols-5">
                {units.flatMap((u) => t.players.filter((p) => p.unit === u && p.status !== 'out'))
                  .map((p) => <Tile key={p.unit + p.name} p={p} />)}
              </div>
            ))}
          </section>
        ))}
      </div>

      <h3 className="m-0 mb-2 mt-6 text-[16px] font-semibold">All contenders</h3>
      <SortableThemedTable
        columns={[
          { header: 'Team', strong: true }, { header: 'Playoffs', numeric: true }, { header: 'QB', numeric: true },
          { header: 'Other 21', numeric: true }, { header: 'Line', numeric: true },
          { header: 'Weak', numeric: true }, { header: 'Stars', numeric: true },
        ]}
        rows={data.teams.map((x) => ({
          key: x.team,
          cells: [x.name, odds(x.p_playoffs), whole(x.qb), x.rest.toFixed(1), x.line.toFixed(1), x.weak, x.stars],
          values: [x.name, x.p_playoffs, x.qb, x.rest, x.line, x.weak, x.stars],
        }))}
        note="Weak and Stars leave out the quarterback. Single-lineman grades are the least certain: public stats only show how the whole line did."
      />
    </div>
  );
}
