'use client';

/**
 * 2027 Women's World Cup (Brazil) forecast tab on the soccer page.
 * Data: public/data/soccer/womens_wc_2027.json, written by
 * `python -m soccer_women.model.simulate`.
 */
import Link from 'next/link';
import { useState } from 'react';
import SortableThemedTable from '@/app/components/SortableThemedTable';
import ThemedTable from '@/app/components/ThemedTable';
import { DASH, fmtPct } from '@/app/lib/format';
import wc from '@/public/data/soccer/womens_wc_2027.json';

interface WcTeam {
  team: string;
  group: string;
  playoff_slot: string | null;
  elo: number;
  matches: number;
  provisional: boolean;
  recent_matches: number;
  fifa_rank: number | null;
  market_espn: number | null;
  market_kalshi: number | null;
  p_qualify: number;
  p_group_win: number;
  p_r16: number;
  p_qf: number;
  p_sf: number;
  p_final: number;
  p_champion: number;
}

interface WcMatch {
  match: number;
  group: string;
  date: string;
  home: string;
  away: string;
  city: string;
  p_home: number;
  p_draw: number;
  p_away: number;
}

const teams = wc.teams as WcTeam[];
const matches = wc.group_matches as WcMatch[];
const GROUPS = 'ABCDEFGH'.split('');
const PLAYOFF_LABEL: Record<string, string> = {
  PO1: 'Austria / El Salvador',
  PO2: 'Venezuela / South Africa',
  PO3: 'Haiti / Ghana',
};

function teamLabel(t: WcTeam) {
  return (
    <span>
      {t.team}
      {t.provisional && (
        <span
          className="ml-1.5 rounded px-1 py-0.5 text-[10px] font-semibold uppercase"
          style={{ background: 'var(--th-border)', color: 'var(--th-muted)' }}
          title="Fewer than 15 rated matches"
        >
          provisional
        </span>
      )}
      {!t.provisional && t.recent_matches < 12 && (
        <span
          className="ml-1.5 rounded px-1 py-0.5 text-[10px] font-semibold uppercase"
          style={{ background: 'var(--th-border)', color: 'var(--th-muted)' }}
          title={`Only ${t.recent_matches} rated matches in the last two years`}
        >
          sparse
        </span>
      )}
      {t.playoff_slot && (
        <span className="ml-1.5 text-[11px]" style={{ color: 'var(--th-muted)' }}>
          (play-off, {fmtPct(t.p_qualify)} to qualify)
        </span>
      )}
    </span>
  );
}

const ODDS_COLUMNS = [
  { header: 'Team', strong: true },
  { header: 'Grp' },
  { header: 'Elo', numeric: true },
  { header: 'FIFA', numeric: true },
  { header: 'R16', numeric: true },
  { header: 'QF', numeric: true },
  { header: 'SF', numeric: true },
  { header: 'Final', numeric: true },
  { header: 'Win', strong: true, numeric: true },
  { header: 'Book', numeric: true },
  { header: 'Kalshi', numeric: true },
];

function TitleOdds() {
  return (
    <SortableThemedTable
      columns={ODDS_COLUMNS}
      rows={teams.map((t) => ({
        key: t.team,
        cells: [
          teamLabel(t),
          t.group,
          Math.round(t.elo),
          t.fifa_rank ?? DASH,
          fmtPct(t.p_r16),
          fmtPct(t.p_qf),
          fmtPct(t.p_sf),
          fmtPct(t.p_final),
          fmtPct(t.p_champion),
          fmtPct(t.market_espn),
          fmtPct(t.market_kalshi),
        ],
        values: [
          t.team, t.group, t.elo, t.fifa_rank, t.p_r16, t.p_qf, t.p_sf,
          t.p_final, t.p_champion, t.market_espn, t.market_kalshi,
        ],
      }))}
      note={
        <>
          {wc.sims.toLocaleString()} sims, results through {wc.data_through}. FIFA rank:{' '}
          {wc.fifa_release} release. Book: ESPN post-draw line, vig included. Brazil plays
          every match at home.
        </>
      }
    />
  );
}

function side(name: string) {
  return PLAYOFF_LABEL[name] ?? name;
}

function GroupMatches() {
  const [group, setGroup] = useState('A');
  const rows = matches.filter((m) => m.group === group);
  return (
    <div>
      <div className="flex flex-wrap gap-1.5">
        {GROUPS.map((g) => (
          <button
            key={g}
            onClick={() => setGroup(g)}
            aria-pressed={g === group}
            className="rounded-md px-2.5 py-1 text-[13px]"
            style={
              g === group
                ? { background: 'var(--sport-accent)', color: 'var(--sport-accent-ink)' }
                : { color: 'var(--th-muted)' }
            }
          >
            {g}
          </button>
        ))}
      </div>
      <div className="mt-3">
        <ThemedTable
          columns={[
            { header: '#' },
            { header: 'Date' },
            { header: 'Match', strong: true },
            { header: 'City' },
            { header: 'Win' },
            { header: 'Draw' },
            { header: 'Loss' },
          ]}
          rows={rows.map((m) => ({
            key: String(m.match),
            cells: [
              m.match,
              m.date.slice(5),
              `${side(m.home)} v ${side(m.away)}`,
              m.city,
              fmtPct(m.p_home),
              fmtPct(m.p_draw),
              fmtPct(m.p_away),
            ],
          }))}
          note="Win / loss are for the first-named team."
        />
      </div>
    </div>
  );
}

export default function WomensWorldCup({ showPageLink = true }: { showPageLink?: boolean }) {
  return (
    <div className="mt-6 space-y-8">
      <section>
        <h3 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
          2027 WOMEN&apos;S WORLD CUP · BRAZIL · 24 JUN – 25 JUL
        </h3>
        {showPageLink && (
          <p className="mt-1 text-[13px]">
            <Link href="/soccer/womens" style={{ color: 'var(--th-ink)' }}>
              Frozen picks and accuracy →
            </Link>
          </p>
        )}
        <div className="mt-3">
          <TitleOdds />
        </div>
      </section>
      <section>
        <h3 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
          GROUP MATCHES
        </h3>
        <div className="mt-3">
          <GroupMatches />
        </div>
      </section>
    </div>
  );
}
