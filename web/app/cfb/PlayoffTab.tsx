'use client';

/**
 * The 12-team College Football Playoff under two different fields.
 *
 * The model does not pick the field — that is a committee's ranking and
 * inventing one would put a made-up number beside the honest ones. So
 * the field comes from a stated source and the model does the part it
 * can: given these twelve, how far does each get. The toggle switches
 * the source:
 *
 * - **Committee** — the latest selection committee ranking, run through
 *   the real rule (five highest-ranked conference champions in, then the
 *   best of the rest, seeded in ranking order).
 * - **My Elo** — the top twelve by this site's ratings, with the four
 *   power-conference champions and the best team from outside those
 *   conferences guaranteed a place. Seeded by Elo.
 *
 * Both lean on a projected conference champion until the title games
 * are played, and each entry says how likely that projection is.
 */
import { useState } from 'react';
import { fmtPct } from '@/app/lib/format';
import type { CfbPlayoff, CfbPlayoffBracket, CfbPlayoffEntry } from '@/app/lib/cfb';

type Kind = 'committee' | 'elo';

const KIND_LABEL: Record<Kind, string> = {
  committee: 'Committee ranking',
  elo: 'My Elo top 12',
};

const BID_LABEL: Record<CfbPlayoffEntry['bid'], string> = {
  auto: 'Champion',
  at_large: 'At-large',
  power_champion: 'Power champion',
  top_non_power: 'Top non-power',
};

function record(e: CfbPlayoffEntry): string {
  return e.wins == null || e.losses == null ? '' : `${e.wins}-${e.losses}`;
}

function TeamRow({
  entry, right, faint,
}: {
  entry: CfbPlayoffEntry;
  right: string;
  faint?: string;
}) {
  return (
    <div className="flex items-baseline gap-1.5 text-[12.5px]" style={{ color: 'var(--th-ink)' }}>
      <span className="w-4 text-[10px] tabular-nums" style={{ color: 'var(--th-faint)' }}>
        {entry.seed}
      </span>
      <span className="font-semibold">{entry.team}</span>
      <span className="text-[11px]" style={{ color: 'var(--th-faint)' }}>
        {[record(entry), faint].filter(Boolean).join(' · ')}
      </span>
      <span className="ml-auto text-[11.5px] tabular-nums" style={{ color: 'var(--th-muted)' }}>
        {right}
      </span>
    </div>
  );
}

/** One quarterfinal: the seed with the bye, and the on-campus first-round
 * game whose winner it plays. */
function Pod({ bracket, index }: { bracket: CfbPlayoffBracket; index: number }) {
  const game = bracket.first_round[index];
  const bySeed = new Map(bracket.field.map((f) => [f.seed, f]));
  const bye = bySeed.get(game.winner_meets_seed)!;
  const host = bySeed.get(game.high_seed)!;
  const visitor = bySeed.get(game.low_seed)!;
  return (
    <div className="rounded border p-2"
         style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)' }}>
      <div className="mb-1 text-[10px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>
        Quarterfinal · neutral site
      </div>
      <TeamRow entry={bye} faint="bye" right={`${fmtPct(bye.p_semifinal)} to win it`} />
      <div className="mt-1.5 rounded border border-dashed p-1.5"
           style={{ borderColor: 'var(--th-border)' }}>
        <div className="mb-1 text-[10px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>
          First round · at {host.team}
        </div>
        <div className="grid gap-1">
          <TeamRow entry={host} right={fmtPct(game.p_high)} />
          <TeamRow entry={visitor} right={fmtPct(1 - game.p_high)} />
        </div>
      </div>
    </div>
  );
}

export default function PlayoffTab({ playoff }: { playoff: CfbPlayoff }) {
  const kinds = (['committee', 'elo'] as const).filter((k) => playoff.brackets[k]);
  const [kind, setKind] = useState<Kind>(kinds[0]);
  const bracket = playoff.brackets[kind]!;
  const ranking = playoff.committee_ranking;
  const projected = bracket.field.filter((f) => f.champion_of && (f.p_champion ?? 0) < 1);
  const byTitle = [...bracket.field].sort((a, b) => b.p_title - a.p_title);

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
              {KIND_LABEL[k]}
            </button>
          );
        })}
      </div>

      <p className="mt-3 text-[13px]" style={{ color: 'var(--th-muted)' }}>
        {kind === 'committee' ? (
          <>
            The field the selection committee&apos;s ranking implies
            {ranking?.release ? ` (${ranking.label ?? 'latest ranking'}, ${ranking.release})` : ''}:
            the five highest-ranked conference champions, then the highest-ranked teams
            left, seeded in ranking order.
          </>
        ) : (
          <>
            The field this site&apos;s ratings would pick, ignoring the committee: the top
            twelve by Elo, with the four power-conference champions and the highest-rated
            team from outside those conferences guaranteed a place. Seeded by Elo.
          </>
        )}{' '}
        Title favourite: <b style={{ color: 'var(--th-ink)' }}>{bracket.favourite.team}</b>{' '}
        {fmtPct(bracket.favourite.p_title)}.
      </p>

      <div className="mt-3 grid items-start gap-3 sm:grid-cols-2">
        {[0, 1].map((half) => (
          <div key={half} className="rounded-lg border p-2" style={{ borderColor: 'var(--th-border)' }}>
            <div className="mb-2 text-[10px] uppercase tracking-wide" style={{ color: 'var(--th-faint)' }}>
              Semifinal {half + 1} · winners of these two meet
            </div>
            <div className="grid gap-2">
              <Pod bracket={bracket} index={2 * half} />
              <Pod bracket={bracket} index={2 * half + 1} />
            </div>
          </div>
        ))}
      </div>

      <h3 className="pixel mb-2 mt-6 text-[11px]" style={{ color: 'var(--th-ink)' }}>
        How far each side gets
      </h3>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-[12.5px]">
          <thead>
            <tr style={{ color: 'var(--th-muted)' }}>
              {['Seed', 'Team', 'In as', 'Elo rank', 'Quarterfinal', 'Semifinal', 'Final', 'Champion']
                .map((h, i) => (
                  <th key={h} className={`px-2 py-1 font-semibold ${i < 3 ? 'text-left' : 'text-right'}`}>
                    {h}
                  </th>
                ))}
            </tr>
          </thead>
          <tbody>
            {byTitle.map((f) => (
              <tr key={f.team} style={{ borderTop: '1px solid var(--th-border)', color: 'var(--th-ink)' }}>
                <td className="px-2 py-1 tabular-nums">{f.seed}</td>
                <td className="px-2 py-1">
                  <b>{f.team}</b>{' '}
                  <span style={{ color: 'var(--th-faint)' }}>
                    {[f.conference, record(f)].filter(Boolean).join(' · ')}
                  </span>
                </td>
                <td className="px-2 py-1" style={{ color: 'var(--th-muted)' }}>
                  {BID_LABEL[f.bid]}
                  {f.champion_of && (f.p_champion ?? 0) < 1 ? '*' : ''}
                  {f.committee_rank ? ` · CFP ${f.committee_rank}` : ''}
                </td>
                <td className="px-2 py-1 text-right tabular-nums">{f.elo_rank ?? '—'}</td>
                <td className="px-2 py-1 text-right tabular-nums">{fmtPct(f.p_quarterfinal)}</td>
                <td className="px-2 py-1 text-right tabular-nums">{fmtPct(f.p_semifinal)}</td>
                <td className="px-2 py-1 text-right tabular-nums">{fmtPct(f.p_final)}</td>
                <td className="px-2 py-1 text-right font-semibold tabular-nums">{fmtPct(f.p_title)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {bracket.first_out.length > 0 && (
        <p className="mt-3 text-[12.5px]" style={{ color: 'var(--th-muted)' }}>
          First out: {bracket.first_out.map((t) => `${t.team} (Elo #${t.elo_rank ?? '—'})`).join(', ')}.
        </p>
      )}

      <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
        {projected.length > 0 && (
          <>
            * Conference champion is a projection until the title game is played:{' '}
            {projected.map((f) => `${f.team} ${fmtPct(f.p_champion ?? 0)} to win the ${f.champion_of}`).join(', ')}.
            A different champion changes the field.{' '}
          </>
        )}
        Seeds 1–4 have a bye; 5–8 host 9–12 on campus and every later round is at a neutral
        site. With the field fixed each game is a single Elo win probability, so these odds
        are computed exactly from today&apos;s ratings rather than simulated.
        {kind === 'committee' && ranking?.release
          ? ' The committee ranking is entered by hand and updates when a new one is released.'
          : ''}
      </p>
    </div>
  );
}
