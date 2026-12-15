/**
 * Frozen picks and accuracy for the 2027 Women's World Cup page
 * (/soccer/womens). Data: womens_wc_2027_frozen.json (soccer_women.model.freeze)
 * and womens_wc_2027_accuracy.json (soccer_women.model.grade).
 */
import ThemedTable from '@/app/components/ThemedTable';
import { DASH, fmtNum, fmtPct } from '@/app/lib/format';
import frozen from '@/public/data/soccer/womens_wc_2027_frozen.json';
import accuracy from '@/public/data/soccer/womens_wc_2027_accuracy.json';

interface FrozenMatch {
  match: number;
  group: string;
  date: string;
  home: string;
  away: string;
  p_home: number;
  p_draw: number;
  p_away: number;
}

interface FrozenTeam {
  team: string;
  p_champion: number;
}

interface Snapshot {
  label: string;
  frozenAt: string;
  data_through: string;
  teams: FrozenTeam[];
  group_matches: FrozenMatch[];
}

interface GradedMatch {
  date: string;
  stage: string;
  home: string;
  away: string;
  score: string;
  p_home: number;
  p_draw: number;
  p_away: number;
  pick_correct: boolean;
  log_loss: number;
}

interface GradedSnapshot {
  label: string;
  frozenAt: string;
  summary: { n: number; pick_rate: number; log_loss: number; brier: number; naive_log_loss: number } | null;
  champion: { team: string; p_champion: number | null; market_espn: number | null; market_kalshi: number | null } | null;
  matches: GradedMatch[];
}

const PLAYOFF_LABEL: Record<string, string> = {
  PO1: 'Austria / El Salvador',
  PO2: 'Venezuela / South Africa',
  PO3: 'Haiti / Ghana',
};
const side = (n: string) => PLAYOFF_LABEL[n] ?? n;

const snapshots = frozen.snapshots as Snapshot[];
const graded = accuracy.snapshots as GradedSnapshot[];

function Heading({ children }: { children: React.ReactNode }) {
  return (
    <h3 className="pixel m-0 text-[11px]" style={{ color: 'var(--th-ink)' }}>
      {children}
    </h3>
  );
}

export function FrozenPicks() {
  const snap = snapshots[snapshots.length - 1];
  if (!snap) return null;
  return (
    <section>
      <Heading>FROZEN PICKS · {snap.label.toUpperCase()}</Heading>
      <div className="mt-3">
        <ThemedTable
          columns={[
            { header: '#' },
            { header: 'Date' },
            { header: 'Grp' },
            { header: 'Match', strong: true },
            { header: 'Win' },
            { header: 'Draw' },
            { header: 'Loss' },
          ]}
          rows={snap.group_matches.map((m) => ({
            key: String(m.match),
            cells: [m.match, m.date.slice(5), m.group, `${side(m.home)} v ${side(m.away)}`,
              fmtPct(m.p_home), fmtPct(m.p_draw), fmtPct(m.p_away)],
          }))}
          note={`Frozen ${snap.frozenAt.slice(0, 10)} on results through ${snap.data_through}. Never updated. Snapshots: ${snapshots.map((s) => s.label).join(', ')}.`}
        />
      </div>
    </section>
  );
}

export function Accuracy() {
  const anyPlayed = graded.some((g) => g.summary);
  return (
    <section>
      <Heading>ACCURACY</Heading>
      {!anyPlayed ? (
        <p className="mt-3 text-[14px]" style={{ color: 'var(--th-muted)' }}>
          Graded from the opener on 24 June 2027.
        </p>
      ) : (
        <div className="mt-3 space-y-6">
          <ThemedTable
            columns={[
              { header: 'Snapshot', strong: true },
              { header: 'Matches' },
              { header: 'Picks right' },
              { header: 'Log loss' },
              { header: 'Naive' },
              { header: 'Champion' },
            ]}
            rows={graded.map((g) => ({
              key: g.label,
              cells: [
                g.label,
                g.summary?.n ?? 0,
                fmtPct(g.summary?.pick_rate),
                fmtNum(g.summary?.log_loss),
                fmtNum(g.summary?.naive_log_loss),
                g.champion ? `${g.champion.team} ${fmtPct(g.champion.p_champion)}` : DASH,
              ],
            }))}
            note="Log loss on win/draw/loss (lower is better; naive = 1/3 each). Scores include extra time."
          />
          <ThemedTable
            columns={[
              { header: 'Date' },
              { header: 'Match', strong: true },
              { header: 'Score' },
              { header: 'Win' },
              { header: 'Draw' },
              { header: 'Loss' },
              { header: 'Pick' },
            ]}
            rows={[...graded[graded.length - 1].matches].reverse().map((m) => ({
              key: `${m.date}-${m.home}`,
              cells: [m.date.slice(5), `${m.home} v ${m.away}`, m.score, fmtPct(m.p_home),
                fmtPct(m.p_draw), fmtPct(m.p_away), m.pick_correct ? '✓' : '✗'],
            }))}
            note={`Graded against the ${graded[graded.length - 1].label} snapshot.`}
          />
        </div>
      )}
    </section>
  );
}
