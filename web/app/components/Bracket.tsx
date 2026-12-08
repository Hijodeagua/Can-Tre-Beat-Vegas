import type { CSSProperties, ReactNode } from 'react';

/**
 * A knockout bracket drawn as one: rounds left to right, a card per game,
 * and lines from each game to the one its winner plays in.
 *
 * Every bracket on the site is this component — the College Football
 * Playoff, the MLS Cup Playoffs, the Champions League knockout rounds and
 * the NBA Cup — so they read the same way: a row is a side, the bar
 * behind it and the figure at its right edge are that side's chance of
 * winning *that game*, and a played game swaps the chances for the score.
 * A game whose sides are not settled yet lists the sides most likely to
 * be in it on a shaded ground, so a later round is never an empty box.
 *
 * The component knows nothing about any sport. A caller turns its data
 * into rounds of games and passes the labels; the layout only needs each
 * round to have as many games as the one before it (every game feeds one
 * game, as a first round with byes does) or half as many (two feed one).
 * A `null` game leaves its slot empty, which is how a round that only
 * some sides play — a wild-card game — is drawn.
 *
 * On a narrow screen the tree keeps its shape and scrolls sideways, a
 * round snapping into place at a time, rather than collapsing into a
 * list: the shape is the information.
 */

export interface BracketRow {
  /** Defaults to the name; set it when a name can repeat within a game. */
  key?: string;
  seed?: number | string | null;
  name: string;
  /** Faint text after the name: a record, "bye". */
  meta?: string;
  /** A second, faint line under the name. */
  sub?: string;
  /** The figure at the right edge, already formatted: "80%", "24". */
  value?: string;
  /** 0–1, drawn as the bar behind the row. Omit for a played game. */
  p?: number | null;
  /**
   * `win` and `out` are a decided game. `maybe` is a side that could be
   * in this game but is not yet: it is drawn on a shaded ground.
   */
  state?: 'win' | 'out' | 'maybe';
  /** Marks a followed side. */
  star?: boolean;
}

export interface BracketGame {
  key: string;
  /** The small line above the rows: "Peach Bowl · Jan 1". */
  title?: string;
  /** Right of the title: "Final", "Series 1–1". */
  status?: string;
  rows: BracketRow[];
  /** A heavier rule above the row at this index: the two sides of a game
   * when either side is more than one row. */
  splitAt?: number;
  /** Faint lines under the rows: the games played, or a note. */
  lines?: string[];
  /** Draws the card in the accent: a followed side is in it. */
  highlight?: boolean;
}

export interface BracketRound {
  key: string;
  title: string;
  /** Under the title: dates, the format, what the figures mean. */
  subtitle?: string;
  /** Games top to bottom, in bracket order; `null` leaves a slot empty. */
  games: (BracketGame | null)[];
  /** A slimmer column, for a round only one or two sides play: a
   * wild-card game should not cost a phone a whole screen of the tree. */
  narrow?: boolean;
}

function Row({ row, first, split }: { row: BracketRow; first: boolean; split: boolean }) {
  const win = row.state === 'win';
  const out = row.state === 'out';
  const maybe = row.state === 'maybe';
  const fill = win ? 1 : row.p;
  return (
    <div
      className="relative flex items-center gap-1.5 px-2.5 py-[5px]"
      style={{
        minHeight: 29,
        background: maybe ? 'var(--th-inset)' : undefined,
        borderTop: first ? undefined : `${split ? 2 : 1}px solid var(--th-row)`,
      }}
    >
      {fill != null && fill > 0 && (
        <span
          aria-hidden
          className="absolute bottom-[2px] left-0 top-[2px]"
          style={{
            width: `${Math.max(1.5, Math.min(1, fill) * 100)}%`,
            background: `color-mix(in srgb, var(--sport-accent) ${win ? 20 : 30}%, var(--th-card))`,
            borderRadius: fill >= 0.995 ? 0 : '0 4px 4px 0',
          }}
        />
      )}
      {win && (
        <span aria-hidden className="absolute inset-y-0 left-0 w-[3px]"
              style={{ background: 'var(--sport-accent)' }} />
      )}
      <span className="relative w-[17px] shrink-0 text-right text-[10.5px] tabular-nums"
            style={{ color: 'var(--th-faint)' }}>
        {row.seed ?? ''}
      </span>
      <span className="relative min-w-0 flex-1">
        <span className="block truncate text-[13px] leading-[1.25]" title={row.name}>
          {row.star && (
            <span aria-label="followed" style={{ color: 'var(--th-accent)' }}>★ </span>
          )}
          <span
            className={win ? 'font-bold' : out ? 'font-normal' : maybe ? 'font-medium' : 'font-semibold'}
            style={{ color: out || maybe ? 'var(--th-muted)' : 'var(--th-ink)' }}
          >
            {row.name}
          </span>
          {row.meta && (
            <span className="text-[11px]" style={{ color: 'var(--th-faint)' }}> {row.meta}</span>
          )}
        </span>
        {row.sub && (
          <span className="block truncate text-[10.5px] leading-[1.3]" title={row.sub}
                style={{ color: 'var(--th-faint)' }}>
            {row.sub}
          </span>
        )}
      </span>
      {row.value != null && (
        <span
          className={`relative shrink-0 text-[12.5px] tabular-nums ${out ? '' : 'font-semibold'}`}
          style={{ color: out || maybe ? 'var(--th-muted)' : 'var(--th-ink)' }}
        >
          {row.value}
        </span>
      )}
    </div>
  );
}

export function BracketCard({ game }: { game: BracketGame }) {
  const head = Boolean(game.title || game.status);
  return (
    <div
      className="w-full overflow-hidden rounded-md border"
      style={{
        borderColor: game.highlight ? 'var(--th-accent)' : 'var(--th-border)',
        background: 'var(--th-card)',
        boxShadow: '0 1px 2px rgba(15, 23, 42, 0.05)',
      }}
    >
      {head && (
        <div
          className="flex items-baseline justify-between gap-2 px-2.5 pb-1 pt-1.5 text-[10px] uppercase tracking-wide"
          style={{ color: 'var(--th-faint)', borderBottom: '1px solid var(--th-row)' }}
        >
          <span className="truncate" title={game.title}>{game.title}</span>
          {game.status && (
            <span className="shrink-0 font-semibold" style={{ color: 'var(--th-muted)' }}>
              {game.status}
            </span>
          )}
        </div>
      )}
      {game.rows.map((row, i) => (
        <Row key={row.key ?? row.name} row={row} first={i === 0}
             split={game.splitAt != null && i === game.splitAt} />
      ))}
      {game.lines && game.lines.length > 0 && (
        <div className="grid gap-0.5 px-2.5 py-1.5 text-[10.5px] tabular-nums"
             style={{ color: 'var(--th-faint)', borderTop: '1px solid var(--th-row)' }}>
          {game.lines.map((line) => <div key={line} className="leading-[1.35]">{line}</div>)}
        </div>
      )}
    </div>
  );
}

/** How round `r` is fed by the round before it. */
function feed(rounds: BracketRound[], r: number): 'straight' | 'merge' | null {
  if (r <= 0 || r >= rounds.length) return null;
  const before = rounds[r - 1].games.length;
  const here = rounds[r].games.length;
  if (before === here) return 'straight';
  if (before === 2 * here) return 'merge';
  return null;
}

export default function Bracket({
  rounds, label, minColumn, gap,
}: {
  rounds: BracketRound[];
  /** Names the bracket for a screen reader. */
  label: string;
  /** Narrowest a round's column may get, in px, before the tree scrolls. */
  minColumn?: number;
  /** Space between rounds, in px — where the connecting lines run. */
  gap?: number;
}) {
  const slots = Math.max(1, ...rounds.map((r) => r.games.length));
  const vars = {
    '--bk-rows': slots,
    ...(minColumn ? { '--bk-col': `${minColumn}px` } : {}),
    ...(gap ? { '--bk-gap': `${gap}px` } : {}),
    gridTemplateColumns: rounds
      .map((r) => (r.narrow ? 'minmax(172px, 0.72fr)' : 'minmax(var(--bk-col), 1fr)'))
      .join(' '),
  } as CSSProperties;

  const cells: ReactNode[] = [];
  rounds.forEach((round, r) => {
    cells.push(
      <div key={`head-${round.key}`} className="bk-head accent-head" style={{ gridColumn: r + 1, gridRow: 1 }}>
        <div className="pixel text-[8px] uppercase leading-[1.5] tracking-wide">{round.title}</div>
        {round.subtitle && (
          <div className="mt-0.5 truncate text-[11px]" title={round.subtitle}
               style={{ color: 'var(--th-muted)' }}>
            {round.subtitle}
          </div>
        )}
      </div>,
    );
    const span = Math.max(1, Math.floor(slots / round.games.length));
    const fedBy = feed(rounds, r);
    const feeds = feed(rounds, r + 1);
    const before = rounds[r - 1]?.games ?? [];
    const after = rounds[r + 1]?.games ?? [];
    round.games.forEach((game, i) => {
      const incoming = game !== null && (
        (fedBy === 'straight' && before[i] != null)
        || (fedBy === 'merge' && (before[2 * i] != null || before[2 * i + 1] != null))
      );
      const outgoing = game === null ? undefined
        : feeds === 'straight' ? (after[i] != null ? 'straight' : undefined)
        : feeds === 'merge' ? (after[Math.floor(i / 2)] != null ? (i % 2 === 0 ? 'down' : 'up') : undefined)
        : undefined;
      cells.push(
        <div
          key={`${round.key}-${i}`}
          className="bk-slot"
          data-in={incoming ? '' : undefined}
          data-out={outgoing}
          style={{ gridColumn: r + 1, gridRow: `${2 + i * span} / span ${span}` }}
        >
          {game && <BracketCard game={game} />}
        </div>,
      );
    });
  });

  return (
    <div className="bk-scroll" role="group" aria-label={label} tabIndex={0}>
      <div className="bk" style={vars}>{cells}</div>
    </div>
  );
}

/** A caption under a bracket; on a screen too narrow for the tree it
 * also says the rest is a swipe away. */
export function BracketNote({ children }: { children: ReactNode }) {
  return (
    <p className="mt-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>
      <span className="lg:hidden">Swipe sideways for the later rounds. </span>
      {children}
    </p>
  );
}

/**
 * Rows for a game from the sides that can be in it.
 *
 * `reach` is each side's chance of playing in the game and `win` its
 * chance of winning it. A side certain to be there is drawn as a
 * participant; the others are possibilities, likeliest first, and past
 * `max` rows the rest are folded into one line so a final does not list a
 * whole field.
 */
export function rowsFromOdds<T>(
  sides: T[],
  get: {
    reach: (s: T) => number;
    win: (s: T) => number;
    row: (s: T, settled: boolean) => Omit<BracketRow, 'value' | 'p' | 'state'>;
  },
  max = 6,
  fmt: (p: number) => string = (p) => `${Math.round(p * 100)}%`,
): BracketRow[] {
  const settled = sides.filter((s) => get.reach(s) >= 0.9995);
  const open = sides
    .filter((s) => get.reach(s) > 0 && get.reach(s) < 0.9995)
    .sort((a, b) => get.win(b) - get.win(a));
  const room = Math.max(0, max - settled.length);
  const shown = open.length > room ? open.slice(0, Math.max(0, room - 1)) : open;
  const folded = open.slice(shown.length);
  const rows: BracketRow[] = [
    ...settled.map((s) => ({
      ...get.row(s, true), value: fmt(get.win(s)), p: get.win(s),
    })),
    ...shown.map((s) => ({
      ...get.row(s, false), value: fmt(get.win(s)), p: get.win(s), state: 'maybe' as const,
    })),
  ];
  if (folded.length > 0) {
    // No bar: this is several sides added up, not one side's chance.
    const p = folded.reduce((sum, s) => sum + get.win(s), 0);
    rows.push({ key: '__others', name: `${folded.length} others`, value: fmt(p), state: 'maybe' });
  }
  return rows;
}
