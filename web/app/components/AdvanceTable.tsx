import type { ReactNode } from 'react';
import { fmtPct } from '@/app/lib/format';
import { TABLE_HEADER_FONT } from '@/app/lib/theme';

/**
 * "How far each side gets": the table under a bracket.
 *
 * One row per side, one column per round, each cell the chance of still
 * being alive at that round. The cells are shaded by that chance in the
 * sport's accent, so a deep run reads as a band that stays dark to the
 * right and an early exit as one that fades — the same numbers as the
 * bracket, read across instead of along the tree. The shade is a single
 * hue and the figure is always printed, so nothing is carried by colour
 * alone.
 *
 * Same chrome as ThemedTable (accent header, the note line); separate
 * because its cells are probabilities with a shade, not text.
 */

export interface AdvanceRow {
  key: string;
  /** Text columns left of the rounds, matching `lead`. */
  lead: ReactNode[];
  /** One chance per round, 0–1; null prints a dash. */
  odds: (number | null | undefined)[];
}

/** A column header; `short` replaces it on a phone, `wide` hides the
 * whole column there. */
export interface AdvanceColumn {
  label: string;
  short?: string;
  wide?: boolean;
}

type Header = string | AdvanceColumn;
const column = (h: Header): AdvanceColumn => (typeof h === 'string' ? { label: h } : h);

function HeaderText({ col }: { col: AdvanceColumn }) {
  if (!col.short) return <>{col.label}</>;
  return (
    <>
      <span className="sm:hidden">{col.short}</span>
      <span className="hidden sm:inline">{col.label}</span>
    </>
  );
}

export default function AdvanceTable({
  lead, rounds, rows, note,
}: {
  /** Headers of the text columns. */
  lead: Header[];
  /** Headers of the round columns, earliest first; the last is the title. */
  rounds: Header[];
  rows: AdvanceRow[];
  note?: ReactNode;
}) {
  const leadCols = lead.map(column);
  const roundCols = rounds.map(column);
  const hide = (col: AdvanceColumn | undefined) => (col?.wide ? 'hidden sm:table-cell' : '');
  const headerClass = TABLE_HEADER_FONT === 'pixel'
    ? 'pixel text-[8px] font-normal'
    : 'text-[12px] font-medium';
  return (
    <div className="overflow-x-auto rounded-lg border"
         style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)' }}>
      <table className="w-full border-collapse text-[12.5px] sm:text-[13px]" style={{ color: 'var(--th-ink)' }}>
        <thead>
          <tr className="accent-head">
            {leadCols.map((col) => (
              <th key={col.label} scope="col"
                  className={`whitespace-nowrap px-1.5 py-2 text-left uppercase tracking-wide sm:px-3 ${headerClass} ${hide(col)}`}>
                <HeaderText col={col} />
              </th>
            ))}
            {roundCols.map((col) => (
              <th key={col.label} scope="col"
                  className={`whitespace-nowrap px-1.5 py-2 text-right uppercase tracking-wide sm:px-3 ${headerClass} ${hide(col)}`}>
                <HeaderText col={col} />
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.key} style={{ borderTop: '1px solid var(--th-row)' }}>
              {row.lead.map((cell, i) => (
                <td key={i} className={`whitespace-nowrap px-1.5 py-1.5 sm:px-3 ${hide(leadCols[i])}`}>
                  {cell}
                </td>
              ))}
              {row.odds.map((p, i) => {
                const last = i === row.odds.length - 1;
                const shade = p == null ? 0 : Math.round(Math.min(1, Math.max(0, p)) * 46);
                return (
                  <td
                    key={i}
                    className={`whitespace-nowrap px-1.5 py-1.5 text-right tabular-nums sm:px-3 ${last ? 'font-semibold' : ''} ${hide(roundCols[i])}`}
                    style={{
                      width: '9%',
                      background: shade > 0
                        ? `color-mix(in srgb, var(--sport-accent) ${shade}%, transparent)`
                        : undefined,
                      // A hairline of the card colour keeps neighbouring shades apart.
                      boxShadow: 'inset 0 0 0 1px var(--th-card)',
                    }}
                  >
                    {fmtPct(p)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      {note && (
        <p className="m-0 px-3 py-2 text-[12px]" style={{ color: 'var(--th-faint)' }}>{note}</p>
      )}
    </div>
  );
}
