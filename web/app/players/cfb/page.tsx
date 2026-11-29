import type { Metadata } from 'next';
import Link from 'next/link';
import { PLAYERS_INDEX, PLAYERS_LABEL } from '@/app/lib/playerPages';
import { accentVars, sportByKey } from '@/app/lib/sports';
import SportProfileClient from '../_shared/SportProfileClient';

export const metadata: Metadata = {
  title: 'College football player profiles — Can Tre Beat Vegas',
  description:
    'College football player profiles: who the player is, percentile ranks against his position group, ' +
    'the most similar players, and side-by-side comparison.',
};

export default function Page() {
  const sport = sportByKey('cfb');
  if (!sport) throw new Error('cfb is missing from the sports config');
  return (
    <div style={accentVars(sport)}>
      <div
        className="flex flex-wrap items-center justify-between gap-3 rounded-lg px-4 py-3"
        style={{ background: 'var(--sport-accent)' }}
      >
        <h2 className="pixel m-0 text-[14px]" style={{ color: 'var(--sport-accent-ink)' }}>
          {sport.emoji} {'College football'.toUpperCase()} · {PLAYERS_LABEL.toUpperCase()}
        </h2>
        <Link
          href={PLAYERS_INDEX}
          className="pixel text-[8px] tracking-[0.08em] no-underline"
          style={{ color: 'var(--sport-accent-ink)' }}
        >
          ALL SPORTS
        </Link>
      </div>
      <SportProfileClient sport="cfb" />
    </div>
  );
}
