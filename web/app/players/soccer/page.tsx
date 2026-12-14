import type { Metadata } from 'next';
import Link from 'next/link';
import { PLAYERS_LABEL } from '@/app/lib/playerPages';
import { accentVars, sportByKey } from '@/app/lib/sports';
import ProfileClient from './ProfileClient';

export const metadata: Metadata = {
  title: 'Soccer player profiles — Can Tre Beat Vegas',
  description:
    'Player profiles for Europe’s top 5 leagues and MLS: who the player is, percentile ranks ' +
    'against positional peers, the most similar players, and a stat scatter of the whole position pool.',
};

export default function SoccerPlayersPage() {
  const sport = sportByKey('soccer');
  if (!sport) throw new Error('Soccer is missing from the sports config');

  return (
    <div style={accentVars(sport)}>
      <div
        className="flex flex-wrap items-center justify-between gap-3 rounded-lg px-4 py-3"
        style={{ background: 'var(--sport-accent)' }}
      >
        <h2 className="pixel m-0 text-[14px]" style={{ color: 'var(--sport-accent-ink)' }}>
          {sport.emoji} {PLAYERS_LABEL.toUpperCase()}
        </h2>
        <Link
          href="/soccer"
          className="pixel text-[8px] tracking-[0.08em] no-underline"
          style={{ color: 'var(--sport-accent-ink)' }}
        >
          CLUB ELO PAGE
        </Link>
      </div>

      <ProfileClient />
    </div>
  );
}
