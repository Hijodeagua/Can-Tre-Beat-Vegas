import type { Metadata } from 'next';
import { getRatings } from '@/app/lib/ratings';
import RatingsBoard from './RatingsBoard';

export const metadata: Metadata = {
  title: 'Team Ratings — Can Tre Beat Vegas',
  description: 'Every team’s Elo rating on one chart, by league, conference and division.',
};

export default function RatingsPage() {
  return (
    <div>
      <h2 className="pixel m-0 text-[14px]" style={{ color: 'var(--th-ink)' }}>TEAM RATINGS</h2>
      <p className="mt-3 text-[14px]" style={{ color: 'var(--th-muted)' }}>
        Our own Elo rating for every team, side by side. Higher is stronger. Each sport has its own scale.
      </p>
      <RatingsBoard sports={getRatings()} />
    </div>
  );
}
