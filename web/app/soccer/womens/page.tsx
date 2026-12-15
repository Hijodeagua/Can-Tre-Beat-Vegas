import type { Metadata } from 'next';
import Link from 'next/link';
import { accentVars, sportByKey } from '@/app/lib/sports';
import WomensWorldCup from '@/app/components/WomensWorldCup';
import WomensEloHistory from '@/app/components/WomensEloHistory';
import { Accuracy, FrozenPicks } from '@/app/components/WomensWcTracking';

export const metadata: Metadata = {
  title: "2027 Women's World Cup forecast — Can Tre Beat Vegas",
  description: "Elo forecast, frozen picks and accuracy for the 2027 Women's World Cup in Brazil.",
};

export default function WomensWorldCupPage() {
  const sport = sportByKey('soccer');
  if (!sport) throw new Error('Soccer is missing from the sports config');
  return (
    <div style={accentVars(sport)}>
      <div
        className="flex flex-wrap items-center justify-between gap-3 rounded-lg px-4 py-3"
        style={{ background: 'var(--sport-accent)' }}
      >
        <h2 className="pixel m-0 text-[14px]" style={{ color: 'var(--sport-accent-ink)' }}>
          {sport.emoji} WOMEN&apos;S WORLD CUP 2027
        </h2>
        <Link href="/soccer" className="text-[13px]" style={{ color: 'var(--sport-accent-ink)' }}>
          Club soccer →
        </Link>
      </div>
      <WomensWorldCup showPageLink={false} />
      <div className="mt-10 space-y-10">
        <WomensEloHistory />
        <FrozenPicks />
        <Accuracy />
      </div>
    </div>
  );
}
