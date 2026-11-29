import type { Metadata } from 'next';
import Link from 'next/link';
import { PLAYER_PAGES, PLAYERS_LABEL } from '@/app/lib/playerPages';
import { sportByKey } from '@/app/lib/sports';

export const metadata: Metadata = {
  title: `${PLAYERS_LABEL} — Can Tre Beat Vegas`,
  description: 'Player profiles, percentile ranks and side-by-side comparisons, by sport.',
};

/**
 * The tab's index: one card per sport in `PLAYER_PAGES`. The nav links
 * straight to the sport while only one is live (see `PLAYERS_HREF`), so
 * this page is mostly reached by URL until a second sport is added.
 */
export default function PlayersIndex() {
  return (
    <div>
      <h2 className="pixel m-0 text-[14px]" style={{ color: 'var(--th-ink)' }}>
        {PLAYERS_LABEL.toUpperCase()}
      </h2>
      <ul className="m-0 mt-5 grid list-none grid-cols-1 gap-3 p-0 sm:grid-cols-2">
        {PLAYER_PAGES.map((page) => {
          const sport = sportByKey(page.key);
          const body = (
            <>
              <div className="text-[16px] font-semibold" style={{ color: 'var(--th-ink)' }}>
                {sport?.emoji} {page.label}
                {page.status === 'soon' ? ' · coming soon' : ''}
              </div>
              <p className="m-0 mt-1 text-[13px] leading-normal" style={{ color: 'var(--th-muted)' }}>
                {page.blurb}
              </p>
            </>
          );
          return (
            <li
              key={page.key}
              className="rounded-lg border p-4"
              style={{ borderColor: 'var(--th-border)', background: 'var(--th-card)' }}
            >
              {page.status === 'live' ? (
                <Link href={page.href} className="block no-underline">{body}</Link>
              ) : body}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
