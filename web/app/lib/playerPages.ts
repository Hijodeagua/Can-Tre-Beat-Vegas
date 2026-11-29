/**
 * Sports with a player profile / comparison page.
 *
 * The "Player comparisons" tab is driven by this array the same way the
 * sport pages are driven by `SPORTS`: adding a sport is one entry here
 * plus its route under `app/players/<key>/`. The nav, the `/players`
 * index and its redirect all read from it.
 */
export interface PlayerPage {
  /** Route segment under /players, and the `SPORTS` key for accent and emoji. */
  key: string;
  label: string;
  href: string;
  /** `soon` entries are listed on /players but not linked. */
  status: 'live' | 'soon';
  blurb: string;
}

export const PLAYERS_INDEX = '/players';
export const PLAYERS_LABEL = 'Player comparisons';

export const PLAYER_PAGES: PlayerPage[] = [
  {
    key: 'soccer',
    label: 'Soccer',
    href: '/players/soccer',
    status: 'live',
    blurb:
      'Profiles for Europe’s top 5 leagues (2014-15 on) and MLS (2013 on): percentile ranks ' +
      'against positional peers, the ten most similar players, and side-by-side comparison.',
  },
  {
    key: 'nfl',
    label: 'NFL',
    href: '/players/nfl',
    status: 'live',
    blurb:
      'Every NFL player since 2016, ranked inside his position group: EPA and efficiency, Pro ' +
      'Football Reference charting, Next Gen Stats, kickers, punters and snap counts.',
  },
  {
    key: 'nba',
    label: 'NBA',
    href: '/players/nba',
    status: 'live',
    blurb:
      'Every NBA player since 1996-97: scoring, playmaking, rebounding, defence and impact ' +
      'numbers per 36 minutes or per 100 possessions, against guards, wings, bigs or everyone.',
  },
  {
    key: 'cfb',
    label: 'College football',
    href: '/players/cfb',
    status: 'live',
    blurb:
      'FBS players since 2014: box-score and play-by-play numbers against all of FBS or the ' +
      'power conferences only, with a conference badge on every player.',
  },
];

export const LIVE_PLAYER_PAGES = PLAYER_PAGES.filter((p) => p.status === 'live');

/**
 * Where the nav tab points. With one sport live there is nothing to
 * choose between, so the tab opens that sport directly; once a second
 * entry goes live it opens the `/players` index instead. (A link rather
 * than a redirect: a redirect from a prerendered page has no Location
 * header to follow.)
 */
export const PLAYERS_HREF =
  LIVE_PLAYER_PAGES.length === 1 ? LIVE_PLAYER_PAGES[0].href : PLAYERS_INDEX;
