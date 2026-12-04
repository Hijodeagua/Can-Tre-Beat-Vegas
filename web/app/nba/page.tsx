import type { Metadata } from 'next';
import { fmtNum, fmtPctPrecise, fmtTimestamp, missing } from '@/app/lib/format';
import { getNbaLatest } from '@/app/lib/nba';
import { accentVars, sportByKey } from '@/app/lib/sports';
import NbaTabs from './NbaTabs';

export const metadata: Metadata = {
  title: 'NBA model · Can Tre Beat Vegas',
  description:
    'A random forest on Elo, efficiency, availability, player value and matchup features: ' +
    'today\'s NBA picks with the model\'s own line beside the market, a ledger graded against ' +
    'Elo and the closing line, power ratings, the season forecast and the NBA Cup.',
};

export default function NbaPage() {
  const nba = getNbaLatest();
  const sport = sportByKey('nba');
  if (!sport) throw new Error('NBA is missing from the sports config');
  const model = nba.model ?? {};
  const bt = model.backtest;
  const nFeatures = model.features?.length ?? 43;
  const feeds = Object.values(nba.feeds ?? {});

  return (
    <div style={accentVars(sport)}>
      <div
        className="flex flex-wrap items-center justify-between gap-3 rounded-lg px-4 py-3"
        style={{ background: 'var(--sport-accent)' }}
      >
        <h2 className="pixel m-0 text-[14px]" style={{ color: 'var(--sport-accent-ink)' }}>
          {sport.emoji} NBA MODEL
        </h2>
        {nba.run_date && (
          <span
            className="pixel text-[8px] tracking-[0.08em]"
            style={{ color: 'var(--sport-accent-ink)' }}
          >
            {nba.season_label ?? nba.season} · RUN {nba.run_date}
            {nba.run ? ` ${nba.run.toUpperCase()}` : ''}
          </span>
        )}
      </div>

      <p
        className="mt-4 text-[14px] leading-normal"
        style={{ color: 'var(--th-muted)', textWrap: 'pretty' } as React.CSSProperties}
      >
        A random forest on {nFeatures} features from five families: Elo, efficiency,
        availability, player value and matchup products. It is refit on every run
        {model.train_games ? ` (${model.train_games.toLocaleString()} finished games this run)` : ''},
        and it falls back to plain Elo whenever the box-score or injury feed is stale. The
        closing line is never an input; it is only used to grade the picks.
        {bt && !missing(bt.log_loss) && (
          <>
            {' '}
            Backtest over {(bt.games ?? 0).toLocaleString()} games: log-loss {fmtNum(bt.log_loss, 4)}{' '}
            and {fmtPctPrecise(bt.accuracy)} straight up, against {fmtNum(bt.elo_log_loss, 4)} for
            Elo alone and {fmtNum(bt.closing_line_log_loss, 4)} for the closing line
            {bt.closing_line_games
              ? ` (on the ${bt.closing_line_games.toLocaleString()} games that had one${
                  missing(bt.on_line_games_log_loss)
                    ? ''
                    : `, where the model scored ${fmtNum(bt.on_line_games_log_loss, 4)}`
                })`
              : ''}
            . Lower is better.
          </>
        )}
      </p>

      <NbaTabs />

      {(nba.generated_at || feeds.length > 0) && (
        <p className="mt-8 text-[12px]" style={{ color: 'var(--th-faint)' }}>
          {nba.generated_at && (
            <>
              Data generated {fmtTimestamp(nba.generated_at)}
              {nba.run_date ? ` · run date ${nba.run_date}` : ''}.
            </>
          )}
          {feeds.length > 0 && (
            <>
              {' '}
              Feeds:{' '}
              {feeds
                .map((f) => `${f.source ?? 'feed'}, newest ${f.newest ?? 'unknown'}, ${f.fresh ? 'fresh' : 'stale'}`)
                .join(' · ')}
              .
            </>
          )}
        </p>
      )}
    </div>
  );
}
