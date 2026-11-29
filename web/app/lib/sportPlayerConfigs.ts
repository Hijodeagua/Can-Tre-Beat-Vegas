/**
 * The three sports that run on the shared player-profile engine
 * (app/lib/sportPlayers.ts): position groups, stat catalogues, rate
 * modes, sample floors and header fields for the NFL, the NBA and FBS
 * college football.
 *
 * Column names are the ones the exporters write: NFL/players/export.py,
 * nba/players/export.py, CFB/players/export.py.
 */
import {
  fmtDate, fmtHeightIn, fmtWeightLb,
  type Bio, type GroupDef, type PoolOption, type RateMode, type Row, type SportPlayersConfig,
  type Stat,
} from '@/app/lib/sportPlayers';

type Get = (r: Row) => number | null;
const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const f = (key: string): Get => (r) => num(r[key]);
const add = (...keys: string[]): Get => (r) => {
  const vs = keys.map((k) => num(r[k]));
  return vs.some((v) => v === null) ? null : (vs as number[]).reduce((a, b) => a + b, 0);
};
const div = (a: Get, b: Get, scale = 1): Get => (r) => {
  const x = a(r);
  const y = b(r);
  return x === null || y === null || y <= 0 ? null : (x / y) * scale;
};
const times = (a: Get, scale: number): Get => (r) => {
  const x = a(r);
  return x === null ? null : x * scale;
};
const int = (v: unknown) => (num(v) === null ? '—' : String(Math.round(v as number)));
const fix = (g: Get, digits: number, unit = '') => (r: Row) => {
  const v = g(r);
  return v === null ? '—' : `${v.toFixed(digits)}${unit}`;
};

type Extra = Partial<Pick<Stat, 'short' | 'hint' | 'unit' | 'lowerBetter' | 'neutral' | 'noSim' | 'signed'>> & {
  d?: number;
  dt?: number;
};
/** A counting stat: shown per game / per 36 / as a total. */
const count = (key: string, label: string, section: string, groups: string[], get: Get, x: Extra = {}): Stat =>
  ({ key, label, section, groups, kind: 'count', get, digits: [x.d ?? 1, x.dt ?? 0], ...x });
/** A rate: shown as is in every mode. */
const rate = (key: string, label: string, section: string, groups: string[], get: Get, x: Extra = {}): Stat =>
  ({ key, label, section, groups, kind: 'rate', get, digits: [x.d ?? 1, x.d ?? 1], ...x });

const OWN_GROUP = (c: Row, s: Row) => c.group === s.group;

/* ================================================================== */
/* NFL                                                                 */
/* ================================================================== */

const NFL_TEAM: Record<string, string> = {
  ARI: '#97233f', ATL: '#a71930', BAL: '#241773', BUF: '#00338d', CAR: '#0085ca', CHI: '#0b162a',
  CIN: '#c2410c', CLE: '#311d00', DAL: '#003594', DEN: '#c2410c', DET: '#0076b6', GB: '#203731',
  HOU: '#03202f', IND: '#002c5f', JAX: '#006778', KC: '#b91c1c', LA: '#003594', LAC: '#0073a8',
  LV: '#111827', MIA: '#00767a', MIN: '#4f2683', NE: '#002244', NO: '#6b5a2e', NYG: '#0b2265',
  NYJ: '#125740', PHI: '#004c54', PIT: '#27251f', SEA: '#002244', SF: '#aa0000', TB: '#a71930',
  TEN: '#0c2340', WAS: '#5a1414',
};
const NFL_HEADSHOT = 'https://static.www.nfl.com/image/upload/f_auto,q_auto/league/';

const dropbacks = add('attempts', 'sacks_suffered');
const nflTackles = add('def_tackles_solo', 'def_tackles_with_assist');
const D_ALL = ['DL', 'LB', 'CB', 'S'];
const D_COVER = ['LB', 'CB', 'S'];
const D_RUSH = ['DL', 'LB'];
const REC = ['WR', 'TE'];
const PFR = 'Pro Football Reference charting, 2018 on';
const NGS = 'NFL Next Gen Stats; only players over its volume minimum';

const NFL_STATS: Stat[] = [
  // Quarterbacks
  rate('epa_db', 'EPA per dropback', 'Passing', ['QB'], div(f('passing_epa'), dropbacks), { short: 'EPA/db', d: 2, signed: true, hint: 'Expected points added per pass attempt or sack' }),
  rate('cpoe', 'CPOE', 'Passing', ['QB'], f('passing_cpoe'), { d: 1, signed: true, hint: 'Completion % over expected' }),
  rate('cmp_pct', 'Completion %', 'Passing', ['QB'], div(f('completions'), f('attempts'), 100), { short: 'Cmp%', unit: '%', noSim: true }),
  rate('ypa', 'Yards per attempt', 'Passing', ['QB'], div(f('passing_yards'), f('attempts')), { short: 'Y/A', d: 2 }),
  rate('td_pct', 'TD %', 'Passing', ['QB'], div(f('passing_tds'), f('attempts'), 100), { unit: '%' }),
  rate('int_pct', 'INT %', 'Passing', ['QB'], div(f('passing_interceptions'), f('attempts'), 100), { unit: '%', lowerBetter: true }),
  rate('sack_pct', 'Sack %', 'Passing', ['QB'], div(f('sacks_suffered'), dropbacks, 100), { unit: '%', lowerBetter: true }),
  rate('ay_att', 'Air yards per attempt', 'Passing', ['QB'], div(f('passing_air_yards'), f('attempts')), { short: 'AY/A', d: 2, neutral: true, hint: 'How far downfield he throws: style, not quality' }),
  rate('pacr', 'PACR', 'Passing', ['QB'], f('pacr'), { d: 2, noSim: true, hint: 'Passing yards per air yard thrown' }),
  count('pass_yds', 'Passing yards', 'Passing', ['QB'], f('passing_yards'), { short: 'Yds', noSim: true }),
  count('pass_td', 'Passing TDs', 'Passing', ['QB'], f('passing_tds'), { short: 'TD', d: 2, noSim: true }),
  rate('pressure_pct', 'Pressure % faced', 'Pressure and accuracy', ['QB'], f('pfr_pressure_pct'), { short: 'Press%', unit: '%', neutral: true, hint: `Share of dropbacks pressured: mostly the line and scheme. ${PFR}` }),
  rate('on_tgt', 'On-target %', 'Pressure and accuracy', ['QB'], f('pfr_on_tgt_pct'), { short: 'OnTgt%', unit: '%', hint: PFR }),
  rate('bad_throw', 'Bad throw %', 'Pressure and accuracy', ['QB'], f('pfr_bad_throw_pct'), { unit: '%', lowerBetter: true, noSim: true, hint: PFR }),
  rate('ttt', 'Time to throw', 'Pressure and accuracy', ['QB'], f('ngs_time_to_throw'), { short: 'TTT', d: 2, unit: 's', neutral: true, hint: `Seconds from snap to release: style, not quality. ${NGS}` }),
  rate('aggr', 'Aggressiveness %', 'Pressure and accuracy', ['QB'], f('ngs_aggressiveness'), { short: 'Aggr%', unit: '%', neutral: true, hint: `Share of throws into tight coverage. ${NGS}` }),
  count('qb_rush_yds', 'Rushing yards', 'Rushing', ['QB'], f('rushing_yards'), { short: 'RuYds' }),
  rate('qb_rush_epa', 'Rush EPA per carry', 'Rushing', ['QB'], div(f('rushing_epa'), f('carries')), { d: 2, signed: true, noSim: true }),

  // Running backs
  rate('ypc', 'Yards per carry', 'Rushing', ['RB'], div(f('rushing_yards'), f('carries')), { short: 'Y/C', d: 2 }),
  rate('rush_epa', 'Rush EPA per carry', 'Rushing', ['RB'], div(f('rushing_epa'), f('carries')), { short: 'EPA/c', d: 2, signed: true }),
  rate('ryoe', 'Rush yards over expected per carry', 'Rushing', ['RB'], f('ngs_ryoe_att'), { short: 'RYOE', d: 2, signed: true, hint: NGS }),
  rate('yac_att', 'Yards after contact per carry', 'Rushing', ['RB'], f('pfr_rush_yac_att'), { short: 'YAC/c', d: 2, hint: PFR }),
  count('brk_tkl', 'Broken tackles', 'Rushing', ['RB'], f('pfr_rush_brk_tkl'), { short: 'BrkTkl', d: 2, hint: PFR }),
  count('rush_yds', 'Rushing yards', 'Rushing', ['RB'], f('rushing_yards'), { short: 'Yds' }),
  count('rush_td', 'Rushing TDs', 'Rushing', ['RB'], f('rushing_tds'), { d: 2, noSim: true }),
  count('rush_fd', 'Rushing first downs', 'Rushing', ['RB'], f('rushing_first_downs'), { d: 2, noSim: true }),
  rate('rb_tgt_share', 'Target share', 'Receiving', ['RB'], times(f('target_share'), 100), { short: 'Tgt%', unit: '%' }),
  count('rb_rec_yds', 'Receiving yards', 'Receiving', ['RB'], f('receiving_yards'), { short: 'RecYds' }),
  count('rb_rec', 'Receptions', 'Receiving', ['RB'], f('receptions'), { noSim: true }),

  // Receivers and tight ends
  count('targets', 'Targets', 'Receiving', REC, f('targets'), { short: 'Tgt', noSim: true }),
  rate('tgt_share', 'Target share', 'Receiving', REC, times(f('target_share'), 100), { short: 'Tgt%', unit: '%' }),
  rate('ay_share', 'Air-yards share', 'Receiving', REC, times(f('air_yards_share'), 100), { short: 'AY%', unit: '%' }),
  rate('wopr', 'WOPR', 'Receiving', REC, f('wopr'), { d: 2, noSim: true, hint: 'Weighted opportunity: target share and air-yards share combined' }),
  rate('racr', 'RACR', 'Receiving', REC, f('racr'), { d: 2, noSim: true, hint: 'Receiving yards per air yard targeted' }),
  rate('catch_pct', 'Catch %', 'Receiving', REC, div(f('receptions'), f('targets'), 100), { short: 'Ctch%', unit: '%' }),
  rate('ypt', 'Yards per target', 'Receiving', REC, div(f('receiving_yards'), f('targets')), { short: 'Y/Tgt', d: 2 }),
  rate('yac_rec', 'Yards after catch per reception', 'Receiving', REC, div(f('receiving_yards_after_catch'), f('receptions')), { short: 'YAC/R', d: 2 }),
  rate('rec_epa', 'EPA per target', 'Receiving', REC, div(f('receiving_epa'), f('targets')), { short: 'EPA/t', d: 2, signed: true }),
  count('rec_yds', 'Receiving yards', 'Receiving', REC, f('receiving_yards'), { short: 'Yds', noSim: true }),
  count('rec_td', 'Receiving TDs', 'Receiving', REC, f('receiving_tds'), { d: 2, noSim: true }),
  rate('adot', 'Average depth of target', 'Route and hands', REC, f('pfr_rec_adot'), { short: 'aDOT', neutral: true, hint: `How far downfield he is thrown to: role, not quality. ${PFR}` }),
  rate('drop_pct', 'Drop %', 'Route and hands', REC, f('pfr_rec_drop_pct'), { unit: '%', lowerBetter: true, noSim: true, hint: PFR }),
  rate('separation', 'Separation', 'Route and hands', REC, f('ngs_separation'), { short: 'Sep', d: 2, unit: ' yd', hint: `Yards to the nearest defender at the catch point. ${NGS}` }),
  rate('cushion', 'Cushion', 'Route and hands', REC, f('ngs_cushion'), { d: 2, unit: ' yd', neutral: true, noSim: true, hint: `Yards the defender gives at the snap: how he is defended. ${NGS}` }),
  rate('yac_oe', 'YAC over expected', 'Route and hands', REC, f('ngs_yac_above_exp'), { short: 'YAC+', d: 2, signed: true, hint: NGS }),

  // Defence
  count('tackles', 'Tackles', 'Tackling', D_ALL, nflTackles, { short: 'Tkl' }),
  count('tfl', 'Tackles for loss', 'Tackling', D_ALL, f('def_tackles_for_loss'), { short: 'TFL', d: 2 }),
  count('ff', 'Forced fumbles', 'Tackling', D_ALL, f('def_fumbles_forced'), { d: 2, noSim: true }),
  rate('miss_tkl', 'Missed tackle %', 'Tackling', D_ALL, f('pfr_def_missed_tkl_pct'), { short: 'Miss%', unit: '%', lowerBetter: true, hint: PFR }),
  count('sacks', 'Sacks', 'Pass rush', D_RUSH, f('def_sacks'), { short: 'Sk', d: 2 }),
  count('qb_hits', 'QB hits', 'Pass rush', D_RUSH, f('def_qb_hits'), { short: 'QBHit', d: 2 }),
  count('pressures', 'Pressures', 'Pass rush', D_RUSH, f('pfr_def_pressures'), { short: 'Prss', d: 2, hint: PFR }),
  count('hurries', 'Hurries', 'Pass rush', D_RUSH, f('pfr_def_hurries'), { d: 2, noSim: true, hint: PFR }),
  count('pd', 'Passes defended', 'Coverage', D_COVER, f('def_pass_defended'), { short: 'PD', d: 2 }),
  count('def_int', 'Interceptions', 'Coverage', D_COVER, f('def_interceptions'), { short: 'INT', d: 2 }),
  count('cov_tgt', 'Targets in coverage', 'Coverage', D_COVER, f('pfr_def_targets'), { short: 'CovTgt', neutral: true, hint: `How often he is thrown at: role and reputation. ${PFR}` }),
  rate('cov_cmp', 'Completion % allowed', 'Coverage', D_COVER, f('pfr_def_cmp_pct'), { short: 'Cmp%A', unit: '%', lowerBetter: true, hint: PFR }),
  rate('cov_ypt', 'Yards per target allowed', 'Coverage', D_COVER, f('pfr_def_yds_tgt'), { short: 'Y/TgtA', d: 2, lowerBetter: true, hint: PFR }),
  rate('cov_rat', 'Passer rating allowed', 'Coverage', D_COVER, f('pfr_def_rating'), { short: 'RtgA', lowerBetter: true, noSim: true, hint: PFR }),
  rate('cov_adot', 'Depth of target against', 'Coverage', D_COVER, f('pfr_def_adot'), { short: 'aDOT', neutral: true, noSim: true, hint: PFR }),
  rate('def_snap_pct', 'Defensive snap share', 'Playing time', D_ALL, f('def_snap_pct'), { short: 'Snap%', unit: '%', noSim: true, hint: 'Average share of the defence’s snaps in games played' }),

  // Kickers
  rate('fg_pct', 'FG %', 'Kicking', ['K'], div(f('fg_made'), f('fg_att'), 100), { unit: '%' }),
  rate('fg_039', 'FG % under 40', 'Kicking', ['K'], div(f('fg_made_0_39'), f('fg_att_0_39'), 100), { short: '<40', unit: '%' }),
  rate('fg_4049', 'FG % 40-49', 'Kicking', ['K'], div(f('fg_made_40_49'), f('fg_att_40_49'), 100), { short: '40-49', unit: '%' }),
  rate('fg_50', 'FG % 50+', 'Kicking', ['K'], div(f('fg_made_50'), f('fg_att_50'), 100), { short: '50+', unit: '%' }),
  rate('pat_pct', 'PAT %', 'Kicking', ['K'], div(f('pat_made'), f('pat_att'), 100), { unit: '%' }),
  count('fg_made', 'Field goals made', 'Kicking', ['K'], f('fg_made'), { short: 'FGM', d: 2 }),
  rate('fg50_share', 'Share of attempts from 50+', 'Kicking', ['K'], div(f('fg_att_50'), f('fg_att'), 100), { short: '50+ att', unit: '%', neutral: true, hint: 'How he is used, not how good he is' }),

  // Punters
  rate('punt_avg', 'Gross average', 'Punting', ['P'], div(f('pt_yards'), f('pt_att')), { short: 'Gross', d: 1 }),
  rate('punt_net', 'Net average', 'Punting', ['P'], div(f('pt_net_yards'), f('pt_att')), { short: 'Net', d: 1 }),
  rate('punt_in20', 'Inside the 20 %', 'Punting', ['P'], div(f('pt_inside_20'), f('pt_att'), 100), { short: 'In20%', unit: '%' }),
  rate('punt_tb', 'Touchback %', 'Punting', ['P'], div(f('pt_touchback'), f('pt_att'), 100), { short: 'TB%', unit: '%', lowerBetter: true }),
  count('punts', 'Punts', 'Punting', ['P'], f('pt_att'), { neutral: true, noSim: true }),

  // Offensive line: nothing individual is public beyond these.
  rate('off_snap_pct', 'Offensive snap share', 'Playing time', ['OL'], f('off_snap_pct'), { short: 'Snap%', unit: '%', hint: 'Average share of the offence’s snaps in games played' }),
  count('ol_snaps', 'Offensive snaps', 'Playing time', ['OL'], f('off_snaps'), { short: 'Snaps', noSim: true }),
  count('ol_pen', 'Penalties', 'Discipline', ['OL'], f('penalties'), { short: 'Pen', d: 2, lowerBetter: true }),
  count('ol_pen_yds', 'Penalty yards', 'Discipline', ['OL'], f('penalty_yards'), { short: 'PenYds', lowerBetter: true, noSim: true }),
];

const pg = (g: Get, digits = 1) => (r: Row) => {
  const v = g(r);
  const games = num(r.games);
  return v === null || !games ? '—' : (v / games).toFixed(digits);
};
const GAMES = { label: 'Games', get: (r: Row) => int(r.games) };
const defHeadline = [
  GAMES, { label: 'Tackles', get: (r: Row) => int(nflTackles(r)) }, { label: 'TFL', get: (r: Row) => int(r.def_tackles_for_loss) },
  { label: 'Sacks', get: fix(f('def_sacks'), 1) }, { label: 'INT', get: (r: Row) => int(r.def_interceptions) },
  { label: 'PD', get: (r: Row) => int(r.def_pass_defended) },
];
const recHeadline = [
  GAMES, { label: 'Targets', get: (r: Row) => int(r.targets) }, { label: 'Rec', get: (r: Row) => int(r.receptions) },
  { label: 'Yards', get: (r: Row) => int(r.receiving_yards) }, { label: 'TD', get: (r: Row) => int(r.receiving_tds) },
  { label: 'Yds/G', get: pg(f('receiving_yards')) },
];
const defSample = { label: 'defensive snaps', get: f('def_snaps'), floor: 300 };

const NFL_GROUPS: GroupDef[] = [
  { key: 'QB', label: 'quarterbacks', sample: { label: 'dropbacks', get: dropbacks, floor: 150 },
    headline: [GAMES, { label: 'Yards', get: (r) => int(r.passing_yards) }, { label: 'TD', get: (r) => int(r.passing_tds) },
      { label: 'INT', get: (r) => int(r.passing_interceptions) }, { label: 'Cmp %', get: fix(div(f('completions'), f('attempts'), 100), 1) },
      { label: 'EPA/db', get: fix(div(f('passing_epa'), dropbacks), 2) }] },
  { key: 'RB', label: 'running backs', sample: { label: 'carries', get: f('carries'), floor: 75 },
    headline: [GAMES, { label: 'Carries', get: (r) => int(r.carries) }, { label: 'Rush yds', get: (r) => int(r.rushing_yards) },
      { label: 'Rush TD', get: (r) => int(r.rushing_tds) }, { label: 'Y/C', get: fix(div(f('rushing_yards'), f('carries')), 2) },
      { label: 'Rec yds', get: (r) => int(r.receiving_yards) }] },
  { key: 'WR', label: 'wide receivers', sample: { label: 'targets', get: f('targets'), floor: 40 }, headline: recHeadline },
  { key: 'TE', label: 'tight ends', sample: { label: 'targets', get: f('targets'), floor: 40 }, headline: recHeadline },
  { key: 'OL', label: 'offensive linemen', sample: { label: 'offensive snaps', get: f('off_snaps'), floor: 300 },
    headline: [GAMES, { label: 'Off. snaps', get: (r) => int(r.off_snaps) }, { label: 'Snap share', get: fix(f('off_snap_pct'), 1, '%') },
      { label: 'Penalties', get: (r) => int(r.penalties) }, { label: 'Pen. yards', get: (r) => int(r.penalty_yards) }],
    note: 'No individual blocking numbers are public for offensive linemen: pressures allowed, sacks allowed and grades are all behind paid services. This page shows playing time and penalties only, and the similar-players list below is built on those alone, so read it as “used the same way”, not “plays the same way”.' },
  { key: 'DL', label: 'defensive linemen and edge rushers', sample: defSample, headline: defHeadline },
  { key: 'LB', label: 'linebackers', sample: defSample, headline: defHeadline },
  { key: 'CB', label: 'cornerbacks', sample: defSample, headline: defHeadline },
  { key: 'S', label: 'safeties', sample: defSample, headline: defHeadline },
  { key: 'K', label: 'kickers', sample: { label: 'field-goal attempts', get: f('fg_att'), floor: 15 },
    headline: [GAMES, { label: 'FG', get: (r) => `${int(r.fg_made)}/${int(r.fg_att)}` }, { label: 'FG %', get: fix(div(f('fg_made'), f('fg_att'), 100), 1) },
      { label: '50+', get: (r) => `${int(r.fg_made_50)}/${int(r.fg_att_50)}` }, { label: 'PAT', get: (r) => `${int(r.pat_made)}/${int(r.pat_att)}` }] },
  { key: 'P', label: 'punters', sample: { label: 'punts', get: f('pt_att'), floor: 30 },
    headline: [GAMES, { label: 'Punts', get: (r) => int(r.pt_att) }, { label: 'Gross', get: fix(div(f('pt_yards'), f('pt_att')), 1) },
      { label: 'Net', get: fix(div(f('pt_net_yards'), f('pt_att')), 1) }, { label: 'Inside 20', get: (r) => int(r.pt_inside_20) }] },
];

const PER_GAME: RateMode = { key: 'pg', label: 'Per game', header: 'Per game', denom: f('games') };
const TOTALS: RateMode = { key: 'tot', label: 'Totals', header: 'Total' };

function draftText(b: Bio | undefined, pickKey = 'draft_pick'): string | null {
  if (!b) return null;
  if (b.draft_year === 0) return 'Undrafted';
  if (!b.draft_year) return null;
  const bits = [String(b.draft_year)];
  if (b.draft_round) bits.push(`round ${b.draft_round}`);
  if (b[pickKey]) bits.push(`pick ${b[pickKey]}`);
  return bits.join(', ') + (b.draft_team ? ` (${b.draft_team})` : '');
}

export const NFL: SportPlayersConfig = {
  key: 'nfl',
  dataDir: 'nfl',
  fullGames: 17,
  gamesField: 'games',
  modes: [PER_GAME, TOTALS],
  groups: NFL_GROUPS,
  stats: NFL_STATS,
  poolOptionLabel: 'Compared with',
  poolOptions: [{ key: 'group', label: 'Own position', keep: OWN_GROUP, describe: (s) => `NFL, ${s.seasonLabel}` }],
  defaultPlayer: '2025:00-0033873',
  headshot: (_r, b) => (b?.headshot ? (String(b.headshot).startsWith('http') ? b.headshot : NFL_HEADSHOT + b.headshot) : null),
  badge: (r) => (r.team ? { text: r.team, bg: NFL_TEAM[r.team] ?? '#475569', ink: '#ffffff' } : null),
  sub: (r) => r.pos ?? '',
  dob: (b) => b?.dob ?? null,
  ageDate: (season) => new Date(Date.UTC(season, 11, 1)),
  facts: (r, b) => [
    { label: 'Position', value: r.pos ? `${r.pos}${r.group && r.group !== r.pos ? ` (${r.group} group)` : ''}` : null },
    { label: 'Height', value: fmtHeightIn(b?.height_in) },
    { label: 'Weight', value: fmtWeightLb(b?.weight_lb) },
    { label: 'College', value: b?.college ?? null },
    // nflverse leaves the draft fields empty for undrafted players and for
    // gaps alike, so an empty one is a dash, not "Undrafted".
    { label: 'Draft', value: draftText(b) },
    { label: 'Experience', value: num(b?.experience) === null ? null : (b!.experience === 0 ? 'Rookie' : `${b!.experience} yr`) },
  ],
  notes:
    'Regular season only. Each player is ranked against his own position group in that season; the pool is ' +
    'players at or above the sample floor shown (scaled down while a season is in progress). EPA, target ' +
    'share and air yards come from nflverse; pressure, accuracy, broken-tackle and coverage numbers are Pro ' +
    'Football Reference charting (2018 on); time to throw, separation and yards over expected are NFL Next ' +
    'Gen Stats (2016 on, only above its volume minimums). Edge rushers listed as linebackers are grouped ' +
    'with the defensive line. Grey chips are role or style numbers, not quality. A dash means the source ' +
    'does not publish that number for him.',
};

/* ================================================================== */
/* NBA                                                                 */
/* ================================================================== */

const NBA_G = ['G', 'W', 'B'];
const NBA_SRC = 'stats.nba.com';
const IMPACT = 'SportsDataverse nba_player_impact model';
const TRACK = 'stats.nba.com player tracking, 2013-14 on';
const mpg = div(f('min'), f('gp'));

const NBA_STATS: Stat[] = [
  count('pts', 'Points', 'Scoring', NBA_G, f('pts'), { short: 'PTS', hint: NBA_SRC }),
  rate('ts', 'True shooting %', 'Scoring', NBA_G, times(f('ts_pct'), 100), { short: 'TS%', unit: '%', hint: NBA_SRC }),
  rate('efg', 'Effective FG %', 'Scoring', NBA_G, times(f('efg_pct'), 100), { short: 'eFG%', unit: '%', noSim: true, hint: NBA_SRC }),
  rate('usg', 'Usage %', 'Scoring', NBA_G, times(f('usg_pct'), 100), { short: 'USG%', unit: '%', neutral: true, hint: `Share of team possessions he finishes: role, not quality. ${NBA_SRC}` }),
  rate('fg3_rate', '3-point attempt rate', 'Scoring', NBA_G, div(f('fg3_a'), f('fga'), 100), { short: '3PAr', unit: '%', neutral: true, hint: 'Share of his shots that are threes: style' }),
  rate('fg3_pct', '3-point %', 'Scoring', NBA_G, div(f('fg3_m'), f('fg3_a'), 100), { short: '3P%', unit: '%' }),
  rate('ft_rate', 'Free-throw rate', 'Scoring', NBA_G, div(f('fta'), f('fga'), 100), { short: 'FTr', unit: '%', hint: 'Free-throw attempts per 100 field-goal attempts' }),
  count('ast', 'Assists', 'Playmaking', NBA_G, f('ast'), { short: 'AST', noSim: true, hint: NBA_SRC }),
  rate('ast_pct', 'Assist %', 'Playmaking', NBA_G, times(f('ast_pct'), 100), { short: 'AST%', unit: '%', hint: NBA_SRC }),
  rate('ast_to', 'Assist-to-turnover ratio', 'Playmaking', NBA_G, f('ast_to'), { short: 'AST/TO', d: 2, noSim: true }),
  rate('tov_pct', 'Turnover %', 'Playmaking', NBA_G, f('e_tov_pct'), { short: 'TOV%', unit: '%', lowerBetter: true, hint: `Turnovers per 100 of his possessions. ${NBA_SRC}` }),
  count('pot_ast', 'Potential assists', 'Playmaking', NBA_G, f('potential_ast'), { short: 'PotAST', noSim: true, hint: TRACK }),
  rate('oreb_pct', 'Offensive rebound %', 'Rebounding', NBA_G, times(f('oreb_pct'), 100), { short: 'ORB%', unit: '%' }),
  rate('dreb_pct', 'Defensive rebound %', 'Rebounding', NBA_G, times(f('dreb_pct'), 100), { short: 'DRB%', unit: '%' }),
  count('reb', 'Rebounds', 'Rebounding', NBA_G, f('reb'), { short: 'REB', noSim: true }),
  count('stl', 'Steals', 'Defence', NBA_G, f('stl'), { short: 'STL', d: 2 }),
  count('blk', 'Blocks', 'Defence', NBA_G, f('blk'), { short: 'BLK', d: 2 }),
  rate('rim_pct', 'Rim FG % allowed', 'Defence', NBA_G, times(f('def_rim_fg_pct'), 100), { short: 'Rim%A', unit: '%', lowerBetter: true, noSim: true, hint: TRACK }),
  count('rim_fga', 'Rim shots defended', 'Defence', NBA_G, f('def_rim_fga'), { short: 'RimD', neutral: true, hint: `How often he is the rim defender: role. ${TRACK}` }),
  rate('def_rtg', 'Defensive rating', 'Defence', NBA_G, f('def_rating'), { short: 'DRtg', lowerBetter: true, noSim: true, hint: `Team points allowed per 100 possessions with him on the floor. ${NBA_SRC}` }),
  rate('net_rtg', 'Net rating', 'Impact', NBA_G, f('net_rating'), { short: 'Net', signed: true, noSim: true, hint: `Team margin per 100 possessions with him on the floor. ${NBA_SRC}` }),
  rate('rapm', 'RAPM', 'Impact', NBA_G, f('rapm'), { d: 2, signed: true, noSim: true, hint: `Regularised adjusted plus-minus. ${IMPACT}` }),
  rate('o_rapm', 'Offensive RAPM', 'Impact', NBA_G, f('o_rapm'), { short: 'O-RAPM', d: 2, signed: true, hint: IMPACT }),
  rate('d_rapm', 'Defensive RAPM', 'Impact', NBA_G, f('d_rapm'), { short: 'D-RAPM', d: 2, signed: true, hint: IMPACT }),
  rate('bpm', 'BPM', 'Impact', NBA_G, f('bpm'), { d: 1, signed: true, noSim: true, hint: `Box plus-minus. ${IMPACT}` }),
  rate('obpm', 'Offensive BPM', 'Impact', NBA_G, f('obpm'), { short: 'OBPM', d: 1, signed: true, noSim: true, hint: IMPACT }),
  rate('dbpm', 'Defensive BPM', 'Impact', NBA_G, f('dbpm'), { short: 'DBPM', d: 1, signed: true, noSim: true, hint: IMPACT }),
  rate('war', 'WAR', 'Impact', NBA_G, f('war'), { d: 1, noSim: true, hint: `Wins above replacement, a season total. ${IMPACT}` }),
  rate('mpg', 'Minutes per game', 'Playing time', NBA_G, mpg, { short: 'MPG', noSim: true }),
];

const nbaHeadline = [
  { label: 'Games', get: (r: Row) => int(r.gp) }, { label: 'MPG', get: fix(mpg, 1) },
  { label: 'PPG', get: fix(div(f('pts'), f('gp')), 1) }, { label: 'RPG', get: fix(div(f('reb'), f('gp')), 1) },
  { label: 'APG', get: fix(div(f('ast'), f('gp')), 1) }, { label: 'TS %', get: fix(times(f('ts_pct'), 100), 1) },
];
const nbaSample = { label: 'minutes', get: f('min'), floor: 500 };
const NBA_GROUP_NAME: Record<string, string> = { G: 'Guard', W: 'Wing', B: 'Big' };
const NBA_TEAM_BG = '#1d428a';

export const NBA: SportPlayersConfig = {
  key: 'nba',
  dataDir: 'nba',
  fullGames: 82,
  gamesField: 'gp',
  modes: [
    { key: 'p36', label: 'Per 36', header: 'Per 36 min', denom: div(f('min'), () => 36) },
    { key: 'p100', label: 'Per 100 poss.', header: 'Per 100 poss.', denom: div(f('poss'), () => 100) },
    TOTALS,
  ],
  groups: [
    { key: 'G', label: 'guards', sample: nbaSample, headline: nbaHeadline },
    { key: 'W', label: 'wings', sample: nbaSample, headline: nbaHeadline },
    { key: 'B', label: 'bigs', sample: nbaSample, headline: nbaHeadline },
  ],
  stats: NBA_STATS,
  poolOptionLabel: 'Compared with',
  poolOptions: [
    { key: 'group', label: 'Own position group', keep: OWN_GROUP, describe: (s) => `NBA, ${s.seasonLabel}` },
    { key: 'all', label: 'All players', keep: () => true, describe: (s) => `NBA, ${s.seasonLabel}`, noun: 'players' },
  ],
  defaultPlayer: '2025:203999',
  headshot: (r) => `https://cdn.nba.com/headshots/nba/latest/1040x760/${r.id}.png`,
  badge: (r) => (r.team ? { text: r.team, bg: NBA_TEAM_BG, ink: '#ffffff' } : null),
  sub: (r) => (r.group ? NBA_GROUP_NAME[r.group] ?? '' : ''),
  dob: (b) => b?.dob ?? null,
  ageDate: (season) => new Date(Date.UTC(season + 1, 1, 1)),
  facts: (r, b) => [
    { label: 'Position', value: r.pos ? `${r.pos}${r.group ? ` (${NBA_GROUP_NAME[r.group]})` : ''}` : null },
    { label: 'Height', value: fmtHeightIn(b?.height_in) },
    { label: 'Weight', value: fmtWeightLb(b?.weight_lb) },
    { label: 'Country', value: b?.country ?? null },
    { label: 'College', value: b?.college && b.college !== 'None' ? b.college : null },
    { label: 'Draft', value: draftText(b) },
  ],
  notes:
    'Regular season only. Guards are G, PG and SG; wings are G-F, F-G, F and SF; bigs are F-C, C-F, C and PF, ' +
    'from the stats.nba.com roster position (ESPN’s where a player was traded or waived before the roster ' +
    'snapshot). Box-score, advanced and tracking numbers are stats.nba.com via SportsDataverse; tracking ' +
    'starts in 2013-14. RAPM, BPM and WAR are SportsDataverse’s own impact model, not an official NBA ' +
    'number. Counting stats follow the rate you pick; percentages and impact numbers do not change. Grey ' +
    'chips are role or style numbers, not quality.',
};

/* ================================================================== */
/* College football (FBS)                                              */
/* ================================================================== */

const CFB_D = ['DL', 'LB', 'DB'];
const CFB_REC = ['WR', 'TE'];
const PBP = 'From play-by-play (SportsDataverse), matched to the player by name and team';
const cfbDropbacks: Get = (r) => {
  const a = num(r.pass_att);
  return a === null ? null : a + (num(r.pass_sacks) ?? 0);
};
const cfbTackles: Get = (r) => {
  const t = num(r.tackles);
  return t === null ? null : t + (num(r.tackle_assists) ?? 0);
};

const CFB_STATS: Stat[] = [
  rate('epa_db', 'EPA per dropback', 'Passing', ['QB'], div(f('pass_epa'), cfbDropbacks), { short: 'EPA/db', d: 2, signed: true, hint: PBP }),
  rate('cpoe', 'CPOE', 'Passing', ['QB'], times(f('pass_cpoe'), 100), { d: 1, signed: true, hint: `Completion % over expected. ${PBP}` }),
  rate('pass_sr', 'Passing success rate', 'Passing', ['QB'], times(f('pass_sr'), 100), { short: 'SR%', unit: '%', hint: PBP }),
  rate('cmp_pct', 'Completion %', 'Passing', ['QB'], div(f('pass_cmp'), f('pass_att'), 100), { short: 'Cmp%', unit: '%', noSim: true }),
  rate('ypa', 'Yards per attempt', 'Passing', ['QB'], div(f('pass_yds'), f('pass_att')), { short: 'Y/A', d: 2 }),
  rate('td_pct', 'TD %', 'Passing', ['QB'], div(f('pass_td'), f('pass_att'), 100), { unit: '%' }),
  rate('int_pct', 'INT %', 'Passing', ['QB'], div(f('pass_int'), f('pass_att'), 100), { unit: '%', lowerBetter: true }),
  rate('sack_pct', 'Sack %', 'Passing', ['QB'], div(f('pass_sacks'), cfbDropbacks, 100), { unit: '%', lowerBetter: true, hint: PBP }),
  rate('ay_att', 'Air yards per attempt', 'Passing', ['QB'], div(f('pass_air_yds'), f('pass_att')), { short: 'AY/A', d: 2, neutral: true, hint: `How far downfield he throws: style. ${PBP}` }),
  count('pass_yds', 'Passing yards', 'Passing', ['QB'], f('pass_yds'), { short: 'Yds', noSim: true }),
  count('pass_td', 'Passing TDs', 'Passing', ['QB'], f('pass_td'), { d: 2, noSim: true }),
  count('qb_rush_yds', 'Rushing yards', 'Rushing', ['QB'], f('rush_yds'), { short: 'RuYds', hint: 'College rushing yards include sack yardage lost' }),
  rate('qb_rush_epa', 'Rush EPA per carry', 'Rushing', ['QB'], div(f('rush_epa'), f('rush_att')), { d: 2, signed: true, noSim: true, hint: PBP }),

  rate('ypc', 'Yards per carry', 'Rushing', ['RB'], div(f('rush_yds'), f('rush_att')), { short: 'Y/C', d: 2 }),
  rate('rush_epa', 'Rush EPA per carry', 'Rushing', ['RB'], div(f('rush_epa'), f('rush_att')), { short: 'EPA/c', d: 2, signed: true, hint: PBP }),
  rate('rush_sr', 'Rushing success rate', 'Rushing', ['RB'], times(f('rush_sr'), 100), { short: 'SR%', unit: '%', hint: PBP }),
  count('rush_yds', 'Rushing yards', 'Rushing', ['RB'], f('rush_yds'), { short: 'Yds' }),
  count('rush_td', 'Rushing TDs', 'Rushing', ['RB'], f('rush_td'), { d: 2, noSim: true }),
  rate('touch_share', 'Touch share', 'Rushing', ['RB'], times(f('touch_share'), 100), { short: 'Tch%', unit: '%', hint: 'Share of his team’s carries and catches' }),
  count('rb_rec_yds', 'Receiving yards', 'Receiving', ['RB'], f('rec_yds'), { short: 'RecYds' }),
  count('rb_targets', 'Targets', 'Receiving', ['RB'], f('targets'), { noSim: true, hint: PBP }),

  count('targets', 'Targets', 'Receiving', CFB_REC, f('targets'), { short: 'Tgt', noSim: true, hint: PBP }),
  rate('tgt_share', 'Target share', 'Receiving', CFB_REC, times(f('target_share'), 100), { short: 'Tgt%', unit: '%' }),
  rate('catch_pct', 'Catch %', 'Receiving', CFB_REC, div(f('rec'), f('targets'), 100), { short: 'Ctch%', unit: '%' }),
  rate('ypt', 'Yards per target', 'Receiving', CFB_REC, div(f('rec_yds'), f('targets')), { short: 'Y/Tgt', d: 2 }),
  rate('rec_epa', 'EPA per target', 'Receiving', CFB_REC, div(f('rec_epa'), f('targets')), { short: 'EPA/t', d: 2, signed: true, hint: PBP }),
  rate('rec_sr', 'Receiving success rate', 'Receiving', CFB_REC, times(f('rec_sr'), 100), { short: 'SR%', unit: '%', noSim: true, hint: PBP }),
  rate('adot', 'Average depth of target', 'Receiving', CFB_REC, div(f('rec_air_yds'), f('targets')), { short: 'aDOT', neutral: true, hint: `Role, not quality. ${PBP}` }),
  rate('yac_rec', 'Yards after catch per reception', 'Receiving', CFB_REC, div(f('rec_yac'), f('rec')), { short: 'YAC/R', d: 2, hint: PBP }),
  count('rec_yds', 'Receiving yards', 'Receiving', CFB_REC, f('rec_yds'), { short: 'Yds', noSim: true }),
  count('rec_td', 'Receiving TDs', 'Receiving', CFB_REC, f('rec_td'), { d: 2, noSim: true }),

  count('tackles', 'Tackles', 'Defence', CFB_D, cfbTackles, { short: 'Tkl', hint: 'Solo plus assisted, from play-by-play' }),
  count('solo', 'Solo tackles', 'Defence', CFB_D, f('tackles'), { short: 'Solo', noSim: true }),
  count('tfl', 'Tackles for loss', 'Defence', CFB_D, f('tfl'), { short: 'TFL', d: 2, hint: 'ESPN box score; blank where it was not published' }),
  count('sacks', 'Sacks', 'Defence', CFB_D, f('sacks'), { short: 'Sk', d: 2 }),
  count('hurries', 'QB hurries', 'Defence', CFB_D, f('hurries'), { short: 'Hur', d: 2, noSim: true, hint: 'ESPN box score; blank where it was not published' }),
  count('pbu', 'Pass breakups', 'Defence', CFB_D, f('pbu'), { short: 'PBU', d: 2 }),
  count('def_int', 'Interceptions', 'Defence', CFB_D, f('def_int'), { short: 'INT', d: 2 }),
  count('ff', 'Forced fumbles', 'Defence', CFB_D, f('forced_fumbles'), { short: 'FF', d: 2, noSim: true }),

  rate('fg_pct', 'FG %', 'Kicking', ['K'], div(f('fg_made'), f('fg_att'), 100), { unit: '%' }),
  rate('fg_039', 'FG % under 40', 'Kicking', ['K'], div(f('fg_made_0_39'), f('fg_att_0_39'), 100), { short: '<40', unit: '%' }),
  rate('fg_4049', 'FG % 40-49', 'Kicking', ['K'], div(f('fg_made_40_49'), f('fg_att_40_49'), 100), { short: '40-49', unit: '%' }),
  rate('fg_50', 'FG % 50+', 'Kicking', ['K'], div(f('fg_made_50'), f('fg_att_50'), 100), { short: '50+', unit: '%', noSim: true }),
  rate('xp_pct', 'Extra point %', 'Kicking', ['K'], div(f('xp_made'), f('xp_att'), 100), { short: 'XP%', unit: '%' }),
  count('fg_made', 'Field goals made', 'Kicking', ['K'], f('fg_made'), { short: 'FGM', d: 2 }),

  rate('punt_avg', 'Gross average', 'Punting', ['P'], div(f('punt_yds'), f('punts')), { short: 'Gross' }),
  rate('punt_net', 'Net average', 'Punting', ['P'], div(f('punt_net_yds'), f('punts')), { short: 'Net' }),
  rate('punt_in20', 'Inside the 20 %', 'Punting', ['P'], div(f('punt_in20'), f('punts'), 100), { short: 'In20%', unit: '%' }),
  rate('punt_tb', 'Touchback %', 'Punting', ['P'], div(f('punt_tb'), f('punts'), 100), { short: 'TB%', unit: '%', lowerBetter: true }),
  count('punts', 'Punts', 'Punting', ['P'], f('punts'), { neutral: true, noSim: true }),
];

const cfbDefHeadline = [
  GAMES, { label: 'Tackles', get: (r: Row) => int(cfbTackles(r)) }, { label: 'TFL', get: fix(f('tfl'), 1) },
  { label: 'Sacks', get: fix(f('sacks'), 1) }, { label: 'INT', get: (r: Row) => int(r.def_int) },
  { label: 'PBU', get: (r: Row) => int(r.pbu) },
];
const cfbRecHeadline = [
  GAMES, { label: 'Targets', get: (r: Row) => int(r.targets) }, { label: 'Rec', get: (r: Row) => int(r.rec) },
  { label: 'Yards', get: (r: Row) => int(r.rec_yds) }, { label: 'TD', get: (r: Row) => int(r.rec_td) },
  { label: 'Yds/G', get: pg(f('rec_yds')) },
];
const cfbDefSample = { label: 'tackles', get: cfbTackles, floor: 20 };
const P5_BG = '#7c2d12';
const G5_BG = '#475569';
const fbs: PoolOption = { key: 'fbs', label: 'All FBS', keep: OWN_GROUP, describe: (s) => `FBS, ${s.seasonLabel}` };
const power: PoolOption = {
  key: 'p5', label: 'Power conferences', keep: (c, s) => c.group === s.group && c.p5 === 1,
  describe: (s) => `power conferences only, ${s.seasonLabel}`,
};

export const CFB: SportPlayersConfig = {
  key: 'cfb',
  dataDir: 'cfb',
  fullGames: 12,
  gamesField: 'games',
  modes: [PER_GAME, TOTALS],
  groups: [
    { key: 'QB', label: 'quarterbacks', sample: { label: 'pass attempts', get: f('pass_att'), floor: 100 },
      headline: [GAMES, { label: 'Yards', get: (r) => int(r.pass_yds) }, { label: 'TD', get: (r) => int(r.pass_td) },
        { label: 'INT', get: (r) => int(r.pass_int) }, { label: 'Cmp %', get: fix(div(f('pass_cmp'), f('pass_att'), 100), 1) },
        { label: 'EPA/db', get: fix(div(f('pass_epa'), cfbDropbacks), 2) }] },
    { key: 'RB', label: 'running backs', sample: { label: 'carries', get: f('rush_att'), floor: 60 },
      headline: [GAMES, { label: 'Carries', get: (r) => int(r.rush_att) }, { label: 'Rush yds', get: (r) => int(r.rush_yds) },
        { label: 'Rush TD', get: (r) => int(r.rush_td) }, { label: 'Y/C', get: fix(div(f('rush_yds'), f('rush_att')), 2) },
        { label: 'Rec yds', get: (r) => int(r.rec_yds) }] },
    { key: 'WR', label: 'wide receivers', sample: { label: 'targets', get: f('targets'), floor: 25 }, headline: cfbRecHeadline },
    { key: 'TE', label: 'tight ends', sample: { label: 'targets', get: f('targets'), floor: 25 }, headline: cfbRecHeadline },
    { key: 'OL', label: 'offensive linemen', sample: { label: 'games', get: () => 0, floor: 0 }, headline: [],
      note: 'There are no public individual stats for college offensive linemen, and no public snap counts for anyone in college football. This page shows his bio and team only.' },
    { key: 'DL', label: 'defensive linemen', sample: cfbDefSample, headline: cfbDefHeadline },
    { key: 'LB', label: 'linebackers', sample: cfbDefSample, headline: cfbDefHeadline },
    { key: 'DB', label: 'defensive backs', sample: cfbDefSample, headline: cfbDefHeadline },
    { key: 'K', label: 'kickers', sample: { label: 'field-goal attempts', get: f('fg_att'), floor: 8 },
      headline: [GAMES, { label: 'FG', get: (r) => `${int(r.fg_made)}/${int(r.fg_att)}` }, { label: 'FG %', get: fix(div(f('fg_made'), f('fg_att'), 100), 1) },
        { label: 'XP', get: (r) => `${int(r.xp_made)}/${int(r.xp_att)}` }] },
    { key: 'P', label: 'punters', sample: { label: 'punts', get: f('punts'), floor: 20 },
      headline: [GAMES, { label: 'Punts', get: (r) => int(r.punts) }, { label: 'Gross', get: fix(div(f('punt_yds'), f('punts')), 1) },
        { label: 'Net', get: fix(div(f('punt_net_yds'), f('punts')), 1) }, { label: 'Inside 20', get: (r) => int(r.punt_in20) }] },
  ],
  stats: CFB_STATS,
  poolOptionLabel: 'Compared with',
  poolOptions: [fbs, power],
  defaultPlayer: '2025:5079712',
  headshot: (r) => `https://a.espncdn.com/i/headshots/college-football/players/full/${r.id}.png`,
  badge: (r) => (r.conf ? { text: r.conf, bg: r.p5 === 1 ? P5_BG : G5_BG, ink: '#ffffff' } : null),
  sub: (r) => [r.team, r.pos].filter(Boolean).join(' · '),
  dob: (b) => b?.dob ?? null,
  ageDate: (season) => new Date(Date.UTC(season, 10, 1)),
  facts: (r, b) => [
    { label: 'Position', value: r.pos ? `${r.pos}${r.group && r.group !== r.pos ? ` (${r.group} group)` : ''}` : (r.group ?? null) },
    { label: 'Class', value: r.class ?? null },
    { label: 'Height', value: fmtHeightIn(b?.height_in) },
    { label: 'Weight', value: fmtWeightLb(b?.weight_lb) },
    { label: 'Hometown', value: b?.hometown ?? null },
    { label: 'Conference', value: r.conf ? `${r.conf}${r.p5 === 1 ? ' (power)' : ''}` : null },
  ],
  notes:
    'FBS only, bowl games included. Each player is ranked against his own position group in that season, across ' +
    'all of FBS or power conferences only (SEC, Big Ten, Big 12, ACC, Notre Dame, and the Pac-12 through 2023). ' +
    'Box-score numbers are ESPN’s. EPA, CPOE, success rate, air yards, targets, sacks, pass breakups and ' +
    'forced fumbles come from SportsDataverse’s play-by-play tables, which carry player names rather than ids: ' +
    'they are matched to the box score by name and team, and a line that does not match is left blank rather ' +
    'than guessed (about 5% of targets). Tackles for loss and hurries are box-score only and missing for most ' +
    'players before 2025. College has no public snap counts, so pools use attempts, carries, targets and ' +
    'tackles as the sample floor. Birth dates are published for very few college players. To keep files small, ' +
    'a player needs a pass attempt, five carries, three catches, five tackles or a kick to be listed.',
};

export const SPORT_PLAYER_CONFIGS: Record<string, SportPlayersConfig> = { nfl: NFL, nba: NBA, cfb: CFB };

export { fmtDate };
