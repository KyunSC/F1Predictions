"""Choose picks for F1 Unchained's "UNCHAINED RaceWeek" predictor game by expected game points.

The game (https://www.unchainedmediainc.com/game2) locks when qualifying starts, so this is a
pre-qualifying model. It simulates the whole weekend jointly (qualifying order, DNFs, race
order, fastest lap, opening-lap overtakes, fastest pit stop), scores every candidate pick on the
simulated weekends with the game's rules, and keeps the picks with the highest mean score. A
joint simulation is needed because three bonuses span categories (clean sweep, grid oracle,
pit-wall master).

Inputs (nothing about the target's qualifying, sprint or race is ever loaded):
- results/unchained/outcomes_<year>.json (collect_unchained_data.py): each finished Grand Prix's
  classification, qualifying, opening-lap overtakes and the game's category outcomes;
- results/awards/weekend_sessions_<year>.json (collect_award_data.py): practice best laps;
- results/awards/dhl_pit_stops_<year>.json: DHL's top stops, through predict_pit_stop's model.

Leakage rules. The lock is the earlier of the target's Qualifying and Sprint Qualifying starts.
Training races start strictly before the lock, ordered by RaceStartUtc. Of the target weekend
only practice sessions (FP1-FP3) that start before the lock are read, never Q or SQ. In the
backtest the target's own row of the outcomes file supplies its name and schedule times to the
model and nothing else; its outcomes are read only to score the picks afterwards.

Model. Positions become normal scores. A driver's form is the recency-weighted mean of earlier
scores, shrunk towards the current team's. Qualifying score ~ form (+ practice score when the
weekend has practice before the lock); race score among finishers ~ race form + simulated grid
score; fastest-lap score ~ fastest-lap form. Coefficients and noise are least squares on earlier
races, where each row's form uses only races before that row. DNFs are Bernoulli with a rate
shrunk towards the field's, retiring at a lap fraction drawn from earlier retirements. Opening-
lap overtakes are Poisson with a rate by grid position times a shrunk driver multiplier.

Rule readings the game page does not settle (see ASSUMPTIONS) are fixed here and listed in every
output.

Run: python predict_unchained.py --event "Las Vegas Grand Prix" [--now ISO] [--sims 20000]
     python predict_unchained.py --backtest
     python predict_unchained.py --score results/unchained/picks_2026_las_vegas.json
"""
import argparse
import itertools
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd
from scipy import stats

import collect_award_data as ad
import predict_pit_stop as pp

ROOT = ad.ROOT
OUT_DIR = ROOT / 'results' / 'unchained'
AWARDS_DIR = ad.OUT_DIR
DEFAULT_YEAR = 2026
DEFAULT_EVENT = 'Las Vegas Grand Prix'

# Game points, as read on the game page on 2026-11-15.
TOP5_EXACT = (4, 5, 7, 9, 12)
TOP5_ANY = 3
POLE, FASTEST_LAP, GAINER, LOSER, SHAKER, BASEMENT = 6, 5, 5, 5, 7, 7
CONSTRUCTORS = (4, 6, 8)
PIT_STOP = 4
DUO = 15
CVA_SLOT, CVA_PERFECT = 2, 5
DNF_HIT, DNF_MISS = 8, -2
CLEAN_SWEEP, GRID_ORACLE, PIT_WALL = 5, 6, 5
CVA_DRIVERS = ('HUL', 'BOR', 'PER', 'BOT')
RACE_POINTS = (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)
DUO_DNF_GAP = 20
CATEGORIES = ('top5', 'pole', 'fastest_lap', 'gainer', 'loser', 'shaker', 'basement', 'constructors',
              'pit_stop', 'duo', 'cva', 'first_dnf', 'clean_sweep', 'grid_oracle', 'pit_wall')
ASSUMPTIONS = (
    'Constructor P1-P3 are the teams ranked by points scored in that Grand Prix, ties broken by the best '
    'finishing position.',
    'Efficient duo pays a flat 15 to the team with the smallest gap in finishing positions (the page reads '
    '"15 — GAP"); a team with a retired car has a gap of 20.',
    'A first-DNF pick in a race without a retirement is a miss (-2); a voided card pays 0.',
    'Ties (biggest gainer or loser, opening-lap overtakes, pit stop, efficient duo) pay every tied pick.',
    'On a sprint weekend picks lock at the earlier of Sprint Qualifying and Qualifying, and the picks are '
    'for the Grand Prix.',
    'The grid is the qualifying order: grid penalties are not modelled.',
    "The entry list is the latest earlier race's: after a one-race stand-in, the stand-in is assumed "
    'to race again and the regular driver cannot be picked.',
)

# Model settings, fixed up front and never tuned on the backtest folds.
MIN_TRAIN_RACES = 4       # same floor as the notebook and the award scripts
HALF_LIFE = 8             # races, as in predict_pit_stop
FORM_PRIOR_RACES = 2      # a driver's form is shrunk to the team's with this many pseudo-races
DNF_PRIOR_RACES = 5       # as in predict_fastest_lap
DEFAULT_DNF = 0.1
MIN_ROWS = 40             # fewer usable rows than this and a regression falls back to its default
MIN_SIGMA = 0.2
MIN_DNF_SAMPLES = 5
CLASSIFIED_DISTANCE = 0.9  # a retired car past this share of the distance is classified and scores
FASTEST_LAP_DISTANCE = 0.5  # a retired car needs this share of the distance to hold the fastest lap
LAP1_BUCKETS = (5, 10, 16)  # grid positions 1-5, 6-10, 11-16, 17+
LAP1_PRIOR_ROWS = 10
LAP1_PRIOR_COUNT = 3.0
N_SIMS = 20000
PIT_SIMS = 20000
SEED = 0
BOOTSTRAP = 2000
MAX_PASSES = 10
SAME_LAP = 1 / 60  # two retirements this close in race distance are on the same lap


# ---------------------------------------------------------------------------------------------
# Loading and the leakage boundary


def utc(value):
    ts = pd.Timestamp(value)
    return ts.tz_localize('UTC') if ts.tzinfo is None else ts.tz_convert('UTC')


def slug(text):
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', '_', text.lower().replace(' grand prix', '')).strip('_')


def load_outcomes(path):
    """The collector's races, oldest first, with their times parsed."""
    data = json.loads(Path(path).read_text())
    races = []
    for race in data['races']:
        race = dict(race)
        for key in ('RaceStartUtc', 'QualifyingStartUtc', 'SprintQualifyingStartUtc', 'LockUtc'):
            race[key] = utc(race[key]) if race.get(key) else None
        if race['RaceStartUtc'] is None or race['LockUtc'] is None:
            raise ValueError(f"{race.get('EventName')}: no race start or lock time in {Path(path).name}")
        if not race.get('drivers'):
            continue  # no classification yet: not a finished race for training or scoring
        races.append(race)
    return sorted(races, key=lambda r: r['RaceStartUtc'])


def target_meta(race):
    """The only fields of a target's own row that the model may see: its name and schedule."""
    return dict(EventName=race['EventName'], Round=race.get('Round'), RaceStartUtc=race['RaceStartUtc'],
                LockUtc=race['LockUtc'])


def schedule_target(year, event):
    """A target from FastF1's schedule: name, round, race start and lock (first qualifying start)."""
    schedule = ad._schedule(year)
    hits = schedule[schedule['EventName'] == event]
    if len(hits) != 1:
        raise ValueError(f'{len(hits)} events called {event!r} in the {year} schedule')
    row = hits.iloc[0]
    start = ad._slot_start(row, ad.RACE_SESSION)
    locks = [t for t in (ad._slot_start(row, name) for name in ('Qualifying', 'Sprint Qualifying')) if t is not None]
    if start is None or not locks:
        raise ValueError(f'{year} {event} has no race or qualifying session in the schedule')
    number = row.get('RoundNumber')
    return dict(EventName=event, Round=None if pd.isna(number) else int(number), RaceStartUtc=start,
                LockUtc=min(locks))


def training_races(races, target):
    """Races that started strictly before the target's lock, oldest first. The target itself and
    anything later never pass, whatever the file holds."""
    lock = target['LockUtc']
    train = [r for r in races if r['RaceStartUtc'] < lock and r['EventName'] != target['EventName']]
    check_training(train, target)
    if len(train) < MIN_TRAIN_RACES:
        raise ValueError(f'{len(train)} races before {target["EventName"]}; at least {MIN_TRAIN_RACES} are needed')
    return train


def check_training(train, target):
    for race in train:
        if race['RaceStartUtc'] >= target['LockUtc'] or race['EventName'] == target['EventName']:
            raise ValueError(f"{race['EventName']} reached the training data of {target['EventName']}")


def load_weekend(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=['EventName', 'Session', 'SessionStartUtc', 'Driver', 'BestLapRatio'])
    frame = pd.DataFrame(json.loads(path.read_text())['rows'])
    frame['SessionStartUtc'] = pd.to_datetime(frame['SessionStartUtc'], utc=True)
    return frame


def practice_scores(weekend, event, lock):
    """Each driver's mean normal score over the event's practice sessions that start before the
    lock. Qualifying and sprint qualifying rows are never read, even ones dated before the lock."""
    rows = weekend[(weekend['EventName'] == event) & weekend['Session'].isin(ad.PRACTICE)
                   & (weekend['SessionStartUtc'] < lock)]
    if rows.empty:
        return pd.Series(dtype=float)
    scores = [rank_scores(session.set_index('Driver')['BestLapRatio']) for _, session in rows.groupby('Session')]
    return pd.concat(scores, axis=1).mean(axis=1)


def load_stops(path, year=None):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=['EventName', 'RaceStartUtc', 'Team', 'Duration', 'Irregular'])
    data = json.loads(path.read_text())
    if year is not None and data.get('year') is not None and int(data['year']) != int(year):
        raise ValueError(f"{path.name} is for {data['year']}, not {year}")
    stops = pd.DataFrame(data['rows'])
    stops['RaceStartUtc'] = pd.to_datetime(stops['RaceStartUtc'], utc=True)
    stops['Duration'] = stops['Duration'].astype(float)
    stops['Irregular'] = stops['Irregular'].fillna(False).astype(bool)
    return stops


def check_stops(stops, starts):
    """DHL rows must agree with the outcomes file on each race's start, and with DHL_EVENT_IDS on
    its event id (as predict_pit_stop.load_stops checks): a row with a wrong start could pass the
    lock filter for a race that had not happened."""
    known = stops[stops['EventName'].isin(starts)]
    wrong = known[known['RaceStartUtc'] != known['EventName'].map(starts)]
    if len(wrong):
        raise ValueError(f"{wrong['EventName'].iloc[0]}: DHL stops and outcomes disagree on the race start")
    if 'EventId' in stops and len(stops):
        ids = ad.DHL_EVENT_IDS.get(int(stops['RaceStartUtc'].iloc[0].year), {})
        named = stops[stops['EventName'].isin(ids) & stops['EventId'].notna()]
        bad = named[named['EventId'] != named['EventName'].map(ids)]
        if len(bad):
            raise ValueError(f"{bad['EventName'].iloc[0]}: DHL event id {bad['EventId'].iloc[0]} does not match "
                             'DHL_EVENT_IDS')


def pit_probabilities(stops, lock, teams, n_sims=PIT_SIMS, notes=None, starts=None):
    """P(fastest stop) per team from predict_pit_stop's censored model on races before the lock;
    uniform when there are too few, or when the data or the fit fails (the reason goes to `notes`),
    so one bad pit-stop file costs this category only."""
    try:
        check_stops(stops, starts or {})
    except ValueError as error:
        if notes is not None:
            notes.append(f'fastest pit stop: uniform over the teams ({error})')
        return np.full(len(teams), 1 / len(teams))
    earlier = stops[stops['RaceStartUtc'] < lock]
    if starts:  # only races the outcomes file knows started before the lock: never the target's stops
        earlier = earlier[earlier['EventName'].map(starts).lt(lock).fillna(False).astype(bool)]
    if earlier['EventName'].nunique() < pp.MIN_TRAIN_RACES:
        if notes is not None:
            notes.append(f"fastest pit stop: uniform over the teams ({earlier['EventName'].nunique()} earlier "
                         f'races with DHL stops, {pp.MIN_TRAIN_RACES} needed)')
        return np.full(len(teams), 1 / len(teams))
    try:
        probs = pp.censored_normal(pp.team_bests(earlier, teams), n_sims=n_sims)['probs']
    except (RuntimeError, ValueError) as error:  # no fit, or DHL rows the model cannot use
        if notes is not None:
            notes.append(f'fastest pit stop: uniform over the teams ({error})')
        return np.full(len(teams), 1 / len(teams))
    probs = probs.reindex(teams).fillna(0.0).to_numpy()
    if not probs.sum() > 0:  # no fitted team is in `teams` (a name mismatch)
        if notes is not None:
            notes.append('fastest pit stop: uniform over the teams (no fitted team matches the entry list)')
        return np.full(len(teams), 1 / len(teams))
    return probs / probs.sum()


# ---------------------------------------------------------------------------------------------
# Features


def rank_scores(values, ascending=True):
    """Normal scores of the ranks of the non-missing values: the best gets the highest score."""
    values = pd.to_numeric(values, errors='coerce').dropna()
    if values.empty:
        return pd.Series(dtype=float)
    ranks = values.rank(method='average', ascending=ascending)
    return pd.Series(stats.norm.ppf((len(values) - ranks + 0.5) / len(values)), index=values.index)


def position_scores(n):
    """Normal scores of positions 1..n."""
    return stats.norm.ppf((n - np.arange(1, n + 1) + 0.5) / n)


COLUMNS = ['Driver', 'Team', 'Grid', 'Position', 'Laps', 'Dnf', 'Dns', 'QualiPosition', 'Lap1Overtakes',
           'FastestLapRank']


def race_frame(race, practice):
    """One row per driver of a finished race, with normal scores for qualifying (Zq), the race
    among finishers (Zr), the fastest lap (Zfl) and practice (Zp)."""
    frame = pd.DataFrame(race['drivers']).reindex(columns=COLUMNS).set_index('Driver', drop=False)
    for column in ('Dnf', 'Dns'):
        frame[column] = frame[column].fillna(False).astype(bool)
    finished = ~frame['Dnf'] & ~frame['Dns'] & frame['Position'].notna()
    frame['Zq'] = rank_scores(frame['QualiPosition'])
    frame['Zr'] = rank_scores(frame.loc[finished, 'Position'])
    frame['Zfl'] = rank_scores(frame['FastestLapRank'])
    frame['Zp'] = practice
    started = ~frame['Dns']
    laps = pd.to_numeric(frame['Laps'], errors='coerce')
    frame['LapFraction'] = laps / laps.max() if laps.max() > 0 else np.nan
    grid = pd.to_numeric(frame['Grid'], errors='coerce')
    frame['GridSlot'] = grid.where(grid > 0, started.sum())  # a pit-lane start counts as last
    frame.loc[~started, 'GridSlot'] = np.nan
    return frame


def form(history, column, drivers, team_of, half_life=HALF_LIFE, prior=FORM_PRIOR_RACES):
    """Recency-weighted mean of `column` over `history` (frames, oldest first) for each driver,
    shrunk towards the mean of the driver's current team. Zero without any history."""
    if not history:
        return np.zeros(len(drivers))
    parts = []
    for age, frame in enumerate(reversed(history)):
        part = frame[['Driver', 'Team', column]].dropna(subset=[column]).copy()
        part['W'] = 0.5 ** (age / half_life) if math.isfinite(half_life) else 1.0
        parts.append(part)
    rows = pd.concat(parts, ignore_index=True)
    rows['WZ'] = rows['W'] * rows[column]
    by_driver = rows.groupby('Driver')[['W', 'WZ']].sum()
    by_team = rows.groupby('Team')[['W', 'WZ']].sum()
    out = np.zeros(len(drivers))
    for i, (driver, team) in enumerate(zip(drivers, team_of)):
        team_mean = by_team.at[team, 'WZ'] / by_team.at[team, 'W'] if team in by_team.index else 0.0
        w, wz = (by_driver.at[driver, 'W'], by_driver.at[driver, 'WZ']) if driver in by_driver.index else (0.0, 0.0)
        out[i] = (wz + prior * team_mean) / (w + prior)
    return out


def training_rows(frames):
    """One row per driver per race from the second race on, with forms built from the races
    before that row's race only."""
    rows = []
    for i in range(1, len(frames)):
        frame = frames[i]
        drivers, teams = list(frame['Driver']), list(frame['Team'])
        part = frame[['Zq', 'Zr', 'Zfl', 'Zp']].copy()
        for name, column in (('FormQ', 'Zq'), ('FormR', 'Zr'), ('FormFl', 'Zfl')):
            part[name] = form(frames[:i], column, drivers, teams)
        rows.append(part)
    columns = ['Zq', 'Zr', 'Zfl', 'Zp', 'FormQ', 'FormR', 'FormFl']
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)


def least_squares(rows, features, target, default):
    """Coefficients (no intercept: scores are centred) and residual SD; `default` when there are
    fewer than MIN_ROWS complete rows."""
    data = rows[[*features, target]].dropna()
    if len(data) < MIN_ROWS:
        return np.array(default[0], dtype=float), float(default[1]), len(data)
    x, y = data[features].to_numpy(float), data[target].to_numpy(float)
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ coef
    sigma = math.sqrt(float(resid @ resid) / max(len(y) - len(features), 1))
    return coef, max(sigma, MIN_SIGMA), len(data)


# ---------------------------------------------------------------------------------------------
# Fitting


@dataclass
class Model:
    drivers: list
    teams: list
    team_index: np.ndarray        # each driver's team, as an index into teams
    mu_q: np.ndarray
    sigma_q: np.ndarray
    race_form: np.ndarray         # race_coef[0] * form
    race_grid: float              # weight of the simulated grid score
    sigma_r: float
    mu_fl: np.ndarray
    sigma_fl: float
    p_dnf: np.ndarray
    dnf_fractions: np.ndarray
    p_void: float
    lap1_rate: np.ndarray         # expected opening-lap overtakes by grid slot (0-based)
    lap1_multiplier: np.ndarray
    pit_probs: np.ndarray
    cva: tuple                    # driver indices of CVA_DRIVERS, or () when one is not entered
    p_no_time: float = 0.0        # chance that a qualifying entry sets no Q1 time
    notes: list = field(default_factory=list)


def no_time_rate(train):
    """Share of qualifying entries without a Q1 time. Such a driver is classified last in
    qualifying but is not the Q1 basement, which is the slowest driver that set a time."""
    rows = [d for race in train for d in race['drivers'] if d.get('QualiPosition') is not None]
    return sum(d.get('Q1Seconds') is None for d in rows) / len(rows) if rows else 0.0


def basement_of(quali_order, no_time):
    """The Q1 basement of each simulated qualifying: the last driver of the order once the
    `no_time` drivers at its back (a count per simulation) are set aside."""
    n, d = quali_order.shape
    return quali_order[np.arange(n), d - 1 - np.minimum(no_time, d - 1)]


def entry_list(train):
    """The drivers and their teams of the latest training race: the entry list assumed for the
    target, whose own entry is not read."""
    last = pd.DataFrame(train[-1]['drivers'])
    return list(last['Driver']), list(last['Team'])


def dnf_rates(frames, drivers):
    started = pd.concat([f.loc[~f['Dns'], ['Driver', 'Dnf']] for f in frames], ignore_index=True)
    field_rate = float(started['Dnf'].mean()) if len(started) else DEFAULT_DNF
    by_driver = started.groupby('Driver')['Dnf'].agg(['sum', 'count'])
    counts = by_driver.reindex(drivers).fillna(0.0)
    return ((counts['sum'] + DNF_PRIOR_RACES * field_rate) / (counts['count'] + DNF_PRIOR_RACES)).to_numpy()


def dnf_timing(train, frames):
    """Lap fractions of earlier retirements, and how often a shared first-retirement lap was
    scored as simultaneous (add-one smoothing)."""
    fractions = np.concatenate([f.loc[f['Dnf'], 'LapFraction'].dropna().to_numpy() for f in frames])
    if len(fractions) < MIN_DNF_SAMPLES:
        fractions = np.linspace(0.0, 0.95, 20)
    shared = voided = 0
    for race, frame in zip(train, frames):
        laps = frame.loc[frame['Dnf'], 'Laps'].dropna()
        void = (race.get('outcomes') or {}).get('first_dnf', {}).get('void')
        if len(laps) and (laps == laps.min()).sum() >= 2 and void is not None:  # undecided races tell nothing
            shared += 1
            voided += bool(void)
    return fractions, (voided + 1) / (shared + 2)


def lap1_bucket(slot):
    return int(np.searchsorted(LAP1_BUCKETS, slot, side='left'))


def lap1_model(frames, drivers, n_slots):
    """Expected opening-lap overtakes by grid slot (bucket means shrunk to the overall mean) and
    each driver's multiplier (observed over expected, shrunk to 1). Races without counts are skipped."""
    rows = pd.concat([f[['Driver', 'GridSlot', 'Lap1Overtakes']] for f in frames], ignore_index=True)
    rows['Lap1Overtakes'] = pd.to_numeric(rows['Lap1Overtakes'], errors='coerce')  # an all-None race is object dtype
    rows = rows.dropna()
    if rows.empty:
        return np.zeros(n_slots), np.ones(len(drivers))
    rows['Bucket'] = rows['GridSlot'].map(lap1_bucket)
    overall = float(rows['Lap1Overtakes'].mean())
    stats_ = rows.groupby('Bucket')['Lap1Overtakes'].agg(['sum', 'count'])
    stats_ = stats_.reindex(range(len(LAP1_BUCKETS) + 1)).fillna(0.0)
    bucket_rate = (stats_['sum'] + LAP1_PRIOR_ROWS * overall) / (stats_['count'] + LAP1_PRIOR_ROWS)
    rows['Expected'] = rows['Bucket'].map(bucket_rate)
    by_driver = rows.groupby('Driver')[['Lap1Overtakes', 'Expected']].sum().reindex(drivers).fillna(0.0)
    multiplier = (by_driver['Lap1Overtakes'] + LAP1_PRIOR_COUNT) / (by_driver['Expected'] + LAP1_PRIOR_COUNT)
    rate = np.array([bucket_rate[lap1_bucket(slot)] for slot in range(1, n_slots + 1)])
    return rate, multiplier.to_numpy()


def fit_model(train, target, weekend, pit_probs, teams):
    """Fit everything the simulation needs from the training races and the target's practice
    before the lock. `target` carries only its name and times."""
    check_training(train, target)
    frames = [race_frame(r, practice_scores(weekend, r['EventName'], r['LockUtc'])) for r in train]
    drivers, driver_teams = entry_list(train)
    unknown = sorted(set(driver_teams) - set(teams))
    if unknown:
        raise ValueError(f'unknown teams in the outcomes file: {", ".join(unknown)}')
    rows = training_rows(frames)
    notes = []

    form_q, form_r, form_fl = (form(frames, c, drivers, driver_teams) for c in ('Zq', 'Zr', 'Zfl'))
    plain, plain_sigma, _ = least_squares(rows, ['FormQ'], 'Zq', ([1.0], 0.8))
    mu_q, sigma_q = plain[0] * form_q, np.full(len(drivers), plain_sigma)
    practice = practice_scores(weekend, target['EventName'], target['LockUtc']).reindex(drivers).to_numpy(float)
    if np.isfinite(practice).any():
        both, both_sigma, n = least_squares(rows, ['FormQ', 'Zp'], 'Zq', (None, 0.0))
        if n >= MIN_ROWS:
            seen = np.isfinite(practice)
            mu_q = np.where(seen, both[0] * form_q + both[1] * np.nan_to_num(practice), mu_q)
            sigma_q = np.where(seen, both_sigma, sigma_q)
            notes.append(f'practice before the lock used for {int(seen.sum())} drivers')
        else:
            notes.append(f'practice before the lock not used: {n} training rows have practice, '
                         f'{MIN_ROWS} needed to fit its weight')
    else:
        notes.append('no practice before the lock: qualifying is predicted from season form only')
    race_coef, sigma_r, _ = least_squares(rows, ['FormR', 'Zq'], 'Zr', ([0.5, 0.5], 0.8))
    fl_coef, sigma_fl, _ = least_squares(rows, ['FormFl'], 'Zfl', ([1.0], 0.9))

    fractions, p_void = dnf_timing(train, frames)
    lap1_rate, lap1_multiplier = lap1_model(frames, drivers, len(drivers))
    cva = tuple(drivers.index(d) for d in CVA_DRIVERS) if all(d in drivers for d in CVA_DRIVERS) else ()
    if not cva:
        notes.append('not all four Caddy vs Audi drivers were entered in the latest race')
    return Model(drivers=drivers, teams=list(teams), team_index=np.array([teams.index(t) for t in driver_teams]),
                 mu_q=mu_q, sigma_q=sigma_q, race_form=race_coef[0] * form_r, race_grid=float(race_coef[1]),
                 sigma_r=sigma_r, mu_fl=fl_coef[0] * form_fl, sigma_fl=sigma_fl, p_dnf=dnf_rates(frames, drivers),
                 dnf_fractions=fractions, p_void=p_void, lap1_rate=lap1_rate, lap1_multiplier=lap1_multiplier,
                 pit_probs=np.asarray(pit_probs, dtype=float), cva=cva, p_no_time=no_time_rate(train),
                 notes=notes)


# ---------------------------------------------------------------------------------------------
# Outcomes as arrays: n simulated weekends, or one real one


@dataclass
class Outcomes:
    """Category outcomes of n weekends. Driver and team values are indices; -1 means unknown.
    Boolean matrices mark every winner of a category that can tie."""
    top5: np.ndarray        # (n, 5) drivers
    pole: np.ndarray        # (n,)
    fastest_lap: np.ndarray
    gainer: np.ndarray      # (n, drivers) bool
    loser: np.ndarray
    shaker: np.ndarray
    basement: np.ndarray    # (n,)
    constructors: np.ndarray  # (n, 3) teams
    pit_stop: np.ndarray    # (n, teams) bool
    duo: np.ndarray
    cva: np.ndarray         # (n, 4) drivers in finishing order
    first_dnf: np.ndarray   # (n, teams) bool
    dnf_void: np.ndarray    # (n,) bool

    def __len__(self):
        return len(self.pole)


def _inverse(order):
    """Positions (0-based) from an (n, k) array of indices in finishing order."""
    position = np.empty_like(order)
    np.put_along_axis(position, order, np.broadcast_to(np.arange(order.shape[1]), order.shape), axis=1)
    return position


def simulate(model, n=N_SIMS, seed=SEED):
    """n joint weekends from the fitted model."""
    rng = np.random.default_rng(seed)
    d, t = len(model.drivers), len(model.teams)
    quali = model.mu_q + model.sigma_q * rng.standard_normal((n, d))
    quali_order = np.argsort(-quali, axis=1)
    grid = _inverse(quali_order)
    # Its own stream, so the other draws do not depend on this rate.
    no_time = np.random.default_rng([seed, 1]).binomial(d, model.p_no_time, size=n)

    dnf = rng.random((n, d)) < model.p_dnf
    fraction = rng.choice(model.dnf_fractions, size=(n, d))
    # Later-lap retirements get a continuous time; opening-lap ones stay at 0 and can coincide.
    fraction = np.where(fraction > 0, np.clip(fraction + rng.uniform(-0.05, 0.05, (n, d)), 1e-6, 0.999), 0.0)
    race = model.race_form + model.race_grid * position_scores(d)[grid] + model.sigma_r * rng.standard_normal((n, d))
    order = np.argsort(-np.where(dnf, -1e3 + fraction + 1e-9 * rng.random((n, d)), race), axis=1)
    position = _inverse(order)

    gain = grid - position
    points = np.zeros(d)
    paying = min(d, len(RACE_POINTS))
    points[:paying] = RACE_POINTS[:paying]
    scored = np.where(dnf & (fraction < CLASSIFIED_DISTANCE), 0.0, points[position])  # as Jolpica's points
    membership = np.zeros((d, t))
    membership[np.arange(d), model.team_index] = 1.0
    team_points = scored @ membership
    best_finish = np.full((n, t), d, dtype=float)
    # As the collector: a team with one car (or a retired car) has the DNF gap, and a team with
    # no car is not classified, so it can win neither the duo nor a constructors' place.
    gap = np.full((n, t), np.inf)
    entered = np.zeros(t, dtype=bool)
    for team in range(t):
        cars = np.flatnonzero(model.team_index == team)
        if len(cars):
            entered[team] = True
            best_finish[:, team] = position[:, cars].min(axis=1)
            gap[:, team] = DUO_DNF_GAP
        if len(cars) == 2:
            a, b = cars
            gap[:, team] = np.where(dnf[:, a] | dnf[:, b], DUO_DNF_GAP, np.abs(position[:, a] - position[:, b]))
    constructors = np.argsort(-np.where(entered, team_points * 100 - best_finish, -np.inf), axis=1)[:, :3]

    eligible = ~dnf | (fraction >= FASTEST_LAP_DISTANCE)
    lap = np.where(eligible, model.mu_fl + model.sigma_fl * rng.standard_normal((n, d)), -np.inf)
    overtakes = rng.poisson(model.lap1_rate[grid] * model.lap1_multiplier)
    most = overtakes.max(axis=1, keepdims=True)

    retired_at = np.where(dnf, fraction, np.inf)
    first_at = retired_at.min(axis=1, keepdims=True)
    any_dnf = np.isfinite(first_at[:, 0])
    shared = (retired_at <= first_at + SAME_LAP).sum(axis=1) >= 2  # as dnf_timing: the same lap, any lap
    first = np.argmin(retired_at + 1e-9 * rng.random((n, d)), axis=1)
    first_dnf = np.zeros((n, t), dtype=bool)
    first_dnf[np.flatnonzero(any_dnf), model.team_index[first[any_dnf]]] = True
    void = any_dnf & shared & (rng.random(n) < model.p_void)

    pit = np.zeros((n, t), dtype=bool)
    pit[np.arange(n), rng.choice(t, size=n, p=model.pit_probs)] = True
    if model.cva:
        four = np.array(model.cva)
        cva = four[np.argsort(position[:, four], axis=1)]
    else:
        cva = np.full((n, 4), -1)
    return Outcomes(top5=order[:, :5], pole=quali_order[:, 0], fastest_lap=np.argmax(lap, axis=1),
                    gainer=gain == gain.max(axis=1, keepdims=True), loser=gain == gain.min(axis=1, keepdims=True),
                    shaker=(overtakes == most) & (most > 0), basement=basement_of(quali_order, no_time),
                    constructors=constructors, pit_stop=pit, duo=gap == gap.min(axis=1, keepdims=True),
                    cva=cva, first_dnf=first_dnf, dnf_void=void)


def actual_outcomes(outcomes, drivers, teams):
    """A real race's category outcomes as a one-row Outcomes. Drivers the model did not know are
    given indices after the model's, so no pick can match them. A missing category matches nothing."""
    names = list(drivers) + sorted({d for d in _driver_names(outcomes) if d not in drivers})
    index = {d: i for i, d in enumerate(names)}
    team_index = {t: i for i, t in enumerate(teams)}

    def one(value):
        return np.array([index.get(value, -1) if value else -1])

    def driver_set(values):
        row = np.zeros((1, len(names)), dtype=bool)
        row[0, [index[v] for v in values or []]] = True
        return row

    def team_set(values):
        row = np.zeros((1, len(teams)), dtype=bool)
        row[0, [team_index[v] for v in values or [] if v in team_index]] = True
        return row

    def fixed(values, size, lookup):
        values = list(values or [])[:size]
        return np.array([[lookup.get(v, -1) for v in values] + [-1] * (size - len(values))])

    dnf = outcomes.get('first_dnf') or {}
    # void null, or no first_dnf record at all: the first retirement is not known, so the pick is
    # not scored (0, as a void card).
    unscored = (not dnf or bool(dnf.get('void'))
                or (dnf.get('void', False) is None and not dnf.get('none')))
    return Outcomes(
        top5=fixed(outcomes.get('top5'), 5, index), pole=one(outcomes.get('pole')),
        fastest_lap=one(outcomes.get('fastest_lap')), gainer=driver_set(outcomes.get('biggest_gainer')),
        loser=driver_set(outcomes.get('biggest_loser')), shaker=driver_set(outcomes.get('lap1_shaker')),
        basement=one(outcomes.get('q1_basement')),
        constructors=fixed([c['Team'] for c in outcomes.get('constructors') or []], 3, team_index),
        pit_stop=team_set(outcomes.get('fastest_pit_stop')),
        duo=team_set((outcomes.get('efficient_duo') or {}).get('teams')),
        cva=fixed(outcomes.get('caddy_vs_audi'), 4, index),
        first_dnf=team_set([] if unscored else dnf.get('teams')), dnf_void=np.array([unscored]))


def _driver_names(outcomes):
    names = [*(outcomes.get('top5') or []), outcomes.get('pole'), outcomes.get('fastest_lap'),
             outcomes.get('q1_basement'), *(outcomes.get('caddy_vs_audi') or [])]
    for key in ('biggest_gainer', 'biggest_loser', 'lap1_shaker'):
        names += outcomes.get(key) or []
    return [n for n in names if n]


# ---------------------------------------------------------------------------------------------
# The game's scoring


def _column(matrix, index):
    """Column `index` of a per-driver or per-team outcome matrix; all False when the index names
    nobody (an unknown pick is negative, and must not wrap round to the end of the row)."""
    if 0 <= index < matrix.shape[1]:
        return matrix[:, index]
    return np.zeros(len(matrix), dtype=bool)


def score(picks, outcomes):
    """Game points by category for one set of picks on each weekend in `outcomes`: a dict of
    (n,) arrays. Picks hold indices: top5 (5 drivers), pole, fastest_lap, gainer, loser, shaker,
    basement, constructors (3 teams), pit_stop, duo, cva (4 drivers), first_dnf (team)."""
    top = np.asarray(picks['top5'])
    exact = outcomes.top5 == top
    in_top5 = (outcomes.top5[:, :, None] == top[None, None, :]).any(axis=1)
    pole = outcomes.pole == picks['pole']
    cons = outcomes.constructors == np.asarray(picks['constructors'])
    pit = _column(outcomes.pit_stop, picks['pit_stop'])
    cva_pick = np.asarray(picks['cva'])
    cva = (outcomes.cva == cva_pick) & (outcomes.cva >= 0)
    hit = _column(outcomes.first_dnf, picks['first_dnf'])
    return dict(
        top5=exact @ np.array(TOP5_EXACT) + TOP5_ANY * (in_top5 & ~exact).sum(axis=1),
        pole=POLE * pole,
        fastest_lap=FASTEST_LAP * (outcomes.fastest_lap == picks['fastest_lap']),
        gainer=GAINER * _column(outcomes.gainer, picks['gainer']),
        loser=LOSER * _column(outcomes.loser, picks['loser']),
        shaker=SHAKER * _column(outcomes.shaker, picks['shaker']),
        basement=BASEMENT * (outcomes.basement == picks['basement']),
        constructors=cons @ np.array(CONSTRUCTORS),
        pit_stop=PIT_STOP * pit,
        duo=DUO * _column(outcomes.duo, picks['duo']),
        cva=CVA_SLOT * cva.sum(axis=1) + CVA_PERFECT * cva.all(axis=1),
        first_dnf=np.where(outcomes.dnf_void, 0, np.where(hit, DNF_HIT, DNF_MISS)),
        clean_sweep=CLEAN_SWEEP * (exact[:, 0] & pole & cons[:, 0]),
        grid_oracle=GRID_ORACLE * in_top5.all(axis=1),
        pit_wall=PIT_WALL * (cons.all(axis=1) & pit),
    )


def total(parts):
    return sum(parts[c] for c in CATEGORIES)


def check_picks(picks, n_drivers, n_teams):
    """Raise unless the picks are ones the game's form accepts."""
    if len(set(picks['top5'])) != 5 or len(set(picks['constructors'])) != 3:
        raise ValueError('the top 5 and the three constructors must each be distinct')
    if picks['gainer'] == picks['loser']:
        raise ValueError('biggest gainer and biggest loser must be different drivers')
    if len(set(picks['cva'])) != 4:
        raise ValueError('Caddy vs Audi needs four different drivers')
    drivers = [*picks['top5'], picks['pole'], picks['fastest_lap'], picks['gainer'], picks['loser'],
               picks['shaker'], picks['basement']]
    teams = [*picks['constructors'], picks['pit_stop'], picks['duo'], picks['first_dnf']]
    if not all(0 <= i < n_drivers for i in drivers) or not all(0 <= i < n_teams for i in teams):
        raise ValueError('a pick is not in the entry list')


# ---------------------------------------------------------------------------------------------
# Choosing picks


def _best_pair(a, b):
    """Indices (i, j), i != j, maximising a[i] + b[j]."""
    best = None
    for i in np.argsort(-a)[:2]:
        for j in np.argsort(-b)[:2]:
            if i != j and (best is None or a[i] + b[j] > best[0]):
                best = (a[i] + b[j], int(i), int(j))
    return best[1], best[2]


def choose_picks(sims, cva_drivers, max_passes=MAX_PASSES):
    """The picks with the highest mean game points over the simulated weekends.

    Categories that share no bonus are solved exactly from their own hit rates. The top 5, pole,
    the three constructors and the pit stop share the three bonuses, so they start from their
    separate best picks and are improved one slot (or one swap) at a time on the full score until
    nothing changes. Sees only the simulations: no real result reaches it."""
    n_drivers, n_teams = sims.gainer.shape[1], sims.pit_stop.shape[1]
    count = lambda values: np.bincount(values, minlength=n_drivers) / len(sims)
    gainer, loser = _best_pair(sims.gainer.mean(axis=0), sims.loser.mean(axis=0))
    picks = dict(
        pole=int(count(sims.pole).argmax()), fastest_lap=int(count(sims.fastest_lap).argmax()),
        gainer=gainer, loser=loser, shaker=int(sims.shaker.mean(axis=0).argmax()),
        basement=int(count(sims.basement).argmax()), pit_stop=int(sims.pit_stop.mean(axis=0).argmax()),
        duo=int(sims.duo.mean(axis=0).argmax()), first_dnf=first_dnf_pick(sims))
    if cva_drivers:
        hits = np.stack([(sims.cva == d).mean(axis=0) for d in cva_drivers])  # driver x slot
        perfect = lambda p: float((sims.cva == np.asarray(p)).all(axis=1).mean())
        picks['cva'] = list(max(itertools.permutations(cva_drivers),
                                key=lambda p: CVA_SLOT * sum(hits[cva_drivers.index(d), s] for s, d in enumerate(p))
                                + CVA_PERFECT * perfect(p)))
    else:
        picks['cva'] = [-1, -2, -3, -4]  # nothing to order: four placeholders that match no driver
    in_top5 = np.stack([(sims.top5 == d).any(axis=1).mean() for d in range(n_drivers)])
    mean_slot = np.stack([np.where(sims.top5 == d, np.arange(5), 5).min(axis=1).mean() for d in range(n_drivers)])
    front = sorted(np.argsort(-in_top5)[:5], key=lambda d: mean_slot[d])
    picks['top5'] = [int(d) for d in front]
    wins = np.stack([np.bincount(sims.constructors[:, k], minlength=n_teams) for k in range(3)])
    picks['constructors'] = []
    for k in range(3):
        row = wins[k].astype(float)
        row[picks['constructors']] = -1
        picks['constructors'].append(int(row.argmax()))

    value = lambda p: float(total(score(p, sims)).mean())
    best = value(picks)
    for _ in range(max_passes):
        improved = False
        for move in _moves(n_drivers, n_teams):
            candidate = _apply(picks, move)
            if candidate is None:
                continue
            v = value(candidate)
            if v > best + 1e-12:
                picks, best, improved = candidate, v, True
        if not improved:
            break
    return picks


def first_dnf_pick(sims):
    """The team most often first to retire in a weekend that is not voided: a voided card pays 0
    whichever team was picked, so only the other weekends tell the teams apart."""
    return int((sims.first_dnf & ~sims.dnf_void[:, None]).mean(axis=0).argmax())


def _moves(n_drivers, n_teams):
    """Every single change in the linked categories: (key, slot or None, new value)."""
    moves = [('top5', slot, d) for slot in range(5) for d in range(n_drivers)]
    moves += [('constructors', slot, t) for slot in range(3) for t in range(n_teams)]
    moves += [('pole', None, d) for d in range(n_drivers)]
    return moves + [('pit_stop', None, t) for t in range(n_teams)]


def _apply(picks, move):
    """The picks after one move, or None when it changes nothing. Putting a driver or team that is
    already picked into another slot swaps the two, so the picks stay distinct."""
    key, slot, value = move
    new = dict(picks)
    if slot is None:
        if picks[key] == value:
            return None
        new[key] = value
        return new
    current = list(picks[key])
    if current[slot] == value:
        return None
    if value in current:
        current[current.index(value)] = current[slot]
    current[slot] = value
    new[key] = current
    return new


def championship_picks(standings, drivers, teams):
    """The baseline: picks read straight off the championship tables before the race.

    Top 5, pole and fastest lap follow the drivers' order; the leader is also the biggest loser
    (the front can only lose places) and the last driver the biggest gainer, opening-lap shaker
    and Q1 basement. Constructors P1-P3, the pit stop and the efficient duo follow the
    constructors' order, and its last team is the first DNF."""
    order = [drivers.index(d) for d in standings['drivers'] if d in drivers]
    order += [i for i in range(len(drivers)) if i not in order]
    team_order = [teams.index(t) for t in standings['constructors'] if t in teams]
    team_order += [i for i in range(len(teams)) if i not in team_order]
    four = [drivers.index(d) for d in CVA_DRIVERS if d in drivers]
    cva = sorted(four, key=order.index) if len(four) == 4 else [-1, -2, -3, -4]
    return dict(top5=order[:5], pole=order[0], fastest_lap=order[0], gainer=order[-1], loser=order[0],
                shaker=order[-1], basement=order[-1], constructors=team_order[:3], pit_stop=team_order[0],
                duo=team_order[0], cva=cva, first_dnf=team_order[-1])


def named(picks, drivers, teams):
    driver = lambda i: drivers[i] if 0 <= i < len(drivers) else None
    return dict(top5=[driver(i) for i in picks['top5']], pole=driver(picks['pole']),
                fastest_lap=driver(picks['fastest_lap']), gainer=driver(picks['gainer']),
                loser=driver(picks['loser']), shaker=driver(picks['shaker']), basement=driver(picks['basement']),
                constructors=[teams[i] for i in picks['constructors']], pit_stop=teams[picks['pit_stop']],
                duo=teams[picks['duo']], cva=[driver(i) for i in picks['cva']], first_dnf=teams[picks['first_dnf']])


def indexed(names, drivers, teams):
    """Named picks back to indices; a driver or team not in the lists matches nothing."""
    driver = lambda name, missing: drivers.index(name) if name in drivers else missing
    team = lambda name, missing=-2: teams.index(name) if name in teams else missing
    return dict(top5=[driver(d, -10 - i) for i, d in enumerate(names['top5'])], pole=driver(names['pole'], -2),
                fastest_lap=driver(names['fastest_lap'], -2), gainer=driver(names['gainer'], -2),
                loser=driver(names['loser'], -2), shaker=driver(names['shaker'], -2),
                basement=driver(names['basement'], -2), constructors=[team(t, -10 - i) for i, t in enumerate(names['constructors'])],
                pit_stop=team(names['pit_stop']), duo=team(names['duo']),
                cva=[driver(d, -10 - i) for i, d in enumerate(names['cva'])], first_dnf=team(names['first_dnf']))


# ---------------------------------------------------------------------------------------------
# One prediction


def predict(races, target, weekend, stops, teams, n_sims=N_SIMS, seed=SEED, pit_sims=PIT_SIMS):
    """Fit, simulate and choose picks for `target` (name and times only)."""
    train = training_races(races, target)
    pit_notes = []
    model = fit_model(train, target, weekend, pit_probabilities(stops, target['LockUtc'], teams, pit_sims, pit_notes,
                                                         {r['EventName']: r['RaceStartUtc'] for r in races}),
                      teams)
    model.notes += pit_notes
    sims = simulate(model, n_sims, seed)
    picks = choose_picks(sims, list(model.cva))
    check_picks(picks, len(model.drivers), len(teams))
    parts = {c: float(v.mean()) for c, v in score(picks, sims).items()}
    return dict(target=target, train=train, model=model, sims=sims, picks=picks, expected=parts,
                expected_total=float(sum(parts.values())))


def hit_rates(picks, sims):
    """P(the pick scores) per category, for the report."""
    parts = score(picks, sims)
    rates = {c: float((parts[c] > 0).mean()) for c in CATEGORIES}
    rates['top5_exact'] = [float(v) for v in (sims.top5 == np.asarray(picks['top5'])).mean(axis=0)]
    rates['constructors_each'] = [float(v) for v in (sims.constructors == np.asarray(picks['constructors'])).mean(axis=0)]
    return rates


def score_actual(names, race, drivers, teams):
    """Points by category of named picks against a finished race's outcomes."""
    actual = actual_outcomes(race['outcomes'], drivers, teams)
    return {c: int(v[0]) for c, v in score(indexed(names, drivers, teams), actual).items()}


# ---------------------------------------------------------------------------------------------
# Walk-forward backtest


def backtest(races, weekend, stops, teams, n_sims=N_SIMS, seed=SEED, pit_sims=PIT_SIMS):
    """For each race with enough earlier ones: fit on the races before its lock, choose picks,
    then score them and the championship-order baseline on what happened."""
    folds = []
    for k in range(MIN_TRAIN_RACES, len(races)):
        target = target_meta(races[k])
        result = predict(races, target, weekend, stops, teams, n_sims, seed, pit_sims)
        drivers = result['model'].drivers
        standings = result['train'][-1]['standings_after']
        picks = dict(model=named(result['picks'], drivers, teams),
                     baseline=named(championship_picks(standings, drivers, teams), drivers, teams))
        points = {name: score_actual(p, races[k], drivers, teams) for name, p in picks.items()}
        folds.append(dict(EventName=target['EventName'], RaceStartUtc=target['RaceStartUtc'],
                          train_races=len(result['train']), picks=picks, points=points,
                          totals={name: sum(p.values()) for name, p in points.items()},
                          expected=result['expected_total']))
    return folds


def summarize(folds, n_boot=BOOTSTRAP, seed=SEED):
    model = np.array([f['totals']['model'] for f in folds], dtype=float)
    base = np.array([f['totals']['baseline'] for f in folds], dtype=float)
    diff = model - base
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1) if len(diff) else np.array([np.nan])
    by_category = {c: dict(model=sum(f['points']['model'][c] for f in folds),
                           baseline=sum(f['points']['baseline'][c] for f in folds)) for c in CATEGORIES}
    return dict(folds=len(folds), model_total=float(model.sum()), baseline_total=float(base.sum()),
                model_mean=float(model.mean()) if len(folds) else float('nan'),
                baseline_mean=float(base.mean()) if len(folds) else float('nan'),
                mean_difference=float(diff.mean()) if len(folds) else float('nan'),
                ci95=[float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
                races_won=int((diff > 0).sum()), races_lost=int((diff < 0).sum()),
                expected_mean=float(np.mean([f['expected'] for f in folds])) if folds else float('nan'),
                by_category=by_category)


# ---------------------------------------------------------------------------------------------
# Output


LABELS = dict(top5='Top 5', pole='Pole position', fastest_lap='Fastest lap', gainer='Biggest gainer',
              loser='Biggest loser', shaker='Lap 1 shaker', basement='Q1 basement', constructors='Constructors P1-P3',
              pit_stop='Fastest pit stop', duo='Efficient duo', cva='Caddy vs Audi', first_dnf='First DNF (team)',
              clean_sweep='Clean sweep bonus', grid_oracle='Grid oracle bonus', pit_wall='Pit-wall master bonus')


def _show(value):
    return ', '.join(str(v) for v in value) if isinstance(value, list) else str(value)


def _when(ts):
    return f'{ts:%Y-%m-%d %H:%M} UTC'


def render_picks(result, now):
    model, target = result['model'], result['target']
    names = named(result['picks'], model.drivers, model.teams)
    rates = hit_rates(result['picks'], result['sims'])
    lines = [
        f"# UNCHAINED RaceWeek picks: {target['EventName']}",
        '',
        f"Picks lock at {_when(target['LockUtc'])} (first qualifying start); race start {_when(target['RaceStartUtc'])}.",
        f"Made at {_when(now)} from the {len(result['train'])} earlier Grands Prix. The target's qualifying, sprint "
        'and race are never loaded.',
        '',
        f"Expected score: **{result['expected_total']:.1f}** points over {len(result['sims'])} simulated weekends.",
        '',
        '| Category | Pick | P(scores) | Expected points |',
        '|---|---|---:|---:|',
    ]
    for c in CATEGORIES:
        pick = _show(names[c]) if c in names else ''
        lines.append(f"| {LABELS[c]} | {pick} | {100 * rates[c]:.1f}% | {result['expected'][c]:.2f} |")
    exact = ', '.join(f'{d} {100 * p:.0f}%' for d, p in zip(names['top5'], rates['top5_exact']))
    cons = ', '.join(f'{t} {100 * p:.0f}%' for t, p in zip(names['constructors'], rates['constructors_each']))
    lines += ['', f'Exact-slot chances: {exact}.', f'Constructor slot chances: {cons}.', '', '## Rule readings', '']
    lines += [f'- {a}' for a in ASSUMPTIONS]
    lines += ['', '## Notes', ''] + [f'- {note}' for note in model.notes or ['none']]
    return '\n'.join(lines) + '\n'


def picks_json(result, now, written=None):
    """`written` is the real clock at the write; made_at is --now, which a replay sets earlier."""
    model, target = result['model'], result['target']
    return dict(year=int(target['RaceStartUtc'].year), event=target['EventName'],
                lock_utc=target['LockUtc'].isoformat(), race_start_utc=target['RaceStartUtc'].isoformat(),
                made_at=now.isoformat(), written_at=None if written is None else written.isoformat(),
                training_races=[r['EventName'] for r in result['train']],
                drivers=model.drivers, teams=model.teams, picks=named(result['picks'], model.drivers, model.teams),
                expected_points=result['expected'], expected_total=result['expected_total'],
                hit_rates=hit_rates(result['picks'], result['sims']), sims=len(result['sims']),
                assumptions=list(ASSUMPTIONS), notes=model.notes)


def render_backtest(folds, summary):
    lines = [
        '# UNCHAINED RaceWeek: walk-forward backtest',
        '',
        f"Each fold fits on the Grands Prix before the target's lock, chooses picks without the target's "
        f"qualifying or race, and scores them with the game's rules. {summary['folds']} folds. The baseline reads "
        'its picks off the championship tables before the race.',
        '',
        '| Race | Training races | Model | Baseline | Model expected |',
        '|---|---:|---:|---:|---:|',
    ]
    for f in folds:
        lines.append(f"| {f['EventName']} | {f['train_races']} | {f['totals']['model']} | {f['totals']['baseline']} | "
                     f"{f['expected']:.1f} |")
    lines += [f"| **Total** | | **{summary['model_total']:.0f}** | **{summary['baseline_total']:.0f}** | |",
              f"| **Mean** | | **{summary['model_mean']:.1f}** | **{summary['baseline_mean']:.1f}** | "
              f"**{summary['expected_mean']:.1f}** |",
              '',
              f"Mean difference (model − baseline): {summary['mean_difference']:+.1f} points per race, 95% bootstrap "
              f"interval {summary['ci95'][0]:+.1f} to {summary['ci95'][1]:+.1f}. The model scored more in "
              f"{summary['races_won']} races and fewer in {summary['races_lost']}.",
              '',
              '| Category | Model | Baseline |',
              '|---|---:|---:|']
    lines += [f"| {LABELS[c]} | {v['model']} | {v['baseline']} |" for c, v in summary['by_category'].items()]
    lines += ['', '## Rule readings', ''] + [f'- {a}' for a in ASSUMPTIONS]
    return '\n'.join(lines) + '\n'


def backtest_json(folds, summary):
    rows = [dict(f, RaceStartUtc=f['RaceStartUtc'].isoformat()) for f in folds]
    return dict(summary=summary, folds=rows, assumptions=list(ASSUMPTIONS))


def write_card(stem, result, now, target, clock=None):
    """Write <stem>.md and <stem>.json, stamped with the real clock (`clock` in tests) and checked
    against the lock again here: the fit and the search take minutes."""
    written = clock if clock is not None else pd.Timestamp(datetime.now(timezone.utc))
    stem = Path(stem)
    for suffix in ('md', 'json'):
        check_overwrite(stem.with_name(f'{stem.name}.{suffix}'), target, clock=written)
    md = write(stem.with_name(f'{stem.name}.md'), render_picks(result, now))
    js = write(stem.with_name(f'{stem.name}.json'), dump(picks_json(result, now, written)))
    return md, js, written


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def dump(value):
    return json.dumps(value, ensure_ascii=False, indent=1) + '\n'


# ---------------------------------------------------------------------------------------------
# Command line


def check_lock(now, target):
    if now >= target['LockUtc']:
        raise ValueError(f"{target['EventName']} locked at {_when(target['LockUtc'])}; picks must be made before "
                         'qualifying starts (pass an earlier --now to reproduce them)')


def check_overwrite(path, target, clock=None):
    """Refuse to replace a saved card once the picks have really locked: a rerun with an earlier
    --now reads today's files and code, so it is not the card that was submitted."""
    clock = clock if clock is not None else pd.Timestamp(datetime.now(timezone.utc))
    if Path(path).exists() and clock >= target['LockUtc']:
        try:
            written = json.loads(Path(path).read_text()).get('written_at')
        except (ValueError, AttributeError):  # the .md, or a file that is not a JSON object
            written = None
        when = f'written at {written}' if written else 'of unknown write time'
        raise ValueError(f"{path} is a saved card ({when}) and {target['EventName']} locked at "
                         f"{_when(target['LockUtc'])}; move it away to write a reproduction")


def stale_notes(year, now, races, target):
    """Finished Grands Prix before the lock that the outcomes file lacks."""
    done = ad.completed_races(year, now)
    done = done[done['RaceStartUtc'] < target['LockUtc']]
    have = {r['EventName'] for r in races}
    return [f'{name} is finished but not in the outcomes file: rerun collect_unchained_data.py'
            for name in done['EventName'] if name not in have]


def saved_year(path, default):
    """The season a saved card was made for (its own `year`), so it is scored against that one."""
    return int(json.loads(Path(path).read_text()).get('year') or default)


def score_saved(path, races):
    saved = json.loads(Path(path).read_text())
    hits = [r for r in races if r['EventName'] == saved['event'] and r.get('drivers')]
    if not hits:
        raise ValueError(f"no outcomes for {saved['event']} yet; rerun collect_unchained_data.py after the race")
    return saved, score_actual(saved['picks'], hits[0], saved['drivers'], saved['teams'])


def as_of(now, races, weekend, stops):
    """The inputs as they stood at `now`: races finished RACE_DELAY before it, their pit stops, and
    the sessions that started SESSION_DELAY before it (the collector had no data for a later one). A
    rerun with --now then sees what a run at that time saw."""
    done = now - ad.RACE_DELAY
    return ([r for r in races if r['RaceStartUtc'] <= done],
            weekend[weekend['SessionStartUtc'] <= now - ad.SESSION_DELAY],
            stops[stops['RaceStartUtc'] <= done])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--year', type=int, default=DEFAULT_YEAR)
    parser.add_argument('--event', default=DEFAULT_EVENT)
    parser.add_argument('--now', help='ISO time to treat as now (UTC if no zone); default: the clock')
    parser.add_argument('--sims', type=int, default=N_SIMS)
    parser.add_argument('--backtest', action='store_true', help='walk-forward backtest against the baseline')
    parser.add_argument('--score', metavar='PICKS_JSON', help='score saved picks once the race is in the outcomes file')
    args = parser.parse_args(argv)
    if args.year not in ad.TEAMS:
        parser.error(f'no team list for {args.year}')
    if args.score:
        args.year = saved_year(args.score, args.year)
        if args.year not in ad.TEAMS:
            parser.error(f'no team list for {args.year}')
    teams = sorted(ad.TEAMS[args.year])
    races = load_outcomes(OUT_DIR / f'outcomes_{args.year}.json')

    if args.score:
        saved, points = score_saved(args.score, races)
        print(f"{saved['event']}: {sum(points.values())} points (expected {saved['expected_total']:.1f})")
        if not saved.get('written_at'):
            print('  note: these picks have no recorded write time, so they cannot be shown to be pre-lock')
        elif utc(saved['written_at']) >= utc(saved['lock_utc']):
            print(f"  WARNING: written at {saved['written_at']}, after the lock: a replay, not a submitted card")
        for c in CATEGORIES:
            print(f'  {LABELS[c]:<22} {points[c]:>3}')
        print('Rule readings:')
        for a in ASSUMPTIONS:
            print(f'- {a}')
        return points

    weekend = load_weekend(AWARDS_DIR / f'weekend_sessions_{args.year}.json')
    stops = load_stops(AWARDS_DIR / f'dhl_pit_stops_{args.year}.json', args.year)
    if args.backtest:
        folds = backtest(races, weekend, stops, teams, n_sims=args.sims)
        summary = summarize(folds)
        md = write(OUT_DIR / f'backtest_{args.year}.md', render_backtest(folds, summary))
        js = write(OUT_DIR / f'backtest_{args.year}.json', dump(backtest_json(folds, summary)))
        print(render_backtest(folds, summary))
        print(f'Wrote {md.relative_to(ROOT)} and {js.relative_to(ROOT)}')
        return summary

    fastf1.Cache.enable_cache(str(ad.CACHE_DIR))
    fastf1.Cache.offline_mode(True)
    fastf1.set_log_level('WARNING')
    now = utc(args.now) if args.now else pd.Timestamp(datetime.now(timezone.utc))
    target = schedule_target(args.year, args.event)
    check_lock(now, target)
    stem = f'picks_{args.year}_{slug(args.event)}'
    for suffix in ('md', 'json'):
        check_overwrite(OUT_DIR / f'{stem}.{suffix}', target)
    races, weekend, stops = as_of(now, races, weekend, stops)
    result = predict(races, target, weekend, stops, teams, n_sims=args.sims)
    result['model'].notes += stale_notes(args.year, now, races, target)
    md, js, written = write_card(OUT_DIR / stem, result, now, target)
    print(render_picks(result, now))
    if written >= target['LockUtc']:
        print(f"note: written at {_when(written)}, after the lock: a replay, not a card that could be submitted")
    print(f'Wrote {md.relative_to(ROOT)} and {js.relative_to(ROOT)}')
    return result


if __name__ == '__main__':
    main()
