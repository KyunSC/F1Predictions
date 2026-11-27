"""Predict who sets a Grand Prix's fastest lap, and its time, from the season so far.

Output: each driver's probability of the fastest lap in a dry, a drying and a wet race, and in
total (weighted by a weather forecast), plus the fastest-lap time for each scenario with 10/50/90
quantiles, written to results/awards/fastest_lap_prediction_<year>_<event>.json.

Inputs (nothing about the target race itself is ever loaded):
- results/awards/fastest_laps_<year>.json and weekend_sessions_<year>.json (collect_award_data.py);
- results/awards/session_weather_<year>.json and wet_race_history.json (collect_weather.py),
  optional: without them every race is dry unless named in --wet-races, and a session counts as
  wet when at least half the drivers set their best lap on intermediate or wet tyres;
- results/awards/lap_profiles_<year>.json (collect_lap_profiles.py), optional: time per stretch of
  distance and full throttle per stretch for each practice session's best lap and each race's
  fastest lap, from OpenF1 car_data;
- a forecast JSON with `weights` {dry, drying, wet} and `fetched_at` (race_forecast.py);
- Jolpica (the Ergast successor): qualifying order for the training races and the target, race
  results (laps, status) for the training races only, and 2023-2025 poles and fastest laps for
  per-circuit venue offsets. Cached under cache/jolpica/.

Model. One row per driver per race. The target is RaceLapRatio, a driver's best valid race lap
over the race's fastest lap. Features: GridRank, QualiRatio (dry Q only), PracticeBestRatio and
LongRunRatio / LongRunDegPerLap from dry practice, PriorRaceLapRatio (driver and team) and
PriorDnfRate, the priors shifted before the expanding mean. A Ridge regression (imputer and
scaler fitted inside each fold) predicts each driver's ratio, and a Monte Carlo with noise sigma
and DNFs drawn from PriorDnfRate turns ratios into P(fastest lap). Training rows are dry 2026
races only. Drying and wet races mix the dry probabilities with a near-uniform distribution
(weight lambda). The time is the weekend's best dry practice lap times a ratio from earlier races.
Speed on the straights barely changes between practice and the race; the corners are where the
race is slower, and more in fast corners than in slow ones. With lap profiles, a further time
model splits the reference lap into straights (where it was at full throttle), slow corners and
fast corners (below and above SLOW_CORNER_KMH), and scales each by its own ratio from earlier
races, so a circuit with long straights is not given the corner-heavy average ratio.

Validation: walk-forward over the dry 2026 races once MIN_TRAIN_RACES earlier dry races exist,
against pole, best-long-run and season-leader baselines, with a paired bootstrap over races. The
time model (plain ratio, ratio with a circuit offset, or straight / corner zone ratios) is the one with
the lowest walk-forward MAE on the folds they all scored.

Run: python predict_fastest_lap.py --event "São Paulo Grand Prix" --year 2026 \
         --weights-from results/awards/forecast_sao_paulo_2026.json [--lock]
     python predict_fastest_lap.py --score results/awards/fastest_lap_prediction_2026_sao_paulo.json
"""
import argparse
import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import collect_award_data as ad

ROOT = ad.ROOT
OUT_DIR = ad.OUT_DIR
JOLPICA_CACHE = ad.CACHE_DIR / 'jolpica'
SCHEDULE_MAX_AGE = timedelta(days=1)
RESULT_SETTLE = timedelta(days=7)        # a result saved this soon after its race may still change
PROVISIONAL_MAX_AGE = timedelta(days=1)  # how long such a copy is used before downloading again
# Jolpica statuses of a car that did not retire from the race, though it was not classified.
DNS_STATUSES = frozenset({'Did not start', 'Withdrew', 'Did not qualify', 'Did not prequalify'})
DSQ_STATUSES = frozenset({'Disqualified', 'Excluded'})
DEFAULT_EVENT = 'São Paulo Grand Prix'
DEFAULT_YEAR = 2026

MIN_TRAIN_RACES = 4
N_DRAWS = 20000
SEED = 0
RIDGE_ALPHA = 1.0                    # fixed up front, not tuned on the folds
SIGMAS = (0.002, 0.003, 0.004, 0.006, 0.008, 0.011, 0.015, 0.02, 0.03)  # tuned on nested walk-forward log loss
MIN_DISTANCE = 0.5                   # share of race distance a driver must complete to enter the regression
DNF_PRIOR_RACES = 5                  # PriorDnfRate shrinks toward the field rate with this many pseudo-races
DEFAULT_DNF = 0.1                    # field DNF rate before any race is known
PROB_FLOOR = 1e-4                    # log loss clips probabilities here (a 20k-draw simulation can give 0)
BASELINE_PICK = 0.5                  # baselines put this on their pick and spread the rest evenly
BOOTSTRAP = 2000
MIN_LAMBDA_RACES = 3                 # drying / wet races needed to fit lambda
LAMBDA_DEFAULT = {'drying': 0.5, 'wet': 0.8}     # assumptions used when lambda cannot be fitted
# Assumed fastest lap / best dry practice lap when there is no wet history: (ratio, sd of its log).
RATIO_DEFAULT = {'drying': (1.05, 0.03), 'wet': (1.13, 0.04)}
MIN_RATIO_SAMPLES = 2
# With fewer races than this the raw ratios are too few to give percentiles: their mean is kept
# and the spread is a normal one, no narrower than the assumed spread.
EMPIRICAL_RATIO_SAMPLES = 8
WET_COMPOUNDS = {'INTERMEDIATE', 'WET'}
VENUE_SEASONS = (2023, 2024, 2025)
FORECAST_WINDOW_SLACK = timedelta(hours=3)  # a start moved within the day still matches its forecast
SAME_WEEKEND = timedelta(days=1)            # sources disagree on a race's start by hours, never by a day
DRY_REFERENCE_SESSIONS = (*ad.PRACTICE, 'SQ', 'Q')  # as collect_weather.DRY_REFERENCE_SESSIONS
QUANTILES = (10, 50, 90)
PROFILE_MATCH = 0.0015                # seconds: a lap profile belongs to the best lap timed this close
# Two good laps of one circuit have speed traces (by distance) correlated about 0.97-0.99; OpenF1's
# telemetry for the 2026 Hungarian race's fastest lap is 0.09: such a profile is not used.
MIN_TRACE_CORR = 0.9
# The lap is cut into straights (full throttle on the reference lap) and corners below and above
# this speed on the reference lap. The race loses little in slow corners (Monaco, Baku) and much in
# fast ones (Spa, Silverstone). A conventional cut fixed up front, not tuned on the folds.
SLOW_CORNER_KMH = 200
ZONES = ('Straight', 'SlowCorner', 'FastCorner')
ZONE_NAMES = dict(Straight='straights', SlowCorner='slow corners', FastCorner='fast corners')
SCENARIOS = ('dry', 'drying', 'wet')
SCORE_MATCH = timedelta(hours=30)     # the official fastest lap belongs to the race starting this close
ROUND_MATCH = timedelta(days=3)       # Jolpica and OpenF1 race starts may differ by hours (Miami 2026)

FEATURES = ['GridRank', 'QualiRatio', 'PracticeBestRatio', 'LongRunRatio', 'LongRunDegPerLap',
            'PriorRaceLapRatio', 'PriorTeamRaceLapRatio', 'PriorDnfRate']
NO_QUALI = [f for f in FEATURES if f != 'QualiRatio']
BASELINES = ('pole', 'best_long_run', 'season_leader')


# ---------------------------------------------------------------------------------------------
# Loading (I/O). Each loader is defensive about field names so it can follow the other scripts.


def utc(value):
    ts = pd.Timestamp(value)
    return ts.tz_localize('UTC') if ts.tzinfo is None else ts.tz_convert('UTC')


def load_rows(path):
    """The `rows` of a collector JSON as a frame, with UTC timestamps."""
    data = json.loads(Path(path).read_text())
    frame = pd.DataFrame(data['rows'] if isinstance(data, dict) else data)
    for column in ('RaceStartUtc', 'SessionStartUtc'):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame


def _first(row, *names, default=None):
    for name in names:
        if name in row and row[name] is not None and not (isinstance(row[name], float) and math.isnan(row[name])):
            return row[name]
    return default


def _flag(value):
    if isinstance(value, str):
        return value.strip().lower() in ('true', 'yes', '1', 'wet', 'drying')
    return bool(value) if value is not None else False


def load_weather(path):
    """session_weather JSON -> dict(session={(EventName, Session): wet}, race={EventName: condition}).

    A race row is one whose Session is 'R' or 'Race'; its condition is 'drying' when Drying is set,
    'wet' when RaceWet (or Wet) is set, else 'dry'. Returns None when the file is missing.
    """
    path = Path(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    rows = data['rows'] if isinstance(data, dict) else data
    session, race = {}, {}
    for row in rows:
        name, code = _first(row, 'EventName', 'Event'), str(_first(row, 'Session', 'SessionCode', default=''))
        if code in ('R', 'Race'):
            drying = _flag(_first(row, 'Drying', default=False))
            wet = _flag(_first(row, 'RaceWet', 'Wet', default=False))
            race[name] = 'drying' if drying else 'wet' if wet else 'dry'
        else:
            session[(name, code)] = _flag(_first(row, 'Wet', 'SessionWet', default=False))
    return dict(session=session, race=race)


def load_wet_history(path):
    """wet_race_history JSON -> frame [Year, EventName, RaceStartUtc, Condition, Ratio].

    Ratio is the official fastest lap over the weekend's best dry lap: a column whose name contains
    'ratio', else fastest-lap seconds over dry-reference seconds. Condition is 'wet', 'drying' or
    'dry' (collect_weather.py also lists dry reference races, e.g. Interlagos 2023 and 2025).
    Returns None when the file is missing.
    """
    path = Path(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    frame = pd.DataFrame(data['rows'] if isinstance(data, dict) and 'rows' in data else
                         data.get('races', data) if isinstance(data, dict) else data)
    if frame.empty:
        return pd.DataFrame(columns=['Year', 'EventName', 'RaceStartUtc', 'Condition', 'Ratio'])
    columns = {c.lower(): c for c in frame.columns}
    ratio = columns.get('ratio') or next((columns[c] for c in columns if 'ratio' in c), None)
    if ratio is not None:
        frame['Ratio'] = pd.to_numeric(frame[ratio], errors='coerce')
    else:
        fl = next((columns[c] for c in columns if ('fastest' in c or c.startswith('fl')) and 'second' in c), None)
        ref = next((columns[c] for c in columns if ('dry' in c or 'ref' in c) and 'second' in c), None)
        if fl is None or ref is None:
            raise ValueError(f'{path}: no Ratio column and no fastest-lap and dry-reference seconds to make one')
        frame['Ratio'] = pd.to_numeric(frame[fl], errors='coerce') / pd.to_numeric(frame[ref], errors='coerce')
    condition = next((columns[c] for c in ('condition', 'category', 'kind', 'class', 'classification',
                                           'conditions') if c in columns), None)
    if condition is not None:
        frame['Condition'] = frame[condition].astype(str).str.lower().map(
            lambda text: 'drying' if 'dry' in text and 'ing' in text else 'wet' if 'wet' in text else text)
    else:
        drying = frame[columns['drying']].map(_flag) if 'drying' in columns else False
        frame['Condition'] = np.where(drying, 'drying', 'wet')
    start = columns.get('racestartutc')
    # Without a start column every row is NaT (tz-aware, so the cutoff comparisons work): such a row
    # cannot be shown to precede the target and ratio_samples leaves it out.
    frame['RaceStartUtc'] = (pd.to_datetime(frame[start], utc=True) if start
                             else pd.Series(pd.NaT, index=frame.index, dtype='datetime64[ns, UTC]'))
    year = columns.get('year') or columns.get('season')
    frame['Year'] = frame[year].astype(int) if year else frame['RaceStartUtc'].dt.year
    frame['EventName'] = frame[columns['eventname']] if 'eventname' in columns else frame.get(columns.get('racename'))
    # A wet race without a dry reference has no Ratio; it is kept, because it is still a wet race.
    return frame[['Year', 'EventName', 'RaceStartUtc', 'Condition', 'Ratio']]


def load_profiles(path):
    """lap_profiles JSON (collect_lap_profiles.py) -> frame, or None when the file is missing."""
    path = Path(path)
    return load_rows(path) if path.exists() else None


def filter_profiles(profiles, target, now=None):
    """Lap profiles a prediction may use: race laps of races that start before the race cutoff (never
    the target's) and practice laps of sessions that start before their race and the session
    cutoff, as filter_inputs does for the lap and weekend files."""
    if profiles is None or profiles.empty:
        return None
    race_cutoff, session_cutoff = replay_cutoffs(target['RaceStartUtc'], now)
    race = profiles['Session'] == 'R'
    keep = (race & (profiles['RaceStartUtc'] < race_cutoff) & (profiles['EventName'] != target['EventName'])) | (
        ~race & (profiles['SessionStartUtc'] < profiles['RaceStartUtc'])
        & (profiles['SessionStartUtc'] < session_cutoff) & (profiles['RaceStartUtc'] <= target['RaceStartUtc']))
    return profiles[keep]


def find_profile(profiles, name, session, driver, seconds):
    """The profile row of `driver`'s `seconds` lap in `session` of `name`, or None."""
    if profiles is None or seconds is None or pd.isna(seconds):
        return None
    hit = profiles[(profiles['EventName'] == name) & (profiles['Session'] == session) & (profiles['Driver'] == driver)
                   & ((profiles['LapSeconds'] - seconds).abs() <= PROFILE_MATCH)]
    return None if hit.empty else hit.iloc[0]


def trace_corr(a, b):
    """Correlation of two lap profiles' speed by distance (NaN when either has no trace)."""
    if 'SpeedKmh' not in a or 'SpeedKmh' not in b:
        return np.nan
    x, y = np.asarray(a['SpeedKmh'], float), np.asarray(b['SpeedKmh'], float)
    if x.shape != y.shape or x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def reference_profile(profiles, name, ref):
    """The profile of the reference lap `ref` (practice_reference's tuple) and a note, or (None, note).
    The reference must match another practice lap of its weekend (MIN_TRACE_CORR) when there is one,
    so telemetry of the wrong car or time is not taken as the circuit's straights."""
    row = None if ref is None else find_profile(profiles, name, ref[1], ref[2], ref[0])
    if row is None:
        return None, None
    others = profiles[(profiles['EventName'] == name) & (profiles['Session'] != 'R') & (profiles['Session'] != row['Session'])]
    corrs = [trace_corr(row, other) for _, other in others.iterrows()]
    corrs = [c for c in corrs if pd.notna(c)]
    if corrs and max(corrs) < MIN_TRACE_CORR:
        return None, (f'{name}: telemetry of the reference lap ({ref[2]}, {ref[1]}) does not match the other '
                      f'practice laps (speed correlation {max(corrs):.2f}); profile not used')
    return row, None


def zone_split(ref, lap):
    """Seconds of `lap` in each of ZONES, over the reference lap `ref`'s stretches: straights where
    `ref` was at full throttle, the other stretches slow or fast corners by `ref`'s speed there. Both
    are profile rows of the same circuit; the stretch times are scaled to the lap's official time."""
    flat = np.asarray(ref['FullThrottle'], dtype=bool)
    secs = np.asarray(lap['BinSeconds'], dtype=float)
    if len(flat) != len(secs):
        raise ValueError(f"{ref['EventName']}: lap profiles with {len(flat)} and {len(secs)} stretches")
    speed = np.asarray(ref['SpeedKmh'], dtype=float)
    slow = ~flat & (speed < SLOW_CORNER_KMH)
    secs = secs * float(lap['LapSeconds']) / secs.sum()
    return np.array([secs[flat].sum(), secs[slow].sum(), secs[~flat & ~slow].sum()])


def zone_logs(times):
    """Per race and zone, log(fastest lap / reference lap) seconds; NaN where either has no time there."""
    ref = times[[f'{z}Ref' for z in ZONES]].to_numpy(float)
    fl = times[[f'{z}FL' for z in ZONES]].to_numpy(float)
    ok = (ref > 0) & (fl > 0)
    return np.where(ok, np.log(np.where(ok, fl, 1.0) / np.where(ok, ref, 1.0)), np.nan)


def zone_ratios(logs, fallback):
    """Each zone's mean FL / reference ratio over the races in `logs`; `fallback` (a log ratio) for a
    zone no race had (a circuit without fast corners, say)."""
    logs = np.asarray(logs, float).reshape(-1, len(ZONES))
    seen = (~np.isnan(logs)).any(axis=0)
    means = np.array([np.nanmean(logs[:, i]) if seen[i] else fallback for i in range(len(ZONES))])
    return np.exp(means)


def load_forecast(path):
    """(weights {dry, drying, wet} summing to 1, fetched_at) from a forecast JSON."""
    data = json.loads(Path(path).read_text())
    weights = data.get('weights') or data.get('scenario_weights')
    if not isinstance(weights, dict):
        raise ValueError(f'{path}: no "weights" object')
    return normalise_weights(weights), data.get('fetched_at') or data.get('fetchedAt')


def check_forecast_race(path, race_start):
    """Raise when the forecast file gives a race window that does not hold the target's start: a
    forecast made for another race must not weight this one. A file without a window is accepted."""
    window = json.loads(Path(path).read_text()).get('race_window_utc') or {}
    if not window.get('start') or not window.get('end'):
        return
    start, end = utc(window['start']), utc(window['end'])
    if not start - FORECAST_WINDOW_SLACK <= race_start <= end:
        raise ValueError(f'{path}: the forecast covers {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC, '
                         f'the race starts at {race_start:%Y-%m-%d %H:%M} UTC')


def normalise_weights(weights):
    values = {s: float(weights.get(s, 0.0) or 0.0) for s in SCENARIOS}
    if any(v < 0 for v in values.values()) or sum(values.values()) <= 0:
        raise ValueError(f'scenario weights must be non-negative with a positive sum, got {weights}')
    total = sum(values.values())
    return {s: v / total for s, v in values.items()}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cache_is_fresh(file, max_age, now=None):
    """False for a cached file older than `max_age` (None: a cached file never goes stale)."""
    if max_age is None or not Path(file).exists():
        return True
    now = now or datetime.now(timezone.utc)
    return now - datetime.fromtimestamp(Path(file).stat().st_mtime, timezone.utc) <= max_age


def provisional(file, data, race_start=None):
    """True for a cached race document saved within RESULT_SETTLE of its latest race: penalties
    and late corrections can still change it. A document without race dates (standings) uses
    `race_start`, the start of the race it follows."""
    races = data.get('MRData', {}).get('RaceTable', {}).get('Races') or []
    starts = [_race_start(r) for r in races] or ([utc(race_start)] if race_start is not None else [])
    if not starts or not Path(file).exists():
        return False
    saved = datetime.fromtimestamp(Path(file).stat().st_mtime, timezone.utc)
    return saved < max(starts) + RESULT_SETTLE


def jolpica(path, cache_dir=JOLPICA_CACHE, refresh=False, max_age=None, race_start=None):
    """One Jolpica document (path after /ergast/f1/), cached on disk when it has races or
    standings. A cached copy older than `max_age` is downloaded again, and still used when that
    download fails. Without a `max_age`, a copy saved soon after its race (`provisional`) is kept
    for PROVISIONAL_MAX_AGE and any other for good."""
    file = Path(cache_dir) / (re.sub(r'[^A-Za-z0-9]+', '_', path).strip('_') + '.json')
    cached = None if refresh else ad._read_cache(file)
    if cached is not None and max_age is None and provisional(file, cached, race_start):
        max_age = PROVISIONAL_MAX_AGE
    if cached is not None and cache_is_fresh(file, max_age):
        return cached, file
    try:
        data = ad.get_json(f'{ad.JOLPICA_API}/{path}')
    except ad.DownloadError:
        if cached is None:
            raise
        return cached, file
    body = data.get('MRData', {})
    if body.get('RaceTable', {}).get('Races') or body.get('StandingsTable', {}).get('StandingsLists'):
        ad._write_cache(file, data)
    elif cached is not None:  # an empty answer does not replace a copy that has the rows
        return cached, file
    return data, file


def _races(data):
    return data['MRData']['RaceTable']['Races']


def _race_start(race):
    return utc(f"{race['date']}T{race.get('time', '00:00:00Z')}")


def jolpica_schedule(year, **kw):
    """The season's rounds. A season still running can be rescheduled, so its cached calendar is
    kept for SCHEDULE_MAX_AGE only."""
    if int(year) >= datetime.now(timezone.utc).year:
        kw.setdefault('max_age', SCHEDULE_MAX_AGE)
    data, file = jolpica(f'{year}.json?limit=100', **kw)
    rows = [dict(Round=int(r['round']), RaceName=r['raceName'], JolpicaStartUtc=_race_start(r),
                 CircuitId=r['Circuit']['circuitId']) for r in _races(data)]
    return pd.DataFrame(rows, columns=['Round', 'RaceName', 'JolpicaStartUtc', 'CircuitId']), file


# Jolpica's constructor names where they differ from OpenF1's team names.
CONSTRUCTOR_TEAMS = {'Red Bull': 'Red Bull Racing', 'RB F1 Team': 'Racing Bulls', 'Sauber': 'Audi',
                     'Alpine F1 Team': 'Alpine', 'Cadillac F1 Team': 'Cadillac', 'Haas': 'Haas F1 Team'}


def jolpica_driver(entry):
    """Three-letter code of a Jolpica row; the family name stands in when Jolpica has no code."""
    driver = entry['Driver']
    return driver.get('code') or driver['familyName'][:3].upper()


def _number(entry):
    return None if entry.get('number') is None else str(entry['number'])


def target_numbers(grid, laps):
    """{driver code as the prediction keys it: car number} for the target's qualifying rows, so
    --score can find a setter whose Jolpica code differs from the OpenF1 acronym."""
    if grid is None or 'Number' not in grid:
        return {}
    season = driver_numbers(laps.sort_values('RaceStartUtc', kind='stable') if 'RaceStartUtc' in laps else laps)
    frame, _ = openf1_codes(grid, season)
    return {d: n for d, n in zip(frame['Driver'], grid['Number']) if n is not None and not pd.isna(n)}


def openf1_codes(frame, numbers):
    """(`frame` with each Jolpica driver code replaced by the OpenF1 acronym of the same car number,
    the changes as 'JOL->OF1' strings). Laps and practice features are keyed by the OpenF1 acronym,
    and Jolpica has no code, or another one, for some stand-in drivers."""
    if frame is None or 'Number' not in frame or not numbers:
        return frame, []
    codes = [numbers.get(n, d) for d, n in zip(frame['Driver'], frame['Number'])]
    changed = [f'{old}->{new}' for old, new in zip(frame['Driver'], codes) if old != new]
    return frame.assign(Driver=codes), changed


def driver_numbers(laps):
    """{car number: OpenF1 acronym} from lap rows; the last row of a number wins."""
    if laps is None or not len(laps) or 'DriverNumber' not in laps:
        return {}
    known = laps[laps['DriverNumber'].notna()]
    return dict(zip(known['DriverNumber'].astype(str), known['Driver']))


def jolpica_team(entry):
    """OpenF1's name of a Jolpica row's constructor, so one team is one group in the frame."""
    name = entry['Constructor']['name']
    return CONSTRUCTOR_TEAMS.get(name, name)


def jolpica_qualifying(year, round_number, **kw):
    """Qualifying classification of one round: Driver, Position, Team (constructor name), Number."""
    data, file = jolpica(f'{year}/{round_number}/qualifying.json?limit=100', **kw)
    races = _races(data)
    rows = [] if not races else [
        dict(Driver=jolpica_driver(q), Position=int(q['position']), Team=jolpica_team(q), Number=_number(q))
        for q in races[0].get('QualifyingResults', [])]
    return pd.DataFrame(rows, columns=['Driver', 'Position', 'Team', 'Number']), file


def finished(status):
    status = str(status)
    return status in ('Finished', 'Lapped') or status.startswith('+')


def retired(status):
    """A retirement during the race. A car that never started or was disqualified did not retire."""
    return not finished(status) and str(status) not in DNS_STATUSES | DSQ_STATUSES


def jolpica_results(year, round_number, race_start, target_start, **kw):
    """Race classification of one *training* round: Driver, Team, Laps, Status, Dnf, Number.
    Dnf is None for a car that did not start: that race says nothing about its reliability.

    Refuses the target race or any later one, so a prediction run can never read the result.
    """
    if race_start >= target_start:
        raise ValueError(f'refusing to load race results of round {round_number}: it does not start '
                         f'before the target')
    data, file = jolpica(f'{year}/{round_number}/results.json?limit=100', **kw)
    races = _races(data)
    rows = [] if not races else [
        dict(Driver=jolpica_driver(r), Team=jolpica_team(r), Laps=int(r.get('laps') or 0),
             Status=r.get('status'), Number=_number(r),
             Dnf=None if str(r.get('status')) in DNS_STATUSES else retired(r.get('status')))
        for r in races[0].get('Results', [])]
    return pd.DataFrame(rows, columns=['Driver', 'Team', 'Laps', 'Status', 'Dnf', 'Number']), file


def jolpica_venue_history(seasons, **kw):
    """Per race of each season: CircuitId, RaceStartUtc, FLSeconds (official) and PoleSeconds."""
    rows, files = [], []
    for year in seasons:
        fastest, f1 = jolpica(f'{year}/fastest/1/results.json?limit=100', **kw)
        poles, f2 = jolpica(f'{year}/qualifying/1.json?limit=100', **kw)
        files += [f1, f2]
        pole = {}
        for race in _races(poles):
            q = race['QualifyingResults'][0]
            best = [q.get(k) for k in ('Q3', 'Q2', 'Q1') if q.get(k)]
            if best:
                pole[race['round']] = min(ad._clock_seconds(t) for t in best)
        for race in _races(fastest):
            lap = race['Results'][0].get('FastestLap', {}).get('Time', {}).get('time')
            if lap and race['round'] in pole:
                rows.append(dict(Year=year, Round=int(race['round']), CircuitId=race['Circuit']['circuitId'],
                                 RaceStartUtc=_race_start(race), FLSeconds=ad._clock_seconds(lap),
                                 PoleSeconds=pole[race['round']]))
    return pd.DataFrame(rows, columns=['Year', 'Round', 'CircuitId', 'RaceStartUtc', 'FLSeconds', 'PoleSeconds']), files


# ---------------------------------------------------------------------------------------------
# Leakage filters and weekend features (pure)


def wet_skill_note(n_wet):
    """Why no per-driver wet-skill term enters the wet scenario."""
    if n_wet < MIN_LAMBDA_RACES:
        return (f'wet-skill term not used: {n_wet} earlier 2026 wet races with per-driver laps, '
                f'{MIN_LAMBDA_RACES} needed to test it in the walk-forward')
    return (f'wet-skill term not modelled: {n_wet} earlier 2026 wet races with per-driver laps would be enough '
            'to test one, but none is implemented; wet races use the lambda mix only')


def replay_cutoffs(target_start, now=None):
    """(race, session) cutoffs: a row is kept when it starts strictly before its cutoff. A live run
    cuts at the target's start. A --now replay keeps only what the collector could have had at
    `now`, as predict_unchained.as_of: races ad.RACE_DELAY old and sessions ad.SESSION_DELAY old."""
    if now is None:
        return target_start, target_start
    return min(target_start, now - ad.RACE_DELAY), min(target_start, now - ad.SESSION_DELAY)


def filter_inputs(laps, weekend, target_start, now=None):
    """Drop race rows that do not start before the target (the target itself on a rerun, later
    races) and weekend rows from sessions that do not start before their own race and the target.
    With `now` (a replay with --now), race and session rows whose data was not out by then go too."""
    race_cutoff, session_cutoff = replay_cutoffs(target_start, now)
    laps = laps[laps['RaceStartUtc'] < race_cutoff].copy()
    keep = ((weekend['SessionStartUtc'] < weekend['RaceStartUtc'])
            & (weekend['SessionStartUtc'] < session_cutoff) & (weekend['RaceStartUtc'] <= target_start))
    dropped = int((~keep).sum())
    return laps, weekend[keep].copy(), dropped


def session_wet_flags(weekend, weather=None):
    """{(EventName, Session): wet}: from the weather file when it has the session, else wet when at
    least half the drivers set their best lap on intermediate or wet tyres."""
    flags = {}
    known = (weather or {}).get('session', {})
    for (name, code), rows in weekend.groupby(['EventName', 'Session'], sort=False):
        if (name, code) in known:
            flags[(name, code)] = bool(known[(name, code)])
        else:
            share = rows['BestLapCompound'].fillna('').str.upper().isin(WET_COMPOUNDS).mean()
            flags[(name, code)] = bool(share >= 0.5)
    return flags


def race_conditions(names, weather=None, wet_races=()):
    """{EventName: 'dry' | 'drying' | 'wet'} and notes. Without a weather file every race is dry
    unless listed in wet_races."""
    known = (weather or {}).get('race', {})
    out, notes = {}, []
    if weather is None:
        notes.append('no session_weather file: every race counted dry'
                     + (f" except {', '.join(wet_races)}" if wet_races else ''))
    for name in names:
        if name in wet_races:
            out[name] = 'wet'
        elif name in known:
            out[name] = known[name]
        else:
            out[name] = 'dry'
            if weather is not None:
                notes.append(f'{name}: not in the weather file, counted dry')
    return out, notes


def weekend_features(weekend, wet):
    """Per driver of one weekend: QualiRatio (dry Q only), PracticeBestRatio, LongRunRatio,
    LongRunDegPerLap (dry practice only) and QRank (Q best-lap order, any weather)."""
    is_wet = [bool(wet.get((n, s), False)) for n, s in zip(weekend['EventName'], weekend['Session'])]
    dry = weekend[~np.array(is_wet, dtype=bool)]
    practice = dry[dry['Session'].isin(ad.PRACTICE)]
    out = pd.DataFrame(index=pd.Index(sorted(set(weekend['Driver'])), name='Driver'))
    out['PracticeBestRatio'] = practice.groupby('Driver')['BestLapRatio'].min()
    runs = practice.dropna(subset=['LongRunMedianSeconds']).copy() if 'LongRunMedianSeconds' in practice else practice.iloc[:0]
    if len(runs):
        runs['LongRunRatio'] = runs['LongRunMedianSeconds'] / runs.groupby('Session')['LongRunMedianSeconds'].transform('min')
        best = runs.sort_values('LongRunRatio', kind='stable').groupby('Driver').head(1).set_index('Driver')
        out['LongRunRatio'] = best['LongRunRatio']
        out['LongRunDegPerLap'] = best['LongRunDegPerLap']
    else:
        out['LongRunRatio'] = np.nan
        out['LongRunDegPerLap'] = np.nan
    quali = dry[dry['Session'] == 'Q'].set_index('Driver')
    out['QualiRatio'] = quali['BestLapRatio']
    any_q = weekend[weekend['Session'] == 'Q'].set_index('Driver')
    out['QRank'] = any_q['BestLapRatio'].rank(method='first')
    return out.astype(float)


def practice_reference(weekend, wet):
    """(seconds, session, driver) of the weekend's best dry practice lap, or None."""
    is_wet = np.array([bool(wet.get((n, s), False)) for n, s in zip(weekend['EventName'], weekend['Session'])], dtype=bool)
    practice = weekend[~is_wet & weekend['Session'].isin(ad.PRACTICE)].dropna(subset=['BestLapSeconds'])
    if practice.empty:
        return None
    best = practice.loc[practice['BestLapSeconds'].idxmin()]
    return float(best['BestLapSeconds']), best['Session'], best['Driver']


def dry_reference(weekend, wet):
    """Seconds of the weekend's best dry lap over practice, sprint qualifying and qualifying, or
    None. This is the denominator of the ratios in wet_race_history.json (collect_weather's
    DRY_REFERENCE_SESSIONS), so those ratios are applied to this lap and not to the practice one."""
    is_wet = np.array([bool(wet.get((n, s), False)) for n, s in zip(weekend['EventName'], weekend['Session'])], dtype=bool)
    laps = weekend[~is_wet & weekend['Session'].isin(DRY_REFERENCE_SESSIONS)].dropna(subset=['BestLapSeconds'])
    return None if laps.empty else float(laps['BestLapSeconds'].min())


def venue_seasons(year, seasons=None):
    """The venue-history seasons strictly before the target season: a later one would put the
    target race's own fastest lap and pole into its circuit offset."""
    return tuple(y for y in (VENUE_SEASONS if seasons is None else seasons) if y < int(year))


# ---------------------------------------------------------------------------------------------
# The per-driver frame (pure)


def build_frame(events, laps, weekend, wet, conditions, target, quali, results=None):
    """One row per driver per race, oldest race first, the target last.

    events: EventName, RaceStartUtc of the training races (all before the target).
    target: dict with EventName and RaceStartUtc. quali: {EventName: frame Driver, Position, Team}
    from Jolpica (required for the target). results: {EventName: frame Driver, Team, Laps, Dnf}
    from Jolpica for training races; without it they are derived from the lap file.
    Raises when the target has no dry practice data or no qualifying order.
    """
    results = results or {}
    target_name, target_start = target['EventName'], target['RaceStartUtc']
    if (events['RaceStartUtc'] >= target_start).any():
        raise ValueError('a training race does not start before the target')
    target_weekend = weekend[weekend['EventName'] == target_name]
    if target_weekend.empty or practice_reference(target_weekend, wet) is None:
        raise ValueError(f'{target_name}: no dry practice data before the race')
    grid = quali.get(target_name)
    if grid is None or grid.empty:
        raise ValueError(f'{target_name}: no qualifying order')
    rows, notes = [], []
    season_numbers = driver_numbers(laps.sort_values('RaceStartUtc', kind='stable') if 'RaceStartUtc' in laps else laps)
    order = list(events.sort_values('RaceStartUtc', kind='stable').itertuples(index=False))
    for event in order + [SimpleNamespace(EventName=target_name, RaceStartUtc=target_start)]:
        name, start = event.EventName, event.RaceStartUtc
        is_target = name == target_name
        wk = weekend[weekend['EventName'] == name]
        feats = weekend_features(wk, wet) if len(wk) else pd.DataFrame(columns=['QRank'])
        race_laps = laps[laps['EventName'] == name].set_index('Driver')
        numbers = {**season_numbers, **driver_numbers(race_laps.reset_index())}
        q, renamed_q = openf1_codes(quali.get(name), numbers)
        res, renamed = openf1_codes(results.get(name), numbers)
        for change in sorted(set(renamed_q + renamed)):
            notes.append(f'{name}: Jolpica driver code replaced by the OpenF1 acronym of the same car ({change})')
        teams = {}
        for source in (q, res):
            if source is not None:
                teams.update(dict(zip(source['Driver'], source['Team'])))
        teams.update(dict(zip(wk['Driver'], wk['Team'])))
        teams.update(dict(zip(race_laps.index, race_laps['Team'])))
        if is_target:
            drivers, laps_done, dnf, distance = list(q['Driver']), {}, {}, np.nan
        elif res is not None and len(res):
            drivers = list(res['Driver'])
            laps_done, dnf = dict(zip(res['Driver'], res['Laps'])), dict(zip(res['Driver'], res['Dnf']))
            distance = float(res['Laps'].max())
            missing = sorted(set(race_laps.index) - set(drivers))
            if missing:
                notes.append(f"{name}: lap-file drivers missing from Jolpica's results: {', '.join(missing)}")
        else:
            drivers = sorted(set(race_laps.index))  # a practice-only driver did not race
            laps_done = race_laps['LapsCompleted'].to_dict()
            distance = float(race_laps['LapsCompleted'].max())
            dnf = {d: not laps_done.get(d, 0) >= 0.9 * distance for d in drivers}
            notes.append(f'{name}: no Jolpica results, laps and DNFs taken from the lap file')
        if q is not None and len(q):
            grid_rank = dict(zip(q['Driver'], q['Position'].astype(float)))
            if not is_target and 'QRank' in feats and feats['QRank'].notna().any():
                if feats['QRank'].idxmin() != q.loc[q['Position'].idxmin(), 'Driver']:
                    notes.append(f'{name}: Jolpica pole differs from the fastest Q lap; Jolpica order used')
        else:
            grid_rank = feats['QRank'].to_dict() if 'QRank' in feats else {}
            if not is_target:
                notes.append(f'{name}: no Jolpica qualifying order, Q best-lap order used')
        fastest = race_laps['BestLapSeconds'].min() if len(race_laps) else np.nan
        for driver in drivers:
            f = feats.loc[driver] if driver in feats.index else pd.Series(dtype=float)
            best = race_laps['BestLapSeconds'].get(driver, np.nan) if len(race_laps) else np.nan
            ratio = best / fastest if not is_target and pd.notna(best) else np.nan
            done = laps_done.get(driver, np.nan)
            retired_flag = dnf.get(driver, True)
            rows.append(dict(
                RaceId=name, RaceStartUtc=start, Driver=driver, Team=teams.get(driver),
                GridRank=grid_rank.get(driver, np.nan),
                QualiRatio=f.get('QualiRatio', np.nan), PracticeBestRatio=f.get('PracticeBestRatio', np.nan),
                LongRunRatio=f.get('LongRunRatio', np.nan), LongRunDegPerLap=f.get('LongRunDegPerLap', np.nan),
                RaceLapRatio=ratio,
                IsFastest=bool(not is_target and len(race_laps) and bool(race_laps['IsFastest'].get(driver, False))),
                InRegression=bool(pd.notna(ratio) and pd.notna(done) and done >= MIN_DISTANCE * distance),
                Dnf=np.nan if is_target or pd.isna(retired_flag) else float(bool(retired_flag)),
                Condition='target' if is_target else conditions.get(name, 'dry'),
                IsTarget=is_target))
    frame = pd.DataFrame(rows)
    frame['RaceWet'] = frame['Condition'].isin(['wet', 'drying'])
    return add_history(frame), notes


def _prior_mean(values, keys):
    """Mean of earlier non-missing values within each key, excluding the current row."""
    return values.groupby(keys, sort=False).transform(lambda s: s.shift().expanding().mean())


def add_history(frame):
    """PriorRaceLapRatio (driver), PriorTeamRaceLapRatio and PriorDnfRate, from earlier races only.

    `frame` must be in race order (build_frame's order). Only dry races' RaceLapRatio of drivers
    in the regression count. Each value is shifted before the expanding mean, so a row never sees
    its own race. The team value is shifted by race, so a team-mate's lap in the same race is
    never used. PriorDnfRate = (earlier DNFs + k * field rate) / (earlier races + k), where the
    field rate also uses only earlier races.
    """
    frame = frame.copy()
    dry_ratio = frame['RaceLapRatio'].where(frame['InRegression'] & ~frame['RaceWet'])
    frame['PriorRaceLapRatio'] = _prior_mean(dry_ratio, frame['Driver'])

    races = list(dict.fromkeys(frame['RaceId']))
    team_race = (frame.assign(_r=dry_ratio).groupby(['RaceId', 'Team'], sort=False)['_r'].mean()
                 .reset_index())
    team_race['_order'] = team_race['RaceId'].map({r: i for i, r in enumerate(races)})
    team_race = team_race.sort_values('_order', kind='stable')
    team_race['PriorTeamRaceLapRatio'] = _prior_mean(team_race['_r'], team_race['Team'])
    frame = frame.merge(team_race[['RaceId', 'Team', 'PriorTeamRaceLapRatio']], on=['RaceId', 'Team'], how='left')

    dnf = frame['Dnf'].astype(float)
    count = dnf.notna().astype(float)
    prior_dnf = dnf.groupby(frame['Driver'], sort=False).transform(lambda s: s.shift().expanding().sum()).fillna(0.0)
    prior_n = count.groupby(frame['Driver'], sort=False).transform(lambda s: s.shift().expanding().sum()).fillna(0.0)
    per_race = pd.DataFrame(dict(RaceId=frame['RaceId'], d=dnf.fillna(0.0), n=count)).groupby('RaceId', sort=False).sum()
    per_race = per_race.reindex(races)
    earlier_d, earlier_n = per_race['d'].cumsum().shift(fill_value=0.0), per_race['n'].cumsum().shift(fill_value=0.0)
    field = (earlier_d / earlier_n).where(earlier_n > 0, DEFAULT_DNF)
    field_rate = frame['RaceId'].map(field)
    frame['PriorDnfRate'] = ((prior_dnf + DNF_PRIOR_RACES * field_rate) / (prior_n + DNF_PRIOR_RACES)).clip(0, 1)
    return frame


def target_features(target_q_wet):
    """Feature set for the target: QualiRatio is dropped when the target's qualifying was wet."""
    return list(NO_QUALI if target_q_wet else FEATURES)


# ---------------------------------------------------------------------------------------------
# Models (the interface shared with fastest_lap_challengers.py)


def fit(train_df, features):
    """Ridge on RaceLapRatio over the InRegression rows; imputer and scaler fitted here only."""
    rows = train_df[train_df['InRegression'].astype(bool)]
    if rows.empty:
        raise ValueError('no training rows in the regression')
    pipe = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    pipe.fit(rows[features].astype(float), rows['RaceLapRatio'].astype(float))
    return SimpleNamespace(pipe=pipe, features=list(features))


def predict_ratio(fitted, df):
    return pd.Series(fitted.pipe.predict(df[fitted.features].astype(float)), index=df.index, name='PredRatio')


RIDGE = SimpleNamespace(name='ridge', fit=fit, predict_ratio=predict_ratio, predict_proba=None)


def fixed_features(spec, features, name):
    """The same model with a fixed feature list, whatever validate() passes."""
    return SimpleNamespace(name=name, fit=lambda train_df, _: spec.fit(train_df, features),
                           predict_ratio=spec.predict_ratio, predict_proba=spec.predict_proba)


def _pick_proba(race_df, pick):
    n = len(race_df)
    probs = pd.Series((1 - BASELINE_PICK) / (n - 1) if n > 1 else 1.0, index=race_df.index, name='PFastest')
    probs[pick] = BASELINE_PICK if n > 1 else 1.0
    return probs


def _best(race_df, column, fallback='GridRank'):
    values = race_df[column]
    if values.notna().any():
        return values.idxmin()
    return race_df[fallback].idxmin() if race_df[fallback].notna().any() else race_df.index[0]


def _baseline(name, pick):
    return SimpleNamespace(name=name, fit=lambda train_df, features: train_df,
                           predict_ratio=lambda fitted, df: None,
                           predict_proba=lambda fitted, race_df: _pick_proba(race_df, pick(fitted, race_df)))


def _season_leader(train_df, race_df):
    counts = train_df[train_df['IsFastest'].astype(bool)]['Driver'].value_counts()
    scored = race_df.assign(_n=race_df['Driver'].map(counts).fillna(0), _g=race_df['GridRank'].fillna(99))
    if scored['_n'].max() == 0:
        return _best(race_df, 'GridRank')
    return scored.sort_values(['_n', '_g'], ascending=[False, True], kind='stable').index[0]


# Baselines: probability BASELINE_PICK on one driver, the rest spread evenly, so log loss is finite.
POLE = _baseline('pole', lambda fitted, race_df: _best(race_df, 'GridRank'))
LONG_RUN = _baseline('best_long_run', lambda fitted, race_df: _best(race_df, 'LongRunRatio'))
SEASON_LEADER = _baseline('season_leader', _season_leader)


def simulate_fastest(ratio, dnf_rate, sigma, draws=N_DRAWS, seed=SEED):
    """P(fastest lap) per driver: lap = ratio + N(0, sigma), a driver retires with dnf_rate and
    then sets no lap. Draws where nobody finishes are dropped, so the result sums to 1."""
    r = np.asarray(ratio, dtype=float)
    if np.isnan(r).all():
        r = np.ones_like(r)
    r = np.where(np.isnan(r), np.nanmax(r), r)
    p_dnf = np.clip(np.nan_to_num(np.asarray(dnf_rate, dtype=float), nan=DEFAULT_DNF), 0, 1)
    rng = np.random.default_rng(seed)
    laps = r + sigma * rng.standard_normal((draws, len(r)))
    alive = rng.random((draws, len(r))) >= p_dnf
    laps[~alive] = np.inf
    some = alive.any(axis=1)
    if not some.any():
        counts = np.where(p_dnf < 1, 1.0, 0.0) if (p_dnf < 1).any() else np.ones(len(r))
    else:
        counts = np.bincount(laps[some].argmin(axis=1), minlength=len(r)).astype(float)
    return pd.Series(counts / counts.sum(), index=getattr(ratio, 'index', None), name='PFastest')


def race_probs(spec, fitted, race_df, sigma, draws=N_DRAWS, seed=SEED):
    """P(fastest) of one race from a spec: its own predict_proba, else a simulation of its ratios.
    None when the spec supports neither."""
    proba = getattr(spec, 'predict_proba', None)
    probs = proba(fitted, race_df) if callable(proba) else None
    if probs is not None:
        return probs.reindex(race_df.index).fillna(0.0) / probs.sum()
    ratio = spec.predict_ratio(fitted, race_df)
    if ratio is None:
        return None
    return simulate_fastest(ratio, race_df['PriorDnfRate'], sigma, draws, seed)


def score_probs(probs, race_df):
    """Metrics of one race's probabilities against its fastest-lap driver."""
    winner = race_df.index[race_df['IsFastest'].astype(bool)][0]
    p = float(probs[winner])
    y = (race_df.index == winner).astype(float)
    rank = float(probs.rank(ascending=False, method='average')[winner])
    return dict(Setter=race_df.loc[winner, 'Driver'], Pick=race_df.loc[probs.idxmax(), 'Driver'], PSetter=p,
                LogLoss=-math.log(max(p, PROB_FLOOR)), Brier=float(((probs.to_numpy() - y) ** 2).sum()),
                Top1=float(probs.idxmax() == winner), SetterRank=rank)


def race_table(frame):
    """One row per race: RaceId, RaceStartUtc, Wet, Known (exactly one IsFastest)."""
    table = frame.groupby('RaceId', sort=False).agg(RaceStartUtc=('RaceStartUtc', 'first'),
                                                    Wet=('RaceWet', 'first'), Fastest=('IsFastest', 'sum'))
    table['Known'] = table['Fastest'] == 1
    if 'IsTarget' in frame:
        table['Known'] &= ~frame.groupby('RaceId', sort=False)['IsTarget'].any()
    return table.reset_index().sort_values('RaceStartUtc', kind='stable')


def validate(models, frame, features, min_train_races=MIN_TRAIN_RACES, sigma=SIGMAS, draws=N_DRAWS, seed=SEED):
    """Walk-forward over dry races with known setters: each is predicted from the dry races
    before it, once min_train_races exist. Models without predict_proba are simulated at each
    sigma in `sigma`.

    The sigma is tuned by nested walk-forward: each fold is scored at the sigma with the lowest
    mean log loss over the folds strictly before it. Those earlier folds were each trained on
    races before themselves, so they are the inner walk-forward, and a fold's sigma never sees its
    own setter or a later one. The first fold has no earlier fold and is left out for every model.
    The deployed sigma (summary's Sigma) is the one the folds before the target select, i.e. all
    of them.

    Returns (per_race, summary): per_race has one row per model and fold race at its nested sigma
    (Model, RaceId, Sigma, TrainRaces, Setter, Pick, PSetter, LogLoss, Brier, Top1, SetterRank);
    summary is indexed by model with Folds, the deployed Sigma and the mean metrics.
    """
    sigmas = tuple(np.atleast_1d(sigma))
    races = race_table(frame)
    dry = races[~races['Wet'].astype(bool) & races['Known']]
    rows = []
    for _, race in dry.iterrows():
        train_ids = dry.loc[dry['RaceStartUtc'] < race['RaceStartUtc'], 'RaceId']
        if len(train_ids) < min_train_races:
            continue
        train = frame[frame['RaceId'].isin(train_ids)]
        test = frame[frame['RaceId'] == race['RaceId']]
        for name, spec in models.items():
            fitted = spec.fit(train, features)
            proba = getattr(spec, 'predict_proba', None)
            probs = proba(fitted, test) if callable(proba) else None
            base = dict(Model=name, RaceId=race['RaceId'], RaceStartUtc=race['RaceStartUtc'], TrainRaces=len(train_ids))
            if probs is not None:
                rows.append(dict(base, Sigma=np.nan, **score_probs(probs.reindex(test.index).fillna(0.0) / probs.sum(), test)))
                continue
            ratio = spec.predict_ratio(fitted, test)
            if ratio is None:
                continue
            for s in sigmas:
                rows.append(dict(base, Sigma=s, **score_probs(
                    simulate_fastest(ratio, test['PriorDnfRate'], s, draws, seed), test)))
    columns = ['Model', 'RaceId', 'RaceStartUtc', 'TrainRaces', 'Sigma', 'Setter', 'Pick', 'PSetter', 'LogLoss',
               'Brier', 'Top1', 'SetterRank']
    per = pd.DataFrame(rows, columns=columns)
    if per.empty:
        raise ValueError(f'no walk-forward fold: fewer than {min_train_races + 1} dry races with a known setter')
    first = per['RaceStartUtc'].min()
    keep, deployed = [], {}
    for name, rows_m in per.groupby('Model', sort=False):
        if rows_m['Sigma'].notna().any():
            deployed[name] = best_sigma(rows_m)
            nested = []
            for start, fold in rows_m.groupby('RaceStartUtc', sort=True):
                earlier = rows_m[rows_m['RaceStartUtc'] < start]
                if not earlier.empty:
                    nested.append(fold[fold['Sigma'] == best_sigma(earlier)])
            rows_m = pd.concat(nested) if nested else rows_m.iloc[:0]
        keep.append(rows_m[rows_m['RaceStartUtc'] > first])
    per = pd.concat(keep, ignore_index=True)
    if per.empty:
        raise ValueError(f'no nested walk-forward fold: fewer than {min_train_races + 2} dry races with a known setter')
    summary = per.groupby('Model', sort=False).agg(
        Folds=('RaceId', 'count'), LogLoss=('LogLoss', 'mean'), Brier=('Brier', 'mean'),
        Top1=('Top1', 'mean'), SetterRank=('SetterRank', 'mean'), PSetter=('PSetter', 'mean'))
    summary.insert(1, 'Sigma', pd.Series(deployed, dtype=float).reindex(summary.index))
    return per, summary


def best_sigma(rows):
    """The sigma with the lowest mean log loss over `rows` (the smallest on a tie)."""
    return rows.groupby('Sigma')['LogLoss'].mean().idxmin()


def paired_bootstrap(per_race, base, other, n=BOOTSTRAP, seed=SEED):
    """Mean log-loss difference (other - base) over shared races and its 95% bootstrap CI."""
    table = per_race.pivot_table(index='RaceId', columns='Model', values='LogLoss')[[base, other]].dropna()
    diff = (table[other] - table[base]).to_numpy()
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return dict(Model=other, Races=len(diff), MeanDiff=float(diff.mean()),
                Low=float(np.percentile(means, 2.5)), High=float(np.percentile(means, 97.5)))


def choose_model(per_race, challengers, base='ridge'):
    """Ridge unless a challenger has a lower mean log loss and a CI of the difference below 0."""
    boots = [paired_bootstrap(per_race, base, name) for name in challengers if name in set(per_race['Model'])]
    better = [b for b in boots if b['MeanDiff'] < 0 and b['High'] < 0]
    if not better:
        return base, boots, f'{base}: no challenger beat it with a bootstrap CI below 0'
    best = min(better, key=lambda b: b['MeanDiff'])
    return best['Model'], boots, (f"{best['Model']} replaces {base}: log loss {best['MeanDiff']:+.3f} "
                                  f"(95% CI {best['Low']:+.3f} to {best['High']:+.3f})")


def fit_lambda(frame, kind, spec, features, sigma, min_train_races=MIN_TRAIN_RACES, draws=N_DRAWS, seed=SEED):
    """lambda maximising the likelihood of the actual setters of earlier `kind` ('drying' or
    'wet') 2026 races, under (1 - lambda) p_dry + lambda u. Returns (lambda or None, races)."""
    races = race_table(frame)
    cond = frame.groupby('RaceId', sort=False)['Condition'].first()
    dry = races[~races['Wet'].astype(bool) & races['Known']]
    targets = races[races['Known'] & (races['RaceId'].map(cond) == kind)]
    pairs = []
    for _, race in targets.iterrows():
        train_ids = dry.loc[dry['RaceStartUtc'] < race['RaceStartUtc'], 'RaceId']
        if len(train_ids) < min_train_races:
            continue
        test = frame[frame['RaceId'] == race['RaceId']]
        p = race_probs(spec, spec.fit(frame[frame['RaceId'].isin(train_ids)], features), test, sigma, draws, seed)
        u = uniform_finishers(test['PriorDnfRate'])
        winner = test.index[test['IsFastest'].astype(bool)][0]
        pairs.append((p[winner], u[winner]))
    if len(pairs) < MIN_LAMBDA_RACES:
        return None, len(pairs)
    grid = np.linspace(0, 1, 101)
    ll = [sum(math.log(max((1 - g) * p + g * u, 1e-12)) for p, u in pairs) for g in grid]
    return float(grid[int(np.argmax(ll))]), len(pairs)


def uniform_finishers(dnf_rate):
    """Near-uniform P(fastest) over likely finishers: proportional to 1 - PriorDnfRate."""
    w = (1 - pd.Series(dnf_rate, dtype=float).fillna(DEFAULT_DNF)).clip(lower=0)
    return w / w.sum() if w.sum() > 0 else pd.Series(1 / len(w), index=w.index)


def scenario_probs(p_dry, dnf_rate, lambdas, weights):
    """{'dry', 'drying', 'wet', 'total'}: each sums to 1."""
    u = uniform_finishers(dnf_rate)
    out = {'dry': p_dry / p_dry.sum()}
    for kind in ('drying', 'wet'):
        out[kind] = (1 - lambdas[kind]) * out['dry'] + lambdas[kind] * u
    out['total'] = sum(weights[s] * out[s] for s in SCENARIOS)
    return out


# ---------------------------------------------------------------------------------------------
# Fastest-lap time (pure)


def reference_split(name, ref, profiles):
    """((seconds per zone) of the reference lap `ref` (practice_reference's tuple) or None
    when it has no usable profile, note or None)."""
    row, note = reference_profile(profiles, name, ref) if profiles is not None else (None, None)
    return (None if row is None else zone_split(row, row)), note


def race_times(names, laps, weekend, wet, profiles=None):
    """Per race: FLSeconds (race's fastest valid lap), PracticeRef (best dry practice lap),
    QualiBest (fastest Q lap when Q was dry) and, from the lap profiles, <zone>Ref (the reference
    lap's seconds in each of ZONES) and <zone>FL (the fastest lap's, over the same stretches). A fastest lap whose speed trace does not match the reference lap's
    (MIN_TRACE_CORR) gets no split; the notes say which."""
    rows, notes = [], []
    for name in names:
        wk = weekend[weekend['EventName'] == name]
        ref = practice_reference(wk, wet) if len(wk) else None
        q = wk[(wk['Session'] == 'Q') & ~np.array([bool(wet.get((name, 'Q'), False))] * len(wk), dtype=bool)]
        race = laps[laps['EventName'] == name]
        fl = race['BestLapSeconds']
        row = dict(RaceId=name, FLSeconds=fl.min() if len(fl) else np.nan,
                   PracticeRef=ref[0] if ref else np.nan,
                   QualiBest=q['BestLapSeconds'].min() if len(q) else np.nan,
                   **{f'{z}{k}': np.nan for k in ('Ref', 'FL') for z in ZONES})
        ref_profile, note = reference_profile(profiles, name, ref) if profiles is not None else (None, None)
        notes += [note] if note else []
        if ref_profile is not None:
            row.update(zip([f'{z}Ref' for z in ZONES], zone_split(ref_profile, ref_profile)))
            if len(fl):
                setter = race.loc[fl.idxmin(), 'Driver']
                fl_profile = find_profile(profiles, name, 'R', setter, fl.min())
                corr = np.nan if fl_profile is None else trace_corr(ref_profile, fl_profile)
                if fl_profile is not None and not corr >= MIN_TRACE_CORR:
                    notes.append(f'{name}: telemetry of the fastest lap ({setter}) does not match the reference '
                                 f'lap (speed correlation {corr:.2f}); no straight / corner split for this race')
                elif fl_profile is not None:
                    row.update(zip([f'{z}FL' for z in ZONES], zone_split(ref_profile, fl_profile)))
        rows.append(row)
    frame = pd.DataFrame(rows).set_index('RaceId')
    frame.attrs['notes'] = notes
    return frame


def venue_offsets(history, wet_history=None):
    """{CircuitId: offset}: mean over dry seasons of ln(FL / pole) minus that season's mean.

    A race is left out when the wet history lists it as wet or drying (start within ROUND_MATCH)
    or its fastest lap beat pole (a wet qualifying)."""
    if history is None or history.empty:
        return {}
    h = history.copy()
    h['LogRatio'] = np.log(h['FLSeconds'] / h['PoleSeconds'])
    wet_starts = [] if wet_history is None else list(
        wet_history.loc[wet_history['Condition'].isin(['wet', 'drying']), 'RaceStartUtc'].dropna())
    h['Wet'] = [any(abs(s - w) <= ROUND_MATCH for w in wet_starts) for s in h['RaceStartUtc']]
    h = h[~h['Wet'] & (h['LogRatio'] > 0)]
    h['Centred'] = h['LogRatio'] - h.groupby('Year')['LogRatio'].transform('mean')
    return h.groupby('CircuitId')['Centred'].mean().to_dict()


def time_validate(times, order, conditions, offsets, min_train_races=MIN_TRAIN_RACES, has_offset=None):
    """Walk-forward MAE of the dry fastest-lap time over dry races in `order`.

    Models: 'ref x mean ratio' (best dry practice lap times the mean earlier FL/ref ratio, the
    baseline), 'ref x mean ratio + venue' (the same with per-circuit offsets; `offsets` maps
    RaceId to a log offset), 'pole x mean ratio' (dry Q best lap times the mean FL/pole ratio) and,
    when `times` has lap profiles, CORNER_MODEL (the reference lap's straights, slow corners and fast
    corners, each times its own mean earlier FL/ref ratio).
    NESTED_CHOICE is the honest score of the model choice: each fold uses, among the baseline, the
    venue model (only when the fold's circuit has an offset: `has_offset`, default all races) and
    the zone model (when it predicts the fold), the one with the lowest MAE over the folds
    strictly before it that all of them scored, as the target's choice is made. The first fold has
    no earlier fold and is not scored for it.
    """
    t = times.loc[[r for r in order if conditions.get(r) == 'dry' and r in times.index]]
    t = t.assign(LR=np.log(t['FLSeconds'] / t['PracticeRef']), LQ=np.log(t['FLSeconds'] / t['QualiBest']),
                 Off=[offsets.get(r, 0.0) for r in t.index])
    rows = []
    for i, (race, row) in enumerate(t.iterrows()):
        earlier = t.iloc[:i]
        usable = earlier.dropna(subset=['LR'])
        if len(usable) < min_train_races or pd.isna(row['LR']):
            continue
        preds = {BASE_MODEL: row['PracticeRef'] * math.exp(usable['LR'].mean()),
                 VENUE_MODEL: row['PracticeRef'] * math.exp((usable['LR'] - usable['Off']).mean() + row['Off'])}
        q = earlier.dropna(subset=['LQ'])
        if len(q) >= min_train_races and pd.notna(row['QualiBest']):
            preds['pole x mean ratio'] = row['QualiBest'] * math.exp(q['LQ'].mean())
        if 'StraightRef' in t:
            split = earlier.dropna(subset=['LR', 'StraightRef', 'StraightFL'])
            if len(split) >= min_train_races and pd.notna(row['StraightRef']):
                ratios = zone_ratios(zone_logs(split), split['LR'].mean())
                preds[CORNER_MODEL] = float(row[[f'{z}Ref' for z in ZONES]].to_numpy(float) @ ratios)
        for model, pred in preds.items():
            rows.append(dict(Model=model, RaceId=race, Pred=pred, Actual=row['FLSeconds'],
                             AbsErr=abs(pred - row['FLSeconds']), LogResid=math.log(row['FLSeconds'] / pred)))
    per = pd.DataFrame(rows, columns=['Model', 'RaceId', 'Pred', 'Actual', 'AbsErr', 'LogResid'])
    by_model = {m: per[per['Model'] == m].set_index('RaceId') for m in (BASE_MODEL, VENUE_MODEL, CORNER_MODEL)}
    base = by_model[BASE_MODEL]
    nested = []
    for i, race in enumerate(base.index):
        earlier = base.index[:i]
        if not len(earlier):
            continue
        candidates = [BASE_MODEL] + ([VENUE_MODEL] if has_offset is None or race in has_offset else []) + (
            [CORNER_MODEL] if race in by_model[CORNER_MODEL].index else [])
        use = best_time_model(per[per['RaceId'].isin(earlier)], candidates)
        nested.append(dict(by_model[use].loc[race], Model=NESTED_CHOICE, RaceId=race))
    if nested:
        per = pd.concat([per, pd.DataFrame(nested, columns=per.columns)], ignore_index=True)
    summary = per.groupby('Model', sort=False).agg(Folds=('RaceId', 'count'), MAE=('AbsErr', 'mean'))
    return per, summary


BASE_MODEL = 'ref x mean ratio'
VENUE_MODEL = 'ref x mean ratio + venue'
CORNER_MODEL = 'ref straight + slow / fast corner ratios'
NESTED_CHOICE = 'model chosen on earlier folds'


def best_time_model(per, candidates):
    """The candidate with the lowest MAE over the folds in `per` that every candidate scored; the
    first candidate (the baseline) when there are none or on a tie."""
    scored = per[per['Model'].isin(candidates)]
    common = set(scored['RaceId'])
    for model in candidates:
        common &= set(scored.loc[scored['Model'] == model, 'RaceId'])
    if not common:
        return candidates[0]
    mae = scored[scored['RaceId'].isin(common)].groupby('Model')['AbsErr'].mean()
    return min(candidates, key=lambda m: (mae.get(m, np.inf), candidates.index(m)))


def weighted_quantiles(samples, weights, qs=QUANTILES):
    """Quantiles of a mixture: samples {scenario: array}, weights {scenario: w}."""
    values, w = [], []
    for s, arr in samples.items():
        if weights.get(s, 0) > 0 and len(arr):
            values.append(np.asarray(arr, float))
            w.append(np.full(len(arr), weights[s] / len(arr)))
    values, w = np.concatenate(values), np.concatenate(w)
    order = np.argsort(values)
    values, cum = values[order], np.cumsum(w[order]) - w[order] / 2
    cum /= w.sum()
    return {f'q{q}': float(np.interp(q / 100, cum, values)) for q in qs}


def ratio_samples(kind, wet_history, frame_conditions, times, before):
    """Log(FL / best dry lap) samples for drying or wet races: the wet history plus 2026 races of
    that kind in `times`, earlier than `before`. Falls back to RATIO_DEFAULT, labelled."""
    logs = []
    if wet_history is not None:
        # The history file covers 2026 too, so the lap file's races are not added again.
        # The history's start times are OpenF1's and `before` is the schedule's, so the target's own
        # row is kept out by a margin, and a row without a start only when its season is earlier.
        earlier = (wet_history['RaceStartUtc'] < before - SAME_WEEKEND) | (
            wet_history['RaceStartUtc'].isna() & (wet_history['Year'] < before.year))
        h = wet_history[(wet_history['Condition'] == kind) & earlier]
        logs += list(np.log(pd.to_numeric(h['Ratio'], errors='coerce').dropna()))
    else:
        for race, cond in frame_conditions.items():
            if (cond == kind and race in times.index and pd.notna(times.loc[race, 'PracticeRef'])
                    and pd.notna(times.loc[race, 'FLSeconds'])):
                logs.append(math.log(times.loc[race, 'FLSeconds'] / times.loc[race, 'PracticeRef']))
    ratio, sd = RATIO_DEFAULT[kind]
    if len(logs) >= EMPIRICAL_RATIO_SAMPLES:
        return np.array(logs), f'{len(logs)} {kind} races'
    if len(logs) >= MIN_RATIO_SAMPLES:
        spread = max(float(np.std(logs, ddof=1)), sd)
        grid = stats.norm.ppf(np.linspace(0.01, 0.99, 99), loc=float(np.mean(logs)), scale=spread)
        return grid, (f'{len(logs)} {kind} races: their mean ratio {math.exp(np.mean(logs)):.3f}, log sd '
                      f'{spread:.3f} (at least the assumed {sd})')
    grid = stats.norm.ppf(np.linspace(0.01, 0.99, 99), loc=math.log(ratio), scale=sd)
    return grid, f'assumption: ratio {ratio:.2f}, log sd {sd} (only {len(logs)} {kind} races in the history)'


def scenario_times(ref, dry_pred, dry_resid, drying_logs, wet_logs, weights, wet_ref=None):
    """Per scenario: point and 10/50/90 quantiles in seconds, and the weighted mixture. `wet_ref`
    is the lap the drying and wet ratios multiply (default `ref`)."""
    wet_ref = ref if wet_ref is None else wet_ref
    samples = {'dry': math.log(dry_pred) + np.asarray(dry_resid, float),
               'drying': math.log(wet_ref) + np.asarray(drying_logs, float),
               'wet': math.log(wet_ref) + np.asarray(wet_logs, float)}
    points = {'dry': dry_pred, 'drying': wet_ref * math.exp(np.mean(drying_logs)),
              'wet': wet_ref * math.exp(np.mean(wet_logs))}
    out = {}
    for s in SCENARIOS:
        q = {f'q{p}': float(math.exp(np.percentile(samples[s], p))) for p in QUANTILES}
        out[s] = dict(point=float(points[s]), **q)
    mixed = weighted_quantiles({s: np.exp(samples[s]) for s in SCENARIOS}, weights)
    out['weighted'] = mixed
    return out


# ---------------------------------------------------------------------------------------------
# Prediction (pure, from loaded inputs)


def check_lock(now, race_start):
    if now >= race_start:
        raise ValueError(f'--lock: it is {now:%Y-%m-%d %H:%M} UTC, the race started at {race_start:%Y-%m-%d %H:%M} UTC')


def check_forecast_lock(fetched_at, race_start, now=None):
    """A locked prediction needs a forecast fetched before the race, and not after the prediction's
    own time: one fetched later could describe weather that was not known then."""
    if not fetched_at:
        raise ValueError('--lock: the forecast has no fetched_at time')
    fetched = utc(fetched_at)
    if fetched >= race_start:
        raise ValueError(f'--lock: the forecast was fetched at {fetched:%Y-%m-%d %H:%M} UTC, '
                         f'the race started at {race_start:%Y-%m-%d %H:%M} UTC')
    if now is not None and fetched > now:
        raise ValueError(f'--lock: the forecast was fetched at {fetched:%Y-%m-%d %H:%M} UTC, after the '
                         f'prediction time {now:%Y-%m-%d %H:%M} UTC')


def predict(inputs, weights, weights_source, now, lock=False, challengers=None, lambdas=None,
            draws=N_DRAWS, seed=SEED, sigmas=SIGMAS):
    """Everything to write and print. `inputs` holds the loaded data (see gather()). The replay
    cutoffs follow `inputs['replay_now']` (gather's --now, None on a live run), not `now`, which on a
    live run is the real clock."""
    target = inputs['target']
    replay_now = inputs.get('replay_now')
    if lock:
        check_lock(now, target['RaceStartUtc'])
        check_forecast_lock(weights_source.get('fetched_at'), target['RaceStartUtc'], now)
    weights = normalise_weights(weights)
    laps, weekend, dropped = filter_inputs(inputs['laps'], inputs['weekend'], target['RaceStartUtc'], replay_now)
    notes = list(inputs.get('notes', []))
    if dropped:
        notes.append(f'{dropped} weekend rows from sessions not before their race, the target or the '
                     'prediction time ignored')
    events = (laps[['EventName', 'RaceStartUtc']].drop_duplicates('EventName')
              .sort_values('RaceStartUtc', kind='stable').reset_index(drop=True))
    wet = session_wet_flags(weekend, inputs.get('weather'))
    conditions, cond_notes = race_conditions(list(events['EventName']), inputs.get('weather'), inputs.get('wet_races', ()))
    notes += cond_notes
    dry_names = [n for n in events['EventName'] if conditions[n] == 'dry']
    if len(dry_names) < MIN_TRAIN_RACES + 2:  # nested: the first fold only tunes sigma for the next
        raise ValueError(f'{len(dry_names)} dry training races before the target; at least {MIN_TRAIN_RACES} are '
                         f'needed to fit, one to tune sigma and one more to validate ({MIN_TRAIN_RACES + 2})')
    frame, frame_notes = build_frame(events, laps, weekend, wet, conditions, target, inputs['quali'], inputs.get('results'))
    notes += frame_notes
    q_wet = bool(wet.get((target['EventName'], 'Q'), False))
    features = target_features(q_wet)

    models = {'ridge': RIDGE, 'ridge_with_quali': fixed_features(RIDGE, FEATURES, 'ridge_with_quali'),
              'pole': POLE, 'best_long_run': LONG_RUN, 'season_leader': SEASON_LEADER}
    challengers = dict(challengers or {})
    models.update(challengers)
    history = frame[~frame['IsTarget']]
    per_race, summary = validate(models, history, features, sigma=sigmas, draws=draws, seed=seed)
    chosen, boots, reason = choose_model(per_race, list(challengers))
    spec = models[chosen]
    sigma = float(summary.loc[chosen, 'Sigma']) if pd.notna(summary.loc[chosen, 'Sigma']) else float(summary.loc['ridge', 'Sigma'])

    table = race_table(history)  # as validate: dry races with exactly one known setter
    train = history[history['RaceId'].isin(table.loc[~table['Wet'].astype(bool) & table['Known'], 'RaceId'])]
    target_rows = frame[frame['IsTarget']].copy()
    target_rows.index = target_rows['Driver'].to_numpy()
    fitted = spec.fit(train, features)
    p_dry = race_probs(spec, fitted, target_rows, sigma, draws, seed)
    pred_ratio = spec.predict_ratio(fitted, target_rows)

    lambdas = dict(lambdas or {})
    lambda_info = {}
    for kind in ('drying', 'wet'):
        if lambdas.get(kind) is not None:
            lambda_info[kind] = dict(value=float(lambdas[kind]), source='set by flag')
            continue
        value, n = fit_lambda(history, kind, spec, features, sigma, draws=draws, seed=seed)
        if value is None:
            lambda_info[kind] = dict(value=LAMBDA_DEFAULT[kind], source=f'assumption ({n} earlier 2026 {kind} '
                                     f'races, {MIN_LAMBDA_RACES} needed to fit it)')
        else:
            lambda_info[kind] = dict(value=value, source=f'fitted on {n} earlier 2026 {kind} races')
    n_wet = int((race_table(history).assign(C=lambda t: t['RaceId'].map(conditions))['C'] == 'wet').sum())
    notes.append(wet_skill_note(n_wet))
    probs = scenario_probs(p_dry, target_rows['PriorDnfRate'], {k: v['value'] for k, v in lambda_info.items()}, weights)

    # Time.
    order = list(events['EventName'])
    profiles = filter_profiles(inputs.get('profiles'), target, replay_now)
    times = race_times(order, laps, weekend, wet, profiles)
    notes += times.attrs.get('notes', [])
    circuit = inputs.get('circuits', {})
    by_circuit = venue_offsets(inputs.get('venue_history'), inputs.get('wet_history'))
    offsets = {r: by_circuit.get(circuit.get(r), 0.0) for r in order + [target['EventName']]}
    has_offset = {r for r in order if circuit.get(r) in by_circuit}
    time_per, time_summary = time_validate(times, order, conditions, offsets, has_offset=has_offset)
    use_venue, venue_note = venue_choice(time_summary, circuit.get(target['EventName']), by_circuit)
    if venue_note:
        notes.append(venue_note)
    time_model = VENUE_MODEL if use_venue else BASE_MODEL
    ref = practice_reference(weekend[weekend['EventName'] == target['EventName']], wet)
    dry_times = times.loc[dry_names]
    lr = np.log(dry_times['FLSeconds'] / dry_times['PracticeRef']).dropna()
    if lr.empty:  # fail loudly rather than write a NaN time
        raise ValueError('no dry training race has both a fastest lap and a dry practice reference: '
                         'the fastest-lap time cannot be predicted')
    off = pd.Series({r: offsets[r] for r in lr.index})
    target_off = offsets[target['EventName']] if use_venue else 0.0
    dry_pred = ref[0] * math.exp((lr - (off if use_venue else 0)).mean() + target_off)
    target_split, split_note = reference_split(target['EventName'], ref, profiles)
    notes += [split_note] if split_note else []
    split_races = dry_times.dropna(subset=['FLSeconds', 'PracticeRef', 'StraightRef', 'StraightFL'])
    corner = None
    if profiles is None:
        notes.append('no lap_profiles file: the straight / corner time model is not available')
    elif target_split is None:
        notes.append(f"{target['EventName']}: the reference lap has no profile; straight / corner time model not used")
    elif len(split_races) < MIN_TRAIN_RACES:
        notes.append(f'{len(split_races)} dry training races have lap profiles ({MIN_TRAIN_RACES} needed); '
                     'straight / corner time model not used')
    else:
        ratios = zone_ratios(zone_logs(split_races),
                             np.log(split_races['FLSeconds'] / split_races['PracticeRef']).mean())
        corner = dict(zones={z: dict(seconds=float(sec), ratio=float(r)) for z, sec, r in zip(ZONES, target_split, ratios)},
                      straight_share=float(target_split[0] / ref[0]), slow_corner_kmh=SLOW_CORNER_KMH,
                      races=len(split_races), point=float(target_split @ ratios))
        if best_time_model(time_per, [time_model, CORNER_MODEL]) == CORNER_MODEL:
            time_model, use_venue = CORNER_MODEL, False
            dry_pred = corner['point']
    resid = time_per.loc[time_per['Model'] == time_model, 'LogResid'].to_numpy()
    if len(resid) < 3:
        resid = (lr - lr.mean()).to_numpy()
    cutoff = replay_cutoffs(target['RaceStartUtc'], replay_now)[0]  # a --now replay sees only races out by then
    drying_logs, drying_src = ratio_samples('drying', inputs.get('wet_history'), conditions, times, cutoff)
    wet_logs, wet_src = ratio_samples('wet', inputs.get('wet_history'), conditions, times, cutoff)
    # The history's ratios are over the best dry lap of practice and qualifying; the fallback's are
    # over the practice lap. Each is applied to the lap it was measured against.
    wet_ref = ref[0]
    if inputs.get('wet_history') is not None:
        wet_ref = dry_reference(weekend[weekend['EventName'] == target['EventName']], wet) or ref[0]
    time_out = scenario_times(ref[0], dry_pred, resid, drying_logs, wet_logs, weights, wet_ref=wet_ref)
    for kind, src in (('drying', drying_src), ('wet', wet_src)):
        time_out[kind]['source'] = src
    if time_model == CORNER_MODEL:
        time_out['dry']['source'] = f"{time_model}: " + ', '.join(
            f"{ZONE_NAMES[z]} {v['seconds']:.3f} s x {v['ratio']:.4f}" for z, v in corner['zones'].items()) + (
            f" (means of {corner['races']} earlier dry races)")
    else:
        time_out['dry']['source'] = f"{time_model}: mean of {len(lr)} earlier dry FL / best dry practice ratios" + (
            f', venue offset {target_off:+.4f}' if use_venue else '')

    return dict(target=target, now=now, locked=lock, weights=weights, weights_source=weights_source,
                features=features, target_q_wet=q_wet, chosen=chosen, reason=reason, sigma=sigma,
                summary=summary, per_race=per_race, bootstrap=boots, lambdas=lambda_info, probs=probs,
                pred_ratio=pred_ratio, target_rows=target_rows, time_summary=time_summary,
                numbers=target_numbers(inputs['quali'].get(target['EventName']), laps),
                time_model=time_model, use_venue=use_venue, venue_offset=offsets[target['EventName']],
                corner_split=corner,
                reference=dict(seconds=ref[0], session=ref[1], driver=ref[2], wet_scenario_seconds=wet_ref),
                times=time_out, draws=draws, seed=seed,
                training_races=order, dry_races=dry_names, conditions=conditions, notes=notes,
                hashes=inputs.get('hashes', {}))


# ---------------------------------------------------------------------------------------------
# Output


def _iso(ts):
    return None if ts is None else pd.Timestamp(ts).tz_convert('UTC').strftime('%Y-%m-%dT%H:%M:%SZ')


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(value) else round(float(value), 6)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return _iso(value)
    return value


def to_json(result, written=None):
    """`written` is the real clock at the write; generated_at is --now, which a replay sets earlier."""
    target, probs = result['target'], result['probs']
    order = probs['total'].sort_values(ascending=False, kind='stable').index
    drivers = {d: dict(team=result['target_rows'].loc[d, 'Team'], grid=result['target_rows'].loc[d, 'GridRank'],
                       predicted_ratio=None if result['pred_ratio'] is None else result['pred_ratio'][d],
                       prior_dnf_rate=result['target_rows'].loc[d, 'PriorDnfRate'],
                       number=result.get('numbers', {}).get(d),
                       **{s: probs[s][d] for s in (*SCENARIOS, 'total')}) for d in order}
    return _clean(dict(
        generated_at=_iso(result['now']), written_at=None if written is None else _iso(written),
        locked=result['locked'], year=target['RaceStartUtc'].year,
        event=target['EventName'], round=target.get('Round'), race_start_utc=_iso(target['RaceStartUtc']),
        inputs=result['hashes'],
        weights=dict(**result['weights'], **result['weights_source']),
        model=dict(name=result['chosen'], reason=result['reason'], features=result['features'],
                   target_qualifying_wet=result['target_q_wet'], sigma=result['sigma'],
                   draws=result['draws'], seed=result['seed'],
                   lambdas=result['lambdas']),
        probabilities=drivers,
        time=dict(reference=result['reference'], model=result['time_model'], venue_offset=result['venue_offset'],
                  venue_offset_used=result['use_venue'], straight_corner=result.get('corner_split'),
                  **result['times']),
        walk_forward=dict(
            probability=result['summary'].reset_index().to_dict('records'),
            bootstrap=result['bootstrap'],
            time=result['time_summary'].reset_index().to_dict('records'),
            folds=result['per_race'][['Model', 'RaceId', 'Setter', 'Pick', 'PSetter', 'LogLoss']].to_dict('records')),
        training_races={r: result['conditions'][r] for r in result['training_races']},
        notes=result['notes']))


def _fmt_time(seconds):
    return f'{int(seconds // 60)}:{seconds % 60:06.3f}'


def render_summary(result):
    target, probs, s = result['target'], result['probs'], result['summary']
    w = result['weights']
    lines = [f"Fastest lap: {target['EventName']} {target['RaceStartUtc']:%Y-%m-%d %H:%M} UTC "
             f"({len(result['training_races'])} earlier races, {len(result['dry_races'])} dry)",
             f"Weights dry/drying/wet {w['dry']:.2f}/{w['drying']:.2f}/{w['wet']:.2f} "
             f"({result['weights_source'].get('source')}, fetched {result['weights_source'].get('fetched_at')})",
             f"Model {result['chosen']} (sigma {result['sigma']}), features: {', '.join(result['features'])}"
             + (' [target Q wet: QualiRatio dropped]' if result['target_q_wet'] else ''),
             f"lambda drying {result['lambdas']['drying']['value']:.2f} ({result['lambdas']['drying']['source']}); "
             f"wet {result['lambdas']['wet']['value']:.2f} ({result['lambdas']['wet']['source']})", '',
             f"{'Driver':<7}{'Grid':>5}{'Dry':>8}{'Drying':>8}{'Wet':>8}{'Total':>8}"]
    for d in probs['total'].sort_values(ascending=False, kind='stable').index[:12]:
        lines.append(f"{d:<7}{result['target_rows'].loc[d, 'GridRank']:>5.0f}"
                     + ''.join(f'{100 * probs[k][d]:>7.1f}%' for k in (*SCENARIOS, 'total')))
    ref = result['reference']
    lines += ['', f"Reference: best dry practice lap {_fmt_time(ref['seconds'])} ({ref['driver']}, {ref['session']})"]
    split = result.get('corner_split')
    if split:
        lines.append(f"  {100 * split['straight_share']:.0f}% of the lap flat out; fastest lap / reference over "
                     f"{split['races']} earlier dry races (corners split at {split['slow_corner_kmh']} km/h): "
                     + ', '.join(f"{ZONE_NAMES[z]} {v['seconds']:.3f} s x {v['ratio']:.4f}"
                                 for z, v in split['zones'].items())
                     + f" = {_fmt_time(split['point'])}")
    for k in (*SCENARIOS, 'weighted'):
        t = result['times'][k]
        point = f"{_fmt_time(t['point'])} " if 'point' in t else ''
        lines.append(f"  {k:<9}{point}[10/50/90: {_fmt_time(t['q10'])} / {_fmt_time(t['q50'])} / {_fmt_time(t['q90'])}]"
                     + (f"  ({t['source']})" if 'source' in t else ''))
    lines += ['', 'Walk-forward (dry 2026 races; lower log loss / Brier / rank is better):',
              f"{'Model':<18}{'Folds':>6}{'Sigma':>7}{'LogLoss':>9}{'Brier':>7}{'Top1':>6}{'Rank':>6}{'P(set)':>8}"]
    for model, row in s.sort_values('LogLoss').iterrows():
        sig = '' if pd.isna(row['Sigma']) else f"{row['Sigma']:g}"
        lines.append(f"{model:<18}{int(row['Folds']):>6}{sig:>7}{row['LogLoss']:>9.3f}{row['Brier']:>7.3f}"
                     f"{100 * row['Top1']:>5.0f}%{row['SetterRank']:>6.1f}{100 * row['PSetter']:>7.1f}%")
    for b in result['bootstrap']:
        lines.append(f"  bootstrap {b['Model']} - ridge: {b['MeanDiff']:+.3f} (95% CI {b['Low']:+.3f} to {b['High']:+.3f}, {b['Races']} races)")
    lines.append(f"  -> {result['reason']}")
    lines += ['', 'Time walk-forward (dry races):']
    for model, row in result['time_summary'].iterrows():
        lines.append(f"  {model:<42}{int(row['Folds']):>3} folds  MAE {row['MAE']:.3f} s")
    lines.append(f"  -> using {result['time_model']}" + ('' if result['time_model'] == CORNER_MODEL else
                 f" (venue offset for the target {result['venue_offset']:+.4f})"))
    lines += [f'note: {n}' for n in result['notes']]
    return '\n'.join(lines)


# ---------------------------------------------------------------------------------------------
# Scoring after the race (reads the official result only)


def score(prediction, official):
    """Score a saved prediction against the official fastest lap. `official` rows as returned by
    collect_award_data.official_fastest_laps."""
    start = utc(prediction['race_start_utc'])
    match = [o for o in official if abs(o['RaceStartUtc'] - start) <= SCORE_MATCH]
    if len(match) != 1:
        raise ValueError(f"no official fastest lap for {prediction['event']} yet ({len(match)} matches)")
    actual = dict(match[0])
    probs = prediction['probabilities']
    if actual['Driver'] not in probs and actual.get('DriverNumber') is not None:
        # A stand-in or a Jolpica code that is not the OpenF1 acronym the prediction used: the car number.
        by_number = {str(v['number']): d for d, v in probs.items() if v.get('number') is not None}
        actual['Driver'] = by_number.get(str(actual['DriverNumber']), actual['Driver'])
    # False when the official code is not a driver of the prediction (a late stand-in, or a
    # Jolpica code that differs from the OpenF1 acronym): the scores below then count a miss.
    written = prediction.get('written_at')
    out = dict(driver=actual['Driver'], seconds=actual['Seconds'], scenarios={},
               setter_in_prediction=actual['Driver'] in probs, written_at=written,
               written_before_start=None if not written else utc(written) < start)
    for k in (*SCENARIOS, 'total'):
        p = pd.Series({d: v[k] for d, v in probs.items()})
        p_setter = float(p.get(actual['Driver'], 0.0))
        y = (p.index == actual['Driver']).astype(float)
        out['scenarios'][k] = dict(p=p_setter, log_loss=-math.log(max(p_setter, PROB_FLOOR)),
                                   brier=float(((p.to_numpy() - y) ** 2).sum()) + (0 if actual['Driver'] in p else 1),
                                   rank=float(p.rank(ascending=False)[actual['Driver']]) if actual['Driver'] in p else None,
                                   top1=p.idxmax() == actual['Driver'])
    t = prediction['time']
    out['time'] = {k: dict(**{q: t[k][q] for q in ('q10', 'q50', 'q90')},
                           error=actual['Seconds'] - t[k]['q50'],
                           inside_10_90=t[k]['q10'] <= actual['Seconds'] <= t[k]['q90'])
                   for k in (*SCENARIOS, 'weighted')}
    return out


# ---------------------------------------------------------------------------------------------
# Gathering inputs (I/O) and the command line


def slug(text):
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', '_', text.lower().replace(' grand prix', '')).strip('_')


def venue_choice(time_summary, target_circuit, by_circuit):
    """(use the venue offset, note). The venue model needs the target circuit's own offset: without
    it the training offsets would be removed and nothing added back, biasing the time."""
    better = (VENUE_MODEL in time_summary.index
              and time_summary.loc[VENUE_MODEL, 'MAE'] < time_summary.loc[BASE_MODEL, 'MAE'])
    if better and target_circuit not in by_circuit:
        return False, (f'venue offset not used: the walk-forward prefers it but the target circuit '
                       f'({target_circuit or "not matched"}) has no venue history')
    return better, None


def check_overwrite(path, locked, race_start=None, clock=None):
    """A locked prediction on disk is the pre-race record: only another locked run (which is itself
    before the race) may replace it. Once the real clock reaches the race start, no saved prediction
    is replaced, locked or not. A later rerun must name another file with --out."""
    path = Path(path)
    if not path.exists():
        return
    clock = clock if clock is not None else parse_now(None)
    if race_start is not None and clock >= race_start:
        raise ValueError(f'{_shown(path)} was saved for a race that started at {race_start:%Y-%m-%d %H:%M} UTC; '
                         'it is not replaced after the start. Pass --out to write elsewhere or --no-write.')
    if locked:
        return
    try:
        saved = json.loads(path.read_text())
    except ValueError:
        return
    if isinstance(saved, dict) and saved.get('locked'):
        raise ValueError(f'{_shown(path)} holds a locked prediction made at {saved.get("generated_at")}; this run '
                         f'is not locked, so it will not replace it. Pass --out to write elsewhere or --no-write.')


def output_path(year, event, out_dir=OUT_DIR):
    return Path(out_dir) / f'fastest_lap_prediction_{year}_{slug(event)}.json'


def match_rounds(schedule, events):
    """{EventName: Jolpica row} by nearest race start within ROUND_MATCH."""
    out = {}
    if schedule.empty:  # Jolpica answered with no rounds
        return out
    for name, start in events:
        gaps = (schedule['JolpicaStartUtc'] - start).abs()
        if len(gaps) and gaps.min() <= ROUND_MATCH:
            out[name] = schedule.loc[gaps.idxmin()]
    return out


def parse_grid(text):
    codes = [c.strip().upper() for c in text.split(',') if c.strip()]
    return pd.DataFrame(dict(Driver=codes, Position=range(1, len(codes) + 1), Team=None))


def gather(year, event, out_dir=OUT_DIR, refresh=False, wet_races=(), grid=None, cache_dir=JOLPICA_CACHE,
           now=None):
    """Load every input for predict(). Network: Jolpica only (qualifying, earlier race results,
    venue history); never the target race's result. With `now` (a --now replay), races that had not
    started by then and a target qualifying that had not started are not downloaded either."""
    paths = dict(fastest_laps=Path(out_dir) / f'fastest_laps_{year}.json',
                 weekend_sessions=Path(out_dir) / f'weekend_sessions_{year}.json',
                 session_weather=Path(out_dir) / f'session_weather_{year}.json',
                 wet_race_history=Path(out_dir) / 'wet_race_history.json',
                 lap_profiles=Path(out_dir) / f'lap_profiles_{year}.json')
    laps, weekend = load_rows(paths['fastest_laps']), load_rows(paths['weekend_sessions'])
    target_rows = weekend[weekend['EventName'] == event]
    if target_rows.empty:
        raise ValueError(f'{year} {event}: no practice or qualifying rows in {paths["weekend_sessions"].name}')
    target_start = target_rows['RaceStartUtc'].iloc[0]
    weather, wet_history = load_weather(paths['session_weather']), load_wet_history(paths['wet_race_history'])
    hashes = {_shown(p): sha256(p)
              for p in paths.values() if p.exists()}
    notes = []
    if wet_history is None:
        notes.append('no wet_race_history file: drying and wet time ratios are assumptions')
    kw = dict(cache_dir=cache_dir, refresh=refresh)
    race_cutoff, session_cutoff = replay_cutoffs(target_start, now)
    events = (laps.loc[laps['RaceStartUtc'] < race_cutoff, ['EventName', 'RaceStartUtc']]
              .drop_duplicates('EventName').sort_values('RaceStartUtc'))
    quali_start = target_rows.loc[target_rows['Session'] == 'Q', 'SessionStartUtc'].min()
    # A replay loads the target's qualifying only when its row shows it was over by `now`; with no
    # Q row there is no evidence it was, so it is not loaded.
    target_quali = now is None or (pd.notna(quali_start) and quali_start < session_cutoff)
    quali, results, circuits, files = {}, {}, {}, []
    target = dict(EventName=event, RaceStartUtc=target_start, Round=None)
    try:
        schedule, f = jolpica_schedule(year, **kw)
        files.append(f)
        rounds = match_rounds(schedule, list(events.itertuples(index=False, name=None)) + [(event, target_start)])
        target_round = int(rounds[event]['Round']) if event in rounds else None
        for name, start in list(events.itertuples(index=False, name=None)) + [(event, target_start)]:
            if name not in rounds:
                notes.append(f'{name}: no Jolpica round within {ROUND_MATCH}')
                continue
            r = rounds[name]
            # A training race matched to the target's round, or to a round Jolpica dates at or after
            # the target, would load the target's own qualifying or result: it is left out.
            if name != event and (int(r['Round']) == target_round
                                  or ('JolpicaStartUtc' in r and pd.notna(r['JolpicaStartUtc'])
                                      and r['JolpicaStartUtc'] >= target_start)):
                notes.append(f"{name}: matched Jolpica round {int(r['Round'])} is the target's or later; not loaded")
                continue
            circuits[name] = r['CircuitId']
            if name == event:
                target['Round'] = int(r['Round'])
                if not target_quali:
                    notes.append(f'{event}: qualifying had not started at {now:%Y-%m-%d %H:%M} UTC, not loaded')
                    continue
            q, f = jolpica_qualifying(year, int(r['Round']), **kw)
            files.append(f)
            if len(q):
                quali[name] = q
            if name != event:
                res, f = jolpica_results(year, int(r['Round']), start, target_start, **kw)
                files.append(f)
                if len(res):
                    results[name] = res
        history, hfiles = jolpica_venue_history(venue_seasons(year), **kw)
        files += hfiles
    except ad.DownloadError as error:
        notes.append(f'Jolpica failed ({error}); falling back where possible')
        history = None
    if grid is not None:
        quali[event] = parse_grid(grid)
        notes.append('target qualifying order set by --grid')
    hashes.update({_shown(f): sha256(f) for f in files if Path(f).exists()})
    return dict(target=target, laps=laps, weekend=weekend, weather=weather, wet_history=wet_history,
                profiles=load_profiles(paths['lap_profiles']),
                quali=quali, results=results, circuits=circuits, venue_history=history,
                wet_races=tuple(wet_races), hashes=hashes, notes=notes, replay_now=now)


def _shown(path):
    """A file's path relative to the repository, or as given when it lies outside it."""
    path = Path(path)
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def parse_now(text):
    return utc(text) if text else pd.Timestamp(datetime.now(timezone.utc))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--year', type=int, default=DEFAULT_YEAR)
    parser.add_argument('--event', default=DEFAULT_EVENT)
    parser.add_argument('--weights-from', help='forecast JSON with weights {dry, drying, wet} and fetched_at')
    parser.add_argument('--weights', help='placeholder weights "dry,drying,wet" (default: equal, labelled placeholder)')
    parser.add_argument('--lock', action='store_true', help='refuse to run at or after the race start; needs --weights-from')
    parser.add_argument('--now', help='ISO time to treat as now (UTC if no zone); default: the clock')
    parser.add_argument('--challengers', action='store_true', help='also validate fastest_lap_challengers models')
    parser.add_argument('--lambda-drying', type=float, help='set lambda for the drying scenario')
    parser.add_argument('--lambda-wet', type=float, help='set lambda for the wet scenario')
    parser.add_argument('--wet-races', default='', help='comma-separated 2026 races to count wet without a weather file')
    parser.add_argument('--grid', help='target qualifying order "NOR,RUS,..." when Jolpica has none')
    parser.add_argument('--draws', type=int, default=N_DRAWS)
    parser.add_argument('--refresh', action='store_true', help='refetch cached Jolpica documents')
    parser.add_argument('--out', help='output JSON path (default results/awards/fastest_lap_prediction_<year>_<event>.json)')
    parser.add_argument('--no-write', action='store_true', help='print only')
    parser.add_argument('--score', metavar='PREDICTION_JSON', help='score a saved prediction after the race')
    args = parser.parse_args(argv)

    if args.score:
        prediction = json.loads(Path(args.score).read_text())
        out = score(prediction, ad.official_fastest_laps(int(prediction['year'])))
        print(f"Official fastest lap: {out['driver']} {_fmt_time(out['seconds'])}")
        if out['written_before_start'] is None:
            print('  note: this prediction has no recorded write time, so it cannot be shown to be pre-race')
        elif not out['written_before_start']:
            print(f"  WARNING: written at {out['written_at']}, after the race start: not a pre-race record")
        if not out['setter_in_prediction']:
            print(f"  note: {out['driver']} is not a driver of this prediction; it is scored as a miss")
        for k, v in out['scenarios'].items():
            print(f"  {k:<7} P={100 * v['p']:.1f}% rank {v['rank']} log loss {v['log_loss']:.3f} Brier {v['brier']:.3f}")
        for k, v in out['time'].items():
            print(f"  time {k:<9} median {_fmt_time(v['q50'])} error {v['error']:+.3f} s, "
                  f"{'inside' if v['inside_10_90'] else 'outside'} 10-90")
        return out

    now = parse_now(args.now)
    if args.weights_from:
        weights, fetched = load_forecast(args.weights_from)
        source = dict(source=str(args.weights_from), fetched_at=fetched)
    elif args.lock:
        parser.error('--lock needs --weights-from (the race is described only by the forecast)')
    elif args.weights:
        values = [float(x) for x in args.weights.split(',')]
        if len(values) != len(SCENARIOS):
            parser.error(f'--weights needs {len(SCENARIOS)} values ({",".join(SCENARIOS)}), got {len(values)}')
        weights = dict(zip(SCENARIOS, values))
        source = dict(source='placeholder weights from --weights', fetched_at=None)
    else:
        weights = {s: 1 / 3 for s in SCENARIOS}
        source = dict(source='placeholder: equal weights, no forecast', fetched_at=None)
    challengers = None
    if args.challengers:
        import fastest_lap_challengers
        challengers = dict(fastest_lap_challengers.CHALLENGERS)
    wet_races = tuple(r.strip() for r in args.wet_races.split(',') if r.strip())
    inputs = gather(args.year, args.event, refresh=args.refresh, wet_races=wet_races, grid=args.grid,
                    now=now if args.now else None)
    if args.weights_from:
        check_forecast_race(args.weights_from, inputs['target']['RaceStartUtc'])
        inputs['hashes'][str(args.weights_from)] = sha256(args.weights_from)
    if args.lock:  # --now may be set to an earlier time; the clock itself must also be before the race
        check_lock(parse_now(None), inputs['target']['RaceStartUtc'])
    path = Path(args.out) if args.out else output_path(args.year, args.event)
    if not args.no_write:  # before the fits, which take minutes; checked again at the write
        check_overwrite(path, args.lock, inputs['target']['RaceStartUtc'], parse_now(None))
    result = predict(inputs, weights, source, now, lock=args.lock, challengers=challengers,
                     lambdas={'drying': args.lambda_drying, 'wet': args.lambda_wet}, draws=args.draws)
    print(render_summary(result))
    if not args.no_write:
        written = parse_now(None)
        if result['locked']:  # the fits take minutes: the race must not have started by the write either
            check_lock(written, inputs['target']['RaceStartUtc'])
        check_overwrite(path, result['locked'], inputs['target']['RaceStartUtc'], written)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(to_json(result, written), ensure_ascii=False, indent=1) + '\n')
        print(f'Wrote {path}')
    return result


if __name__ == '__main__':
    main()
