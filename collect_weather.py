"""Collect session weather and wet-race history for the fastest-lap prediction (data only).

Writes three JSON files under results/awards/:
- session_weather_2026.json: one row per finished 2026 session (practice, sprint qualifying,
  qualifying, sprint, race) with rain share, wet-tyre share, median track and air temperature,
  and, for sprints and races, RaceWet and Drying.
- race_fastest_lap_context_2026.json: for each finished 2026 Grand Prix, the official fastest
  lap (Jolpica) with its lap number, compound and tyre age (OpenF1 stints), and whether it came
  after the driver switched from wet tyres to slicks.
- wet_race_history.json: Grands Prix from 2023 on that were wet or drying, plus dry Interlagos
  races, each with the official fastest lap, the best lap of that weekend's dry practice and
  qualifying sessions, and their ratio.

Weather and stints come from OpenF1, official fastest laps from Jolpica. Downloads go through
collect_award_data's polite client and cache; weather is cached under cache/openf1/weather/.

Leakage guard: the target Grand Prix's race is never fetched, for any endpoint. `guard` raises
TargetSessionError when asked for it. The target is the next Grand Prix that has not finished
(`next_target`), or the one named with --target-event; a race that has finished and is no longer
the target is collected like any other.

Run: python collect_weather.py [--target-event "Las Vegas Grand Prix"]
"""
import argparse
from datetime import timedelta
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd

import collect_award_data as ad

YEAR = 2026
HISTORY_YEARS = (2023, 2024, 2025, 2026)
WEATHER_DIR = ad.CACHE_DIR / 'openf1' / 'weather'
OPENF1_DIR = ad.CACHE_DIR / 'openf1'
JOLPICA_CACHE = ad.CACHE_DIR / 'jolpica'
OUT_DIR = ad.OUT_DIR

# The target race is never loaded, whatever the endpoint. Nothing is loaded at all until
# set_target() has named it (main() names the next unfinished Grand Prix), so a caller that
# forgets cannot read the race by default.
_target = dict(event=None, location=None, keys=frozenset(), start=None, known=False)

WET_COMPOUNDS = frozenset({'INTERMEDIATE', 'WET'})
SLICKS = frozenset({'SOFT', 'MEDIUM', 'HARD', 'HYPERSOFT', 'ULTRASOFT', 'SUPERSOFT'})
WET_SHARE = 0.2      # a session is wet when more than this share of readings or stint laps is wet
MAJORITY = 0.5       # a race "started wet" when more than half the starters were on wet tyres
SESSION_NAMES = {'Practice 1': 'FP1', 'Practice 2': 'FP2', 'Practice 3': 'FP3',
                 'Sprint Qualifying': 'SQ', 'Sprint Shootout': 'SQ', 'Qualifying': 'Q', 'Sprint': 'S',
                 'Race': 'R'}
SCORED = ('Sprint', 'Race')
DRY_REFERENCE_SESSIONS = ('Practice 1', 'Practice 2', 'Practice 3', 'Sprint Qualifying', 'Sprint Shootout', 'Qualifying')
JOLPICA_MATCH = timedelta(hours=30)  # Jolpica has dated some night races a day off
INTERLAGOS = 'Interlagos'


class TargetSessionError(Exception):
    """Something asked for the target race's data."""


# ---------------------------------------------------------------------------------------------
# Leakage guard and downloads


def set_target(event, location, session_keys=(), start=None):
    """Make `event` at `location` the race the guard refuses; None for both guards nothing (the
    season is over). `session_keys` are OpenF1 keys refused whatever else the session says, and
    `start` is the race's UTC start, by which its Jolpica row is recognised."""
    _target.update(event=event, location=location, keys=frozenset(int(k) for k in session_keys),
                   start=None if start is None else _utc(start), known=True)


def target_start(event, year=YEAR):
    """Scheduled UTC start of `event`'s race, or None."""
    for _, row in ad._schedule(year).iterrows():
        if row['EventName'] == event:
            return ad._slot_start(row, 'Race')
    return None


def is_target_result(year, race_name, start):
    """True for the target race's row in a Jolpica season document (by name or start time)."""
    if not _target['known']:
        raise TargetSessionError('no target race is set: call set_target() before loading results')
    if int(year) != YEAR or _target['event'] is None:
        return False
    near = _target['start'] is not None and abs(start - _target['start']) <= JOLPICA_MATCH
    return race_name == _target['event'] or near


def target_session_keys(event, sessions, year=YEAR):
    """OpenF1 keys of `event`'s race, matched by start time: OpenF1 and the schedule do not always
    spell a venue the same way, so the guard cannot rest on the location alone. Empty when OpenF1
    does not list the race yet (then there is nothing to fetch either)."""
    rows = ad._schedule(year)
    rows = rows[rows['EventName'] == event]
    if rows.empty:
        raise ValueError(f'{event!r} is not in the {year} schedule')
    start = ad._slot_start(rows.iloc[0], 'Race')
    return frozenset(int(s['session_key']) for s in sessions
                     if s.get('session_name') == 'Race' and s.get('date_start')
                     and abs(_utc(s['date_start']) - start) <= ad.SESSION_MATCH)


def next_target(now, year=YEAR):
    """(EventName, Location) of the first Grand Prix of `year` that had not finished RACE_DELAY
    before `now`, or (None, None) after the last one."""
    rows = [(ad._slot_start(row, 'Race'), row) for _, row in ad._schedule(year).iterrows()]
    unfinished = [(start, row) for start, row in rows if start is not None and start > now - ad.RACE_DELAY]
    if not unfinished:
        return None, None
    row = min(unfinished, key=lambda pair: pair[0])[1]
    return row['EventName'], row.get('Location')


def is_target(year, name, location=None, event=None, session_key=None):
    """True for the target Grand Prix's race, by session key, location or event name. Raises
    TargetSessionError when no target has been set."""
    if not _target['known']:
        raise TargetSessionError('no target race is set: call set_target() before loading sessions')
    if session_key is not None and int(session_key) in _target['keys']:
        return True
    if int(year) != YEAR or name != 'Race':
        return False
    return ((location is not None and location == _target['location'])
            or (event is not None and event == _target['event']))


def guard(session):
    """Raise TargetSessionError when `session` (an OpenF1 session dict) is the target race: by key,
    location, or a race start within ad.SESSION_MATCH of the target's (the keys are empty when
    OpenF1 had not listed the race when the target was set)."""
    year = session.get('year') or _utc(session.get('date_start')).year
    at_target_time = (session.get('session_name') == 'Race' and _target.get('start') is not None
                      and session.get('date_start') is not None
                      and abs(_utc(session['date_start']) - _target['start']) <= ad.SESSION_MATCH)
    if at_target_time or is_target(year, session.get('session_name'), session.get('location'),
                                   session_key=session.get('session_key')):
        raise TargetSessionError(f"refusing to load the target race (OpenF1 session {session.get('session_key')})")


def fetch(endpoint, session):
    """One OpenF1 endpoint for one session; [] when OpenF1 has none (404)."""
    guard(session)
    cache_dir = WEATHER_DIR if endpoint == 'weather' else OPENF1_DIR
    return ad.fetch_openf1(endpoint, session['session_key'], cache_dir=cache_dir)


def load_session(session):
    """drivers, laps, stints and race_control, through the guard."""
    return {endpoint: fetch(endpoint, session) for endpoint in ('drivers', 'laps', 'stints', 'race_control')}


def _utc(value):
    """A UTC timestamp; a time without a zone is read as UTC, as in the other award scripts."""
    stamp = pd.Timestamp(value)
    return ad._utc(stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp)


def jolpica_fastest_laps(year, now=None):
    """Official fastest lap of each Grand Prix: RaceStartUtc, RaceName, Driver, DriverNumber,
    Seconds, LapNumber. The running season's document is refused once the target race has started,
    since it may then hold the target's own fastest lap."""
    if not _target['known']:
        raise TargetSessionError('no target race is set: call set_target() before loading results')
    now = _utc(now) if now is not None else pd.Timestamp.now(tz='UTC')
    if int(year) == YEAR and _target['start'] is not None and now >= _target['start']:
        raise TargetSessionError(f"{_target['event']} has started: the {year} fastest-lap document is not fetched")
    # A finished season does not change: it is read from the Jolpica cache predict_fastest_lap uses.
    file = JOLPICA_CACHE / f'{year}_fastest_1_results_json_limit_100.json'
    data = ad._read_cache(file) if int(year) < YEAR else None
    if data is None:
        data = ad.get_json(f'{ad.JOLPICA_API}/{year}/fastest/1/results.json?limit=100')
        if int(year) < YEAR and data['MRData']['RaceTable']['Races']:
            ad._write_cache(file, data)
    rows = []
    for race in data['MRData']['RaceTable']['Races']:
        result = race['Results'][0]
        lap = result.get('FastestLap')
        start = pd.Timestamp(f"{race['date']}T{race.get('time', '00:00:00Z')}").tz_convert('UTC')
        # The season document holds every finished race; the target's own row is dropped here.
        if not lap or is_target_result(year, race['raceName'], start):
            continue
        rows.append(dict(RaceStartUtc=start,
                         RaceName=race['raceName'], Driver=result['Driver'].get('code'),
                         DriverNumber=int(result['number']), Seconds=ad._clock_seconds(lap['Time']['time']),
                         LapNumber=int(lap['lap']) if lap.get('lap') else None))
    return rows


def match_official(official, start):
    hits = [r for r in official if abs(r['RaceStartUtc'] - start) <= JOLPICA_MATCH]
    return min(hits, key=lambda r: abs(r['RaceStartUtc'] - start)) if hits else None


# ---------------------------------------------------------------------------------------------
# Weather and tyre rules (pure)


def rain_share(weather):
    readings = [w.get('rainfall') for w in weather if w.get('rainfall') is not None]
    return round(float(np.mean([bool(r) for r in readings])), 4) if readings else None


def temp_median(weather, field):
    """Median of a temperature field; 0.0 is a sensor dropout and counts as missing."""
    values = [float(w[field]) for w in weather if w.get(field) not in (None, 0, 0.0)]
    return round(float(np.median(values)), 2) if values else None


def _stint_laps(stint):
    if stint.get('lap_start') is None or stint.get('lap_end') is None:
        return 0
    return max(int(stint['lap_end']) - int(stint['lap_start']) + 1, 0)


def wet_tyre_share(stints):
    """Share of stint laps on intermediate or wet tyres (stints with a known compound)."""
    known = [s for s in stints if s.get('compound') not in (None, 'UNKNOWN', 'TEST_UNKNOWN')]
    total = sum(_stint_laps(s) for s in known)
    if not total:
        return None
    return round(sum(_stint_laps(s) for s in known if s['compound'] in WET_COMPOUNDS) / total, 4)


def is_wet(rain, wet_tyres):
    return bool((rain or 0) > WET_SHARE or (wet_tyres or 0) > WET_SHARE)


def _driver_stints(stints):
    by_driver = {}
    for s in stints:
        if s.get('compound') in (None, 'UNKNOWN', 'TEST_UNKNOWN') or s.get('stint_number') is None:
            continue
        by_driver.setdefault(s['driver_number'], []).append(s)
    return {d: sorted(v, key=lambda s: s['stint_number']) for d, v in by_driver.items()}


def is_drying(stints):
    """The race started on wet tyres and finished on slicks: more than half the drivers' first
    stints were on intermediates or wets, and more than half their last stints on slicks."""
    drivers = _driver_stints(stints)
    if not drivers:
        return False
    first_wet = np.mean([v[0]['compound'] in WET_COMPOUNDS for v in drivers.values()])
    last_slick = np.mean([v[-1]['compound'] in SLICKS for v in drivers.values()])
    return bool(first_wet > MAJORITY and last_slick > MAJORITY)


def tyre_at(stints, driver_number, lap):
    """(compound, tyre age, after_wet_to_slick) for a driver's lap. Tyre age counts the lap
    itself, as in FastF1's TyreLife. after_wet_to_slick: on slicks after an earlier wet stint."""
    mine = _driver_stints(stints).get(int(driver_number), [])
    for i, s in enumerate(mine):
        end = s.get('lap_end') if s.get('lap_end') is not None else float('inf')
        if lap is not None and s.get('lap_start') is not None and s['lap_start'] <= lap <= end:
            age = None
            if s.get('tyre_age_at_start') is not None:
                age = int(s['tyre_age_at_start'] + lap - s['lap_start'] + 1)
            switched = s['compound'] in SLICKS and any(p['compound'] in WET_COMPOUNDS for p in mine[:i])
            return s['compound'], age, bool(switched)
    return None, None, False


def weather_summary(weather, stints, scored):
    rain, wet_tyres = rain_share(weather), wet_tyre_share(stints)
    row = dict(Readings=len(weather), RainShare=rain, WetTyreShare=wet_tyres,
               TrackTempMedian=temp_median(weather, 'track_temperature'),
               AirTempMedian=temp_median(weather, 'air_temperature'), Wet=is_wet(rain, wet_tyres))
    row['RaceWet'] = row['Wet'] if scored else None
    row['Drying'] = is_drying(stints) if scored else None
    return row


# ---------------------------------------------------------------------------------------------
# 2026 sessions


def finished_2026_sessions(now, year=YEAR):
    """Every scheduled session of `year` that started SESSION_DELAY before `now`, with the
    weekend's Grand Prix start; the target race is left out and reported."""
    rows, skipped = [], []
    for _, row in ad._schedule(year).iterrows():
        race_start = ad._slot_start(row, 'Race')
        for i in range(1, 6):
            name, start = row.get(f'Session{i}'), row.get(f'Session{i}DateUtc')
            if name not in SESSION_NAMES or pd.isna(start):
                continue
            start = pd.to_datetime(start, utc=True)
            if is_target(year, name, row.get('Location'), row.get('EventName')):
                skipped.append(f"{row['EventName']} {name}: target race, never loaded")
                continue
            # A race or sprint is complete in OpenF1 only RACE_DELAY after its start, and what is
            # fetched goes into the cache collect_award_data reads.
            if start > now - (ad.RACE_DELAY if name in SCORED else ad.SESSION_DELAY):
                continue
            rows.append(dict(EventName=row['EventName'], Location=row.get('Location'), SessionName=name,
                             Session=SESSION_NAMES[name], SessionStartUtc=start, RaceStartUtc=race_start))
    return sorted(rows, key=lambda r: r['SessionStartUtc']), skipped


def session_weather(now, sessions, year=YEAR):
    """Rows for session_weather_2026.json, the OpenF1 session of each row, and skip reasons."""
    planned, skipped = finished_2026_sessions(now, year)
    rows, matched = [], []
    for p in planned:
        label = f"{p['EventName']} {p['Session']}"
        try:
            session = ad.match_session(sessions, p['SessionName'], p['SessionStartUtc'])
        except ValueError as error:
            skipped.append(f'{label}: {error}')
            continue
        weather = fetch('weather', session)
        if not weather:
            skipped.append(f'{label}: OpenF1 has no weather (404)')
            continue
        stints = fetch('stints', session)
        row = dict(EventName=p['EventName'], Session=p['Session'], SessionKey=session['session_key'],
                   SessionStartUtc=p['SessionStartUtc'], RaceStartUtc=p['RaceStartUtc'])
        row.update(weather_summary(weather, stints, p['SessionName'] in SCORED))
        rows.append(row)
        matched.append(session)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values('SessionStartUtc', kind='stable').reset_index(drop=True)
    return frame, matched, skipped


def race_context(weather_rows, sessions, official):
    """Fastest-lap context for each finished 2026 Grand Prix in `weather_rows`."""
    rows, skipped = [], []
    races = weather_rows[weather_rows['Session'] == 'R'] if not weather_rows.empty else weather_rows
    by_key = {s['session_key']: s for s in sessions}
    for _, race in races.iterrows():
        session = by_key[race['SessionKey']]
        fl = match_official(official, race['RaceStartUtc'])
        if fl is None:
            skipped.append(f"{race['EventName']} R: no official fastest lap on Jolpica")
            continue
        stints = fetch('stints', session)
        compound, age, switched = tyre_at(stints, fl['DriverNumber'], fl['LapNumber'])
        rows.append(dict(EventName=race['EventName'], RaceStartUtc=race['RaceStartUtc'], Driver=fl['Driver'],
                         DriverNumber=str(fl['DriverNumber']), FastestLapSeconds=round(fl['Seconds'], 3),
                         LapNumber=fl['LapNumber'], RaceLaps=_race_laps(stints), Compound=compound, TyreAge=age,
                         AfterWetToSlick=switched, RaceWet=bool(race['RaceWet']), Drying=bool(race['Drying'])))
    return pd.DataFrame(rows), skipped


def _race_laps(stints):
    ends = [s['lap_end'] for s in stints if s.get('lap_end') is not None]
    return int(max(ends)) if ends else None


# ---------------------------------------------------------------------------------------------
# Wet-race history


def best_dry_lap(session):
    """Best trusted, undeleted lap of a session (collect_award_data.build_laps), or None."""
    data = load_session(session)
    if not data['race_control']:
        raise ValueError('no race-control messages, so deleted laps are unknown')
    laps, _ = ad.build_laps(data, session, race=False)
    valid = ad._timed(laps)
    if valid.empty:
        return None
    return round(valid['LapTime'].min().total_seconds(), 3)


def dry_reference(race, sessions):
    """Best lap of the race weekend's dry practice and qualifying sessions, and notes."""
    start = _utc(race['date_start'])
    weekend = [s for s in sessions if s.get('meeting_key') == race.get('meeting_key')
               and s.get('session_name') in DRY_REFERENCE_SESSIONS and not s.get('is_cancelled')
               and _utc(s.get('date_start')) < start]
    best, notes, used = None, [], []
    for s in sorted(weekend, key=lambda s: s['date_start']):
        code = SESSION_NAMES[s['session_name']]
        weather, stints = fetch('weather', s), fetch('stints', s)
        if not weather and not stints:
            notes.append(f'{code} skipped: no weather readings or stints, so it is not known to be dry')
            continue
        summary = weather_summary(weather, stints, scored=False)
        if summary['Wet']:
            notes.append(f'{code} wet')
            continue
        try:
            lap = best_dry_lap(s)
        except ValueError as error:
            notes.append(f'{code} skipped: {error}')
            continue
        if lap is None:
            continue
        used.append(code)
        if best is None or lap < best[0]:
            best = (lap, code)
    return best, used, notes


def wet_race_history(now, years=HISTORY_YEARS, sessions_by_year=None):
    """Rows for wet_race_history.json and skip reasons."""
    rows, skipped = [], []
    for year in years:
        if int(year) == YEAR and _target['start'] is not None and now >= _target['start']:
            skipped.append(f"{year}: {_target['event']} has started, so the {year} fastest-lap document "
                           'is not fetched and this season is left out until the race has settled')
            continue
        sessions = (sessions_by_year or {}).get(year) or ad.openf1_sessions(year)
        official = jolpica_fastest_laps(year, now)
        races = [s for s in sessions if s.get('session_name') == 'Race' and not s.get('is_cancelled')
                 and _utc(s.get('date_start')) + ad.RACE_DELAY <= now]
        for race in sorted(races, key=lambda s: s['date_start']):
            label = f"{year} {race.get('location')}"
            if is_target(year, 'Race', race.get('location'), session_key=race['session_key']):
                skipped.append(f'{label}: target race, never loaded')
                continue
            weather = fetch('weather', race)
            if not weather:
                skipped.append(f'{label}: OpenF1 has no weather (404), cancelled or missing')
                continue
            stints = fetch('stints', race)
            summary = weather_summary(weather, stints, scored=True)
            dry_interlagos = race.get('circuit_short_name') == INTERLAGOS
            if summary['Drying']:
                category = 'drying'
            elif summary['RaceWet']:
                category = 'wet'
            elif dry_interlagos:
                category = 'dry'
            else:
                continue
            start = _utc(race['date_start'])
            fl = match_official(official, start)
            if fl is None:
                skipped.append(f'{label}: no official fastest lap on Jolpica')
                continue
            compound, age, switched = tyre_at(stints, fl['DriverNumber'], fl['LapNumber'])
            ref, used, notes = dry_reference(race, sessions)
            rows.append(dict(Year=year, EventName=fl['RaceName'], Circuit=race.get('circuit_short_name'),
                             SessionKey=race['session_key'], RaceStartUtc=start, Category=category,
                             RainShare=summary['RainShare'], WetTyreShare=summary['WetTyreShare'],
                             TrackTempMedian=summary['TrackTempMedian'], AirTempMedian=summary['AirTempMedian'],
                             Driver=fl['Driver'], FastestLapSeconds=round(fl['Seconds'], 3),
                             LapNumber=fl['LapNumber'], RaceLaps=_race_laps(stints), Compound=compound,
                             TyreAge=age, AfterWetToSlick=switched,
                             DryRefSeconds=ref[0] if ref else None, DryRefSession=ref[1] if ref else None,
                             DryRefSessionsUsed=','.join(used) or None,
                             Ratio=round(fl['Seconds'] / ref[0], 5) if ref else None,
                             Notes='; '.join(notes) or None))
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values('RaceStartUtc', kind='stable').reset_index(drop=True)
    return frame, skipped


# ---------------------------------------------------------------------------------------------
# Output


def wet_sessions_text(weather):
    """The wet sessions as a table, for the closing summary."""
    if weather.empty or not weather['Wet'].any():
        return 'no wet sessions'
    return weather[weather['Wet']][['EventName', 'Session', 'RainShare', 'WetTyreShare', 'Drying']].to_string()


def write(name, meta, frame, out_dir=OUT_DIR):
    path = Path(out_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ad.dump_rows(meta, frame))
    return path


def main(argv=None, now=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--skip-history', action='store_true', help='only the 2026 files')
    parser.add_argument('--target-event', help='Grand Prix whose race is never loaded '
                        '(default: the next one that has not finished)')
    args = parser.parse_args(argv)
    now = _utc(now) if now is not None else pd.Timestamp.now(tz='UTC')
    fastf1.Cache.enable_cache(str(ad.CACHE_DIR))  # the schedule that names the guarded target
    event, location = next_target(now)
    if args.target_event:
        named = ad._schedule(YEAR)
        named = named[named['EventName'] == args.target_event]
        if named.empty:
            parser.error(f'{args.target_event!r} is not in the {YEAR} schedule')
        event, location = args.target_event, named.iloc[0].get('Location')
    sessions = ad.openf1_sessions(YEAR)
    set_target(event, location, target_session_keys(event, sessions) if event else (),
               start=target_start(event) if event else None)
    print(f'target race (never loaded): {event or "none, the season is over"}')
    generated = ad._json_value(now.floor('s'))
    rule = f'Wet: RainShare > {WET_SHARE} or WetTyreShare > {WET_SHARE}; 0.0 temperatures are missing'

    weather, matched, skipped = session_weather(now, sessions)
    paths = [write(f'session_weather_{YEAR}.json',
                   dict(year=YEAR, generated_utc=generated, source=f'{ad.OPENF1_API} weather and stints',
                        rule=rule, skipped=skipped), weather)]
    started = _target['start'] is not None and now >= _target['start']
    settled = None if _target['start'] is None else _target['start'] + ad.RACE_DELAY
    if started:
        # The target stays the target until RACE_DELAY after its start, and the season document may
        # then hold its result: the context file is kept as it is until the race has settled.
        context_skipped = [f'{event} has started: race_fastest_lap_context_{YEAR}.json is not refreshed '
                           f"before {(_target['start'] + ad.RACE_DELAY):%Y-%m-%d %H:%M} UTC"]
    else:
        context, context_skipped = race_context(weather, matched, jolpica_fastest_laps(YEAR, now))
        paths.append(write(f'race_fastest_lap_context_{YEAR}.json',
                           dict(year=YEAR, generated_utc=generated,
                                source=f'{ad.JOLPICA_API} official fastest laps, {ad.OPENF1_API} stints',
                                skipped=context_skipped), context))
    history_skipped = []
    if not args.skip_history and started:
        # wet_race_history() leaves out the running season then; writing that would drop every 2026
        # row, which predict_fastest_lap would read as "no 2026 wet races". The file is kept.
        history_skipped = [f'{event} has started: wet_race_history.json is not refreshed before '
                           f'{settled:%Y-%m-%d %H:%M} UTC']
    elif not args.skip_history:
        history, history_skipped = wet_race_history(now, sessions_by_year={YEAR: sessions})
        paths.append(write('wet_race_history.json',
                           dict(years=list(HISTORY_YEARS), generated_utc=generated,
                                source=f'{ad.OPENF1_API} weather, stints and laps; {ad.JOLPICA_API} fastest laps',
                                rule=rule + '; Drying: most first stints wet and most last stints slick; '
                                'DryRef: best trusted undeleted lap of the dry FP/SQ/Q sessions before the race',
                                skipped=history_skipped), history))
        print(history[['Year', 'EventName', 'Category', 'FastestLapSeconds', 'DryRefSeconds', 'Ratio',
                       'LapNumber', 'Compound']].to_string() if not history.empty else 'no wet races')
    for line in skipped + context_skipped + history_skipped:
        print('skipped:', line)
    print(wet_sessions_text(weather))
    for path in paths:
        print('wrote', path)


if __name__ == '__main__':
    main()
