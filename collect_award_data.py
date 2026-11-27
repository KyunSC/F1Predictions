"""Collect fastest-lap and fastest-pit-stop data for the DHL award predictions (data only).

Writes three JSON files under results/awards/:
- fastest_laps_<year>.json: each driver's best valid race lap, from OpenF1 race laps, with laps
  deleted by race control dropped. The fastest lap of each race is checked against the official
  one from Jolpica (the Ergast successor).
- dhl_pit_stops_<year>.json: DHL's official top pit stops per race, from DHL's undocumented
  award feed (inmotion.dhl).
- weekend_sessions_<year>.json: one row per driver per practice, sprint qualifying and qualifying
  session, from OpenF1, with best-lap pace and, for practice, a long-run summary.

results/awards/dhl_pit_winners_<year>.json is kept by hand from formula1.com and only read here,
to check the DHL feed.

The calendar comes from FastF1's event schedule. Lap data comes from OpenF1 rather than FastF1
because F1's static timing server, which FastF1 downloads from, refused requests (HTTP 401) when
this script was written.

Leakage rule for the modelling step: race-level rows (fastest laps, DHL stops) are usable when
their RaceStartUtc is before the target's RaceStartUtc; weekend-session rows are usable when their
SessionStartUtc is before the target's RaceStartUtc.

Run: python collect_award_data.py [--year 2026] [--refresh]
--refresh re-downloads the cached OpenF1 and DHL data; FastF1's schedule cache is never renewed.
"""
import argparse
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / 'cache'
OUT_DIR = ROOT / 'results' / 'awards'

RACE_DELAY = timedelta(hours=48)     # results are final by then
SESSION_DELAY = timedelta(hours=3)   # practice and qualifying data is available by then

OPENF1_API = 'https://api.openf1.org/v1'
JOLPICA_API = 'https://api.jolpi.ca/ergast/f1'
USER_AGENT = 'F1Predictions award data collector'
REQUEST_GAP = 1.0  # seconds between requests; OpenF1 and Jolpica publish no limit, so stay polite
RETRIES = 4        # for HTTP 429 and 5xx and network failures, with growing waits
MAX_RETRY_WAIT = 300  # seconds; a longer Retry-After is cut to this
# FastF1 and OpenF1 session starts must agree this closely to count as the same session.
SESSION_MATCH = timedelta(hours=2)
# OpenF1 has filed messages from an earlier session of the weekend under the race, so only
# messages from an hour before the session to three hours after its scheduled end are used.
MESSAGES_BEFORE, MESSAGES_AFTER = timedelta(hours=1), timedelta(hours=3)
# A "TIME m:ss.sss DELETED" message names a lap that ended before it was sent; allow for
# small clock differences between the two feeds.
MESSAGE_SLACK = timedelta(seconds=30)

DHL_API = 'https://inmotion.dhl/api/f1-award-element-data'
DHL_ELEMENTS = {2026: {'events': 7375, 'pit': 7373}}
# FastF1 EventName -> DHL event id, filled in once from the events element and checked by hand.
# Never match on DHL dates or abbreviations: DHL dates Monza 09-04 and in 2025 "ITA" covered
# both Imola and Monza.
DHL_EVENT_IDS = {2026: {
    'Australian Grand Prix': 1167,
    'Chinese Grand Prix': 1168,
    'Japanese Grand Prix': 1169,
    'Miami Grand Prix': 1172,
    'Canadian Grand Prix': 1173,
    'Monaco Grand Prix': 1174,
    'Barcelona Grand Prix': 1175,
    'Austrian Grand Prix': 1176,
    'British Grand Prix': 1177,
    'Belgian Grand Prix': 1178,
    'Hungarian Grand Prix': 1179,
    'Dutch Grand Prix': 1180,
    'Italian Grand Prix': 1181,
    'Spanish Grand Prix': 1182,
    'Azerbaijan Grand Prix': 1183,
    'Bahrain Grand Prix': 1242,  # held at Sepang
    'Singapore Grand Prix': 1184,
    'United States Grand Prix': 1185,
    'Mexico City Grand Prix': 1186,
    'São Paulo Grand Prix': 1187,
    'Las Vegas Grand Prix': 1188,
    'Qatar Grand Prix': 1189,
    'Abu Dhabi Grand Prix': 1190,
}}
# DHL team name -> FastF1 team name. Applied to each stop, never per driver, because drivers
# move teams mid-season.
DHL_TEAM_NAMES = {'Red Bull': 'Red Bull Racing', 'Haas': 'Haas F1 Team'}
TEAMS = {2026: {'Alpine', 'Aston Martin', 'Audi', 'Cadillac', 'Ferrari', 'Haas F1 Team', 'McLaren',
                'Mercedes', 'Racing Bulls', 'Red Bull Racing', 'Williams'}}
# The only sessions the weekend part may load: never the race or the sprint. The names are the
# same in FastF1's schedule and in OpenF1.
WEEKEND_SESSIONS = {'FP1': 'Practice 1', 'FP2': 'Practice 2', 'FP3': 'Practice 3',
                    'SQ': 'Sprint Qualifying', 'Q': 'Qualifying'}
SESSION_CODES = {name: code for code, name in WEEKEND_SESSIONS.items()}
RACE_SESSION = 'Race'
PRACTICE = ('FP1', 'FP2', 'FP3')
LONG_RUN_MIN_LAPS = 5
LONG_RUN_PACE_LIMIT = 1.15  # laps slower than this times the driver's best lap are cool-down laps
LONG_RUN_CUTOFF = 1.07      # then laps slower than this times the stint's median are traffic laps
# OpenF1's sector times add up to the lap time within 0.01 s except on corrupt laps, which can
# be minutes out (Miami 2026 FP1 has a 60.351 s lap whose sectors add up to 202.6 s).
SECTOR_SUM_TOLERANCE = 0.05
# Data problems skip one session and are reported. DownloadError and MissingMessagesError are
# not caught, so they stop the run before anything is written.
DATA_ERRORS = (ValueError,)

DELETED = re.compile(r'\bDELETED\b')
REINSTATED = re.compile(r'\bREINSTATED\b')
# "CAR 10 (GAS) TIME 1:20.820 DELETED - TRACK LIMITS AT TURN 12 LAP 3 11:36:50"
# "CAR 10 (GAS) LAP DELETED - TRACK LIMITS AT TURN 12 LAP 2 11:35:28"
# "CAR 16 (LEC) LAP DELETED - DOUBLE YELLOW AT TURN 9"
# "CAR LEC TIME 1:36.518 DELETED - TRACK LIMITS AT TURN 14 (NEXT LAP) (Q1)"
# "CAR 44 (HAM) TIME 1:12.028 WILL BE REINSTATED", "CAR 43 (COL) LAP 13 WILL BE REINSTATED"
# Groups: car number, or driver code; minutes, seconds; lap number; DELETED or REINSTATED.
DELETION = re.compile(r'CAR (?:(\d{1,2}) \(\w+\)|([A-Z]{3})) (?:TIME (?:(\d{1,2}):(\d\d\.\d{3}) )?)?'
                      r'(?:LAP (?:(\d{1,3}) )?)?(?:WILL BE )?(DELETED|REINSTATED)\b')
CAR = re.compile(r'\bCAR (\d{1,2})\b')
# The lap number race control quotes, just before its local clock time.
MESSAGE_LAP = re.compile(r'\bLAP (\d{1,3}) \d{1,2}:\d\d:\d\d\b')
# Track limits at the last corner cost the next lap, and here that lap is a pit lap.
NEXT_LAP_PIT = re.compile(r'\(NEXT LAP PIT\)')


class DownloadError(Exception):
    """A source could not be reached or kept refusing. Not a data error: the run stops."""


class MissingMessagesError(Exception):
    """A race without race-control messages, so deleted laps are unknown. The run stops."""


class NothingLoadedError(Exception):
    """Every race or every weekend session failed, which points at a download problem rather
    than bad data. The run stops instead of writing empty files."""


# ---------------------------------------------------------------------------------------------
# Schedule


def _schedule(year):
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    return schedule[schedule['EventFormat'] != 'testing']


def _slot_start(row, name):
    """UTC start of the session called `name` in this event, or None."""
    for i in range(1, 6):
        if row.get(f'Session{i}') == name:
            start = row.get(f'Session{i}DateUtc')
            return None if pd.isna(start) else pd.to_datetime(start, utc=True)
    return None


def completed_races(year, now):
    """Grands Prix (not sprints) that started at least RACE_DELAY before `now`."""
    rows = []
    for _, row in _schedule(year).iterrows():
        start = _slot_start(row, RACE_SESSION)
        if start is not None and start <= now - RACE_DELAY:
            rows.append(dict(EventName=row['EventName'], RaceStartUtc=start))
    return pd.DataFrame(rows, columns=['EventName', 'RaceStartUtc'])


def finished_sessions(year, now):
    """Practice, sprint qualifying and qualifying sessions that started at least SESSION_DELAY
    before `now`, with their weekend's Grand Prix start."""
    rows = []
    for _, row in _schedule(year).iterrows():
        race_start = _slot_start(row, RACE_SESSION)
        if race_start is None:
            continue
        for i in range(1, 6):
            code = SESSION_CODES.get(row.get(f'Session{i}'))
            start = row.get(f'Session{i}DateUtc')
            if code is None or pd.isna(start):
                continue
            start = pd.to_datetime(start, utc=True)
            if start <= now - SESSION_DELAY:
                rows.append(dict(EventName=row['EventName'], RaceStartUtc=race_start, Session=code,
                                 SessionStartUtc=start))
    return pd.DataFrame(rows, columns=['EventName', 'RaceStartUtc', 'Session', 'SessionStartUtc'])


# ---------------------------------------------------------------------------------------------
# Downloads

_last_request = [float('-inf')]


def get_json(url, missing=None):
    """GET a JSON document, at most one request per REQUEST_GAP seconds.

    HTTP 429 and 5xx, timeouts and dropped connections are retried with growing waits. A 404
    returns `missing` when it is given (OpenF1 answers 404 for "no results"). Anything else,
    including an answer that is not UTF-8 JSON, raises DownloadError.
    """
    for attempt in range(RETRIES + 1):
        wait = _last_request[0] + REQUEST_GAP - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request[0] = time.monotonic()
        request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, 'Accept': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404 and missing is not None:
                return missing
            if (error.code == 429 or error.code >= 500) and attempt < RETRIES:
                retry_after = error.headers.get('Retry-After') if error.headers else None
                time.sleep(min(float(retry_after), MAX_RETRY_WAIT) if retry_after and retry_after.isdigit()
                           else 5 * 2 ** attempt)
                continue
            raise DownloadError(f'{url}: HTTP {error.code}') from error
        except (OSError, http.client.HTTPException) as error:  # URLError, timeouts, cut-short reads
            if attempt < RETRIES:
                time.sleep(5 * 2 ** attempt)
                continue
            raise DownloadError(f'{url}: {error!r}') from error
        try:
            return json.loads(body.decode('utf-8'))
        except ValueError as error:  # UnicodeDecodeError, JSONDecodeError
            raise DownloadError(f'{url}: not UTF-8 JSON: {error}') from error


def _read_cache(path):
    """A cached JSON file, or None when there is none. A file that does not parse (a write cut
    short before atomic writes) is removed so that it is downloaded again."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except ValueError:
        path.unlink(missing_ok=True)
        return None


def _write_cache(path, value):
    """Write to a temporary file and rename it, so an interrupted run leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.partial')
    partial.write_text(json.dumps(value, ensure_ascii=False))
    os.replace(partial, path)


def fetch_openf1(endpoint, session_key, cache_dir=CACHE_DIR / 'openf1', refresh=False):
    """One OpenF1 endpoint for one session, as a list, cached on disk when not empty."""
    path = Path(cache_dir) / f'{endpoint}-{session_key}.json'
    cached = None if refresh else _read_cache(path)
    if cached is not None:
        return cached
    rows = get_json(f'{OPENF1_API}/{endpoint}?session_key={session_key}', missing=[])
    if not isinstance(rows, list):
        raise DownloadError(f'OpenF1 {endpoint} for session {session_key}: expected a list, got {rows!r:.200}')
    if rows:
        _write_cache(path, rows)
    return rows


def fetch_car_data(session_key, number, start, end, cache_dir=CACHE_DIR / 'openf1', refresh=False):
    """OpenF1 car_data (speed, throttle, brake and more, a few samples a second) of one car in a
    time window, cached on disk when not empty."""
    stamp = f'{start:%Y%m%dT%H%M%S}'
    path = Path(cache_dir) / f'car_data-{session_key}-{number}-{stamp}.json'
    cached = None if refresh else _read_cache(path)
    if cached is not None:
        return cached
    rows = get_json(f'{OPENF1_API}/car_data?session_key={session_key}&driver_number={number}'
                    f'&date%3E={start:%Y-%m-%dT%H:%M:%S}&date%3C={end:%Y-%m-%dT%H:%M:%S}', missing=[])
    if not isinstance(rows, list):
        raise DownloadError(f'OpenF1 car_data for session {session_key}: expected a list, got {rows!r:.200}')
    if rows:
        _write_cache(path, rows)
    return rows


def openf1_sessions(year):
    """OpenF1's session list for the year. Not cached: sessions are added as the season runs."""
    sessions = get_json(f'{OPENF1_API}/sessions?year={year}', missing=[])
    if not isinstance(sessions, list):
        raise DownloadError(f'OpenF1 sessions for {year}: expected a list, got {sessions!r:.200}')
    return sessions


def match_session(sessions, name, start):
    """The one OpenF1 session called `name` that starts within SESSION_MATCH of `start`."""
    hits = [s for s in sessions if s.get('session_name') == name and not s.get('is_cancelled')
            and abs(_utc(s.get('date_start')) - start) <= SESSION_MATCH]
    if len(hits) != 1:
        raise ValueError(f'{len(hits)} OpenF1 sessions called {name!r} start near {start:%Y-%m-%d %H:%M} UTC')
    return hits[0]


def load_openf1(session, cache_dir=CACHE_DIR / 'openf1', refresh=False):
    key = session['session_key']
    return {endpoint: fetch_openf1(endpoint, key, cache_dir, refresh)
            for endpoint in ('drivers', 'laps', 'stints', 'race_control')}


# ---------------------------------------------------------------------------------------------
# Laps from OpenF1


def _utc(value):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return pd.NaT
    return pd.Timestamp(value).tz_convert('UTC')


def session_messages(messages, session):
    """Race-control messages dated within the session's window, oldest first."""
    start = _utc(session['date_start']) - MESSAGES_BEFORE
    end = _utc(session.get('date_end') or session['date_start']) + MESSAGES_AFTER
    dated = [dict(m, date=_utc(m.get('date'))) for m in messages if m.get('date')]
    return sorted((m for m in dated if start <= m['date'] <= end), key=lambda m: m['date'])


def neutral_windows(messages):
    """(start, end) spans under a safety car, virtual safety car or red flag. `end` is None when
    the session ended under it. A red flag ends at the next SESSION STARTED, a safety car at
    SAFETY CAR IN THIS LAP or TRACK CLEAR, a virtual safety car at VSC ENDING or TRACK CLEAR."""
    windows, open_ = [], {}

    def close(kind, at):
        if kind in open_:
            windows.append((open_.pop(kind), at))

    for m in messages:
        text, at = (m.get('message') or '').upper(), m['date']
        if m.get('flag') == 'RED' or text.startswith('RED FLAG') or text == 'SESSION ABORTED':
            close('SC', at)
            close('VSC', at)
            open_.setdefault('RED', at)
        elif text.startswith('SAFETY CAR DEPLOYED'):
            open_.setdefault('SC', at)
        elif text.startswith(('VSC DEPLOYED', 'VIRTUAL SAFETY CAR DEPLOYED')):
            open_.setdefault('VSC', at)
        elif text.startswith(('VSC ENDING', 'VIRTUAL SAFETY CAR ENDING')):
            close('VSC', at)
        elif text.startswith('SAFETY CAR IN THIS LAP'):
            close('SC', at)
        elif text == 'TRACK CLEAR' or (m.get('flag') == 'CLEAR' and m.get('scope') == 'Track'):
            close('SC', at)
            close('VSC', at)
        elif text == 'SESSION STARTED':
            close('RED', at)
    windows += [(start, None) for start in open_.values()]
    return sorted(windows, key=lambda w: w[0])


def finished_windows(messages):
    """(start, end) spans from a chequered flag to the next SESSION STARTED (None when the
    session never restarts). Qualifying has one per part."""
    windows, start = [], None
    for m in messages:
        text = (m.get('message') or '').upper()
        if start is None and (m.get('flag') == 'CHEQUERED' or text == 'CHEQUERED FLAG'):
            start = m['date']
        elif start is not None and text == 'SESSION STARTED':
            windows.append((start, m['date']))
            start = None
    return windows + ([(start, None)] if start is not None else [])


def apply_deletions(laps, messages, lap_offset):
    """Set laps['Deleted'] from race-control messages and return the ones that matched no lap.

    A "TIME m:ss.sss DELETED" message is matched on driver and lap time, taking the latest such
    lap that ended before the message. A "LAP DELETED" message has no time, so it is matched on
    the lap number race control quotes: OpenF1's lap number is that minus `lap_offset` (0 in a
    race, 1 in practice and qualifying, checked against the TIME form). With neither, it takes
    the lap the driver was on when the message came (race control quotes a TIME whenever the
    lap has one; Austria 2026 Q's post-flag "LAP DELETED - DOUBLE YELLOW" messages delete the
    cool-down laps, not the final Q3 laps, which stand in the official results). A
    "(NEXT LAP PIT)" deletion falls on a pit lap with no usable time and is left alone. "WILL BE REINSTATED"
    (the only reinstatement wording race control uses) undoes a deletion the same way.

    A lap ends at LapStart + LapTime or at the driver's next LapStart, whichever is earlier:
    OpenF1 starts a pit-out lap's clock in the garage, so its own sum runs late.
    """
    laps['Deleted'] = False
    next_start = laps.groupby('DriverNumber')['LapStart'].shift(-1)
    ended = laps['Time'].mask(next_start < laps['Time'], next_start)
    unmatched = []
    for m in messages:
        text = m.get('message') or ''
        if not (DELETED.search(text) or REINSTATED.search(text)):
            continue
        match, clock, hit = DELETION.search(text), MESSAGE_LAP.search(text), []
        quoted = match[5] if match and match[5] else clock[1] if clock else None
        if match:
            mine = laps[laps['DriverNumber'] == match[1]] if match[1] else laps[laps['Driver'] == match[2]]
            before = ~(ended[mine.index] > m['date'] + MESSAGE_SLACK)
            if match[3]:
                seconds = int(match[3]) * 60 + float(match[4])
                same_time = (mine['LapTime'].dt.total_seconds() - seconds).abs() < 0.0005
                hit = mine.index[same_time & before][-1:]
            elif NEXT_LAP_PIT.search(text):
                continue
            elif quoted:
                hit = mine.index[mine['LapNumber'] == int(quoted) - lap_offset]
            else:
                hit = mine.index[~(mine['LapStart'] > m['date'])][-1:]
        if len(hit) == 1:
            laps.loc[hit, 'Deleted'] = match[6] == 'DELETED'
            continue
        car = CAR.search(text)
        unmatched.append(dict(DriverNumber=car[1] if car else match[2] if match else None,
                              LapNumber=int(quoted) if quoted else None, Message=text))
    return unmatched


def build_laps(data, session, race):
    """A FastF1-like laps frame from one OpenF1 session, and the deletion messages that matched
    no lap.

    Columns: Driver, DriverNumber, Team, LapNumber, LapStart, LapTime, Time (lap end), Stint,
    Compound, TyreLife, Deleted, Trusted, IsAccurate.

    Trusted marks a lap time that can stand as a best lap: timed in all three sectors, the
    sectors adding up to the lap time, and not a pit out-lap. IsAccurate, for long runs, also
    drops pit in-laps, the race's first lap, laps that overlap a safety car, virtual safety car
    or red flag, each driver's next lap after one, and laps that start after a chequered flag.

    Raises ValueError when OpenF1 has no laps, or a car with laps is missing from its driver
    list: deletion messages can name a driver by code, so they would match nothing.
    """
    drivers = {d['driver_number']: d for d in data['drivers']}
    unlisted = sorted({lap['driver_number'] for lap in data['laps']} - set(drivers))
    if unlisted:
        raise ValueError(f'OpenF1 lists no driver for car {", ".join(map(str, unlisted))}')
    rows = []
    for lap in data['laps']:
        number, duration = lap['driver_number'], lap.get('lap_duration')
        driver = drivers[number]
        sectors = [lap.get(f'duration_sector_{i}') for i in (1, 2, 3)]
        rows.append(dict(Driver=driver.get('name_acronym') or str(number), DriverNumber=str(number),
                         Team=driver.get('team_name'), LapNumber=int(lap['lap_number']),
                         LapStart=_utc(lap.get('date_start')),
                         LapSeconds=np.nan if duration is None else float(duration),
                         SectorSum=np.nan if None in sectors else float(sum(sectors)),
                         PitOut=bool(lap.get('is_pit_out_lap'))))
    if not rows:
        raise ValueError('OpenF1 has no laps')
    laps = pd.DataFrame(rows).sort_values(['DriverNumber', 'LapNumber'], kind='stable').reset_index(drop=True)
    laps['LapStart'] = pd.to_datetime(laps['LapStart'], utc=True)
    laps['Trusted'] = ((laps['SectorSum'] - laps['LapSeconds']).abs() <= SECTOR_SUM_TOLERANCE) & ~laps['PitOut']
    laps['LapTime'] = pd.to_timedelta(laps.pop('LapSeconds'), unit='s')
    laps['Time'] = laps['LapStart'] + laps['LapTime']

    laps['Stint'], laps['TyreLife'] = np.nan, np.nan
    laps['Compound'] = pd.Series(None, index=laps.index, dtype=object)
    for stint in data['stints']:
        if stint.get('lap_start') is None:
            continue
        last = stint['lap_end'] if stint.get('lap_end') is not None else np.inf
        on = (laps['DriverNumber'] == str(stint['driver_number'])) & laps['LapNumber'].between(stint['lap_start'], last)
        laps.loc[on, 'Stint'] = stint['stint_number']
        compound = stint.get('compound')
        laps.loc[on, 'Compound'] = None if compound in (None, 'UNKNOWN') else compound
        if stint.get('tyre_age_at_start') is not None:
            laps.loc[on, 'TyreLife'] = stint['tyre_age_at_start'] + laps.loc[on, 'LapNumber'] - stint['lap_start'] + 1

    messages = session_messages(data['race_control'], session)
    by_driver = laps['DriverNumber']
    # An untimed lap has no Time, so it runs until the driver's next lap starts (or is a point).
    lap_end = laps['Time'].fillna(laps.groupby(by_driver)['LapStart'].shift(-1)).fillna(laps['LapStart'])
    neutral = pd.Series(False, index=laps.index)
    for start, end in neutral_windows(messages):
        overlaps = lap_end > start
        if end is not None:
            overlaps &= laps['LapStart'] < end
        neutral |= overlaps
    finished = pd.Series(False, index=laps.index)
    for start, end in finished_windows(messages):
        after = laps['LapStart'] >= start
        if end is not None:
            after &= laps['LapStart'] < end
        finished |= after
    after_neutral = neutral.groupby(by_driver).shift(1, fill_value=False).astype(bool)
    pit_in = laps['PitOut'].groupby(by_driver).shift(-1, fill_value=False).astype(bool)
    laps['IsAccurate'] = (laps['Trusted'] & laps['LapStart'].notna() & ~pit_in & ~neutral & ~after_neutral
                          & ~finished & ~(race & (laps['LapNumber'] == 1)))
    unmatched = apply_deletions(laps, messages, lap_offset=0 if race else 1)
    return laps.drop(columns=['SectorSum', 'PitOut']), unmatched


def _timed(laps):
    """Laps that can be a driver's best lap: trusted and not deleted."""
    return laps[~laps['Deleted'] & laps['Trusted']]


def _seconds(value):
    return None if pd.isna(value) else round(value.total_seconds(), 3)


def _number(value):
    return None if pd.isna(value) else int(value)


def _text(value):
    return None if pd.isna(value) else str(value)


def fastest_laps(year, event, sessions, cache_dir=CACHE_DIR / 'openf1', refresh=False):
    """Each driver's best valid race lap, and the race's unmatched deletion messages.

    `event` has EventName and RaceStartUtc; `sessions` is OpenF1's session list. Only trusted,
    undeleted laps count (see build_laps); disqualified drivers' laps are kept. IsFastest marks
    the minimum LapTime, ties going to the lap that ended first. LapsCompleted is the driver's
    last timed lap: OpenF1 adds an untimed lap for the one a car stops on.
    """
    name = event['EventName']
    session = match_session(sessions, RACE_SESSION, event['RaceStartUtc'])
    data = load_openf1(session, cache_dir, refresh)
    if not data['race_control']:
        raise MissingMessagesError(f'{year} {name} race: OpenF1 has no race-control messages')
    laps, unmatched = build_laps(data, session, race=True)
    valid = _timed(laps).sort_values(['LapTime', 'Time'], kind='stable')
    if valid.empty:
        raise ValueError(f'{year} {name} race: no valid timed lap')
    completed = laps[laps['LapTime'].notna()].groupby('Driver')['LapNumber'].max()
    best = valid.groupby('Driver', sort=False).head(1)
    rows = []
    for rank, (_, lap) in enumerate(best.iterrows()):
        rows.append(dict(EventName=name, RaceStartUtc=event['RaceStartUtc'], Driver=lap['Driver'],
                         DriverNumber=lap['DriverNumber'], Team=_text(lap['Team']),
                         BestLapSeconds=_seconds(lap['LapTime']), BestLapNumber=_number(lap['LapNumber']),
                         Compound=_text(lap['Compound']), TyreLife=_number(lap['TyreLife']),
                         LapsCompleted=_number(completed.get(lap['Driver'])), IsFastest=rank == 0))
    return pd.DataFrame(rows), unmatched


def long_run(laps):
    """A driver's longest clean practice stint: laps, compound, median time and slope per lap.

    `laps` are one driver's laps from build_laps. Keeps accurate, undeleted laps (see build_laps
    for what IsAccurate drops) and drops cool-down laps, those slower than 115% of the driver's
    best trusted lap. Within each stint it then drops laps slower than 107% of the stint's
    median (traffic) and takes the longest stint with at least 5 laps left. The cool-down cut
    comes first so that a stint of mostly slow laps cannot set its own median. The slope is lap
    time against tyre life: net degradation including fuel burn-off.
    """
    empty = dict(LongRunLaps=None, LongRunCompound=None, LongRunMedianSeconds=None, LongRunDegPerLap=None)
    trusted = laps[(laps['Trusted'] == True) & (laps['Deleted'] == False)]  # noqa: E712
    if trusted.empty:
        return empty
    limit = LONG_RUN_PACE_LIMIT * trusted['LapTime'].min()
    clean = laps[(laps['IsAccurate'] == True) & (laps['Deleted'] == False)  # noqa: E712
                 & (laps['LapTime'] <= limit) & laps['Stint'].notna()]
    best = None
    for _, stint in clean.groupby('Stint', sort=True):
        seconds = stint['LapTime'].dt.total_seconds()
        kept = stint[seconds <= LONG_RUN_CUTOFF * seconds.median()]
        if len(kept) >= LONG_RUN_MIN_LAPS and (best is None or len(kept) > len(best)):
            best = kept
    if best is None:
        return empty
    seconds = best['LapTime'].dt.total_seconds().to_numpy()
    x = best['TyreLife'] if 'TyreLife' in best else pd.Series(dtype=float)
    if x.isna().any() or x.nunique() < 2:
        x = best['LapNumber']
    slope = np.polyfit(x.to_numpy(dtype=float), seconds, 1)[0]
    return dict(LongRunLaps=len(best), LongRunCompound=_text(best['Compound'].mode().iloc[0])
                if best['Compound'].notna().any() else None,
                LongRunMedianSeconds=round(float(np.median(seconds)), 3), LongRunDegPerLap=round(float(slope), 4))


def session_summary(year, event, code, sessions, cache_dir=CACHE_DIR / 'openf1', refresh=False):
    """One row per driver for a practice or qualifying session, and notes to report.

    `event` has EventName, RaceStartUtc and SessionStartUtc. Raises ValueError (the caller
    skips the session) when the session has no race-control messages or no valid timed lap.
    """
    if code not in WEEKEND_SESSIONS:
        raise ValueError(f'{code!r} is not a weekend session this script may load')
    name = event['EventName']
    label = f'{year} {name} {code}'
    session = match_session(sessions, WEEKEND_SESSIONS[code], event['SessionStartUtc'])
    data = load_openf1(session, cache_dir, refresh)
    if not data['race_control']:
        raise ValueError(f'{label}: OpenF1 has no race-control messages, so deleted laps are unknown')
    laps, unmatched = build_laps(data, session, race=False)
    valid = _timed(laps).sort_values(['LapTime', 'Time'], kind='stable')
    if valid.empty:
        raise ValueError(f'{label}: no valid timed lap')
    session_best = valid['LapTime'].iloc[0].total_seconds()
    driven = laps.groupby('Driver').size()
    notes = [f"{label}: unmatched deletion: {d['Message']}" for d in unmatched]
    if code in PRACTICE and not laps['IsAccurate'].any():
        notes.append(f'{label}: no lap is marked IsAccurate, so there are no long runs')
    rows = []
    for _, lap in valid.groupby('Driver', sort=False).head(1).iterrows():
        best = lap['LapTime'].total_seconds()
        row = dict(EventName=name, RaceStartUtc=event['RaceStartUtc'], Session=code,
                   SessionStartUtc=event['SessionStartUtc'], Driver=lap['Driver'],
                   DriverNumber=lap['DriverNumber'], Team=_text(lap['Team']), BestLapSeconds=round(best, 3),
                   BestLapRatio=round(best / session_best, 5), BestLapCompound=_text(lap['Compound']),
                   Laps=int(driven.get(lap['Driver'], 0)))
        if code in PRACTICE:
            row.update(long_run(laps[laps['Driver'] == lap['Driver']]))
        rows.append(row)
    frame = pd.DataFrame(rows)
    if 'LongRunLaps' in frame:
        frame['LongRunLaps'] = frame['LongRunLaps'].astype('Int64')
    return frame, notes


# ---------------------------------------------------------------------------------------------
# Official fastest laps (Jolpica), a check only


def _clock_seconds(text):
    minutes, _, seconds = text.rpartition(':')
    return (int(minutes) if minutes else 0) * 60 + float(seconds)


def official_fastest_laps(year):
    """Each race's official fastest lap from Jolpica: RaceStartUtc, Driver, DriverNumber, Seconds."""
    data = get_json(f'{JOLPICA_API}/{year}/fastest/1/results.json?limit=100')
    rows = []
    for race in data['MRData']['RaceTable']['Races']:
        result = race['Results'][0]
        start = pd.Timestamp(f"{race['date']}T{race.get('time', '00:00:00Z')}").tz_convert('UTC')
        rows.append(dict(RaceStartUtc=start, RaceName=race['raceName'], Driver=result['Driver'].get('code'),
                         DriverNumber=str(result['number']), Seconds=_clock_seconds(result['FastestLap']['Time']['time'])))
    return rows


def check_fastest_laps(laps, official):
    """Races whose IsFastest lap differs from the official fastest lap in driver or time.

    Races are matched on start time within 30 hours, because Jolpica has dated some night races
    by their local day."""
    problems = []
    for (name, start), race in laps.groupby(['EventName', 'RaceStartUtc'], sort=False):
        known = [o for o in official if abs(o['RaceStartUtc'] - start) <= timedelta(hours=30)]
        if len(known) != 1:
            problems.append(f'{name}: {len(known)} official fastest laps from Jolpica')
            continue
        ours, theirs = race[race['IsFastest']].iloc[0], known[0]
        if ours['DriverNumber'] != theirs['DriverNumber'] or abs(ours['BestLapSeconds'] - theirs['Seconds']) > 0.0005:
            problems.append(f"{name}: OpenF1 gives {ours['Driver']} {ours['BestLapSeconds']:.3f}s, "
                            f"the official fastest lap is {theirs['Driver']} {theirs['Seconds']:.3f}s")
    return problems


# ---------------------------------------------------------------------------------------------
# DHL pit stops


def fetch_dhl(element, event=None, cache_dir=CACHE_DIR / 'dhl', refresh=False):
    """The `data` object of one DHL award element, cached on disk.

    A pit element needs an event, and the feed must answer for that event: it has been seen
    to return the latest race for a bad event id. Only non-empty, matching pit answers are
    cached. The event list is downloaded every run: DHL adds events during the season (the
    relocated Bahrain GP), and it is one request.
    """
    pit_elements = {e['pit'] for e in DHL_ELEMENTS.values()}
    if element in pit_elements and event is None:
        raise ValueError(f'DHL element {element} needs an event id')
    path = Path(cache_dir) / f'{element}-{event}.json'
    cached = None if refresh or event is None else _read_cache(path)
    if cached is not None:
        return cached
    data = get_json(f'{DHL_API}/{element}' + (f'?event={event}' if event is not None else ''))['data']
    chart = data.get('chart')
    if event is not None:
        if data.get('event_id') is None and not chart:
            return data  # no stops published yet
        if data.get('event_id') != event:
            raise ValueError(f'DHL element {element}: asked for event {event}, got {data.get("event_id")}')
        if chart:
            _write_cache(path, data)
    return data


def dhl_pit_stops(year, races, refresh=False, cache_dir=CACHE_DIR / 'dhl'):
    """DHL's top pit stops for each race in `races` (EventName, RaceStartUtc), and the races
    DHL has no stops for yet."""
    ids = DHL_EVENT_IDS[year]
    if len(set(ids.values())) != len(ids):
        raise ValueError(f'DHL_EVENT_IDS[{year}] maps two races to one DHL event')
    missing = [name for name in races['EventName'] if name not in ids]
    if missing:
        raise ValueError(f'no DHL event id for {", ".join(missing)}; add it to DHL_EVENT_IDS')
    elements = DHL_ELEMENTS[year]
    listed = {e['id'] for e in fetch_dhl(elements['events'], cache_dir=cache_dir, refresh=refresh)['chart']['events']}
    unlisted = [name for name in races['EventName'] if ids[name] not in listed]
    if unlisted:
        raise ValueError(f'DHL event list has no event for {", ".join(unlisted)}')
    rows, empty = [], []
    for _, race in races.iterrows():
        event_id = ids[race['EventName']]
        chart = fetch_dhl(elements['pit'], event=event_id, cache_dir=cache_dir, refresh=refresh).get('chart') or []
        if not chart:
            empty.append(race['EventName'])
        for stop in chart:
            team = DHL_TEAM_NAMES.get(stop['team'], stop['team'])
            if team not in TEAMS[year]:
                raise ValueError(f"{race['EventName']}: unknown DHL team {stop['team']!r}; add it to DHL_TEAM_NAMES")
            # startTime is local time labelled as UTC, so it is left out.
            rows.append(dict(EventName=race['EventName'], RaceStartUtc=race['RaceStartUtc'], EventId=event_id,
                             Driver=stop['tla'], DriverNumber=str(stop['driverNr']), Team=team,
                             Duration=float(stop['duration']), Lap=_number(stop.get('lap')),
                             Points=_number(stop.get('points')), Irregular=bool(stop.get('irregular')),
                             Notes=stop.get('notes') or ''))
    columns = ['EventName', 'RaceStartUtc', 'EventId', 'Driver', 'DriverNumber', 'Team', 'Duration', 'Lap',
               'Points', 'Irregular', 'Notes']
    return pd.DataFrame(rows, columns=columns), empty


def check_pit_winners(stops, winners):
    """Mismatches between the DHL feed's fastest regular stop and the hand-kept winners."""
    problems = []
    regular = stops[~stops['Irregular'].astype(bool)]
    for winner in winners:
        name = winner['EventName']
        race = regular[regular['EventName'] == name]
        if race.empty:
            if name in set(stops['EventName']):
                problems.append(f'{name}: DHL has no regular stop')
            continue
        fastest = race[race['Duration'] == race['Duration'].min()]
        time = float(fastest['Duration'].iloc[0])
        if winner['Team'] not in set(fastest['Team']) or abs(time - winner['TimeSeconds']) > 0.005:
            problems.append(f"{name}: DHL fastest is {'/'.join(fastest['Team'])} {time:.2f}s, "
                            f"the winners list says {winner['Team']} {winner['TimeSeconds']:.2f}s")
    known = {w['EventName'] for w in winners}
    problems += [f'{name}: no hand-kept winner' for name in dict.fromkeys(stops['EventName']) if name not in known]
    return problems


# ---------------------------------------------------------------------------------------------
# Collection and output


def collect(year, now, refresh=False, cache_dir=CACHE_DIR, winners=None, check_official=True):
    """Everything to write, and a report. Download errors and races without race-control
    messages raise before anything is written."""
    report = dict(skipped=[], notes=[], unmatched=[], empty_dhl=[], mismatches=[], fastest_mismatches=[])
    cache_dir = Path(cache_dir)
    openf1_cache = cache_dir / 'openf1'
    races = completed_races(year, now)
    sessions = finished_sessions(year, now)
    known_sessions = openf1_sessions(year) if len(races) or len(sessions) else []

    lap_frames = []
    for _, race in races.iterrows():
        try:
            rows, unmatched = fastest_laps(year, race, known_sessions, openf1_cache, refresh)
        except DATA_ERRORS as error:
            report['skipped'].append(f"{race['EventName']} R: {error}")
            continue
        lap_frames.append(rows)
        report['unmatched'] += [dict(EventName=race['EventName'], **d) for d in unmatched]
    if len(races) and not lap_frames:
        raise NothingLoadedError(f'no race loaded from OpenF1. Last: {report["skipped"][-1]}')
    laps = pd.concat(lap_frames, ignore_index=True) if lap_frames else pd.DataFrame()
    if check_official and len(laps):
        try:
            report['fastest_mismatches'] = check_fastest_laps(laps, official_fastest_laps(year))
        # A check only: an unreachable Jolpica, or an answer in an unexpected shape, skips it.
        except (DownloadError, KeyError, IndexError, TypeError, ValueError) as error:
            report['fastest_mismatches'] = None
            report['notes'].append(f'official fastest-lap check skipped: {error}')

    stops, report['empty_dhl'] = dhl_pit_stops(year, races, refresh=refresh, cache_dir=cache_dir / 'dhl')
    if winners is not None:
        report['mismatches'] = check_pit_winners(stops, winners)

    session_frames = []
    for _, session in sessions.iterrows():
        try:
            rows, notes = session_summary(year, session, session['Session'], known_sessions, openf1_cache, refresh)
        except DATA_ERRORS as error:
            report['skipped'].append(f"{session['EventName']} {session['Session']}: {error}")
            continue
        session_frames.append(rows)
        report['notes'] += notes
    if len(sessions) and not session_frames:
        raise NothingLoadedError(f'no weekend session loaded from OpenF1. Last: {report["skipped"][-1]}')
    weekend = pd.DataFrame()
    if session_frames:
        # Qualifying has no long-run columns; dropping all-NA columns first keeps the dtypes
        # from the sessions that have them (and avoids pandas' concat FutureWarning).
        columns = list(dict.fromkeys(c for f in session_frames for c in f.columns))
        weekend = pd.concat([f.dropna(axis=1, how='all') for f in session_frames],
                            ignore_index=True).reindex(columns=columns)
    report['sessions_loaded'] = len(session_frames)
    report['sessions_found'] = len(sessions)
    return dict(fastest_laps=laps, dhl_pit_stops=stops, weekend_sessions=weekend), report


def _json_value(value):
    if isinstance(value, pd.Timestamp):
        return value.tz_convert('UTC').strftime('%Y-%m-%dT%H:%M:%SZ')
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(v) for v in value]
    if value is None or (not isinstance(value, (str, bool, int)) and pd.isna(value)):
        return None
    return value


def dump_rows(meta, frame):
    """JSON with one row per line, so diffs stay readable."""
    head = [f' {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)},' for k, v in meta.items()]
    rows = [{k: _json_value(v) for k, v in row.items()} for row in frame.to_dict('records')]
    body = ',\n'.join(f'  {json.dumps(r, ensure_ascii=False)}' for r in rows)
    return '{\n' + '\n'.join(head) + '\n "rows": [\n' + body + ('\n' if body else '') + ' ]\n}\n'


def write_outputs(year, outputs, out_dir=OUT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = dict(fastest_laps=f'{OPENF1_API} race laps, stints and race-control messages',
                   dhl_pit_stops=f'{DHL_API}/{DHL_ELEMENTS[year]["pit"]}',
                   weekend_sessions=f'{OPENF1_API} practice and qualifying laps, stints and race-control messages')
    paths = []
    for key, frame in outputs.items():
        path = out_dir / f'{key}_{year}.json'
        path.write_text(dump_rows(dict(year=year, source=sources[key]), frame))
        paths.append(path)
    return paths


def load_winners(year, out_dir=OUT_DIR):
    path = Path(out_dir) / f'dhl_pit_winners_{year}.json'
    return json.loads(path.read_text()) if path.exists() else None


def print_report(outputs, report):
    laps, stops, weekend = outputs['fastest_laps'], outputs['dhl_pit_stops'], outputs['weekend_sessions']
    races = laps['EventName'].nunique() if len(laps) else 0
    print(f'Fastest laps: {races} races, {len(laps)} driver rows')
    if report.get('fastest_mismatches') is None:
        print('Official fastest-lap check: not run')
    else:
        print(f"Official fastest-lap mismatches: {len(report['fastest_mismatches'])}")
        for line in report['fastest_mismatches']:
            print(f'  {line}')
    if len(stops):
        per_race = stops.groupby('EventName', sort=False).size()
        print(f'DHL pit stops: {len(per_race)} races, {len(stops)} stops '
              f'({per_race.min()}-{per_race.max()} per race)')
    else:
        print('DHL pit stops: none')
    for name in report['empty_dhl']:
        print(f'  DHL has no stops yet for {name}')
    print(f"Weekend sessions: {report['sessions_loaded']} of {report['sessions_found']} loaded, "
          f'{len(weekend)} driver rows')
    for line in report['skipped']:
        print(f'  skipped {line}')
    if report['mismatches'] is None:
        print('Winner check: no hand-kept winners file')
    else:
        print(f"Winner mismatches: {len(report['mismatches'])}")
        for line in report['mismatches']:
            print(f'  {line}')
    print(f"Unmatched race deletions: {len(report['unmatched'])}")
    for d in report['unmatched']:
        print(f"  {d['EventName']}: {d['Message']}")
    for line in report['notes']:
        print(f'  {line}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--year', type=int, default=2026)
    parser.add_argument('--refresh', action='store_true',
                        help="re-download the cached OpenF1 and DHL data (never FastF1's schedule cache)")
    args = parser.parse_args(argv)
    if args.year not in DHL_ELEMENTS:
        parser.error(f'no DHL configuration for {args.year}')
    CACHE_DIR.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE_DIR))
    fastf1.set_log_level('WARNING')
    winners = load_winners(args.year)
    outputs, report = collect(args.year, datetime.now(timezone.utc), refresh=args.refresh, winners=winners)
    if winners is None:
        report['mismatches'] = None
    paths = write_outputs(args.year, outputs)
    print_report(outputs, report)
    for path in paths:
        print(f'Wrote {path.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
