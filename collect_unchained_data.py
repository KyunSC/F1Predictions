"""Collect the facts that score the "UNCHAINED RaceWeek" predictor game (data only).

Writes results/unchained/outcomes_<year>.json: for every completed Grand Prix (not sprints) the race
classification with per-driver facts, and the outcome of each game category.

Sources:
- Jolpica (the Ergast successor): race results, Grand Prix qualifying, and the driver and
  constructor standings after each round.
- OpenF1: the race session's overtakes and laps (opening-lap overtakes), session_result (a check on
  the classification), race-control messages and car speed (which of two cars that retired on the
  same lap stopped first).
- results/awards/dhl_pit_stops_<year>.json (DHL's fastest pit stops, written by
  collect_award_data.py), with the hand-kept dhl_pit_winners_<year>.json and
  fastest_laps_<year>.json as cross-checks only.
- FastF1's event schedule, for the calendar and the session start times. No FastF1 timing data.

The game's wording leaves room in several categories; ASSUMPTIONS lists how each one is read here
and is copied into the output file. Only Grands Prix that started at least 48 hours ago are
requested (collect_award_data.completed_races), so no result of a race still to come is ever read.
A category that the data cannot decide is null and explained in that race's notes; nothing is
guessed.

Run: python collect_unchained_data.py [--year 2026] [--refresh]
--refresh re-downloads the cached Jolpica and OpenF1 data; FastF1's schedule cache is never renewed.
"""
import argparse
import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import fastf1
import pandas as pd

import collect_award_data as ad
import predict_fastest_lap as fl

OUT_DIR = ad.ROOT / 'results' / 'unchained'
AWARDS_DIR = ad.OUT_DIR

# Jolpica constructor name -> canonical team name (collect_award_data.TEAMS).
CONSTRUCTOR_TEAMS = fl.CONSTRUCTOR_TEAMS
DNS_STATUSES, DSQ_STATUSES = fl.DNS_STATUSES, fl.DSQ_STATUSES
DNF_GAP = 20                           # the game's "DNF = gap of 20" for the efficient duo
MATRIX = ('HUL', 'BOR', 'PER', 'BOT')  # Caddy vs Audi
# Two cars that retire on the same lap and stop within this of each other are "simultaneous".
VOID_GAP = timedelta(seconds=10)
STOP_SPEED = 30                        # km/h; a stopped car's speed channel can idle at about 10
STOP_WINDOW = timedelta(minutes=8)     # car speed is read this long after the car's last lap start
TEAM_SIZE = 2

ASSUMPTIONS = [
    'Only Grands Prix are scored, never sprints. Drivers are three-letter codes and teams are the '
    'canonical names of collect_award_data.TEAMS.',
    'Finishing order is the official classification from Jolpica (position); cars that retired are '
    'ranked below the finishers there. top5 is its first five.',
    'DNS: status Did not start / Withdrew / Did not qualify, or positionText W. DSQ: status '
    'Disqualified / Excluded, or positionText D or E. DNF: started, not DSQ, and the status is not '
    'Finished, Lapped or +N Lap(s). Classified is a numeric Jolpica positionText. A car still '
    'running at the flag but too far behind to be classified (status Lapped, positionText R) is '
    'neither a DNF nor Classified.',
    'Gain = grid - classification position, for every starter (retired cars included, with their '
    'Jolpica position). The grid is the official one, with slots of non-starters left empty; grid 0 '
    '(pit-lane start) counts as starting last (the number of starters). DNS drivers have no Gain. '
    'biggest_gainer is the largest Gain and biggest_loser the smallest; ties list every driver. '
    'biggest_gainer_classified and biggest_loser_classified are the same over Classified drivers '
    'only, in case the game ignores retirements.',
    'first_dnf: the DNF with the fewest completed laps; lap is that count plus one (the lap the car '
    'retired on). DNS and DSQ do not count. When several DNFs share the lap count, each car\'s stop '
    f'time is the last OpenF1 car_data sample at {STOP_SPEED} km/h or more after its last lap start; '
    f'the earliest wins when it is at least {VOID_GAP.seconds} s before the next, otherwise the card '
    'is void (void true, with every inseparable driver listed). When a tied car\'s stop time cannot '
    'be read, the order is not known: void is null and every tied driver is listed. same_incident is true when a '
    'race-control incident message names two of the tied cars. none is true when nobody retired.',
    'lap1_shaker: OpenF1 overtakes of the race session dated from the race start (earliest lap 1 '
    'date_start) to the moment the overtaking driver starts lap 2 (the leader\'s lap 2 start when '
    'the driver has none), counted per overtaking driver. Passing a car that did not start is not '
    'counted. OpenF1 derives overtakes from position changes at timing loops, so the counts include '
    're-passes and the reshuffle at the first loop after a standing start. Lap1Gain is grid - order '
    'across the line at the end of lap 1 (lap 2 date_start), a different measure kept for '
    'comparison.',
    'q1_basement: the slowest Q1 time among drivers with a Q1 time in Grand Prix qualifying (never '
    'sprint qualifying), whether or not they raced. q1_no_time lists qualifying entries without one. '
    'pole is qualifying position 1 even when a penalty moves that driver down the grid.',
    'constructors: teams ranked by points scored in this Grand Prix (both cars, no sprint points), '
    'ties broken by the best classification position.',
    f'efficient_duo: per team, the difference in classification position of its two cars; '
    f'{DNF_GAP} when either car is a DNF, DNS or DSQ or is not Classified, or the team has not two '
    'cars. The teams with the smallest gap win; ties list all.',
    'caddy_vs_audi: HUL, BOR, PER and BOT in classification order; null unless all four started.',
    'fastest_pit_stop: the team(s) of the fastest stop DHL does not mark irregular.',
    'standings_after: the championship order Jolpica publishes after the round, sprint points '
    'included.',
]

SOURCES = dict(
    results=f'{ad.JOLPICA_API}/<year>/<round>/results.json',
    qualifying=f'{ad.JOLPICA_API}/<year>/<round>/qualifying.json',
    standings=f'{ad.JOLPICA_API}/<year>/<round>/driverStandings.json and constructorStandings.json',
    openf1=f'{ad.OPENF1_API} race-session overtakes, laps, drivers, session_result, race_control, car_data',
    fastest_pit_stop='results/awards/dhl_pit_stops_<year>.json (DHL award feed)',
    schedule='FastF1 event schedule',
    rules='https://unchainedmediainc.com/game2 (read 2026-11-15)',
)


# ---------------------------------------------------------------------------------------------
# Downloads


def jolpica(path, cache_dir=fl.JOLPICA_CACHE, refresh=False, race_start=None):
    """One Jolpica document (path after /ergast/f1/) through predict_fastest_lap.jolpica and its cache."""
    return fl.jolpica(path, cache_dir=cache_dir, refresh=refresh, race_start=race_start)[0]


def _race(data, key):
    races = data['MRData']['RaceTable']['Races']
    return races[0].get(key, []) if races else []


def _standings(data, key):
    lists = data['MRData']['StandingsTable']['StandingsLists']
    return lists[0].get(key, []) if lists else []


fetch_car_data = ad.fetch_car_data  # a module name of its own, so tests can patch it here


# ---------------------------------------------------------------------------------------------
# Classification


def team_name(constructor):
    """Canonical team name of a Jolpica constructor name; unknown names raise."""
    name = CONSTRUCTOR_TEAMS.get(constructor, constructor)
    if name not in set().union(*ad.TEAMS.values()):
        raise ValueError(f'unknown constructor {constructor!r}')
    return name


def driver_code(entry, acronyms=None):
    """Three-letter code of a Jolpica result row. Jolpica has no code for some stand-in drivers;
    OpenF1's acronym for the car number is used then, and the family name as the last resort."""
    driver = entry['Driver']
    return (driver.get('code') or (acronyms or {}).get(str(entry.get('number')))
            or driver['familyName'][:3].upper())


def _status(row):
    text, status = row.get('positionText', ''), row.get('status')
    dns = status in DNS_STATUSES or text == 'W'
    dsq = not dns and (status in DSQ_STATUSES or text in ('D', 'E'))
    return dns, dsq, not dns and not dsq and not fl.finished(status)


def qualifying_rows(results, acronyms=None):
    """Jolpica QualifyingResults -> Driver, QualiPosition, Q1Seconds (None without a Q1 time)."""
    return [dict(Driver=driver_code(q, acronyms), QualiPosition=int(q['position']),
                 Q1Seconds=ad._clock_seconds(q['Q1']) if q.get('Q1') else None) for q in results]


def classification(results, quali=(), acronyms=None):
    """Jolpica Results -> one row per entry in classification order, with Gain filled in."""
    by_driver = {q['Driver']: q for q in quali}
    rows = []
    for r in sorted(results, key=lambda r: int(r['position'])):
        dns, dsq, dnf = _status(r)
        code = driver_code(r, acronyms)
        rank = r.get('FastestLap', {}).get('rank')
        q = by_driver.get(code, {})
        rows.append(dict(
            Driver=code, DriverNumber=str(r['number']), Team=team_name(r['Constructor']['name']),
            Grid=int(r['grid']), Position=int(r['position']), Status=r.get('status'), Laps=int(r.get('laps') or 0),
            Points=float(r.get('points') or 0), Classified=str(r.get('positionText', '')).isdigit(),
            Dnf=dnf, Dns=dns, Dsq=dsq, Gain=None, QualiPosition=q.get('QualiPosition'),
            Q1Seconds=q.get('Q1Seconds'), Lap1Overtakes=None, Lap1Gain=None,
            FastestLapRank=int(rank) if rank else None))
    add_gains(rows)
    return rows


def start_slot(row, starters):
    """The grid slot a starter's gains are measured from: a pit-lane start (grid 0) starts last."""
    return row['Grid'] if row['Grid'] > 0 else starters


def add_gains(rows):
    starters = sum(not r['Dns'] for r in rows)
    for r in rows:
        r['Gain'] = None if r['Dns'] else start_slot(r, starters) - r['Position']
    return rows


# ---------------------------------------------------------------------------------------------
# Categories


def _extremes(rows, pick):
    gains = [r['Gain'] for r in rows if r['Gain'] is not None]
    return [r['Driver'] for r in rows if r['Gain'] is not None and r['Gain'] == pick(gains)] if gains else None


def biggest_movers(rows):
    """(biggest gainers, biggest losers) by Gain; ties list every driver, None without starters."""
    return _extremes(rows, max), _extremes(rows, min)


def first_dnf(rows, stop_times=None):
    """The first retirement of the race.

    `stop_times(tied rows)` gives {Driver: UTC time the car stopped, or None} and is only called
    when two or more DNFs completed the same, fewest, number of laps.
    """
    out = dict(drivers=[], teams=[], lap=None, void=False, none=True)
    dnfs = [r for r in rows if r['Dnf']]
    if not dnfs:
        return out
    laps = min(r['Laps'] for r in dnfs)
    tied = [r for r in dnfs if r['Laps'] == laps]
    out.update(none=False, lap=laps + 1)
    if len(tied) > 1:
        times = stop_times(tied) if stop_times else {}
        known = {r['Driver']: times.get(r['Driver']) for r in tied}
        out['stop_times'] = {d: None if t is None else _iso(t) for d, t in known.items()}
        if all(t is not None for t in known.values()):
            order = sorted(tied, key=lambda r: known[r['Driver']])
            first = known[order[0]['Driver']]
            out['gap_seconds'] = round((known[order[1]['Driver']] - first).total_seconds(), 1)
            tied = [r for r in order if known[r['Driver']] - first < VOID_GAP]
            out['void'] = len(tied) > 1
        else:
            out['void'] = None  # missing data: neither a winner nor a decided void
    out['drivers'] = [r['Driver'] for r in tied]
    out['teams'] = list(dict.fromkeys(r['Team'] for r in tied))
    return out


def incident_note(retired):
    """A note when the first DNF was decided by stop times between cars of the same incident.
    A void or undecided card (void true or null) has no winner to question."""
    if not retired.get('same_incident') or retired.get('void') is not False:
        return None
    return (f'first DNF: {", ".join(retired["stop_times"])} retired on lap {retired["lap"]} after the same '
            f'incident, {retired["gap_seconds"]} s apart; the game may call that simultaneous')


def stop_time(session_key, row, laps, race_start, cache_dir=ad.CACHE_DIR / 'openf1', refresh=False):
    """When a retired car last moved at STOP_SPEED or more, or None when that cannot be told."""
    number = int(row['DriverNumber'])
    own = [ad._utc(lap.get('date_start')) for lap in laps if lap.get('driver_number') == number]
    begin = max([t for t in own if not pd.isna(t)], default=race_start)
    end = begin + STOP_WINDOW
    samples = fetch_car_data(session_key, number, begin, end, cache_dir, refresh)
    moving = [ad._utc(s['date']) for s in samples if (s.get('speed') or 0) >= STOP_SPEED]
    # Still moving at the end of the window: the car did not stop inside it.
    if not moving or max(moving) > end - VOID_GAP:
        return None
    return max(moving)


def same_incident(drivers, messages):
    """True when one race-control incident message names two or more of these drivers."""
    return any('INCIDENT' in (m.get('message') or '')
               and sum(f'({d})' in m['message'] for d in drivers) >= 2 for m in messages)


def lap1_overtakes(overtakes, laps, rows):
    """{Driver: overtakes made on the opening lap}, or None when the lap cannot be timed.

    The window runs from the race start to the overtaking driver's own lap 2 start, so a pass made
    by a backmarker after the leader has started lap 2 still belongs to lap 1.
    """
    start = min((t for t in (ad._utc(lap.get('date_start')) for lap in laps if lap.get('lap_number') == 1)
                 if not pd.isna(t)), default=None)
    lap2 = lap2_starts(laps)
    if start is None or not lap2:
        return None
    leader = min(lap2.values())
    code = {int(r['DriverNumber']): r['Driver'] for r in rows}
    absent = {int(r['DriverNumber']) for r in rows if r['Dns']}
    counts = {r['Driver']: 0 for r in rows if not r['Dns']}
    for o in overtakes:
        driver, when = code.get(o.get('overtaking_driver_number')), ad._utc(o.get('date'))
        if driver not in counts or pd.isna(when) or o.get('overtaken_driver_number') in absent:
            continue
        if start <= when <= lap2.get(o['overtaking_driver_number'], leader):
            counts[driver] += 1
    return counts


def lap2_starts(laps):
    starts = {lap['driver_number']: ad._utc(lap.get('date_start')) for lap in laps if lap.get('lap_number') == 2}
    return {number: t for number, t in starts.items() if not pd.isna(t)}


def lap1_gains(laps, rows):
    """{Driver: grid - order across the line at the end of lap 1}; None for a car with no lap 2."""
    lap2 = lap2_starts(laps)
    order = {number: i for i, number in enumerate(sorted(lap2, key=lap2.get), 1)}
    starters = sum(not r['Dns'] for r in rows)
    return {r['Driver']: start_slot(r, starters) - order[int(r['DriverNumber'])]
            if not r['Dns'] and int(r['DriverNumber']) in order else None for r in rows}


def lap1_shaker(counts):
    """Drivers with the most opening-lap overtakes; None when there are no counts or all are 0."""
    if not counts or max(counts.values()) == 0:
        return None
    return [d for d, n in counts.items() if n == max(counts.values())]


def q1_basement(quali):
    """(slowest driver in Q1 or None, drivers without a Q1 time). A tie for slowest gives None."""
    timed = [q for q in quali if q['Q1Seconds'] is not None]
    no_time = [q['Driver'] for q in quali if q['Q1Seconds'] is None]
    slowest = [q['Driver'] for q in timed if q['Q1Seconds'] == max(t['Q1Seconds'] for t in timed)]
    return (slowest[0] if len(slowest) == 1 else None), no_time


def constructors(rows):
    """Teams ranked by points in this race, ties broken by the best classification position."""
    points, best = Counter(), {}
    for r in rows:
        points[r['Team']] += r['Points']
        best[r['Team']] = min(best.get(r['Team'], r['Position']), r['Position'])
    return [dict(Team=t, Points=points[t]) for t in sorted(points, key=lambda t: (-points[t], best[t]))]


def efficient_duo(rows):
    teams = {}
    for r in rows:
        teams.setdefault(r['Team'], []).append(r)
    gaps = {}
    for team, cars in teams.items():
        clean = all(c['Classified'] and not (c['Dnf'] or c['Dns'] or c['Dsq']) for c in cars)
        gaps[team] = (abs(cars[0]['Position'] - cars[1]['Position'])
                      if len(cars) == TEAM_SIZE and clean else DNF_GAP)
    best = min(gaps.values(), default=None)
    return dict(gaps=gaps, teams=[t for t, gap in gaps.items() if gap == best])


def caddy_vs_audi(rows):
    """(MATRIX drivers in classification order or None, the ones who started)."""
    started = [r['Driver'] for r in rows if r['Driver'] in MATRIX and not r['Dns']]
    return (started if len(started) == len(MATRIX) else None), started


def fastest_pit_stop(stops, event):
    """Team(s) of the fastest regular DHL stop of the race; None when DHL lists none."""
    regular = [s for s in stops if s['EventName'] == event and not s.get('Irregular')
               and s.get('Duration') is not None]
    if not regular:
        return None
    best = min(s['Duration'] for s in regular)
    teams = dict.fromkeys(ad.DHL_TEAM_NAMES.get(s['Team'], s['Team']) for s in regular if s['Duration'] == best)
    return list(teams)


def standings_order(driver_standings, constructor_standings, codes=None):
    """Championship order after a round. `codes` maps Jolpica driverId to the code the race rows
    use, so a stand-in without a Jolpica code has one name in both (standings rows carry no number)."""
    codes = codes or {}
    return dict(drivers=[codes.get(s['Driver'].get('driverId') or '') or driver_code(s) for s in driver_standings],
                constructors=[team_name(s['Constructor']['name']) for s in constructor_standings])


# ---------------------------------------------------------------------------------------------
# One race


def race_outcomes(rows, quali, counts, stops, event, stop_times=None):
    """(outcomes, notes) of one race from its classification rows and qualifying rows."""
    notes = []
    gainers, losers = biggest_movers(rows)
    finishers = [r for r in rows if r['Classified']]
    gainers_classified, losers_classified = biggest_movers(finishers)
    pole = next((q['Driver'] for q in quali if q['QualiPosition'] == 1), None)
    front = next((r['Driver'] for r in rows if r['Grid'] == 1), None)
    if pole is None:
        notes.append('no qualifying classification: pole and q1_basement are unknown')
    elif front != pole:
        notes.append(f'pole is {pole} (qualifying P1) but {front or "nobody"} started from grid P1')
    fastest = [r['Driver'] for r in rows if r['FastestLapRank'] == 1]
    if len(fastest) != 1:
        notes.append(f'{len(fastest)} drivers have fastest-lap rank 1: fastest_lap is unknown')
    basement, no_time = q1_basement(quali) if quali else (None, [])
    if quali and basement is None:
        notes.append('no single slowest Q1 time: q1_basement is unknown')
    if no_time:
        notes.append(f'no Q1 time: {", ".join(no_time)}')
    shaker = lap1_shaker(counts)
    if shaker is None:
        notes.append('no opening-lap overtakes from OpenF1: lap1_shaker is unknown')
    pit = fastest_pit_stop(stops, event) if stops is not None else None
    if pit is None:
        notes.append('no regular DHL pit stop: fastest_pit_stop is unknown')
    matrix, started = caddy_vs_audi(rows)
    if matrix is None:
        notes.append(f'Caddy vs Audi: only {", ".join(started) or "none"} of {", ".join(MATRIX)} started')
    retired = first_dnf(rows, stop_times)
    if retired['void']:
        notes.append(f'first DNF void: {", ".join(retired["drivers"])} retired on lap {retired["lap"]} and '
                     f'cannot be separated')
    elif retired['void'] is None:
        notes.append(f'first DNF undecided: {", ".join(retired["drivers"])} retired on lap {retired["lap"]} and '
                     f'a stop time is missing')
    not_classified = [r['Driver'] for r in rows if not (r['Classified'] or r['Dnf'] or r['Dns'] or r['Dsq'])]
    if not_classified:
        notes.append(f'running at the flag but not classified (not a DNF): {", ".join(not_classified)}')
    if len(rows) < 5:
        notes.append(f'only {len(rows)} classification rows: top5 is unknown')
    outcomes = dict(
        top5=[r['Driver'] for r in rows[:5]] if len(rows) >= 5 else None, pole=pole,
        fastest_lap=fastest[0] if len(fastest) == 1 else None,
        biggest_gainer=gainers, biggest_loser=losers,
        biggest_gainer_classified=gainers_classified, biggest_loser_classified=losers_classified,
        lap1_shaker=shaker, q1_basement=basement, q1_no_time=no_time,
        constructors=constructors(rows) if rows else None, fastest_pit_stop=pit,
        efficient_duo=efficient_duo(rows) if rows else None, caddy_vs_audi=matrix, first_dnf=retired)
    return outcomes, notes


def check_session_result(rows, session_result):
    """Differences between Jolpica's classification and OpenF1's session_result."""
    official = {int(r['DriverNumber']): r for r in rows}
    problems = []
    for s in session_result:
        row = official.get(s.get('driver_number'))
        if row is None:
            problems.append(f"OpenF1 session_result has car {s.get('driver_number')}, Jolpica does not")
            continue
        if s.get('position') is not None and row['Classified'] and s['position'] != row['Position']:
            problems.append(f"{row['Driver']}: Jolpica P{row['Position']}, OpenF1 P{s['position']}")
        if bool(s.get('dnf')) != row['Dnf'] or bool(s.get('dns')) != row['Dns']:
            problems.append(f"{row['Driver']}: Jolpica status {row['Status']!r}, OpenF1 dnf={s.get('dnf')} "
                            f"dns={s.get('dns')}")
    return problems


def build_race(year, event, jolpica_round, sessions, stops, cache_dir=ad.CACHE_DIR, refresh=False):
    """One race's output record (without the schedule fields) and its cross-check lines."""
    kw = dict(cache_dir=Path(cache_dir) / 'jolpica', refresh=refresh)
    openf1 = Path(cache_dir) / 'openf1'
    number = int(jolpica_round['Round'])
    notes, checks = [], []
    try:
        session = ad.match_session(sessions, ad.RACE_SESSION, event['RaceStartUtc'])
    except ValueError as error:
        session = None
        notes.append(f'no OpenF1 race session ({error}): no opening-lap data, no first-DNF tie-break')
    key = session and session['session_key']
    data = {name: ad.fetch_openf1(name, key, openf1, refresh) if session else []
            for name in ('drivers', 'laps', 'overtakes', 'session_result', 'race_control')}
    acronyms = {str(d.get('driver_number')): d.get('name_acronym') for d in data['drivers']}

    quali = qualifying_rows(_race(jolpica(f'{year}/{number}/qualifying.json?limit=100', **kw),
                                  'QualifyingResults'), acronyms)
    if quali and not refresh and all(q['Q1Seconds'] is None for q in quali):
        # Jolpica publishes the order before the times; a copy cached in between has no times.
        try:
            quali = qualifying_rows(_race(jolpica(f'{year}/{number}/qualifying.json?limit=100',
                                                  **{**kw, 'refresh': True}), 'QualifyingResults'), acronyms)
        except ad.DownloadError as error:
            notes.append(f'qualifying times not refreshed ({error}): the cached order without times is used')
    results = _race(jolpica(f'{year}/{number}/results.json?limit=100', **kw), 'Results')
    rows = classification(results, quali, acronyms)
    codes = {r['Driver']['driverId']: driver_code(r, acronyms) for r in results if r['Driver'].get('driverId')}
    if not rows:
        notes.append('Jolpica has no race result')

    counts = lap1_overtakes(data['overtakes'], data['laps'], rows) if data['overtakes'] else None
    gains = lap1_gains(data['laps'], rows)
    for r in rows:
        r['Lap1Overtakes'] = None if counts is None else counts.get(r['Driver'])
        r['Lap1Gain'] = gains[r['Driver']]

    race_start = min((t for t in (ad._utc(lap.get('date_start')) for lap in data['laps']
                                  if lap.get('lap_number') == 1) if not pd.isna(t)), default=None)

    def stop_times(tied):
        if session is None or race_start is None:
            return {}
        return {r['Driver']: stop_time(key, r, data['laps'], race_start, openf1, refresh) for r in tied}

    outcomes, outcome_notes = race_outcomes(rows, quali, counts, stops, event['EventName'], stop_times)
    notes += outcome_notes
    retired = outcomes['first_dnf']
    if 'stop_times' in retired:
        tied = list(retired['stop_times'])
        retired['same_incident'] = same_incident(tied, data['race_control'])
        note = incident_note(retired)
        if note:
            notes.append(note)

    # Standings carry no date: they are as provisional as the race they follow.
    skw = dict(kw, race_start=event['RaceStartUtc'])
    standings = standings_order(
        _standings(jolpica(f'{year}/{number}/driverStandings.json?limit=100', **skw), 'DriverStandings'),
        _standings(jolpica(f'{year}/{number}/constructorStandings.json?limit=100', **skw), 'ConstructorStandings'),
        codes)
    if not standings['drivers'] or not standings['constructors']:
        notes.append('Jolpica has no standings after this round')

    if data['session_result']:
        checks += check_session_result(rows, data['session_result'])
    teams = {r['Team'] for r in rows}
    if rows and (len(rows) != 22 or len(teams) != 11):
        checks.append(f'{len(rows)} classification rows and {len(teams)} teams (expected 22 and 11)')
    record = dict(Round=number, drivers=rows, outcomes=outcomes, standings_after=standings, notes=notes)
    return record, checks


# ---------------------------------------------------------------------------------------------
# Collection and output


def _iso(value):
    return None if value is None or pd.isna(value) else pd.Timestamp(value).strftime('%Y-%m-%dT%H:%M:%SZ')


def check_awards(race, fastest_laps, winners):
    """Differences from the award files: OpenF1's fastest lap and the hand-kept DHL winners."""
    name, outcomes, problems = race['EventName'], race['outcomes'], []
    fastest = [r['Driver'] for r in fastest_laps or [] if r['EventName'] == name and r.get('IsFastest')]
    if fastest and outcomes['fastest_lap'] not in fastest:
        problems.append(f"fastest lap is {outcomes['fastest_lap']}, fastest_laps file says {'/'.join(fastest)}")
    winner = [w['Team'] for w in winners or [] if w['EventName'] == name]
    if winner and (outcomes['fastest_pit_stop'] is None or not set(winner) <= set(outcomes['fastest_pit_stop'])):
        problems.append(f"fastest pit stop is {outcomes['fastest_pit_stop']}, the winners list says "
                        f"{'/'.join(winner)}")
    return problems


def collect(year, now, refresh=False, cache_dir=ad.CACHE_DIR, stops=None, winners=None, fastest_laps=None):
    """(output document, {EventName: cross-check lines}) for every Grand Prix completed by `now`."""
    completed = ad.completed_races(year, now).sort_values('RaceStartUtc')
    races, checks = [], {}
    if len(completed):
        schedule = {row['EventName']: row for _, row in ad._schedule(year).iterrows()}
        jolpica_schedule, _ = fl.jolpica_schedule(year, cache_dir=Path(cache_dir) / 'jolpica', refresh=refresh)
        rounds = fl.match_rounds(jolpica_schedule, zip(completed['EventName'], completed['RaceStartUtc']))
        sessions = ad.openf1_sessions(year)
    for _, event in completed.iterrows():
        name = event['EventName']
        if name not in rounds:
            raise ValueError(f'{year} {name}: no Jolpica round starts near {event["RaceStartUtc"]}')
        record, problems = build_race(year, event, rounds[name], sessions, stops, cache_dir, refresh)
        if not record['drivers']:
            # Jolpica has no classification yet: an empty race would be read as a finished one.
            checks[name] = problems + ['left out: Jolpica has no race result yet; run again later']
            continue
        quali_start = ad._slot_start(schedule[name], 'Qualifying')
        sprint_start = ad._slot_start(schedule[name], 'Sprint Qualifying')
        lock = min((t for t in (quali_start, sprint_start) if t is not None), default=None)
        race = dict(EventName=name, Round=record.pop('Round'), RaceStartUtc=_iso(event['RaceStartUtc']),
                    QualifyingStartUtc=_iso(quali_start), SprintQualifyingStartUtc=_iso(sprint_start),
                    LockUtc=_iso(lock), **record)
        races.append(race)
        checks[name] = problems + check_awards(race, fastest_laps, winners)
    document = dict(year=year, generated_at=_iso(now), sources=SOURCES, assumptions=ASSUMPTIONS, races=races)
    return document, checks


def dump(document):
    """JSON with indent 1, but one driver row and one constructor row per line for readable diffs."""
    rows = []

    def one_line(row):
        rows.append(json.dumps(row, ensure_ascii=False))
        return f'@@row{len(rows) - 1}@@'

    races = []
    for race in document['races']:
        outcomes = dict(race['outcomes'])
        if outcomes.get('constructors'):
            outcomes['constructors'] = [one_line(c) for c in outcomes['constructors']]
        races.append({**race, 'drivers': [one_line(r) for r in race['drivers']], 'outcomes': outcomes})
    text = json.dumps({**document, 'races': races}, ensure_ascii=False, indent=1)
    return re.sub(r'"@@row(\d+)@@"', lambda m: rows[int(m.group(1))], text) + '\n'


def _rows(path):
    """The rows of an award file ({"rows": [...]} or a bare list), or None when it is missing."""
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data['rows'] if isinstance(data, dict) else data


def print_report(document, checks):
    for race in document['races']:
        outcomes = race['outcomes']
        missing = [k for k, v in outcomes.items() if v is None]
        retired = outcomes['first_dnf']
        first = ('none' if retired['none'] else
                 f"{'/'.join(retired['drivers'])} lap {retired['lap']}" + (' VOID' if retired['void'] else ''))
        print(f"{race['Round']:>2} {race['EventName']}: {len(race['drivers'])} drivers, "
              f"top 5 {' '.join(outcomes['top5'] or [])}, first DNF {first}"
              + (f", null: {', '.join(missing)}" if missing else ''))
        for line in race['notes']:
            print(f'     note: {line}')
        for line in checks.get(race['EventName'], []):
            print(f'     check: {line}')
    total = sum(len(v) for v in checks.values())
    print(f"{len(document['races'])} races, {total} cross-check mismatches")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--year', type=int, default=2026)
    parser.add_argument('--refresh', action='store_true',
                        help="re-download the cached Jolpica and OpenF1 data (never FastF1's schedule cache)")
    args = parser.parse_args(argv)
    if args.year not in ad.TEAMS:
        parser.error(f'no team list for {args.year}')
    ad.CACHE_DIR.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(ad.CACHE_DIR))
    fastf1.set_log_level('WARNING')
    stops = _rows(AWARDS_DIR / f'dhl_pit_stops_{args.year}.json')
    if stops is None:
        print(f'No dhl_pit_stops_{args.year}.json: fastest_pit_stop will be null')
    document, checks = collect(args.year, datetime.now(timezone.utc), refresh=args.refresh, stops=stops,
                               winners=_rows(AWARDS_DIR / f'dhl_pit_winners_{args.year}.json'),
                               fastest_laps=_rows(AWARDS_DIR / f'fastest_laps_{args.year}.json'))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f'outcomes_{args.year}.json'
    path.write_text(dump(document))
    print_report(document, checks)
    print(f'Wrote {path.relative_to(ad.ROOT)}')


if __name__ == '__main__':
    main()
