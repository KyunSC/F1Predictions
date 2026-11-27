"""Collect straight and corner profiles of reference laps for the fastest-lap time (data only).

A car's speed on the straights barely changes between practice, qualifying and the race; the
time it loses in the race (fuel, tyres, no tow, engine modes) is mostly lost in the corners.
predict_fastest_lap.py therefore scales the straight and the corner part of a reference lap
separately, and this script measures the two parts from OpenF1 car_data telemetry.

Writes results/awards/lap_profiles_2026.json, one row per lap:
- the best lap of every 2026 practice session in weekend_sessions_2026.json (any of them can be
  the weekend's best dry practice lap, the time model's reference);
- the official-length fastest lap of every 2026 Grand Prix in fastest_laps_2026.json.

Each lap is cut into PROFILE_BINS equal stretches of distance (speed integrated over time and
scaled to the lap). A row holds the seconds spent in each stretch (BinSeconds) and whether the car
was at full throttle and off the brake there (FullThrottle), and its speed there (SpeedKmh, by
which the predictor checks that two laps' telemetry describe the same circuit). The predictor takes the straights
from the reference lap's FullThrottle and times any lap of that weekend over the same stretches.

Leakage guard: the target Grand Prix's race is never fetched, for any endpoint (collect_weather's
guard, by session key, location and start time). The target's practice sessions are profiled:
the fastest-lap prediction may use them.

Run: python collect_lap_profiles.py [--target-event "Las Vegas Grand Prix"]
"""
import argparse
from datetime import timedelta
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd

import collect_award_data as ad
import collect_weather as cw
import predict_fastest_lap as fl

YEAR = 2026
OUT_DIR = ad.OUT_DIR
PROFILE_BINS = 100
FULL_THROTTLE = 98             # OpenF1 throttle is 0-100 (a few readings above): at or above is flat out
MAX_GAP = 1.5                  # seconds: a longer gap between samples inside a lap is a dropout
EDGE = 1.0                     # seconds: samples must reach this close to the lap's start and end
WINDOW = timedelta(seconds=3)  # car_data is fetched this far either side of the lap
MIN_STRAIGHT_SHARE = 0.15      # Monaco, the slowest circuit, is about 0.35 flat out; less is a broken throttle channel
LAP_MATCH = 0.0015             # seconds: an OpenF1 lap is the file's best lap when its time is this close


def find_lap(laps, number, seconds, lap_number=None):
    """The OpenF1 lap of car `number` timed `seconds` (and numbered `lap_number` when given)."""
    hits = [lap for lap in laps if lap.get('driver_number') == int(number) and lap.get('lap_duration') is not None
            and abs(lap['lap_duration'] - seconds) <= LAP_MATCH and lap.get('date_start')
            and (lap_number is None or lap.get('lap_number') == int(lap_number))]
    if not hits:
        raise ValueError(f'car {number}: no OpenF1 lap of {seconds:.3f} s'
                         + (f' on lap {lap_number}' if lap_number is not None else ''))
    return min(hits, key=lambda lap: lap['lap_number'])


def lap_profile(samples, lap_start, lap_seconds, bins=PROFILE_BINS):
    """Seconds per equal stretch of distance, and full throttle per stretch, of one lap.

    `samples` are OpenF1 car_data rows around the lap (date, speed km/h, throttle, brake). Distance
    is speed integrated over time from the lap start to lap_start + lap_seconds, scaled to 1, so the
    stretches line up between laps of the same circuit whatever the integration error. Raises
    ValueError when the samples do not cover the lap.
    """
    rows = [s for s in samples if s.get('date') and s.get('speed') is not None]
    if len(rows) < 10:
        raise ValueError(f'{len(rows)} car_data samples for the lap')
    t = np.array([(ad._utc(s['date']) - lap_start).total_seconds() for s in rows])
    order = np.argsort(t, kind='stable')
    t = t[order]
    speed = np.array([float(rows[i]['speed']) for i in order])
    full = np.array([float((rows[i].get('throttle') or 0) >= FULL_THROTTLE and not (rows[i].get('brake') or 0))
                     for i in order])
    if t[0] > EDGE or t[-1] < lap_seconds - EDGE:
        raise ValueError(f'car_data covers {t[0]:.1f} s to {t[-1]:.1f} s of a {lap_seconds:.3f} s lap')
    inside = (t > 0) & (t < lap_seconds)
    tt = np.concatenate([[0.0], t[inside], [lap_seconds]])
    if np.diff(tt).max() > MAX_GAP:
        raise ValueError(f'car_data has a {np.diff(tt).max():.1f} s gap inside the lap')
    v = np.interp(tt, t, speed) / 3.6
    if (v <= 0).any():
        raise ValueError('the car stood still during the lap')
    dist = np.concatenate([[0.0], np.cumsum(np.diff(tt) * (v[1:] + v[:-1]) / 2)])
    x = dist / dist[-1]
    edges = np.linspace(0.0, 1.0, bins + 1)
    seconds = np.diff(np.interp(edges, x, tt))
    sample_x = np.interp(t[inside], tt, x)
    middle = (edges[1:] + edges[:-1]) / 2
    flat = np.interp(middle, sample_x, full[inside]) >= 0.5
    share = float(seconds[flat].sum() / lap_seconds)
    if share < MIN_STRAIGHT_SHARE:
        raise ValueError(f'only {100 * share:.0f}% of the lap at full throttle: the throttle readings are broken')
    return dict(BinSeconds=[round(float(s), 4) for s in seconds], FullThrottle=[int(f) for f in flat],
                SpeedKmh=[round(float(k), 1) for k in np.interp(middle, x, v * 3.6)],
                StraightShare=round(share, 4), Samples=int(inside.sum()))


def planned_laps(weekend, fastest):
    """The laps to profile: each practice session's best lap and each race's fastest lap."""
    practice = weekend[weekend['Session'].isin(ad.PRACTICE) & weekend['BestLapSeconds'].notna()
                       & (weekend['SessionStartUtc'] < weekend['RaceStartUtc'])]
    best = practice.sort_values('BestLapSeconds', kind='stable').groupby(['EventName', 'Session'], sort=False).head(1)
    rows = [dict(EventName=r.EventName, RaceStartUtc=r.RaceStartUtc, Session=r.Session,
                 SessionStartUtc=r.SessionStartUtc, Driver=r.Driver, DriverNumber=str(r.DriverNumber),
                 LapSeconds=float(r.BestLapSeconds), LapNumber=None) for r in best.itertuples()]
    setters = fastest[fastest['IsFastest'].astype(bool)]
    rows += [dict(EventName=r.EventName, RaceStartUtc=r.RaceStartUtc, Session='R', SessionStartUtc=r.RaceStartUtc,
                  Driver=r.Driver, DriverNumber=str(r.DriverNumber), LapSeconds=float(r.BestLapSeconds),
                  LapNumber=None if pd.isna(r.BestLapNumber) else int(r.BestLapNumber)) for r in setters.itertuples()]
    return sorted(rows, key=lambda r: (r['SessionStartUtc'], r['Session']))


def collect(planned, sessions, fetch_laps=None, fetch_samples=None):
    """Profile rows and skip reasons. Every OpenF1 session passes collect_weather's guard first."""
    fetch_laps = fetch_laps or (lambda session: cw.fetch('laps', session))
    fetch_samples = fetch_samples or ad.fetch_car_data
    rows, skipped = [], []
    for p in planned:
        label = f"{p['EventName']} {p['Session']} {p['Driver']}"
        name = ad.RACE_SESSION if p['Session'] == 'R' else ad.WEEKEND_SESSIONS[p['Session']]
        try:
            session = ad.match_session(sessions, name, p['SessionStartUtc'])
            cw.guard(session)
            lap = find_lap(fetch_laps(session), p['DriverNumber'], p['LapSeconds'], p['LapNumber'])
            start = ad._utc(lap['date_start'])
            samples = fetch_samples(session['session_key'], int(p['DriverNumber']), start - WINDOW,
                                    start + timedelta(seconds=p['LapSeconds']) + WINDOW)
            profile = lap_profile(samples, start, p['LapSeconds'])
        except ValueError as error:
            skipped.append(f'{label}: {error}')
            continue
        rows.append(dict(p, LapNumber=int(lap['lap_number']), **profile))
    return pd.DataFrame(rows), skipped


def main(argv=None, now=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--target-event', help='Grand Prix whose race is never loaded '
                        '(default: the next one that has not finished)')
    args = parser.parse_args(argv)
    now = cw._utc(now) if now is not None else pd.Timestamp.now(tz='UTC')
    fastf1.Cache.enable_cache(str(ad.CACHE_DIR))
    event, location = cw.next_target(now)
    if args.target_event:
        named = ad._schedule(YEAR)
        named = named[named['EventName'] == args.target_event]
        if named.empty:
            parser.error(f'{args.target_event!r} is not in the {YEAR} schedule')
        event, location = args.target_event, named.iloc[0].get('Location')
    sessions = ad.openf1_sessions(YEAR)
    cw.set_target(event, location, cw.target_session_keys(event, sessions) if event else (),
                  start=cw.target_start(event) if event else None)
    print(f'target race (never loaded): {event or "none, the season is over"}')
    weekend = fl.load_rows(OUT_DIR / f'weekend_sessions_{YEAR}.json')
    fastest = fl.load_rows(OUT_DIR / f'fastest_laps_{YEAR}.json')
    if event is not None:  # the target's result cannot be in the lap file, but never profile it
        fastest = fastest[fastest['EventName'] != event]
    frame, skipped = collect(planned_laps(weekend, fastest), sessions)
    path = Path(OUT_DIR) / f'lap_profiles_{YEAR}.json'
    path.write_text(ad.dump_rows(dict(
        year=YEAR, generated_utc=ad._json_value(now.floor('s')), source=f'{ad.OPENF1_API} car_data and laps',
        rule=f'{PROFILE_BINS} equal stretches of distance; FullThrottle: throttle >= {FULL_THROTTLE} and no brake '
             'at the stretch midpoint', skipped=skipped), frame))
    for line in skipped:
        print('skipped:', line)
    if len(frame):
        print(frame.groupby('Session')['StraightShare'].describe().round(3).to_string())
    print('wrote', path)


if __name__ == '__main__':
    main()
