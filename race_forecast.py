"""Rain forecast for a Grand Prix's race window, as dry / drying / wet scenario weights.

The race is described only by an Open-Meteo forecast fetched before the start and saved with its
fetch time. Nothing about the race itself (laps, live weather) is downloaded here.

Open-Meteo time convention (https://open-meteo.com/en/docs): with ``timezone=GMT`` every time is
UTC. ``hourly`` precipitation at time T is the sum over the PRECEDING hour (T-1h, T], and
``minutely_15`` precipitation at T is the sum over the preceding 15 minutes (T-15min, T].
``precipitation_probability`` at T is the chance of more than 0.1 mm in the preceding hour.
Outside central Europe and North America the 15-minute series is downscaled from hourly model
output and rounded to 0.1 mm per value, so rain lighter than about 0.2 mm/h reads as 0 there;
see ``classify_model`` for how the two resolutions are combined.

The race is the next one that has not started, or the one named with --event; its start comes
from the schedule and its coordinates from CIRCUITS (or --lat and --lon).

Usage: ./.venv/bin/python race_forecast.py [--event NAME] [--year Y] [--lat LAT --lon LON]
                                           [--out PATH] [--dry-run]
"""
import argparse
import re
import unicodedata
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd

import collect_award_data as ad

API_URL = 'https://api.open-meteo.com/v1/forecast'
YEAR = 2026
# Circuit coordinates by the schedule's Location. A race elsewhere needs --lat and --lon.
CIRCUITS = {'São Paulo': (-23.7036, -46.6997),   # Autódromo José Carlos Pace, Interlagos
            'Las Vegas': (36.1147, -115.1728),   # Las Vegas Strip Circuit
            'Lusail': (25.4900, 51.4542),        # Lusail International Circuit
            'Yas Marina': (24.4672, 54.6031)}    # Yas Marina Circuit (FastF1's 2026 Location)
RACE_LENGTH = pd.Timedelta(minutes=105)
# The 2026 São Paulo race: the default window of the functions below. main() always passes the
# window of the race it was asked for.
LAT, LON = CIRCUITS['São Paulo']
RACE_START_UTC = pd.Timestamp('2026-11-08 17:00', tz='UTC')
RACE_END_UTC = RACE_START_UTC + RACE_LENGTH
LAST_STINT = pd.Timedelta(minutes=45)  # the "finish" part of the window for the wet test
PRE_START = pd.Timedelta(hours=1)      # rain this soon before the start leaves a wet track
MODELS = ['best_match', 'ecmwf_ifs025', 'gfs_seamless', 'icon_seamless',
          'meteofrance_seamless', 'ukmo_seamless']
DRY_MAX_MM = 0.2   # window total below this: dry
WET_LAST_MM = 0.3  # rain in the last 45 minutes at or above this: wet
WET_START_MM = 0.5  # rain in the hour before the start at or above this: the race starts wet
SHRINK = 0.25      # weight given to the probability prior in scenario_weights
CLASSES = ('dry', 'drying', 'wet')
STEPS = {'15min': pd.Timedelta(minutes=15), 'hourly': pd.Timedelta(hours=1)}
OUT_PATH = Path(__file__).resolve().parent / 'results' / 'awards' / 'forecast_sao_paulo_2026.json'

WEIGHT_RULE = (
    f'share_c = fraction of models classed c (equal weight per model, best_match included). '
    f'p = blended precipitation_probability: mean over models with a probability of the '
    f'overlap-weighted mean of their hourly probabilities across the race window, as a fraction. '
    f'prior = {{dry: 1 - p, drying: p * s_drying, wet: p * s_wet}} where s_drying, s_wet are the '
    f'shares of drying and wet among the rainy models (0.5 each if no model is rainy). '
    f'weight_c = (1 - {SHRINK}) * share_c + {SHRINK} * prior_c, so weights sum to 1 and dry is '
    f'at least {SHRINK} * (1 - p). Classes: dry if window rain < {DRY_MAX_MM} mm; else wet if '
    f'rain in the last 45 min >= {WET_LAST_MM} mm; else drying. A dry window after >= {WET_START_MM} mm '
    f'in the hour before the start is drying (the race starts on a wet track).'
)


class ForecastError(Exception):
    """The forecast cannot be used: no models with data, or fetched after the race start."""


def _utc(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')


def forecast_url(lat, lon, start, end, models=MODELS):
    """Values are stamped at the END of their period, so the days asked for run from the hour
    before the start to the hourly value that closes after the end; either can fall on the
    neighbouring UTC day."""
    first, last = _utc(start) - PRE_START, _utc(end).ceil('h')
    query = {
        'latitude': lat, 'longitude': lon,
        'minutely_15': 'precipitation',
        'hourly': 'precipitation,precipitation_probability',
        'models': ','.join(models),
        'timezone': 'GMT',
        'start_date': first.strftime('%Y-%m-%d'),
        'end_date': last.strftime('%Y-%m-%d'),
    }
    return f'{API_URL}?{urllib.parse.urlencode(query, safe=",")}'


def _block_series(block, variable, model, n_models):
    """One model's values from an Open-Meteo block. With several models every key carries a
    ``_<model>`` suffix; with one model it has none."""
    if block is None:
        return None
    key = f'{variable}_{model}' if n_models > 1 else variable
    return block.get(key)


def tidy_forecast(raw, models=MODELS):
    """The Open-Meteo JSON as rows of (time UTC, model, resolution, precipitation mm,
    precipitation_probability %). A model whose precipitation is null at every time in both
    resolutions is dropped."""
    rows = []
    for model in models:
        parts = []
        for resolution, block_name in (('15min', 'minutely_15'), ('hourly', 'hourly')):
            block = raw.get(block_name)
            if not block or 'time' not in block:
                continue
            precip = _block_series(block, 'precipitation', model, len(models))
            if precip is None:
                continue
            prob = _block_series(block, 'precipitation_probability', model, len(models))
            part = pd.DataFrame({
                'time': pd.to_datetime(block['time']).tz_localize('UTC'),
                'model': model,
                'resolution': resolution,
                'precipitation': pd.to_numeric(pd.Series(precip, dtype=object), errors='coerce').astype(float).values,
                'precipitation_probability': (
                    pd.to_numeric(pd.Series(prob, dtype=object), errors='coerce').astype(float).values
                    if prob is not None else np.nan),
            })
            parts.append(part)
        if parts and any(part['precipitation'].notna().any() for part in parts):
            rows.extend(parts)
    if not rows:
        return pd.DataFrame(columns=['time', 'model', 'resolution', 'precipitation',
                                     'precipitation_probability'])
    return pd.concat(rows, ignore_index=True)


def fetch_forecast(lat=LAT, lon=LON, start=RACE_START_UTC, end=RACE_END_UTC, models=MODELS):
    """Fetch the Open-Meteo forecast for the UTC days spanning [start, end].

    Returns (frame, raw) where frame is ``tidy_forecast(raw)`` and raw is
    ``{'fetched_at': UTC ISO time, 'url': ..., 'response': Open-Meteo JSON}``. If the full model
    list is refused (HTTP 400, e.g. a model not offered), it is fetched one model at a time and
    models that fail are left out.
    """
    fetched_at = datetime.now(timezone.utc)
    url = forecast_url(lat, lon, start, end, models)
    try:
        response = ad.get_json(url)
        frame = tidy_forecast(response, models)
        raw = {'fetched_at': fetched_at.isoformat(), 'url': url, 'response': response}
    except ad.DownloadError as refused:
        if 'HTTP 400' not in str(refused):  # an outage or throttling: asking again per model only waits longer
            raise
        frames, responses = [], {}
        for model in models:
            single = forecast_url(lat, lon, start, end, [model])
            try:
                responses[model] = ad.get_json(single)
            except ad.DownloadError as error:
                responses[model] = {'error': str(error)}
                continue
            frames.append(tidy_forecast(responses[model], [model]))
        frame = pd.concat(frames, ignore_index=True) if frames else tidy_forecast({}, models)
        raw = {'fetched_at': fetched_at.isoformat(), 'url': url, 'per_model': responses}
    return frame, raw


def window_rain(series, start, end, step):
    """Rain (mm) in [start, end] from a series indexed by UTC period-END times, each value the
    sum over the preceding ``step``. A value counts in proportion to its period's overlap with
    the window. None if any overlapping value is missing or nothing overlaps."""
    start, end = _utc(start), _utc(end)
    total, covered = 0.0, pd.Timedelta(0)
    for stamp, value in series.items():
        stamp = _utc(stamp)
        overlap = min(stamp, end) - max(stamp - step, start)
        if overlap <= pd.Timedelta(0):
            continue
        if pd.isna(value):
            return None
        total += float(value) * (overlap / step)
        covered += overlap
    if covered < end - start:
        return None
    return round(total, 3)  # Open-Meteo gives 0.1 mm; drop float noise before threshold tests


def classify_model(series, race_start=RACE_START_UTC, race_end=RACE_END_UTC):
    """Class one model's forecast for the race window.

    ``series`` is one model's rows of the tidy frame (columns time, resolution, precipitation),
    or a precipitation Series indexed by UTC period-end times (step inferred from the spacing).

    For each resolution available, rain over the whole window and over its last 45 minutes is
    computed with ``window_rain``. The 15-minute series is preferred, but because Open-Meteo rounds
    every value to 0.1 mm, light rain vanishes from a downscaled 15-minute series (0.1 mm/h is
    0.025 mm per 15 min, rounded to 0). So each of the two amounts is the LARGER of its
    15-minute and hourly estimates; where only one resolution covers the window it is used alone.

    Returns {'class', 'window_mm', 'last45_mm', 'pre_mm', 'source'}:
    dry if window_mm < DRY_MAX_MM; else wet if last45_mm >= WET_LAST_MM; else drying.
    pre_mm is the rain in the PRE_START before the start (None when the series does not cover
    it). A dry window after pre_mm >= WET_START_MM is drying: the race starts on a wet track and
    ends on slicks, which is what collect_weather.is_drying calls a drying race.
    Raises ForecastError when no resolution covers the window.
    """
    race_start, race_end = _utc(race_start), _utc(race_end)
    last_start = race_end - LAST_STINT
    if isinstance(series, pd.Series):
        index = pd.DatetimeIndex([_utc(t) for t in series.index])
        step = pd.Series(index).diff().dropna().min() if len(index) > 1 else STEPS['hourly']
        resolution = '15min' if step <= STEPS['15min'] else 'hourly'
        by_resolution = {resolution: (pd.Series(series.values, index=index), step)}
    else:
        by_resolution = {
            resolution: (group.set_index('time')['precipitation'].sort_index(), STEPS[resolution])
            for resolution, group in series.groupby('resolution')}
    estimates, pre = {}, []
    for resolution in ('15min', 'hourly'):
        if resolution not in by_resolution:
            continue
        values, step = by_resolution[resolution]
        window = window_rain(values, race_start, race_end, step)
        last = window_rain(values, last_start, race_end, step)
        if window is not None and last is not None:
            estimates[resolution] = (window, last)
            before = window_rain(values, race_start - PRE_START, race_start, step)
            if before is not None:
                pre.append(before)
    if not estimates:
        raise ForecastError('no precipitation series covers the race window')
    window_mm = max(window for window, _ in estimates.values())
    last45_mm = max(last for _, last in estimates.values())
    pre_mm = max(pre) if pre else None
    if window_mm < DRY_MAX_MM:
        kind = 'drying' if pre_mm is not None and pre_mm >= WET_START_MM else 'dry'
    elif last45_mm >= WET_LAST_MM:
        kind = 'wet'
    else:
        kind = 'drying'
    return {'class': kind, 'window_mm': window_mm, 'last45_mm': last45_mm, 'pre_mm': pre_mm,
            'source': '+'.join(sorted(estimates))}


def _window_probability(group, race_start, race_end):
    """Overlap-weighted mean hourly precipitation_probability (%) across the window, or None."""
    hourly = group[group['resolution'] == 'hourly'].set_index('time')['precipitation_probability']
    weights, values = [], []
    for stamp, value in hourly.items():
        overlap = min(stamp, race_end) - max(stamp - STEPS['hourly'], race_start)
        if overlap > pd.Timedelta(0) and pd.notna(value):
            weights.append(overlap / STEPS['hourly'])
            values.append(float(value))
    return float(np.average(values, weights=weights)) if weights else None


def scenario_weights(frame, race_start=RACE_START_UTC, race_end=RACE_END_UTC, shrink=SHRINK):
    """Dry / drying / wet weights for the race from the tidy forecast frame.

    Rule (also in WEIGHT_RULE): each model with data is classed by ``classify_model``; share_c is
    the fraction of models in class c (equal weight per model). p is the blended rain
    probability: the mean, over models that publish one, of each model's overlap-weighted mean
    hourly precipitation_probability across the window, as a fraction. The prior is
    {dry: 1 - p, drying: p * s_drying, wet: p * s_wet}, with s_drying and s_wet the shares of
    drying and wet among the rainy models (0.5 each if none is rainy); without any probability
    the prior is the shares themselves. Then

        weight_c = (1 - shrink) * share_c + shrink * prior_c,

    so the weights sum to 1 and the dry weight is at least shrink * (1 - p).

    Returns {'weights': {'dry', 'drying', 'wet'}, 'models': {model: classify_model result plus
    'probability'}, 'shares', 'prior', 'blended_probability', 'shrink'}.
    """
    race_start, race_end = _utc(race_start), _utc(race_end)
    models, probabilities = {}, []
    for model, group in frame.groupby('model', sort=False):
        try:
            result = classify_model(group, race_start, race_end)
        except ForecastError:
            continue
        probability = _window_probability(group, race_start, race_end)
        result['probability'] = None if probability is None else round(probability, 1)
        models[model] = result
        if probability is not None:
            probabilities.append(probability / 100)
    if not models:
        raise ForecastError('no forecast model covers the race window')
    shares = {c: sum(r['class'] == c for r in models.values()) / len(models) for c in CLASSES}
    if probabilities:
        p = float(np.mean(probabilities))
        rainy = shares['drying'] + shares['wet']
        split = ({c: shares[c] / rainy for c in ('drying', 'wet')} if rainy > 0
                 else {'drying': 0.5, 'wet': 0.5})
        prior = {'dry': 1 - p, 'drying': p * split['drying'], 'wet': p * split['wet']}
    else:
        p, prior = None, dict(shares)
    weights = {c: (1 - shrink) * shares[c] + shrink * prior[c] for c in CLASSES}
    total = sum(weights.values())
    weights = {c: weights[c] / total for c in CLASSES}  # exact to float rounding already
    return {'weights': weights, 'models': models, 'shares': shares, 'prior': prior,
            'blended_probability': p, 'shrink': shrink}


def build_forecast(now=None, lat=LAT, lon=LON, race_start=RACE_START_UTC, race_end=RACE_END_UTC):
    """Fetch, class and weight the forecast. Fails if ``now`` is not before the race start."""
    now = _utc(now) if now is not None else pd.Timestamp.now(tz='UTC')
    if now >= _utc(race_start):
        raise ForecastError(f'forecast must be fetched before the race start {race_start}, now {now}')
    frame, raw = fetch_forecast(lat, lon, race_start, race_end)
    result = scenario_weights(frame, race_start, race_end)
    return {
        'fetched_at': raw['fetched_at'],
        'latitude': lat, 'longitude': lon,
        'race_window_utc': {'start': _utc(race_start).isoformat(), 'end': _utc(race_end).isoformat(),
                            'last_stint_minutes': int(LAST_STINT.total_seconds() // 60)},
        'thresholds_mm': {'dry_window_below': DRY_MAX_MM, 'wet_last45_at_least': WET_LAST_MM,
                          'wet_start_hour_before_at_least': WET_START_MM},
        'models': result['models'],
        'shares': result['shares'],
        'blended_probability': result['blended_probability'],
        'prior': result['prior'],
        'weights': result['weights'],
        'weight_rule': WEIGHT_RULE,
        'source': 'Open-Meteo /v1/forecast; hourly and minutely_15 values are sums over the preceding period',
        'raw': raw,
    }


def save_forecast(path=OUT_PATH, now=None, **window):
    """Build the forecast (``window``: lat, lon, race_start, race_end) and write it to ``path`` as
    JSON (atomically). Returns the document."""
    document = build_forecast(now, **window)
    ad._write_cache(Path(path), document)
    return document


def slug(event):
    text = unicodedata.normalize('NFKD', event).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+', '_', text.replace('grand prix', '')).strip('_')


def output_path(event, year=YEAR):
    return OUT_PATH.parent / f'forecast_{slug(event)}_{year}.json'


def race_window(event=None, year=YEAR, now=None, lat=None, lon=None):
    """The race to forecast: `event`, or the first Grand Prix of `year` that has not started at
    `now`. Returns dict(event, lat, lon, race_start, race_end). Raises ForecastError when the
    event is unknown, has started, or its circuit has no coordinates and none were given."""
    now = _utc(now) if now is not None else pd.Timestamp.now(tz='UTC')
    if (lat is None) != (lon is None):
        raise ForecastError('--lat and --lon go together')
    races = [(ad._slot_start(row, 'Race'), row['EventName'], row.get('Location'))
             for _, row in ad._schedule(year).iterrows()]
    races = sorted((r for r in races if r[0] is not None), key=lambda r: r[0])
    if event is None:
        upcoming = [r for r in races if r[0] > now]
        if not upcoming:
            raise ForecastError(f'no {year} Grand Prix starts after {now}')
        start, event, location = upcoming[0]
    else:
        named = [r for r in races if r[1] == event]
        if not named:
            raise ForecastError(f'{event!r} is not on the {year} schedule')
        start, event, location = named[0]
        if _utc(start) <= now:
            raise ForecastError(f'{event} started at {_utc(start):%Y-%m-%d %H:%M} UTC: a forecast is made '
                                'before the race start')
    if lat is None:
        if location not in CIRCUITS:
            raise ForecastError(f'no coordinates for {location!r} ({event}): pass --lat and --lon')
        lat, lon = CIRCUITS[location]
    start = _utc(start)
    return dict(event=event, lat=float(lat), lon=float(lon), race_start=start, race_end=start + RACE_LENGTH)


def print_summary(document):
    print(f"fetched_at {document['fetched_at']}  window {document['race_window_utc']['start']} "
          f"-> {document['race_window_utc']['end']}")
    for model, r in document['models'].items():
        print(f"  {model:22s} {r['class']:7s} window {r['window_mm']:.3f} mm  "
              f"last45 {r['last45_mm']:.3f} mm  p {r['probability']}  ({r['source']})")
    p = document['blended_probability']
    print(f"blended probability {'n/a' if p is None else f'{p:.3f}'}")
    print('weights ' + '  '.join(f'{c} {document["weights"][c]:.3f}' for c in CLASSES))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--event', help='Grand Prix name on the schedule; default: the next race')
    parser.add_argument('--year', type=int, default=YEAR)
    parser.add_argument('--lat', type=float, help='circuit latitude, for a circuit not in CIRCUITS')
    parser.add_argument('--lon', type=float, help='circuit longitude')
    parser.add_argument('--out', type=Path, help='default: results/awards/forecast_<event>_<year>.json')
    parser.add_argument('--dry-run', action='store_true', help='print the weights, write nothing')
    args = parser.parse_args(argv)
    fastf1.Cache.enable_cache(str(ad.CACHE_DIR))  # the repo's schedule copy, as the other scripts use
    target = race_window(args.event, args.year, lat=args.lat, lon=args.lon)
    event = target.pop('event')
    out = args.out or output_path(event, args.year)
    print(f"{event}: {target['lat']}, {target['lon']}")
    document = build_forecast(**target) if args.dry_run else save_forecast(out, **target)
    print_summary(document)
    if not args.dry_run:
        print(f'wrote {out}')


if __name__ == '__main__':
    main()
