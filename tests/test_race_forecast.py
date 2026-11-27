"""Offline tests for the São Paulo race-window rain forecast and scenario weights."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import collect_award_data as ad
import race_forecast as rf

MODELS = rf.MODELS
HOURS = ['2026-11-08T15:00', '2026-11-08T16:00', '2026-11-08T17:00', '2026-11-08T18:00',
         '2026-11-08T19:00', '2026-11-08T20:00']
QUARTERS = [t.strftime('%Y-%m-%dT%H:%M') for t in
            pd.date_range('2026-11-08 15:00', '2026-11-08 20:00', freq='15min')]

# Open-Meteo on 2026-11-08, 08:00 UTC (values per period ENDING at the stamp).
TODAY_HOURLY = {
    'best_match': ([0.3, 0.7, 1.4, 0.7, 0.4, 0.1], [84, 87, 91, 94, 94, 90]),
    'ecmwf_ifs025': ([0.3, 0.5, 0.5, 0.5, 0.2, 0.1], [84, 87, 91, 94, 94, 90]),
    'gfs_seamless': ([0.2, 0.2, 0.1, 0.1, 0.1, 0.0], [100] * 6),
    'icon_seamless': ([0.0] * 6, [3, 3, 5, 10, 3, 3]),
    'meteofrance_seamless': ([0.6, 0.6, 0.1, 0.1, 0.1, 0.0], [None] * 6),
    'ukmo_seamless': ([0.3, 0.3, 0.2, 0.2, 0.2, 0.1], [61, 61, 67, 61, 67, 61]),
}
# 15-minute values for 15:00 .. 20:00 (21 stamps); 16:00..19:00 are today's numbers.
TODAY_QUARTERS = {
    'best_match': [0.2] * 4 + [0.2, 0.4, 0.4, 0.4, 0.4, 0.2, 0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1] + [0.0] * 4,
    'ecmwf_ifs025': [0.1] * 4 + [0.1] * 9 + [0.0] * 4 + [0.0] * 4,
    'gfs_seamless': [0.1] * 4 + [0.1] + [0.0] * 12 + [0.0] * 4,
    'icon_seamless': [0.0] * 21,
    'meteofrance_seamless': [0.2] * 4 + [0.2] + [0.0] * 12 + [0.0] * 4,
    'ukmo_seamless': [0.1] * 4 + [0.1] * 13 + [0.0] * 4,
}


def raw_response(hourly=TODAY_HOURLY, quarters=TODAY_QUARTERS, models=MODELS):
    hourly_block, quarter_block = {'time': HOURS}, {'time': QUARTERS}
    for model in models:
        precip, prob = hourly.get(model, ([None] * 6, [None] * 6))
        hourly_block[f'precipitation_{model}'] = precip
        hourly_block[f'precipitation_probability_{model}'] = prob
        quarter_block[f'precipitation_{model}'] = quarters.get(model, [None] * 21)
    return {'timezone': 'GMT', 'utc_offset_seconds': 0, 'hourly': hourly_block,
            'minutely_15': quarter_block}


def hourly_series(values, stamps=HOURS):
    return pd.Series(values, index=pd.to_datetime(stamps).tz_localize('UTC'))


def quarter_frame(window_values):
    """One model's 15-minute rows: 16:00..19:00 zero except the seven window stamps 17:15..18:45."""
    stamps = pd.date_range('2026-11-08 16:00', '2026-11-08 19:00', freq='15min', tz='UTC')
    values = [0.0] * len(stamps)
    for i, value in enumerate(window_values):
        values[5 + i] = value  # stamps[5] is 17:15
    return pd.DataFrame({'time': stamps, 'model': 'm', 'resolution': '15min',
                         'precipitation': values, 'precipitation_probability': float('nan')})


class RaceWindowTest(unittest.TestCase):
    def test_race_window_is_utc(self):
        self.assertEqual(str(rf.RACE_START_UTC.tz), 'UTC')
        self.assertEqual(rf.RACE_START_UTC, pd.Timestamp('2026-11-08T17:00Z'))
        self.assertEqual(rf.RACE_END_UTC, pd.Timestamp('2026-11-08T18:45Z'))
        # 14:00 local time in São Paulo (UTC-3)
        self.assertEqual(rf.RACE_START_UTC.tz_convert('America/Sao_Paulo').hour, 14)

    def test_url_asks_for_utc_and_both_resolutions(self):
        url = rf.forecast_url(rf.LAT, rf.LON, rf.RACE_START_UTC, rf.RACE_END_UTC)
        self.assertIn('timezone=GMT', url)
        self.assertIn('minutely_15=precipitation', url)
        self.assertIn('hourly=precipitation,precipitation_probability', url)
        self.assertIn('start_date=2026-11-08', url)
        self.assertIn('models=best_match,ecmwf_ifs025,gfs_seamless,icon_seamless', url)

    def test_url_days_reach_the_hour_before_the_start_and_the_value_closing_after_the_end(self):
        late = rf.forecast_url(1.0, 2.0, pd.Timestamp('2026-12-05T22:10Z'), pd.Timestamp('2026-12-05T23:55Z'))
        self.assertIn('start_date=2026-12-05', late)
        self.assertIn('end_date=2026-12-06', late)   # the 00:00 value holds the last hour
        early = rf.forecast_url(1.0, 2.0, pd.Timestamp('2026-12-06T00:30Z'), pd.Timestamp('2026-12-06T02:15Z'))
        self.assertIn('start_date=2026-12-05', early)  # the hour before the start
        self.assertIn('end_date=2026-12-06', early)
        whole = rf.forecast_url(1.0, 2.0, pd.Timestamp('2026-12-06T21:00Z'), pd.Timestamp('2026-12-06T23:00Z'))
        self.assertIn('end_date=2026-12-06', whole)

    def test_values_cover_the_preceding_period(self):
        start, end = rf.RACE_START_UTC, rf.RACE_END_UTC
        # Rain ending at 17:00 fell before the start; the 19:00 hour overlaps 45 of 60 minutes.
        hourly = hourly_series([5.0, 1.0, 0.4], ['2026-11-08T17:00', '2026-11-08T18:00',
                                                 '2026-11-08T19:00'])
        self.assertAlmostEqual(rf.window_rain(hourly, start, end, rf.STEPS['hourly']), 1.3)
        quarters = pd.Series([9.0, 0.1, 0.1],
                             index=pd.to_datetime(['2026-11-08 17:00', '2026-11-08 17:15',
                                                   '2026-11-08 18:45']).tz_localize('UTC'))
        # 17:30..18:30 missing: the window is not covered
        self.assertIsNone(rf.window_rain(quarters, start, end, rf.STEPS['15min']))

    def test_missing_value_in_window_is_not_zero(self):
        hourly = hourly_series([0.0, None, 0.0], ['2026-11-08T17:00', '2026-11-08T18:00',
                                                  '2026-11-08T19:00'])
        self.assertIsNone(rf.window_rain(hourly, rf.RACE_START_UTC, rf.RACE_END_UTC,
                                         rf.STEPS['hourly']))


class TargetRaceTest(unittest.TestCase):
    def setUp(self):
        rows = [dict(EventName='São Paulo Grand Prix', Location='São Paulo', Session5='Race',
                     Session5DateUtc=pd.Timestamp('2026-11-08 17:00')),
                dict(EventName='Las Vegas Grand Prix', Location='Las Vegas', Session5='Race',
                     Session5DateUtc=pd.Timestamp('2026-11-22 04:00')),
                dict(EventName='Moon Grand Prix', Location='Tranquility', Session5='Race',
                     Session5DateUtc=pd.Timestamp('2026-12-20 12:00'))]
        p = patch.object(ad, '_schedule', return_value=pd.DataFrame(rows))
        p.start()
        self.addCleanup(p.stop)

    def test_every_remaining_2026_location_has_coordinates(self):
        # FastF1's 2026 schedule names these Locations; Abu Dhabi's is 'Yas Marina', not 'Yas Island'.
        for location in ('São Paulo', 'Las Vegas', 'Lusail', 'Yas Marina'):
            self.assertIn(location, rf.CIRCUITS)
        rows = [dict(EventName='Abu Dhabi Grand Prix', Location='Yas Marina', Session5='Race',
                     Session5DateUtc=pd.Timestamp('2026-12-06 13:00'))]
        with patch.object(ad, '_schedule', return_value=pd.DataFrame(rows)):
            target = rf.race_window('Abu Dhabi Grand Prix', now='2026-12-01T00:00Z')
        self.assertEqual((target['lat'], target['lon']), rf.CIRCUITS['Yas Marina'])

    def test_the_next_race_is_the_default_with_its_own_window_and_file(self):
        target = rf.race_window(now='2026-11-15T12:00Z')
        self.assertEqual(target['event'], 'Las Vegas Grand Prix')
        self.assertEqual((target['lat'], target['lon']), rf.CIRCUITS['Las Vegas'])
        self.assertEqual(target['race_start'], pd.Timestamp('2026-11-22 04:00', tz='UTC'))
        self.assertEqual(target['race_end'] - target['race_start'], rf.RACE_LENGTH)
        self.assertEqual(rf.output_path('Las Vegas Grand Prix').name, 'forecast_las_vegas_2026.json')
        self.assertEqual(rf.output_path('São Paulo Grand Prix'), rf.OUT_PATH)

    def test_a_circuit_without_coordinates_needs_them_given(self):
        with self.assertRaisesRegex(rf.ForecastError, 'no coordinates'):
            rf.race_window('Moon Grand Prix', now='2026-11-15T12:00Z')
        with self.assertRaisesRegex(rf.ForecastError, 'go together'):
            rf.race_window('Moon Grand Prix', lat=0.67)
        target = rf.race_window('Moon Grand Prix', now='2026-11-15T12:00Z', lat=0.67, lon=23.47)
        self.assertEqual((target['lat'], target['lon']), (0.67, 23.47))
        with self.assertRaisesRegex(rf.ForecastError, 'not on the 2026 schedule'):
            rf.race_window('Mars Grand Prix')
        with self.assertRaisesRegex(rf.ForecastError, 'no 2026 Grand Prix starts after'):
            rf.race_window(now='2027-01-01T00:00Z')

    def test_a_named_race_that_has_started_is_refused(self):
        self.assertEqual(rf.race_window('Las Vegas Grand Prix', now='2026-11-22T03:59Z')['event'],
                         'Las Vegas Grand Prix')
        for now in ('2026-11-22T04:00Z', '2026-11-23T00:00Z'):
            with self.assertRaisesRegex(rf.ForecastError, 'before the race start'):
                rf.race_window('Las Vegas Grand Prix', now=now)

    def test_main_forecasts_the_named_race_and_a_finished_one_is_refused(self):
        seen = {}

        def fetch(lat, lon, start, end):
            seen.update(lat=lat, lon=lon, start=start)
            raise rf.ForecastError('stop before the network')
        # The cache folder is gitignored: a fresh clone has none, so enable_cache is patched here.
        with patch.object(rf, 'fetch_forecast', side_effect=fetch), patch('builtins.print'), \
                patch.object(rf.fastf1.Cache, 'enable_cache') as cache:
            with self.assertRaisesRegex(rf.ForecastError, 'stop before the network'):
                rf.main(['--event', 'Las Vegas Grand Prix', '--dry-run'])
            self.assertEqual((seen['lat'], seen['lon']), rf.CIRCUITS['Las Vegas'])
            cache.assert_called_with(str(ad.CACHE_DIR))
            self.assertEqual(seen['start'], pd.Timestamp('2026-11-22 04:00', tz='UTC'))
            with self.assertRaisesRegex(rf.ForecastError, 'before the race start'):
                rf.main(['--event', 'São Paulo Grand Prix', '--dry-run'])


class ClassifyTest(unittest.TestCase):
    def test_dry_boundary(self):
        self.assertEqual(rf.classify_model(quarter_frame([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.09]))['class'], 'dry')
        result = rf.classify_model(quarter_frame([0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]))
        self.assertEqual((result['class'], result['window_mm']), ('drying', 0.2))

    def test_wet_boundary(self):
        # 0.1 + 0.1 + 0.1 is 0.30000000000000004 in floats; and 0.29 stays below
        self.assertEqual(rf.classify_model(quarter_frame([0.5, 0, 0, 0, 0.1, 0.1, 0.1]))['class'], 'wet')
        self.assertEqual(rf.classify_model(quarter_frame([0.5, 0, 0, 0, 0.1, 0.1, 0.09]))['class'], 'drying')
        # rain only before the last 45 minutes is a drying finish
        self.assertEqual(rf.classify_model(quarter_frame([1.0, 1.0, 1.0, 1.0, 0, 0, 0]))['class'], 'drying')

    def test_rain_just_before_the_start_makes_a_dry_window_a_drying_race(self):
        def frame(before):
            rows = quarter_frame([0.0] * 7)
            stamps = pd.to_datetime(['2026-11-08 16:15', '2026-11-08 16:30', '2026-11-08 16:45',
                                     '2026-11-08 17:00']).tz_localize('UTC')
            for stamp, value in zip(stamps, before):
                rows.loc[rows['time'] == stamp, 'precipitation'] = value
            return rows
        soaked = rf.classify_model(frame([1.0, 1.0, 1.0, 1.0]))
        self.assertEqual((soaked['class'], soaked['window_mm'], soaked['pre_mm']), ('drying', 0.0, 4.0))
        self.assertEqual(rf.classify_model(frame([0.0, 0.0, 0.2, 0.3]))['class'], 'drying')
        self.assertEqual(rf.classify_model(frame([0.0, 0.0, 0.2, 0.2]))['class'], 'dry')
        self.assertEqual(rf.classify_model(frame([0.0] * 4))['pre_mm'], 0.0)
        # a series that starts at the race start says nothing about the hour before
        late = hourly_series([0.0, 0.0], ['2026-11-08T18:00', '2026-11-08T19:00'])
        result = rf.classify_model(late)
        self.assertEqual((result['class'], result['pre_mm']), ('dry', None))

    def test_hourly_series_alone(self):
        result = rf.classify_model(hourly_series([0.0, 0.4, 0.4], ['2026-11-08T17:00',
                                                                   '2026-11-08T18:00', '2026-11-08T19:00']))
        self.assertEqual((result['class'], result['window_mm'], result['last45_mm'], result['source']),
                         ('wet', 0.7, 0.3, 'hourly'))

    def test_light_rain_lost_to_rounding_is_kept_from_hourly(self):
        frame = pd.concat([quarter_frame([0.0] * 7), pd.DataFrame({
            'time': pd.to_datetime(HOURS[1:5]).tz_localize('UTC'), 'model': 'm',
            'resolution': 'hourly', 'precipitation': [0.0, 0.2, 0.2, 0.2],
            'precipitation_probability': 100.0})])
        result = rf.classify_model(frame)
        self.assertEqual((result['class'], result['window_mm'], result['source']),
                         ('drying', 0.35, '15min+hourly'))

    def test_no_coverage_raises(self):
        with self.assertRaises(rf.ForecastError):
            rf.classify_model(hourly_series([1.0], ['2026-11-08T12:00']))


class TidyTest(unittest.TestCase):
    def test_all_null_model_is_dropped(self):
        frame = rf.tidy_forecast(raw_response(hourly={k: v for k, v in TODAY_HOURLY.items()
                                                      if k != 'ukmo_seamless'},
                                              quarters={k: v for k, v in TODAY_QUARTERS.items()
                                                        if k != 'ukmo_seamless'}))
        self.assertNotIn('ukmo_seamless', set(frame['model']))
        self.assertEqual(len(set(frame['model'])), 5)
        self.assertEqual(str(frame['time'].dt.tz), 'UTC')
        self.assertTrue(frame.loc[frame['model'] == 'meteofrance_seamless',
                                  'precipitation_probability'].isna().all())

    def test_single_model_keys_have_no_suffix(self):
        raw = {'hourly': {'time': HOURS, 'precipitation': [0.0] * 6,
                          'precipitation_probability': [5] * 6}}
        frame = rf.tidy_forecast(raw, ['icon_seamless'])
        self.assertEqual(set(frame['model']), {'icon_seamless'})
        self.assertEqual(set(frame['resolution']), {'hourly'})


class WeightsTest(unittest.TestCase):
    def test_today(self):
        result = rf.scenario_weights(rf.tidy_forecast(raw_response()))
        classes = {model: r['class'] for model, r in result['models'].items()}
        self.assertEqual(classes, {'best_match': 'wet', 'ecmwf_ifs025': 'drying',
                                   'gfs_seamless': 'dry', 'icon_seamless': 'dry',
                                   'meteofrance_seamless': 'dry', 'ukmo_seamless': 'wet'})
        weights = result['weights']
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        p = result['blended_probability']
        self.assertGreater(p, 0.6)
        self.assertGreaterEqual(weights['dry'], rf.SHRINK * (1 - p) - 1e-12)
        self.assertIsNone(result['models']['meteofrance_seamless']['probability'])
        for c in rf.CLASSES:
            self.assertAlmostEqual(weights[c], (1 - rf.SHRINK) * result['shares'][c]
                                   + rf.SHRINK * result['prior'][c])

    def test_all_dry_gives_dry_near_one(self):
        dry_hourly = {m: ([0.0] * 6, [2] * 6) for m in MODELS}
        dry_quarters = {m: [0.0] * 21 for m in MODELS}
        weights = rf.scenario_weights(rf.tidy_forecast(raw_response(dry_hourly, dry_quarters)))['weights']
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertGreater(weights['dry'], 0.99)
        self.assertAlmostEqual(weights['drying'], weights['wet'])

    def test_all_dry_without_probability_is_dry(self):
        dry_hourly = {m: ([0.0] * 6, [None] * 6) for m in MODELS}
        dry_quarters = {m: [0.0] * 21 for m in MODELS}
        weights = rf.scenario_weights(rf.tidy_forecast(raw_response(dry_hourly, dry_quarters)))['weights']
        self.assertEqual(weights, {'dry': 1.0, 'drying': 0.0, 'wet': 0.0})

    def test_high_probability_keeps_some_rain_when_models_are_dry(self):
        dry_hourly = {m: ([0.0] * 6, [90] * 6) for m in MODELS}
        dry_quarters = {m: [0.0] * 21 for m in MODELS}
        weights = rf.scenario_weights(rf.tidy_forecast(raw_response(dry_hourly, dry_quarters)))['weights']
        self.assertAlmostEqual(weights['dry'], 1 - rf.SHRINK * 0.9)
        self.assertAlmostEqual(sum(weights.values()), 1.0)

    def test_no_models_raises(self):
        with self.assertRaises(rf.ForecastError):
            rf.scenario_weights(rf.tidy_forecast({}))


class SaveTest(unittest.TestCase):
    def setUp(self):
        pacing = patch.object(ad, 'REQUEST_GAP', 0)
        pacing.start()
        self.addCleanup(pacing.stop)

    def test_save_writes_document(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(ad, 'get_json', return_value=raw_response()) as get_json:
            path = Path(tmp) / 'forecast.json'
            rf.save_forecast(path, now=pd.Timestamp('2026-11-08 15:30', tz='UTC'))
            saved = json.loads(path.read_text())
        url = get_json.call_args.args[0]
        self.assertTrue(url.startswith('https://api.open-meteo.com/v1/forecast?'))
        self.assertNotIn('openf1', url)
        self.assertEqual(saved['race_window_utc']['start'], '2026-11-08T17:00:00+00:00')
        self.assertEqual(saved['race_window_utc']['end'], '2026-11-08T18:45:00+00:00')
        self.assertTrue(saved['fetched_at'].endswith('+00:00'))
        self.assertEqual(saved['raw']['fetched_at'], saved['fetched_at'])
        self.assertEqual(saved['raw']['response'], raw_response())
        self.assertAlmostEqual(sum(saved['weights'].values()), 1.0)
        self.assertEqual(saved['weight_rule'], rf.WEIGHT_RULE)
        self.assertEqual(set(saved['models']), set(MODELS))
        self.assertEqual((saved['latitude'], saved['longitude']), (rf.LAT, rf.LON))

    def test_refuses_after_race_start(self):
        with patch.object(ad, 'get_json') as get_json:
            with self.assertRaises(rf.ForecastError):
                rf.build_forecast(now=pd.Timestamp('2026-11-08 17:00', tz='UTC'))
        get_json.assert_not_called()

    def test_an_outage_is_not_retried_model_by_model(self):
        with patch.object(ad, 'get_json', side_effect=ad.DownloadError('url: HTTP 503')) as get_json:
            with self.assertRaises(ad.DownloadError):
                rf.fetch_forecast()
        self.assertEqual(get_json.call_count, 1)

    def test_refused_model_list_falls_back_per_model(self):
        def answer(url):
            if 'ukmo' in url or ',' in url.split('models=')[1].split('&')[0]:
                raise ad.DownloadError('HTTP 400')
            model = url.split('models=')[1].split('&')[0]
            hourly, prob = TODAY_HOURLY[model]
            return {'hourly': {'time': HOURS, 'precipitation': hourly,
                               'precipitation_probability': prob},
                    'minutely_15': {'time': QUARTERS, 'precipitation': TODAY_QUARTERS[model]}}
        with patch.object(ad, 'get_json', side_effect=answer):
            frame, raw = rf.fetch_forecast()
        self.assertEqual(set(frame['model']), set(MODELS) - {'ukmo_seamless'})
        self.assertIn('error', raw['per_model']['ukmo_seamless'])


if __name__ == '__main__':
    unittest.main()
