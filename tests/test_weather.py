"""Offline tests for collect_weather: wet and drying rules, temperatures, the target guard."""
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import collect_award_data as ad
import collect_weather as cw

NOW = pd.Timestamp('2026-11-08 08:00', tz='UTC')
TARGET = ('São Paulo Grand Prix', 'São Paulo', frozenset({11412}))

STANDARD = ['Practice 1', 'Practice 2', 'Practice 3', 'Qualifying', 'Race']


def setUpModule():
    pacing = patch.object(ad, 'REQUEST_GAP', 0)
    pacing.start()
    unittest.addModuleCleanup(pacing.stop)
    cw.set_target(*TARGET)


def readings(rain, dry, track=30.0, air=20.0):
    return ([dict(rainfall=1, track_temperature=track, air_temperature=air)] * rain
            + [dict(rainfall=0, track_temperature=track, air_temperature=air)] * dry)


def stint(driver, number, compound, start, end, age=0):
    return dict(driver_number=driver, stint_number=number, compound=compound, lap_start=start, lap_end=end,
                tyre_age_at_start=age)


def event(name, location, starts):
    row = dict(EventName=name, Location=location, EventFormat='conventional')
    for i, (session, start) in enumerate(zip(STANDARD, starts), 1):
        row[f'Session{i}'] = session
        row[f'Session{i}DateUtc'] = pd.Timestamp(start)
    return row


def schedule():
    return pd.DataFrame([
        event('São Paulo Grand Prix', 'São Paulo', ['2026-11-06 14:30', '2026-11-06 18:00', '2026-11-07 14:30',
                                                    '2026-11-07 18:00', '2026-11-08 17:00']),
        event('Mexico City Grand Prix', 'Mexico City', ['2026-10-30 18:30', '2026-10-30 22:00', '2026-10-31 17:30',
                                                        '2026-10-31 21:00', '2026-11-01 20:00']),
    ])


def openf1_sessions():
    rows, key = [], 100
    for _, row in schedule().iterrows():
        for i, name in enumerate(STANDARD, 1):
            key += 1
            rows.append(dict(session_key=11412 if row['Location'] == 'São Paulo' and name == 'Race' else key,
                             session_name=name, year=2026, location=row['Location'], meeting_key=row['Location'],
                             date_start=row[f'Session{i}DateUtc'].strftime('%Y-%m-%dT%H:%M:%S+00:00')))
    return rows


class RulesTest(unittest.TestCase):
    def test_rain_share_and_wet_rule(self):
        self.assertEqual(cw.rain_share(readings(3, 97)), 0.03)
        self.assertFalse(cw.is_wet(0.03, 0.0))   # Miami: a few rain readings are not a wet session
        self.assertTrue(cw.is_wet(106 / 160, 0.0))
        self.assertTrue(cw.is_wet(0.0, 0.25))
        self.assertFalse(cw.is_wet(0.2, 0.2))     # the rule is strictly greater than 0.2
        self.assertFalse(cw.is_wet(None, None))

    def test_wet_tyre_share_counts_stint_laps(self):
        stints = [stint(1, 1, 'INTERMEDIATE', 1, 10), stint(1, 2, 'MEDIUM', 11, 40),
                  stint(2, 1, 'WET', 1, 5), stint(2, 2, 'UNKNOWN', 6, 40)]
        self.assertAlmostEqual(cw.wet_tyre_share(stints), 15 / 45, places=4)
        self.assertIsNone(cw.wet_tyre_share([]))

    def test_drying_needs_wet_start_and_slick_finish(self):
        drying = [stint(d, 1, 'INTERMEDIATE', 1, 20) for d in (1, 2, 3)] + \
                 [stint(d, 2, 'MEDIUM', 21, 60) for d in (1, 2, 3)]
        self.assertTrue(cw.is_drying(drying))
        still_wet = [stint(d, 1, 'INTERMEDIATE', 1, 60) for d in (1, 2, 3)]
        self.assertFalse(cw.is_drying(still_wet))
        dry_then_rain = [stint(d, 1, 'SOFT', 1, 20) for d in (1, 2, 3)] + \
                        [stint(d, 2, 'INTERMEDIATE', 21, 60) for d in (1, 2, 3)]
        self.assertFalse(cw.is_drying(dry_then_rain))
        summary = cw.weather_summary(readings(0, 10), drying, scored=True)
        self.assertTrue(summary['Drying'])
        self.assertTrue(summary['RaceWet'])  # 60 of 180 laps on intermediates

    def test_zero_temperatures_are_missing(self):
        weather = readings(0, 3, track=40.0) + readings(0, 2, track=0.0, air=0.0)
        self.assertEqual(cw.temp_median(weather, 'track_temperature'), 40.0)
        self.assertEqual(cw.temp_median(weather, 'air_temperature'), 20.0)
        self.assertIsNone(cw.temp_median(readings(0, 2, track=0.0), 'track_temperature'))

    def test_tyre_at_flags_wet_to_slick_switch(self):
        stints = [stint(1, 1, 'INTERMEDIATE', 1, 20), stint(1, 2, 'SOFT', 21, 60, age=2),
                  stint(4, 1, 'MEDIUM', 1, 60)]
        self.assertEqual(cw.tyre_at(stints, 1, 55), ('SOFT', 37, True))
        self.assertEqual(cw.tyre_at(stints, 1, 10), ('INTERMEDIATE', 10, False))
        self.assertEqual(cw.tyre_at(stints, 4, 55), ('MEDIUM', 55, False))


class GuardTest(unittest.TestCase):
    def test_target_race_is_refused(self):
        with patch.object(ad, 'get_json') as get_json:
            with self.assertRaises(cw.TargetSessionError):
                cw.fetch('weather', dict(session_key=11412, session_name='Race', year=2026, location='São Paulo'))
            # Refused by location even under another key, and for any endpoint.
            with self.assertRaises(cw.TargetSessionError):
                cw.fetch('laps', dict(session_key=1, session_name='Race', year=2026, location='São Paulo'))
            with self.assertRaises(cw.TargetSessionError):
                cw.fetch('stints', dict(session_key=11412, session_name='Qualifying', year=2026))
            get_json.assert_not_called()
        self.assertFalse(cw.is_target(2024, 'Race', 'São Paulo', session_key=9999))
        self.assertFalse(cw.is_target(2026, 'Qualifying', 'São Paulo', session_key=11408))


class UnsetTargetTest(unittest.TestCase):
    def test_nothing_loads_until_a_target_is_set(self):
        self.addCleanup(cw.set_target, *TARGET)
        cw._target.update(event=None, location=None, keys=frozenset(), known=False)
        session = dict(session_key=11500, session_name='Race', year=2026, location='Las Vegas')
        with patch.object(ad, 'get_json') as get_json:
            with self.assertRaises(cw.TargetSessionError):
                cw.fetch('laps', session)
            with self.assertRaises(cw.TargetSessionError):
                cw.fetch('weather', dict(session, session_name='Practice 1'))
            get_json.assert_not_called()
        cw.set_target(None, None)  # the season is over: said so explicitly, nothing is refused
        self.assertFalse(cw.is_target(2026, 'Race', 'Las Vegas'))

    def test_the_module_starts_without_a_target(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('cw_fresh', cw.__file__)
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)
        with self.assertRaises(fresh.TargetSessionError):
            fresh.is_target(2026, 'Race', 'Las Vegas')


class DryReferenceTrustTest(unittest.TestCase):
    RACE = dict(session_key=50, meeting_key=7, session_name='Race', date_start='2025-06-08T13:00:00+00:00')
    FP = dict(session_key=41, meeting_key=7, session_name='Practice 1', date_start='2025-06-06T11:00:00+00:00')

    def reference(self, payload, laps=None):
        def fetch(endpoint, session):
            return payload.get(endpoint, [])
        with patch.object(cw, 'fetch', side_effect=fetch), \
                patch.object(ad, 'build_laps', side_effect=AssertionError('laps were built')) as build:
            if laps is not None:
                build.side_effect = None
                build.return_value = (laps, None)
            return cw.dry_reference(self.RACE, [self.RACE, self.FP])

    def test_a_session_with_no_weather_and_no_stints_is_not_taken_as_dry(self):
        out = self.reference(dict(race_control=[dict(message='x')]))
        self.assertIn('FP1 skipped: no weather readings or stints', ' '.join(map(str, out)))

    def test_a_session_without_race_control_messages_gives_no_reference_lap(self):
        out = self.reference(dict(weather=[dict(rainfall=0, track_temperature=30, air_temperature=20)],
                                  stints=[dict(compound='SOFT', lap_start=1, lap_end=5, driver_number=1)]))
        self.assertIn('no race-control messages', ' '.join(map(str, out)))


class SessionDelayTest(unittest.TestCase):
    def test_a_race_is_planned_only_once_openf1_has_all_of_it(self):
        self.addCleanup(cw.set_target, *TARGET)
        cw.set_target(None, None)
        race = pd.Timestamp('2026-11-01 20:00', tz='UTC')  # Mexico City

        def planned(now):
            with patch.object(ad, '_schedule', return_value=schedule()):
                rows, _ = cw.finished_2026_sessions(now)
            return {(r['EventName'], r['Session']) for r in rows}
        evening = planned(race + ad.SESSION_DELAY + timedelta(hours=1))
        self.assertIn(('Mexico City Grand Prix', 'Q'), evening)
        self.assertNotIn(('Mexico City Grand Prix', 'R'), evening)
        self.assertIn(('Mexico City Grand Prix', 'R'), planned(race + ad.RACE_DELAY))

    def test_main_on_race_day_keeps_the_context_file_instead_of_failing(self):
        self.addCleanup(cw.set_target, *TARGET)
        start = pd.Timestamp('2026-11-22 04:00', tz='UTC')
        written = []
        empty = pd.DataFrame()
        with patch.object(cw, 'next_target', return_value=('Las Vegas Grand Prix', 'Las Vegas')), \
                patch.object(cw, 'target_start', return_value=start), \
                patch.object(cw, 'target_session_keys', return_value=frozenset()), \
                patch.object(ad, 'openf1_sessions', return_value=[]), \
                patch.object(cw, 'session_weather', return_value=(empty, [], [])), \
                patch.object(cw, 'wet_sessions_text', return_value=''), \
                patch.object(cw, 'jolpica_fastest_laps') as season, \
                patch.object(cw, 'race_context', return_value=(empty, [])), \
                patch.object(cw, 'write', side_effect=lambda name, *a, **k: written.append(name) or Path(name)), \
                patch.object(cw.fastf1.Cache, 'enable_cache') as cache, \
                patch('builtins.print'):
            cw.main(['--skip-history'], now=start + timedelta(hours=20))
            cache.assert_called_with(str(ad.CACHE_DIR))
            season.assert_not_called()
            self.assertEqual(written, ['session_weather_2026.json'])
            written.clear()
            cw.main(['--skip-history'], now=start - timedelta(hours=1))
            season.assert_called_once()
            self.assertEqual(written, ['session_weather_2026.json', 'race_fastest_lap_context_2026.json'])

    def test_main_after_the_target_start_keeps_the_wet_history_file(self):
        self.addCleanup(cw.set_target, *TARGET)
        start = pd.Timestamp('2026-11-22 04:00', tz='UTC')
        written = []
        empty = pd.DataFrame()
        history = pd.DataFrame(columns=['Year', 'EventName', 'Category', 'FastestLapSeconds', 'DryRefSeconds',
                                        'Ratio', 'LapNumber', 'Compound'])
        with patch.object(cw, 'next_target', return_value=('Las Vegas Grand Prix', 'Las Vegas')), \
                patch.object(cw, 'target_start', return_value=start), \
                patch.object(cw, 'target_session_keys', return_value=frozenset()), \
                patch.object(ad, 'openf1_sessions', return_value=[]), \
                patch.object(cw, 'session_weather', return_value=(empty, [], [])), \
                patch.object(cw, 'wet_sessions_text', return_value=''), \
                patch.object(cw, 'jolpica_fastest_laps'), \
                patch.object(cw, 'race_context', return_value=(empty, [])), \
                patch.object(cw, 'wet_race_history', return_value=(history, [])) as wet_history, \
                patch.object(cw, 'write', side_effect=lambda name, *a, **k: written.append(name) or Path(name)), \
                patch.object(cw.fastf1.Cache, 'enable_cache'), \
                patch('builtins.print') as printed:
            cw.main([], now=start + timedelta(hours=20))
            wet_history.assert_not_called()
            self.assertNotIn('wet_race_history.json', written)
            self.assertTrue(any('wet_race_history.json is not refreshed' in str(c) for c in printed.call_args_list))
            cw.main([], now=start - timedelta(hours=1))
            self.assertIn('wet_race_history.json', written)

    def test_a_time_without_a_zone_is_utc(self):
        self.assertEqual(cw._utc('2026-11-08 12:00'), pd.Timestamp('2026-11-08 12:00', tz='UTC'))
        self.assertEqual(cw._utc(pd.Timestamp('2026-11-08 07:00', tz='America/New_York')),
                         pd.Timestamp('2026-11-08 12:00', tz='UTC'))

    def test_wet_history_leaves_out_the_running_season_once_the_target_has_started(self):
        self.addCleanup(cw.set_target, *TARGET)
        start = pd.Timestamp('2026-11-22 04:00', tz='UTC')
        cw.set_target('Las Vegas Grand Prix', 'Las Vegas', start=start)
        with patch.object(cw, 'jolpica_fastest_laps') as season, patch.object(ad, 'openf1_sessions') as sessions:
            rows, skipped = cw.wet_race_history(start + timedelta(hours=20), years=(2026,))
        season.assert_not_called()
        sessions.assert_not_called()
        self.assertTrue(any('2026: Las Vegas Grand Prix has started' in s for s in skipped))

    def test_the_guard_refuses_a_race_at_the_targets_start_whatever_its_key_or_location(self):
        self.addCleanup(cw.set_target, *TARGET)
        start = pd.Timestamp('2026-11-22 04:00', tz='UTC')
        cw.set_target('Las Vegas Grand Prix', 'Las Vegas', session_keys=(), start=start)  # OpenF1 had no key yet
        unknown = dict(session_key=99999, session_name='Race', location='Paradise', year=2026,
                       date_start=(start + timedelta(minutes=5)).isoformat())
        with self.assertRaises(cw.TargetSessionError):
            cw.guard(unknown)
        cw.guard(dict(unknown, date_start=(start - timedelta(days=14)).isoformat()))  # an earlier race
        cw.guard(dict(unknown, session_name='Qualifying', date_start=(start - timedelta(days=1)).isoformat()))

    def test_the_season_document_is_not_fetched_once_the_target_has_started(self):
        self.addCleanup(cw.set_target, *TARGET)
        cw.set_target('Las Vegas Grand Prix', 'Las Vegas', start='2026-11-22T04:00:00Z')
        empty = dict(MRData=dict(RaceTable=dict(Races=[])))
        with patch.object(ad, 'get_json', return_value=empty) as get_json:
            with self.assertRaises(cw.TargetSessionError):
                cw.jolpica_fastest_laps(2026, now='2026-11-22T04:00:00Z')
            get_json.assert_not_called()
            cw.jolpica_fastest_laps(2026, now='2026-11-22T03:59:00Z')
            self.assertEqual(get_json.call_count, 1)

    def test_the_targets_own_fastest_lap_is_dropped_from_the_season_document(self):
        self.addCleanup(cw.set_target, *TARGET)

        def race(name, date, time, code):
            return dict(date=date, time=time, raceName=name, Results=[dict(
                number='1', Driver=dict(code=code), FastestLap=dict(lap='60', Time=dict(time='1:11.000')))])
        document = dict(MRData=dict(RaceTable=dict(Races=[
            race('Mexico City Grand Prix', '2026-11-01', '20:00:00Z', 'AAA'),
            race('São Paulo Grand Prix', '2026-11-08', '17:00:00Z', 'BBB'),
            race('Renamed Las Vegas Race', '2026-11-21', '04:00:00Z', 'CCC')])))  # dated a day off
        with patch.object(ad, 'get_json', return_value=document):
            cw.set_target('São Paulo Grand Prix', 'São Paulo')
            self.assertEqual([r['Driver'] for r in cw.jolpica_fastest_laps(2026)], ['AAA', 'CCC'])
            cw.set_target('Las Vegas Grand Prix', 'Las Vegas', start='2026-11-22T04:00:00Z')
            self.assertEqual([r['Driver'] for r in cw.jolpica_fastest_laps(2026)], ['AAA', 'BBB'])
            cw.set_target(None, None)
            self.assertEqual(len(cw.jolpica_fastest_laps(2026)), 3)
            cw._target.update(known=False)
            with self.assertRaises(cw.TargetSessionError):
                cw.jolpica_fastest_laps(2026)

    def test_a_finished_seasons_fastest_laps_are_downloaded_once(self):
        document = dict(MRData=dict(RaceTable=dict(Races=[dict(
            date='2024-11-03', time='15:30:00Z', raceName='São Paulo Grand Prix',
            Results=[dict(number='1', Driver=dict(code='VER'), FastestLap=dict(lap='67', Time=dict(time='1:20.472')))])])))
        with tempfile.TemporaryDirectory() as tmp, patch.object(cw, 'JOLPICA_CACHE', Path(tmp)), \
                patch.object(ad, 'get_json', return_value=document) as get_json:
            first = cw.jolpica_fastest_laps(2024)
            self.assertEqual(cw.jolpica_fastest_laps(2024), first)
            self.assertEqual(get_json.call_count, 1)
            cw.jolpica_fastest_laps(cw.YEAR)
            cw.jolpica_fastest_laps(cw.YEAR)
            self.assertEqual(get_json.call_count, 3)  # the running season is always asked again
        self.assertEqual((first[0]['Driver'], first[0]['LapNumber']), ('VER', 67))
        self.assertAlmostEqual(first[0]['Seconds'], 80.472)


class MovingTargetTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(cw.set_target, *TARGET)
        p = patch.object(ad, '_schedule', return_value=schedule())
        p.start()
        self.addCleanup(p.stop)

    def test_the_target_is_the_next_race_that_has_not_finished(self):
        rows = sorted((row for _, row in schedule().iterrows()), key=lambda row: ad._slot_start(row, 'Race'))
        first, last = rows[0], rows[-1]
        start = ad._slot_start(last, 'Race')
        self.assertEqual(cw.next_target(start - timedelta(days=1)), (last['EventName'], last['Location']))
        # Still the target while the race is running or only just over.
        self.assertEqual(cw.next_target(start + timedelta(hours=1))[0], last['EventName'])
        self.assertEqual(cw.next_target(start + ad.RACE_DELAY + timedelta(hours=1)), (None, None))
        self.assertEqual(cw.next_target(ad._slot_start(first, 'Race') - timedelta(days=1))[0], first['EventName'])

    def test_a_new_target_is_refused_and_the_old_one_is_released(self):
        cw.set_target('Las Vegas Grand Prix', 'Las Vegas')
        vegas = dict(session_key=5, session_name='Race', year=2026, location='Las Vegas')
        with patch.object(ad, 'get_json') as get_json:
            with self.assertRaises(cw.TargetSessionError):
                cw.fetch('weather', vegas)
            get_json.assert_not_called()
        self.assertTrue(cw.is_target(2026, 'Race', event='Las Vegas Grand Prix'))
        self.assertFalse(cw.is_target(2026, 'Qualifying', 'Las Vegas'))
        # São Paulo has finished and is training data now.
        self.assertFalse(cw.is_target(2026, 'Race', 'São Paulo', session_key=11412))
        cw.guard(dict(session_key=11412, session_name='Race', year=2026, location='São Paulo'))

    def test_no_target_refuses_nothing_and_a_missing_location_matches_nothing(self):
        cw.set_target(None, None)
        self.assertFalse(cw.is_target(2026, 'Race', None, None))
        self.assertFalse(cw.is_target(2026, 'Race', 'São Paulo', 'São Paulo Grand Prix'))


class TargetKeyTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(cw.set_target, *TARGET)
        p = patch.object(ad, '_schedule', return_value=schedule())
        p.start()
        self.addCleanup(p.stop)

    def test_the_target_is_found_by_start_time_when_the_sources_spell_the_venue_differently(self):
        sessions = [dict(s, location='Interlagos') if s['location'] == 'São Paulo' else s for s in openf1_sessions()]
        keys = cw.target_session_keys('São Paulo Grand Prix', sessions)
        self.assertEqual(keys, frozenset({11412}))
        cw.set_target('São Paulo Grand Prix', 'São Paulo', keys)
        race = next(s for s in sessions if s['session_key'] == 11412)
        self.assertEqual(race['location'], 'Interlagos')
        with patch.object(ad, 'get_json') as get_json:
            with self.assertRaises(cw.TargetSessionError):
                cw.fetch('weather', race)
            get_json.assert_not_called()
        # Only the race: the weekend's other sessions and the other race keep their keys out.
        self.assertEqual(cw.target_session_keys('Mexico City Grand Prix', sessions) & keys, frozenset())
        with self.assertRaisesRegex(ValueError, 'schedule'):
            cw.target_session_keys('Nowhere Grand Prix', sessions)

    def test_a_fastest_lap_without_a_lap_number_has_no_tyre(self):
        stints = [stint(1, 1, 'MEDIUM', 1, 20)]
        self.assertEqual(cw.tyre_at(stints, 1, None), (None, None, False))

    def test_the_summary_survives_a_season_with_no_finished_session(self):
        self.assertEqual(cw.wet_sessions_text(pd.DataFrame()), 'no wet sessions')
        dry = pd.DataFrame([dict(EventName='A', Session='Q', RainShare=0.0, WetTyreShare=0.0, Drying=None, Wet=False)])
        self.assertEqual(cw.wet_sessions_text(dry), 'no wet sessions')
        self.assertIn('A', cw.wet_sessions_text(dry.assign(Wet=True)))


class SessionWeatherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, value in (('WEATHER_DIR', Path(tmp.name) / 'weather'), ('OPENF1_DIR', Path(tmp.name))):
            p = patch.object(cw, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(ad, '_schedule', return_value=schedule())
        p.start()
        self.addCleanup(p.stop)

    def fake_get(self, mexico_fp2_missing=True):
        requested = []

        def get_json(url, missing=None):
            requested.append(url)
            key = int(url.rsplit('=', 1)[1])
            self.assertNotEqual(key, 11412)
            if mexico_fp2_missing and key == 107:  # Mexico FP2: OpenF1 answers 404
                return missing
            if '/weather' in url:
                return readings(1, 9)
            return [stint(1, 1, 'MEDIUM', 1, 20)]
        return get_json, requested

    def test_rows_sorted_target_skipped_and_404_skipped(self):
        get_json, requested = self.fake_get()
        with patch.object(ad, 'get_json', side_effect=get_json):
            frame, matched, skipped = cw.session_weather(NOW, openf1_sessions())
        self.assertTrue(frame['SessionStartUtc'].is_monotonic_increasing)
        self.assertEqual(frame['EventName'].iloc[0], 'Mexico City Grand Prix')
        self.assertNotIn(11412, set(frame['SessionKey']))
        self.assertFalse(any('11412' in url for url in requested))
        self.assertTrue(any('target race' in s for s in skipped))
        self.assertTrue(any('Mexico City Grand Prix FP2' in s and '404' in s for s in skipped))
        # 4 Mexico sessions (FP2 missing) and São Paulo FP1-Q; the race is left out.
        self.assertEqual(len(frame), 8)
        self.assertEqual(list(frame[frame['EventName'].str.startswith('São')]['Session']), ['FP1', 'FP2', 'FP3', 'Q'])
        race = frame[frame['Session'] == 'R'].iloc[0]
        self.assertFalse(race['RaceWet'])
        self.assertTrue(pd.isna(frame[frame['Session'] == 'Q'].iloc[0]['RaceWet']))

    def test_history_never_loads_target_race(self):
        sessions = openf1_sessions()
        later = pd.Timestamp('2026-11-12', tz='UTC')  # even after the race
        get_json, requested = self.fake_get(mexico_fp2_missing=False)
        with patch.object(ad, 'get_json', side_effect=get_json), \
                patch.object(cw, 'jolpica_fastest_laps', return_value=[]):
            frame, skipped = cw.wet_race_history(later, years=(2026,), sessions_by_year={2026: sessions})
        self.assertTrue(frame.empty)  # Mexico was dry and is not Interlagos
        self.assertTrue(any('target race' in s for s in skipped))
        self.assertFalse(any(url.endswith('=11412') for url in requested))


if __name__ == '__main__':
    unittest.main()
