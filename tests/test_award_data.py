"""Offline tests for collecting fastest-lap and DHL pit-stop data."""
import http.client
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import fastf1
import pandas as pd

import collect_award_data as ad

NOW = pd.Timestamp('2026-11-08 00:00', tz='UTC')
STANDARD = ['Practice 1', 'Practice 2', 'Practice 3', 'Qualifying', 'Race']
SPRINT = ['Practice 1', 'Sprint Qualifying', 'Sprint', 'Qualifying', 'Race']


def setUpModule():
    pacing = patch.object(ad, 'REQUEST_GAP', 0)
    pacing.start()
    unittest.addModuleCleanup(pacing.stop)


def event(name, names, starts, fmt='conventional'):
    row = dict(EventName=name, EventFormat=fmt)
    for i, (session, start) in enumerate(zip(names, starts), 1):
        row[f'Session{i}'] = session
        row[f'Session{i}DateUtc'] = pd.Timestamp(start)
    return row


def schedule():
    return pd.DataFrame([
        event('Mexico City Grand Prix', STANDARD, ['2026-10-30 18:30', '2026-10-30 22:00', '2026-10-31 17:30',
                                                   '2026-10-31 21:00', '2026-11-01 20:00']),
        event('Singapore Grand Prix', SPRINT, ['2026-10-09 09:30', '2026-10-09 13:30', '2026-10-10 09:00',
                                               '2026-10-10 13:00', '2026-10-11 12:00'], 'sprint_qualifying'),
        # Race 22 hours ago: too recent for race results.
        event('Late Grand Prix', STANDARD, ['2026-11-05 10:00', '2026-11-05 14:00', '2026-11-06 10:00',
                                            '2026-11-06 14:00', '2026-11-07 02:00']),
        # Upcoming weekend: practice and qualifying done, race tomorrow.
        event('São Paulo Grand Prix', STANDARD, ['2026-11-06 14:30', '2026-11-06 18:00', '2026-11-07 14:30',
                                                 '2026-11-07 18:00', '2026-11-08 17:00']),
        event('Las Vegas Grand Prix', STANDARD, ['2026-11-20 00:30', '2026-11-20 04:00', '2026-11-21 00:30',
                                                 '2026-11-21 04:00', '2026-11-22 04:00']),
    ])


# ---------------------------------------------------------------------------------------------
# OpenF1 fixtures

T0 = pd.Timestamp('2026-11-01 20:00', tz='UTC')
DRIVERS = [dict(driver_number=3, name_acronym='VER', team_name='Red Bull Racing'),
           dict(driver_number=44, name_acronym='HAM', team_name='Ferrari'),
           dict(driver_number=63, name_acronym='RUS', team_name='Mercedes')]


def at(seconds, start=T0):
    return start + pd.Timedelta(seconds, unit='s')


def driver_laps(number, times, start=T0, pit_out=(), no_sectors=()):
    """OpenF1 laps for one driver, back to back from `start`; None is an untimed lap of 90 s."""
    rows, begin = [], start
    for lap, seconds in enumerate(times, 1):
        sector = None if seconds is None or lap in no_sectors else seconds / 3
        rows.append(dict(driver_number=number, lap_number=lap, date_start=begin.isoformat(), lap_duration=seconds,
                         is_pit_out_lap=lap in pit_out, duration_sector_1=sector, duration_sector_2=sector,
                         duration_sector_3=sector))
        begin += pd.Timedelta(seconds or 90, unit='s')
    return rows


def message(text, when, **fields):
    return dict(dict(category='Other', flag=None, scope=None), date=when.isoformat(), message=text, **fields)


def green(start=T0):
    return message('GREEN LIGHT - PIT EXIT OPEN', at(-600, start), category='Flag', flag='GREEN', scope='Track')


def openf1(laps, messages=None, stints=()):
    return dict(drivers=DRIVERS, laps=laps, stints=list(stints),
                race_control=[green()] if messages is None else list(messages))


def openf1_session(key, name, start, hours=2):
    start = pd.Timestamp(start, tz='UTC') if not isinstance(start, pd.Timestamp) else start
    return dict(session_key=key, session_name=name, date_start=start.isoformat(),
                date_end=(start + pd.Timedelta(hours, unit='h')).isoformat(), is_cancelled=False)


def session_data(start=T0):
    """VER 81.0, 80.5; HAM 80.2 (deleted), 80.6; RUS untimed, 80.9."""
    laps = (driver_laps(3, [81.0, 80.5], start) + driver_laps(44, [80.2, 80.6], start)
            + driver_laps(63, [None, 80.9], start))
    messages = [green(start), message('CAR 44 (HAM) TIME 1:20.200 DELETED - TRACK LIMITS AT TURN 1 LAP 1 14:03:20',
                                      at(200, start))]
    return openf1(laps, messages)


RACE = pd.Series(dict(EventName='Mexico City Grand Prix', RaceStartUtc=T0))
RACE_SESSION = openf1_session(11404, 'Race', T0)
FP2_START = pd.Timestamp('2026-10-30 22:00', tz='UTC')
FP2 = pd.Series(dict(EventName='Mexico City Grand Prix', RaceStartUtc=T0, Session='FP2', SessionStartUtc=FP2_START))
WEEKEND_SESSIONS = [openf1_session(11398, 'Practice 2', FP2_START, 1),
                    openf1_session(11400, 'Qualifying', FP2_START + pd.Timedelta(23, unit='h'), 1), RACE_SESSION]


def fake_fetch(data, fetched=None):
    def fetch(endpoint, key, cache_dir=None, refresh=False):
        if fetched is not None:
            fetched.append(key)
        return (data[key] if isinstance(data, dict) and key in data else data)[endpoint]
    return patch.object(ad, 'fetch_openf1', side_effect=fetch)


class ScheduleTest(unittest.TestCase):
    def test_completed_races_are_grands_prix_at_least_48_hours_old(self):
        with patch.object(fastf1, 'get_event_schedule', return_value=schedule()) as get:
            races = ad.completed_races(2026, NOW)
        get.assert_called_once_with(2026, include_testing=False)
        self.assertEqual(list(races['EventName']), ['Mexico City Grand Prix', 'Singapore Grand Prix'])
        self.assertEqual(races['RaceStartUtc'].iloc[1], pd.Timestamp('2026-10-11 12:00', tz='UTC'))

    def test_finished_sessions_map_names_to_codes_and_never_include_races_or_sprints(self):
        with patch.object(fastf1, 'get_event_schedule', return_value=schedule()) as get:
            sessions = ad.finished_sessions(2026, NOW)
        get.assert_called_once_with(2026, include_testing=False)
        by_event = sessions.groupby('EventName', sort=False)['Session'].apply(list).to_dict()
        self.assertEqual(by_event['Singapore Grand Prix'], ['FP1', 'SQ', 'Q'])
        self.assertEqual(by_event['Mexico City Grand Prix'], ['FP1', 'FP2', 'FP3', 'Q'])
        self.assertEqual(by_event['São Paulo Grand Prix'], ['FP1', 'FP2', 'FP3', 'Q'])
        self.assertNotIn('Las Vegas Grand Prix', by_event)
        self.assertTrue(set(sessions['Session']) <= set(ad.WEEKEND_SESSIONS))
        self.assertFalse({'R', 'S'} & set(sessions['Session']))
        sao = sessions[sessions['EventName'] == 'São Paulo Grand Prix'].iloc[0]
        self.assertEqual(sao['RaceStartUtc'], pd.Timestamp('2026-11-08 17:00', tz='UTC'))

    def test_a_session_under_three_hours_old_is_left_out(self):
        with patch.object(fastf1, 'get_event_schedule', return_value=schedule()):
            sessions = ad.finished_sessions(2026, pd.Timestamp('2026-11-07 20:00', tz='UTC'))
        sao = sessions[sessions['EventName'] == 'São Paulo Grand Prix']
        self.assertEqual(list(sao['Session']), ['FP1', 'FP2', 'FP3'])


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def http_error(code, retry_after=None):
    headers = {'Retry-After': retry_after} if retry_after else {}
    return urllib.error.HTTPError('https://example', code, 'error', headers, None)


class GetJsonTest(unittest.TestCase):
    def test_a_404_is_missing_data_only_when_asked(self):
        with patch('urllib.request.urlopen', side_effect=http_error(404)):
            self.assertEqual(ad.get_json('https://example', missing=[]), [])
            with self.assertRaisesRegex(ad.DownloadError, '404'):
                ad.get_json('https://example')

    def test_retries_a_rate_limit_then_succeeds(self):
        answers = [http_error(429, '7'), Response(b'[1]')]
        with patch('urllib.request.urlopen', side_effect=answers) as urlopen, patch.object(ad.time, 'sleep') as sleep:
            self.assertEqual(ad.get_json('https://example'), [1])
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_with(7.0)

    def test_gives_up_after_the_retries(self):
        with patch('urllib.request.urlopen', side_effect=http_error(503)) as urlopen, \
                patch.object(ad.time, 'sleep'), self.assertRaisesRegex(ad.DownloadError, '503'):
            ad.get_json('https://example')
        self.assertEqual(urlopen.call_count, ad.RETRIES + 1)

    def test_a_network_failure_is_retried_then_a_download_error(self):
        with patch('urllib.request.urlopen', side_effect=urllib.error.URLError('offline')) as urlopen, \
                patch.object(ad.time, 'sleep'), self.assertRaises(ad.DownloadError):
            ad.get_json('https://example')
        self.assertEqual(urlopen.call_count, ad.RETRIES + 1)
        self.assertFalse(issubclass(ad.DownloadError, ad.DATA_ERRORS))

    def test_a_cut_short_read_or_timeout_is_retried(self):
        for failure in (http.client.IncompleteRead(b'[1'), ConnectionResetError(), TimeoutError()):
            broken = Response(b'')
            broken.read = lambda *a, failure=failure: (_ for _ in ()).throw(failure)
            with patch('urllib.request.urlopen', side_effect=[broken, Response(b'[1]')]), \
                    patch.object(ad.time, 'sleep'):
                self.assertEqual(ad.get_json('https://example'), [1], failure)

    def test_an_answer_that_is_not_utf8_json_is_a_download_error(self):
        for body in (b'\xff\xfe', b'<html>'):
            with patch('urllib.request.urlopen', return_value=Response(body)), self.assertRaises(ad.DownloadError):
                ad.get_json('https://example')

    def test_a_long_retry_after_is_capped(self):
        with patch('urllib.request.urlopen', side_effect=[http_error(429, '86400'), Response(b'[]')]), \
                patch.object(ad.time, 'sleep') as sleep:
            ad.get_json('https://example')
        sleep.assert_called_with(ad.MAX_RETRY_WAIT)

    def test_paces_requests(self):
        with patch.object(ad, 'REQUEST_GAP', 1.0), patch.object(ad.time, 'sleep') as sleep, \
                patch('urllib.request.urlopen', side_effect=lambda *a, **k: Response(b'[]')):
            ad.get_json('https://example')
            ad.get_json('https://example')
        self.assertGreater(sleep.call_args[0][0], 0.5)


class FetchOpenF1Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name)

    def test_caches_rows_and_reads_them_back(self):
        with patch.object(ad, 'get_json', return_value=[dict(lap_number=1)]) as get:
            ad.fetch_openf1('laps', 11404, self.cache)
            self.assertEqual(ad.fetch_openf1('laps', 11404, self.cache), [dict(lap_number=1)])
        get.assert_called_once_with('https://api.openf1.org/v1/laps?session_key=11404', missing=[])
        with patch.object(ad, 'get_json', return_value=[]) as get:
            ad.fetch_openf1('laps', 11404, self.cache, refresh=True)
        get.assert_called_once()

    def test_does_not_cache_an_empty_answer(self):
        with patch.object(ad, 'get_json', return_value=[]):
            self.assertEqual(ad.fetch_openf1('race_control', 11404, self.cache), [])
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_an_answer_that_is_not_a_list_stops_the_run(self):
        with patch.object(ad, 'get_json', return_value=dict(detail='error')), self.assertRaises(ad.DownloadError):
            ad.fetch_openf1('laps', 11404, self.cache)

    def test_a_cut_short_cache_file_is_downloaded_again(self):
        (self.cache / 'laps-11404.json').write_text('[{"lap_number": 1}, {"lap_')
        with patch.object(ad, 'get_json', return_value=[dict(lap_number=1)]) as get:
            self.assertEqual(ad.fetch_openf1('laps', 11404, self.cache), [dict(lap_number=1)])
        get.assert_called_once()
        self.assertEqual(json.loads((self.cache / 'laps-11404.json').read_text()), [dict(lap_number=1)])
        self.assertEqual([p.name for p in self.cache.iterdir()], ['laps-11404.json'])


class MatchSessionTest(unittest.TestCase):
    def test_matches_on_name_and_start(self):
        sessions = [openf1_session(1, 'Qualifying', T0), openf1_session(2, 'Race', T0 - pd.Timedelta(7, unit='D')),
                    openf1_session(3, 'Race', T0 + pd.Timedelta(5, unit='min'))]
        self.assertEqual(ad.match_session(sessions, 'Race', T0)['session_key'], 3)

    def test_needs_exactly_one_session(self):
        cancelled = dict(openf1_session(1, 'Race', T0), is_cancelled=True)
        for sessions in ([], [cancelled], [openf1_session(1, 'Race', T0), openf1_session(2, 'Race', T0)]):
            with self.assertRaises(ValueError):
                ad.match_session(sessions, 'Race', T0)


def accurate(laps):
    return laps.loc[laps['IsAccurate'], 'LapNumber'].tolist()


class BuildLapsTest(unittest.TestCase):
    TEN = [90.0] * 10  # lap k runs from 90(k-1) to 90k seconds after T0

    def build(self, laps, messages=(), race=True, stints=()):
        data = openf1(laps, [green(), *messages], stints)
        return ad.build_laps(data, RACE_SESSION, race)

    def test_a_vsc_and_the_lap_after_it_are_not_accurate(self):
        laps, _ = self.build(driver_laps(3, self.TEN), [
            message('VSC DEPLOYED', at(400), category='SafetyCar'),
            message('VSC ENDING', at(500), category='SafetyCar')])
        self.assertEqual(accurate(laps), [2, 3, 4, 8, 9, 10])  # lap 1 is the race start

    def test_a_red_flag_lasts_until_the_session_restarts(self):
        laps, _ = self.build(driver_laps(3, self.TEN), [
            message('RED FLAG', at(400), category='Flag', flag='RED', scope='Track'),
            message('TRACK CLEAR', at(500), category='Flag', flag='CLEAR', scope='Track'),
            message('SESSION STARTED', at(700), category='SessionStatus')], race=False)
        self.assertEqual(accurate(laps), [1, 2, 3, 4, 10])

    def test_a_safety_car_that_never_ends_covers_the_rest(self):
        laps, _ = self.build(driver_laps(3, self.TEN), [message('SAFETY CAR DEPLOYED', at(400), category='SafetyCar')])
        self.assertEqual(accurate(laps), [2, 3, 4])

    def test_pit_laps_and_laps_without_sectors_are_not_accurate(self):
        laps, _ = self.build(driver_laps(3, [90.0] * 6, pit_out={4}, no_sectors={6}), race=False)
        self.assertEqual(accurate(laps), [1, 2, 5])
        self.assertEqual(laps.loc[laps['Trusted'], 'LapNumber'].tolist(), [1, 2, 3, 5])

    def test_a_lap_whose_sectors_do_not_add_up_is_not_trusted(self):
        # Miami 2026 FP1: a 60.351 s lap whose sectors add up to 202.6 s.
        rows = driver_laps(3, [90.0, 60.351, 90.0])
        rows[1].update(duration_sector_1=69.447, duration_sector_2=37.656, duration_sector_3=95.517)
        laps, _ = self.build(rows, race=False)
        self.assertEqual(laps.loc[laps['Trusted'], 'LapNumber'].tolist(), [1, 3])
        self.assertEqual(accurate(laps), [1, 3])

    def test_an_untimed_lap_under_a_vsc_still_excludes_the_next_lap(self):
        times = [90.0, 90.0, None, 90.0, 90.0, 90.0]  # lap 3 runs 180-270 s
        laps, _ = self.build(driver_laps(3, times), [
            message('VSC DEPLOYED', at(200), category='SafetyCar'),
            message('VSC ENDING', at(250), category='SafetyCar')], race=False)
        self.assertEqual(accurate(laps), [1, 2, 5, 6])

    def test_laps_that_start_after_the_chequered_flag_are_not_accurate(self):
        laps, _ = self.build(driver_laps(3, self.TEN), [
            message('CHEQUERED FLAG', at(400), category='Flag', flag='CHEQUERED', scope='Track')], race=False)
        self.assertEqual(accurate(laps), [1, 2, 3, 4, 5])  # lap 5 started at 360 s and stands
        # Qualifying: the next part starts again.
        laps, _ = self.build(driver_laps(3, self.TEN), [
            message('CHEQUERED FLAG', at(400), category='Flag', flag='CHEQUERED', scope='Track'),
            message('SESSION STARTED', at(600), category='SessionStatus')], race=False)
        self.assertEqual(accurate(laps), [1, 2, 3, 4, 5, 8, 9, 10])

    def test_a_car_missing_from_the_driver_list_is_a_data_error(self):
        for drivers in ([], DRIVERS[1:]):
            data = dict(openf1(driver_laps(3, self.TEN)), drivers=drivers)
            with self.assertRaisesRegex(ValueError, 'no driver for car 3'):
                ad.build_laps(data, RACE_SESSION, True)

    def test_stints_give_compound_and_tyre_life(self):
        stints = [dict(driver_number=3, stint_number=1, lap_start=1, lap_end=3, compound='SOFT', tyre_age_at_start=2),
                  dict(driver_number=3, stint_number=2, lap_start=4, lap_end=None, compound='UNKNOWN',
                       tyre_age_at_start=0)]
        laps, _ = self.build(driver_laps(3, [90.0] * 6), stints=stints)
        self.assertEqual(laps['Stint'].tolist(), [1, 1, 1, 2, 2, 2])
        self.assertEqual(laps['TyreLife'].tolist(), [3, 4, 5, 1, 2, 3])
        self.assertEqual(laps['Compound'].tolist(), ['SOFT'] * 3 + [None] * 3)
        self.assertEqual((laps['Driver'].iloc[0], laps['Team'].iloc[0]), ('VER', 'Red Bull Racing'))
        self.assertEqual(laps['Time'].iloc[1], at(180))

    def test_messages_from_another_session_are_ignored(self):
        day_before = pd.Timedelta(1, unit='D')
        laps, unmatched = self.build(driver_laps(3, self.TEN), [
            message('SAFETY CAR DEPLOYED', at(400) - day_before, category='SafetyCar'),
            message('CAR 3 (VER) TIME 1:30.000 DELETED - TRACK LIMITS AT TURN 1 LAP 2 11:35:28', at(400) - day_before)])
        self.assertEqual(accurate(laps), list(range(2, 11)))
        self.assertFalse(laps['Deleted'].any())
        self.assertEqual(unmatched, [])


class DeletionsTest(unittest.TestCase):
    def build(self, messages, race=True, times=(90.0, 91.0, 90.0, 92.0)):
        laps = driver_laps(3, list(times)) + driver_laps(44, [95.0])
        return ad.build_laps(openf1(laps, [green(), *messages]), RACE_SESSION, race)

    def deleted(self, laps):
        return laps.loc[laps['Deleted'], ['DriverNumber', 'LapNumber']].values.tolist()

    def test_a_timed_deletion_takes_the_latest_lap_that_ended_before_it(self):
        text = 'CAR 3 (VER) TIME 1:30.000 DELETED - TRACK LIMITS AT TURN 4 LAP 3 14:04:31'
        laps, unmatched = self.build([message(text, at(300))])
        self.assertEqual(self.deleted(laps), [['3', 3]])
        self.assertEqual(unmatched, [])
        laps, _ = self.build([message(text, at(120))])
        self.assertEqual(self.deleted(laps), [['3', 1]])

    def test_a_timed_deletion_never_takes_a_lap_that_ended_later(self):
        laps, unmatched = self.build([message('CAR 3 (VER) TIME 1:30.000 DELETED - TRACK LIMITS LAP 1 14:00:30',
                                              at(30))])
        self.assertEqual(self.deleted(laps), [])
        self.assertEqual(len(unmatched), 1)

    def test_a_lap_deletion_uses_the_quoted_lap_one_later_outside_races(self):
        text = 'CAR 3 (VER) LAP DELETED - TRACK LIMITS AT TURN 4 LAP 2 14:03:10 (PIT)'
        laps, _ = self.build([message(text, at(200))], race=True)
        self.assertEqual(self.deleted(laps), [['3', 2]])
        laps, _ = self.build([message(text, at(200))], race=False)
        self.assertEqual(self.deleted(laps), [['3', 1]])

    def test_a_reinstated_lap_is_not_deleted_or_reported(self):
        laps, unmatched = self.build([
            message('CAR 3 (VER) TIME 1:31.000 DELETED - TRACK LIMITS AT TURN 4 LAP 2 14:03:10', at(200)),
            message('CAR 3 (VER) TIME 1:31.000 REINSTATED', at(600))])
        self.assertEqual(self.deleted(laps), [])
        self.assertEqual(unmatched, [])

    def test_will_be_reinstated_undoes_a_deletion_by_time_or_lap(self):
        deletion = message('CAR 3 (VER) TIME 1:31.000 DELETED - TRACK LIMITS AT TURN 1 LAP 2 15:04:42', at(200))
        for text in ('CAR 3 (VER) TIME 1:31.000 WILL BE REINSTATED', 'CAR 3 (VER) LAP 2 WILL BE REINSTATED'):
            laps, unmatched = self.build([deletion, message(text, at(250))])
            self.assertEqual(self.deleted(laps), [], text)
            self.assertEqual(unmatched, [])

    def test_a_pit_out_lap_ends_when_the_next_lap_starts(self):
        # OpenF1 starts a pit-out lap's clock in the garage, so its start plus duration runs late.
        laps = driver_laps(3, [400.0, 90.0], pit_out=(1,))
        laps[1]['date_start'] = at(120).isoformat()
        text = 'CAR 3 (VER) TIME 6:40.000 DELETED - TRACK LIMITS AT TURN 17 LAP 2 12:24:18'
        built, unmatched = ad.build_laps(openf1(laps, [green(), message(text, at(150))]), RACE_SESSION, False)
        self.assertEqual(self.deleted(built), [['3', 1]])
        self.assertEqual(unmatched, [])

    def test_a_driver_code_identifies_the_car(self):
        text = 'CAR VER TIME 1:31.000 DELETED - TRACK LIMITS AT TURN 14 (NEXT LAP) (Q1)'
        laps, unmatched = self.build([message(text, at(900))], race=False)
        self.assertEqual(self.deleted(laps), [['3', 2]])
        self.assertEqual(unmatched, [])

    def test_a_deletion_without_time_or_lap_takes_the_lap_in_progress(self):
        # Austria 2026 Q: post-flag double-yellow deletions hit the cool-down lap, not the last timed lap.
        text = 'CAR 3 (VER) LAP DELETED - DOUBLE YELLOW AT TURN 9'
        laps, unmatched = self.build([message(text, at(300))])
        self.assertEqual(self.deleted(laps), [['3', 4]])
        self.assertEqual(unmatched, [])
        laps, _ = self.build([message(text, at(900))], times=(90.0, 91.0, 90.0, None))
        self.assertEqual(self.deleted(laps), [['3', 4]])
        self.assertEqual(laps[~laps['Deleted']]['LapTime'].min(), pd.Timedelta(90, unit='s'))

    def test_a_next_lap_pit_deletion_changes_nothing_and_is_not_reported(self):
        laps, unmatched = self.build([
            message('CAR 3 (VER) LAP DELETED - TRACK LIMITS AT TURN 20 (NEXT LAP PIT)', at(300)),
            message('CAR VER TIME DELETED - TRACK LIMITS AT TURN 14 (NEXT LAP PIT) (Q2)', at(300))], race=False)
        self.assertEqual(self.deleted(laps), [])
        self.assertEqual(unmatched, [])

    def test_reports_deletions_that_match_no_lap(self):
        _, unmatched = self.build([
            message('CAR 44 (HAM) LAP DELETED - TRACK LIMITS AT TURN 4 LAP 12 15:04:03', at(300)),
            message('CAR 3 (VER) TIME 1:10.000 DELETED - TRACK LIMITS AT TURN 1 LAP 3 15:00:00', at(300))])
        self.assertEqual([(u['DriverNumber'], u['LapNumber']) for u in unmatched], [('44', 12), ('3', 3)])


class FastestLapsTest(unittest.TestCase):
    def run_race(self, data, sessions=(RACE_SESSION,)):
        fetched = []
        with fake_fetch(data, fetched):
            result = ad.fastest_laps(2026, RACE, list(sessions))
        self.assertEqual(set(fetched), {11404})
        return result

    def test_drops_deleted_and_untimed_laps(self):
        rows, unmatched = self.run_race(session_data())
        best = rows.set_index('Driver')
        self.assertEqual(best.loc['HAM', 'BestLapSeconds'], 80.6)
        self.assertEqual(best.loc['RUS', 'BestLapSeconds'], 80.9)
        self.assertEqual(best.loc['HAM', 'Team'], 'Ferrari')
        self.assertEqual(rows.loc[rows['IsFastest'], 'Driver'].tolist(), ['VER'])
        self.assertEqual(best.loc['VER', 'LapsCompleted'], 2)
        self.assertEqual(unmatched, [])

    def test_laps_completed_leaves_out_the_lap_a_car_stopped_on(self):
        # OpenF1 adds an untimed lap for the one a car retires on (China 2026, VER lap 46).
        data = openf1(driver_laps(3, [81.0, 80.5, None]) + driver_laps(44, [80.2, 80.6, 80.7]))
        best = self.run_race(data)[0].set_index('Driver')
        self.assertEqual(best.loc['VER', 'LapsCompleted'], 2)
        self.assertEqual(best.loc['HAM', 'LapsCompleted'], 3)

    def test_an_untrusted_lap_is_never_the_fastest(self):
        laps = driver_laps(3, [81.0, 60.4]) + driver_laps(44, [80.6, 80.4, 79.0], no_sectors={3})
        laps[1].update(duration_sector_1=69.4, duration_sector_2=37.7, duration_sector_3=95.5)
        rows, _ = self.run_race(openf1(laps))
        best = rows.set_index('Driver')
        self.assertEqual(rows.loc[rows['IsFastest'], 'Driver'].tolist(), ['HAM'])
        self.assertEqual((best.loc['HAM', 'BestLapSeconds'], best.loc['VER', 'BestLapSeconds']), (80.4, 81.0))

    def test_ties_go_to_the_lap_that_ended_first(self):
        data = openf1(driver_laps(3, [80.0], at(10)) + driver_laps(44, [80.0], T0))
        rows, _ = self.run_race(data)
        self.assertEqual(rows.loc[rows['IsFastest'], 'Driver'].tolist(), ['HAM'])

    def test_a_race_without_race_control_stops_the_run(self):
        with self.assertRaises(ad.MissingMessagesError):
            self.run_race(openf1(session_data()['laps'], messages=[]))
        self.assertFalse(issubclass(ad.MissingMessagesError, ad.DATA_ERRORS))

    def test_no_valid_lap_is_a_data_error(self):
        with self.assertRaisesRegex(ValueError, 'no valid'):
            self.run_race(openf1(driver_laps(3, [None])))

    def test_a_race_missing_from_openf1_is_a_data_error(self):
        with fake_fetch(session_data()) as fetch, self.assertRaises(ValueError):
            ad.fastest_laps(2026, RACE, [openf1_session(1, 'Qualifying', T0)])
        fetch.assert_not_called()


class LongRunTest(unittest.TestCase):
    def stint(self, times, stint=1, accurate=None):
        rows = []
        for i, seconds in enumerate(times):
            rows.append(dict(Driver='VER', LapNumber=i + 1, LapTime=pd.Timedelta(seconds, unit='s'), Deleted=False,
                             Trusted=True, IsAccurate=True if accurate is None else accurate[i], Stint=float(stint),
                             TyreLife=float(i + 1), Compound='MEDIUM'))
        return pd.DataFrame(rows)

    def test_a_stint_of_mostly_cool_down_laps_is_not_a_long_run(self):
        # Singapore 2026 FP1, BOR: one push lap, then cool-down laps that set the stint's median.
        times = [94.7, 153.2, 155.1, 151.1, 153.3, 152.0]
        self.assertTrue(all(v is None for v in ad.long_run(self.stint(times)).values()))
        result = ad.long_run(self.stint([94.7, 153.2, 99.0, 99.2, 99.4, 99.6, 99.8, 152.0]))
        self.assertEqual((result['LongRunLaps'], result['LongRunMedianSeconds']), (6, 99.3))

    def test_the_cool_down_limit_uses_the_best_trusted_lap(self):
        frame = self.stint([80.0] + [90.0 + i / 10 for i in range(6)])
        frame.loc[0, ['Trusted', 'IsAccurate']] = False  # 80.0 is untrusted, so 90.0 is the best
        self.assertEqual(ad.long_run(frame)['LongRunLaps'], 6)
        frame.loc[0, 'Trusted'] = True  # 115% of 80.0 is 92.0: the stint still counts
        self.assertEqual(ad.long_run(frame)['LongRunLaps'], 6)

    def test_slope_is_positive_when_lap_times_rise(self):
        result = ad.long_run(self.stint([90.0, 90.1, 90.2, 90.3, 90.4, 90.5]))
        self.assertEqual(result['LongRunLaps'], 6)
        self.assertAlmostEqual(result['LongRunDegPerLap'], 0.1, places=4)
        self.assertEqual(result['LongRunMedianSeconds'], 90.25)
        self.assertEqual(result['LongRunCompound'], 'MEDIUM')

    def test_ignores_inaccurate_and_slow_laps(self):
        times = [90.0, 90.1, 99.0, 90.2, 90.3, 90.4, 80.0]
        result = ad.long_run(self.stint(times, accurate=[True] * 6 + [False]))
        self.assertEqual(result['LongRunLaps'], 5)
        self.assertEqual(result['LongRunMedianSeconds'], 90.2)

    def test_needs_five_laps(self):
        result = ad.long_run(self.stint([90.0, 90.1, 90.2, 90.3]))
        self.assertTrue(all(v is None for v in result.values()))

    def test_takes_the_longest_stint(self):
        frame = pd.concat([self.stint([91.0] * 5, stint=1), self.stint([90.0 + i / 10 for i in range(7)], stint=2)])
        self.assertEqual(ad.long_run(frame)['LongRunLaps'], 7)


class SessionSummaryTest(unittest.TestCase):
    def summarise(self, data, code='FP2'):
        info = FP2.copy()
        info['Session'] = code
        if code == 'Q':
            info['SessionStartUtc'] = FP2_START + pd.Timedelta(23, unit='h')
        fetched = []
        with fake_fetch(data, fetched):
            result = ad.session_summary(2026, info, code, WEEKEND_SESSIONS)
        self.assertEqual(set(fetched), {11398 if code == 'FP2' else 11400})
        return result

    def test_best_lap_ratio_for_practice(self):
        rows, notes = self.summarise(session_data(FP2_START))
        best = rows.set_index('Driver')
        self.assertEqual(best.loc['VER', 'BestLapRatio'], 1.0)
        self.assertAlmostEqual(best.loc['HAM', 'BestLapRatio'], 80.6 / 80.5, places=5)
        self.assertEqual(best.loc['HAM', 'Laps'], 2)
        self.assertIn('LongRunLaps', rows)
        self.assertEqual(rows['SessionStartUtc'].iloc[0], FP2_START)
        self.assertEqual(notes, [])

    def test_long_run_laps_are_written_as_whole_numbers(self):
        stints = [dict(driver_number=3, stint_number=1, lap_start=1, lap_end=6, compound='MEDIUM', tyre_age_at_start=0)]
        data = openf1(driver_laps(3, [90.0, 90.1, 90.2, 90.3, 90.4, 90.5], FP2_START) + driver_laps(44, [91.0], FP2_START),
                      [green(FP2_START)], stints)
        rows, _ = self.summarise(data)
        written = json.loads(ad.dump_rows({}, rows))['rows']
        self.assertEqual([r['LongRunLaps'] for r in written], [6, None])
        self.assertEqual(written[0]['LongRunCompound'], 'MEDIUM')

    def test_qualifying_has_no_long_run_columns(self):
        rows, _ = self.summarise(session_data(FP2_START + pd.Timedelta(23, unit='h')), 'Q')
        self.assertNotIn('LongRunLaps', rows)
        self.assertEqual(set(rows['Session']), {'Q'})

    def test_a_session_without_race_control_is_a_data_error(self):
        with self.assertRaises(ValueError):
            self.summarise(openf1(session_data(FP2_START)['laps'], messages=[]))

    def test_refuses_the_race_and_the_sprint(self):
        for code in ('R', 'S'):
            with fake_fetch(session_data()) as fetch, self.assertRaises(ValueError):
                ad.session_summary(2026, FP2, code, WEEKEND_SESSIONS)
            fetch.assert_not_called()

    def test_reports_a_practice_session_without_accurate_laps(self):
        laps = driver_laps(3, [81.0, 80.5], FP2_START)
        red = message('RED FLAG', at(-60, FP2_START), category='Flag', flag='RED', scope='Track')
        _, notes = self.summarise(openf1(laps, [green(FP2_START), red]))
        self.assertTrue(any('IsAccurate' in n for n in notes))

    def test_out_laps_and_laps_without_sectors_are_not_a_best_lap(self):
        # Singapore 2026 Q, HAD: a 290.592 s out-lap was his only undeleted lap.
        start = FP2_START + pd.Timedelta(23, unit='h')
        laps = (driver_laps(3, [80.5], start) + driver_laps(44, [290.6, 80.2], start, pit_out={1})
                + driver_laps(63, [93.2, 80.9], start, no_sectors={1}))
        deleted = message('CAR 44 (HAM) TIME 1:20.200 DELETED - TRACK LIMITS AT TURN 1 LAP 2 14:03:20',
                          at(400, start))
        rows, _ = self.summarise(openf1(laps, [green(start), deleted]), 'Q')
        self.assertEqual(rows.set_index('Driver')['BestLapSeconds'].to_dict(), dict(VER=80.5, RUS=80.9))


def jolpica_race(name, date, clock, code, number, lap_time):
    return dict(raceName=name, date=date, time=clock, Results=[dict(
        number=str(number), Driver=dict(code=code), FastestLap=dict(rank='1', lap='50', Time=dict(time=lap_time)))])


class OfficialFastestLapsTest(unittest.TestCase):
    def test_parses_jolpica(self):
        races = [jolpica_race('Mexico City Grand Prix', '2026-11-01', '20:00:00Z', 'HAM', 44, '1:19.268')]
        with patch.object(ad, 'get_json', return_value=dict(MRData=dict(RaceTable=dict(Races=races)))) as get:
            official = ad.official_fastest_laps(2026)
        self.assertIn('/2026/fastest/1/results.json', get.call_args[0][0])
        self.assertEqual(official, [dict(RaceStartUtc=T0, RaceName='Mexico City Grand Prix', Driver='HAM',
                                         DriverNumber='44', Seconds=79.268)])

    def laps(self):
        return pd.DataFrame([dict(EventName='Mexico City Grand Prix', RaceStartUtc=T0, Driver='HAM', DriverNumber='44',
                                  BestLapSeconds=79.268, IsFastest=True),
                             dict(EventName='Mexico City Grand Prix', RaceStartUtc=T0, Driver='VER', DriverNumber='3',
                                  BestLapSeconds=79.328, IsFastest=False)])

    def official(self, number='44', seconds=79.268, start=T0):
        return [dict(RaceStartUtc=start, Driver='HAM', DriverNumber=number, Seconds=seconds)]

    def test_a_matching_fastest_lap(self):
        self.assertEqual(ad.check_fastest_laps(self.laps(), self.official()), [])
        # Jolpica can date a night race by its local day.
        self.assertEqual(ad.check_fastest_laps(self.laps(), self.official(start=T0 - pd.Timedelta(24, unit='h'))), [])

    def test_reports_a_driver_or_time_mismatch_or_a_missing_race(self):
        for official in (self.official(number='3'), self.official(seconds=79.269),
                         self.official(start=T0 - pd.Timedelta(7, unit='D'))):
            self.assertEqual(len(ad.check_fastest_laps(self.laps(), official)), 1, official)


def reply(data):
    return Response(json.dumps(dict(data=data)).encode())


def stop(tla, team, duration, number=1, irregular=False, notes=''):
    return dict(tla=tla, driverNr=number, team=team, duration=duration, lap=10, points=25, irregular=irregular,
                notes=notes, startTime=dict(date='2026-09-06 15:00:00.000000', timezone='UTC'))


EVENTS = dict(chart=dict(events=[dict(id=1181, abbr='ITA', date=dict(date='2026-09-04 00:00:00.000000')),
                                 dict(id=1186, abbr='MEX', date=dict(date='2026-11-01 00:00:00.000000'))]))


class FetchDhlTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name)

    def test_a_pit_call_needs_an_event(self):
        with patch('urllib.request.urlopen') as urlopen, self.assertRaisesRegex(ValueError, 'event'):
            ad.fetch_dhl(7373, cache_dir=self.cache)
        urlopen.assert_not_called()

    def test_raises_when_the_feed_answers_for_another_event(self):
        data = dict(chart=[stop('VER', 'Red Bull', 2.2)], event_id=1186)
        with patch('urllib.request.urlopen', return_value=reply(data)), self.assertRaisesRegex(ValueError, '1186'):
            ad.fetch_dhl(7373, event=1181, cache_dir=self.cache)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_caches_a_matching_answer_and_reads_it_back(self):
        data = dict(chart=[stop('VER', 'Red Bull', 2.2)], event_id=1181)
        with patch('urllib.request.urlopen', return_value=reply(data)) as urlopen:
            ad.fetch_dhl(7373, event=1181, cache_dir=self.cache)
            self.assertEqual(ad.fetch_dhl(7373, event=1181, cache_dir=self.cache), data)
        urlopen.assert_called_once()
        self.assertTrue(urlopen.call_args[0][0].full_url.endswith('/7373?event=1181'))
        with patch('urllib.request.urlopen', return_value=reply(data)) as urlopen:
            ad.fetch_dhl(7373, event=1181, cache_dir=self.cache, refresh=True)
        urlopen.assert_called_once()

    def test_the_event_list_is_downloaded_every_run(self):
        # DHL adds events during the season (the relocated Bahrain GP).
        with patch('urllib.request.urlopen', side_effect=lambda *a, **k: reply(EVENTS)) as urlopen:
            ad.fetch_dhl(7375, cache_dir=self.cache)
            self.assertEqual(ad.fetch_dhl(7375, cache_dir=self.cache), EVENTS)
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_a_cut_short_cache_file_is_downloaded_again(self):
        (self.cache / '7373-1181.json').write_text('{"chart": [')
        data = dict(chart=[stop('VER', 'Red Bull', 2.2)], event_id=1181)
        with patch('urllib.request.urlopen', return_value=reply(data)) as urlopen:
            self.assertEqual(ad.fetch_dhl(7373, event=1181, cache_dir=self.cache), data)
        urlopen.assert_called_once()

    def test_does_not_cache_an_empty_chart(self):
        with patch('urllib.request.urlopen', return_value=reply(dict(chart=[], event_id=None))):
            self.assertEqual(ad.fetch_dhl(7373, event=1187, cache_dir=self.cache)['chart'], [])
        self.assertEqual(list(self.cache.iterdir()), [])


class DhlPitStopsTest(unittest.TestCase):
    RACES = pd.DataFrame([dict(EventName='Italian Grand Prix', RaceStartUtc=pd.Timestamp('2026-09-06 13:00', tz='UTC'))])

    def fetch(self, pit):
        def fake(element, event=None, cache_dir=None, refresh=False):
            return EVENTS if event is None else dict(chart=pit, event_id=event)
        return patch.object(ad, 'fetch_dhl', side_effect=fake)

    def test_maps_by_id_not_date_and_renames_teams_per_stop(self):
        pit = [stop('HUL', 'Audi', 2.44, 27), stop('VER', 'Red Bull', 2.5, 3), stop('OCO', 'Haas', 2.6, 31),
               stop('LAW', 'Racing Bulls', 8.98, 30, True, 'front wing change')]
        with self.fetch(pit) as fetch:
            stops, empty = ad.dhl_pit_stops(2026, self.RACES)
        self.assertEqual(fetch.call_args_list[-1].kwargs['event'], 1181)
        self.assertEqual(list(stops['Team']), ['Audi', 'Red Bull Racing', 'Haas F1 Team', 'Racing Bulls'])
        self.assertEqual(set(stops['EventId']), {1181})
        self.assertEqual(stops['Irregular'].tolist(), [False, False, False, True])
        self.assertNotIn('startTime', stops)
        self.assertEqual(empty, [])

    def test_an_unmapped_race_raises(self):
        races = pd.DataFrame([dict(EventName='Imola Grand Prix', RaceStartUtc=pd.Timestamp('2026-05-17', tz='UTC'))])
        with self.fetch([]), self.assertRaisesRegex(ValueError, 'Imola'):
            ad.dhl_pit_stops(2026, races)

    def test_an_unknown_team_raises(self):
        with self.fetch([stop('XXX', 'Brawn', 2.0)]), self.assertRaisesRegex(ValueError, 'Brawn'):
            ad.dhl_pit_stops(2026, self.RACES)

    def test_event_ids_are_one_to_one(self):
        for year, ids in ad.DHL_EVENT_IDS.items():
            self.assertEqual(len(set(ids.values())), len(ids), year)

    def test_known_teams_cover_the_renames(self):
        self.assertTrue(set(ad.DHL_TEAM_NAMES.values()) <= ad.TEAMS[2026])


class CheckPitWinnersTest(unittest.TestCase):
    def stops(self):
        return pd.DataFrame([dict(EventName='Italian Grand Prix', Team='Racing Bulls', Duration=1.9, Irregular=True),
                             dict(EventName='Italian Grand Prix', Team='Audi', Duration=2.44, Irregular=False),
                             dict(EventName='Italian Grand Prix', Team='Red Bull Racing', Duration=2.5, Irregular=False)])

    def test_the_fastest_regular_stop_matches(self):
        winners = [dict(EventName='Italian Grand Prix', Team='Audi', TimeSeconds=2.44)]
        self.assertEqual(ad.check_pit_winners(self.stops(), winners), [])

    def test_reports_a_team_or_time_mismatch(self):
        for team, time in (('Ferrari', 2.44), ('Audi', 2.40)):
            problems = ad.check_pit_winners(self.stops(), [dict(EventName='Italian Grand Prix', Team=team,
                                                                TimeSeconds=time)])
            self.assertEqual(len(problems), 1, (team, time))

    def test_reports_a_race_without_a_winner(self):
        self.assertEqual(ad.check_pit_winners(self.stops(), []), ['Italian Grand Prix: no hand-kept winner'])

    def test_committed_winners_file_is_well_formed(self):
        winners = ad.load_winners(2026)
        self.assertTrue(winners)
        for w in winners:
            self.assertIn(w['EventName'], ad.DHL_EVENT_IDS[2026])
            self.assertIn(w['Team'], ad.TEAMS[2026])
            self.assertIsInstance(w['TimeSeconds'], float)
            self.assertTrue(w['Source'])


MEXICO_KEYS = dict(FP1=1, FP2=2, FP3=3, Q=4, R=5)
SAO_PAULO_KEYS = dict(FP1=11, FP2=12, FP3=13, Q=14, R=15)


def collect_sessions():
    """OpenF1 sessions for the Mexico City and São Paulo rows of schedule()."""
    sessions = []
    for (_, row), keys in zip(schedule().iloc[[0, 3]].iterrows(), (MEXICO_KEYS, SAO_PAULO_KEYS)):
        for i, code in enumerate(('FP1', 'FP2', 'FP3', 'Q', 'R'), 1):
            sessions.append(openf1_session(keys[code], row[f'Session{i}'], pd.Timestamp(row[f'Session{i}DateUtc'], tz='UTC')))
    return sessions


class CollectTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / 'awards'
        self.fetched = []
        self.sessions = collect_sessions()

    def data(self, failing=(), error=None):
        data = {s['session_key']: session_data(pd.Timestamp(s['date_start'])) for s in self.sessions}
        for key in failing:
            data[key] = openf1(data[key]['laps'], messages=[])

        def fetch(endpoint, key, cache_dir=None, refresh=False):
            self.fetched.append(key)
            if error is not None and key == error[0]:
                raise error[1]
            return data[key][endpoint]
        return fetch

    def run_collect(self, failing=(), error=None, official=None, sessions_frame=None, **kwargs):
        def dhl(element, event=None, cache_dir=None, refresh=False):
            return EVENTS if event is None else dict(chart=[stop('ALB', 'Williams', 2.11)], event_id=event)
        if official is None:
            official = [dict(RaceStartUtc=pd.Timestamp('2026-11-01 20:00', tz='UTC'), Driver='VER', DriverNumber='3',
                             Seconds=80.5)]
        frame = schedule().iloc[[0, 3]] if sessions_frame is None else sessions_frame
        jolpica = dict(side_effect=official) if isinstance(official, Exception) else dict(return_value=official)
        with patch.object(fastf1, 'get_event_schedule', return_value=frame), \
                patch.object(ad, 'openf1_sessions', return_value=self.sessions), \
                patch.object(ad, 'fetch_openf1', side_effect=self.data(failing, error)), \
                patch.object(ad, 'official_fastest_laps', **jolpica), \
                patch.object(ad, 'fetch_dhl', side_effect=dhl):
            outputs, report = ad.collect(2026, NOW, cache_dir=Path(self.tmp.name) / 'cache', **kwargs)
            ad.write_outputs(2026, outputs, self.out)
        return outputs, report

    def test_collects_and_writes_without_loading_any_target_race(self):
        outputs, report = self.run_collect()
        self.assertEqual(len(outputs['fastest_laps']), 3)
        self.assertEqual(len(outputs['dhl_pit_stops']), 1)
        self.assertEqual(report['sessions_loaded'], 8)
        self.assertEqual(report['fastest_mismatches'], [])
        self.assertNotIn(SAO_PAULO_KEYS['R'], self.fetched)
        self.assertEqual(set(self.fetched), set(MEXICO_KEYS.values()) | set(SAO_PAULO_KEYS.values()) - {15})
        written = json.loads((self.out / 'weekend_sessions_2026.json').read_text())
        self.assertEqual(written['year'], 2026)
        self.assertEqual(written['rows'][0]['SessionStartUtc'], '2026-10-30T18:30:00Z')
        self.assertIn('openf1', written['source'])
        self.assertEqual(sorted(p.name for p in self.out.iterdir()),
                         ['dhl_pit_stops_2026.json', 'fastest_laps_2026.json', 'weekend_sessions_2026.json'])

    def test_a_data_error_skips_only_that_session(self):
        _, report = self.run_collect(failing=(MEXICO_KEYS['FP3'], SAO_PAULO_KEYS['FP3']))
        self.assertEqual(report['sessions_loaded'], 6)
        self.assertEqual(len(report['skipped']), 2)

    def test_every_session_failing_stops_the_run_and_writes_nothing(self):
        failing = [k for code, k in {**MEXICO_KEYS}.items() if code != 'R'] + [11, 12, 13, 14]
        with self.assertRaisesRegex(ad.NothingLoadedError, 'weekend session'):
            self.run_collect(failing=failing)
        self.assertFalse(self.out.exists())

    def test_a_download_error_stops_the_run_and_writes_nothing(self):
        with self.assertRaises(ad.DownloadError):
            self.run_collect(error=(MEXICO_KEYS['FP2'], ad.DownloadError('HTTP 429')))
        self.assertFalse(self.out.exists())

    def test_reports_a_fastest_lap_that_differs_from_the_official_one(self):
        official = [dict(RaceStartUtc=pd.Timestamp('2026-11-01 20:00', tz='UTC'), Driver='HAM', DriverNumber='44',
                         Seconds=80.2)]
        _, report = self.run_collect(official=official)
        self.assertEqual(len(report['fastest_mismatches']), 1)

    def test_an_unreachable_jolpica_skips_only_the_check(self):
        for failure in (ad.DownloadError('offline'), KeyError('MRData')):
            outputs, report = self.run_collect(official=failure)
            self.assertIsNone(report['fastest_mismatches'])
            self.assertTrue(any('check skipped' in n for n in report['notes']))
            self.assertEqual(len(outputs['fastest_laps']), 3)


class MainTest(unittest.TestCase):
    def test_refresh_reaches_collect_and_never_renews_fastf1(self):
        empty = dict(fastest_laps=pd.DataFrame(), dhl_pit_stops=pd.DataFrame(), weekend_sessions=pd.DataFrame())
        report = dict(skipped=[], notes=[], unmatched=[], empty_dhl=[], mismatches=[], fastest_mismatches=[],
                      sessions_loaded=0, sessions_found=0)
        with patch.object(fastf1.Cache, 'enable_cache') as enable, \
                patch.object(ad, 'collect', return_value=(empty, report)) as collect, \
                patch.object(ad, 'write_outputs', return_value=[]), patch('builtins.print'):
            ad.main(['--refresh'])
        self.assertTrue(collect.call_args.kwargs['refresh'])
        self.assertNotIn('force_renew', enable.call_args.kwargs)
        self.assertEqual(enable.call_args.args, (str(ad.CACHE_DIR),))


if __name__ == '__main__':
    unittest.main()
