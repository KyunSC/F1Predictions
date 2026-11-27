"""Offline tests for collect_lap_profiles: lap profiles from car_data, lap matching, the target guard."""
import unittest
from datetime import timedelta

import numpy as np
import pandas as pd

import collect_lap_profiles as lp
import collect_weather as cw

START = pd.Timestamp('2026-11-20 05:00', tz='UTC')
TARGET_RACE = pd.Timestamp('2026-11-22 04:00', tz='UTC')


def samples(phases, start=START, rate=4.0, lead=2.0, tail=2.0):
    """car_data rows: `phases` is [(seconds, km/h, throttle, brake)], driven in order, with `lead`
    seconds before the lap and `tail` after it at the first and last phase's values."""
    rows, t = [], -lead
    total = sum(p[0] for p in phases)
    while t <= total + tail:
        elapsed, phase = 0.0, phases[-1]
        for p in phases:
            if t < elapsed + p[0]:
                phase = p
                break
            elapsed += p[0]
        rows.append(dict(date=(start + timedelta(seconds=t)).isoformat(), speed=phase[1], throttle=phase[2],
                         brake=phase[3]))
        t += 1 / rate
    return rows


class ProfileTest(unittest.TestCase):
    def test_straights_and_corners_are_split_by_distance(self):
        # 20 s flat out at 300 km/h, then 40 s of corners at 100 km/h: 60% of the distance is straight.
        profile = lp.lap_profile(samples([(20, 300, 100, 0), (40, 100, 30, 100)]), START, 60.0)
        secs, flat = np.array(profile['BinSeconds']), np.array(profile['FullThrottle'], bool)
        self.assertEqual(len(secs), lp.PROFILE_BINS)
        self.assertAlmostEqual(secs.sum(), 60.0, places=2)
        self.assertEqual(flat.sum(), 60)
        self.assertTrue(flat[:59].all() and not flat[61:].any())
        self.assertAlmostEqual(profile['StraightShare'], 20 / 60, delta=0.02)
        speed = np.array(profile['SpeedKmh'])
        self.assertTrue((speed[:59] == 300).all() and (speed[61:] == 100).all())

    def test_a_lift_or_a_brake_on_the_straight_is_not_flat_out(self):
        phases = [(20, 300, 100, 0), (5, 300, 0, 0), (5, 300, 100, 100), (30, 100, 30, 0)]
        flat = np.array(lp.lap_profile(samples(phases), START, 60.0)['FullThrottle'], bool)
        self.assertTrue(48 <= flat.sum() <= 52)  # 20 of the 30 s at 300 km/h: half the distance

    def test_a_lap_without_full_throttle_readings_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'throttle'):
            lp.lap_profile(samples([(20, 300, 0, 0), (40, 100, 30, 0)]), START, 60.0)

    def test_samples_that_do_not_cover_the_lap_are_refused(self):
        rows = samples([(20, 300, 100, 0), (40, 100, 30, 0)])
        late = [r for r in rows if pd.Timestamp(r['date']) > START + timedelta(seconds=5)]
        with self.assertRaisesRegex(ValueError, 'covers'):
            lp.lap_profile(late, START, 60.0)
        gap = [r for r in rows if not START + timedelta(seconds=10) < pd.Timestamp(r['date']) < START + timedelta(seconds=13)]
        with self.assertRaisesRegex(ValueError, 'gap'):
            lp.lap_profile(gap, START, 60.0)

    def test_the_lap_is_found_by_car_time_and_lap_number(self):
        laps = [dict(driver_number=1, lap_number=3, lap_duration=90.123, date_start='x'),
                dict(driver_number=4, lap_number=5, lap_duration=90.123, date_start='y'),
                dict(driver_number=1, lap_number=9, lap_duration=90.1234, date_start='z')]
        self.assertEqual(lp.find_lap(laps, '1', 90.123)['lap_number'], 3)
        self.assertEqual(lp.find_lap(laps, '1', 90.123, lap_number=9)['lap_number'], 9)
        with self.assertRaises(ValueError):
            lp.find_lap(laps, '1', 90.2)


class PlanTest(unittest.TestCase):
    def weekend(self):
        rows = []
        for code, hours, times in (('FP1', 50, (81.0, 80.5)), ('FP2', 46, (80.2, 80.9)), ('Q', 23, (79.0, 79.5))):
            for driver, seconds in zip(('AAA', 'BBB'), times):
                rows.append(dict(EventName='Las Vegas Grand Prix', RaceStartUtc=TARGET_RACE, Session=code,
                                 SessionStartUtc=TARGET_RACE - timedelta(hours=hours), Driver=driver,
                                 DriverNumber='1' if driver == 'AAA' else '4', BestLapSeconds=seconds))
        return pd.DataFrame(rows)

    def test_each_practice_sessions_best_lap_and_each_races_fastest_lap_are_planned(self):
        fastest = pd.DataFrame([dict(EventName='Earlier Grand Prix', RaceStartUtc=TARGET_RACE - timedelta(days=14),
                                     Driver=d, DriverNumber=n, BestLapSeconds=s, BestLapNumber=40, IsFastest=f)
                                for d, n, s, f in (('AAA', '1', 82.0, False), ('BBB', '4', 81.5, True))])
        plan = lp.planned_laps(self.weekend(), fastest)
        self.assertEqual([(p['Session'], p['Driver'], p['LapSeconds']) for p in plan],
                         [('R', 'BBB', 81.5), ('FP1', 'BBB', 80.5), ('FP2', 'AAA', 80.2)])  # no qualifying

    def test_the_target_race_is_never_fetched(self):
        self.addCleanup(cw.set_target, None, None)
        cw.set_target('Las Vegas Grand Prix', 'Las Vegas', {11500}, start=TARGET_RACE)
        sessions = [dict(session_key=11500, session_name='Race', location='Las Vegas', year=2026,
                         date_start=TARGET_RACE.isoformat())]
        planned = [dict(EventName='Las Vegas Grand Prix', RaceStartUtc=TARGET_RACE, Session='R',
                        SessionStartUtc=TARGET_RACE, Driver='AAA', DriverNumber='1', LapSeconds=95.0, LapNumber=30)]
        fetched = []
        with self.assertRaises(cw.TargetSessionError):
            lp.collect(planned, sessions, fetch_laps=lambda s: fetched.append(s) or [],
                       fetch_samples=lambda *a: fetched.append(a) or [])
        self.assertEqual(fetched, [])

    def test_a_lap_without_telemetry_is_skipped_and_reported(self):
        self.addCleanup(cw.set_target, None, None)
        cw.set_target('Las Vegas Grand Prix', 'Las Vegas', {11500}, start=TARGET_RACE)
        fp1 = TARGET_RACE - timedelta(hours=50)
        sessions = [dict(session_key=11490, session_name='Practice 1', location='Las Vegas', year=2026,
                         date_start=fp1.isoformat())]
        planned = [dict(EventName='Las Vegas Grand Prix', RaceStartUtc=TARGET_RACE, Session='FP1',
                        SessionStartUtc=fp1, Driver='BBB', DriverNumber='4', LapSeconds=60.0, LapNumber=None)]
        laps = [dict(driver_number=4, lap_number=7, lap_duration=60.0, date_start=START.isoformat())]
        frame, skipped = lp.collect(planned, sessions, fetch_laps=lambda s: laps, fetch_samples=lambda *a: [])
        self.assertTrue(frame.empty)
        self.assertIn('Las Vegas Grand Prix FP1 BBB', skipped[0])
        phases = samples([(20, 300, 100, 0), (40, 100, 30, 0)])
        frame, skipped = lp.collect(planned, sessions, fetch_laps=lambda s: laps, fetch_samples=lambda *a: phases)
        self.assertEqual((len(frame), skipped), (1, []))
        self.assertEqual(frame.loc[0, 'LapNumber'], 7)


if __name__ == '__main__':
    unittest.main()
