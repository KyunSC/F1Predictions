"""Offline tests for the UNCHAINED RaceWeek outcome collector (collect_unchained_data.py)."""
import json
import tempfile
import unittest
from unittest.mock import patch

import fastf1
import pandas as pd

import collect_award_data as ad
import collect_unchained_data as un

NOW = pd.Timestamp('2026-03-20 00:00', tz='UTC')
START = pd.Timestamp('2026-03-08 04:03:00', tz='UTC')
TEAM_LIST = ['Mercedes', 'Ferrari', 'McLaren', 'Audi', 'Cadillac']


def row(driver, position, grid=None, team='Mercedes', status='Finished', laps=50, points=0.0, number=None,
        text=None):
    """A classification row as un.classification builds it, from a Jolpica-style result."""
    result = dict(number=str(number if number is not None else position), position=str(position),
                  positionText=text if text is not None else str(position), points=str(points),
                  Driver=dict(code=driver, familyName=driver), Constructor=dict(name=team),
                  grid=str(position if grid is None else grid), laps=str(laps), status=status)
    return result


def rows(*results, quali=()):
    return un.classification(list(results), quali)


def at(seconds):
    return (START + pd.Timedelta(seconds=seconds)).isoformat()


def lap(number, lap_number, seconds):
    return dict(driver_number=number, lap_number=lap_number, date_start=None if seconds is None else at(seconds))


def overtake(by, of, seconds):
    return dict(overtaking_driver_number=by, overtaken_driver_number=of, date=at(seconds), position=1)


class TeamNames(unittest.TestCase):
    def test_jolpica_names_map_to_canonical_names(self):
        for name, team in [('Red Bull', 'Red Bull Racing'), ('RB F1 Team', 'Racing Bulls'), ('Sauber', 'Audi'),
                           ('Racing Bulls', 'Racing Bulls'), ('Audi', 'Audi'), ('Haas F1 Team', 'Haas F1 Team'),
                           ('Cadillac F1 Team', 'Cadillac'), ('Alpine F1 Team', 'Alpine'), ('McLaren', 'McLaren')]:
            self.assertEqual(un.team_name(name), team)
            self.assertIn(team, ad.TEAMS[2026])

    def test_unknown_constructor_raises(self):
        with self.assertRaises(ValueError):
            un.team_name('Brawn')

    def test_driver_without_code_uses_openf1_acronym(self):
        entry = dict(number='51', Driver=dict(familyName='Camara'))
        self.assertEqual(un.driver_code(entry, {'51': 'CAM'}), 'CAM')
        self.assertEqual(un.driver_code(entry), 'CAM')
        self.assertEqual(un.driver_code(dict(number='1', Driver=dict(code='NOR', familyName='Norris'))), 'NOR')


class Classification(unittest.TestCase):
    def test_status_flags(self):
        out = {r['Driver']: r for r in rows(
            row('AAA', 1), row('BBB', 2, status='Lapped'), row('CCC', 3, status='+2 Laps'),
            row('DDD', 4, status='Lapped', text='R', laps=30),      # running but not classified
            row('EEE', 5, status='Retired', laps=45),               # retired yet classified
            row('FFF', 6, status='Retired', text='R', laps=3),
            row('GGG', 7, status='Disqualified', text='D'),
            row('HHH', 8, status='Did not start', text='W', laps=0),
            row('III', 9, status='Withdrew', text='R', laps=0))}
        flags = {d: (r['Classified'], r['Dnf'], r['Dns'], r['Dsq']) for d, r in out.items()}
        self.assertEqual(flags['AAA'], (True, False, False, False))
        self.assertEqual(flags['BBB'], (True, False, False, False))
        self.assertEqual(flags['CCC'], (True, False, False, False))
        self.assertEqual(flags['DDD'], (False, False, False, False))
        self.assertEqual(flags['EEE'], (True, True, False, False))
        self.assertEqual(flags['FFF'], (False, True, False, False))
        self.assertEqual(flags['GGG'], (False, False, False, True))
        self.assertEqual(flags['HHH'], (False, False, True, False))
        self.assertEqual(flags['III'], (False, False, True, False))

    def test_rows_follow_classification_order_and_carry_qualifying(self):
        quali = un.qualifying_rows([
            dict(number='2', position='1', Driver=dict(code='BBB', familyName='B'), Q1='1:10.500'),
            dict(number='1', position='2', Driver=dict(code='AAA', familyName='A'), Q1='')])
        out = rows(row('BBB', 2, number=2), row('AAA', 1, number=1), quali=quali)
        self.assertEqual([r['Driver'] for r in out], ['AAA', 'BBB'])
        self.assertEqual((out[1]['QualiPosition'], out[1]['Q1Seconds']), (1, 70.5))
        self.assertEqual((out[0]['QualiPosition'], out[0]['Q1Seconds']), (2, None))

    def test_fastest_lap_rank(self):
        result = row('AAA', 1)
        result['FastestLap'] = dict(rank='1')
        out = rows(result, row('BBB', 2))
        self.assertEqual([r['FastestLapRank'] for r in out], [1, None])


class Gains(unittest.TestCase):
    def test_pit_lane_start_counts_as_last_starter_and_dns_has_no_gain(self):
        out = {r['Driver']: r['Gain'] for r in rows(
            row('AAA', 1, grid=0), row('BBB', 2, grid=1), row('CCC', 3, grid=2),
            row('DDD', 4, grid=3, status='Did not start', text='W', laps=0))}
        self.assertEqual(out, dict(AAA=2, BBB=-1, CCC=-1, DDD=None))  # three starters: grid 0 -> slot 3

    def test_retired_car_keeps_its_gain(self):
        out = rows(row('AAA', 1, grid=2), row('BBB', 2, grid=1, status='Retired', text='R', laps=3))
        self.assertEqual(out[1]['Gain'], -1)

    def test_ties_list_every_driver(self):
        out = rows(row('AAA', 1, grid=3), row('BBB', 2, grid=4), row('CCC', 3, grid=1), row('DDD', 4, grid=2))
        self.assertEqual(un.biggest_movers(out), (['AAA', 'BBB'], ['CCC', 'DDD']))

    def test_dns_is_never_gainer_or_loser(self):
        out = rows(row('AAA', 1, grid=2), row('BBB', 2, grid=3),
                   row('CCC', 3, grid=1, status='Did not start', text='W', laps=0))
        self.assertEqual(un.biggest_movers(out), (['AAA', 'BBB'], ['AAA', 'BBB']))

    def test_no_starters(self):
        self.assertEqual(un.biggest_movers([]), (None, None))

    def test_classified_variant_ignores_retirements(self):
        out = rows(row('AAA', 1, grid=2), row('BBB', 2, grid=3), row('CCC', 3, grid=4, text='3'),
                   row('DDD', 4, grid=1, status='Retired', text='R', laps=3))
        outcomes, _ = un.race_outcomes(out, [], None, [], 'X')
        self.assertEqual(outcomes['biggest_loser'], ['DDD'])
        self.assertEqual(outcomes['biggest_loser_classified'], ['AAA', 'BBB', 'CCC'])


class FirstDnf(unittest.TestCase):
    def field(self):
        return rows(row('AAA', 1), row('BBB', 2, team='Ferrari'),
                    row('CCC', 3, team='McLaren', status='Retired', text='R', laps=30),
                    row('DDD', 4, team='Audi', status='Retired', text='R', laps=12),
                    row('EEE', 5, team='Cadillac', status='Retired', text='R', laps=12),
                    row('FFF', 6, team='Ferrari', status='Did not start', text='W', laps=0))

    def test_none(self):
        out = un.first_dnf(rows(row('AAA', 1), row('BBB', 2, status='Lapped')))
        self.assertEqual(out, dict(drivers=[], teams=[], lap=None, void=False, none=True))

    def test_single_ignores_dns_and_dsq(self):
        out = un.first_dnf(rows(
            row('AAA', 1), row('BBB', 2, team='Audi', status='Retired', text='R', laps=20),
            row('CCC', 3, team='Ferrari', status='Disqualified', text='D', laps=5),
            row('DDD', 4, team='McLaren', status='Did not start', text='W', laps=0)), self.fail)
        self.assertEqual(out, dict(drivers=['BBB'], teams=['Audi'], lap=21, void=False, none=False))

    def test_tie_broken_by_stop_time(self):
        asked = []

        def stop_times(tied):
            asked.append([r['Driver'] for r in tied])
            return dict(DDD=START + pd.Timedelta(seconds=40), EEE=START + pd.Timedelta(seconds=15))
        out = un.first_dnf(self.field(), stop_times)
        self.assertEqual(asked, [['DDD', 'EEE']])
        self.assertEqual((out['drivers'], out['teams'], out['lap'], out['void']), (['EEE'], ['Cadillac'], 13, False))
        self.assertEqual(out['gap_seconds'], 25.0)
        self.assertEqual(set(out['stop_times']), {'DDD', 'EEE'})

    def test_void_when_stops_are_simultaneous(self):
        out = un.first_dnf(self.field(), lambda tied: dict(DDD=START + pd.Timedelta(seconds=4), EEE=START))
        self.assertTrue(out['void'])
        self.assertEqual((out['drivers'], out['teams']), (['EEE', 'DDD'], ['Cadillac', 'Audi']))
        self.assertFalse(out['none'])

    def test_undecided_when_a_stop_time_is_unknown(self):
        for stop_times in (None, lambda tied: dict(DDD=START, EEE=None)):
            out = un.first_dnf(self.field(), stop_times)
            self.assertIsNone(out['void'])  # missing data is not a decided void
            self.assertFalse(out['none'])
            self.assertEqual(out['drivers'], ['DDD', 'EEE'])

    def test_three_way_tie_keeps_only_the_inseparable(self):
        field = self.field() + rows(row('GGG', 7, team='McLaren', status='Retired', text='R', laps=12))
        seconds = dict(DDD=0, EEE=5, GGG=60)
        out = un.first_dnf(field, lambda tied: {d: START + pd.Timedelta(seconds=s) for d, s in seconds.items()})
        self.assertTrue(out['void'])
        self.assertEqual(out['drivers'], ['DDD', 'EEE'])

    def test_standings_use_the_race_rows_code_for_a_stand_in(self):
        standings = [dict(Driver=dict(driverId='verstappen', code='VER', familyName='Verstappen')),
                     dict(Driver=dict(driverId='stand_in', familyName='Brown')),
                     dict(Driver=dict(familyName='Nobody'))]
        teams = [dict(Constructor=dict(name='Red Bull'))]
        self.assertEqual(un.standings_order(standings, teams)['drivers'], ['VER', 'BRO', 'NOB'])
        out = un.standings_order(standings, teams, dict(stand_in='XYZ'))  # XYZ: OpenF1 acronym of his car
        self.assertEqual(out['drivers'], ['VER', 'XYZ', 'NOB'])

    def test_incident_note_only_for_a_decided_winner(self):
        decided = dict(same_incident=True, void=False, lap=4, stop_times=dict(AAA='t', BBB='u'), gap_seconds=12.5)
        self.assertIn('12.5 s apart', un.incident_note(decided))
        undecided = dict(decided, void=None)
        del undecided['gap_seconds']  # first_dnf sets no gap when a stop time is missing
        self.assertIsNone(un.incident_note(undecided))
        self.assertIsNone(un.incident_note(dict(decided, void=True)))
        self.assertIsNone(un.incident_note(dict(decided, same_incident=False)))
        out = un.first_dnf(self.field(), lambda tied: dict(DDD=START, EEE=None))
        out['same_incident'] = True
        self.assertIsNone(un.incident_note(out))  # the pass 8 undecided card, end to end

    def test_same_incident(self):
        messages = [dict(message='TURN 1 INCIDENT INVOLVING CARS 1 (NOR), 10 (GAS) AND 43 (COL) NOTED'),
                    dict(message='CAR 18 (STR) TIME 1:22.552 DELETED'), dict(message=None)]
        self.assertTrue(un.same_incident(['GAS', 'NOR'], messages))
        self.assertFalse(un.same_incident(['GAS', 'STR'], messages))


class StopTime(unittest.TestCase):
    def car(self, speeds):
        return [dict(date=at(100 + i), speed=s) for i, s in enumerate(speeds)]

    def test_last_sample_at_speed_after_the_last_lap_start(self):
        car = rows(row('AAA', 1, number=7, status='Retired', text='R'))[0]
        laps = [lap(7, 1, 0), lap(7, 2, 90), lap(8, 3, 200)]
        with patch.object(un, 'fetch_car_data', return_value=self.car([200, 120, 40, 10, 10, 0])) as fetch:
            when = un.stop_time(11, car, laps, START)
        self.assertEqual(when, START + pd.Timedelta(seconds=102))  # idling at 10 km/h is not moving
        key, number, begin, end = fetch.call_args.args[:4]
        self.assertEqual((key, number, begin), (11, 7, START + pd.Timedelta(seconds=90)))
        self.assertEqual(end - begin, un.STOP_WINDOW)

    def test_unknown_without_samples_or_when_still_moving(self):
        car = rows(row('AAA', 1, number=7, status='Retired', text='R'))[0]
        with patch.object(un, 'fetch_car_data', return_value=[]):
            self.assertIsNone(un.stop_time(11, car, [], START))
        end = START + un.STOP_WINDOW
        with patch.object(un, 'fetch_car_data', return_value=[dict(date=end.isoformat(), speed=150)]):
            self.assertIsNone(un.stop_time(11, car, [], START))


class Lap1(unittest.TestCase):
    def setUp(self):
        self.rows = rows(row('AAA', 1, grid=2, number=1), row('BBB', 2, grid=1, number=2),
                         row('CCC', 3, grid=3, number=3, status='Retired', text='R', laps=0),
                         row('DDD', 4, grid=4, number=4, status='Did not start', text='W', laps=0))
        self.laps = [lap(1, 1, 0), lap(2, 1, 0), lap(3, 1, None), lap(1, 2, 90), lap(2, 2, 95), lap(1, 3, 180)]

    def test_window(self):
        overtakes = [overtake(1, 2, -5),    # before the start
                     overtake(1, 2, 10), overtake(2, 1, 20), overtake(1, 2, 30),
                     overtake(2, 1, 93),    # the leader is on lap 2, this driver is still on lap 1
                     overtake(1, 2, 94),    # after this driver's own lap 2 start
                     overtake(2, 3, 97),    # after this driver's own lap 2 start
                     overtake(3, 2, 85), overtake(3, 2, 92)]  # no lap 2: the leader's lap 2 start ends it
        counts = un.lap1_overtakes(overtakes, self.laps, self.rows)
        self.assertEqual(counts, dict(AAA=2, BBB=2, CCC=1))
        self.assertEqual(un.lap1_shaker(counts), ['AAA', 'BBB'])

    def test_passing_a_non_starter_is_not_counted(self):
        counts = un.lap1_overtakes([overtake(1, 4, 10), overtake(2, 4, 10), overtake(2, 1, 12)], self.laps, self.rows)
        self.assertEqual(counts, dict(AAA=0, BBB=1, CCC=0))

    def test_no_shaker_without_overtakes(self):
        self.assertIsNone(un.lap1_shaker(un.lap1_overtakes([], self.laps, self.rows)))
        self.assertIsNone(un.lap1_shaker(None))
        self.assertIsNone(un.lap1_overtakes([overtake(1, 2, 10)], [lap(1, 1, None)], self.rows))

    def test_lap1_gain_is_grid_minus_order_at_the_line(self):
        self.assertEqual(un.lap1_gains(self.laps, self.rows), dict(AAA=1, BBB=-1, CCC=None, DDD=None))


class Qualifying(unittest.TestCase):
    def test_basement_is_slowest_timed_driver(self):
        quali = [dict(Driver='AAA', QualiPosition=1, Q1Seconds=70.1), dict(Driver='BBB', QualiPosition=2, Q1Seconds=72.4),
                 dict(Driver='CCC', QualiPosition=3, Q1Seconds=71.0), dict(Driver='DDD', QualiPosition=4, Q1Seconds=None)]
        self.assertEqual(un.q1_basement(quali), ('BBB', ['DDD']))

    def test_tie_for_slowest_is_undecided(self):
        quali = [dict(Driver='AAA', QualiPosition=1, Q1Seconds=72.4), dict(Driver='BBB', QualiPosition=2, Q1Seconds=72.4)]
        self.assertEqual(un.q1_basement(quali), (None, []))

    def test_pole_is_qualifying_p1_even_after_a_grid_penalty(self):
        quali = [dict(Driver='BBB', QualiPosition=1, Q1Seconds=70.0), dict(Driver='AAA', QualiPosition=2, Q1Seconds=70.5)]
        field = [row(d, i, grid=g, team=t) for i, (d, g, t) in enumerate(
            [('AAA', 1, 'Mercedes'), ('BBB', 6, 'Ferrari'), ('CCC', 2, 'McLaren'), ('DDD', 3, 'Audi'),
             ('EEE', 4, 'Cadillac'), ('FFF', 5, 'Mercedes')], 1)]
        outcomes, notes = un.race_outcomes(rows(*field, quali=quali), quali, None, [], 'X')
        self.assertEqual(outcomes['pole'], 'BBB')
        self.assertEqual(outcomes['top5'], ['AAA', 'BBB', 'CCC', 'DDD', 'EEE'])
        self.assertTrue(any('pole is BBB' in n for n in notes))
        self.assertEqual(outcomes['q1_basement'], 'AAA')


class Teams(unittest.TestCase):
    def test_constructors_ranked_by_points_then_best_finish(self):
        out = rows(row('AAA', 1, team='Mercedes', points=25), row('BBB', 2, team='Ferrari', points=18),
                   row('CCC', 3, team='McLaren', points=15), row('DDD', 4, team='McLaren', points=12),
                   row('EEE', 5, team='Ferrari', points=9), row('FFF', 6, team='Mercedes', points=2),
                   row('GGG', 7, team='Audi'), row('HHH', 8, team='Cadillac'), row('III', 9, team='Cadillac'),
                   row('JJJ', 10, team='Audi'))
        self.assertEqual(un.constructors(out), [
            dict(Team='Mercedes', Points=27.0), dict(Team='Ferrari', Points=27.0), dict(Team='McLaren', Points=27.0),
            dict(Team='Audi', Points=0.0), dict(Team='Cadillac', Points=0.0)])

    def test_efficient_duo_gap_and_ties(self):
        out = rows(row('AAA', 1, team='Mercedes'), row('BBB', 2, team='Ferrari'), row('CCC', 3, team='Mercedes'),
                   row('DDD', 4, team='Ferrari'), row('EEE', 5, team='McLaren'),
                   row('FFF', 6, team='McLaren', status='Retired', text='R', laps=4),
                   row('GGG', 7, team='Audi'), row('HHH', 8, team='Audi', status='Did not start', text='W', laps=0))
        duo = un.efficient_duo(out)
        self.assertEqual(duo['gaps'], dict(Mercedes=2, Ferrari=2, McLaren=20, Audi=20))
        self.assertEqual(duo['teams'], ['Mercedes', 'Ferrari'])

    def test_efficient_duo_unclassified_dsq_or_single_car_is_20(self):
        out = rows(row('AAA', 1, team='Mercedes'), row('BBB', 2, team='Mercedes', status='Lapped', text='R'),
                   row('CCC', 3, team='Ferrari'), row('DDD', 4, team='Ferrari', status='Disqualified', text='D'),
                   row('EEE', 5, team='McLaren'), row('FFF', 6, team='Audi'), row('GGG', 9, team='Audi'))
        duo = un.efficient_duo(out)
        self.assertEqual(duo['gaps'], dict(Mercedes=20, Ferrari=20, McLaren=20, Audi=3))
        self.assertEqual(duo['teams'], ['Audi'])

    def test_caddy_vs_audi_order(self):
        out = rows(row('PER', 1, team='Cadillac'), row('AAA', 2), row('BOR', 3, team='Audi'),
                   row('BOT', 4, team='Cadillac', status='Retired', text='R', laps=3), row('HUL', 5, team='Audi'))
        self.assertEqual(un.caddy_vs_audi(out), (['PER', 'BOR', 'BOT', 'HUL'], ['PER', 'BOR', 'BOT', 'HUL']))

    def test_caddy_vs_audi_needs_all_four_starters(self):
        out = rows(row('PER', 1, team='Cadillac'), row('BOR', 2, team='Audi'), row('HUL', 3, team='Audi'),
                   row('BOT', 4, team='Cadillac', status='Did not start', text='W', laps=0))
        self.assertEqual(un.caddy_vs_audi(out), (None, ['PER', 'BOR', 'HUL']))
        outcomes, notes = un.race_outcomes(out, [], None, [], 'X')
        self.assertIsNone(outcomes['caddy_vs_audi'])
        self.assertTrue(any('only PER, BOR, HUL' in n for n in notes))

    def test_fastest_pit_stop(self):
        stops = [dict(EventName='X', Team='Red Bull', Duration=2.1, Irregular=False),
                 dict(EventName='X', Team='Audi', Duration=1.9, Irregular=True),
                 dict(EventName='X', Team='Haas', Duration=2.1, Irregular=False),
                 dict(EventName='X', Team='Ferrari', Duration=2.3, Irregular=False),
                 dict(EventName='Y', Team='Mercedes', Duration=1.8, Irregular=False)]
        self.assertEqual(un.fastest_pit_stop(stops, 'X'), ['Red Bull Racing', 'Haas F1 Team'])
        self.assertEqual(un.fastest_pit_stop(stops, 'Y'), ['Mercedes'])
        self.assertIsNone(un.fastest_pit_stop(stops, 'Z'))


class Checks(unittest.TestCase):
    def test_session_result_differences(self):
        out = rows(row('AAA', 1, number=1), row('BBB', 2, number=2),
                   row('CCC', 3, number=3, status='Retired', text='R', laps=3))
        same = [dict(driver_number=1, position=1, dnf=False, dns=False),
                dict(driver_number=2, position=2, dnf=False, dns=False),
                dict(driver_number=3, position=None, dnf=True, dns=False)]
        self.assertEqual(un.check_session_result(out, same), [])
        other = [dict(driver_number=1, position=2, dnf=False, dns=False),
                 dict(driver_number=3, position=None, dnf=False, dns=True),
                 dict(driver_number=9, position=3, dnf=False, dns=False)]
        self.assertEqual(len(un.check_session_result(out, other)), 3)

    def test_session_result_reports_a_status_difference_next_to_a_position_difference(self):
        out = rows(row('AAA', 1, number=1), row('BBB', 2, number=2))
        both = [dict(driver_number=1, position=2, dnf=True, dns=False)]
        problems = un.check_session_result(out, both)
        self.assertEqual(len(problems), 2)
        self.assertIn('OpenF1 P2', problems[0])
        self.assertIn('dnf=True', problems[1])

    def test_award_files(self):
        race = dict(EventName='X', outcomes=dict(fastest_lap='AAA', fastest_pit_stop=['Audi']))
        laps = [dict(EventName='X', Driver='AAA', IsFastest=True), dict(EventName='X', Driver='BBB', IsFastest=False)]
        self.assertEqual(un.check_awards(race, laps, [dict(EventName='X', Team='Audi')]), [])
        self.assertEqual(len(un.check_awards(race, [dict(EventName='X', Driver='BBB', IsFastest=True)],
                                             [dict(EventName='X', Team='Ferrari')])), 2)
        self.assertEqual(un.check_awards(race, None, None), [])


# ---------------------------------------------------------------------------------------------
# collect(), with every download mocked

SESSIONS = ['Practice 1', 'Practice 2', 'Practice 3', 'Qualifying', 'Race']
SPRINT = ['Practice 1', 'Sprint Qualifying', 'Sprint', 'Qualifying', 'Race']


def event(name, names, starts, fmt='conventional'):
    out = dict(EventName=name, EventFormat=fmt)
    for i, (session, start) in enumerate(zip(names, starts), 1):
        out[f'Session{i}'] = session
        out[f'Session{i}DateUtc'] = pd.Timestamp(start)
    return out


def schedule(*args, **kwargs):
    return pd.DataFrame([
        event('Done Grand Prix', SPRINT, ['2026-03-06 03:00', '2026-03-06 07:30', '2026-03-07 03:00',
                                          '2026-03-07 07:00', '2026-03-08 04:00'], 'sprint_qualifying'),
        event('Recent Grand Prix', SESSIONS, ['2026-03-17 03:00', '2026-03-17 07:00', '2026-03-18 03:00',
                                              '2026-03-18 07:00', '2026-03-19 05:00']),
        event('Later Grand Prix', SESSIONS, ['2026-03-27 03:00', '2026-03-27 07:00', '2026-03-28 03:00',
                                             '2026-03-28 07:00', '2026-03-29 05:00'])])


FIELD = [('AAA', 'Mercedes'), ('HUL', 'Audi'), ('BBB', 'Mercedes'), ('PER', 'Cadillac F1 Team'), ('BOR', 'Audi'),
         ('BOT', 'Cadillac F1 Team')]


def jolpica_race(key, entries):
    return dict(MRData=dict(RaceTable=dict(Races=[{key: entries}])))


def fake_get_json(calls):
    results = [row(d, i, grid=len(FIELD) + 1 - i, team=t, points=float(len(FIELD) - i)) for i, (d, t) in
               enumerate(FIELD, 1)]
    results[0]['FastestLap'] = dict(rank='1')
    results[-1].update(status='Retired', positionText='R', laps='7')
    quali = [dict(number=str(i), position=str(len(FIELD) + 1 - i), Driver=dict(code=d, familyName=d),
                  Q1=f'1:1{i}.000') for i, (d, _) in enumerate(FIELD, 1)]
    documents = {
        '/2026.json?limit=100': dict(MRData=dict(RaceTable=dict(Races=[
            dict(round='1', raceName='Done', date='2026-03-08', time='05:00:00Z', Circuit=dict(circuitId='a')),
            dict(round='2', raceName='Recent', date='2026-03-19', time='05:00:00Z', Circuit=dict(circuitId='b')),
            dict(round='3', raceName='Later', date='2026-03-29', time='05:00:00Z', Circuit=dict(circuitId='c'))]))),
        '/2026/1/results.json?limit=100': jolpica_race('Results', results),
        '/2026/1/qualifying.json?limit=100': jolpica_race('QualifyingResults', quali),
        '/2026/1/driverStandings.json?limit=100': dict(MRData=dict(StandingsTable=dict(StandingsLists=[dict(
            DriverStandings=[dict(Driver=dict(code=d, familyName=d)) for d, _ in FIELD])]))),
        '/2026/1/constructorStandings.json?limit=100': dict(MRData=dict(StandingsTable=dict(StandingsLists=[dict(
            ConstructorStandings=[dict(Constructor=dict(name=n)) for n in ('Mercedes', 'Audi', 'Cadillac F1 Team')])]))),
        '/sessions?year=2026': [
            dict(session_key=100, session_name='Race', date_start='2026-03-08T04:00:00+00:00', is_cancelled=False),
            dict(session_key=200, session_name='Race', date_start='2026-03-19T05:00:00+00:00', is_cancelled=False),
            dict(session_key=300, session_name='Race', date_start='2026-03-29T05:00:00+00:00', is_cancelled=False)],
        '/laps?session_key=100': [lap(n, 1, 0) for n in range(1, 7)] + [lap(n, 2, 90 + n) for n in range(1, 7)],
        '/overtakes?session_key=100': [overtake(3, 4, 10), overtake(3, 5, 12), overtake(2, 6, 500)],
        '/session_result?session_key=100': [dict(driver_number=1, position=1, dnf=False, dns=False)],
    }

    def get_json(url, missing=None):
        calls.append(url)
        for suffix, document in documents.items():
            if url.endswith(suffix):
                return document
        if url.startswith(ad.OPENF1_API):
            return []
        raise AssertionError(f'unexpected request {url}')
    return get_json


class Collect(unittest.TestCase):
    def run_collect(self, **kwargs):
        calls = []
        with tempfile.TemporaryDirectory() as cache, \
                patch.object(fastf1, 'get_event_schedule', schedule), \
                patch.object(ad, 'get_json', fake_get_json(calls)):
            document, checks = un.collect(2026, NOW, cache_dir=cache, **kwargs)
        return document, checks, calls

    def test_a_failed_qualifying_refresh_keeps_the_cached_order(self):
        calls = []
        inner = fake_get_json(calls)
        refreshed = []

        def get_json(url, missing=None):
            if url.endswith('/2026/1/qualifying.json?limit=100'):
                if refreshed:
                    raise ad.DownloadError('Jolpica is down')
                refreshed.append(url)
                document = inner(url, missing)
                return jolpica_race('QualifyingResults', [{k: v for k, v in q.items() if k != 'Q1'} for q in
                                                          document['MRData']['RaceTable']['Races'][0]['QualifyingResults']])
            return inner(url, missing)
        with tempfile.TemporaryDirectory() as cache, \
                patch.object(fastf1, 'get_event_schedule', schedule), patch.object(ad, 'get_json', get_json):
            document, _ = un.collect(2026, NOW, cache_dir=cache)
        race = document['races'][0]
        self.assertEqual(race['EventName'], 'Done Grand Prix')
        self.assertTrue(any('qualifying times not refreshed' in n for n in race['notes']))

    def test_only_completed_races_are_requested(self):
        document, _, calls = self.run_collect()
        self.assertEqual([r['EventName'] for r in document['races']], ['Done Grand Prix'])
        self.assertTrue(any('/2026/1/results.json' in url for url in calls))
        for url in calls:
            # Round 2 started 19 hours before NOW and round 3 is still to come: neither is read.
            self.assertNotRegex(url, r'/2026/[23]/')
            self.assertNotRegex(url, r'session_key=[23]00')

    def test_record(self):
        stops = [dict(EventName='Done Grand Prix', Team='Audi', Duration=2.0, Irregular=False)]
        document, checks, _ = self.run_collect(
            stops=stops, winners=[dict(EventName='Done Grand Prix', Team='Ferrari')],
            fastest_laps=[dict(EventName='Done Grand Prix', Driver='AAA', IsFastest=True)])
        self.assertEqual(document['assumptions'], un.ASSUMPTIONS)
        race = document['races'][0]
        self.assertEqual((race['Round'], race['RaceStartUtc']), (1, '2026-03-08T04:00:00Z'))
        self.assertEqual(race['QualifyingStartUtc'], '2026-03-07T07:00:00Z')
        self.assertEqual(race['SprintQualifyingStartUtc'], '2026-03-06T07:30:00Z')
        self.assertEqual(race['LockUtc'], '2026-03-06T07:30:00Z')
        outcomes = race['outcomes']
        self.assertEqual(outcomes['top5'], ['AAA', 'HUL', 'BBB', 'PER', 'BOR'])
        self.assertEqual((outcomes['pole'], outcomes['fastest_lap']), ('BOT', 'AAA'))
        self.assertEqual((outcomes['biggest_gainer'], outcomes['biggest_loser']), (['AAA'], ['BOT']))
        self.assertEqual(outcomes['lap1_shaker'], ['BBB'])
        self.assertEqual((outcomes['q1_basement'], outcomes['q1_no_time']), ('BOT', []))
        self.assertEqual([c['Team'] for c in outcomes['constructors']], ['Mercedes', 'Audi', 'Cadillac'])
        self.assertEqual(outcomes['fastest_pit_stop'], ['Audi'])
        self.assertEqual(outcomes['efficient_duo'], dict(gaps=dict(Mercedes=2, Audi=3, Cadillac=20),
                                                         teams=['Mercedes']))
        self.assertEqual(outcomes['caddy_vs_audi'], ['HUL', 'PER', 'BOR', 'BOT'])
        self.assertEqual(outcomes['first_dnf'], dict(drivers=['BOT'], teams=['Cadillac'], lap=8, void=False,
                                                     none=False))
        self.assertEqual(race['standings_after'], dict(drivers=[d for d, _ in FIELD],
                                                       constructors=['Mercedes', 'Audi', 'Cadillac']))
        self.assertEqual([r['Lap1Overtakes'] for r in race['drivers']], [0, 0, 2, 0, 0, 0])
        self.assertEqual([r['Lap1Gain'] for r in race['drivers']], [5, 3, 1, -1, -3, -5])
        problems = checks['Done Grand Prix']
        self.assertTrue(any('winners list says Ferrari' in p for p in problems))
        self.assertTrue(any('expected 22 and 11' in p for p in problems))
        self.assertFalse(any('fastest lap' in p for p in problems))

    def test_a_race_without_a_jolpica_result_is_left_out_and_reported(self):
        with patch.object(un, 'classification', return_value=[]):
            document, checks, _ = self.run_collect()
        self.assertEqual(document['races'], [])
        self.assertTrue(any('left out' in line for line in checks['Done Grand Prix']))

    def test_dump_round_trips_with_one_driver_per_line(self):
        document, _, _ = self.run_collect()
        text = un.dump(document)
        self.assertEqual(json.loads(text), json.loads(json.dumps(document)))
        self.assertEqual(sum(line.lstrip().startswith('{"Driver"') for line in text.splitlines()), len(FIELD))


if __name__ == '__main__':
    unittest.main()
