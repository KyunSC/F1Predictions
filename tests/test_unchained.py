"""Offline tests for the UNCHAINED RaceWeek picks (predict_unchained.py). No network, no files."""
import copy
import dataclasses
import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import collect_award_data as ad
import predict_unchained as pu

YEAR = 2026
TEAMS = sorted(ad.TEAMS[YEAR])
# Two drivers per team, strongest first; the four Caddy vs Audi drivers sit in their real teams.
DRIVERS = ['AAA', 'AAB', 'BBA', 'BBB', 'HUL', 'BOR', 'PER', 'BOT', 'CCA', 'CCB', 'DDA', 'DDB', 'EEA', 'EEB',
           'FFA', 'FFB', 'GGA', 'GGB', 'HHA', 'HHB', 'IIA', 'IIB']
TEAM_ORDER = ['McLaren', 'Mercedes', 'Audi', 'Cadillac', 'Ferrari', 'Red Bull Racing', 'Williams', 'Racing Bulls',
              'Aston Martin', 'Alpine', 'Haas F1 Team']
TEAM_OF = {d: TEAM_ORDER[i // 2] for i, d in enumerate(DRIVERS)}
FIRST_START = pd.Timestamp('2026-03-08 05:00', tz='UTC')
SIMS = 3000


def make_race(k, seed=None, dnfs=1, practice=True):
    """A synthetic finished race in the collector's schema. Driver i is better than driver i + 1
    on average; `dnfs` cars from the back of the entry list retire."""
    rng = np.random.default_rng(100 + k if seed is None else seed)
    n = len(DRIVERS)
    pace = -np.arange(n) / 4.0
    quali = list(np.argsort(-(pace + rng.normal(0, 0.8, n))))
    retired = list(rng.choice(np.arange(n // 2, n), size=dnfs, replace=False)) if dnfs else []
    race = pace + rng.normal(0, 0.8, n)
    laps = {i: 60 for i in range(n)}
    for j, i in enumerate(retired):
        laps[i] = 5 + 10 * j
        race[i] = -100 + laps[i]
    order = list(np.argsort(-race))
    start = FIRST_START + timedelta(days=7 * k)
    lock = start - timedelta(hours=22)
    overtakes = rng.poisson(0.5 + np.arange(n) / 15.0)
    fastest = list(np.argsort(-(pace + rng.normal(0, 1.0, n))))
    rows = []
    for position, i in enumerate(order, start=1):
        grid = quali.index(i) + 1
        rows.append(dict(Driver=DRIVERS[i], DriverNumber=str(i + 1), Team=TEAM_OF[DRIVERS[i]], Grid=grid,
                         Position=position, Status='Retired' if i in retired else 'Finished', Laps=laps[i],
                         Points=float(pu.RACE_POINTS[position - 1]) if position <= 10 and i not in retired else 0.0,
                         Classified=i not in retired, Dnf=i in retired, Dns=False, Gain=grid - position,
                         QualiPosition=grid, Q1Seconds=80.0 + grid / 10, Lap1Overtakes=int(overtakes[i]),
                         Lap1Gain=0, FastestLapRank=fastest.index(i) + 1))
    frame = pd.DataFrame(rows)
    points = frame.groupby('Team')['Points'].sum().sort_values(ascending=False, kind='stable')
    gaps = {}
    for team, cars in frame.groupby('Team'):
        gaps[team] = 20 if cars['Dnf'].any() else int(abs(cars['Position'].diff().iloc[-1]))
    first = frame[frame['Dnf']].sort_values('Laps').head(1)
    most = frame['Lap1Overtakes'].max()
    outcomes = dict(
        top5=list(frame['Driver'][:5]), pole=DRIVERS[quali[0]], fastest_lap=DRIVERS[fastest[0]],
        biggest_gainer=list(frame.loc[frame['Gain'] == frame['Gain'].max(), 'Driver']),
        biggest_loser=list(frame.loc[frame['Gain'] == frame['Gain'].min(), 'Driver']),
        lap1_shaker=list(frame.loc[frame['Lap1Overtakes'] == most, 'Driver']) if most > 0 else None,
        q1_basement=DRIVERS[quali[-1]], q1_no_time=[],
        constructors=[dict(Team=t, Points=float(p)) for t, p in points.items()],
        fastest_pit_stop=[TEAM_ORDER[k % 3]],
        efficient_duo=dict(gaps=gaps, teams=[t for t, g in gaps.items() if g == min(gaps.values())]),
        caddy_vs_audi=[d for d in frame['Driver'] if d in pu.CVA_DRIVERS],
        first_dnf=dict(drivers=list(first['Driver']), teams=list(first['Team']),
                       lap=int(first['Laps'].iloc[0]) if len(first) else None, void=False, none=first.empty))
    name = f'Race {k + 1} Grand Prix'
    return dict(EventName=name, Round=k + 1, RaceStartUtc=start, QualifyingStartUtc=lock,
                SprintQualifyingStartUtc=None, LockUtc=lock, drivers=rows, outcomes=outcomes,
                standings_after=dict(drivers=list(DRIVERS), constructors=list(TEAM_ORDER)), notes=[])


def make_races(n=8, **kw):
    return [make_race(k, **kw) for k in range(n)]


def weekend_rows(races, sessions=(('FP1', 30), ('FP3', 6), ('Q', 0))):
    """Practice and qualifying rows for every race: (session, hours before the lock)."""
    rows = []
    for k, race in enumerate(races):
        rng = np.random.default_rng(500 + k)
        for code, hours in sessions:
            ratio = 1 + np.arange(len(DRIVERS)) * 0.001 + np.abs(rng.normal(0, 0.002, len(DRIVERS)))
            for i, d in enumerate(DRIVERS):
                rows.append(dict(EventName=race['EventName'], RaceStartUtc=race['RaceStartUtc'], Session=code,
                                 SessionStartUtc=race['LockUtc'] - timedelta(hours=hours), Driver=d,
                                 Team=TEAM_OF[d], BestLapRatio=float(ratio[i] / ratio.min())))
    return pd.DataFrame(rows)


def stop_rows(races):
    rows = []
    for k, race in enumerate(races):
        rng = np.random.default_rng(900 + k)
        for j, team in enumerate(TEAMS[:10]):
            rows.append(dict(EventName=race['EventName'], RaceStartUtc=race['RaceStartUtc'], Team=team,
                             Duration=round(2.0 + 0.05 * j + abs(rng.normal(0, 0.1)), 2), Irregular=False))
    return pd.DataFrame(rows)


def no_stops():
    return pd.DataFrame(columns=['EventName', 'RaceStartUtc', 'Team', 'Duration', 'Irregular'])


def no_weekend():
    return pd.DataFrame(columns=['EventName', 'Session', 'SessionStartUtc', 'Driver', 'BestLapRatio'])


def run(races, target, weekend=None, stops=None, sims=SIMS):
    return pu.predict(races, target, no_weekend() if weekend is None else weekend,
                      no_stops() if stops is None else stops, TEAMS, n_sims=sims, pit_sims=500)


def scramble(race, seed=7):
    """The same race with a different result: every driver row and outcome is replaced."""
    other = make_race(race['Round'] - 1, seed=seed, dnfs=4)
    changed = copy.deepcopy(race)
    changed['drivers'], changed['outcomes'] = other['drivers'], other['outcomes']
    changed['standings_after'] = dict(drivers=list(reversed(DRIVERS)), constructors=list(reversed(TEAM_ORDER)))
    return changed


def picks(**changes):
    base = dict(top5=[0, 1, 2, 3, 4], pole=0, fastest_lap=0, gainer=20, loser=1, shaker=21, basement=21,
                constructors=[0, 1, 2], pit_stop=0, duo=0, cva=[4, 5, 6, 7], first_dnf=10)
    base.update(changes)
    return base


def one_outcome(**changes):
    """A one-race Outcomes that the default picks() scores nothing on except where changed."""
    d, t = len(DRIVERS), len(TEAMS)
    base = dict(top5=np.array([[10, 11, 12, 13, 14]]), pole=np.array([9]), fastest_lap=np.array([9]),
                gainer=np.zeros((1, d), bool), loser=np.zeros((1, d), bool), shaker=np.zeros((1, d), bool),
                basement=np.array([9]), constructors=np.array([[8, 9, 10]]), pit_stop=np.zeros((1, t), bool),
                duo=np.zeros((1, t), bool), cva=np.array([[7, 6, 5, 4]]), first_dnf=np.zeros((1, t), bool),
                dnf_void=np.array([True]))
    base.update(changes)
    return pu.Outcomes(**base)


def flags(size, *on):
    row = np.zeros((1, size), bool)
    row[0, list(on)] = True
    return row


def points(p, outcome):
    return {c: int(v[0]) for c, v in pu.score(p, outcome).items()}


# ---------------------------------------------------------------------------------------------
# (a) The outcomes file and the leakage boundary


class TrainingRacesTest(unittest.TestCase):
    def setUp(self):
        self.races = make_races(8)

    def test_training_races_start_strictly_before_the_lock(self):
        target = pu.target_meta(self.races[5])
        train = pu.training_races(self.races, target)
        self.assertEqual([r['EventName'] for r in train], [r['EventName'] for r in self.races[:5]])
        self.assertTrue(all(r['RaceStartUtc'] < target['LockUtc'] for r in train))

    def test_the_target_and_later_races_in_the_file_never_train(self):
        target = pu.target_meta(self.races[5])
        names = {r['EventName'] for r in pu.training_races(self.races, target)}
        self.assertNotIn(self.races[5]['EventName'], names)
        self.assertFalse(names & {r['EventName'] for r in self.races[6:]})

    def test_a_target_row_dated_before_its_own_lock_still_never_trains(self):
        # A wrong RaceStartUtc on the target's row must not let its result in.
        races = copy.deepcopy(self.races)
        target = pu.target_meta(races[5])
        races[5]['RaceStartUtc'] = target['LockUtc'] - timedelta(hours=1)
        self.assertNotIn(target['EventName'], {r['EventName'] for r in pu.training_races(races, target)})

    def test_the_target_meta_carries_no_results(self):
        self.assertEqual(set(pu.target_meta(self.races[5])), {'EventName', 'Round', 'RaceStartUtc', 'LockUtc'})

    def test_fitting_on_a_race_at_or_after_the_lock_raises(self):
        target = pu.target_meta(self.races[5])
        with self.assertRaises(ValueError):
            pu.fit_model(self.races[:7], target, no_weekend(), np.full(len(TEAMS), 1 / len(TEAMS)), TEAMS)

    def test_fewer_than_four_earlier_races_raises(self):
        with self.assertRaises(ValueError):
            pu.training_races(self.races, pu.target_meta(self.races[3]))

    def test_the_lock_is_the_earlier_of_qualifying_and_sprint_qualifying(self):
        row = dict(EventName='Sprint Grand Prix', RoundNumber=3, EventFormat='sprint_qualifying',
                   Session1='Practice 1', Session1DateUtc=pd.Timestamp('2026-05-01 16:30'),
                   Session2='Sprint Qualifying', Session2DateUtc=pd.Timestamp('2026-05-01 20:30'),
                   Session3='Sprint', Session3DateUtc=pd.Timestamp('2026-05-02 16:00'),
                   Session4='Qualifying', Session4DateUtc=pd.Timestamp('2026-05-02 20:00'),
                   Session5='Race', Session5DateUtc=pd.Timestamp('2026-05-03 20:00'))
        with patch.object(pu.ad.fastf1, 'get_event_schedule', return_value=pd.DataFrame([row])):
            target = pu.schedule_target(YEAR, 'Sprint Grand Prix')
        self.assertEqual(target['LockUtc'], pd.Timestamp('2026-05-01 20:30', tz='UTC'))
        self.assertEqual(target['RaceStartUtc'], pd.Timestamp('2026-05-03 20:00', tz='UTC'))

    def test_refuses_to_pick_once_qualifying_has_started(self):
        target = pu.target_meta(self.races[5])
        with self.assertRaises(ValueError):
            pu.check_lock(target['LockUtc'], target)
        pu.check_lock(target['LockUtc'] - timedelta(seconds=1), target)


# ---------------------------------------------------------------------------------------------
# (b) The simulation


class SimulationLeakageTest(unittest.TestCase):
    def setUp(self):
        self.races = make_races(8)
        self.target = pu.target_meta(self.races[6])

    def test_the_targets_qualifying_and_race_do_not_reach_the_simulation(self):
        before = run(self.races, self.target)
        races = copy.deepcopy(self.races)
        races[6], races[7] = scramble(races[6]), scramble(races[7])
        after = run(races, self.target)
        np.testing.assert_array_equal(before['sims'].top5, after['sims'].top5)
        np.testing.assert_array_equal(before['sims'].pole, after['sims'].pole)
        np.testing.assert_array_equal(before['sims'].first_dnf, after['sims'].first_dnf)
        self.assertEqual(before['picks'], after['picks'])

    def test_an_earlier_race_does_reach_the_simulation(self):
        # The mutation test above would pass on a model that ignores its data; this one would not.
        before = run(self.races, self.target)
        races = copy.deepcopy(self.races)
        for k in range(6):
            races[k] = scramble(races[k], seed=40 + k)
        after = run(races, self.target)
        self.assertFalse(np.array_equal(before['sims'].top5, after['sims'].top5))

    def test_only_practice_before_the_lock_is_read(self):
        lock = self.target['LockUtc']
        weekend = weekend_rows(self.races)
        mine = weekend['EventName'] == self.target['EventName']
        scores = pu.practice_scores(weekend, self.target['EventName'], lock)
        late = weekend.copy()
        # Qualifying rows, even dated before the lock, and practice at or after the lock change nothing.
        late.loc[mine & (late['Session'] == 'Q'), ['SessionStartUtc', 'BestLapRatio']] = [lock - timedelta(hours=1), 9.0]
        extra = late[mine & (late['Session'] == 'FP3')].assign(Session='FP2', SessionStartUtc=lock, BestLapRatio=5.0)
        sprint = late[mine & (late['Session'] == 'FP3')].assign(Session='SQ', BestLapRatio=7.0)
        late = pd.concat([late, extra, sprint], ignore_index=True)
        pd.testing.assert_series_equal(scores, pu.practice_scores(late, self.target['EventName'], lock))
        self.assertEqual(len(scores), len(DRIVERS))

    def test_target_qualifying_rows_do_not_change_the_picks(self):
        weekend = weekend_rows(self.races)
        before = run(self.races, self.target, weekend)
        changed = weekend.copy()
        mask = (changed['EventName'] == self.target['EventName']) & (changed['Session'] == 'Q')
        changed.loc[mask, 'BestLapRatio'] = changed.loc[mask, 'BestLapRatio'].to_numpy()[::-1]
        after = run(self.races, self.target, changed)
        np.testing.assert_array_equal(before['sims'].pole, after['sims'].pole)
        self.assertEqual(before['picks'], after['picks'])

    def test_practice_before_the_lock_is_used(self):
        weekend = weekend_rows(self.races)
        with_practice = run(self.races, self.target, weekend)
        self.assertTrue(any('practice before the lock used' in n for n in with_practice['model'].notes))
        self.assertFalse(np.array_equal(with_practice['model'].mu_q, run(self.races, self.target)['model'].mu_q))

    def test_pit_stops_at_or_after_the_lock_are_not_used(self):
        stops = stop_rows(self.races)
        lock = self.target['LockUtc']
        before = pu.pit_probabilities(stops, lock, TEAMS, n_sims=500)
        changed = stops.copy()
        changed.loc[changed['RaceStartUtc'] >= lock, 'Duration'] = 1.0
        np.testing.assert_array_equal(before, pu.pit_probabilities(changed, lock, TEAMS, n_sims=500))
        self.assertAlmostEqual(before.sum(), 1.0)

    def test_a_training_rows_form_uses_only_earlier_races(self):
        frames = [pu.race_frame(r, pd.Series(dtype=float)) for r in self.races[:6]]
        rows = pu.training_rows(frames)
        changed = [f.copy() for f in frames]
        changed[5][['Zq', 'Zr', 'Zfl']] = 3.0
        again = pu.training_rows(changed)
        last = slice(len(rows) - len(DRIVERS), None)
        for column in ('FormQ', 'FormR', 'FormFl'):
            np.testing.assert_array_equal(rows[column].to_numpy()[last], again[column].to_numpy()[last])


class SimulationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.races = make_races(10)
        cls.result = run(cls.races, pu.target_meta(cls.races[9]), stops=stop_rows(cls.races))
        cls.sims, cls.model = cls.result['sims'], cls.result['model']

    def test_shapes_and_one_winner_per_single_category(self):
        s = self.sims
        self.assertEqual(s.top5.shape, (SIMS, 5))
        self.assertTrue(all(len(set(row)) == 5 for row in s.top5[:200]))
        self.assertTrue(all(len(set(row)) == 3 for row in s.constructors[:200]))
        self.assertTrue((s.pit_stop.sum(axis=1) == 1).all())
        self.assertTrue((s.first_dnf.sum(axis=1) <= 1).all())
        self.assertTrue((s.gainer.sum(axis=1) >= 1).all() and (s.loser.sum(axis=1) >= 1).all())
        self.assertTrue((np.sort(s.cva, axis=1) == np.sort(np.array(self.model.cva))).all())

    def test_the_strongest_driver_wins_most_often(self):
        # The model's driver order is the latest race's classification, not DRIVERS.
        most = lambda values: DRIVERS.index(self.model.drivers[np.bincount(values).argmax()])
        self.assertLess(most(self.sims.top5[:, 0]), 3)
        self.assertLess(most(self.sims.pole), 3)
        self.assertGreater(most(self.sims.basement), len(DRIVERS) - 6)

    def test_a_fixed_seed_repeats_and_another_seed_differs(self):
        again = pu.simulate(self.model, SIMS, pu.SEED)
        np.testing.assert_array_equal(self.sims.top5, again.top5)
        self.assertFalse(np.array_equal(self.sims.top5, pu.simulate(self.model, SIMS, pu.SEED + 1).top5))

    def test_a_retired_car_is_classified_behind_the_finishers_and_cannot_be_voided_alone(self):
        model = copy.copy(self.model)
        model.p_dnf = np.zeros(len(DRIVERS))
        model.p_dnf[0] = 1.0
        sims = pu.simulate(model, 500, 1)
        self.assertFalse((sims.top5 == 0).any())
        self.assertTrue(sims.first_dnf[:, model.team_index[0]].all())
        self.assertFalse(sims.dnf_void.any())
        self.assertFalse(sims.duo[:, model.team_index[0]].any())

    def test_a_team_without_two_cars_has_the_dnf_gap_as_in_the_outcomes_file(self):
        model = copy.copy(self.model)
        index = np.array(model.team_index)
        lone, crowded = index[0], index[-1]
        self.assertNotEqual(lone, crowded)
        mate = [i for i in np.flatnonzero(index == lone) if i != 0][0]
        index[mate] = crowded  # one team with a single car, one with three
        model.team_index = index
        model.p_dnf = np.zeros(len(DRIVERS))
        for team in set(index) - {lone, crowded}:
            model.p_dnf[np.flatnonzero(index == team)[0]] = 1.0  # every two-car team loses a car
        sims = pu.simulate(model, 200, 1)
        self.assertTrue(sims.duo.all())  # every team sits on the DNF gap, so all tie, the lone car's too

    def test_a_classified_retirement_scores_its_points_for_the_constructors(self):
        model = copy.copy(self.model)
        model.p_dnf = np.ones(len(DRIVERS))
        model.p_dnf[0] = 0.0  # one finisher, P1 every time
        model.dnf_fractions = np.array([0.96])  # every other car retires past 90%: classified, scoring
        sims = pu.simulate(model, 300, 1)
        leader = model.team_index[0]
        # The finisher's 25 points are beaten whenever another team's classified pair takes P2 and P3.
        self.assertTrue((sims.constructors[:, 0] != leader).any())
        model.dnf_fractions = np.array([0.3])  # early retirements score nothing
        self.assertTrue((pu.simulate(model, 300, 1).constructors[:, 0] == leader).all())

    def test_a_team_without_a_car_wins_neither_the_duo_nor_a_constructors_place(self):
        model = copy.copy(self.model)
        index = np.array(model.team_index)
        empty, host = index[0], index[-1]
        index[index == empty] = host  # the empty team's cars race for another team
        model.team_index = index
        model.p_dnf = np.zeros(len(DRIVERS))
        for team in set(index) - {host}:
            model.p_dnf[np.flatnonzero(index == team)[0]] = 1.0  # every entered team sits on the DNF gap
        sims = pu.simulate(model, 300, 1)
        self.assertFalse(sims.duo[:, empty].any())
        self.assertTrue(sims.duo[:, host].all())
        self.assertFalse((sims.constructors == empty).any())

    def test_a_shared_retirement_lap_can_void_the_card_at_any_lap(self):
        model = copy.copy(self.model)
        model.p_dnf = np.ones(len(DRIVERS))
        model.dnf_fractions = np.array([0.5])  # everyone retires around half distance
        model.p_void = 1.0
        self.assertGreater(pu.simulate(model, 500, 1).dnf_void.mean(), 0.5)
        model.p_void = 0.0
        self.assertFalse(pu.simulate(model, 500, 1).dnf_void.any())

    def test_no_retirement_means_no_first_dnf(self):
        model = copy.copy(self.model)
        model.p_dnf = np.zeros(len(DRIVERS))
        sims = pu.simulate(model, 200, 1)
        self.assertFalse(sims.first_dnf.any())
        self.assertFalse(sims.dnf_void.any())

    def test_dnf_rates_shrink_to_the_field_rate(self):
        frames = [pu.race_frame(r, pd.Series(dtype=float)) for r in self.races[:9]]
        rates = pu.dnf_rates(frames, DRIVERS + ['NEW'])
        self.assertAlmostEqual(rates[-1], 9 / (9 * len(DRIVERS)))
        self.assertTrue((rates[:11] < rates[-1]).all())  # the front half never retires in make_race

    def test_rank_scores_give_the_best_the_highest_score(self):
        scores = pu.rank_scores(pd.Series({'a': 1, 'b': 2, 'c': 3, 'd': None}))
        self.assertGreater(scores['a'], scores['b'])
        self.assertAlmostEqual(scores['b'], 0.0)
        self.assertNotIn('d', scores.index)

    def test_form_shrinks_a_new_driver_to_the_team(self):
        frames = [pu.race_frame(r, pd.Series(dtype=float)) for r in self.races[:6]]
        out = pu.form(frames, 'Zq', ['AAA', 'NEW'], ['McLaren', 'McLaren'])
        team = pd.concat(frames).query("Team == 'McLaren'")
        self.assertGreater(out[0], 0)
        self.assertGreater(out[1], 0)
        self.assertLess(abs(out[1]), team['Zq'].max())
        np.testing.assert_array_equal(pu.form([], 'Zq', ['AAA'], ['McLaren']), [0.0])


# ---------------------------------------------------------------------------------------------
# (c) Scoring and the choice of picks


class Lap1ModelTest(unittest.TestCase):
    def test_a_race_without_any_counts_is_skipped_whatever_its_dtype(self):
        counted = pd.DataFrame(dict(Driver=['AAA', 'BBB'], GridSlot=[1, 2], Lap1Overtakes=[1, 3]))
        missing = pd.DataFrame(dict(Driver=['AAA', 'BBB'], GridSlot=[2, 1],
                                    Lap1Overtakes=pd.Series([None, None], dtype=object)))
        rate, multiplier = pu.lap1_model([missing, counted], ['AAA', 'BBB'], 2)
        expected = pu.lap1_model([counted], ['AAA', 'BBB'], 2)
        self.assertEqual(rate.dtype, float)
        self.assertEqual(multiplier.dtype, float)
        np.testing.assert_allclose(rate, expected[0])
        np.testing.assert_allclose(multiplier, expected[1])
        np.random.default_rng(0).poisson(rate * multiplier)  # must be numeric


class Pass7Test(unittest.TestCase):
    def test_the_card_is_checked_when_caddy_vs_audi_cannot_be_picked(self):
        races = make_races(8)
        original = pu.fit_model
        model_without = lambda *a, **k: dataclasses.replace(original(*a, **k), cva=())
        with patch.object(pu, 'fit_model', side_effect=model_without), \
                patch.object(pu, 'check_picks', wraps=pu.check_picks) as check:
            result = run(races, pu.target_meta(races[-1]))
        self.assertEqual(result['picks']['cva'], [-1, -2, -3, -4])
        self.assertEqual(check.call_count, 1)

    def test_a_saved_card_is_not_replaced_after_the_real_lock(self):
        import tempfile
        from pathlib import Path
        target = pu.target_meta(make_races(3)[-1])
        lock = target['LockUtc']
        with tempfile.TemporaryDirectory() as tmp:
            card = Path(tmp) / 'picks.json'
            pu.check_overwrite(card, target, clock=lock + pd.Timedelta(hours=1))  # nothing saved yet
            card.write_text('{}')
            pu.check_overwrite(card, target, clock=lock - pd.Timedelta(hours=1))  # still before the lock
            with self.assertRaisesRegex(ValueError, 'unknown write time'):
                pu.check_overwrite(card, target, clock=lock)
            card.write_text(json.dumps(dict(written_at='2026-11-23T10:00:00+00:00')))  # a replay after the lock
            with self.assertRaisesRegex(ValueError, r'written at 2026-11-23T10:00:00\+00:00'):
                pu.check_overwrite(card, target, clock=lock)


class Pass6Test(unittest.TestCase):
    def test_a_pit_stop_fit_that_does_not_converge_falls_back_to_uniform(self):
        races = make_races(8)
        stops = stop_rows(races)
        with patch.object(pu.pp, 'censored_normal', side_effect=RuntimeError('did not converge')) as fit:
            probs = pu.pit_probabilities(stops, pu.target_meta(races[-1])['LockUtc'], TEAMS)
        self.assertTrue(fit.called)
        np.testing.assert_allclose(probs, 1 / len(TEAMS))

    def test_pit_stop_rows_that_disagree_with_the_outcomes_cost_the_category(self):
        races = make_races(8)
        target = pu.target_meta(races[-1])
        stops = stop_rows(races[:7])
        starts = {r['EventName']: r['RaceStartUtc'] for r in races}
        notes = []
        good = pu.pit_probabilities(stops, target['LockUtc'], TEAMS, n_sims=500, notes=notes, starts=starts)
        self.assertFalse(any('uniform' in n for n in notes))
        moved = stops.copy()
        moved.loc[moved['EventName'] == races[2]['EventName'], 'RaceStartUtc'] -= pd.Timedelta(days=1)
        probs = pu.pit_probabilities(moved, target['LockUtc'], TEAMS, n_sims=500, notes=notes, starts=starts)
        np.testing.assert_allclose(probs, 1 / len(TEAMS))
        self.assertTrue(any('disagree on the race start' in n for n in notes))
        self.assertFalse(np.allclose(good, 1 / len(TEAMS)))

    def test_pit_stops_of_a_race_the_outcomes_do_not_place_before_the_lock_are_not_used(self):
        races = make_races(8)
        target = pu.target_meta(races[-1])
        starts = {r['EventName']: r['RaceStartUtc'] for r in races[:7]}  # as after as_of: no target
        stops = stop_rows(races[:7])
        good = pu.pit_probabilities(stops, target['LockUtc'], TEAMS, n_sims=500, starts=starts)
        # The target's own stops, stamped with a start before the lock.
        leaked = stop_rows(races[-1:]).assign(RaceStartUtc=target['LockUtc'] - pd.Timedelta(hours=1),
                                              Team=TEAMS[-1], Duration=1.0)
        with_leak = pd.concat([stops, leaked], ignore_index=True)
        np.testing.assert_array_equal(
            good, pu.pit_probabilities(with_leak, target['LockUtc'], TEAMS, n_sims=500, starts=starts))

    def test_pit_stop_teams_that_match_no_entered_team_fall_back_to_uniform(self):
        races = make_races(8)
        target = pu.target_meta(races[-1])
        notes = []
        fitted = pd.Series({'Somebody Else': 1.0})
        with patch.object(pu.pp, 'censored_normal', return_value=dict(probs=fitted)):
            probs = pu.pit_probabilities(stop_rows(races[:7]), target['LockUtc'], TEAMS, n_sims=500, notes=notes)
        np.testing.assert_allclose(probs, 1 / len(TEAMS))
        self.assertTrue(any('no fitted team matches' in n for n in notes))

    def test_a_dhl_event_id_that_does_not_match_is_refused(self):
        name = next(iter(pu.ad.DHL_EVENT_IDS[2026]))
        start = pd.Timestamp('2026-03-08 04:00', tz='UTC')
        rows = pd.DataFrame([dict(EventName=name, RaceStartUtc=start, EventId=-1, Team='Ferrari',
                                  Duration=2.1, Irregular=False)])
        with self.assertRaisesRegex(ValueError, 'does not match'):
            pu.check_stops(rows, {})
        pu.check_stops(rows.assign(EventId=pu.ad.DHL_EVENT_IDS[2026][name]), {})

    def test_a_stops_file_for_another_year_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'stops.json'
            path.write_text(json.dumps(dict(year=2025, rows=[])))
            with self.assertRaisesRegex(ValueError, 'is for 2025'):
                pu.load_stops(path, 2026)

    def test_too_few_pit_stop_races_is_noted(self):
        races = make_races(8)
        target = pu.target_meta(races[-1])
        notes = []
        pu.pit_probabilities(no_stops(), target['LockUtc'], TEAMS, notes=notes)
        self.assertTrue(any('0 earlier races with DHL stops' in n for n in notes))

    def test_practice_left_out_for_too_few_rows_is_noted(self):
        races = make_races(10)
        target = pu.target_meta(races[9])
        weekend = weekend_rows(races)
        with patch.object(pu, 'MIN_ROWS', 10 ** 6):
            notes = run(races, target, weekend)['model'].notes
        self.assertTrue(any('practice before the lock not used' in n for n in notes))
        self.assertFalse(any('practice before the lock used' in n for n in notes))

    def test_bad_pit_stop_rows_cost_only_the_pit_stop_category(self):
        races = make_races(8)
        target = pu.target_meta(races[-1])
        notes = []
        with patch.object(pu.pp, 'team_bests', side_effect=ValueError('X Grand Prix: DHL lists no regular stop')):
            probs = pu.pit_probabilities(stop_rows(races), target['LockUtc'], TEAMS, notes=notes)
            result = run(races, target, stops=stop_rows(races))
        np.testing.assert_allclose(probs, 1 / len(TEAMS))
        self.assertTrue(any('no regular stop' in n for n in notes))
        self.assertTrue(any('fastest pit stop: uniform' in n for n in result['model'].notes))

    def test_an_undecided_first_dnf_is_not_scored_and_not_counted_as_void(self):
        races = make_races(6)
        o = races[-1]['outcomes']
        o['first_dnf'] = dict(drivers=['AAA', 'BBB'], teams=[TEAMS[0], TEAMS[1]], lap=3, void=None, none=False)
        out = pu.actual_outcomes(o, DRIVERS, TEAMS)
        self.assertTrue(out.dnf_void[0])
        self.assertFalse(out.first_dnf.any())
        o['first_dnf'] = dict(drivers=[], teams=[], lap=None, void=False, none=True)
        self.assertFalse(pu.actual_outcomes(o, DRIVERS, TEAMS).dnf_void[0])  # nobody retired: a miss, as before
        missing = {k: v for k, v in o.items() if k != 'first_dnf'}  # no record at all: not known either
        self.assertTrue(pu.actual_outcomes(missing, DRIVERS, TEAMS).dnf_void[0])
        self.assertFalse(pu.actual_outcomes(missing, DRIVERS, TEAMS).first_dnf.any())
        frame = pd.DataFrame(dict(Dnf=[True, True, False], Laps=[3, 3, 50], LapFraction=[0.05, 0.05, np.nan]))
        undecided = dict(outcomes=dict(first_dnf=dict(void=None)))
        decided = dict(outcomes=dict(first_dnf=dict(void=True)))
        self.assertEqual(pu.dnf_timing([undecided], [frame])[1], 0.5)          # prior only
        self.assertEqual(pu.dnf_timing([decided], [frame])[1], 2 / 3)

    def test_the_first_dnf_pick_ignores_voided_weekends(self):
        from types import SimpleNamespace
        first = np.zeros((6, 3), dtype=bool)
        first[[0, 1, 2], 0] = True   # team 0 is first out three times, twice in a voided weekend
        first[[3, 4], 1] = True
        void = np.array([True, True, False, False, False, False])
        self.assertEqual(pu.first_dnf_pick(SimpleNamespace(first_dnf=first, dnf_void=void)), 1)
        self.assertEqual(pu.first_dnf_pick(SimpleNamespace(first_dnf=first, dnf_void=np.zeros(6, bool))), 0)


class BasementTest(unittest.TestCase):
    def test_the_basement_is_the_slowest_driver_with_a_time(self):
        order = np.array([[0, 1, 2, 3], [3, 2, 1, 0], [1, 0, 3, 2]])
        np.testing.assert_array_equal(pu.basement_of(order, np.array([0, 1, 9])), [3, 1, 1])

    def test_the_no_time_rate_comes_from_the_training_races_and_moves_the_basement(self):
        races = make_races(6)
        self.assertEqual(pu.no_time_rate(races), 0.0)
        for race in races:
            last = max(race['drivers'], key=lambda d: d['QualiPosition'])
            last['Q1Seconds'] = None
        self.assertAlmostEqual(pu.no_time_rate(races), 1 / len(DRIVERS))
        model = pu.fit_model(races[:-1], pu.target_meta(races[-1]), pd.DataFrame(weekend_rows(races)),
                             np.full(len(TEAMS), 1 / len(TEAMS)), TEAMS)
        self.assertAlmostEqual(model.p_no_time, 1 / len(DRIVERS))
        sims = pu.simulate(model, 2000, 1)
        plain = pu.simulate(dataclasses.replace(model, p_no_time=0.0), 2000, 1)
        np.testing.assert_array_equal(sims.top5, plain.top5)  # nothing else moves
        np.testing.assert_array_equal(sims.pole, plain.pole)
        moved = (sims.basement != plain.basement).mean()
        self.assertGreater(moved, 0.4)  # about 1 - (1 - 1/d)^d of the weekends lose their last driver
        self.assertLess(moved, 0.9)


class UnfinishedRaceTest(unittest.TestCase):
    def test_a_race_without_a_classification_is_not_a_finished_race(self):
        import json
        import tempfile
        from pathlib import Path
        races = make_races(3)
        empty = dict(races[-1], drivers=[])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'outcomes.json'
            path.write_text(json.dumps(dict(races=[*races[:2], empty]), default=str))
            loaded = pu.load_outcomes(path)
            self.assertEqual([r['EventName'] for r in loaded], [r['EventName'] for r in races[:2]])
            card = Path(tmp) / 'card.json'
            card.write_text(json.dumps(dict(event=empty['EventName'], year=2031, picks={}, drivers=[], teams=[])))
            with self.assertRaisesRegex(ValueError, 'no outcomes'):
                pu.score_saved(card, [*races[:2], empty])
            self.assertEqual(pu.saved_year(card, 2026), 2031)  # the card's own season, not the default
            card.write_text(json.dumps(dict(event='X')))
            self.assertEqual(pu.saved_year(card, 2026), 2026)


class ScoreOutputTest(unittest.TestCase):
    def test_scoring_prints_the_rule_readings(self):
        import contextlib
        import io
        points = {c: 0 for c in pu.CATEGORIES}
        out = io.StringIO()
        with patch.object(pu, 'load_outcomes', return_value=[]), patch.object(pu, 'saved_year', return_value=2026), \
                patch.object(pu, 'score_saved', return_value=(dict(event='X Grand Prix', expected_total=1.0), points)), \
                contextlib.redirect_stdout(out):
            pu.main(['--score', 'picks.json'])
        for reading in pu.ASSUMPTIONS:
            self.assertIn(reading, out.getvalue())


class AsOfTest(unittest.TestCase):
    def test_now_cuts_races_sessions_and_pit_stops_alike(self):
        races = make_races(8)
        stops = stop_rows(races)
        weekend = pd.DataFrame(dict(EventName=[r['EventName'] for r in races],
                                    SessionStartUtc=[r['RaceStartUtc'] - timedelta(days=2) for r in races]))
        now = races[5]['RaceStartUtc'] + timedelta(hours=1)  # race 6 has started but is not final
        kept, sessions, kept_stops = pu.as_of(now, races, weekend, stops)
        names = [r['EventName'] for r in races[:5]]
        self.assertEqual([r['EventName'] for r in kept], names)
        self.assertEqual(sorted(set(kept_stops['EventName'])), sorted(names))
        self.assertEqual(len(sessions), 6)
        self.assertTrue((kept_stops['RaceStartUtc'] < now).all())

    def test_a_session_too_recent_for_the_collector_is_left_out(self):
        start = pd.Timestamp('2026-11-20 02:30', tz='UTC')
        weekend = pd.DataFrame(dict(EventName=['A', 'A'], SessionStartUtc=[start - timedelta(hours=6), start]))
        stops = pd.DataFrame(dict(EventName=[], RaceStartUtc=pd.to_datetime([], utc=True)))
        _, sessions, _ = pu.as_of(start + timedelta(hours=1), [], weekend, stops)
        self.assertEqual(list(sessions['SessionStartUtc']), [start - timedelta(hours=6)])
        _, sessions, _ = pu.as_of(start + pu.ad.SESSION_DELAY, [], weekend, stops)
        self.assertEqual(len(sessions), 2)


class ScoreTest(unittest.TestCase):
    def test_nothing_right_scores_only_the_voided_dnf(self):
        self.assertEqual(sum(points(picks(), one_outcome()).values()), 0)

    def test_top5_exact_slots_and_the_wrong_slot_bonus(self):
        out = points(picks(), one_outcome(top5=np.array([[0, 2, 1, 13, 4]])))
        self.assertEqual(out['top5'], 4 + 3 + 3 + 0 + 12)
        self.assertEqual(out['grid_oracle'], 0)

    def test_grid_oracle_needs_all_five_in_any_order(self):
        out = points(picks(), one_outcome(top5=np.array([[4, 3, 2, 1, 0]])))
        self.assertEqual(out['top5'], 3 * 4 + 7)
        self.assertEqual(out['grid_oracle'], pu.GRID_ORACLE)

    def test_single_driver_categories(self):
        d = len(DRIVERS)
        out = points(picks(), one_outcome(pole=np.array([0]), fastest_lap=np.array([0]), basement=np.array([21]),
                                          gainer=flags(d, 20, 3), loser=flags(d, 1), shaker=flags(d, 21, 2)))
        self.assertEqual((out['pole'], out['fastest_lap'], out['basement']), (6, 5, 7))
        self.assertEqual((out['gainer'], out['loser'], out['shaker']), (5, 5, 7))

    def test_constructors_pay_by_slot(self):
        out = points(picks(), one_outcome(constructors=np.array([[0, 2, 1]])))
        self.assertEqual(out['constructors'], 4)
        out = points(picks(), one_outcome(constructors=np.array([[9, 1, 2]])))
        self.assertEqual(out['constructors'], 6 + 8)

    def test_clean_sweep_needs_p1_pole_and_the_constructor_winner(self):
        full = one_outcome(top5=np.array([[0, 11, 12, 13, 14]]), pole=np.array([0]),
                           constructors=np.array([[0, 9, 10]]))
        self.assertEqual(points(picks(), full)['clean_sweep'], pu.CLEAN_SWEEP)
        for miss in (dict(pole=np.array([1])), dict(top5=np.array([[1, 0, 12, 13, 14]])),
                     dict(constructors=np.array([[1, 0, 10]]))):
            partial = one_outcome(**{**dict(top5=full.top5, pole=full.pole, constructors=full.constructors), **miss})
            self.assertEqual(points(picks(), partial)['clean_sweep'], 0)

    def test_pit_wall_master_needs_all_three_constructors_and_the_pit_stop(self):
        t = len(TEAMS)
        full = one_outcome(constructors=np.array([[0, 1, 2]]), pit_stop=flags(t, 0, 5))
        out = points(picks(), full)
        self.assertEqual((out['constructors'], out['pit_stop'], out['pit_wall']), (18, 4, 5))
        self.assertEqual(points(picks(), one_outcome(constructors=np.array([[0, 1, 2]])))['pit_wall'], 0)
        self.assertEqual(points(picks(), one_outcome(constructors=np.array([[0, 2, 1]]), pit_stop=flags(t, 0)))['pit_wall'], 0)

    def test_efficient_duo_pays_every_tied_team(self):
        t = len(TEAMS)
        self.assertEqual(points(picks(), one_outcome(duo=flags(t, 0, 3)))['duo'], 15)
        self.assertEqual(points(picks(duo=1), one_outcome(duo=flags(t, 0, 3)))['duo'], 0)

    def test_caddy_vs_audi_slots_and_the_perfect_bonus(self):
        self.assertEqual(points(picks(), one_outcome(cva=np.array([[4, 5, 6, 7]])))['cva'], 13)
        self.assertEqual(points(picks(), one_outcome(cva=np.array([[4, 5, 7, 6]])))['cva'], 4)
        self.assertEqual(points(picks(), one_outcome(cva=np.full((1, 4), -1)))['cva'], 0)

    def test_first_dnf_hit_miss_void_and_no_retirement(self):
        t = len(TEAMS)
        live = dict(dnf_void=np.array([False]))
        self.assertEqual(points(picks(), one_outcome(first_dnf=flags(t, 10), **live))['first_dnf'], 8)
        self.assertEqual(points(picks(), one_outcome(first_dnf=flags(t, 3), **live))['first_dnf'], -2)
        self.assertEqual(points(picks(), one_outcome(**live))['first_dnf'], -2)  # nobody retired
        self.assertEqual(points(picks(), one_outcome(first_dnf=flags(t, 10)))['first_dnf'], 0)  # voided

    def test_actual_outcomes_score_like_the_arrays(self):
        race = make_race(3)
        o = race['outcomes']
        names = dict(top5=o['top5'], pole=o['pole'], fastest_lap=o['fastest_lap'], gainer=o['biggest_gainer'][0],
                     loser=o['biggest_loser'][0], shaker=o['lap1_shaker'][0], basement=o['q1_basement'],
                     constructors=[c['Team'] for c in o['constructors'][:3]], pit_stop=o['fastest_pit_stop'][0],
                     duo=o['efficient_duo']['teams'][0], cva=o['caddy_vs_audi'], first_dnf=o['first_dnf']['teams'][0])
        out = pu.score_actual(names, race, DRIVERS, TEAMS)
        self.assertEqual(out['top5'], sum(pu.TOP5_EXACT))
        self.assertEqual(sum(out.values()), 37 + 6 + 5 + 5 + 5 + 7 + 7 + 18 + 4 + 15 + 13 + 8 + 5 + 6 + 5)

    def test_a_driver_the_model_never_saw_scores_nothing_and_breaks_nothing(self):
        race = make_race(3)
        race['outcomes']['top5'][0] = 'ZZZ'
        race['outcomes']['pole'] = 'ZZZ'
        names = pu.named(picks(), DRIVERS, TEAMS)
        out = pu.score_actual(names, race, DRIVERS, TEAMS)
        self.assertEqual(out['pole'], 0)
        unknown = dict(names, pole='QQQ', top5=['QQQ', *names['top5'][1:]])
        self.assertEqual(pu.score_actual(unknown, race, DRIVERS, TEAMS)['pole'], 0)

    def test_an_unknown_pick_scores_nothing_in_any_category(self):
        race = make_race(3)
        names = pu.named(picks(), DRIVERS, TEAMS)
        unknown = dict(names, gainer='QQQ', loser='QQQ', shaker='QQQ', pit_stop='Nope', duo='Nope',
                       first_dnf='Nope', constructors=['Nope', *names['constructors'][1:]])
        for position in (-2, -1):  # whoever sits where a negative index would wrap to wins everything
            o = race['outcomes']
            o['biggest_gainer'] = o['biggest_loser'] = o['lap1_shaker'] = [DRIVERS[position]]
            o['fastest_pit_stop'] = o['efficient_duo']['teams'] = o['first_dnf']['teams'] = [TEAMS[position]]
            out = pu.score_actual(unknown, race, DRIVERS, TEAMS)
            self.assertEqual((out['gainer'], out['loser'], out['shaker'], out['pit_stop'], out['duo']), (0, 0, 0, 0, 0))
            self.assertLessEqual(out['first_dnf'], 0)

    def test_missing_categories_score_nothing(self):
        race = make_race(3)
        race['outcomes'].update(lap1_shaker=None, caddy_vs_audi=None, fastest_pit_stop=None, q1_basement=None)
        out = pu.score_actual(pu.named(picks(), DRIVERS, TEAMS), race, DRIVERS, TEAMS)
        self.assertEqual((out['shaker'], out['cva'], out['pit_stop'], out['basement']), (0, 0, 0, 0))

    def test_named_and_indexed_round_trip(self):
        self.assertEqual(pu.indexed(pu.named(picks(), DRIVERS, TEAMS), DRIVERS, TEAMS), picks())


class ChoosePicksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.races = make_races(10)
        cls.result = run(cls.races, pu.target_meta(cls.races[9]), stops=stop_rows(cls.races))

    def value(self, p):
        return float(pu.total(pu.score(p, self.result['sims'])).mean())

    def test_the_picks_are_ones_the_form_accepts(self):
        pu.check_picks(self.result['picks'], len(DRIVERS), len(TEAMS))
        self.assertEqual(sorted(self.result['picks']['cva']), sorted(self.result['model'].cva))

    def test_check_picks_rejects_what_the_form_rejects(self):
        for bad in (picks(top5=[0, 0, 2, 3, 4]), picks(constructors=[0, 1, 1]), picks(gainer=1, loser=1),
                    picks(cva=[4, 4, 6, 7]), picks(pole=99), picks(first_dnf=11)):
            with self.assertRaises(ValueError):
                pu.check_picks(bad, len(DRIVERS), len(TEAMS))

    def test_caddy_vs_audi_order_counts_the_perfect_bonus(self):
        a, b, c, d = self.result['model'].cva
        sims = self.result['sims']
        # The order with the most slot hits never happens whole; (d, c, b, a) happens 30% of the time.
        orders = [((a, b, d, c), 0.24), ((b, a, c, d), 0.24), ((a, d, c, b), 0.22), ((d, c, b, a), 0.30)]
        rows = [order for order, share in orders for _ in range(round(share * len(sims)))]
        self.assertEqual(len(rows), len(sims))
        chosen = pu.choose_picks(dataclasses.replace(sims, cva=np.array(rows)), [a, b, c, d])
        self.assertEqual(chosen['cva'], [d, c, b, a])

    def test_no_single_change_scores_more(self):
        best = self.value(self.result['picks'])
        for move in pu._moves(len(DRIVERS), len(TEAMS)):
            candidate = pu._apply(self.result['picks'], move)
            if candidate is not None:
                self.assertLessEqual(self.value(candidate), best + 1e-9)
        for key, pool in (('fastest_lap', len(DRIVERS)), ('shaker', len(DRIVERS)), ('basement', len(DRIVERS)),
                          ('duo', len(TEAMS)), ('first_dnf', len(TEAMS))):
            for other in range(pool):
                self.assertLessEqual(self.value(dict(self.result['picks'], **{key: other})), best + 1e-9)

    def test_the_picks_beat_the_championship_baseline_in_expectation(self):
        standings = dict(drivers=list(reversed(DRIVERS)), constructors=list(reversed(TEAM_ORDER)))
        baseline = pu.championship_picks(standings, self.result['model'].drivers, TEAMS)
        self.assertGreater(self.value(self.result['picks']), self.value(baseline))
        self.assertAlmostEqual(self.result['expected_total'], self.value(self.result['picks']))

    def test_the_choice_depends_only_on_the_simulations(self):
        again = pu.choose_picks(self.result['sims'], list(self.result['model'].cva))
        self.assertEqual(again, self.result['picks'])

    def test_gainer_and_loser_differ_even_when_one_driver_leads_both(self):
        self.assertEqual(pu._best_pair(np.array([0.9, 0.1, 0.2]), np.array([0.8, 0.3, 0.1])), (0, 1))
        self.assertEqual(pu._best_pair(np.array([0.9, 0.85, 0.2]), np.array([0.8, 0.1, 0.1])), (1, 0))

    def test_a_swap_keeps_the_top5_distinct(self):
        moved = pu._apply(picks(), ('top5', 0, 3))
        self.assertEqual(moved['top5'], [3, 1, 2, 0, 4])
        self.assertIsNone(pu._apply(picks(), ('pole', None, 0)))

    def test_championship_picks_follow_the_tables(self):
        standings = dict(drivers=['BBA', 'AAA', 'GONE', *DRIVERS[3:]], constructors=TEAM_ORDER[::-1])
        base = pu.named(pu.championship_picks(standings, DRIVERS, TEAMS), DRIVERS, TEAMS)
        self.assertEqual(base['top5'][:2], ['BBA', 'AAA'])
        self.assertEqual((base['pole'], base['fastest_lap'], base['loser']), ('BBA', 'BBA', 'BBA'))
        self.assertEqual(base['constructors'], TEAM_ORDER[::-1][:3])
        self.assertEqual(base['first_dnf'], TEAM_ORDER[0])
        self.assertEqual(base['cva'], ['HUL', 'BOR', 'PER', 'BOT'])
        pu.check_picks(pu.championship_picks(standings, DRIVERS, TEAMS), len(DRIVERS), len(TEAMS))


# ---------------------------------------------------------------------------------------------
# (d) The walk-forward backtest


class BacktestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.races = make_races(8)
        cls.folds = pu.backtest(cls.races, no_weekend(), stop_rows(cls.races), TEAMS, n_sims=1500, pit_sims=300)

    def test_one_fold_per_race_after_the_first_four(self):
        self.assertEqual([f['EventName'] for f in self.folds], [r['EventName'] for r in self.races[4:]])
        self.assertEqual([f['train_races'] for f in self.folds], [4, 5, 6, 7])

    def test_a_folds_picks_ignore_its_own_and_later_results(self):
        races = copy.deepcopy(self.races)
        for k in (6, 7):
            races[k] = scramble(races[k])
        folds = pu.backtest(races, no_weekend(), stop_rows(self.races), TEAMS, n_sims=1500, pit_sims=300)
        for before, after in zip(self.folds[:3], folds[:3]):  # targets 5, 6 and 7 (index 4, 5, 6)
            self.assertEqual(before['picks'], after['picks'])
        self.assertEqual(self.folds[0]['points'], folds[0]['points'])
        self.assertEqual(self.folds[1]['points'], folds[1]['points'])
        self.assertNotEqual(self.folds[2]['points'], folds[2]['points'])  # race 7 was rescored

    def test_the_baseline_reads_the_standings_before_the_race(self):
        races = copy.deepcopy(self.races)
        races[5]['standings_after'] = dict(drivers=list(reversed(DRIVERS)), constructors=list(reversed(TEAM_ORDER)))
        folds = pu.backtest(races, no_weekend(), stop_rows(self.races), TEAMS, n_sims=300, pit_sims=300)
        self.assertEqual(folds[1]['picks']['baseline']['pole'], 'AAA')   # target 6 reads race 5's table
        self.assertEqual(folds[2]['picks']['baseline']['pole'], 'IIB')   # target 7 reads race 6's table
        self.assertEqual(folds[3]['picks']['baseline']['pole'], 'AAA')

    def test_totals_add_up_and_the_summary_compares_the_two(self):
        for fold in self.folds:
            for name in ('model', 'baseline'):
                self.assertEqual(fold['totals'][name], sum(fold['points'][name].values()))
        summary = pu.summarize(self.folds, n_boot=200)
        self.assertEqual(summary['folds'], 4)
        self.assertEqual(summary['model_total'], sum(f['totals']['model'] for f in self.folds))
        self.assertAlmostEqual(summary['mean_difference'], summary['model_mean'] - summary['baseline_mean'])
        self.assertLessEqual(summary['ci95'][0], summary['ci95'][1])
        self.assertEqual(sum(v['model'] for v in summary['by_category'].values()), summary['model_total'])

    def test_reports_render(self):
        summary = pu.summarize(self.folds, n_boot=200)
        text = pu.render_backtest(self.folds, summary)
        self.assertIn('| Race 5 Grand Prix | 4 |', text)
        self.assertIn('Rule readings', text)
        result = run(self.races, pu.target_meta(self.races[7]))
        now = self.races[7]['LockUtc'] - timedelta(hours=2)
        report = pu.render_picks(result, now)
        self.assertIn('# UNCHAINED RaceWeek picks: Race 8 Grand Prix', report)
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / 'picks'
            lock = self.races[7]['LockUtc']
            _, js, _ = pu.write_card(stem, result, now, result['target'], clock=lock - timedelta(minutes=1))
            self.assertEqual(json.loads(js.read_text())['written_at'], (lock - timedelta(minutes=1)).isoformat())
            before = js.read_text()
            with self.assertRaisesRegex(ValueError, 'saved card'):  # the run went past the lock: kept
                pu.write_card(stem, result, now, result['target'], clock=lock)
            self.assertEqual(js.read_text(), before)
        saved = pu.picks_json(result, now)
        self.assertIsNone(saved['written_at'])
        written = self.races[7]['LockUtc'] + timedelta(days=3)
        replay = pu.picks_json(result, now, written)
        self.assertEqual((replay['made_at'], replay['written_at']), (now.isoformat(), written.isoformat()))
        self.assertEqual(saved['training_races'], [r['EventName'] for r in self.races[:7]])
        self.assertEqual(pu.score_actual(saved['picks'], self.races[7], saved['drivers'], saved['teams']),
                         pu.score_actual(pu.named(result['picks'], result['model'].drivers, TEAMS), self.races[7],
                                         result['model'].drivers, TEAMS))


if __name__ == '__main__':
    unittest.main()
