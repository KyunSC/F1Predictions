"""Offline tests for the DHL Fastest Pit Stop prediction."""
import contextlib
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fastf1
import numpy as np
import pandas as pd
from scipy import optimize

import collect_award_data as ad
import predict_pit_stop as pp
import score_predictions

YEAR = 2026
TEAMS = sorted(ad.TEAMS[YEAR])
TARGET = 'São Paulo Grand Prix'
LATER = 'Las Vegas Grand Prix'
TARGET_START = pd.Timestamp('2026-11-08 17:00', tz='UTC')
# Eight earlier races, a week apart, under real DHL_EVENT_IDS names.
NAMES = list(ad.DHL_EVENT_IDS[YEAR])[:8]
STARTS = [pd.Timestamp('2026-09-06 13:00', tz='UTC') + pd.Timedelta(7 * i, unit='D') for i in range(len(NAMES))]
NOW = pd.Timestamp('2026-11-08 08:00', tz='UTC')
N_SIMS = 2000


def schedule(names=NAMES, starts=STARTS):
    rows = []
    events = list(zip(names, starts)) + [(TARGET, TARGET_START), (LATER, pd.Timestamp('2026-11-22 04:00', tz='UTC'))]
    for i, (name, start) in enumerate(events, 1):
        rows.append(dict(RoundNumber=i, EventName=name, EventFormat='conventional',
                         Session1='Qualifying', Session1DateUtc=(start - pd.Timedelta(1, unit='D')).tz_localize(None),
                         Session2='Race', Session2DateUtc=start.tz_localize(None)))
    return pd.DataFrame(rows)


def patch_schedule(frame=None):
    return patch.object(fastf1, 'get_event_schedule', return_value=schedule() if frame is None else frame)


def stop(name, start, team, duration, irregular=False):
    return dict(EventName=name, RaceStartUtc=start.strftime('%Y-%m-%dT%H:%M:%SZ'),
                EventId=ad.DHL_EVENT_IDS[YEAR][name], Driver='XXX', DriverNumber='0', Team=team,
                Duration=round(float(duration), 2), Lap=10, Points=0, Irregular=irregular, Notes='')


def synthetic_rows(names=NAMES, starts=STARTS, seed=0, fast='Mercedes', never=('Cadillac',)):
    """Two stops per team per race, top 10 kept. `fast` is clearly quickest; `never` is never listed."""
    rng = np.random.default_rng(seed)
    strength = {team: 2.45 + 0.02 * i for i, team in enumerate(TEAMS)}
    strength[fast] = 2.05
    rows = []
    for name, start in zip(names, starts):
        offset = rng.normal(0, 0.05)
        stops = [(strength[t] + offset + abs(rng.normal(0, 0.08)), t) for t in TEAMS if t not in never
                 for _ in range(2)]
        rows += [stop(name, start, team, d) for d, team in sorted(stops)[:10]]
    return rows


def write_stops(directory, rows):
    path = Path(directory) / f'dhl_pit_stops_{YEAR}.json'
    path.write_text(json.dumps(dict(year=YEAR, source='test', rows=rows)))
    return path


def frame(rows):
    stops = pd.DataFrame(rows)
    stops['RaceStartUtc'] = pd.to_datetime(stops['RaceStartUtc'], utc=True)
    return stops


def bests(rows=None):
    return pp.team_bests(frame(rows if rows is not None else synthetic_rows()), ad.TEAMS[YEAR])


class Temp(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name)


# ---------------------------------------------------------------------------------------------
# Leakage


class LeakageTest(Temp):
    def test_training_races_are_strictly_before_the_target(self):
        late = NOW + pd.Timedelta(30, unit='D')  # rerun after the target and the next race
        with patch_schedule():
            target = pp.target_race(YEAR, TARGET)
            races = pp.training_races(YEAR, target['RaceStartUtc'], late)
        self.assertEqual(list(races['EventName']), NAMES)
        self.assertTrue((races['RaceStartUtc'] < TARGET_START).all())
        self.assertTrue(races['RaceStartUtc'].is_monotonic_increasing)

    def test_rows_of_the_target_and_later_races_in_the_file_are_never_used(self):
        rows = synthetic_rows()
        rows += [stop(TARGET, TARGET_START, 'Haas F1 Team', 1.5),
                 stop(LATER, pd.Timestamp('2026-11-22 04:00', tz='UTC'), 'Haas F1 Team', 1.5)]
        path = write_stops(self.path, rows)
        with patch_schedule():
            target = pp.target_race(YEAR, TARGET)
            races = pp.training_races(YEAR, target['RaceStartUtc'], NOW + pd.Timedelta(30, unit='D'))
            stops, kept, skipped = pp.load_stops(YEAR, races, target, path)
        self.assertNotIn(target['EventId'], set(stops['EventId']))
        self.assertEqual(set(stops['EventName']), set(NAMES))
        self.assertEqual(skipped, [])

    def test_the_prediction_never_downloads_or_asks_dhl_for_the_target(self):
        path = write_stops(self.path, synthetic_rows())
        refuse = AssertionError('no download allowed')
        with patch_schedule(), patch.object(ad, 'get_json', side_effect=refuse) as get_json, \
                patch.object(ad, 'fetch_dhl', side_effect=refuse) as fetch_dhl, \
                patch('urllib.request.urlopen', side_effect=refuse) as urlopen:
            result = pp.predict(YEAR, TARGET, NOW, stops_path=path, n_sims=N_SIMS)
        for mock in (get_json, fetch_dhl, urlopen):
            mock.assert_not_called()
        self.assertEqual(list(result['races']['EventName']), NAMES)
        for model in pp.MODELS:
            self.assertAlmostEqual(result['final'][model]['probs'].sum(), 1.0, places=9)

    def test_fewer_than_four_earlier_races_raises(self):
        with patch_schedule(schedule(NAMES[:3], STARTS[:3])), self.assertRaisesRegex(ValueError, 'at least 4'):
            pp.training_races(YEAR, TARGET_START, NOW)

    def test_fewer_than_four_races_with_stops_raises(self):
        path = write_stops(self.path, synthetic_rows(NAMES[:3], STARTS[:3]))
        with patch_schedule():
            target = pp.target_race(YEAR, TARGET)
            races = pp.training_races(YEAR, TARGET_START, NOW)
            with self.assertRaisesRegex(ValueError, 'at least 4'):
                pp.load_stops(YEAR, races, target, path)

    def test_a_missing_target_event_raises(self):
        with patch_schedule(), self.assertRaisesRegex(ValueError, '0 events'):
            pp.target_race(YEAR, 'Atlantis Grand Prix')

    def test_refuses_to_predict_once_the_race_has_started(self):
        path = write_stops(self.path, synthetic_rows())
        with patch_schedule(), self.assertRaisesRegex(ValueError, 'before it'):
            pp.predict(YEAR, TARGET, TARGET_START, stops_path=path, n_sims=N_SIMS)

    def test_a_race_start_that_disagrees_with_the_schedule_raises(self):
        rows = synthetic_rows()
        rows[0]['RaceStartUtc'] = '2026-01-01T00:00:00Z'
        path = write_stops(self.path, rows)
        with patch_schedule():
            target = pp.target_race(YEAR, TARGET)
            races = pp.training_races(YEAR, TARGET_START, NOW)
            with self.assertRaisesRegex(ValueError, 'disagree'):
                pp.load_stops(YEAR, races, target, path)

    def test_a_winner_mismatch_raises(self):
        stops = frame(synthetic_rows())
        winners = [dict(EventName=NAMES[0], Team='Haas F1 Team', TimeSeconds=1.0)]
        with self.assertRaisesRegex(ValueError, 'disagree'):
            pp.check_winners(stops, winners)


# ---------------------------------------------------------------------------------------------
# team_bests


class TeamBestsTest(unittest.TestCase):
    START = STARTS[0]

    def rows(self):
        name, start = NAMES[0], self.START
        return [stop(name, start, 'Mercedes', 2.1), stop(name, start, 'Mercedes', 2.5),
                stop(name, start, 'Red Bull', 2.3), stop(name, start, 'Ferrari', 2.7),
                stop(name, start, 'Williams', 1.9, irregular=True), stop(name, start, 'McLaren', 9.0, irregular=True)]

    def test_one_row_per_team_per_race(self):
        table = bests(self.rows())
        self.assertEqual(len(table), len(TEAMS))
        self.assertEqual(sorted(table['Team']), TEAMS)

    def test_an_unlisted_team_is_censored_at_the_slowest_listed_stop(self):
        table = bests(self.rows()).set_index('Team')
        self.assertTrue(table.loc['Alpine', 'Censored'])
        self.assertTrue(np.isnan(table.loc['Alpine', 'Best']))
        self.assertEqual(table.loc['Alpine', 'Cutoff'], 2.7)
        self.assertEqual(table.loc['Mercedes', 'Best'], 2.1)

    def test_irregular_stops_are_ignored(self):
        table = bests(self.rows()).set_index('Team')
        self.assertTrue(table.loc['Williams', 'Censored'])   # its only stop was irregular
        self.assertEqual(table['Cutoff'].max(), 2.7)          # the 9.0 s irregular stop is not the cut-off

    def test_red_bull_maps_to_red_bull_racing(self):
        table = bests(self.rows()).set_index('Team')
        self.assertEqual(table.loc['Red Bull Racing', 'Best'], 2.3)
        self.assertNotIn('Red Bull', table.index)

    def test_ties_all_win(self):
        name, start = NAMES[0], self.START
        table = bests([stop(name, start, 'Mercedes', 2.1), stop(name, start, 'Ferrari', 2.1),
                       stop(name, start, 'Audi', 2.4)])
        self.assertEqual(pp.race_outcome(table), (('Ferrari', 'Mercedes'), 2.1))


# ---------------------------------------------------------------------------------------------
# Censored normal


class CensoredNormalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bests = bests()
        cls.fit = pp.fit_censored_normal(cls.bests)
        cls.sim = pp.simulate(cls.fit, n=N_SIMS, seed=0)

    def test_the_clearly_fastest_team_is_most_likely_to_win(self):
        self.assertEqual(self.sim['probs'].idxmax(), 'Mercedes')

    def test_probabilities_sum_to_one(self):
        self.assertAlmostEqual(self.sim['probs'].sum(), 1.0, places=9)
        self.assertEqual(sorted(self.sim['probs'].index), TEAMS)

    def test_an_always_censored_team_is_slower_than_every_listed_team(self):
        mu = pd.Series(self.fit.mu, index=self.fit.teams)
        listed = set(self.bests.loc[~self.bests['Censored'], 'Team'])
        self.assertNotIn('Cadillac', listed)
        self.assertGreater(mu['Cadillac'], mu[sorted(listed)].max())
        self.assertGreater(mu['Cadillac'], mu.mean() + 0.1)

    def test_a_fixed_seed_repeats(self):
        again = pp.simulate(pp.fit_censored_normal(self.bests), n=N_SIMS, seed=0)
        pd.testing.assert_series_equal(again['probs'], self.sim['probs'])
        self.assertEqual((again['time'], again['low'], again['high']),
                         (self.sim['time'], self.sim['low'], self.sim['high']))

    def test_the_median_winning_time_is_inside_the_range(self):
        self.assertLessEqual(self.sim['low'], self.sim['time'])
        self.assertLessEqual(self.sim['time'], self.sim['high'])

    def test_the_gradient_matches_finite_differences(self):
        teams, races, team, race, y, listed, w = pp._design(self.bests, pp.HALF_LIFE)
        rng = np.random.default_rng(1)
        theta = np.concatenate([2.4 + rng.normal(0, 0.1, len(teams)), rng.normal(0, 0.05, len(races)), [-2.0]])

        def f(x):
            return pp._negative_log_likelihood(x, team, race, y, listed, w, len(teams), len(races))
        error = optimize.check_grad(lambda x: f(x)[0], lambda x: f(x)[1], theta)
        self.assertLess(error / np.linalg.norm(f(theta)[1]), 1e-4)

    def test_a_slow_listed_stop_counts_as_slower_than_slow_stop(self):
        table = self.bests.copy()
        hit = table.index[table['Censored'] & (table['Team'] != 'Cadillac')][0]
        slow, censored = table.copy(), table.copy()
        slow.loc[hit, ['Best', 'Cutoff', 'Censored']] = [6.9, 6.9, False]
        censored.loc[hit, ['Cutoff']] = pp.SLOW_STOP
        a, b = pp.fit_censored_normal(slow), pp.fit_censored_normal(censored)
        np.testing.assert_allclose(a.mu, b.mu, atol=1e-6)
        self.assertAlmostEqual(a.sigma, b.sigma, places=6)


# ---------------------------------------------------------------------------------------------
# CatBoost


@contextlib.contextmanager
def working_directory(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class CatBoostTest(Temp):
    def test_changing_a_race_leaves_its_own_features_unchanged(self):
        base = bests()
        k = NAMES[4]
        changed = base.copy()
        rows = changed['EventName'] == k
        changed.loc[rows, 'Best'] = np.where(changed.loc[rows, 'Team'] == 'Haas F1 Team', 1.5, np.nan)
        changed.loc[rows, 'Censored'] = changed.loc[rows, 'Best'].isna()
        a = pp.catboost_features(base).set_index(['EventName', 'Team'])
        b = pp.catboost_features(changed).set_index(['EventName', 'Team'])
        features = [f for f in pp.FEATURES if f != 'Team']
        pd.testing.assert_frame_equal(a.loc[k, features], b.loc[k, features])
        later = NAMES[5]
        self.assertFalse(a.loc[later, features].equals(b.loc[later, features]))

    def test_weighted_median_averages_only_at_exactly_half(self):
        # Cumulative weight 3.00002 of 6 passes half inside the second value, but within np.isclose's
        # default tolerance of it: the median is the second value alone, not an average.
        self.assertEqual(pp.weighted_median([1.0, 2.0, 3.0], [1.0, 2.00002, 2.99998]), 2.0)
        self.assertEqual(pp.weighted_median([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]), 2.5)

    def test_weighted_median_matches_the_median_with_equal_weights(self):
        for values in ([3.0], [2.0, 1.0], [5.0, 1.0, 3.0], [4.0, 1.0, 3.0, 2.0], [1.0, 1.0, 2.0, 9.0]):
            self.assertEqual(pp.weighted_median(values, np.ones(len(values))), np.median(values))
        self.assertEqual(pp.weighted_median([1.0, 2.0, 3.0], [1.0, 1.0, 5.0]), 3.0)

    def test_recent_races_outweigh_older_ones(self):
        s = pd.Series([11.0, 11.0, 11.0, 1.0, 1.0])
        self.assertEqual(pp.recency_median(s, math.inf).iloc[-1], 11.0)
        self.assertEqual(pp.recency_median(s, 1).iloc[-1], 1.0)
        self.assertGreater(pp.recency_mean(s, 1).iloc[-1], 1.0)
        self.assertLess(pp.recency_mean(s, 1).iloc[-1], pp.recency_mean(s, math.inf).iloc[-1])
        with_gap = pd.Series([np.nan, 11.0, np.nan, 1.0])
        self.assertTrue(np.isnan(pp.recency_median(with_gap, 1).iloc[0]))
        self.assertEqual(pp.recency_median(with_gap, 1).iloc[-1], 1.0)

    def test_no_decay_gives_plain_expanding_statistics(self):
        f = pp.catboost_features(bests(), half_life=math.inf)
        by_team = f.groupby('Team', sort=False)
        expected = dict(
            RecentWinShare=by_team['Won'].transform(lambda s: s.shift(1).expanding().mean()),
            PriorListedShare=by_team['Listed'].transform(lambda s: s.shift(1).expanding().mean()),
            PriorBestRank=by_team['Rank'].transform(lambda s: s.shift(1).expanding().median()),
            PriorBestGap=by_team['Gap'].transform(lambda s: s.shift(1).expanding().median()),
        )
        for name, values in expected.items():
            pd.testing.assert_series_equal(f[name], values, check_names=False)

    def test_the_half_life_reaches_every_weighted_feature(self):
        table = bests()
        decayed = pp.catboost_features(table, half_life=1)
        flat = pp.catboost_features(table, half_life=math.inf)
        pd.testing.assert_series_equal(decayed['PriorWinShare'], flat['PriorWinShare'])
        # RecentWinShare is left out: in the synthetic season one team wins every race
        for name in ['PriorListedShare', 'PriorBestRank', 'PriorBestGap']:
            self.assertFalse(np.allclose(decayed[name], flat[name], equal_nan=True), name)

    def test_the_first_race_has_no_history(self):
        features = pp.catboost_features(bests())
        self.assertTrue(features.loc[features['EventName'] == NAMES[0], 'PriorWinShare'].isna().all())

    def test_probabilities_sum_to_one_and_repeat_and_write_no_files(self):
        table = bests()
        with working_directory(self.path):
            first = pp.catboost(table)['probs']
            second = pp.catboost(table)['probs']
        self.assertAlmostEqual(first.sum(), 1.0, places=9)
        self.assertEqual(sorted(first.index), TEAMS)
        pd.testing.assert_series_equal(first, second)
        self.assertFalse((self.path / 'catboost_info').exists())


# ---------------------------------------------------------------------------------------------
# Walk-forward validation


class WalkForwardTest(unittest.TestCase):
    def test_each_fold_trains_only_on_earlier_races(self):
        table = bests()
        seen = []

        def spy(train, half_life=pp.HALF_LIFE, **_):
            seen.append(list(pp.race_order(train)))
            return pp.uniform(train)
        with patch.dict(pp.MODEL_FUNCS, uniform=spy):
            folds = pp.walk_forward(table, models=['uniform'])
        self.assertEqual(list(folds.loc[folds['Model'] == 'uniform', 'EventName']), NAMES[pp.MIN_TRAIN_RACES:])
        for k, trained in enumerate(seen, pp.MIN_TRAIN_RACES):
            self.assertEqual(trained, NAMES[:k])

    def test_a_tie_sums_the_tied_teams_probabilities(self):
        probs = pd.Series([0.5, 0.3, 0.2], index=['A', 'B', 'C'])
        scored = pp.score_probs(probs, ('A', 'B'))
        self.assertAlmostEqual(scored['LogLoss'], -math.log(0.8))
        self.assertAlmostEqual(scored['Brier'], 0.0 ** 2 + 0.2 ** 2 + 0.2 ** 2)
        self.assertEqual(scored['WinnerRank'], 1.0)

    def test_uniform_odds_hit_top_one_only_by_chance(self):
        probs = pd.Series(1 / 4, index=list('ABCD'))
        self.assertAlmostEqual(pp.score_probs(probs, ('A',))['Top1'], 0.25)

    def test_headline_falls_back_to_a_baseline(self):
        table = pd.DataFrame(dict(LogLoss=[2.4, 2.3, 2.2, 2.25, 2.3]), index=pp.MODELS)
        self.assertEqual(pp.choose_headline(table)[0], 'recent_win_share')
        table.loc['catboost', 'LogLoss'] = 2.1
        self.assertEqual(pp.choose_headline(table)[0], 'catboost')


# ---------------------------------------------------------------------------------------------
# Output


class OutputTest(Temp):
    def test_the_real_write_time_is_recorded_and_checked_when_scoring(self):
        stops_path = write_stops(self.path, synthetic_rows())
        winners = [dict(EventName=TARGET, Team='Mercedes', TimeSeconds=2.05)]
        with patch_schedule():
            result = pp.predict(YEAR, TARGET, NOW, stops_path=stops_path, n_sims=N_SIMS)
            start = result['target']['RaceStartUtc']
            for clock, before in ((start - pd.Timedelta(hours=1), True), (start + pd.Timedelta(days=2), False)):
                out_dir = self.path / f'awards_{before}'
                _, js = pp.write_outputs(result, out_dir, clock=clock)  # stamped at the write, not at predict()
                saved = json.loads(js.read_text())
                self.assertEqual(saved['made_at_utc'], NOW.strftime('%Y-%m-%dT%H:%M:%SZ'))  # --now is kept
                self.assertEqual(pd.Timestamp(saved['written_at_utc']), clock.floor('s'))
                self.assertIs(pp.score(YEAR, TARGET, out_dir, winners=winners)['written_before_start'], before)
            del saved['written_at_utc']  # a record from before this field existed
            js.write_text(json.dumps(saved))
            self.assertIsNone(pp.score(YEAR, TARGET, out_dir, winners=winners)['written_before_start'])

    def test_a_saved_prediction_is_not_replaced_after_the_race_start(self):
        stops_path = write_stops(self.path, synthetic_rows())
        out_dir = self.path / 'awards'
        with patch_schedule():
            result = pp.predict(YEAR, TARGET, NOW, stops_path=stops_path, n_sims=N_SIMS)
            start = result['target']['RaceStartUtc']
            md, js = pp.write_outputs(result, out_dir, clock=start + pd.Timedelta(days=1))  # nothing saved yet
            pp.write_outputs(result, out_dir, clock=start - pd.Timedelta(minutes=1))  # before the start
            before = js.read_text()
            with self.assertRaisesRegex(ValueError, 'pre-race record'):
                pp.write_outputs(result, out_dir, clock=start)  # an earlier --now does not unlock it
        self.assertEqual(js.read_text(), before)

    def test_written_under_awards_and_not_read_as_a_podium_prediction(self):
        self.assertEqual(pp.OUT_DIR.parent, score_predictions.RESULTS)
        stops_path = write_stops(self.path, synthetic_rows())
        out_dir = self.path / 'results' / 'awards'
        with patch_schedule():
            result = pp.predict(YEAR, TARGET, NOW, stops_path=stops_path, n_sims=N_SIMS)
            md, js = pp.write_outputs(result, out_dir)
            winners = [dict(EventName=TARGET, Team='Mercedes', TimeSeconds=2.05)]
            scored = pp.score(YEAR, TARGET, out_dir, winners=winners)
        self.assertEqual(md.parent, out_dir)
        self.assertEqual(md.name, 'pit_stop_prediction_2026-11-08.md')
        self.assertEqual(list((self.path / 'results').glob('*_prediction_*.md')), [])
        text = md.read_text()
        self.assertIn(f'# DHL Fastest Pit Stop prediction: {YEAR} {TARGET}', text)
        self.assertIn('2026-11-08 17:00 UTC', text)
        saved = json.loads(js.read_text())
        self.assertEqual(saved['training_races'], NAMES)
        self.assertEqual(scored['winners'], ('Mercedes',))
        self.assertIn(saved['lead_model'], pp.MODELS)

    def test_the_limits_name_the_target_and_no_other_race(self):
        stops_path = write_stops(self.path, synthetic_rows())
        with patch_schedule():
            result = pp.predict(YEAR, TARGET, NOW, stops_path=stops_path, n_sims=N_SIMS)
        result['target'] = result['target'].copy()
        result['target']['EventName'] = LATER
        limits = pp.render(result).split('## Limits')[1]
        self.assertIn(f'no circuit history for the {LATER}', limits)
        self.assertNotIn('São Paulo', limits)

    def test_score_names_a_winner_missing_from_the_saved_probabilities(self):
        stops_path = write_stops(self.path, synthetic_rows())
        out_dir = self.path / 'results' / 'awards'
        with patch_schedule():
            result = pp.predict(YEAR, TARGET, NOW, stops_path=stops_path, n_sims=N_SIMS)
            pp.write_outputs(result, out_dir)
            winners = [dict(EventName=TARGET, Team='Sauber', TimeSeconds=2.05)]  # not a 2026 team name
            with self.assertRaisesRegex(ValueError, 'Sauber is not a team in the saved'):
                pp.score(YEAR, TARGET, out_dir, winners=winners)

    def test_score_needs_the_winner(self):
        with patch_schedule(), self.assertRaises(FileNotFoundError):
            pp.score(YEAR, TARGET, self.path, winners=[])


if __name__ == '__main__':
    unittest.main()
