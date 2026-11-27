"""Offline tests for the fastest-lap prediction (predict_fastest_lap.py). No network, no files."""
import json
import math
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import predict_fastest_lap as fl

DRIVERS = ['AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'FFF', 'GGG', 'HHH']
TEAMS = {d: f'Team{i // 2}' for i, d in enumerate(DRIVERS)}
TARGET = 'Target Grand Prix'
TARGET_START = pd.Timestamp('2026-11-08 17:00', tz='UTC')
DRAWS = 2000
SIGMAS = (0.004, 0.01)


def race_names(n):
    return [f'Race {i} Grand Prix' for i in range(1, n + 1)]


def starts(n):
    return [TARGET_START - timedelta(days=7 * (n - i)) for i in range(n)]


def weekend_rows(name, race_start, seed, q_compound='SOFT'):
    rng = np.random.default_rng(seed)
    rows = []
    for k, (code, hours) in enumerate([('FP1', 50), ('FP2', 46), ('FP3', 26), ('Q', 23)]):
        base = 80.0 + rng.normal(0, 0.2)
        times = {d: base * (1 + 0.003 * i + abs(rng.normal(0, 0.002))) for i, d in enumerate(DRIVERS)}
        best = min(times.values())
        for d, t in times.items():
            row = dict(EventName=name, RaceStartUtc=race_start, Session=code,
                       SessionStartUtc=race_start - timedelta(hours=hours), Driver=d, DriverNumber='1',
                       Team=TEAMS[d], BestLapSeconds=round(t, 3), BestLapRatio=t / best,
                       BestLapCompound=q_compound if code == 'Q' else 'SOFT', Laps=20)
            if code != 'Q':
                row.update(LongRunLaps=8, LongRunCompound='MEDIUM', LongRunMedianSeconds=t * 1.05,
                           LongRunDegPerLap=0.05 + 0.01 * rng.random())
            rows.append(row)
    return rows


def lap_rows(name, race_start, seed, fastest=None):
    rng = np.random.default_rng(seed)
    times = {d: 82.0 * (1 + 0.002 * i + abs(rng.normal(0, 0.003))) for i, d in enumerate(DRIVERS)}
    if fastest:
        times[fastest] = min(times.values()) - 0.1
    first = min(times, key=times.get)
    return [dict(EventName=name, RaceStartUtc=race_start, Driver=d, DriverNumber='1', Team=TEAMS[d],
                 BestLapSeconds=round(t, 3), BestLapNumber=40, Compound='HARD', TyreLife=5,
                 LapsCompleted=30 if d == 'HHH' and seed % 2 else 60, IsFastest=d == first)
            for d, t in times.items()]


def make_inputs(n=8, target_practice=True, target_grid=True, target_q_compound='INTERMEDIATE'):
    names, race_starts = race_names(n), starts(n)
    laps, weekend, quali, results = [], [], {}, {}
    for i, (name, start) in enumerate(zip(names, race_starts)):
        laps += lap_rows(name, start, i)
        weekend += weekend_rows(name, start, 100 + i)
        quali[name] = pd.DataFrame(dict(Driver=DRIVERS, Position=range(1, len(DRIVERS) + 1),
                                        Team=[TEAMS[d] for d in DRIVERS]))
        results[name] = pd.DataFrame(dict(Driver=DRIVERS, Team=[TEAMS[d] for d in DRIVERS],
                                          Laps=[30 if d == 'HHH' and i % 2 else 60 for d in DRIVERS],
                                          Status=['Retired' if d == 'HHH' and i % 2 else 'Finished' for d in DRIVERS],
                                          Dnf=[bool(d == 'HHH' and i % 2) for d in DRIVERS]))
    target_weekend = weekend_rows(TARGET, TARGET_START, 999, q_compound=target_q_compound)
    if not target_practice:
        target_weekend = [r for r in target_weekend if r['Session'] == 'Q']
    weekend += target_weekend
    if target_grid:
        quali[TARGET] = pd.DataFrame(dict(Driver=DRIVERS[::-1], Position=range(1, len(DRIVERS) + 1),
                                          Team=[TEAMS[d] for d in DRIVERS[::-1]]))
    return dict(target=dict(EventName=TARGET, RaceStartUtc=TARGET_START, Round=n + 1),
                laps=pd.DataFrame(laps), weekend=pd.DataFrame(weekend), weather=None, wet_history=None,
                quali=quali, results=results, circuits={}, venue_history=None, wet_races=(), hashes={}, notes=[])


def frame_args():
    inputs = make_inputs()
    laps, weekend, _ = fl.filter_inputs(inputs['laps'], inputs['weekend'], TARGET_START)
    events = laps[['EventName', 'RaceStartUtc']].drop_duplicates('EventName').sort_values('RaceStartUtc')
    return dict(events=events, laps=laps, weekend=weekend, wet=fl.session_wet_flags(weekend),
                conditions={n: 'dry' for n in events['EventName']}, target=inputs['target'], quali=inputs['quali'])


NOW = TARGET_START - timedelta(hours=9)
WEIGHTS = dict(dry=0.5, drying=0.3, wet=0.2)
SOURCE = dict(source='test', fetched_at=NOW.isoformat())


def run(inputs, **kw):
    kw.setdefault('now', NOW)
    return fl.predict(inputs, kw.pop('weights', WEIGHTS), kw.pop('source', SOURCE), draws=DRAWS, sigmas=SIGMAS, **kw)


class LeakageTest(unittest.TestCase):
    def test_target_race_rows_and_late_weekend_rows_are_ignored(self):
        clean = run(make_inputs())
        leaked = make_inputs()
        # The target's own race laps (as on a rerun after the race), with an absurd fastest lap.
        target_laps = pd.DataFrame(lap_rows(TARGET, TARGET_START, 7, fastest='HHH'))
        # A practice row timed after its race start, and one from a later weekend.
        late = pd.DataFrame(weekend_rows(TARGET, TARGET_START, 5))
        late['SessionStartUtc'] = TARGET_START + timedelta(hours=1)
        late['BestLapRatio'] = 0.5
        later = pd.DataFrame(weekend_rows('Later Grand Prix', TARGET_START + timedelta(days=14), 6))
        leaked['laps'] = pd.concat([leaked['laps'], target_laps], ignore_index=True)
        leaked['weekend'] = pd.concat([leaked['weekend'], late, later], ignore_index=True)
        dirty = run(leaked)
        pd.testing.assert_series_equal(clean['probs']['total'], dirty['probs']['total'])
        self.assertEqual(clean['times'], dirty['times'])
        self.assertNotIn(TARGET, clean['training_races'])
        self.assertTrue(dirty['target_rows']['RaceLapRatio'].isna().all())
        self.assertTrue(any('ignored' in n for n in dirty['notes']))

    def test_filter_inputs_drops_target_and_late_sessions(self):
        inputs = make_inputs()
        laps = pd.concat([inputs['laps'], pd.DataFrame(lap_rows(TARGET, TARGET_START, 1))])
        weekend = inputs['weekend'].copy()
        weekend.loc[weekend.index[0], 'SessionStartUtc'] = weekend.loc[weekend.index[0], 'RaceStartUtc']
        kept_laps, kept_weekend, dropped = fl.filter_inputs(laps, weekend, TARGET_START)
        self.assertFalse((kept_laps['EventName'] == TARGET).any())
        self.assertTrue((kept_weekend['SessionStartUtc'] < kept_weekend['RaceStartUtc']).all())
        self.assertEqual(dropped, 1)

    def test_a_replay_with_now_leaves_out_sessions_after_it(self):
        inputs = make_inputs()
        target_rows = inputs['weekend'][inputs['weekend']['EventName'] == TARGET]
        self.assertFalse(target_rows.empty)
        first = target_rows['SessionStartUtc'].min()
        _, kept, _ = fl.filter_inputs(inputs['laps'], inputs['weekend'], TARGET_START, now=first)
        self.assertFalse((kept['SessionStartUtc'] >= first).any())
        _, kept_all, _ = fl.filter_inputs(inputs['laps'], inputs['weekend'], TARGET_START)
        self.assertGreater(len(kept_all), len(kept))

    def test_a_replay_does_not_download_what_came_after_its_now(self):
        inputs = make_inputs()
        names = list(inputs['laps'].drop_duplicates('EventName')['EventName'])
        starts_ = dict(zip(inputs['laps']['EventName'], inputs['laps']['RaceStartUtc']))
        rounds = {name: dict(Round=i + 1, CircuitId=f'c{i}') for i, name in enumerate(names + [TARGET])}
        empty = (pd.DataFrame(), 'nowhere.json')

        def gather(now):
            rows = dict(fastest_laps=inputs['laps'], weekend_sessions=inputs['weekend'])
            with patch.object(fl, 'load_rows', side_effect=lambda p: rows[Path(p).stem.rsplit('_', 1)[0]]), \
                    patch.object(fl, 'load_weather', return_value=None), \
                    patch.object(fl, 'load_wet_history', return_value=None), \
                    patch.object(fl, 'load_profiles', return_value=None), \
                    patch.object(fl, 'jolpica_schedule', return_value=empty), \
                    patch.object(fl, 'match_rounds', side_effect=lambda s, pairs: {n: rounds[n] for n, _ in pairs}), \
                    patch.object(fl, 'jolpica_qualifying', return_value=empty) as quali, \
                    patch.object(fl, 'jolpica_results', return_value=empty) as results, \
                    patch.object(fl, 'jolpica_venue_history', return_value=(None, [])):
                out = fl.gather(2026, TARGET, now=now)
            return out, [c.args[1] for c in quali.call_args_list], [c.args[1] for c in results.call_args_list]
        _, quali, results = gather(None)
        self.assertEqual(results, list(range(1, len(names) + 1)))
        self.assertIn(len(names) + 1, quali)  # the target's qualifying
        cut = starts_[names[3]]
        out, quali, results = gather(cut)
        self.assertEqual(results, [1, 2, 3])
        self.assertNotIn(len(names) + 1, quali)
        self.assertTrue(any('qualifying had not started' in n for n in out['notes']))

    def test_a_replay_keeps_only_data_the_collector_had_at_its_now(self):
        inputs = make_inputs()
        weekend = inputs['weekend']
        fp3 = weekend[(weekend['EventName'] == TARGET) & (weekend['Session'] == 'FP3')]['SessionStartUtc'].iloc[0]
        for now, fp3_kept in ((fp3 + timedelta(minutes=30), False), (fp3 + fl.ad.SESSION_DELAY, False),
                              (fp3 + fl.ad.SESSION_DELAY + timedelta(minutes=1), True)):
            _, kept, _ = fl.filter_inputs(inputs['laps'], weekend, TARGET_START, now=now)
            self.assertEqual(((kept['EventName'] == TARGET) & (kept['Session'] == 'FP3')).any(), fp3_kept, now)
        last = inputs['laps']['RaceStartUtc'].max()
        laps, _, _ = fl.filter_inputs(inputs['laps'], weekend, TARGET_START, now=last + timedelta(hours=24))
        self.assertLess(laps['RaceStartUtc'].max(), last)  # the latest race's results were not final yet
        laps, _, _ = fl.filter_inputs(inputs['laps'], weekend, TARGET_START, now=last + timedelta(hours=49))
        self.assertEqual(laps['RaceStartUtc'].max(), last)

    def test_a_replay_without_a_qualifying_row_does_not_download_the_targets_qualifying(self):
        inputs = make_inputs()
        weekend = inputs['weekend']
        weekend = weekend[~((weekend['EventName'] == TARGET) & (weekend['Session'] == 'Q'))]
        names = list(inputs['laps'].drop_duplicates('EventName')['EventName'])
        rounds = {name: dict(Round=i + 1, CircuitId=f'c{i}') for i, name in enumerate(names + [TARGET])}
        empty = (pd.DataFrame(), 'nowhere.json')
        rows = dict(fastest_laps=inputs['laps'], weekend_sessions=weekend)
        with patch.object(fl, 'load_rows', side_effect=lambda p: rows[Path(p).stem.rsplit('_', 1)[0]]), \
                patch.object(fl, 'load_weather', return_value=None), \
                patch.object(fl, 'load_wet_history', return_value=None), \
                patch.object(fl, 'load_profiles', return_value=None), \
                patch.object(fl, 'jolpica_schedule', return_value=empty), \
                patch.object(fl, 'match_rounds', side_effect=lambda s, pairs: {n: rounds[n] for n, _ in pairs}), \
                patch.object(fl, 'jolpica_qualifying', return_value=empty) as quali, \
                patch.object(fl, 'jolpica_results', return_value=empty), \
                patch.object(fl, 'jolpica_venue_history', return_value=(None, [])):
            out = fl.gather(2026, TARGET, now=TARGET_START - timedelta(hours=1))
        self.assertNotIn(len(names) + 1, [c.args[1] for c in quali.call_args_list])
        self.assertTrue(any('qualifying had not started' in n for n in out['notes']))

    def test_a_training_race_matched_to_the_targets_jolpica_round_is_not_loaded(self):
        inputs = make_inputs()
        names = list(inputs['laps'].drop_duplicates('EventName')['EventName'])
        rounds = {name: pd.Series(dict(Round=i + 1, CircuitId=f'c{i}')) for i, name in enumerate(names + [TARGET])}
        rounds[names[-1]] = rounds[TARGET]  # a misdated calendar: the last training race finds the target's round
        empty = (pd.DataFrame(), 'nowhere.json')
        rows = dict(fastest_laps=inputs['laps'], weekend_sessions=inputs['weekend'])
        with patch.object(fl, 'load_rows', side_effect=lambda p: rows[Path(p).stem.rsplit('_', 1)[0]]), \
                patch.object(fl, 'load_weather', return_value=None), \
                patch.object(fl, 'load_wet_history', return_value=None), \
                patch.object(fl, 'load_profiles', return_value=None), \
                patch.object(fl, 'jolpica_schedule', return_value=empty), \
                patch.object(fl, 'match_rounds', side_effect=lambda s, pairs: {n: rounds[n] for n, _ in pairs}), \
                patch.object(fl, 'jolpica_qualifying', return_value=empty) as quali, \
                patch.object(fl, 'jolpica_results', return_value=empty) as results, \
                patch.object(fl, 'jolpica_venue_history', return_value=(None, [])):
            out = fl.gather(2026, TARGET, now=TARGET_START - timedelta(hours=1))
        target_round = len(names) + 1
        self.assertNotIn(target_round, [c.args[1] for c in results.call_args_list])
        # The target's own qualifying (over by `now`) is loaded once, as the target, never as training.
        self.assertEqual([c.args[1] for c in quali.call_args_list].count(target_round), 1)
        self.assertTrue(any("is the target's or later" in n for n in out['notes']))

    def test_a_saved_prediction_is_refused_before_the_fits_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'saved.json'
            path.write_text('{}')
            with patch.object(fl, 'gather', return_value=make_inputs()), \
                    patch.object(fl, 'predict') as predict, \
                    patch.object(fl, 'parse_now', side_effect=lambda v: TARGET_START + timedelta(hours=1) if v is None
                                 else pd.Timestamp(v)):
                with self.assertRaisesRegex(ValueError, 'not replaced after the start'):
                    fl.main(['--event', TARGET, '--out', str(path), '--weights', '0.5,0.3,0.2'])
            predict.assert_not_called()

    def test_the_deployed_model_is_trained_on_the_races_validation_trains_on(self):
        inputs = make_inputs()
        laps = inputs['laps']
        unknown = laps['EventName'].iloc[0]
        inputs['laps'] = laps.assign(IsFastest=laps['IsFastest'] & (laps['EventName'] != unknown))
        seen = []
        real_fit = fl.RIDGE.fit

        def fit(train, features):
            seen.append(set(train['RaceId']))
            return real_fit(train, features)
        with patch.object(fl.RIDGE, 'fit', side_effect=fit), \
                patch.object(fl, 'choose_model', return_value=('ridge', None, 'test')):
            run(inputs)
        self.assertTrue(seen)
        self.assertFalse(any(unknown in races for races in seen))

    def test_a_locked_forecast_must_not_postdate_the_prediction_time(self):
        now = TARGET_START - timedelta(hours=9)
        fl.check_forecast_lock('2026-11-08T07:00:00Z', TARGET_START, now)
        with self.assertRaisesRegex(ValueError, 'after the prediction time'):
            fl.check_forecast_lock('2026-11-08T09:00:00Z', TARGET_START, now)
        fl.check_forecast_lock('2026-11-08T09:00:00Z', TARGET_START)  # no --now: the race start only

    def test_results_of_the_target_are_refused(self):
        with self.assertRaises(ValueError):
            fl.jolpica_results(2026, 20, TARGET_START, TARGET_START)

    def test_prior_values_are_shifted(self):
        frame = pd.DataFrame(dict(
            RaceId=['r1', 'r1', 'r2', 'r2', 'r3', 'r3'],
            RaceStartUtc=pd.to_datetime(['2026-01-01'] * 2 + ['2026-01-08'] * 2 + ['2026-01-15'] * 2, utc=True),
            Driver=['A', 'B'] * 3, Team=['T', 'T'] * 3,
            RaceLapRatio=[1.00, 1.02, 1.01, 1.00, np.nan, np.nan],
            InRegression=[True, True, True, True, False, False],
            RaceWet=[False] * 6, Dnf=[0.0, 1.0, 1.0, 0.0, np.nan, np.nan]))
        out = fl.add_history(frame)
        a = out[out['Driver'] == 'A']['PriorRaceLapRatio'].tolist()
        self.assertTrue(math.isnan(a[0]))
        self.assertAlmostEqual(a[1], 1.00)
        self.assertAlmostEqual(a[2], 1.005)
        team = out.groupby('RaceId', sort=False)['PriorTeamRaceLapRatio'].first().tolist()
        self.assertTrue(math.isnan(team[0]))
        self.assertAlmostEqual(team[1], 1.01)       # mean of race 1 only
        self.assertAlmostEqual(team[2], (1.01 + 1.005) / 2)
        k, d = fl.DNF_PRIOR_RACES, fl.DEFAULT_DNF
        dnf = out.set_index(['RaceId', 'Driver'])['PriorDnfRate']
        self.assertAlmostEqual(dnf['r1', 'A'], d)    # nothing earlier: the default field rate
        self.assertAlmostEqual(dnf['r2', 'B'], (1 + k * 0.5) / (1 + k))   # own DNF, field rate 1/2
        self.assertAlmostEqual(dnf['r3', 'A'], (1 + k * 0.5) / (2 + k))

    def test_wet_race_ratios_do_not_enter_the_prior(self):
        frame = pd.DataFrame(dict(
            RaceId=['r1', 'r2'], RaceStartUtc=pd.to_datetime(['2026-01-01', '2026-01-08'], utc=True),
            Driver=['A', 'A'], Team=['T', 'T'], RaceLapRatio=[1.05, np.nan], InRegression=[True, False],
            RaceWet=[True, False], Dnf=[0.0, np.nan]))
        self.assertTrue(math.isnan(fl.add_history(frame)['PriorRaceLapRatio'].iloc[1]))

    def test_preprocessing_is_fitted_on_the_training_fold_only(self):
        result = run(make_inputs())
        frame = fl.build_frame(*self._frame_args())[0]
        history = frame[~frame['IsTarget']]
        seen = []

        def spy_fit(train_df, features):
            seen.append(set(train_df['RaceId']))
            return fl.fit(train_df, features)

        spy = SimpleNamespace(name='spy', fit=spy_fit, predict_ratio=fl.predict_ratio, predict_proba=None)
        per, _ = fl.validate({'spy': spy}, history, fl.NO_QUALI, sigma=SIGMAS, draws=DRAWS)
        starts_by_race = history.groupby('RaceId')['RaceStartUtc'].first()
        self.assertEqual(len(seen), len(per) + 1)  # the first fold only tunes sigma for the next
        for (_, row), train in zip(per.iterrows(), seen[1:]):
            self.assertNotIn(row['RaceId'], train)
            self.assertTrue(all(starts_by_race[r] < starts_by_race[row['RaceId']] for r in train))
        self.assertGreater(len(result['summary']), 0)
        # The imputer's means come from the training rows; extreme test rows do not change them.
        train = history[history['RaceId'].isin(list(seen[0]))]
        fitted = fl.fit(train, fl.NO_QUALI)
        rows = train[train['InRegression']]
        np.testing.assert_allclose(fitted.pipe.named_steps['simpleimputer'].statistics_,
                                   rows[fl.NO_QUALI].mean().to_numpy())
        test = history[~history['RaceId'].isin(list(seen[0]))].copy()
        before = fl.predict_ratio(fitted, test)
        test.loc[test.index[0], 'GridRank'] = 1e6
        after = fl.predict_ratio(fitted, test)
        pd.testing.assert_series_equal(before.iloc[1:], after.iloc[1:])

    def _history(self):
        frame = fl.build_frame(*self._frame_args())[0]
        return frame[~frame['IsTarget']]

    def test_a_folds_sigma_is_chosen_from_earlier_folds_only(self):
        history = self._history()
        per, summary = fl.validate({'ridge': fl.RIDGE}, history, fl.NO_QUALI, sigma=SIGMAS, draws=DRAWS)
        last = per['RaceStartUtc'].max()
        # Hand the last race's fastest lap to the driver the model rates least likely: only the
        # last fold's own score and the deployed sigma may change, never an earlier fold's sigma.
        changed = history.copy()
        rows = changed.index[changed['RaceStartUtc'] == last]
        ratio = fl.predict_ratio(fl.fit(changed[changed['RaceStartUtc'] < last], fl.NO_QUALI), changed.loc[rows])
        changed.loc[rows, 'IsFastest'] = False
        changed.loc[ratio.idxmax(), 'IsFastest'] = True
        per2, summary2 = fl.validate({'ridge': fl.RIDGE}, changed, fl.NO_QUALI, sigma=SIGMAS, draws=DRAWS)
        # The change moves the all-fold sigma, so a fold tuned on all folds would move with it.
        self.assertNotEqual(summary.loc['ridge', 'Sigma'], summary2.loc['ridge', 'Sigma'])
        early, early2 = per[per['RaceStartUtc'] < last], per2[per2['RaceStartUtc'] < last]
        pd.testing.assert_frame_equal(early.reset_index(drop=True), early2.reset_index(drop=True))
        # The deployed sigma is the one all folds select.
        full = fl.validate({'ridge': fl.RIDGE}, history, fl.NO_QUALI, sigma=(summary.loc['ridge', 'Sigma'],),
                           draws=DRAWS)[1]
        self.assertIn(summary.loc['ridge', 'Sigma'], SIGMAS)
        self.assertEqual(full.loc['ridge', 'Folds'], summary.loc['ridge', 'Folds'])

    def test_with_one_sigma_the_nested_scores_are_the_plain_walk_forward(self):
        history = self._history()
        s = (SIGMAS[0],)
        per = fl.validate({'ridge': fl.RIDGE}, history, fl.NO_QUALI, sigma=s, draws=DRAWS)[0]
        races = fl.race_table(history)
        dry = races[~races['Wet'].astype(bool) & races['Known']].sort_values('RaceStartUtc')
        expected = []
        for _, race in dry.iterrows():
            train_ids = dry.loc[dry['RaceStartUtc'] < race['RaceStartUtc'], 'RaceId']
            if len(train_ids) < fl.MIN_TRAIN_RACES:
                continue
            test = history[history['RaceId'] == race['RaceId']]
            fitted = fl.fit(history[history['RaceId'].isin(train_ids)], fl.NO_QUALI)
            probs = fl.simulate_fastest(fl.predict_ratio(fitted, test), test['PriorDnfRate'], s[0], DRAWS, fl.SEED)
            expected.append((race['RaceId'], fl.score_probs(probs, test)['LogLoss']))
        self.assertEqual(list(zip(per['RaceId'], per['LogLoss'])), expected[1:])  # less the first fold

    def test_a_folds_venue_choice_uses_only_earlier_folds(self):
        order = [f'r{i}' for i in range(8)]
        offsets = dict(zip(order, [0.0, 0.0, 0.0, 0.0, 0.01, -0.01, 0.0, 0.02]))
        fl_s = [88.0 * math.exp(0.02 + offsets[r]) for r in order]  # the offsets explain the times
        times = pd.DataFrame(dict(FLSeconds=fl_s, PracticeRef=[88.0] * 8, QualiBest=[np.nan] * 8), index=order)
        conditions = dict.fromkeys(order, 'dry')
        per, summary = fl.time_validate(times, order, conditions, offsets)
        nested = per[per['Model'] == fl.NESTED_CHOICE].set_index('RaceId')
        base = per[per['Model'] == 'ref x mean ratio'].set_index('RaceId')
        venue = per[per['Model'] == 'ref x mean ratio + venue'].set_index('RaceId')
        self.assertEqual(list(nested.index), list(base.index[1:]))  # the first fold has no earlier fold
        used = []
        for i, race in enumerate(base.index[1:], start=1):
            earlier = base.index[:i]
            use = venue.loc[earlier, 'AbsErr'].mean() < base.loc[earlier, 'AbsErr'].mean()
            self.assertAlmostEqual(nested.loc[race, 'Pred'], (venue if use else base).loc[race, 'Pred'])
            used.append(use)
        self.assertTrue(any(used))  # the venue model wins some earlier folds here
        # Changing the last race's time changes no earlier fold's choice or prediction.
        times2 = times.copy()
        times2.loc['r7', 'FLSeconds'] = 95.0
        nested2 = fl.time_validate(times2, order, conditions, offsets)[0]
        nested2 = nested2[nested2['Model'] == fl.NESTED_CHOICE].set_index('RaceId')
        pd.testing.assert_series_equal(nested['Pred'].iloc[:-1], nested2['Pred'].iloc[:-1])
        # A fold whose circuit has no offset never uses the venue model.
        no_offset = fl.time_validate(times, order, conditions, offsets, has_offset=set())[0]
        no_offset = no_offset[no_offset['Model'] == fl.NESTED_CHOICE].set_index('RaceId')
        pd.testing.assert_series_equal(no_offset['Pred'], base.loc[no_offset.index, 'Pred'], check_names=False)
        self.assertFalse(np.allclose(nested['Pred'], base.loc[nested.index, 'Pred']))

    def _frame_args(self):
        inputs = make_inputs()
        laps, weekend, _ = fl.filter_inputs(inputs['laps'], inputs['weekend'], TARGET_START)
        events = laps[['EventName', 'RaceStartUtc']].drop_duplicates('EventName')
        wet = fl.session_wet_flags(weekend)
        conditions = {n: 'dry' for n in events['EventName']}
        return events, laps, weekend, wet, conditions, inputs['target'], inputs['quali'], inputs['results']


class GuardTest(unittest.TestCase):
    def test_no_target_practice_raises(self):
        with self.assertRaisesRegex(ValueError, 'no dry practice'):
            run(make_inputs(target_practice=False))

    def test_no_dry_practice_reference_in_training_raises_instead_of_a_nan_time(self):
        inputs = make_inputs()
        weekend = inputs['weekend']
        inputs['weekend'] = weekend[(weekend['EventName'] == TARGET) | ~weekend['Session'].isin(fl.ad.PRACTICE)]
        with self.assertRaisesRegex(ValueError, 'dry practice reference'):
            run(inputs)

    def test_the_wet_skill_note_does_not_blame_the_data_once_there_is_enough(self):
        self.assertIn('needed to test it', fl.wet_skill_note(fl.MIN_LAMBDA_RACES - 1))
        enough = fl.wet_skill_note(fl.MIN_LAMBDA_RACES)
        self.assertNotIn('needed', enough)
        self.assertIn('none is implemented', enough)

    def test_a_wet_history_without_race_starts_is_left_out_not_a_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'wet_race_history.json'
            path.write_text(json.dumps(dict(races=[dict(Year=2025, EventName='Old Grand Prix', Category='wet',
                                                        Ratio=1.12)])))
            history = fl.load_wet_history(path)
        self.assertEqual(str(history['RaceStartUtc'].dtype), 'datetime64[ns, UTC]')
        self.assertFalse((history['RaceStartUtc'] < TARGET_START).any())

    def test_no_target_grid_raises(self):
        with self.assertRaisesRegex(ValueError, 'no qualifying order'):
            run(make_inputs(target_grid=False))

    def test_too_few_training_races_raises(self):
        with self.assertRaisesRegex(ValueError, 'at least 4'):
            run(make_inputs(n=3))

    def test_the_floor_counts_the_race_held_out_for_validation(self):
        with self.assertRaisesRegex(ValueError, 'one more to validate'):
            run(make_inputs(n=4))  # four dry races fit a model but leave no fold
        with self.assertRaisesRegex(ValueError, 'one to tune sigma and one more to validate'):
            run(make_inputs(n=5))  # one fold, and it has no earlier fold to tune its sigma on
        run(make_inputs(n=6))

    def test_wet_races_do_not_count_as_training_races(self):
        inputs = make_inputs(n=5)
        inputs['wet_races'] = (race_names(5)[0], race_names(5)[1])
        with self.assertRaisesRegex(ValueError, 'at least 4'):
            run(inputs)

    def test_lock_after_the_start_raises(self):
        with self.assertRaisesRegex(ValueError, '--lock'):
            run(make_inputs(), now=TARGET_START + timedelta(minutes=1), lock=True)
        with self.assertRaisesRegex(ValueError, '--lock'):
            fl.check_lock(TARGET_START, TARGET_START)
        fl.check_lock(TARGET_START - timedelta(minutes=1), TARGET_START)
        self.assertTrue(run(make_inputs(), lock=True)['locked'])

    def test_lock_refuses_a_forecast_fetched_at_or_after_the_start(self):
        for fetched in (TARGET_START.isoformat(), (TARGET_START + timedelta(hours=3)).isoformat(), None):
            with self.assertRaisesRegex(ValueError, '--lock'):
                run(make_inputs(), lock=True, source=dict(source='late', fetched_at=fetched))
        # Without --lock nothing is certified, so the same forecast is allowed.
        late = dict(source='late', fetched_at=(TARGET_START + timedelta(hours=3)).isoformat())
        self.assertFalse(run(make_inputs(), source=late)['locked'])

    def test_venue_history_seasons_are_before_the_target_season(self):
        self.assertEqual(fl.venue_seasons(2026), fl.VENUE_SEASONS)
        self.assertEqual(fl.venue_seasons(2025), (2023, 2024))
        self.assertEqual(fl.venue_seasons(2023), ())

    def test_lock_needs_a_forecast(self):
        with self.assertRaises(SystemExit):
            fl.main(['--lock', '--now', '2026-11-08T08:00Z'])


class ProbabilityTest(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        result = run(make_inputs())
        for scenario in (*fl.SCENARIOS, 'total'):
            self.assertAlmostEqual(result['probs'][scenario].sum(), 1.0, places=9)
            self.assertTrue((result['probs'][scenario] >= 0).all())
        doc = fl.to_json(result)
        self.assertIsNone(doc['written_at'])
        written = TARGET_START + timedelta(hours=2)
        later = fl.to_json(result, written)
        self.assertEqual((later['generated_at'], later['written_at']), (doc['generated_at'], '2026-11-08T19:00:00Z'))
        for scenario in (*fl.SCENARIOS, 'total'):
            self.assertAlmostEqual(sum(d[scenario] for d in doc['probabilities'].values()), 1.0, places=4)

    def test_the_json_records_the_draws_and_seed_that_were_used(self):
        doc = fl.to_json(fl.predict(make_inputs(), WEIGHTS, SOURCE, NOW, draws=DRAWS + 7, seed=5, sigmas=SIGMAS))
        self.assertEqual((doc['model']['draws'], doc['model']['seed']), (DRAWS + 7, 5))

    def test_a_file_outside_the_repository_is_shown_by_its_own_path(self):
        self.assertEqual(fl._shown('/somewhere/else/cache.json'), '/somewhere/else/cache.json')
        self.assertEqual(fl._shown(fl.ROOT / 'results' / 'x.json'), 'results/x.json')

    def test_wet_history_ratios_multiply_the_lap_they_were_measured_against(self):
        inputs = make_inputs(target_q_compound='SOFT')
        weekend = inputs['weekend']
        target = weekend['EventName'] == TARGET
        practice = weekend[target & weekend['Session'].isin(fl.ad.PRACTICE)]['BestLapSeconds'].min()
        weekend.loc[target & (weekend['Session'] == 'Q'), 'BestLapSeconds'] = practice - 1.0
        wet = fl.session_wet_flags(weekend, None)
        self.assertAlmostEqual(fl.dry_reference(weekend[target], wet), practice - 1.0)
        # Without the history file the ratios are over practice laps, so they multiply the practice lap.
        self.assertAlmostEqual(run(inputs)['reference']['wet_scenario_seconds'], practice)
        inputs['wet_history'] = pd.DataFrame(dict(
            Year=2024, EventName=[f'Wet {i}' for i in range(8)], Condition=['wet'] * 4 + ['drying'] * 4,
            RaceStartUtc=[TARGET_START - timedelta(days=400 + i) for i in range(8)], Ratio=[1.1] * 4 + [1.05] * 4))
        result = run(inputs)
        self.assertAlmostEqual(result['reference']['wet_scenario_seconds'], practice - 1.0)
        self.assertEqual(result['reference']['seconds'], practice)
        if result['times']['wet']['source'].startswith('4 '):
            self.assertAlmostEqual(result['times']['wet']['point'], (practice - 1.0) * 1.1, places=6)
            self.assertAlmostEqual(result['times']['drying']['point'], (practice - 1.0) * 1.05, places=6)
        else:
            self.fail(result['times']['wet']['source'])

    def test_certain_dnf_gets_zero(self):
        ratio = pd.Series([1.0, 1.001, 1.002], index=['A', 'B', 'C'])
        p = fl.simulate_fastest(ratio, pd.Series([1.0, 0.1, 0.1], index=ratio.index), 0.005, draws=5000)
        self.assertEqual(p['A'], 0.0)
        self.assertAlmostEqual(p.sum(), 1.0)
        mixed = fl.scenario_probs(p, pd.Series([1.0, 0.1, 0.1], index=ratio.index),
                                  dict(drying=0.5, wet=0.8), WEIGHTS)
        for scenario in mixed:
            self.assertEqual(mixed[scenario]['A'], 0.0)
            self.assertAlmostEqual(mixed[scenario].sum(), 1.0)

    def test_baselines_are_sharp_but_not_degenerate(self):
        race = pd.DataFrame(dict(GridRank=[2.0, 1.0, 3.0], LongRunRatio=[np.nan] * 3), index=[10, 11, 12])
        p = fl.POLE.predict_proba(None, race)
        self.assertEqual(p[11], fl.BASELINE_PICK)
        self.assertAlmostEqual(p.sum(), 1.0)
        self.assertGreater(p.min(), 0)
        self.assertEqual(fl.LONG_RUN.predict_proba(None, race).idxmax(), 11)   # falls back to the grid

    def test_weighted_quantiles_are_ordered(self):
        result = run(make_inputs())
        for scenario in (*fl.SCENARIOS, 'weighted'):
            t = result['times'][scenario]
            self.assertLessEqual(t['q10'], t['q50'])
            self.assertLessEqual(t['q50'], t['q90'])

    def test_score_reads_the_official_lap(self):
        doc = fl.to_json(run(make_inputs()))
        official = [dict(RaceStartUtc=TARGET_START + timedelta(hours=2), Driver='AAA', Seconds=81.0)]
        out = fl.score(doc, official)
        self.assertEqual(out['driver'], 'AAA')
        self.assertAlmostEqual(out['scenarios']['total']['p'], doc['probabilities']['AAA']['total'])
        self.assertTrue(out['setter_in_prediction'])
        with self.assertRaises(ValueError):
            fl.score(doc, [])
        other = fl.score(doc, [dict(RaceStartUtc=TARGET_START, Driver='ZZZ', Seconds=81.0)])
        self.assertFalse(other['setter_in_prediction'])  # flagged, not silently a zero
        with self.assertRaises(ValueError):
            fl.score(doc, [dict(RaceStartUtc=TARGET_START + fl.SCORE_MATCH + timedelta(hours=1), Driver='AAA', Seconds=81.0)])


class FeatureTest(unittest.TestCase):
    def test_wet_q_variant_drops_quali_ratio(self):
        self.assertNotIn('QualiRatio', fl.target_features(True))
        self.assertIn('QualiRatio', fl.target_features(False))
        wet = run(make_inputs(target_q_compound='INTERMEDIATE'))
        self.assertTrue(wet['target_q_wet'])
        self.assertNotIn('QualiRatio', wet['features'])
        dry = run(make_inputs(target_q_compound='SOFT'))
        self.assertFalse(dry['target_q_wet'])
        self.assertIn('QualiRatio', dry['features'])

    def test_weather_file_overrides_the_compound_rule(self):
        inputs = make_inputs(target_q_compound='SOFT')
        inputs['weather'] = dict(session={(TARGET, 'Q'): True}, race={})
        self.assertNotIn('QualiRatio', run(inputs)['features'])

    def test_a_forecast_for_another_race_is_refused(self):
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'forecast.json'
            window = lambda start: dict(start=start.isoformat(), end=(start + timedelta(minutes=105)).isoformat())
            path.write_text(json.dumps(dict(weights=WEIGHTS, race_window_utc=window(TARGET_START))))
            fl.check_forecast_race(path, TARGET_START)
            fl.check_forecast_race(path, TARGET_START + timedelta(hours=1))  # a delayed start, same race
            with self.assertRaisesRegex(ValueError, 'forecast covers'):
                fl.check_forecast_race(path, TARGET_START + timedelta(days=14))
            with self.assertRaisesRegex(ValueError, 'forecast covers'):
                fl.check_forecast_race(path, TARGET_START - timedelta(days=7))
            path.write_text(json.dumps(dict(weights=WEIGHTS)))
            fl.check_forecast_race(path, TARGET_START)  # hand-written weights carry no window

    def test_a_few_ratios_do_not_give_a_narrower_interval_than_the_assumption(self):
        def samples(ratios):
            history = pd.DataFrame(dict(Year=2024, EventName=[f'R{i}' for i in range(len(ratios))],
                                        Condition='drying', Ratio=ratios,
                                        RaceStartUtc=TARGET_START - timedelta(days=400)))
            return fl.ratio_samples('drying', history, {}, pd.DataFrame(), TARGET_START)
        sd = fl.RATIO_DEFAULT['drying'][1]
        logs, label = samples([1.0400, 1.0401, 1.0402])
        self.assertAlmostEqual(float(np.exp(np.mean(logs))), 1.0401, places=4)
        width = np.percentile(logs, 90) - np.percentile(logs, 10)
        self.assertGreater(width, 2 * sd)  # three near-equal races are not a 7 ms interval
        self.assertIn('3 drying races', label)
        self.assertIn('at least the assumed', label)
        wide, _ = samples([1.00, 1.30])  # a spread wider than the assumption is kept
        self.assertGreater(np.percentile(wide, 90) - np.percentile(wide, 10), 4 * sd)
        many = [1.04 + 0.001 * i for i in range(fl.EMPIRICAL_RATIO_SAMPLES)]
        logs, label = samples(many)
        np.testing.assert_allclose(np.exp(logs), many)  # enough races: the ratios themselves
        self.assertNotIn('assumed', label)

    def test_an_unlocked_run_does_not_replace_a_locked_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'prediction.json'
            fl.check_overwrite(path, locked=False)  # nothing there yet
            path.write_text(json.dumps(dict(locked=True, generated_at='2026-11-08T08:23:00+00:00')))
            with self.assertRaisesRegex(ValueError, 'locked prediction'):
                fl.check_overwrite(path, locked=False)
            fl.check_overwrite(path, locked=True)  # a locked run is before the race by construction
            path.write_text(json.dumps(dict(locked=False)))
            fl.check_overwrite(path, locked=False)

    def test_no_saved_prediction_is_replaced_after_the_race_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'prediction.json'
            fl.check_overwrite(path, False, TARGET_START, clock=TARGET_START + timedelta(days=1))  # nothing saved
            path.write_text(json.dumps(dict(locked=False)))
            fl.check_overwrite(path, False, TARGET_START, clock=TARGET_START - timedelta(minutes=1))
            for locked in (False, True):
                with self.assertRaisesRegex(ValueError, 'not replaced after the start'):
                    fl.check_overwrite(path, locked, TARGET_START, clock=TARGET_START)

    def test_score_finds_a_setter_by_car_number_when_the_codes_differ(self):
        doc = fl.to_json(run(make_inputs()))
        official = [dict(RaceStartUtc=TARGET_START, Driver=None, DriverNumber='99', Seconds=72.0)]
        self.assertFalse(fl.score(doc, official)['setter_in_prediction'])
        doc['probabilities'][DRIVERS[1]]['number'] = '99'
        out = fl.score(doc, official)
        self.assertTrue(out['setter_in_prediction'])
        self.assertEqual(out['driver'], DRIVERS[1])
        self.assertGreater(out['scenarios']['total']['p'], 0)

    def test_target_numbers_use_the_openf1_acronym_of_each_car(self):
        grid = pd.DataFrame(dict(Driver=['VER', 'BRO'], Position=[1, 2], Team=['Red Bull', 'Audi'], Number=['3', '7']))
        laps = pd.DataFrame(dict(Driver=['VER', 'XYZ'], DriverNumber=['3', '7'],
                                 RaceStartUtc=[TARGET_START - timedelta(days=7)] * 2))
        self.assertEqual(fl.target_numbers(grid, laps), {'VER': '3', 'XYZ': '7'})
        self.assertEqual(fl.target_numbers(grid.drop(columns='Number'), laps), {})

    def test_wet_ratios_of_a_replay_stop_at_its_now(self):
        with patch.object(fl, 'ratio_samples', wraps=fl.ratio_samples) as samples:
            fl.predict(dict(make_inputs(), replay_now=NOW), WEIGHTS, SOURCE, NOW, draws=DRAWS, sigmas=SIGMAS)
        self.assertEqual({c.args[4] for c in samples.call_args_list}, {NOW - fl.ad.RACE_DELAY})

    def test_a_live_run_keeps_the_targets_fresh_qualifying_rows(self):
        inputs = make_inputs(target_q_compound='SOFT')  # a dry Q, so QualiRatio is a feature
        q = inputs['weekend'][(inputs['weekend']['EventName'] == TARGET) & (inputs['weekend']['Session'] == 'Q')]
        just_after = q['SessionStartUtc'].iloc[0] + timedelta(hours=1)  # within SESSION_DELAY of Q
        with patch.object(fl, 'ratio_samples', wraps=fl.ratio_samples) as samples:
            live = fl.predict(inputs, WEIGHTS, SOURCE, just_after, draws=DRAWS, sigmas=SIGMAS)
        self.assertEqual({c.args[4] for c in samples.call_args_list}, {TARGET_START})
        self.assertTrue(live['target_rows']['QualiRatio'].notna().all())
        replay = fl.predict(dict(inputs, replay_now=just_after), WEIGHTS, SOURCE, just_after, draws=DRAWS,
                            sigmas=SIGMAS)
        self.assertTrue(replay['target_rows']['QualiRatio'].isna().all())

    def test_score_reports_whether_the_prediction_was_written_before_the_start(self):
        result = run(make_inputs())
        official = [dict(RaceStartUtc=TARGET_START, Driver=DRIVERS[0], Seconds=72.0)]
        self.assertIsNone(fl.score(fl.to_json(result), official)['written_before_start'])
        for written, before in ((TARGET_START - timedelta(hours=1), True), (TARGET_START, False)):
            self.assertIs(fl.score(fl.to_json(result, written), official)['written_before_start'], before)

    def test_a_car_that_never_started_or_was_disqualified_did_not_retire(self):
        statuses = ['Finished', '+1 Lap', 'Engine', 'Did not start', 'Withdrew', 'Disqualified', 'Excluded']
        rows = [dict(Driver=dict(code=f'D{i:02d}', familyName='x'), Constructor=dict(name='Ferrari'), laps='10',
                     status=s) for i, s in enumerate(statuses)]
        data = dict(MRData=dict(RaceTable=dict(Races=[dict(Results=rows)])))
        with patch.object(fl, 'jolpica', return_value=(data, 'file')):
            frame, _ = fl.jolpica_results(2026, 3, TARGET_START - timedelta(days=30), TARGET_START)
        self.assertEqual(list(frame['Dnf']), [False, False, True, None, None, False, False])

    def test_a_race_never_started_is_left_out_of_the_retirement_rate(self):
        args = frame_args()
        first = args['events'].iloc[0]['EventName']
        drivers = sorted(args['laps'].loc[args['laps']['EventName'] == first, 'Driver'].unique())
        absent, other = drivers[0], drivers[2]

        def frame_with(flag):
            results = {first: pd.DataFrame(dict(Driver=drivers, Team='T', Laps=50, Status='x',
                                                Dnf=[flag, True] + [False] * (len(drivers) - 2), Number=None))}
            return fl.build_frame(results=results, **args)[0]
        frame = frame_with(None)
        row = frame[(frame['RaceId'] == first) & (frame['Driver'] == absent)].iloc[0]
        self.assertTrue(np.isnan(row['Dnf']))
        self.assertEqual(frame[(frame['RaceId'] == first) & (frame['Driver'] == other)].iloc[0]['Dnf'], 0.0)
        later = lambda f: f[(f['RaceId'] != first) & (f['Driver'] == absent)]['PriorDnfRate'].iloc[0]
        self.assertGreater(later(frame_with(True)), later(frame))
        self.assertNotEqual(later(frame_with(False)), later(frame))  # not counted as a clean start either

    def test_jolpica_codes_follow_the_openf1_acronym_of_the_car_number(self):
        laps = pd.DataFrame(dict(Driver=['VER', 'OLD', 'NEW'], DriverNumber=['3', '40', '40'],
                                 RaceStartUtc=pd.to_datetime(['2026-03-08', '2026-03-08', '2026-03-15'], utc=True)))
        self.assertEqual(fl.driver_numbers(laps), {'3': 'VER', '40': 'NEW'})
        self.assertEqual(fl.driver_numbers(pd.DataFrame(dict(Driver=['VER']))), {})
        jolpica = pd.DataFrame(dict(Driver=['VER', 'STA', 'XXX'], Number=['3', '40', None]))
        frame, changed = fl.openf1_codes(jolpica, {'3': 'VER', '40': 'NEW'})
        self.assertEqual(list(frame['Driver']), ['VER', 'NEW', 'XXX'])
        self.assertEqual(changed, ['STA->NEW'])
        self.assertEqual(fl.openf1_codes(None, {'3': 'VER'}), (None, []))

    def test_a_stand_in_keeps_his_fastest_lap_under_jolpicas_other_code(self):
        args = frame_args()
        first = args['events'].iloc[0]['EventName']
        laps = args.pop('laps').copy()
        codes = sorted(laps['Driver'].unique())
        laps['DriverNumber'] = laps['Driver'].map({d: str(i + 1) for i, d in enumerate(codes)})
        race = laps[laps['EventName'] == first]
        quick = race.loc[race['IsFastest'], 'Driver'].iloc[0]
        drivers = list(race['Driver'])
        jolpica_names = ['ZZZ' if d == quick else d for d in drivers]
        results = {first: pd.DataFrame(dict(Driver=jolpica_names, Team='T', Laps=50, Status='Finished', Dnf=False,
                                            Number=list(race['DriverNumber'])))}
        frame, notes = fl.build_frame(laps=laps, results=results, **args)
        rows = frame[frame['RaceId'] == first]
        self.assertNotIn('ZZZ', set(rows['Driver']))
        self.assertEqual(list(rows.loc[rows['IsFastest'], 'Driver']), [quick])
        self.assertTrue(any(f'ZZZ->{quick}' in note for note in notes))

    def test_standings_saved_soon_after_their_race_are_downloaded_again(self):
        import os
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        race = now - timedelta(days=30)
        standings = dict(MRData=dict(StandingsTable=dict(StandingsLists=[dict(round='3')])))
        with tempfile.TemporaryDirectory() as tmp, patch.object(fl.ad, 'get_json', return_value=standings) as get_json:
            _, file = fl.jolpica('2026/3/driverStandings.json', cache_dir=tmp)
            stamp = (race + timedelta(days=1)).timestamp()
            os.utime(file, (stamp, stamp))
            fl.jolpica('2026/3/driverStandings.json', cache_dir=tmp)  # no race date known: kept
            self.assertEqual(get_json.call_count, 1)
            os.utime(file, (stamp, stamp))
            fl.jolpica('2026/3/driverStandings.json', cache_dir=tmp, race_start=race)
            self.assertEqual(get_json.call_count, 2)
            fl.jolpica('2026/3/driverStandings.json', cache_dir=tmp, race_start=race)  # saved now: final
            self.assertEqual(get_json.call_count, 2)

    def test_the_venue_offset_needs_the_target_circuits_own_offset(self):
        summary = pd.DataFrame(dict(MAE=[0.5, 0.3]), index=['ref x mean ratio', 'ref x mean ratio + venue'])
        self.assertEqual(fl.venue_choice(summary, 'vegas', dict(vegas=0.01)), (True, None))
        use, note = fl.venue_choice(summary, None, dict(vegas=0.01))
        self.assertFalse(use)
        self.assertIn('no venue history', note)
        self.assertFalse(fl.venue_choice(summary, 'losail', dict(vegas=0.01))[0])
        worse = pd.DataFrame(dict(MAE=[0.3, 0.5]), index=summary.index)
        self.assertEqual(fl.venue_choice(worse, 'vegas', dict(vegas=0.01)), (False, None))

    def test_weights_need_one_value_per_scenario(self):
        for bad in ('0.6,0.4', '0.5,0.3,0.1,0.1'):
            with self.assertRaises(SystemExit), patch('sys.stderr'):
                fl.main(['--weights', bad, '--no-write'])

    def test_an_empty_answer_does_not_replace_a_cached_result(self):
        import os
        from datetime import datetime, timezone
        race = datetime.now(timezone.utc) - timedelta(days=3)
        full = dict(MRData=dict(RaceTable=dict(Races=[dict(
            date=race.strftime('%Y-%m-%d'), time=race.strftime('%H:%M:%SZ'), Results=[dict(x=1)])])))
        empty = dict(MRData=dict(RaceTable=dict(Races=[])))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(fl.ad, 'get_json', return_value=full):
                _, file = fl.jolpica('2026/3/results.json', cache_dir=tmp)
            old = (datetime.now(timezone.utc) - timedelta(days=2)).timestamp()
            os.utime(file, (old, old))  # provisional and a day old: asked for again
            with patch.object(fl.ad, 'get_json', return_value=empty) as get_json:
                data, _ = fl.jolpica('2026/3/results.json', cache_dir=tmp)
                self.assertEqual(get_json.call_count, 1)
                self.assertEqual(data, full)
                self.assertEqual(fl.jolpica('2026/4/results.json', cache_dir=tmp)[0], empty)  # nothing cached

    def test_without_jolpica_results_a_practice_only_driver_is_not_a_race_entry(self):
        args = frame_args()
        first = args['events'].iloc[0]['EventName']
        weekend = args.pop('weekend')
        rookie = weekend[(weekend['EventName'] == first) & (weekend['Driver'] == weekend['Driver'].iloc[0])].copy()
        rookie['Driver'] = 'RKY'
        frame, _ = fl.build_frame(weekend=pd.concat([weekend, rookie], ignore_index=True), results={}, **args)
        self.assertNotIn('RKY', set(frame.loc[frame['RaceId'] == first, 'Driver']))

    def test_a_result_saved_soon_after_its_race_is_downloaded_again(self):
        import os
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        race = now - timedelta(days=30)
        document = dict(MRData=dict(RaceTable=dict(Races=[dict(
            date=race.strftime('%Y-%m-%d'), time=race.strftime('%H:%M:%SZ'), Results=[])])))
        with tempfile.TemporaryDirectory() as tmp, patch.object(fl.ad, 'get_json', return_value=document) as get_json:
            _, file = fl.jolpica('2026/3/results.json', cache_dir=tmp)

            def read_at(days_ago):
                stamp = (now - timedelta(days=days_ago)).timestamp()
                os.utime(file, (stamp, stamp))
                before = get_json.call_count
                fl.jolpica('2026/3/results.json', cache_dir=tmp)
                return get_json.call_count - before
            self.assertEqual(read_at(0), 0)    # saved long after the race: final
            self.assertEqual(read_at(20), 0)   # saved 10 days after the race: final
            self.assertEqual(read_at(29), 1)   # saved the day after the race, a month ago: provisional
        self.assertFalse(fl.provisional(file, document))  # the file is gone

    def test_a_running_seasons_cached_calendar_goes_stale(self):
        import os
        from datetime import datetime, timezone
        document = dict(MRData=dict(RaceTable=dict(Races=[dict(
            round='1', raceName='A', date='2026-03-08', time='04:00:00Z', Circuit=dict(circuitId='a'))])))
        year = datetime.now(timezone.utc).year
        with tempfile.TemporaryDirectory() as tmp, patch.object(fl.ad, "get_json", return_value=document) as get_json:
            _, file = fl.jolpica_schedule(year, cache_dir=tmp)
            fl.jolpica_schedule(year, cache_dir=tmp)
            self.assertEqual(get_json.call_count, 1)  # a fresh copy is reused
            old = (datetime.now(timezone.utc) - fl.SCHEDULE_MAX_AGE - timedelta(hours=1)).timestamp()
            os.utime(file, (old, old))
            fl.jolpica_schedule(year, cache_dir=tmp)
            self.assertEqual(get_json.call_count, 2)  # yesterday's calendar is asked for again
            _, past = fl.jolpica_schedule(year - 1, cache_dir=tmp)
            os.utime(past, (old, old))
            fl.jolpica_schedule(year - 1, cache_dir=tmp)
            self.assertEqual(get_json.call_count, 3)  # a finished season's calendar is kept

    def test_a_stale_calendar_is_still_used_when_jolpica_is_down(self):
        import os
        from datetime import datetime, timezone
        document = dict(MRData=dict(RaceTable=dict(Races=[dict(
            round='1', raceName='A', date='2026-03-08', time='04:00:00Z', Circuit=dict(circuitId='a'))])))
        year = datetime.now(timezone.utc).year
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(fl.ad, 'get_json', return_value=document):
                frame, file = fl.jolpica_schedule(year, cache_dir=tmp)
            old = (datetime.now(timezone.utc) - timedelta(days=3)).timestamp()
            os.utime(file, (old, old))
            with patch.object(fl.ad, 'get_json', side_effect=fl.ad.DownloadError('down')):
                again, _ = fl.jolpica_schedule(year, cache_dir=tmp)
                pd.testing.assert_frame_equal(again, frame)
                with self.assertRaises(fl.ad.DownloadError):
                    fl.jolpica_schedule(year - 1, cache_dir=tmp)  # nothing cached: the error stands

    def test_an_empty_season_from_jolpica_matches_no_round(self):
        empty = dict(MRData=dict(RaceTable=dict(Races=[])))
        with tempfile.TemporaryDirectory() as tmp, patch.object(fl.ad, 'get_json', return_value=empty):
            schedule, _ = fl.jolpica_schedule(2026, cache_dir=tmp)
        self.assertEqual(fl.match_rounds(schedule, [('A Grand Prix', TARGET_START)]), {})

    def test_standings_documents_are_cached(self):
        standings = dict(MRData=dict(StandingsTable=dict(StandingsLists=[dict(round='3')])))
        with tempfile.TemporaryDirectory() as tmp, patch.object(fl.ad, 'get_json', return_value=standings) as get_json:
            fl.jolpica('2026/3/driverStandings.json', cache_dir=tmp)
            fl.jolpica('2026/3/driverStandings.json', cache_dir=tmp)
            self.assertEqual(get_json.call_count, 1)

    def test_a_wet_history_without_any_ratio_source_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'wet.json'
            path.write_text(json.dumps(dict(rows=[dict(Year=2025, EventName='X', Category='wet',
                                                       RaceStartUtc='2025-07-06T14:00:00Z', Laps=50)])))
            with self.assertRaisesRegex(ValueError, 'no Ratio column'):
                fl.load_wet_history(path)

    def test_a_wet_race_without_a_ratio_is_still_a_wet_race(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'wet.json'
            path.write_text(json.dumps(dict(rows=[
                dict(Year=2025, EventName='Soaked', Category='wet', RaceStartUtc='2025-07-06T14:00:00Z', Ratio=None),
                dict(Year=2025, EventName='Damp', Category='wet', RaceStartUtc='2025-07-27T13:00:00Z', Ratio=1.1)])))
            history = fl.load_wet_history(path)
        self.assertEqual(list(history['EventName']), ['Soaked', 'Damp'])
        venue = pd.DataFrame(dict(
            Year=2025, CircuitId=['soaked', 'a', 'b'], FLSeconds=[110.0, 91.0, 92.0], PoleSeconds=[90.0, 90.0, 90.0],
            RaceStartUtc=pd.to_datetime(['2025-07-06T14:00:00Z', '2025-05-04T13:00:00Z', '2025-06-01T13:00:00Z'])))
        self.assertNotIn('soaked', fl.venue_offsets(venue, history))
        logs, _ = fl.ratio_samples('wet', history, {}, pd.DataFrame(), TARGET_START)
        self.assertFalse(np.isnan(logs).any())

    def test_a_wet_race_without_a_fastest_lap_gives_no_ratio(self):
        times = pd.DataFrame(dict(FLSeconds=[np.nan, 99.0, 100.0], PracticeRef=[90.0, 90.0, 90.0]), index=['A', 'B', 'C'])
        with patch.object(fl, 'EMPIRICAL_RATIO_SAMPLES', 2):
            logs, label = fl.ratio_samples('wet', None, dict(A='wet', B='wet', C='wet'), times, TARGET_START)
        self.assertEqual(len(logs), 2)
        self.assertFalse(np.isnan(logs).any())

    def test_jolpica_rows_use_the_openf1_team_name_and_always_have_a_driver(self):
        def entry(code, family, constructor, **kw):
            driver = dict(familyName=family, **({'code': code} if code else {}))
            return dict(Driver=driver, Constructor=dict(name=constructor), position='1', **kw)
        quali = dict(MRData=dict(RaceTable=dict(Races=[dict(QualifyingResults=[
            entry('VER', 'Verstappen', 'Red Bull'), entry(None, 'Standin', 'RB F1 Team'),
            entry('LEC', 'Leclerc', 'Ferrari')])])))
        with patch.object(fl, 'jolpica', return_value=(quali, 'file')):
            frame, _ = fl.jolpica_qualifying(2026, 3)
        self.assertEqual(list(frame['Driver']), ['VER', 'STA', 'LEC'])
        self.assertEqual(list(frame['Team']), ['Red Bull Racing', 'Racing Bulls', 'Ferrari'])
        results = dict(MRData=dict(RaceTable=dict(Races=[dict(Results=[
            entry(None, 'Standin', 'Sauber', laps='50', status='Finished')])])))
        with patch.object(fl, 'jolpica', return_value=(results, 'file')):
            frame, _ = fl.jolpica_results(2026, 3, TARGET_START - timedelta(days=30), TARGET_START)
        self.assertEqual((frame.loc[0, 'Driver'], frame.loc[0, 'Team']), ('STA', 'Audi'))

    def test_the_targets_own_wet_ratio_is_kept_out_whatever_the_clocks_say(self):
        def history(start, year=2026):
            return pd.DataFrame(dict(Year=[2024, 2025, year], EventName=['A', 'B', 'Target under another name'],
                                     Condition='wet', Ratio=[1.10, 1.10, 1.50],
                                     RaceStartUtc=[TARGET_START - timedelta(days=700),
                                                   TARGET_START - timedelta(days=350), start]))
        times = pd.DataFrame(columns=['FLSeconds', 'PracticeRef'])
        raw = patch.object(fl, 'EMPIRICAL_RATIO_SAMPLES', 2)  # the raw ratios, to see which rows were used
        raw.start()
        self.addCleanup(raw.stop)
        for start in (TARGET_START, TARGET_START - timedelta(hours=3), TARGET_START + timedelta(hours=2), pd.NaT):
            logs, _ = fl.ratio_samples('wet', history(start), {}, times, TARGET_START)
            np.testing.assert_allclose(np.exp(logs), [1.10, 1.10])
        logs, _ = fl.ratio_samples('wet', history(TARGET_START - timedelta(days=7)), {}, times, TARGET_START)
        self.assertEqual(len(logs), 3)  # last week's race is history
        logs, _ = fl.ratio_samples('wet', history(pd.NaT, year=2025), {}, times, TARGET_START)
        self.assertEqual(len(logs), 3)  # an undated row of an earlier season too

    def test_a_session_is_wet_when_exactly_half_the_best_laps_are_on_wet_tyres(self):
        weekend = pd.DataFrame(dict(EventName='X', Session=['FP1'] * 4 + ['FP2'] * 3,
                                    BestLapCompound=['INTERMEDIATE', 'WET', 'MEDIUM', 'SOFT',
                                                     'INTERMEDIATE', 'SOFT', 'MEDIUM']))
        self.assertEqual(fl.session_wet_flags(weekend), {('X', 'FP1'): True, ('X', 'FP2'): False})
        self.assertIn('at least half', fl.__doc__)

    def test_wet_history_reads_the_ratio_column_and_no_lookalike(self):
        import json
        import tempfile
        from pathlib import Path
        rows = [dict(Year=2024, EventName='X', RaceStartUtc='2024-11-03T15:30:00+00:00', RainRatio=0.4,
                     Category='wet', Ratio=1.168)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'wet_race_history.json'
            path.write_text(json.dumps(dict(rows=rows)))
            self.assertEqual(list(fl.load_wet_history(path)['Ratio']), [1.168])

    def test_wet_history_category_column_keeps_dry_rows_dry(self):
        import json
        import tempfile
        from pathlib import Path
        rows = [dict(Year=2023, EventName='São Paulo Grand Prix', RaceStartUtc='2023-11-05T17:00:00+00:00',
                     Category='dry', Ratio=1.035),
                dict(Year=2024, EventName='São Paulo Grand Prix', RaceStartUtc='2024-11-03T15:30:00+00:00',
                     Category='wet', Ratio=1.168),
                dict(Year=2025, EventName='British Grand Prix', RaceStartUtc='2025-07-06T14:00:00+00:00',
                     Category='drying', Ratio=1.052)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'wet_race_history.json'
            path.write_text(json.dumps(dict(rows=rows)))
            history = fl.load_wet_history(path)
        self.assertEqual(list(history['Condition']), ['dry', 'wet', 'drying'])
        venue = pd.DataFrame(dict(
            Year=[2023, 2024], CircuitId=['interlagos', 'interlagos'],
            RaceStartUtc=pd.to_datetime(['2023-11-05T17:00:00Z', '2024-11-03T15:30:00Z'], utc=True),
            FLSeconds=[72.486, 80.472], PoleSeconds=[70.727, 79.0]))
        offsets = fl.venue_offsets(venue, history)
        self.assertIn('interlagos', offsets)  # the dry 2023 race is kept, the wet 2024 one dropped

    def test_challenger_without_ratio_is_handled(self):
        def proba(fitted, race_df):
            return pd.Series(1 / len(race_df), index=race_df.index, name='PFastest')
        flat = SimpleNamespace(name='flat', fit=lambda train_df, features: None,
                               predict_ratio=lambda fitted, df: None, predict_proba=proba)
        result = run(make_inputs(), challengers={'flat': flat})
        self.assertIn('flat', result['summary'].index)
        self.assertEqual(result['chosen'], 'ridge')


def profile(name, start, session, driver, seconds, share, bins=100):
    """A lap profile row: the first `share` of the stretches flat out, taking `share` of the lap time."""
    flat = int(round(share * bins))
    secs = [seconds * share / flat] * flat + [seconds * (1 - share) / (bins - flat)] * (bins - flat)
    return dict(EventName=name, RaceStartUtc=start, Session=session,
                SessionStartUtc=start if session == 'R' else start - timedelta(hours=26), Driver=driver,
                DriverNumber='1', LapSeconds=seconds, LapNumber=10, BinSeconds=secs,
                FullThrottle=[1] * flat + [0] * (bins - flat),
                SpeedKmh=[300.0 - 2 * i for i in range(flat)] + [120.0 + (i % 7) * 10 for i in range(bins - flat)])


def with_profiles(inputs, corner_ratio=1.06, straight_ratio=1.0):
    """Profiles for every race's reference lap and fastest lap, and fastest laps rescaled so that each
    race's straights take straight_ratio and its corners corner_ratio times the reference lap's. The
    straight share differs between circuits (20% to 62%), so one overall ratio cannot fit them all."""
    laps, weekend = inputs['laps'].copy(), inputs['weekend']
    names = list(dict.fromkeys(laps['EventName'])) + [TARGET]
    rows = []
    for i, name in enumerate(names):
        share = 0.2 + 0.06 * (i % 8)
        wk = weekend[weekend['EventName'] == name]
        seconds, session, driver = fl.practice_reference(wk, {})
        start = wk['RaceStartUtc'].iloc[0]
        rows.append(profile(name, start, session, driver, seconds, share))
        if name == TARGET:
            continue
        straight, corner = seconds * share * straight_ratio, seconds * (1 - share) * corner_ratio
        race = laps['EventName'] == name
        scale = (straight + corner) / laps.loc[race, 'BestLapSeconds'].min()
        laps.loc[race, 'BestLapSeconds'] = laps.loc[race, 'BestLapSeconds'] * scale
        setter = laps.loc[laps.loc[race, 'BestLapSeconds'].idxmin(), 'Driver']
        # The race lap goes the same distance; it is timed over the reference lap's stretches.
        lap = profile(name, start, 'R', setter, straight + corner, straight / (straight + corner))
        lap['FullThrottle'], lap['SpeedKmh'] = rows[-1]['FullThrottle'], rows[-1]['SpeedKmh']
        lap['BinSeconds'] = ([straight / sum(rows[-1]['FullThrottle'])] * sum(rows[-1]['FullThrottle'])
                             + [corner / (100 - sum(rows[-1]['FullThrottle']))] * (100 - sum(rows[-1]['FullThrottle'])))
        rows.append(lap)
    return dict(inputs, laps=laps, profiles=pd.DataFrame(rows))


class StraightCornerTest(unittest.TestCase):
    def test_zone_split_times_a_lap_over_the_reference_laps_straights_and_corners(self):
        ref = dict(EventName='X', LapSeconds=10.0, BinSeconds=[1.0] * 10, FullThrottle=[1] * 4 + [0] * 6,
                   SpeedKmh=[300.0] * 4 + [100.0] * 2 + [250.0] * 4)
        lap = dict(EventName='X', LapSeconds=11.0, BinSeconds=[1.0] * 10, FullThrottle=[1] * 10, SpeedKmh=[300.0] * 10)
        np.testing.assert_allclose(fl.zone_split(ref, ref), [4.0, 2.0, 4.0])
        # Scaled to the official 11.0 s, and cut by ref's throttle and speed, not the lap's own.
        np.testing.assert_allclose(fl.zone_split(ref, lap), [4.4, 2.2, 4.4])

    def test_a_zone_no_earlier_race_had_takes_the_whole_lap_ratio(self):
        logs = np.array([[0.01, 0.03, np.nan], [0.03, 0.05, np.nan]])
        np.testing.assert_allclose(fl.zone_ratios(logs, 0.04), np.exp([0.02, 0.04, 0.04]))

    def test_the_corner_model_fits_circuits_with_different_straights(self):
        order = [f'r{i}' for i in range(8)]
        shares = [0.2, 0.6, 0.3, 0.7, 0.25, 0.5, 0.65, 0.35]
        ref = 90.0
        # Slow corners take a third of the corner time; the race is 2% slower there and 7% in fast ones.
        times = pd.DataFrame(dict(
            PracticeRef=ref, QualiBest=np.nan, StraightRef=[ref * s for s in shares],
            SlowCornerRef=[ref * (1 - s) / 3 for s in shares], FastCornerRef=[ref * (1 - s) * 2 / 3 for s in shares]),
            index=order)
        for zone, ratio in (('Straight', 1.002), ('SlowCorner', 1.02), ('FastCorner', 1.07)):
            times[f'{zone}FL'] = times[f'{zone}Ref'] * ratio
        times['FLSeconds'] = times[['StraightFL', 'SlowCornerFL', 'FastCornerFL']].sum(axis=1)
        per, summary = fl.time_validate(times, order, dict.fromkeys(order, 'dry'), {})
        self.assertAlmostEqual(summary.loc[fl.CORNER_MODEL, 'MAE'], 0.0, places=9)
        self.assertGreater(summary.loc[fl.BASE_MODEL, 'MAE'], 0.5)
        nested = per[per['Model'] == fl.NESTED_CHOICE].set_index('RaceId')
        corner = per[per['Model'] == fl.CORNER_MODEL].set_index('RaceId')
        pd.testing.assert_series_equal(nested['Pred'], corner.loc[nested.index, 'Pred'])

    def test_a_prediction_uses_straight_and_corner_ratios_when_they_validate_better(self):
        result = run(with_profiles(make_inputs(n=10)))
        self.assertEqual(result['time_model'], fl.CORNER_MODEL)
        zones = result['corner_split']['zones']
        self.assertAlmostEqual(zones['Straight']['ratio'], 1.0, places=9)
        self.assertAlmostEqual(zones['SlowCorner']['ratio'], 1.06, places=9)  # the helper's corners are all slow
        self.assertEqual(zones['FastCorner']['seconds'], 0.0)
        ref = result['reference']['seconds']
        self.assertAlmostEqual(sum(v['seconds'] for v in zones.values()), ref, places=6)
        self.assertAlmostEqual(result['times']['dry']['point'],
                               zones['Straight']['seconds'] + 1.06 * zones['SlowCorner']['seconds'], places=6)
        self.assertFalse(result['use_venue'])
        self.assertIn('straight_corner', fl.to_json(result)['time'])
        self.assertIn('slow corners', fl.render_summary(result))

    def test_without_profiles_the_ratio_model_is_used_and_said_so(self):
        result = run(make_inputs(n=10))
        self.assertEqual(result['time_model'], fl.BASE_MODEL)
        self.assertIsNone(result['corner_split'])
        self.assertTrue(any('no lap_profiles file' in n for n in result['notes']))

    def test_the_corner_model_is_not_used_when_it_validates_worse(self):
        # Every fastest lap is exactly 1.03 times its reference lap (the plain ratio is right), and the
        # race laps' split between straights and corners is noise: the corner model only loses.
        inputs = with_profiles(make_inputs(n=10))
        laps, profiles = inputs['laps'].copy(), inputs['profiles'].copy()
        rng = np.random.default_rng(0)
        for name in laps['EventName'].unique():
            race = laps['EventName'] == name
            ref = fl.practice_reference(inputs['weekend'][inputs['weekend']['EventName'] == name], {})[0]
            laps.loc[race, 'BestLapSeconds'] *= 1.03 * ref / laps.loc[race, 'BestLapSeconds'].min()
            i = profiles.index[(profiles['EventName'] == name) & (profiles['Session'] == 'R')][0]
            flat = np.array(profiles.at[i, 'FullThrottle'], bool)
            straight = 1.03 * ref * rng.uniform(0.2, 0.7)
            secs = np.where(flat, straight / flat.sum(), (1.03 * ref - straight) / (~flat).sum())
            profiles.at[i, 'BinSeconds'], profiles.at[i, 'LapSeconds'] = list(secs), 1.03 * ref
        result = run(dict(inputs, laps=laps, profiles=profiles))
        mae = result['time_summary']['MAE']
        self.assertGreater(mae[fl.CORNER_MODEL], mae[fl.BASE_MODEL])
        self.assertEqual(result['time_model'], fl.BASE_MODEL)
        self.assertIsNotNone(result['corner_split'])  # measured and reported, just not used

    def test_profiles_of_the_target_race_and_later_races_are_never_used(self):
        inputs = with_profiles(make_inputs(n=10))
        clean = run(inputs)
        p = inputs['profiles']
        ref = p[(p['EventName'] == TARGET)].iloc[0]
        leaked = [dict(profile(TARGET, TARGET_START, 'R', 'AAA', 70.0, 0.9), FullThrottle=ref['FullThrottle']),
                  profile('Later Grand Prix', TARGET_START + timedelta(days=7), 'R', 'AAA', 70.0, 0.9)]
        result = run(dict(inputs, profiles=pd.concat([p, pd.DataFrame(leaked)], ignore_index=True)))
        self.assertEqual(result['times'], clean['times'])
        kept = fl.filter_profiles(pd.concat([p, pd.DataFrame(leaked)], ignore_index=True), inputs['target'])
        self.assertFalse(((kept['EventName'] == TARGET) & (kept['Session'] == 'R')).any())
        self.assertNotIn('Later Grand Prix', set(kept['EventName']))
        self.assertTrue(((kept['EventName'] == TARGET) & (kept['Session'] != 'R')).any())  # its practice is allowed

    def test_a_replay_does_not_use_a_practice_profile_from_after_its_now(self):
        inputs = with_profiles(make_inputs(n=10))
        p = inputs['profiles']
        target_practice = p[(p['EventName'] == TARGET) & (p['Session'] != 'R')]
        now = target_practice['SessionStartUtc'].min() - timedelta(hours=1)
        kept = fl.filter_profiles(p, inputs['target'], now)
        self.assertFalse((kept['EventName'] == TARGET).any())

    def test_telemetry_that_does_not_match_the_circuit_is_not_used(self):
        inputs = with_profiles(make_inputs(n=10))
        p = inputs['profiles'].copy()
        bad = p.index[(p['EventName'] == 'Race 3 Grand Prix') & (p['Session'] == 'R')][0]
        p.at[bad, 'SpeedKmh'] = list(np.random.default_rng(1).uniform(100, 300, 100))
        result = run(dict(inputs, profiles=p))
        self.assertEqual(result['corner_split']['races'], run(inputs)['corner_split']['races'] - 1)
        self.assertTrue(any('Race 3 Grand Prix: telemetry of the fastest lap' in n for n in result['notes']))
        # A target reference lap unlike the weekend's other practice laps is not used either.
        p = inputs['profiles'].copy()
        ref = p[(p['EventName'] == TARGET)].iloc[0]
        other = dict(ref.to_dict(), Session='FP1' if ref['Session'] != 'FP1' else 'FP2', LapSeconds=99.0,
                     SpeedKmh=list(np.random.default_rng(2).uniform(100, 300, 100)))
        result = run(dict(inputs, profiles=pd.concat([p, pd.DataFrame([other])], ignore_index=True)))
        self.assertIsNone(result['corner_split'])
        self.assertEqual(result['time_model'], fl.BASE_MODEL)
        self.assertTrue(any(f'{TARGET}: telemetry of the reference lap' in n for n in result['notes']))

    def test_a_profile_of_another_lap_is_not_matched(self):
        row = profile('X', TARGET_START, 'FP2', 'AAA', 80.0, 0.5)
        frame = pd.DataFrame([row])
        self.assertIsNotNone(fl.find_profile(frame, 'X', 'FP2', 'AAA', 80.001))
        self.assertIsNone(fl.find_profile(frame, 'X', 'FP2', 'AAA', 80.01))
        self.assertIsNone(fl.find_profile(frame, 'X', 'FP3', 'AAA', 80.0))


if __name__ == '__main__':
    unittest.main()
