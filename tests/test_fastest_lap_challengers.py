"""Offline tests for the fastest-lap challenger models."""
import unittest

import numpy as np
import pandas as pd

import fastest_lap_challengers as fc

FEATURES = ['GridRank', 'QualiRatio', 'PriorRaceLapRatio', 'PriorDnfRate']
DRIVERS = ['AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'FFF']


def make_frame(n_races=8, seed=0, start='2026-03-08 05:00'):
    """Synthetic races where the lowest QualiRatio driver tends to set the fastest lap."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_races):
        race_id = f'Race {r:02d}'
        start_utc = pd.Timestamp(start, tz='UTC') + pd.Timedelta(14 * r, unit='D')
        quali = 1.0 + rng.uniform(0.0, 0.02, len(DRIVERS))
        ratio = quali + rng.normal(0.0, 0.002, len(DRIVERS))
        ratio = ratio - ratio.min() + 1.0
        for i, driver in enumerate(DRIVERS):
            rows.append(dict(
                RaceId=race_id, RaceStartUtc=start_utc, Driver=driver, Team=f'T{i // 2}',
                GridRank=float(pd.Series(quali).rank().iloc[i]), QualiRatio=quali[i],
                PriorRaceLapRatio=1.0 + rng.uniform(0, 0.02), PriorDnfRate=rng.uniform(0, 0.3),
                RaceLapRatio=ratio[i], IsFastest=bool(ratio[i] == 1.0), InRegression=True,
            ))
    return pd.DataFrame(rows)


def target_race(quali):
    """One race's rows with the given QualiRatio values and matching grid ranks."""
    quali = np.asarray(quali, dtype=float)
    return pd.DataFrame(dict(
        RaceId='Target', RaceStartUtc=pd.Timestamp('2026-11-08 17:00', tz='UTC'),
        Driver=DRIVERS[:len(quali)], Team='T', GridRank=pd.Series(quali).rank().to_numpy(),
        QualiRatio=quali, PriorRaceLapRatio=1.01, PriorDnfRate=0.1,
        RaceLapRatio=np.nan, IsFastest=False, InRegression=False,
    ), index=[100 + i for i in range(len(quali))])


class ExportTests(unittest.TestCase):
    def test_exported_specs(self):
        self.assertEqual(set(fc.CHALLENGERS), {'catboost', 'clogit'})
        self.assertIs(fc.CHALLENGERS['catboost'], fc.CATBOOST)
        self.assertIs(fc.CHALLENGERS['clogit'], fc.CLOGIT)
        for key, spec in fc.CHALLENGERS.items():
            self.assertEqual(spec.name, key)
            self.assertTrue(callable(spec.fit))
            self.assertTrue(callable(spec.predict_ratio))
        self.assertIsNone(fc.CATBOOST.predict_proba)
        self.assertTrue(callable(fc.CLOGIT.predict_proba))

    def test_catboost_params_are_deterministic_and_write_no_files(self):
        p = fc.CATBOOST.params
        self.assertEqual(p['thread_count'], 1)
        self.assertFalse(p['allow_writing_files'])
        self.assertIn('random_seed', p)
        self.assertIn(p['depth'], (3, 4))

    def test_factories(self):
        spec = fc.make_clogit_spec(penalty=5.0)
        self.assertEqual(spec.penalty, 5.0)
        self.assertNotEqual(spec.name, fc.CLOGIT.name)
        self.assertEqual(fc.make_catboost_spec(depth=4, name='cb4').params['depth'], 4)
        with self.assertRaises(ValueError):
            fc.make_clogit_spec(penalty=-1)


class CatBoostTests(unittest.TestCase):
    def setUp(self):
        self.train = make_frame()
        self.spec = fc.make_catboost_spec(iterations=60)

    def test_prediction_index_and_direction(self):
        fitted = self.spec.fit(self.train, FEATURES)
        target = target_race([1.000, 1.010, 1.020])
        pred = self.spec.predict_ratio(fitted, target)
        self.assertListEqual(list(pred.index), list(target.index))
        self.assertTrue(np.isfinite(pred).all())
        self.assertLess(pred.iloc[0], pred.iloc[2])

    def test_deterministic(self):
        target = target_race([1.000, 1.005, 1.010, 1.020])
        a = self.spec.predict_ratio(self.spec.fit(self.train, FEATURES), target)
        b = self.spec.predict_ratio(self.spec.fit(self.train, FEATURES), target)
        pd.testing.assert_series_equal(a, b)

    def test_imputer_fitted_on_inregression_training_rows_only(self):
        train = self.train.copy()
        excluded = train.index[:3]
        train.loc[excluded, 'InRegression'] = False
        train.loc[excluded, 'QualiRatio'] = 50.0
        fitted = self.spec.fit(train, FEATURES)
        expected = train.loc[train['InRegression'], FEATURES].mean().to_numpy()
        np.testing.assert_allclose(fitted.imputer.statistics_, expected)

    def test_test_rows_do_not_change_fit_and_nan_gets_training_mean(self):
        fitted = self.spec.fit(self.train, FEATURES)
        stats = fitted.imputer.statistics_.copy()
        target = target_race([1.000, 1.010, 1.020])
        target.loc[target.index[0], 'QualiRatio'] = np.nan
        self.spec.predict_ratio(fitted, target.assign(PriorDnfRate=99.0))
        np.testing.assert_array_equal(fitted.imputer.statistics_, stats)
        filled = target.copy()
        filled.loc[filled.index[0], 'QualiRatio'] = self.train['QualiRatio'].mean()
        pd.testing.assert_series_equal(self.spec.predict_ratio(fitted, target),
                                       self.spec.predict_ratio(fitted, filled))

    def test_all_nan_feature_and_single_driver(self):
        train = self.train.assign(PriorRaceLapRatio=np.nan)
        fitted = self.spec.fit(train, FEATURES)
        pred = self.spec.predict_ratio(fitted, target_race([1.0]))
        self.assertEqual(len(pred), 1)
        self.assertTrue(np.isfinite(pred).all())

    def test_all_features_empty_predicts_training_mean(self):
        train = self.train.assign(**{f: np.nan for f in FEATURES})
        fitted = self.spec.fit(train, FEATURES)
        pred = self.spec.predict_ratio(fitted, target_race([1.0, 1.01]))
        np.testing.assert_allclose(pred, train['RaceLapRatio'].mean())

    def test_no_regression_rows_raises(self):
        with self.assertRaises(ValueError):
            self.spec.fit(self.train.assign(InRegression=False), FEATURES)


class CLogitTests(unittest.TestCase):
    def setUp(self):
        self.train = make_frame()

    def test_probabilities_sum_to_one(self):
        fitted = fc.CLOGIT.fit(self.train, FEATURES)
        for quali in ([1.0, 1.01, 1.02, 1.03], [1.0], [1.01, 1.01]):
            race = target_race(quali)
            p = fc.CLOGIT.predict_proba(fitted, race)
            self.assertListEqual(list(p.index), list(race.index))
            self.assertAlmostEqual(p.sum(), 1.0, places=12)
            self.assertTrue((p >= 0).all())
        self.assertEqual(fc.CLOGIT.predict_proba(fitted, target_race([1.0])).iloc[0], 1.0)
        self.assertIsNone(fc.CLOGIT.predict_ratio(fitted, target_race([1.0, 1.01])))

    def test_clearly_best_driver_gets_highest_probability(self):
        fitted = fc.CLOGIT.fit(self.train, FEATURES)
        p = fc.CLOGIT.predict_proba(fitted, target_race([1.000, 1.012, 1.015, 1.018, 1.020]))
        self.assertEqual(p.idxmax(), 100)
        self.assertGreater(p.iloc[0], 1 / 5)

    def test_deterministic(self):
        race = target_race([1.0, 1.005, 1.01])
        a = fc.CLOGIT.fit(self.train, FEATURES)
        b = fc.CLOGIT.fit(self.train, FEATURES)
        np.testing.assert_array_equal(a.beta, b.beta)
        pd.testing.assert_series_equal(fc.CLOGIT.predict_proba(a, race),
                                       fc.CLOGIT.predict_proba(b, race))

    def test_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(1)
        Z = rng.normal(size=(12, 3))
        groups = np.repeat([0, 1, 2], 4)
        winners = np.array([1, 4, 11])
        beta = rng.normal(size=3)
        _, grad = fc._clogit_loss_grad(beta, Z, groups, 3, winners, 0.7)
        eps = 1e-6
        numeric = [(fc._clogit_loss_grad(beta + eps * np.eye(3)[k], Z, groups, 3, winners, 0.7)[0]
                    - fc._clogit_loss_grad(beta - eps * np.eye(3)[k], Z, groups, 3, winners, 0.7)[0])
                   / (2 * eps) for k in range(3)]
        np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-7)

    def test_preprocessing_fitted_on_training_fold_only(self):
        fitted = fc.CLOGIT.fit(self.train, FEATURES)
        np.testing.assert_allclose(fitted.imputer.statistics_, self.train[FEATURES].mean().to_numpy())
        np.testing.assert_allclose(fitted.scaler.mean_, self.train[FEATURES].mean().to_numpy())
        stats = (fitted.imputer.statistics_.copy(), fitted.scaler.mean_.copy(), fitted.scaler.scale_.copy())
        race = target_race([1.0, 1.01, 1.02])
        race.loc[race.index[1], 'QualiRatio'] = np.nan
        fc.CLOGIT.predict_proba(fitted, race.assign(PriorDnfRate=99.0, GridRank=50.0))
        for before, after in zip(stats, (fitted.imputer.statistics_, fitted.scaler.mean_, fitted.scaler.scale_)):
            np.testing.assert_array_equal(before, after)
        filled = race.copy()
        filled.loc[filled.index[1], 'QualiRatio'] = self.train['QualiRatio'].mean()
        pd.testing.assert_series_equal(fc.CLOGIT.predict_proba(fitted, race),
                                       fc.CLOGIT.predict_proba(fitted, filled))

    def test_races_without_exactly_one_fastest_are_skipped(self):
        base = fc.CLOGIT.fit(self.train, FEATURES)
        none = make_frame(n_races=1, seed=5).assign(RaceId='No fastest', IsFastest=False, QualiRatio=9.0)
        two = make_frame(n_races=1, seed=6).assign(RaceId='Two fastest', QualiRatio=7.0)
        two.loc[two.index[:2], 'IsFastest'] = True
        unknown = make_frame(n_races=1, seed=7).assign(RaceId='Unknown', IsFastest=None, QualiRatio=8.0)
        single = make_frame(n_races=1, seed=8).iloc[[0]].assign(RaceId='Solo', IsFastest=True, QualiRatio=6.0)
        noisy = pd.concat([self.train, none, two, unknown, single], ignore_index=True)
        fitted = fc.CLOGIT.fit(noisy, FEATURES)
        self.assertEqual(fitted.n_races, base.n_races)
        np.testing.assert_allclose(fitted.beta, base.beta)
        np.testing.assert_allclose(fitted.imputer.statistics_, base.imputer.statistics_)
        with self.assertRaises(ValueError):
            fc.CLOGIT.fit(none, FEATURES)

    def test_all_nan_feature(self):
        train = self.train.assign(PriorRaceLapRatio=np.nan)
        fitted = fc.CLOGIT.fit(train, FEATURES)
        self.assertTrue(np.all(np.isfinite(fitted.beta)))
        p = fc.CLOGIT.predict_proba(fitted, target_race([1.0, 1.01, 1.02]))
        self.assertAlmostEqual(p.sum(), 1.0, places=12)

    def test_larger_penalty_shrinks_coefficients(self):
        weak = fc.make_clogit_spec(penalty=0.1).fit(self.train, FEATURES)
        strong = fc.make_clogit_spec(penalty=100.0).fit(self.train, FEATURES)
        self.assertLess(np.linalg.norm(strong.beta), np.linalg.norm(weak.beta))


if __name__ == '__main__':
    unittest.main()
