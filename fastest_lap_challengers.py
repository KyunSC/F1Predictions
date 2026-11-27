"""Challenger models for the fastest-lap prediction in predict_fastest_lap.py.

Each model is a "spec" (a SimpleNamespace) with the interface predict_fastest_lap.py expects:

    name: str
    fit(train_df, features) -> fitted        fits all preprocessing itself, on train_df only
    predict_ratio(fitted, df) -> Series|None predicted RaceLapRatio, index = df.index
    predict_proba                            None, or (fitted, race_df) -> P(fastest) for one
                                             race's rows, summing to 1, index = race_df.index

Two challengers:

- CATBOOST: a shallow CatBoost regressor on RaceLapRatio, fitted on the InRegression rows.
  It has no predict_proba; predict_fastest_lap.py turns its ratios into probabilities with
  its own Monte Carlo.
- CLOGIT: a conditional logit, i.e. a softmax over the drivers of each race, fitted on the
  race's fastest-lap driver. It gives P(fastest) directly and no ratio.

Leakage: the imputer (and, for the logit, the scaler) is fitted inside fit() on the training
frame only and reused unchanged by the predict functions, so a walk-forward fold never sees its
test rows. Missing values are imputed explicitly with the training mean rather than left to
CatBoost's own NaN handling, so both models treat missing data the same way. A feature that is
all NaN in the training fold is kept and filled with 0 (keep_empty_features=True).

Everything is deterministic: CatBoost uses a fixed seed and one thread, and the logit is a
convex problem solved by L-BFGS-B from zero.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy import optimize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

TARGET = 'RaceLapRatio'

CATBOOST_DEFAULTS = dict(
    iterations=300,
    depth=3,
    l2_leaf_reg=10.0,
    learning_rate=0.05,
    loss_function='RMSE',
    random_seed=42,
    thread_count=1,
    allow_writing_files=False,
    verbose=False,
)

CLOGIT_DEFAULT_PENALTY = 1.0


def _flag(series):
    """Boolean view of a flag column that may hold NaN or None (treated as False)."""
    return series.eq(True).to_numpy()


def _matrix(df, features):
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise KeyError(f'feature columns missing from frame: {missing}')
    return df[features].to_numpy(dtype=float)


def _check_features(features):
    features = list(features)
    if not features:
        raise ValueError('at least one feature is required')
    return features


def _fit_imputer(X):
    return SimpleImputer(strategy='mean', keep_empty_features=True).fit(X)


# --- CatBoost regressor --------------------------------------------------------------------

def _catboost_fit(train_df, features, params):
    features = _check_features(features)
    rows = train_df[_flag(train_df['InRegression'])]
    rows = rows[rows[TARGET].notna()]
    if rows.empty:
        raise ValueError('no InRegression rows with a RaceLapRatio to fit CatBoost on')
    imputer = _fit_imputer(_matrix(rows, features))
    X = imputer.transform(_matrix(rows, features))
    y = rows[TARGET].to_numpy(dtype=float)
    if np.all(np.ptp(X, axis=0) == 0):
        # CatBoost refuses to train when every feature is constant (e.g. all NaN in an early
        # fold); the best it could do is the training mean, so predict that.
        return SimpleNamespace(features=features, imputer=imputer, model=None, constant=float(y.mean()))
    model = CatBoostRegressor(**params)
    model.fit(X, y)
    return SimpleNamespace(features=features, imputer=imputer, model=model, constant=None)


def _catboost_predict_ratio(fitted, df):
    if df.empty:
        return pd.Series(dtype=float, index=df.index, name=TARGET)
    X = fitted.imputer.transform(_matrix(df, fitted.features))
    values = np.full(len(df), fitted.constant) if fitted.model is None else fitted.model.predict(X)
    return pd.Series(values, index=df.index, name=TARGET)


def make_catboost_spec(name='catboost', **params):
    """CatBoost regressor spec; keyword arguments override CATBOOST_DEFAULTS."""
    merged = {**CATBOOST_DEFAULTS, **params}
    return SimpleNamespace(
        name=name,
        params=merged,
        fit=lambda train_df, features: _catboost_fit(train_df, features, merged),
        predict_ratio=_catboost_predict_ratio,
        predict_proba=None,
    )


# --- Conditional logit ---------------------------------------------------------------------

def _clogit_training_rows(train_df):
    """Rows of races with exactly one IsFastest driver and at least two drivers.

    Races with no or several IsFastest rows have no usable label and are skipped. A
    single-driver race adds nothing to the likelihood, so it is skipped too.
    """
    fastest = pd.Series(_flag(train_df['IsFastest']), index=train_df.index)
    per_race = fastest.groupby(train_df['RaceId']).agg(['sum', 'size'])
    usable = per_race.index[(per_race['sum'] == 1) & (per_race['size'] >= 2)]
    return train_df[train_df['RaceId'].isin(usable)]


def _clogit_loss_grad(beta, Z, groups, n_groups, winners, penalty):
    """Negative log-likelihood plus 0.5 * penalty * |beta|^2, and its gradient."""
    u = Z @ beta
    group_max = np.full(n_groups, -np.inf)
    np.maximum.at(group_max, groups, u)
    e = np.exp(u - group_max[groups])
    denom = np.bincount(groups, weights=e, minlength=n_groups)
    p = e / denom[groups]
    log_lik = u[winners].sum() - (group_max + np.log(denom)).sum()
    loss = -log_lik + 0.5 * penalty * beta @ beta
    grad = -Z[winners].sum(axis=0) + p @ Z + penalty * beta
    return loss, grad


def _clogit_fit(train_df, features, penalty):
    features = _check_features(features)
    rows = _clogit_training_rows(train_df)
    if rows.empty:
        raise ValueError('no training race has exactly one IsFastest driver')
    X = _matrix(rows, features)
    imputer = _fit_imputer(X)
    scaler = StandardScaler().fit(imputer.transform(X))
    Z = scaler.transform(imputer.transform(X))
    groups, _ = pd.factorize(rows['RaceId'])
    winners = np.flatnonzero(_flag(rows['IsFastest']))
    result = optimize.minimize(
        _clogit_loss_grad, np.zeros(Z.shape[1]), jac=True, method='L-BFGS-B',
        args=(Z, groups, groups.max() + 1, winners, penalty),
    )
    if not np.all(np.isfinite(result.x)):
        raise RuntimeError(f'conditional logit failed to converge: {result.message}')
    return SimpleNamespace(features=features, imputer=imputer, scaler=scaler, beta=result.x,
                           n_races=int(groups.max() + 1), converged=bool(result.success))


def _clogit_predict_proba(fitted, race_df):
    """P(fastest lap) for the rows of one race; sums to 1."""
    if race_df.empty:
        return pd.Series(dtype=float, index=race_df.index, name='PFastest')
    Z = fitted.scaler.transform(fitted.imputer.transform(_matrix(race_df, fitted.features)))
    u = Z @ fitted.beta
    e = np.exp(u - u.max())
    return pd.Series(e / e.sum(), index=race_df.index, name='PFastest')


def _clogit_predict_ratio(fitted, df):
    """The logit models who is fastest, not lap times."""
    return None


def make_clogit_spec(penalty=CLOGIT_DEFAULT_PENALTY, name=None):
    """Conditional logit spec with an L2 penalty on the standardised coefficients."""
    penalty = float(penalty)
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError(f'penalty must be a finite non-negative number, got {penalty}')
    if name is None:
        name = 'clogit' if penalty == CLOGIT_DEFAULT_PENALTY else f'clogit_l2_{penalty:g}'
    return SimpleNamespace(
        name=name,
        penalty=penalty,
        fit=lambda train_df, features: _clogit_fit(train_df, features, penalty),
        predict_ratio=_clogit_predict_ratio,
        predict_proba=_clogit_predict_proba,
    )


CATBOOST = make_catboost_spec()
CLOGIT = make_clogit_spec()
CHALLENGERS = {'catboost': CATBOOST, 'clogit': CLOGIT}
