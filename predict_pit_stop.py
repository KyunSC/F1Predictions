"""Predict the DHL Fastest Pit Stop award for one Grand Prix from the earlier races of the season.

Output: each team's probability of the fastest stop, and the predicted winning time with an 80%
range, written to results/awards/pit_stop_prediction_<race date>.md (plus a .json copy of the
numbers, used by --score). It goes under results/awards/, not results/, because
score_predictions.py reads every results/*_prediction_*.md as a podium prediction.

Data: results/awards/dhl_pit_stops_<year>.json, written by collect_award_data.py. Nothing is
downloaded: the stops come from that file and the calendar from FastF1's cache (offline mode).

DHL lists only each race's top 10 stops, so a team missing from a race is censored: its best
stop was slower than that race's slowest listed stop. The main model, censored_normal, is a
Tobit model: best stop = team strength + race offset + noise, with unlisted teams counted as
"slower than the cut-off". A CatBoost classifier on leakage-safe team-history features is the
challenger. Both are scored walk-forward against win-share baselines; see README.

Leakage rules: training races start strictly before the target's race start, ordered by
RaceStartUtc. Rows for the target race, or any later race, are never used, even when the stops
file already has them on a rerun after the race. Features use only strictly earlier races.

Run: python predict_pit_stop.py [--year 2026] [--event "São Paulo Grand Prix"] [--now ISO]
     python predict_pit_stop.py --score   (after the race, once dhl_pit_winners_<year>.json has it)
"""
import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy import optimize, stats

import collect_award_data as ad

ROOT = ad.ROOT
OUT_DIR = ad.OUT_DIR
DEFAULT_EVENT = 'São Paulo Grand Prix'

MIN_TRAIN_RACES = 4           # same floor as the race notebook
HALF_LIFE = 8                 # races; fixed up front, never tuned on the folds
SENSITIVITY_HALF_LIVES = (4, 8, math.inf)
TEAM_PRIOR_SD = 0.3           # seconds; how far a team's strength may sit from the field mean
RIDGE = 1 / (2 * TEAM_PRIOR_SD ** 2)
SUM_ZERO = 100.0              # soft sum-to-zero penalty on the race offsets
# A best stop slower than this is a problem stop (Monza 2026 listed bests up to 6.9 s), which a
# normal tail cannot describe. censored_normal treats it as "slower than SLOW_STOP".
SLOW_STOP = 3.0
N_SIMS = 20000
SEED = 0
INTERVAL = (10, 90)           # percentiles of the 80% range
CENSORED_RANK = 11            # rank given to a team missing from a race's top 10
CATBOOST_PARAMS = dict(depth=3, iterations=300, l2_leaf_reg=10, learning_rate=0.05, random_seed=0,
                       allow_writing_files=False, verbose=False, thread_count=1)
FEATURES = ['Team', 'PriorWinShare', 'RecentWinShare', 'PriorListedShare', 'PriorBestRank', 'PriorBestGap',
            'RacesSinceWin']
MODELS = ['uniform', 'win_share', 'recent_win_share', 'censored_normal', 'catboost']
BASELINES = ['uniform', 'win_share', 'recent_win_share']
NEXT_RACE = '__next__'


# ---------------------------------------------------------------------------------------------
# Data


def target_race(year, event):
    """The target Grand Prix: EventName, Round, RaceStartUtc and its DHL EventId."""
    schedule = ad._schedule(year)
    hits = schedule[schedule['EventName'] == event]
    if len(hits) != 1:
        raise ValueError(f'{len(hits)} events called {event!r} in the {year} schedule')
    row = hits.iloc[0]
    start = ad._slot_start(row, ad.RACE_SESSION)
    if start is None:
        raise ValueError(f'{year} {event} has no race session in the schedule')
    event_id = ad.DHL_EVENT_IDS.get(year, {}).get(event)
    if event_id is None:
        raise ValueError(f'no DHL event id for {year} {event}; add it to DHL_EVENT_IDS')
    round_number = row.get('RoundNumber')
    return dict(EventName=event, Round=None if pd.isna(round_number) else int(round_number),
                RaceStartUtc=start, EventId=event_id)


def training_races(year, target_start, now):
    """Grands Prix finished by `now` (see ad.completed_races) that started before the target."""
    races = ad.completed_races(year, now)
    races = races[races['RaceStartUtc'] < target_start]
    races = races.sort_values('RaceStartUtc', kind='stable').reset_index(drop=True)
    if len(races) < MIN_TRAIN_RACES:
        raise ValueError(f'{len(races)} races before the target; at least {MIN_TRAIN_RACES} are needed')
    return races


def load_stops(year, races, target, path=None):
    """DHL stops for the training races only, from the collector's JSON.

    Returns (stops, races kept, races skipped because the file has no stops for them). Rows of
    any race not in `races` (the target, later races) are dropped before anything else, and the
    target's DHL event id is checked to be absent.
    """
    path = Path(path or OUT_DIR / f'dhl_pit_stops_{year}.json')
    data = json.loads(path.read_text())
    if data.get('year') != year:
        raise ValueError(f'{path.name} is for {data.get("year")}, not {year}')
    columns = ['EventName', 'RaceStartUtc', 'EventId', 'Driver', 'Team', 'Duration', 'Irregular']
    stops = pd.DataFrame(data['rows']).reindex(columns=columns)
    stops['RaceStartUtc'] = pd.to_datetime(stops['RaceStartUtc'], utc=True)
    starts = dict(zip(races['EventName'], races['RaceStartUtc']))
    stops = stops[stops['EventName'].isin(starts) & (stops['RaceStartUtc'] < target['RaceStartUtc'])].copy()

    wrong_start = stops[stops['RaceStartUtc'] != stops['EventName'].map(starts)]
    if len(wrong_start):
        raise ValueError(f"{wrong_start['EventName'].iloc[0]}: stops file and schedule disagree on the race start")
    ids = ad.DHL_EVENT_IDS[year]
    wrong_id = stops[stops['EventId'] != stops['EventName'].map(ids)]
    if len(wrong_id):
        raise ValueError(f"{wrong_id['EventName'].iloc[0]}: DHL event id {wrong_id['EventId'].iloc[0]} "
                         f"does not match DHL_EVENT_IDS")
    if (stops['EventId'] == target['EventId']).any():
        raise ValueError(f"stops of the target {target['EventName']} reached the training data")

    stops['Team'] = stops['Team'].map(lambda team: ad.DHL_TEAM_NAMES.get(team, team))
    unknown = sorted(set(stops['Team']) - ad.TEAMS[year])
    if unknown:
        raise ValueError(f'unknown teams in the stops file: {", ".join(unknown)}')
    stops['Duration'] = stops['Duration'].astype(float)
    stops['Irregular'] = stops['Irregular'].fillna(False).astype(bool)

    skipped = [name for name in races['EventName'] if name not in set(stops['EventName'])]
    kept = races[~races['EventName'].isin(skipped)].reset_index(drop=True)
    if len(kept) < MIN_TRAIN_RACES:
        raise ValueError(f'{len(kept)} races have DHL stops; at least {MIN_TRAIN_RACES} are needed')
    return stops.reset_index(drop=True), kept, skipped


def team_bests(stops, teams):
    """One row per (race, team): Best (fastest regular listed stop, or NaN), Cutoff (the race's
    slowest listed regular stop) and Censored (team not listed). Irregular stops are dropped."""
    regular = stops[~stops['Irregular'].astype(bool)].copy()
    regular['Team'] = regular['Team'].map(lambda team: ad.DHL_TEAM_NAMES.get(team, team))
    unknown = sorted(set(regular['Team']) - set(teams))
    if unknown:
        raise ValueError(f'unknown teams: {", ".join(unknown)}')
    races = (stops[['EventName', 'RaceStartUtc']].drop_duplicates('EventName')
             .sort_values('RaceStartUtc', kind='stable'))
    rows = []
    for _, race in races.iterrows():
        listed = regular[regular['EventName'] == race['EventName']]
        if listed.empty:
            raise ValueError(f"{race['EventName']}: DHL lists no regular stop")
        cutoff = float(listed['Duration'].max())
        best = listed.groupby('Team')['Duration'].min()
        for team in sorted(teams):
            value = float(best[team]) if team in best.index else np.nan
            rows.append(dict(EventName=race['EventName'], RaceStartUtc=race['RaceStartUtc'], Team=team,
                             Best=value, Cutoff=cutoff, Censored=bool(np.isnan(value))))
    return pd.DataFrame(rows, columns=['EventName', 'RaceStartUtc', 'Team', 'Best', 'Cutoff', 'Censored'])


def race_order(bests):
    return list(dict.fromkeys(bests.sort_values('RaceStartUtc', kind='stable')['EventName']))


def race_outcome(race_bests):
    """(winning teams, winning time) of one race. Teams tied on the fastest time all win."""
    listed = race_bests[~race_bests['Censored']]
    time = float(listed['Best'].min())
    return tuple(sorted(listed.loc[np.isclose(listed['Best'], time), 'Team'])), time


def recency_weights(n, half_life):
    """Weight of each of n races, oldest first; the latest race has weight 1."""
    if math.isinf(half_life):
        return np.ones(n)
    return 0.5 ** (np.arange(n)[::-1] / half_life)


def weighted_median(values, weights):
    """Median of values under weights. With equal weights it is the ordinary median, including
    the average of the two middle values for an even count."""
    order = np.argsort(values, kind='stable')
    v, cw = np.asarray(values, float)[order], np.cumsum(np.asarray(weights, float)[order])
    half = cw[-1] / 2
    i = int(np.searchsorted(cw, half - 1e-12 * cw[-1]))
    if i + 1 < len(v) and abs(cw[i] - half) <= 1e-12 * cw[-1]:  # the same tolerance as the search
        return (v[i] + v[i + 1]) / 2
    return v[i]


def recency_mean(s, half_life):
    """Recency-weighted mean of each expanding window of s (oldest first): the latest value has
    weight 1 and one half_life races back has weight 1/2, as in recency_weights."""
    if math.isinf(half_life):
        return s.expanding().mean()
    return s.ewm(halflife=half_life).mean()


def recency_median(s, half_life):
    """Recency-weighted median of each expanding window of s (oldest first), weights as in
    recency_mean. Missing values are skipped; a window with none is NaN."""
    v = s.to_numpy(float)
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        w = recency_weights(i + 1, half_life)
        ok = ~np.isnan(v[:i + 1])
        if ok.any():
            out[i] = weighted_median(v[:i + 1][ok], w[ok])
    return pd.Series(out, index=s.index)


# ---------------------------------------------------------------------------------------------
# Main model: censored normal (Tobit) with race offsets


@dataclass
class CensoredFit:
    teams: list
    mu: np.ndarray       # team strength, seconds
    sigma: float         # team-race noise
    tau: float           # spread of race offsets
    delta: np.ndarray    # fitted race offsets, oldest race first


def _negative_log_likelihood(theta, team, race, y, listed, w, n_teams, n_races):
    mu, delta, log_sigma = theta[:n_teams], theta[n_teams:n_teams + n_races], theta[-1]
    sigma = math.exp(log_sigma)
    z = (y - mu[team] - delta[race]) / sigma
    log_pdf, log_sf = stats.norm.logpdf(z), stats.norm.logsf(z)
    hazard = np.exp(log_pdf - log_sf)
    ll = np.where(listed, log_pdf - log_sigma, log_sf)
    d_mean = np.where(listed, z / sigma, hazard / sigma)          # d ll / d (mu + delta)
    d_log_sigma = np.where(listed, z ** 2 - 1, hazard * z)        # d ll / d log sigma
    spread = mu - mu.mean()
    total = delta.sum()
    value = -(w * ll).sum() + RIDGE * (spread ** 2).sum() + SUM_ZERO * total ** 2
    grad = np.concatenate([
        -np.bincount(team, w * d_mean, n_teams) + 2 * RIDGE * spread,
        -np.bincount(race, w * d_mean, n_races) + 2 * SUM_ZERO * total,
        [-(w * d_log_sigma).sum()],
    ])
    return value, grad


def _design(bests, half_life):
    races = race_order(bests)
    teams = sorted(bests['Team'].unique())
    race = bests['EventName'].map({name: i for i, name in enumerate(races)}).to_numpy()
    team = bests['Team'].map({name: i for i, name in enumerate(teams)}).to_numpy()
    best = bests['Best'].to_numpy(dtype=float)
    listed = ~bests['Censored'].to_numpy(dtype=bool) & (best <= SLOW_STOP)
    # Unlisted teams are slower than the cut-off, slow listed ones slower than SLOW_STOP; both are
    # censored at the lower of the two, which stays true for each.
    y = np.where(listed, best, np.minimum(bests['Cutoff'].to_numpy(dtype=float), SLOW_STOP))
    w = recency_weights(len(races), half_life)[race]
    return teams, races, team, race, y, listed, w


def fit_censored_normal(bests, half_life=HALF_LIFE):
    """Maximum likelihood fit of Best[t, r] = mu_t + delta_r + Normal(0, sigma), with unlisted
    teams censored at the race's cut-off, recency weights, and a ridge pull of each mu_t towards
    the mean of all teams."""
    teams, races, team, race, y, listed, w = _design(bests, half_life)
    seen = bests[~bests['Censored'] & (bests['Best'] <= SLOW_STOP)].groupby('Team')['Best'].mean()
    slow = float(np.minimum(bests['Cutoff'], SLOW_STOP).mean()) + 0.1
    mu0 = np.array([seen.get(t, slow) for t in teams])
    theta0 = np.concatenate([mu0, np.zeros(len(races)), [math.log(0.1)]])
    bounds = [(None, None)] * (len(teams) + len(races)) + [(math.log(0.01), math.log(2.0))]
    result = optimize.minimize(_negative_log_likelihood, theta0, jac=True, method='L-BFGS-B', bounds=bounds,
                               args=(team, race, y, listed, w, len(teams), len(races)),
                               options=dict(maxiter=5000))
    if not result.success:
        raise RuntimeError(f'censored-normal fit did not converge: {result.message}')
    theta = result.x
    delta = theta[len(teams):len(teams) + len(races)]
    tau = float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0
    return CensoredFit(teams=teams, mu=theta[:len(teams)], sigma=math.exp(theta[-1]), tau=tau, delta=delta)


def simulate(fit, n=N_SIMS, seed=SEED):
    """Simulate n races: one offset per race, one noise draw per team; the fastest team wins.

    Returns team probabilities and the median winning time with its 80% range (0.01 s)."""
    rng = np.random.default_rng(seed)
    delta = rng.normal(0.0, fit.tau, size=(n, 1))
    times = fit.mu[None, :] + delta + rng.normal(0.0, fit.sigma, size=(n, len(fit.teams)))
    winners = times.argmin(axis=1)
    fastest = times.min(axis=1)
    probs = pd.Series(np.bincount(winners, minlength=len(fit.teams)) / n, index=fit.teams)
    low, mid, high = np.percentile(fastest, [INTERVAL[0], 50, INTERVAL[1]])
    return dict(probs=probs, time=round(float(mid), 2), low=round(float(low), 2), high=round(float(high), 2))


def censored_normal(bests, half_life=HALF_LIFE, n_sims=N_SIMS):
    return simulate(fit_censored_normal(bests, half_life), n=n_sims)


# ---------------------------------------------------------------------------------------------
# Baselines


def uniform(bests, half_life=HALF_LIFE, **_):
    teams = sorted(bests['Team'].unique())
    return dict(probs=pd.Series(1 / len(teams), index=teams))


def _win_share(bests, half_life):
    teams = sorted(bests['Team'].unique())
    races = race_order(bests)
    w = recency_weights(len(races), half_life)
    wins = pd.Series(0.0, index=teams)
    for weight, name in zip(w, races):
        winners, _ = race_outcome(bests[bests['EventName'] == name])
        for team in winners:
            wins[team] += weight / len(winners)
    return dict(probs=(wins + 1) / (w.sum() + len(teams)))


def win_share(bests, half_life=HALF_LIFE, **_):
    """Season award wins with add-one smoothing."""
    return _win_share(bests, math.inf)


def recent_win_share(bests, half_life=HALF_LIFE, **_):
    """Award wins weighted by recency (same half-life), with add-one smoothing."""
    return _win_share(bests, half_life)


# ---------------------------------------------------------------------------------------------
# ML challenger: CatBoost on team-history features


def _with_next_race(bests):
    """bests plus one placeholder row per team for the race to predict, with no outcome."""
    last = bests['RaceStartUtc'].max()
    extra = pd.DataFrame(dict(EventName=NEXT_RACE, RaceStartUtc=last + pd.Timedelta(1, unit='D'),
                              Team=sorted(bests['Team'].unique()), Best=np.nan, Cutoff=np.nan, Censored=True))
    return pd.concat([bests, extra], ignore_index=True)


def catboost_features(bests, half_life=HALF_LIFE):
    """One row per (race, team) with outcome columns (Won, Listed, Rank, Gap) and features built
    only from strictly earlier races: every statistic is computed on the team's outcomes after a
    shift(1), as PriorPace is in the notebook. All but PriorWinShare are recency-weighted with
    half_life. Rows of a NEXT_RACE placeholder get NaN outcomes."""
    df = bests.sort_values(['RaceStartUtc', 'Team'], kind='stable').reset_index(drop=True)
    real = df['EventName'] != NEXT_RACE
    win_time = df[~df['Censored']].groupby('EventName')['Best'].min()
    race_win = df['EventName'].map(win_time)
    df['Won'] = np.where(real, (~df['Censored'] & np.isclose(df['Best'], race_win)).astype(float), np.nan)
    df['Listed'] = np.where(real, (~df['Censored']).astype(float), np.nan)
    rank = df[~df['Censored']].groupby('EventName')['Best'].rank(method='min')
    df['Rank'] = np.where(real, rank.reindex(df.index).fillna(CENSORED_RANK), np.nan)
    df['Gap'] = np.where(real, np.where(df['Censored'], df['Cutoff'], df['Best']) - race_win, np.nan)

    by_team = df.groupby('Team', sort=False)

    def prior(column, how):
        return by_team[column].transform(lambda s: how(s.shift(1)))

    # PriorWinShare is the season-wide win share; every other share and median is weighted by
    # recency with the models' half-life (equal weights when half_life is inf).
    df['PriorWinShare'] = prior('Won', lambda s: s.expanding().mean())
    df['RecentWinShare'] = prior('Won', lambda s: recency_mean(s, half_life))
    df['PriorListedShare'] = prior('Listed', lambda s: recency_mean(s, half_life))
    df['PriorBestRank'] = prior('Rank', lambda s: recency_median(s, half_life))
    df['PriorBestGap'] = prior('Gap', lambda s: recency_median(s, half_life))

    since = pd.Series(np.nan, index=df.index)
    for _, rows in by_team:
        count = 0
        for i, won in rows['Won'].items():
            since[i] = count   # prior races since the last win, or all prior races if none
            count = 0 if won == 1 else count + 1
    df['RacesSinceWin'] = since
    return df


def _catboost_model():
    return CatBoostClassifier(**CATBOOST_PARAMS, cat_features=['Team'])


def catboost(bests, half_life=HALF_LIFE, **_):
    """P(win) per team for the next race, normalised to sum to 1. The first race has no history
    and is left out of training."""
    features = catboost_features(_with_next_race(bests), half_life)
    train = features[features['EventName'].isin(race_order(bests)[1:])]
    if train['Won'].nunique() < 2:
        raise ValueError('CatBoost needs at least one winning and one losing row')
    target = features[features['EventName'] == NEXT_RACE]
    model = _catboost_model()
    model.fit(train[FEATURES], train['Won'].astype(int))
    p = model.predict_proba(target[FEATURES])[:, 1]
    return dict(probs=pd.Series(p / p.sum(), index=target['Team'].to_numpy()).sort_index())


MODEL_FUNCS = dict(uniform=uniform, win_share=win_share, recent_win_share=recent_win_share,
                   censored_normal=censored_normal, catboost=catboost)


# ---------------------------------------------------------------------------------------------
# Walk-forward validation


def score_probs(probs, winners):
    """Log loss (tied winners' probabilities summed), Brier score (tied winners share 1), top-1
    hit (expected, with predicted ties broken at random) and the winner's rank (average rank,
    best of tied winners)."""
    winners = list(winners)
    log_loss = -math.log(max(float(probs[winners].sum()), 1e-15))
    y = pd.Series(0.0, index=probs.index)
    y[winners] = 1 / len(winners)
    brier = float(((probs - y) ** 2).sum())
    top = probs.index[np.isclose(probs, probs.max())]
    top1 = len(set(top) & set(winners)) / len(top)
    rank = float(probs.rank(ascending=False, method='average')[winners].min())
    return dict(LogLoss=log_loss, Brier=brier, Top1=top1, WinnerRank=rank)


def walk_forward(bests, half_life=HALF_LIFE, models=MODELS, n_sims=N_SIMS):
    """For each race k after the first MIN_TRAIN_RACES, train on the races before it (by
    RaceStartUtc) and predict it. One row per (fold, model); censored_normal rows and the
    `median_history` rows carry the winning-time prediction."""
    races = race_order(bests)
    rows = []
    for k in range(MIN_TRAIN_RACES, len(races)):
        train = bests[bests['EventName'].isin(races[:k])]
        test = bests[bests['EventName'] == races[k]]
        winners, time = race_outcome(test)
        fold = dict(Fold=k + 1, EventName=races[k], TrainRaces=k, Winners='/'.join(winners), WinTime=time)
        for name in models:
            out = MODEL_FUNCS[name](train, half_life=half_life, n_sims=n_sims)
            row = dict(fold, Model=name, **score_probs(out['probs'], winners))
            if 'time' in out:
                row.update(PredTime=out['time'], Low=out['low'], High=out['high'])
            rows.append(row)
        history = [race_outcome(train[train['EventName'] == n])[1] for n in races[:k]]
        low, mid, high = np.percentile(history, [INTERVAL[0], 50, INTERVAL[1]])
        rows.append(dict(fold, Model='median_history', PredTime=round(float(mid), 2), Low=round(float(low), 2),
                         High=round(float(high), 2)))
    folds = pd.DataFrame(rows)
    if 'PredTime' in folds:
        folds['TimeError'] = (folds['PredTime'] - folds['WinTime']).abs()
        inside = (folds['WinTime'] >= folds['Low'] - 1e-9) & (folds['WinTime'] <= folds['High'] + 1e-9)
        folds['InRange'] = inside.astype(float).where(folds['PredTime'].notna())
    return folds


def summarize(folds):
    winner = folds[folds['Model'] != 'median_history']
    table = winner.groupby('Model', sort=False).agg(
        Folds=('Fold', 'size'), LogLoss=('LogLoss', 'mean'), Brier=('Brier', 'mean'), Top1=('Top1', 'mean'),
        WinnerRank=('WinnerRank', 'mean'))
    timed = folds[folds['PredTime'].notna()] if 'PredTime' in folds else folds.iloc[:0]
    times = timed.groupby('Model', sort=False).agg(TimeFolds=('Fold', 'size'), TimeMAE=('TimeError', 'mean'),
                                                   Coverage=('InRange', 'mean'))
    return table, times


def choose_headline(table):
    """Fixed before running: the lower mean log loss of censored_normal and catboost leads,
    if it also beats recent_win_share; otherwise the best baseline leads."""
    loss = table['LogLoss']
    model = 'censored_normal' if loss['censored_normal'] <= loss['catboost'] else 'catboost'
    other = 'catboost' if model == 'censored_normal' else 'censored_normal'
    if loss[model] < loss['recent_win_share']:
        return model, (f'{model} has the lower mean log loss of the two models ({loss[model]:.3f} vs '
                       f'{other} {loss[other]:.3f}) and beats recent_win_share ({loss["recent_win_share"]:.3f}).')
    baseline = loss[BASELINES].idxmin()
    return baseline, (f'Neither model beats recent_win_share on mean log loss (censored_normal '
                      f'{loss["censored_normal"]:.3f}, catboost {loss["catboost"]:.3f}, recent_win_share '
                      f'{loss["recent_win_share"]:.3f}), so the best baseline, {baseline} '
                      f'({loss[baseline]:.3f}), leads.')


def sensitivity(bests, half_lives=SENSITIVITY_HALF_LIVES, n_sims=N_SIMS, known=None):
    """Mean log loss of the recency-weighted models for each half-life. For information only."""
    models = ['recent_win_share', 'censored_normal', 'catboost']
    rows = []
    for half_life in half_lives:
        folds = known if known is not None and half_life == HALF_LIFE else walk_forward(
            bests, half_life, models, n_sims)
        means = folds[folds['Model'].isin(models)].groupby('Model')['LogLoss'].agg(['mean', 'size'])
        rows.append(dict(HalfLife=half_life, Folds=int(means['size'].max()),
                         **{m: float(means.loc[m, 'mean']) for m in models}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Prediction and output


def check_winners(stops, winners):
    """Compare the training races' fastest regular stops with the hand-kept winners. A team or
    time mismatch raises; a missing winner is returned as a note."""
    if winners is None:
        return ['no hand-kept winners file']
    problems = ad.check_pit_winners(stops, [w for w in winners if w['EventName'] in set(stops['EventName'])])
    notes = [p for p in problems if p.endswith('no hand-kept winner')]
    errors = [p for p in problems if p not in notes]
    if errors:
        raise ValueError('stops file and hand-kept winners disagree: ' + '; '.join(errors))
    return notes


def predict(year, event, now, stops_path=None, winners=None, n_sims=N_SIMS):
    target = target_race(year, event)
    if now >= target['RaceStartUtc']:
        raise ValueError(f"{event} started at {target['RaceStartUtc']:%Y-%m-%d %H:%M} UTC; a prediction "
                         'must be made before it (pass an earlier --now to reproduce one)')
    races = training_races(year, target['RaceStartUtc'], now)
    stops, races, skipped = load_stops(year, races, target, stops_path)
    notes = [f'{name}: no DHL stops in the file, skipped' for name in skipped]
    notes += check_winners(stops, winners)
    bests = team_bests(stops, ad.TEAMS[year])

    folds = walk_forward(bests, HALF_LIFE, MODELS, n_sims)
    table, times = summarize(folds)
    lead, reason = choose_headline(table)
    final = {name: MODEL_FUNCS[name](bests, half_life=HALF_LIFE, n_sims=n_sims) for name in MODELS}
    return dict(year=year, target=target, now=now, races=races, stops=stops, bests=bests, notes=notes,
                folds=folds, table=table, times=times, lead=lead, reason=reason, final=final,
                sensitivity=sensitivity(bests, n_sims=n_sims, known=folds))


def _utc(ts):
    return f'{ts:%Y-%m-%d %H:%M} UTC'


def _pct(p):
    return f'{100 * p:.1f}%'


def _half_life(value):
    return '∞ (no decay)' if math.isinf(value) else f'{value:g}'


def render(result):
    target, final, lead = result['target'], result['final'], result['lead']
    timing = final['censored_normal']
    shown = list(dict.fromkeys([lead, 'censored_normal', 'catboost', 'recent_win_share']))
    order = final[lead]['probs'].sort_values(ascending=False, kind='stable').index
    round_text = f" (round {target['Round']})" if target['Round'] else ''
    lines = [
        f"# DHL Fastest Pit Stop prediction: {result['year']} {target['EventName']}",
        '',
        f"Target: {target['EventName']}{round_text}, race start {_utc(target['RaceStartUtc'])}.",
        f"Made at {_utc(result['now'])} from DHL's top-10 stops of the {len(result['races'])} earlier "
        f"Grands Prix of {result['year']}. The target race's stops are never used."
        + (f" Written at {_utc(result['clock'])}." if result.get('clock') is not None else ''),
        '',
        '## Prediction',
        '',
        f'Team odds of the fastest stop. **{lead}** leads (see "Model choice"); the other columns '
        'are shown because picking the leader on the same folds that score it flatters it a little.',
        '',
        '| Team | ' + ' | '.join(f'**{m}**' if m == lead else m for m in shown) + ' |',
        '|---|' + '---:|' * len(shown),
    ]
    for team in order:
        lines.append(f'| {team} | ' + ' | '.join(_pct(final[m]['probs'][team]) for m in shown) + ' |')
    lines += [
        '',
        f"Predicted winning time: **{timing['time']:.2f} s** (80% range {timing['low']:.2f}–"
        f"{timing['high']:.2f} s), from censored_normal.",
        '',
        '## Training races',
        '',
    ]
    for i, race in result['races'].iterrows():
        winners, time = race_outcome(result['bests'][result['bests']['EventName'] == race['EventName']])
        lines.append(f"{i + 1}. {race['EventName']} ({_utc(race['RaceStartUtc'])}): "
                     f"{' / '.join(winners)} {time:.2f} s")
    table, times = result['table'], result['times']
    lines += [
        '',
        '## Walk-forward validation',
        '',
        f'Each fold trains on the races before it (by race start) and predicts the next one: races '
        f'{MIN_TRAIN_RACES + 1}–{len(result["races"])}, {int(table["Folds"].max())} folds. With so few folds '
        'every number is noisy. Lower is better for log loss, Brier and winner rank.',
        '',
        '| Model | Folds | Log loss | Brier | Top-1 | Winner rank |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for model, row in table.iterrows():
        name = f'**{model}**' if model == lead else model
        lines.append(f"| {name} | {int(row['Folds'])} | {row['LogLoss']:.3f} | {row['Brier']:.3f} | "
                     f"{_pct(row['Top1'])} | {row['WinnerRank']:.2f} |")
    lines += [
        '',
        '| Winning time | Folds | MAE | In 80% range |',
        '|---|---:|---:|---:|',
    ]
    labels = dict(censored_normal='censored_normal', median_history='median of earlier winning times')
    for model, row in times.iterrows():
        lines.append(f"| {labels.get(model, model)} | {int(row['TimeFolds'])} | {row['TimeMAE']:.3f} s | "
                     f"{_pct(row['Coverage'])} |")
    sens = result['sensitivity']
    lines += [
        '',
        '## Model choice',
        '',
        'Rule fixed before running: the lower mean log loss of censored_normal and catboost leads, '
        'if it also beats recent_win_share; otherwise the best baseline leads.',
        '',
        result['reason'],
        '',
        '## Half-life sensitivity',
        '',
        f'Mean log loss by recency half-life (races). For information only: the prediction always uses '
        f'{HALF_LIFE}, fixed up front.',
        '',
        '| Half-life | Folds | recent_win_share | censored_normal | catboost |',
        '|---|---:|---:|---:|---:|',
    ]
    for _, row in sens.iterrows():
        lines.append(f"| {_half_life(row['HalfLife'])} | {int(row['Folds'])} | {row['recent_win_share']:.3f} | "
                     f"{row['censored_normal']:.3f} | {row['catboost']:.3f} |")
    lines += [
        '',
        '## Limits',
        '',
        '- DHL lists only the top 10 stops of each race, so a missing team is only known to be slower '
        'than the cut-off; censored_normal treats it that way.',
        '- The model assumes a typical race. It cannot know the number of stops, rain, safety-car '
        'timing or double stacks.',
        f"- The model has no circuit history for the {target['EventName']}: the race offset is drawn from "
        'the spread of earlier races.',
        '- The normal noise is symmetric, but stop times have a hard floor and a long slow tail, so the '
        'low end of the time range is likely too low. Check the "In 80% range" column above before '
        'trusting the range.',
        f'- Best stops slower than {SLOW_STOP:.1f} s count only as "slower than {SLOW_STOP:.1f} s" in '
        'censored_normal (Monza listed bests up to 6.9 s).',
    ]
    lines += [f'- {note}' for note in result['notes']]
    return '\n'.join(lines) + '\n'


def numbers(result):
    target, final = result['target'], result['final']
    timing = final['censored_normal']
    return dict(
        year=result['year'], event=target['EventName'], event_id=target['EventId'],
        race_start_utc=target['RaceStartUtc'].strftime('%Y-%m-%dT%H:%M:%SZ'),
        made_at_utc=result['now'].strftime('%Y-%m-%dT%H:%M:%SZ'),
        # The real clock of the run, whatever --now said: a record written after the start is not pre-race.
        written_at_utc=result['clock'].strftime('%Y-%m-%dT%H:%M:%SZ') if result.get('clock') is not None else None,
        training_races=list(result['races']['EventName']), lead_model=result['lead'],
        probabilities={m: {t: round(float(p), 4) for t, p in final[m]['probs'].items()} for m in MODELS},
        winning_time=dict(median=timing['time'], low=timing['low'], high=timing['high']))


def output_paths(target, out_dir=OUT_DIR):
    stem = f"pit_stop_prediction_{target['RaceStartUtc']:%Y-%m-%d}"
    return Path(out_dir) / f'{stem}.md', Path(out_dir) / f'{stem}.json'


def check_overwrite(target, out_dir=OUT_DIR, clock=None):
    """A saved prediction is the pre-race record: once the real clock has reached the race start it
    is not replaced, whatever --now says (a rerun after the race would use what was learned since)."""
    clock = clock if clock is not None else pd.Timestamp(datetime.now(timezone.utc))
    saved = [p for p in output_paths(target, out_dir) if p.exists()]
    if saved and clock >= target['RaceStartUtc']:
        raise ValueError(f"{target['EventName']} started at {target['RaceStartUtc']:%Y-%m-%d %H:%M} UTC: "
                         f'{saved[0]} is its pre-race record and is not replaced; pass --out-dir to write elsewhere')


def write_outputs(result, out_dir=OUT_DIR, clock=None):
    """Write the .md and .json, stamped with the real clock at the write (`clock` in tests)."""
    clock = clock if clock is not None else pd.Timestamp(datetime.now(timezone.utc))
    check_overwrite(result['target'], out_dir, clock)
    result = dict(result, clock=clock)
    md, js = output_paths(result['target'], out_dir)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(render(result))
    js.write_text(json.dumps(numbers(result), ensure_ascii=False, indent=1) + '\n')
    return md, js


def score(year, event, out_dir=OUT_DIR, winners=None):
    """Score a written prediction against the hand-kept winner. Run by hand after the race."""
    target = target_race(year, event)
    _, js = output_paths(target, out_dir)
    saved = json.loads(js.read_text())
    winners = winners if winners is not None else ad.load_winners(year)
    actual = [w for w in winners or [] if w['EventName'] == event]
    if not actual:
        raise ValueError(f'no hand-kept winner for {event} yet; add it to dhl_pit_winners_{year}.json')
    teams = tuple(w['Team'] for w in actual)
    time = float(actual[0]['TimeSeconds'])
    for model, probs in saved['probabilities'].items():
        unknown = [t for t in teams if t not in probs]
        if unknown:
            raise ValueError(f"{event}: hand-kept winner {', '.join(unknown)} is not a team in the saved "
                             f'{model} probabilities ({", ".join(sorted(probs))}); check the team name')
    rows = {m: score_probs(pd.Series(p), teams) for m, p in saved['probabilities'].items()}
    span = saved['winning_time']
    written = saved.get('written_at_utc')
    before = None if written is None else pd.Timestamp(written) < pd.Timestamp(saved['race_start_utc'])
    return dict(winners=teams, time=time, lead=saved['lead_model'], models=rows, predicted=span,
                written_at=written, written_before_start=before,
                time_error=abs(span['median'] - time), in_range=span['low'] - 1e-9 <= time <= span['high'] + 1e-9)


def print_summary(result, paths):
    final, lead = result['final'], result['lead']
    print(f"Target: {result['target']['EventName']} ({_utc(result['target']['RaceStartUtc'])}), "
          f"{len(result['races'])} training races, {len(result['stops'])} stops")
    print(f"Lead model: {lead}. {result['reason']}")
    for team, p in final[lead]['probs'].sort_values(ascending=False, kind='stable').items():
        print(f'  {team:<16} {_pct(p):>6}')
    timing = final['censored_normal']
    print(f"Winning time: {timing['time']:.2f} s (80% range {timing['low']:.2f}-{timing['high']:.2f} s)")
    for note in result['notes']:
        print(f'  note: {note}')
    for path in paths:
        print(f'Wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--year', type=int, default=2026)
    parser.add_argument('--event', default=DEFAULT_EVENT)
    parser.add_argument('--now', help='ISO time to treat as now (UTC if no zone); default: the clock')
    parser.add_argument('--score', action='store_true', help='score the written prediction after the race')
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR, help=f'default: {OUT_DIR}')
    args = parser.parse_args(argv)
    if args.year not in ad.DHL_EVENT_IDS:
        parser.error(f'no DHL configuration for {args.year}')
    fastf1.Cache.enable_cache(str(ad.CACHE_DIR))
    fastf1.Cache.offline_mode(True)
    fastf1.set_log_level('WARNING')
    if args.score:
        out = score(args.year, args.event, args.out_dir)
        print(f"Winner: {' / '.join(out['winners'])} {out['time']:.2f} s")
        if out['written_before_start'] is None:
            print('  note: this prediction has no recorded write time, so it cannot be shown to be pre-race')
        elif not out['written_before_start']:
            print(f"  WARNING: written at {out['written_at']}, after the race start: not a pre-race record")
        span = out['predicted']
        print(f"Predicted {span['median']:.2f} s ({span['low']:.2f}-{span['high']:.2f}): error "
              f"{out['time_error']:.2f} s, {'inside' if out['in_range'] else 'outside'} the 80% range")
        for model, row in out['models'].items():
            mark = ' (lead)' if model == out['lead'] else ''
            print(f"  {model:<17} log loss {row['LogLoss']:.3f}, Brier {row['Brier']:.3f}, "
                  f"winner rank {row['WinnerRank']:.1f}{mark}")
        return
    if args.now:
        now = pd.Timestamp(args.now)
        now = now.tz_localize('UTC') if now.tzinfo is None else now.tz_convert('UTC')
    else:
        now = pd.Timestamp(datetime.now(timezone.utc))
    check_overwrite(target_race(args.year, args.event), args.out_dir)
    result = predict(args.year, args.event, now, winners=ad.load_winners(args.year))
    print_summary(result, write_outputs(result, args.out_dir))


if __name__ == '__main__':
    main()
