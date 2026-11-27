# F1 Race Predictions

Predict relative race pace using qualifying performance and earlier races and sprints
from the same season. The notebook defaults to the **2026 São Paulo Grand Prix at
Interlagos (November 8)**; set `TARGET_KIND = "sprint"` to predict a sprint instead. Its main
output is a pace ranking. A CatBoost finishing-order
ranker is also validated, and its order is shown only if it beats simple baselines.
A podium section compares 24 orderings and probability models (rankers, ratings,
classifiers, two race simulations and ensembles), a retirement section compares two
retirement models, and a pace section compares 16 pace models, all on the same
walk-forward folds.

## Run

```bash
python3.12 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/jupyter notebook f1_race_prediction.ipynb
```

Run the notebook from top to bottom. Session data is downloaded from OpenF1 and cached
under `cache/openf1/`, at most one request a second, so the first run takes a while.
The calendar comes from FastF1's schedule (see [Data source](#data-source)).

`python score_predictions.py` scores the saved predictions in `results/` against the
actual classifications in `results/actual/` and writes `results/scorecard.md`. A
missing result is fetched through FastF1 and saved; `--refresh` refetches all of them.

The configuration defaults to:

```python
TARGET_RACE = (2026, "São Paulo Grand Prix")
TARGET_KIND = "race"   # or "sprint"
SESSION_CODES = {"race": ("Q", "R"), "sprint": ("SQ", "S")}
DATA_SOURCE = "openf1"  # or "fastf1"
```

The notebook resolves the exact event name from FastF1's schedule, then loads
sessions by round number. `EXPECTED_VENUES` pins known targets to a location and the
UTC date of the scored session: the São Paulo GP must be at São Paulo (Interlagos) on
November 8, the United States GP at Austin on October 25, the Singapore Sprint at Marina
Bay on October 10, and the relocated Bahrain GP at Sepang/Kuala Lumpur on October 4 (an
outdated Sakhir entry is rejected).

Training sessions are selected automatically: every 2026 Grand Prix **and** sprint
whose scored session starts strictly before the target, ordered by UTC start. For the
São Paulo GP (17:00 UTC) that is all 19 earlier Grands Prix (rounds 1–19, through
the November 1 race at Mexico City) and the 6 sprints (China, Miami, Canada,
British, Dutch, Singapore): 25 sessions. Sprint and GP rows can be pooled because every quantity is a ratio
within its own session. Each sprint is its own group (`RaceId` ends in `Sprint`), and a
weekend's sprint precedes its Grand Prix in the form features. No sprint flag is added
to the features. Missing sessions are reported and skipped; at least four usable
sessions are required.

For the target, only its qualifying is loaded (`Q` for a Grand Prix, `SQ` for a sprint).
The scored session, and for a sprint the weekend's later qualifying and Grand Prix, are
never loaded, including when the notebook is rerun afterwards. Target qualifying must contain usable times.
With `DATA_SOURCE = "openf1"` every load goes through one check, `openf1_session`, which
refuses a session unless its scheduled start is strictly before the target's scored
session. It refuses before anything is downloaded, whatever the caller asked for.
With `DATA_SOURCE = "fastf1"`, if qualifying results contain no times, the notebook
retries with official timing laps and race-control messages so FastF1 can reconstruct
the classification. That fallback matters for sprint qualifying, which the
Ergast-compatible results service does not provide.

## Model

Ridge regression (`alpha=10`) uses five pre-race features:

| Feature | Meaning |
|---|---|
| `QualiRatio` | Best lap across Q1/Q2/Q3 (SQ1/SQ2/SQ3 for a sprint) divided by the fastest qualifying lap |
| `QualifyingPosition` | Qualifying classification, before grid penalties |
| `PriorPace` | Driver's average pace ratio from strictly earlier races and sprints |
| `VenuePace` | Driver's mean pace ratio at this circuit in 2023–2025 Grands Prix and sprints |
| `VenueQualiRatio` | Driver's mean qualifying ratio at this circuit in 2023–2025 qualifying |

The target, `PaceRatio`, is a driver's median representative race lap divided by
the median of the drivers' race paces. Lower is faster. In/out laps and laps slower
than 107% of the driver's own median are removed. This is a simple outlier filter,
not a complete safety-car or weather classification.

Races are ordered by scheduled UTC race start before computing shifted expanding
means. Imputation and standardization are fitted only on each training fold.
Entrants without qualifying times or historical form remain in the prediction,
with missing inputs filled from training means and explicit flags in the output.
An entirely missing training feature is retained and filled with zero.

### Finishing-order ranker

`CatBoostRanker` with the `YetiRank` objective learns the official classification
directly, with retirements included. Each example is one driver in one race, and races
are the ranking groups. The label is higher for a better finish. Trees are shallow and
strongly regularised (`depth=3`, `l2_leaf_reg=10`, 300 iterations) because the pool is
small.

| Feature | Meaning |
|---|---|
| `QualiRatio`, `QualifyingPosition` | As above |
| `GridPosition` | Actual starting grid (pit-lane start = back of the field) |
| `PriorPace` | As above |
| `PriorFinish` | Mean classification over the driver's last three earlier races |
| `PriorNotClassifiedRate` | Share of earlier races not classified (retired or did not start) |
| `VenuePace`, `VenueQualiRatio` | As above |

For the target, the scored session is never loaded, so `GridPosition` defaults to
the qualifying position (sprint qualifying for a sprint). Set `TARGET_GRID` (e.g. `{"VER": 20}`) once grid penalties are known.

### Podium comparison

Twenty-four models are compared on podium prediction. Each gives one score per driver, and its
predicted podium is the top three by that score; probabilistic models are ranked by
P(podium). Settings were fixed in the configuration cell before any held-out result was
inspected and were not tuned on the held-out races.

| Model | Description |
|---|---|
| Grid order, qualifying order, prior finish | Orderings that need no model (`PriorFinish` = mean of the last three finishes) |
| Ridge pace | The pace model above, ranked within the race |
| CatBoost | The `YetiRank` finishing-order ranker above |
| Logistic | L2 logistic regression (`C=1`) for P(top 3) on the finishing-order features; imputation and scaling are fitted inside each fold |
| Shallow tree | `HistGradientBoostingClassifier` (`max_depth=3`, 100 iterations, `min_samples_leaf=20`) for P(top 3) |
| Simulation | 10,000 simulated runs per race. Ridge pace plus noise resampled from the fold's training residuals. Each driver retires with chance `(rate * n + 5 * field) / (n + 5)`, from their `PriorNotClassifiedRate` over `n` earlier races and the field's rate. Retirements are classified behind all finishers. Gives P(win), P(podium) and expected position |
| Grid-slot rate | Historical P(podium \| grid slot) from earlier races, Gaussian-kernel smoothed (bandwidth 1.5 slots, 2 pseudo-observations at the pooled rate) |
| PairLogit | The CatBoost ranker with CatBoost's pairwise `PairLogit` objective, the objective behind XGBoost's `rank:pairwise` |
| Plackett-Luce | Linear model of the whole classification as successive choices (winner from the field, second from the rest, ...), L2 penalty 1. Retirements are never chosen but stay in every choice set. P(win) is exact; P(podium) is sampled from 10,000 orders |
| Bradley-Terry | Logistic regression (`C=1`, no intercept) on feature differences, one comparison per pair of drivers in a race (pairs of two retirements excluded) |
| Elo, Glicko-2, TrueSkill | Driver ratings updated race by race from earlier classifications only, each race a game against every other starter: multiplayer Elo (`K=32` shared across opponents), Glicko-2 (one rating period per race, `tau=0.5`) and TrueSkill (the `trueskill` package, no draws). No qualifying input |
| Ordinal logit | Cumulative-logit model of finishing position (statsmodels `OrderedModel`; positions past 20 pooled), giving P(win) and P(top 3) |
| Random forest | 300 trees, leaves of at least 5 rows, for P(top 3) |
| CatBoost classifier | Depth-3 CatBoost (300 iterations, `l2_leaf_reg=10`) for P(top 3) |
| MLP | One hidden layer of 16 units, `alpha=1`, for P(top 3) |
| Logistic + isotonic, Shallow tree + isotonic | The logistic and tree models recalibrated by isotonic regression on out-of-fold predictions from four race-grouped folds inside the training pool |
| Lap simulation | 2,000 lap-by-lap races (below) |
| Rank average | Mean rank over the 22 non-ensemble methods |
| Probability average | Mean P(podium) over the 12 other probabilistic models |

P(win) is reported for the two simulations, the grid-slot rate, Plackett-Luce and the ordinal
model. The other classifiers are trained on the top-3 label, and a win classifier would have
about one positive per race to learn from.

**Lap simulation.** Each run starts from the Ridge pace plus a residual resampled from the
fold's training residuals, as in the simulation above, and steps through the race lap by lap
in pace-ratio units (the field's median lap = 1). Each lap adds noise (0.004), tyre wear
(`DegPerLap` times tyre age) and, on a stop lap, the pit loss with fresh tyres. Stops fall
within 15% of race distance of an even split. Cars start 0.003 apart per grid slot. A car that
catches the one ahead passes only if it would be 0.005 clear; otherwise it is held 0.004
behind. A safety car starts on any lap with chance `SCPerLap` and bunches the field 0.01 apart
for 4 laps. Lap count, pit loss, stops per driver, wear and safety-car rate are medians over
earlier sessions of the same kind (sprint or Grand Prix), measured from those sessions' laps:
pit loss is the in-lap plus out-lap against twice the driver's green-flag median, wear is the
within-stint slope of lap time on tyre age (fuel burn included, so it can be negative), and
safety-car rate counts SC and VSC deployments per lap. Retirements come from the hazard model
and are classified last, by laps completed. These inputs are measured only for training
sessions; the target session is never loaded.

**Retirement models.** The simulation's shrunk rate counts a retirement per race. The hazard
model counts distance: a classified driver covers the session, a retirement the share of laps
it completed, and a sprint counts for a third of a Grand Prix. Each team's retirement rate per
Grand Prix distance is pulled toward the field's, and each driver's toward their team's, with
five Grand Prix distances of pseudo-exposure at each step; the rate is then scaled to the
session's distance. Both are scored on P(not classified) with the Brier score and log loss.

### Pace model comparison

Sixteen pace models are scored on the same folds and rows as the Ridge validation, which the
`Ridge` row reproduces exactly (the notebook checks this):

| Model | Description |
|---|---|
| Ridge | The pace model (`alpha=10`) |
| Lasso, ElasticNet | L1 and mixed penalties; strength (and ElasticNet's mix of 0.1, 0.5 or 0.9) chosen by four race-grouped folds inside the training pool |
| Bayesian ridge | Penalty and noise estimated from the data; gives an 80% predictive interval |
| Quantile | Linear median regression; the 10th and 90th percentile fits give the interval |
| Mixed effects | The same features plus random intercepts per driver and per team. Variances by REML (statsmodels `MixedLM`), then the fixed effects and shrunken driver and team effects from Henderson's mixed-model equations; unseen drivers and teams get zero |
| Ridge + EWM form | `PriorPace` replaced by an exponentially weighted mean of earlier pace ratios (half-life three sessions) |
| Ridge + Kalman form | `PriorPace` replaced by a one-step-ahead Kalman forecast: a local-level model with drift 0.002 per session, observation noise 0.006 and a prior of 1.000 ± 0.01 |
| Kalman form only | That forecast alone, with no qualifying input |
| Random forest | 300 trees, leaves of at least 5 rows |
| Gradient boosting | `HistGradientBoostingRegressor` with the shallow-tree settings |
| CatBoost | Depth-3 CatBoost regressor (300 iterations, `l2_leaf_reg=10`) |
| Gaussian process | RBF kernel with one length scale per feature plus a white-noise term, fitted by marginal likelihood; gives an 80% interval |
| MLP | One hidden layer of 16 units, `alpha=1`, standardised target |
| Mean of models | The mean of the fourteen models above |
| Stacked | Non-negative weights on Ridge, mixed effects, random forest, gradient boosting and the Gaussian process, fitted on out-of-fold predictions from four race-grouped folds inside the training pool |

Not included: sequence networks (LSTM, transformers) and a full Bayesian hierarchical model
(PyMC or Stan). With about 20 sessions per driver and a few hundred rows, a sequence network
has far more parameters than data, and the mixed-effects model already gives the partial
pooling a Bayesian hierarchy would. XGBoost and LightGBM need the OpenMP runtime on macOS
(`brew install libomp`), which this environment does not have; their tree boosting is covered
by the CatBoost and histogram-boosting models, and XGBoost's pairwise objective by `PairLogit`.
LambdaMART is missing. CatBoost's `LambdaMart` objective was in the first run and put none of
the 51 podium places then held out in its top three. Checked on training data only, it did not fit its own
training races (training NDCG at the level of the reversed order), and the direction of the
order it learned flipped with CatBoost's leaf-estimation method. That is a fitting failure in
catboost 1.2.10, so it was removed rather than re-tuned on held-out results. LightGBM's
`lambdarank` would be the replacement once `libomp` is installed.

Training rows and targets stay within 2026, so the model does not assume that an
earlier season's competitive order carries across the regulation change. Earlier seasons
enter only through the two venue-history features. For every 2026 session, not just the
target, the notebook loads that circuit's 2023–2025 qualifying, Grands Prix and sprints
(`VENUE_HISTORY_SEASONS`). It then averages each driver's qualifying ratio and pace ratio
there. Circuits are matched by FastF1 location (with aliases for renamed locations such as
Miami Gardens/Miami), so the 2026 Barcelona race matches earlier Spanish Grands Prix and
Madrid and Sepang have no history. Because every training session gets the same features,
the walk-forward learns and scores how much circuit history is worth. Drivers without
history at a circuit get the fold's training mean. These numbers mostly reflect the car a
driver had in those seasons, so they are a weak signal about the driver at that circuit.
The first run downloads about 120 earlier-season sessions.

## Validation

Walk-forward validation trains on at least four earlier usable races and scores
the next race. With exactly four usable races, prediction is available but there
is no validation fold; the notebook reports this explicitly.

Reported metrics include:

- Pace-ratio MAE for the model and a constant field-median baseline of 1.000.
- Qualifying-ratio baseline MAE and model MAE on the same rows with qualifying times.
- Per-race and mean Spearman correlations for model pace and qualifying order.

Previous README metrics were removed because the earlier implementation ordered
races alphabetically, invalidating its chronological validation claims. Use the
corrected notebook's executed results to assess performance; improvement over the
baselines is not assumed.

The verified run (November 15, 2026, São Paulo Grand Prix target, OpenF1 data, venue history
included) loaded all 25 earlier scored sessions (19 Grands Prix, 6 sprints) and 121
earlier-season venue-history sessions; none was skipped. It evaluated 21 held-out sessions,
16 Grands Prix and 5 sprints (454 driver-sessions with race pace):

| Metric | Model | Baseline |
|---|---:|---:|
| Pace MAE, all rows | 0.009156 | 0.015058 (field median) |
| Pace MAE, rows with qualifying times | 0.009116 | 0.023582 (qualifying ratio) |
| Mean per-session Spearman | 0.882491 | 0.883876 (qualifying order) |

The same scores on the 5 held-out sprints only (Miami, Canada, British, Dutch, Singapore; 106
rows):

| Metric | Model | Baseline |
|---|---:|---:|
| Pace MAE, all rows | 0.014754 | 0.021013 (field median) |
| Pace MAE, rows with qualifying times | 0.014905 | 0.031625 (qualifying ratio) |
| Mean per-sprint Spearman | 0.834367 | 0.848072 (sprint qualifying order) |

Five sprints is a very small sample. On them the model is calibrated better than the
baselines but orders drivers no better than sprint qualifying does.

These errors are higher than in the October 10 run (pace MAE 0.006858 over 17 sessions), and
one session accounts for much of the rise. The Singapore sprint ran behind the safety car
from lap 2 to lap 6 on a wet track. Five drivers who retired early have pace ratios of 1.11
to 1.49 there, each the median of a few slow laps, and no model predicts those. That sprint's
Spearman is 0.507 for the model and 0.547 for sprint qualifying order. The pace definition
was not changed for it; the same values are training labels for later sessions and enter
those drivers' `PriorPace`.

**Venue history did not help.** The notebook refits the pace model on the same folds without
`VenuePace` and `VenueQualiRatio`:

| Folds | Features | Pace MAE | Mean Spearman |
|---|---|---:|---:|
| All 21 | With venue history | 0.009156 | 0.882491 |
| All 21 | Without venue history | **0.009017** | **0.885362** |
| 5 sprints | With venue history | 0.014754 | 0.834367 |
| 5 sprints | Without venue history | **0.014655** | **0.839110** |

The differences are small and untested, but they all point the same way: 2023–2025 results at
a circuit add nothing measurable beyond 2026 qualifying and form. The features remain in the
configuration on request; `VENUE_FEATURES = []` removes them.

The finishing-order ranker uses the same walk-forward folds. It is compared with grid order
and with the Ridge pace prediction ranked within each session, using position MAE, per-session
Spearman correlation and top-three overlap (share of the actual podium predicted in the
top three). It is adopted only if it beats both baselines on mean position MAE and mean
Spearman, over all folds. Verified run, 21 held-out sessions (462 driver-sessions):

| Method | Position MAE | Spearman | Top-3 overlap | Sprints only: MAE | Spearman | Top-3 |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost ranker | 3.255 | 0.719 | 0.619 | 2.855 | 0.793 | 0.667 |
| Grid order | 3.216 | 0.695 | 0.635 | **2.400** | **0.811** | **0.800** |
| Ridge pace ranking | **3.203** | **0.722** | **0.698** | 2.782 | 0.782 | **0.800** |

The ranker is **not adopted**: it beats grid order but not the Ridge pace ranking. An earlier
exploratory sweep (depth 2–3, fewer iterations,
`PairLogit`/`QuerySoftMax`, reduced feature sets, other seeds), run on the 15-race Bahrain
pool, did not change the decision there and was selected on those same held-out races. The
check runs again on every execution, so the ranker is adopted automatically if it starts
winning as the season pool grows.

### Podium comparison results

Same 21 held-out sessions, scored on the same 462 driver-sessions (63 podium places).
Podium overlap is correct places out of three; winner and exact order are the share of
sessions where the predicted winner or the predicted top three in order was right. Brier
score and log loss are per-driver podium (yes/no) probabilities, averaged per session;
probabilities are clipped to [0.001, 0.999] for log loss.

| Model | Podium overlap | Winner correct | Exact order | Brier | Log loss | Overlap diff vs Ridge [95% CI] |
|---|---:|---:|---:|---:|---:|---|
| Grid order | 0.635 | 0.667 | 0.000 | | | -0.063 [-0.127, -0.016] (worse) |
| Qualifying order | 0.619 | 0.667 | 0.000 | | | -0.079 [-0.143, -0.032] (worse) |
| Prior finish | 0.508 | 0.238 | 0.000 | | | -0.190 [-0.254, -0.127] (worse) |
| Ridge pace | **0.698** | 0.619 | 0.048 | | | reference |
| CatBoost | 0.619 | 0.476 | 0.000 | | | -0.079 [-0.159, -0.000] (worse) |
| Logistic | 0.667 | 0.667 | 0.000 | 0.064 | 0.198 | -0.032 [-0.095, 0.032] |
| Shallow tree | 0.587 | 0.571 | 0.048 | 0.074 | 0.228 | -0.111 [-0.175, -0.048] (worse) |
| Simulation | 0.683 | 0.476 | 0.048 | 0.063 | 0.194 | -0.016 [-0.048, 0.000] |
| Grid-slot rate | 0.635 | 0.667 | 0.000 | 0.065 | 0.207 | -0.063 [-0.127, -0.016] (worse) |
| PairLogit | 0.540 | 0.524 | 0.000 | | | -0.159 [-0.254, -0.048] (worse) |
| Plackett-Luce | 0.651 | 0.524 | 0.048 | 0.083 | 0.268 | -0.048 [-0.111, 0.016] |
| Bradley-Terry | 0.683 | **0.714** | 0.048 | | | -0.016 [-0.063, 0.032] |
| Elo | 0.476 | 0.238 | 0.000 | | | -0.222 [-0.333, -0.111] (worse) |
| Glicko-2 | 0.524 | 0.190 | 0.000 | | | -0.175 [-0.286, -0.079] (worse) |
| TrueSkill | 0.508 | 0.333 | 0.000 | | | -0.190 [-0.302, -0.079] (worse) |
| Ordinal logit | 0.667 | 0.619 | 0.000 | 0.066 | 0.212 | -0.032 [-0.079, 0.000] |
| Random forest | 0.651 | 0.571 | 0.000 | 0.066 | 0.196 | -0.048 [-0.111, 0.016] |
| CatBoost classifier | 0.635 | 0.524 | **0.095** | 0.075 | 0.241 | -0.063 [-0.175, 0.032] |
| MLP | 0.635 | 0.619 | 0.000 | 0.067 | 0.208 | -0.063 [-0.159, 0.032] |
| Logistic + isotonic | 0.683 | 0.571 | 0.000 | 0.068 | 0.237 | -0.016 [-0.095, 0.063] |
| Shallow tree + isotonic | 0.603 | 0.476 | **0.095** | 0.075 | 0.235 | -0.095 [-0.190, -0.016] (worse) |
| Lap simulation | 0.667 | 0.476 | 0.000 | **0.062** | **0.193** | -0.032 [-0.079, 0.000] |
| Rank average | 0.683 | 0.619 | **0.095** | | | -0.016 [-0.063, 0.032] |
| Probability average | **0.698** | 0.619 | 0.000 | 0.064 | 0.198 | -0.000 [-0.079, 0.079] |

Intervals are paired percentile bootstraps over the 21 sessions (10,000 resamples). A model
is called better only if its interval excludes zero.

**No model beats the Ridge pace ranking.** Ridge gets 44 of 63 podium places; the probability
average ties it, and eleven models get 40 to 43, within noise. Eleven are worse: grid order
(40), qualifying order (39), the grid-slot rate (40), the CatBoost ranker, the shallow tree
and its recalibrated version, PairLogit, prior finish, and the three rating systems (Elo,
Glicko-2, TrueSkill), which use only earlier finishing orders and no qualifying. Among
probabilities, Brier scores run from 0.062 (lap simulation) to 0.083 (Plackett-Luce). Against
the grid-slot rate, Plackett-Luce is worse on Brier and log loss, and the shallow tree and the
recalibrated tree are worse on Brier; no model is better. Plackett-Luce spreads probability
too evenly (drivers it gave 0.35–0.65 made the podium 68% of the time), and isotonic
recalibration made the logistic and tree probabilities worse rather than better. On the 5
held-out sprints (15 podium places), ten models got 12 of 15 and none got more. The comparison
draws 69 intervals against Ridge and 24 against the grid-slot rate with no multiplicity
correction, and twenty-one sessions cannot separate models that differ by a place or two per
session. The per-session hits, bootstrap table and calibration table are in the notebook.

**Retirement models.** On P(not classified) per driver, the distance-based hazard model and
the shrunk per-race rate are indistinguishable: Brier 0.1364 vs 0.1333 (difference +0.0031
[-0.0042, +0.0106]), log loss 0.4462 vs 0.4357 (+0.0105 [-0.0162, +0.0415]). The actual
non-classification rate was 0.167 per driver; the two models predicted 0.189 and 0.177.

### Pace model comparison results

Same 21 held-out sessions and 454 driver-sessions as the pace validation. MAE is pooled over
rows; Spearman is the mean per session; differences from Ridge are per-session paired
bootstraps.

| Model | Pace MAE | Mean Spearman | 80% coverage | MAE diff vs Ridge [95% CI] | Spearman diff vs Ridge [95% CI] |
|---|---:|---:|---:|---|---|
| Ridge | 0.009156 | 0.882 | | reference | reference |
| Lasso | 0.009079 | 0.883 | | -0.000077 [-0.000232, 0.000056] | +0.000 [-0.002, 0.002] |
| ElasticNet | 0.009063 | 0.883 | | -0.000092 [-0.000253, 0.000048] | +0.000 [-0.002, 0.003] |
| Bayesian ridge | 0.009107 | 0.883 | 0.911 | -0.000048 [-0.000098, -0.000005] (better) | +0.000 [-0.001, 0.002] |
| Quantile | **0.008685** | **0.883** | 0.764 | -0.000466 [-0.000768, -0.000229] (better) | +0.001 [-0.006, 0.007] |
| Mixed effects | 0.009384 | 0.867 | | +0.000234 [-0.000011, 0.000515] | -0.016 [-0.031, -0.005] (worse) |
| Ridge + EWM form | 0.009445 | 0.873 | | +0.000280 [0.000023, 0.000622] (worse) | -0.009 [-0.022, -0.000] (worse) |
| Ridge + Kalman form | 0.009528 | 0.871 | | +0.000360 [-0.000025, 0.000895] | -0.012 [-0.024, -0.002] (worse) |
| Kalman form only | 0.010962 | 0.814 | | +0.001770 [0.000583, 0.003148] (worse) | -0.068 [-0.103, -0.038] (worse) |
| Random forest | 0.009694 | 0.859 | | +0.000528 [0.000036, 0.001102] (worse) | -0.024 [-0.059, 0.001] |
| Gradient boosting | 0.009395 | 0.856 | | +0.000227 [-0.000147, 0.000616] | -0.026 [-0.070, 0.002] |
| CatBoost | 0.009658 | 0.883 | | +0.000489 [-0.000031, 0.001073] | +0.000 [-0.008, 0.009] |
| Gaussian process | 0.009246 | 0.878 | 0.886 | +0.000083 [-0.000161, 0.000336] | -0.004 [-0.013, 0.005] |
| MLP | 0.010024 | 0.847 | | +0.000848 [0.000145, 0.001650] (worse) | -0.035 [-0.077, -0.007] (worse) |
| Mean of models | 0.008983 | 0.878 | | -0.000181 [-0.000420, 0.000059] | -0.004 [-0.010, 0.001] |
| Stacked | 0.009062 | 0.874 | | -0.000092 [-0.000272, 0.000091] | -0.009 [-0.026, 0.005] |

**Nothing orders drivers better than Ridge**; mixed effects, Ridge with EWM or Kalman form, the
MLP and the Kalman forecast alone order them worse. Two models have a lower pace MAE with
intervals that exclude zero: the median (quantile) regression, about 5% lower, and the Bayesian
ridge, 0.5% lower. The median regression minimises absolute error, the metric scored, so its
gain is partly the choice of loss. EWM and Kalman form, which react faster to upgrades, made
ordering worse. Partial pooling by driver and team also made ordering worse, and the tree
ensembles, Gaussian process and MLP are no better and mostly worse on a pool this small.
Nominal 80% intervals covered 91% (Bayesian ridge), 89% (Gaussian process) and 76% (quantile)
of actual pace ratios. On the 5 held-out sprints, no pace model's mean Spearman (best 0.839,
CatBoost) reaches sprint qualifying order (0.848). The Ridge pace model stays the main
prediction: the gains are small, and adopting a model because it won this comparison would be
selected on the same held-out sessions.

Predicted São Paulo Grand Prix podiums (top three, with P(podium) where available): Norris,
Antonelli, Leclerc from Ridge pace, Bradley-Terry, the rank average, Plackett-Luce (0.38,
0.35, 0.30), the ordinal model (0.64, 0.57, 0.45) and the CatBoost classifier (0.56, 0.46,
0.35). Both simulations have the same three with Antonelli first: the plain simulation gives
0.71, 0.64 and 0.57 (P(win) 0.28, 0.28, 0.19) and the lap simulation 0.70, 0.59 and 0.54
(P(win) 0.29, 0.25, 0.20). Grid order, qualifying order, the grid-slot rate and the MLP have
Norris, Russell, Antonelli; the logistic models and the probability average have Norris,
Antonelli, Russell; the random forest has Norris, Russell, Leclerc. The CatBoost ranker puts
Lawson first and PairLogit puts him second. Elo, Glicko-2 and TrueSkill, which ignore
qualifying, put Antonelli first, and prior finish puts Verstappen first. These probabilities
come from 21 validation sessions, 5 of them sprints, so treat them as rough.

The saved São Paulo Grand Prix pace prediction contains 22 entrants. Its top five on pace are
Lando Norris, Kimi Antonelli, Charles Leclerc, Liam Lawson, and George Russell. Snapshots of
earlier runs are in `results/sprint_prediction_2026-10-10.md` (Singapore Sprint) and
`results/podium_prediction_2026-10-04.md` (Bahrain).

## Prediction output

The table includes pace rank, driver, team, qualifying position, predicted pace
ratio, and flags for missing qualifying time, qualifying position, or prior form.
Ties use driver abbreviation for deterministic ordering. No absolute lap-time
estimate is shown: another circuit's lap time is not a valid Interlagos scale.

The podium section prints each model's predicted top three for the target, with P(podium)
where the model has one, and the simulation's P(win), P(podium) and expected position.

If the ranker passes validation, a second table lists predicted finishing position, grid slot
(flagged when taken from qualifying), recent finishing form and non-classification rate.

Weather, tyre strategy, fuel load, and incidents are not modelled; grid penalties and
retirements enter only through the ranker's features. Season-average form reacts slowly to upgrades. A strong pace ranking
can still differ substantially from the final race classification.

## Regression checks

```bash
./.venv/bin/python -m unittest discover -s tests -v
```

Offline fixtures check date-based historical form, target/future exclusion,
relocated-venue validation, missing qualifying data and form, absence of validation
folds, and the restriction to qualifying when loading target features. The venue-history checks
cover renamed-location aliases, loading only earlier seasons at the requested circuits
(failures skipped, a target-season entry refused), and per-driver venue means that reject
history from the target season. The sprint checks
cover one schedule row per scored session (the target weekend's sprint, qualifying and
race excluded; ordering by UTC start; wrong venue or date rejected), a sprint target
loading only `SQ`, a sprint training session loading `SQ` and `S` under a `Sprint` group,
a weekend's sprint feeding its Grand Prix's `PriorPace` but not the reverse, and the
sprint-only filter. The finishing-order
checks cover shifted finishing form and reliability, deterministic rank ties, and ranker
folds that train only on earlier races. The podium checks cover the logistic and tree folds
training only on earlier races, the simulation's residuals coming from earlier races only,
every model ignoring the held-out race's outcome columns, valid probabilities with P(win)
summing to 1 and P(podium) to 3 per simulated race, retirement shrinkage, grid-slot rates,
agreement with the finishing-order folds, bootstrap intervals, and the case with no
validation folds. The model-comparison checks cover race conditions measured from laps
(and NaN when a column is missing, and for the target), Kalman and EWM form that never see
the session's own result, Plackett-Luce and Bradley-Terry learning a known order with valid
probabilities, ordinal probabilities, Elo, Glicko-2 and TrueSkill following results in date
order, Glickman's published volatility example, the hazard model's distance scaling and
team shrinkage, the retirement comparison, lap-simulation probabilities, retirements and
passing, race-grouped inner folds for calibration, the ensembles, every pace model ignoring
the held-out session's outcome, unseen drivers and teams in the mixed-effects model, and the
pace comparison reproducing the Ridge validation folds. The OpenF1 checks repeat each
leakage rule for sessions loaded from OpenF1, on an offline calendar whose event names sort
in the opposite order to their dates: the frames have the FastF1 columns and values; a race
target fetches only its qualifying and a sprint target only its sprint qualifying, with the
target's scored session and anything later refused before any download; later events and
later seasons are refused; `PriorPace` never includes the row's own session; the imputer
and scaler are fitted on each fold's earlier sessions only; venue history is fetched only
from earlier seasons; and missing target qualifying raises while missing training sessions
are reported and skipped down to the four-session minimum. A schedule check covers the São
Paulo target (earlier sessions only, wrong date or venue rejected).

## Data source

The notebook reads session data from [OpenF1](https://openf1.org) (`DATA_SOURCE = "openf1"`)
and the calendar from [FastF1](https://github.com/theOehrly/Fast-F1)'s event schedule. In
November 2026 F1's static timing server, which FastF1 downloads from, began refusing requests
(HTTP 401), so FastF1 can load only sessions already in `cache/`. For a session it cannot
download it still returns qualifying results from Jolpica, with different team and driver
names, which is why the notebook does not mix the two sources. `DATA_SOURCE = "fastf1"`
reads the same frames through FastF1 if access returns.

The OpenF1 loaders use `collect_award_data.py` for downloads, the cache and lap building.
Qualifying times and positions come from OpenF1's session result (the best of the three
segment times), race pace from its laps, the classification from its session result, and the
grid from each car's last timing position at or before the scheduled start. OpenF1 gives an
unclassified driver no position; they are ordered by laps completed, with non-starters and
disqualified drivers last.

Checked on November 15, 2026 against FastF1 where FastF1 still has full data (2026 rounds 1
and 10, and the 2023 and 2025 São Paulo races): pace ratios, qualifying ratios, finishing
order and grid were identical. The classification and grid also matched FastF1's results
for all 25 scored 2026 sessions of rounds 1–19, except the order of three non-starters in
the Miami sprint. Known differences: Singapore sprint qualifying has different times for
three back-markers, and the lap-simulation inputs (pit loss, wear, safety cars per lap)
differ slightly because OpenF1 marks neutralised laps from race-control messages.

This project is for educational and portfolio purposes.

## Award data

`collect_award_data.py` collects data for predictions of the DHL Fastest Lap and DHL
Fastest Pit Stop awards. It only gathers and checks data; `predict_pit_stop.py` (see
[Award predictions: fastest pit stop](#award-predictions-fastest-pit-stop)) models the pit
stops.

```bash
./.venv/bin/python collect_award_data.py [--year 2026] [--refresh]
```

It writes three files to `results/awards/`:

- `fastest_laps_2026.json`: each driver's best valid lap in every Grand Prix that started at
  least 48 hours ago, and the laps they completed. `IsFastest` marks the race's fastest lap,
  which the run checks against the official one.
- `dhl_pit_stops_2026.json`: DHL's official top pit stops per race (usually 10, to 0.01 s),
  with lap, points, and whether the stop was marked irregular.
- `weekend_sessions_2026.json`: one row per driver for every FP1–FP3, Sprint Qualifying
  and Qualifying session that started at least 3 hours ago. Each row has the best valid lap
  and its ratio to the session's best; a driver without a valid lap has no row. Practice rows
  also have the longest clean stint's laps, compound, median lap and slope of lap time against
  tyre life.

A lap is valid when it is timed in all three sectors, the sectors add up to the lap time
(OpenF1 has a few corrupt laps that fail this), it is not a pit out-lap, and race control did
not delete it (track limits, double yellows). A race's laps completed counts only timed laps:
OpenF1 adds an untimed lap for the one a car stops on.

Lap data comes from [OpenF1](https://openf1.org) (laps, stints, drivers and race-control
messages), not FastF1: in November 2026 F1's static timing server, which FastF1 downloads
from, refused requests with HTTP 401. FastF1 still supplies the calendar. The script reads
deletions from race-control messages itself. A message with a lap time is matched on driver
(car number or three-letter code) and time. A "LAP DELETED" message is matched on the lap
number it quotes, which is OpenF1's lap number in a race and one more than it in practice and
qualifying; one that quotes neither time nor lap takes the lap the driver was on when the
message came. A "(NEXT LAP PIT)" deletion lands on a pit lap and changes nothing, and "WILL BE
REINSTATED" undoes a deletion. For long runs, a lap counts as clean when it is valid, is not
a pit in-lap, does not start after a chequered flag, and neither overlaps a safety car,
virtual safety car or red flag nor follows one. Clean laps slower than 115% of the driver's
best valid lap are cool-down laps and are dropped; then, within each stint, so are laps slower
than 107% of the stint's median (traffic). The long run is the stint with the most laps left,
at least five. Each race's `IsFastest` lap is checked against the official fastest lap from
[Jolpica](https://github.com/jolpica/jolpica-f1), the Ergast successor; if Jolpica is
unreachable or answers in an unexpected shape, the check is skipped and reported. Requests
are spaced one second apart and retried on HTTP 429, server errors, timeouts and dropped
connections. OpenF1 answers and DHL pit stops are cached in `cache/openf1/` and
`cache/dhl/`. Cache files are written whole, and one that does not parse is downloaded again.

The pit stops come from DHL's award feed at `inmotion.dhl`. The feed is undocumented and
could change. Races are matched to DHL events by the hand-checked `DHL_EVENT_IDS` table,
never by DHL's dates. DHL's event list is downloaded on every run, since DHL adds events
during the season. `results/awards/dhl_pit_winners_2026.json` is kept by hand from
[formula1.com](https://www.formula1.com/en/results/2026/awards/fastest-pit-stops); the
script only reads it, to check that the feed's fastest regular stop matches each winner.
`--refresh` re-downloads the cached OpenF1 and DHL data. It never renews FastF1's cache.

A download that fails, or keeps being rate limited, stops the run. So does every race or
every session failing, or a race without race-control messages. In those cases nothing is
written, and a rerun resumes from the cache. A session with bad data, one OpenF1 does not
list, or one where a car with laps is missing from OpenF1's driver list, is skipped and
reported. The run also lists deletion messages that matched no lap.

Leakage rule for the modelling step: race rows (fastest laps, DHL stops) are usable when
their `RaceStartUtc` is before the target's `RaceStartUtc`. Weekend-session rows are usable
when their `SessionStartUtc` is before the target's `RaceStartUtc`. That lets in the target's
own practice and qualifying, but not Saturday Qualifying for a sprint target. The script
never loads a race or sprint as a weekend session.

Regular drivers who give their FP1 car to a rookie have no FP1 row. DHL stops carry the team
of that race, since drivers sometimes move teams mid-season.

### Award predictions: fastest pit stop

`predict_pit_stop.py` predicts each team's chance of the DHL Fastest Pit Stop in one Grand
Prix, and the winning time with an 80% range.

```bash
./.venv/bin/python predict_pit_stop.py [--year 2026] [--event "Las Vegas Grand Prix"] [--now ISO]
./.venv/bin/python predict_pit_stop.py --score [--event ...]    # by hand, after the race
```

It reads `results/awards/dhl_pit_stops_2026.json` and FastF1's cached calendar (offline
mode), so it downloads nothing. It writes `results/awards/pit_stop_prediction_<race date>.md`
and a `.json` copy of the numbers. These go under `results/awards/`, not `results/`, because
`score_predictions.py` reads every `results/*_prediction_*.md` as a podium prediction.
`--score` compares the `.json` with the race's row in `dhl_pit_winners_2026.json`, which has
to be added by hand first.

**Censoring.** DHL lists only each race's top 10 stops. A team missing from a race is not
dropped: it is known only to be slower than that race's slowest listed stop. A plain average
of the listed times would flatter Haas and Cadillac, which are rarely listed.

**Main model (`censored_normal`).** A team's best regular stop in a race is team strength plus
a race offset plus normal noise. Listed teams add the normal density of their time; unlisted
teams add the probability of being slower than the cut-off (a Tobit model). A best stop slower
than 3.0 s counts only as "slower than 3.0 s": Monza's top 10 had bests up to 6.9 s, which a
normal tail cannot describe. Races are weighted by recency (half-life 8 races), team strengths
are pulled towards the field mean (prior SD 0.3 s), and the race offsets have a soft
sum-to-zero penalty. The fit is maximum likelihood (L-BFGS-B). Twenty thousand simulated races,
each with an offset drawn from the spread of fitted offsets, give each team's share of fastest
stops and the median and 10th–90th percentile winning time.

**Challenger (`catboost`).** A classifier on one row per (race, team), with the team and its
history from strictly earlier races only: season win share, and recency-weighted (half-life
8 races) win share, share of races in the top 10, median rank and median gap to the winner
(unlisted counts as rank 11 and the cut-off gap), plus races since its last win. Settings are
fixed (depth 3, 300 iterations, `l2_leaf_reg` 10, learning rate 0.05, seed 0), and it writes
no `catboost_info/`.

**Leakage rules.** Training races are Grands Prix that started before the target, ordered by
`RaceStartUtc`. Rows for the target or any later race are dropped even when the stops file
already has them, and the script stops if the target's DHL event id reaches the training data.
It also refuses to predict once the target has started; pass an earlier `--now` to reproduce a
prediction. At least 4 earlier races with stops are needed. The stops must match the hand-kept
winners file, or the run stops.

**Validation.** Walk-forward over races 5–20 (16 folds): train on the races before each one and
predict it. Baselines are `uniform`, `win_share` (season wins, add-one smoothing) and
`recent_win_share` (the same with the 8-race half-life). The rule, fixed before running: the
lower mean log loss of `censored_normal` and `catboost` leads if it also beats
`recent_win_share`; otherwise the best baseline leads. Ties for the fastest stop sum the tied
teams' probabilities in the log loss.

Run of 2026-11-15 for the Las Vegas Grand Prix (20 training races, 199 stops; 16 folds each).
`--event` defaults to the São Paulo Grand Prix, so this run passed
`--event "Las Vegas Grand Prix"`:

| Model | Log loss | Brier | Top-1 | Winner rank |
|---|---:|---:|---:|---:|
| uniform | 2.398 | 0.909 | 9.1% | 6.00 |
| win_share | 2.327 | 0.904 | 7.3% | 4.56 |
| recent_win_share | 2.295 | 0.896 | 18.8% | 4.31 |
| **censored_normal** | 1.943 | 0.848 | 25.0% | 3.50 |
| catboost | 2.573 | 1.020 | 12.5% | 4.06 |

| Winning time | MAE | In 80% range |
|---|---:|---:|
| censored_normal | 0.091 s | 93.8% |
| median of earlier winning times | 0.091 s | 62.5% |

`censored_normal` leads. CatBoost does worse than uniform: at most 209 training rows (19 races ×
11 teams) with 19 winners are too few for it. The time range is too wide (94% coverage for a nominal 80%), and
its low end falls below every 2026 winning time, because the normal noise is symmetric while
stop times have a hard floor. With 16 folds every number is noisy. The output also shows a
half-life sensitivity table (4, 8, no decay) for information only; the half-life is never
chosen from it.

**Skewed noise, tested and rejected.** A shifted log-normal Tobit, log(best − F) = team
strength + race offset + normal noise, was compared with `censored_normal` on the same 16
folds. The floor F was chosen in each training fold by profile likelihood from a fixed grid
(0 to 1.85 s); it settled at the top of the grid, 1.85 s, in 14 of the 16 folds. The rule,
fixed before running: keep it only if its mean 80% interval score (width + 10 × the miss
outside the range) is lower, its coverage is no further from 80%, its time MAE is at most
0.005 s worse and its winner log loss at most 0.02 worse. Run of 2026-11-16 (Las Vegas training races):

| Model | Interval score | In 80% range | Time MAE | Log loss |
|---|---:|---:|---:|---:|
| **censored_normal** | 0.604 | 93.8% | 0.091 s | 1.943 |
| shifted log-normal | 0.437 | 81.2% | 0.094 s | 1.984 |

The log-normal range is better calibrated, but it fails the log-loss check (0.042 worse), so
`censored_normal` stays and its time range remains too wide. The experiment is not part of
`predict_pit_stop.py`.

The São Paulo prediction of 2026-11-08, scored with `--score` on 2026-11-15: Audi won with
2.13 s. The predicted time was 2.17 s (80% range 1.86–2.46 s), an error of 0.04 s.

| Model | Log loss | Brier | Winner rank |
|---|---:|---:|---:|
| uniform | 2.398 | 0.909 | 6.0 |
| win_share | 2.303 | 0.924 | 5.0 |
| recent_win_share | 2.271 | 0.899 | 5.0 |
| **censored_normal** | 2.026 | 0.895 | 3.0 |
| catboost | 2.287 | 0.957 | 5.0 |

### Fastest lap

`predict_fastest_lap.py` gives each driver's probability of setting the race's fastest lap and
a predicted time, across three weather scenarios (dry, wet start then drying, wet).

```bash
./.venv/bin/python collect_weather.py        # session weather and wet-race history (OpenF1)
./.venv/bin/python collect_lap_profiles.py   # straights and corners of reference laps (OpenF1 car_data)
./.venv/bin/python race_forecast.py          # Open-Meteo race forecast -> scenario weights
./.venv/bin/python predict_fastest_lap.py --event "São Paulo Grand Prix" \
    --weights-from results/awards/forecast_sao_paulo_2026.json --challengers --lock
./.venv/bin/python predict_fastest_lap.py --score results/awards/fastest_lap_prediction_2026_sao_paulo.json
```

A Ridge regression predicts each driver's best race lap relative to the race's fastest, from
grid position, dry-practice best lap and long-run pace, and shifted season averages. A Monte
Carlo turns that into P(fastest lap). The drying and wet scenarios mix in a uniform spread
over likely finishers (λ = 0.5 and 0.8, assumptions: there are too few such 2026 races to fit
them). The time is the weekend's best dry practice lap times the average fastest-lap ratio of
earlier races, with a circuit offset for the dry case and wet-race history (2023–2026) for the
others.

**Straights and corners.** Speed on the straights barely changes between practice and the race;
the race loses its time in the corners, and more in fast corners than in slow ones.
`collect_lap_profiles.py` cuts each practice session's best lap and each race's fastest lap into
100 equal stretches of distance from OpenF1 telemetry (time, speed and full throttle in each).
The dry time model then splits the reference lap into straights (flat out on the reference
lap), slow corners and fast corners (below and above 200 km/h, a fixed cut, not tuned), and
scales each by its own mean fastest-lap / reference ratio from earlier races. Over 15 dry 2026
races before São Paulo the ratios are 1.014 on the straights, 1.033 in slow corners and 1.077 in
fast corners. A lap whose speed trace does not match its circuit's (correlation below 0.9) is
not used: OpenF1's telemetry for the Austrian and Hungarian fastest laps belongs to some other
time or car, and one Chinese practice lap has no throttle readings. The time model with the
lowest walk-forward MAE on the folds all candidates scored is used. CatBoost and a conditional logit are challengers; one replaces Ridge only if its log
loss is lower and a bootstrap over races excludes zero.

**Nested tuning.** The Monte Carlo noise σ (grid 0.002–0.03) and the choice of the circuit
offset are tuned by nested walk-forward. Each fold is scored at the σ, and with the offset
choice, that the folds strictly before it select. Each earlier fold was trained only on races
before itself, so a fold's settings never see its own result. The first fold has nothing
earlier to tune on and is left out, so at least six dry training races are needed. The target
uses the σ and offset choice that all folds select, the same method as before.

Replay of the São Paulo Grand Prix prediction on 2026-11-16 with the current code
(`--now 2026-11-08T08:23:36Z --challengers --no-write`; 18 dry training races, 13 nested folds):

| Model | Log loss | Brier | Top-1 | Setter rank |
|---|---:|---:|---:|---:|
| **ridge** (no QualiRatio, used; σ 0.006) | 2.124 | 0.917 | 23% | 3.1 |
| ridge with QualiRatio (dry Q only) | 2.025 | 0.849 | 38% | 2.7 |
| catboost | 1.964 | 0.884 | 15% | 3.2 |
| clogit | 2.060 | 0.906 | 8% | 3.2 |
| season leader | 2.801 | 0.921 | 31% | 8.6 |
| pole | 2.801 | 0.921 | 31% | 8.6 |
| best long run | 3.269 | 1.068 | 15% | 10.3 |

Neither challenger beat Ridge reliably (CatBoost −0.160, 95% CI −0.666 to +0.367). Before
nesting, the same replay gave Ridge 1.881 over 14 folds, with σ tuned on the folds it scored.
The saved prediction of 2026-11-08 reported 1.865: it was made before later fixes to the
inputs (the wet-session threshold and the replay cut-offs). The replay's σ, offset choice and
dry probabilities are the same with and without nesting.

Time MAE on the same 13 dry folds:

| Time model | MAE |
|---|---:|
| ref × mean ratio + circuit offset (used) | 0.891 s |
| ref straights + slow / fast corner ratios | 0.903 s |
| pole × mean ratio | 0.932 s |
| ref × mean ratio | 1.015 s |
| model chosen on earlier folds (nested) | 1.126 s |

The straight / corner model fixes the plain ratio's misses at long-straight circuits (Spa
+0.46 → −0.32 s, Silverstone +0.40 → −0.06 s, Monza +1.37 → +0.72 s) without the offset's
Belgian miss (−3.05 s), but does worse at Monaco and Baku, and overall it ties the offset. On
São Paulo itself it would have said 1:12.634 against the actual 1:12.689 (the offset model:
1:12.293). The nested choice did worse than any fixed choice: the lead changes between the two
close models from fold to fold, and in each of the last four folds (Baku, Singapore, Austin,
Mexico City) it picked the one of the two that did worse there. Before the straight / corner model was added it was 1.025 s. The target uses the offset
because it has the lower MAE over all folds, but its 0.891 s is optimistic; the nested 1.126 s is
the honest estimate of the procedure. With 13 races every number is noisy.

Scored with `--score` on 2026-11-15: Kimi Antonelli (ANT) set the fastest lap, 1:12.689, and
was the top pick in every scenario. The first row is the default output file; the second is
`fastest_lap_prediction_2026_sao_paulo_1530.json`, made from the 15:30 UTC forecast.

| Prediction | P(ANT), forecast-weighted | Log loss | Brier | Weighted time median | Error |
|---|---:|---:|---:|---:|---:|
| 08:23 UTC forecast | 19.9% | 1.615 | 0.707 | 1:13.238 | −0.549 s |
| 15:30 UTC forecast | 13.6% | 1.996 | 0.794 | 1:13.307 | −0.618 s |

By scenario, both files gave ANT 29.2% dry (log loss 1.233), 17.2% drying (1.759) and 10.1%
wet (2.297). The dry time median was 1:12.257 (error +0.432 s, inside the 10–90 range), the
drying one 1:13.835 (−1.146 s, outside) and the wet one 1:14.126 (−1.437 s, inside).

### UNCHAINED RaceWeek picks

`predict_unchained.py` fills a card for the free
[UNCHAINED RaceWeek](https://unchainedmediainc.com/game2) predictor game: top five, pole,
fastest lap, biggest gainer and loser, lap-1 shaker, Q1 basement, constructor P1–P3, fastest
pit stop, efficient duo, Caddy vs Audi and the first team to retire a car. Picks lock when
qualifying starts, so the script works from before that point.

```bash
./.venv/bin/python collect_unchained_data.py   # each Grand Prix's outcome per category
./.venv/bin/python predict_unchained.py --event "Las Vegas Grand Prix"
./.venv/bin/python predict_unchained.py --backtest
./.venv/bin/python predict_unchained.py --score results/unchained/picks_2026_las_vegas.json
```

`collect_unchained_data.py` writes `results/unchained/outcomes_2026.json` from Jolpica
(classification, qualifying, standings), OpenF1 (opening-lap overtakes, retirement order) and
the DHL pit-stop file. The predictor trains only on Grands Prix that started before the
target's lock (the earlier of qualifying and sprint qualifying) and never loads the target's
qualifying, sprint or race; of the target weekend it may use only practice sessions that
began before the lock. It simulates 20,000 weekends jointly (qualifying order, race order,
retirements, opening-lap overtakes, fastest lap, pit stop), so linked categories and the
combo bonuses are scored together, then chooses the card with the highest expected game
points. Model settings (form half-life 8 races, shrinkage priors) were fixed before the
backtest and not tuned on it.

The game page leaves some rules open. The readings used are printed in every output:
constructor P1–P3 are teams ranked by that Grand Prix's points; efficient duo pays a flat 15;
a first-DNF pick in a race with no retirement is a miss (−2); ties pay every tied pick.

Walk-forward backtest of 2026-11-15, races 5–20 (16 folds), against a baseline that reads
every pick off the championship tables as they stood before the race:

| | Model | Baseline |
|---|---:|---:|
| Total points | 639 | 506 |
| Mean per race | 39.9 | 31.6 |

Mean difference +8.3 points per race (95% bootstrap interval +2.6 to +14.6); the model scored
more in 12 races, fewer in 3 and the same in 1. Its own expected score averaged 40.3.

| Category | Model | Baseline |
|---|---:|---:|
| Top 5 | 265 | 210 |
| Pole position | 30 | 24 |
| Fastest lap | 30 | 30 |
| Biggest gainer | 0 | 20 |
| Biggest loser | 0 | 10 |
| Lap 1 shaker | 21 | 7 |
| Q1 basement | 63 | 28 |
| Constructors P1–P3 | 68 | 62 |
| Fastest pit stop | 16 | 16 |
| Efficient duo | 60 | 45 |
| Caddy vs Audi | 62 | 45 |
| First DNF (team) | 8 | −2 |
| Clean sweep bonus | 10 | 5 |
| Grid oracle bonus | 6 | 6 |
| Pit-wall master bonus | 0 | 0 |

Limits: the model never hit biggest gainer or biggest loser in 16 races, where the baseline's
fixed picks scored 30 points between them; 16 races is a small sample and the interval is
wide; grid penalties are not modelled; the entry list is the latest earlier race's, so a
one-race stand-in is assumed to race again; and the open rule readings above change the scores
if the game reads them differently.

Las Vegas card of 2026-11-16 09:55 UTC (20 training races, no practice yet, expected 36.6
points): top five ANT, VER, RUS, LEC, HAM; pole and fastest lap ANT; gainer BOR; loser RUS;
lap-1 shaker SAI; Q1 basement BOT; constructors Mercedes, Ferrari, McLaren; pit stop and
efficient duo Mercedes; Caddy vs Audi HUL, BOR, PER, BOT; first DNF Aston Martin. Rerun it
after FP3 and before qualifying to include practice.

## Local live dashboard

A separate Next.js (React/TypeScript) dashboard displays official timing alongside a fixed
notebook export. The dashboard never loads race data into the model or refits it.
Python 3.12 and Node 20.19+ are supported.

### One-command startup

From the repository root:

```bash
npm run dev
```

Open <http://127.0.0.1:5173>. This starts both services in one terminal; press
**Ctrl+C** to stop both. It sets up missing dependencies on first use (requires
Python 3.12 and Node.js 20.19+ installed). Later starts reuse the installation.
The dashboard opens in live timing; use the **Historical / Live** toggle at the top
right to switch to a replay without restarting (`POST /api/mode`). Each
switch rebuilds the timing state, so replay position and live buffers start fresh,
and all open tabs follow it. No root-level `npm install` is needed; `npm run dev`
uses the same launcher as `./start.sh`.

Browse ten alternative dashboard interfaces at <http://127.0.0.1:5173/designs>.
Each gallery card opens a full dashboard at `/designs/01` through `/designs/10`,
with Previous/Next navigation and a link back to the original interface. All
designs use the same timing connection, replay controls and fixed predictions.
Gallery thumbnails contain illustrative data; full views show the backend's
current session. The original dashboard remains at `/`.

Historical opens on the most recent archived Grand Prix race (see
[Recordings and controls](#recordings-and-controls)); **Change session** picks any
other archived session. Existing `F1_RECORDING` and
`F1_PREDICTIONS` environment variables still work. Stop any separately running
backend or frontend first; the launcher reports occupied ports without killing them.

### Separate services (optional)

From the repository root, start the backend (Historical plays the demo unless
`F1_RECORDING` is set; `npm run dev` sets it to the most recent race):

```bash
./.venv/bin/pip install -r requirements.txt
./.venv/bin/uvicorn dashboard.app:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open <http://127.0.0.1:5173>. Both services bind to localhost. Next.js rewrites
(`frontend/next.config.ts`) proxy the API and WebSockets to the backend. Run one backend process/worker so all browser tabs
share one upstream connection and one replay clock. No account or paid access is used.

The backend starts in live timing. To start it in Historical instead:

```bash
F1_MODE=replay ./.venv/bin/uvicorn dashboard.app:app --host 127.0.0.1 --port 8000
```

The SignalR Core client follows the JSON subscription used by
[FastF1's live client](https://github.com/theOehrly/Fast-F1/blob/main/fastf1/livetiming/client.py).
It subscribes only to SessionInfo, SessionStatus, DriverList, TimingData,
TimingAppData, TrackStatus, WeatherData, RaceControlMessages, LapCount and Position.z.
CarData.z is excluded.

F1 streams Position.z only to F1TV Access/Pro subscribers, so live cars on the track
map need a subscription token. Sign in once with
`./.venv/bin/python -m fastf1 auth f1tv --authenticate` (FastF1 saves the token), or
set `F1TV_TOKEN`, then restart the backend. The token is sent as a bearer header and
is never recorded. Without a valid token, timing still works and the track map explains
why no cars are shown. Position.z contains actual Cartesian car
coordinates, not inferred race positions. A rejected position subscription reconnects
with the original timing topics; missing or malformed coordinates do not stop timing.
There is no paid fallback. The client reconnects with exponential
backoff capped at 30 seconds. Snapshots are sent no more than once per second per
browser. Disconnected data or updates over 15 seconds old are marked stale. Receipt
age and upstream timestamp age are separate; both are exposed by the API.

### Fixed predictions

A clean notebook run now ends with `export_predictions(target, TARGET_EVENT,
target_year)`, writing `dashboard/predictions.json` atomically. It includes the
session's year, physical venue, scheduled UTC date of the scored session, session name
(`Race` or `Sprint`), generation time, qualifying racing numbers, pace ranks, predicted
pace ratios and missing-feature flags. Racing numbers come from target qualifying (`SQ`
for a sprint); the target session is never loaded.
The backend reads this file once at startup. Restart it after a new export, or set
`F1_PREDICTIONS=/absolute/path/predictions.json`. Missing exports show an explanation.
Predictions are withheld for non-race sessions or mismatching year, venue, UTC date or
session name. The live feed reports a sprint as `Type: "Race"`, `Name: "Sprint"`, so a sprint
export is shown only during the sprint, not Sunday's Grand Prix. Exports without a name
(from before this field) match on year, venue and date only. Sepang and Kuala Lumpur are
recognized as the same venue. Drivers are
matched by racing number, never name. Pace rank is distinct from finishing position.

Each prediction row also shows where that car is running now against its pace rank
(`P3 ▲2`: running third, two places ahead of pace rank 5; `OUT` once retired). When a
replay reaches its end, a **How the prediction did** card compares the pace ranking with
the final classification: Spearman correlation and podium overlap over the drivers
classified in both, and whether the predicted fastest driver won. These are display
only; they never feed or refit the model, and one race says little about the model.

### If pitted now

The timing tower's **IF PIT** column answers "if this driver pitted now, where would they
rejoin?" It adds the circuit's pit loss to the driver's current time behind the leader and
re-ranks against every other running car, giving the projected race position (`P7 ▼3`
means three places lost). Hover the cell for the cars they would rejoin behind and ahead
of, with gaps. A driver in the pit lane shows `IN PIT`; retired drivers and cars without a
numeric gap or interval chain show `—`. Lapped cars use the car ahead's time plus their
interval. The projection is race order, not on-track traffic, and is shown only in races
(Grand Prix and sprint).

Pit loss comes from `dashboard/pit_loss.json`, measured separately for green-flag,
safety-car (SC) and virtual-safety-car (VSC) stops in past Grands Prix:

- **Green flag:** both the in-lap and the out-lap are fully green. The loss is in-lap
  plus out-lap minus twice the median of that driver's clean green-flag laps within
  five laps of the stop. Kept if 10–45 s.
- **SC:** both laps include safety-car running, with no red flag. **VSC:** the in-lap
  includes VSC, the out-lap VSC or VSC ending, with no SC or red flag. Under either,
  everyone laps slowly and a queue forms behind the safety car, so the driver's own green
  laps are no reference. The loss is instead the time from the start of the in-lap to
  the end of the out-lap, minus the median of the same two laps for the three
  non-pitting cars that were closest on track when the in-lap began. Kept if 5–35 s;
  a stop always costs some time against the pit-lane limit, and lower values come from
  races where nearly everyone pitted and the cars that stayed out were held in the queue. SC losses vary more from race to race than green or VSC ones,
  because the queue bunches differently each time.

All conditions drop lap-1 stops and stops whose lane time exceeds 1.5× the race's median
(penalties, repairs). A race keeps a condition only with at least three such stops, and
the table stores one median per race and condition. The dashboard picks the condition from
the live track status (SC for code 4, VSC for 6 and 7, green otherwise), then uses the
median of the circuit's race medians for that condition, from races that started strictly
before the session shown. A circuit with no history for that condition (the 2026 Bahrain GP
at Sepang, or the synthetic demo) falls back to the median across all circuits; if no
circuit has SC or VSC history, the green-flag loss is used and the footer says so. Under a
red flag pit stops are not projected. The footer names the value, its condition and its
basis. This is display only and never feeds the model.

Regenerate the table (uses the FastF1 `cache/`, downloading any missing race):

```bash
./.venv/bin/python -m dashboard.pit_loss --seasons 2023 2024 2025 2026
```

The backend reads it once at startup; restart after regenerating, or set
`F1_PIT_LOSS=/absolute/path/pit_loss.json`. Without the file the column shows `—` and the
footer explains why.

### Championship if positions hold

The **Championship if positions hold** panel shows the drivers' standings if every car
finished where it runs now. It comes straight from the feed's `ChampionshipPrediction`
topic, so F1 does the points, tie-breaks and penalties. The dashboard computes nothing.
Each row shows the projected position and points, the points gained in this session
(`+25`), and places gained or lost against the standings before the session (`▲1`). A
driver in the standings who is not entered in this session is listed by racing number.
It is shown only in races (Grand Prix and sprint). Recordings imported before this topic
was subscribed have no championship data and say so. Re-import them with
`dashboard.historical`, or delete the `dashboard/recordings/archive-*.jsonl` file and
load the session again from **Change session**. This is display only and never feeds the model.

### Timing tower and race control

The overall fastest best lap is highlighted in purple. The race-control panel colours
messages by importance: red for safety cars, red and chequered flags, and penalties;
amber for yellow and black-and-white flags, incidents, investigations and marshals on
track; everything else (blue flags, deleted lap times, track clear, steward decisions with
no further action) is routine. **Important only** hides the routine messages; that choice
is remembered in the browser. The browser tab title shows the lap, the leader and any
SC, VSC, yellow or red flag, e.g. `L23/62 · VER leads · SC · Pitwall`.

### Recordings and controls

Live mode writes received subscribed messages to ignored timestamped JSONL files
under `dashboard/recordings/live-*.jsonl`. Each line contains `at` (receipt Unix
seconds), `topic`, `data`, and optional upstream `timestamp`. Initial subscription
snapshots are recorded too. Replay sorts by receipt time (stable for ties), then
feeds the same reducer. Choose a local recording at backend startup:

```bash
F1_MODE=replay F1_RECORDING=dashboard/recordings/live-smoke.jsonl \
  ./.venv/bin/uvicorn dashboard.app:app --host 127.0.0.1 --port 8000
```

Without `F1_RECORDING`, `npm run dev` points Historical at the most recent archived
Grand Prix **Race** (sprints are skipped; a race counts as archived an hour after it
ends, and in January the previous season's last race is used). It runs
`./.venv/bin/python -m dashboard.historical --latest-race`, which imports the race to
`dashboard/recordings/archive-<year>-<event>-<session>-<key>.jsonl` if it is missing,
reusing `cache/historical/` and downloading only what is missing. A race file is
about 30 MB and gitignored; the first import of a new race takes a while. The current
season's archive index is refetched on each start (falling back to the cached copy
offline); earlier seasons stay cached. If the import fails (e.g. offline on a fresh
clone), the launcher prints a warning and the backend falls back to the bundled
`demo.jsonl`, a two-minute, six-driver **Demo replay** with synthetic values.

**Change session** (in the replay bar, or beside the mode switch in Live) opens a
Year / Event / Session picker covering every session in F1's archive index from 2018
to the current season: practice, qualifying, sprint qualifying, sprints, races and
testing days. Sessions that ended less than an hour ago are disabled ("Not archived
yet"); ones already imported are marked "· downloaded" and load without a download.
**Load** imports the session if needed (progress shows in the panel), then replays
it for all tabs; loading from Live switches to Historical, and toggling Live and back
returns to the picked session. An import error leaves the current replay running. The
choice is not persisted across restarts. Predictions stay hidden on any session other
than the predicted one. Reconstructed archive recordings open at lights out (the
first `SessionStatus` `Started`) with all earlier timing already applied, and
Restart returns there. The progress bar stays on the recording clock; click or drag it
(or focus it and use the arrow keys) to jump to any point. A jump rebuilds the timing
state from the start of the recording up to that point, as Restart does. Keyboard
shortcuts: **Space** pauses or resumes, **R** restarts, **1**/**2**/**5** set the speed
(ignored while a control has focus). Pause/resume, restart, seek and 1×/2×/5× speed
controls apply to all connected tabs.
At the end, use Restart to play again. The browser picks archive sessions by
year and numeric session key only; it cannot select arbitrary filesystem paths.

- `GET /api/state`: session, drivers, matching predictions, messages, weather,
  track/lap status, connection freshness, replay state and `map_id`.
- `/ws`: pushes the same complete snapshot format once per second.
- `GET /api/track-map`: `session_identity`, `geometry_id`, availability/reason,
  coordinate system, ordered outline, bounds, rotation, attribution and provenance.
- `/ws/positions`: at most five snapshots per second, with `session_identity`, reset
  `generation`, increasing `sequence`, availability/reason, `presentation_clock`,
  connection/replay state, per-driver age and samples grouped by racing number.
  Samples retain x/y/z, upstream status, source UTC epoch seconds and presentation
  seconds (receipt time live; recording offsets during replay). Both WebSockets use
  the same localhost origin restrictions and one shared upstream connection.
- `POST /api/replay/control`: `{"action":"pause"}`, `{"action":"resume"}`,
  `{"action":"restart"}`, `{"action":"speed","speed":2}`, or
  `{"action":"seek","position":1800}` (recording seconds, clamped to the recording).
  Returns 409 in live mode.
- `GET /api/archive?year=2026`: `years` (2018 to the current year), `year`, and
  `events` in index order, each with `sessions` (`key`, `name`, `type`, `start_utc`,
  `available`, `cached`). 422 for an out-of-range year; 502 if the index can't be
  fetched and isn't cached.
- `POST /api/archive/load` `{"year":2026,"key":11731}`: 202 with the import job
  (`id`, `status`, `year`, `key`, `label`, `error`); 422 for an unknown or not yet
  archived session; 409 while another import runs. Progress and errors arrive in the
  snapshot's `archive` field.

### Dashboard verification

```bash
./.venv/bin/python -m unittest discover -s tests -v
(cd frontend && npm test && npm run build)
./.venv/bin/python -m dashboard.smoke --seconds 45
```

On October 4, 2026 at approximately 09:54 UTC, an unauthenticated active-session
smoke test completed negotiation and WebSocket subscription, received all nine
subscribed topics, and received 158 TimingData messages with 22 timing lines/drivers.
The provider identified the Bahrain GP at Kuala Lumpur, session 11731, as Started.
At the end of the 25-second test, receipt age was 0.28 seconds and the latest
upstream timing timestamp was about 2.36 seconds old. This verifies free reception
for that session; future upstream availability is not guaranteed. Run the smoke
command during a session to verify current access. The UI verifies the current
connection when timestamped timing arrives for a session marked Started.

### Track map behavior and verification

The SVG map sits above the timing tower. Click a marker or driver button, or focus
it and press Enter/Space, to select the same driver in both views. Marker colors
come from DriverList; labels fall back to racing numbers. A shared rotation and
Y-axis flip preserve aspect ratio and measured coordinates, including OffTrack
samples. OffTrack does not imply a pit-lane visit. Obvious coordinate-frame
mismatches show an unavailable reason; coordinates are never rescaled to fit.

Geometry comes from [MultiViewer](https://api.multiviewer.app), at
`/api/v1/circuits/{circuit_key}/{year}`. The backend uses a 10-second timeout and
validates circuit, response year, physical venue, finite outline and rotation.
Exact-year validated responses are cached in ignored `cache/track-maps/`. Event
names cannot select a circuit: Kuala Lumpur/Sepang metadata must not select Sakhir.
When MultiViewer answers **404** for the circuit (Sepang has no outline for any
year), the backend traces one from this session's own on-track coordinates instead:
each car's path is thinned to a point every 5 m, a lap is a 2–8 km stretch that
returns within 30 m of its start, and the median-length lap of at least three cars
becomes the outline, so a lap through the pit lane is not chosen. It is labelled
**Traced from {year} car coordinates**. Until three cars have lapped, the map says it
is tracing and the frontend asks again every 3 seconds. Another circuit or a
different venue's outline is never substituted, and any other incompatible or
failed response still shows **Track map unavailable**. No FastF1 race session is
loaded. Responses to obsolete session requests are discarded.

The independent position buffer retains ten seconds, at most 300 samples per driver,
plus a final held coordinate for stale/hide handling. Duplicate and late samples
are discarded. The decoder supports compressed initial snapshots and updates using
the [FastF1 documented source format](https://github.com/theOehrly/Fast-F1/blob/master/fastf1/_api.py)
without importing private APIs. Raw packets retain the existing JSONL format.
The display runs one presentation-second behind receipt time and interpolates only
between measured samples no more than two seconds apart. It never extrapolates.
Markers become stale after five seconds and disappear after fifteen. Reduced motion
holds actual samples without interpolation. Disconnect, pause and replay end freeze
the display; restart and seeking clear the buffers. The selected driver is remembered
in the browser (`localStorage`) across restarts, reloads and session changes, and is
highlighted only while that car is in the session. Replay speeds share the timing
clock and never reveal future recording events.

The bundled demo includes deterministic synthetic compressed coordinates and a
matching synthetic outline, clearly labeled and entirely offline. Older recordings
remain usable and show “No position data in this recording.”

On October 4, 2026 at approximately 10:19 UTC, the extended 20-second live smoke
check connected to session 11731 (Kuala Lumpur, circuit key 12), received 22 drivers
and 22 timing lines, and ended with timing source age 2.20 seconds. It received
**zero position samples**. MultiViewer `/api/v1/circuits/12/2026` returned 404.
A separate `/63/2026` probe returned Sakhir data labeled 2022; the implementation
rejects that year mismatch. Therefore live coordinate reception and marker alignment
remain **unverified**, while timing operated with positions unavailable. The smoke
command reports sample counts, driver coverage, source age and geometry availability.

Offline checks cover parsing, freshness, buffers, reconnect fallback, session resets,
geometry validation/cache/failures, WebSocket origins, replay and the synthetic demo.
Frontend tests cover interpolation, coordinate transforms, clocks, stale markers,
reduced motion and linked selection. Desktop and 400px mobile demo layouts were
visually inspected. During an accessible position feed, additionally verify actual
car-to-circuit alignment before relying on the map.

### Historical dashboard replay and diagnosis

Import raw Formula 1 archive streams (requires `curl`), independently of the
prediction notebook:

```bash
./.venv/bin/python -m dashboard.historical --year 2025 \
  --event 'Japanese Grand Prix' --session Race --output cache/suzuka-replay.jsonl
F1_MODE=replay F1_RECORDING=cache/suzuka-replay.jsonl \
  ./.venv/bin/uvicorn dashboard.app:app --host 127.0.0.1 --port 8000
./.venv/bin/python -m dashboard.diagnostics cache/suzuka-replay.jsonl \
  --geometry cache/track-maps/46-2025.json
```

`--latest-race` (no other flags needed) imports the most recent archived Grand Prix
race to `dashboard/recordings/` if missing and prints its path as JSON; `npm run dev`
uses it at startup.

Open the frontend normally. Geometry is cached after the map is first opened;
omit `--geometry` for a coordinates-only offline report. Event and session names
must match the archive index exactly (case insensitive). Downloads are cached in
`cache/historical/`; keep output recordings under ignored `cache/` as well.
Missing HTTP streams are reported; SessionInfo is required. No alternate circuit
or year is substituted. The importer preserves raw compressed Position.z payloads
and uses the archive's common elapsed-time prefixes for **all** topics, following
[FastF1's archive framing implementation](https://github.com/theOehrly/Fast-F1/blob/master/fastf1/_api.py).
Replay passes them through the same decoder and reducer as live mode.

The label **Reconstructed archive replay** distinguishes archive time from live
receipt time: network delays cannot be recovered. Additive `reconstructed` and
`provenance` fields leave existing JSONL recordings compatible. Coordinates use
one source-to-presentation clock offset per session/reconnect, anchored to the
latest sample in the first valid packet. Later delivery delays do not shift old
samples forward. That initial offset is an estimate, not proof of exact live
synchronization. The map retains its one-second interpolation buffer; the timing
tower is updated independently once per second. Physical track order need not
match official race position, especially for lapped cars and pit stops.

The map's expandable diagnostics and `/ws/positions` now report packet/sample
counts, racing-number coverage, missing drivers, rejected entries by reason, and
gaps over five seconds. The offline command also validates geometry metadata and
reports the fraction of on-track samples inside its bounds. Bounds are a coarse
compatibility check, not a proof of exact survey alignment. Malformed driver
entries are isolated; other drivers and timing updates continue normally.

Verification on October 4, 2026:

- The affected October 4 race at Kuala Lumpur (session 11731) has **15,018 archived
  Position.z packets**, with 57,287 decoded samples for each of 22 racing numbers,
  plus IDs 241/242/243. The two local live recordings still contain zero coordinate
  packets. This establishes archive availability, not live subscription delivery.
  Its exact MultiViewer geometry endpoint `/12/2026` returned 404 (as do `/12/2025`
  and `/12/2017`). With the traced fallback, by lights out all 22 cars have closed a
  pre-race lap of 5.54–5.60 km. The median lap gives a 479-point outline, and the
  Historical map shows all 22 cars on it.
- Searching backward through the 2026 and 2025 archive indexes found the newest
  exact-year geometry at **Suzuka, April 6, 2025**, circuit 46. Recent endpoints
  often returned older geometry (for example `/144/2026` returned year 2022);
  strict validation rejected these responses rather than using them.
- The complete Suzuka replay processed **8,266 coordinate packets and 640,980
  samples across all 20 drivers**, with no rejected samples or gaps over five
  seconds (maximum gap 3.260s). All 640,980 on-track samples were within the
  matching geometry bounds plus the existing 10% margin.
- Chrome desktop and 400px responsive inspection used a reconstructed excerpt
  of normalized replay seconds **3598–3630**, ending on lap 3. All 20 markers
  were present on matching geometry. Selecting Hamilton also selected his timing
  row and displayed official **P8**, without changing his measured coordinates.
  Closely grouped labels overlap, particularly on mobile; keyboard/tower
  selection remains available. This verifies general historical rendering, not
  the exact reported Sepang failure.
- Failing regression cases reproduced per-packet clock shifting (a sample at
  source +1s arriving at replay 13s incorrectly appeared at 13s instead of 11s)
  and a malformed driver's entry dropping other valid cars. Both are fixed.
  Synthetic overtake/lapped-car tests preserve coordinates while official
  standings change. No historical overtake is claimed from the inspected excerpt.

The small attributed fixture in `tests/fixtures/` contains three original
compressed packets and explicitly reconstructed starting snapshots. Full archive
downloads and geometry probes remain outside Git. Prediction training, notebook
outputs and reported model metrics are unchanged by this work.
