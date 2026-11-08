# DHL Fastest Pit Stop prediction: 2026 São Paulo Grand Prix

Target: São Paulo Grand Prix (round 20), race start 2026-11-08 17:00 UTC.
Made at 2026-11-08 07:51 UTC from DHL's top-10 stops of the 19 earlier Grands Prix of 2026. The target race's stops are never used.

## Prediction

Team odds of the fastest stop. **censored_normal** leads (see "Model choice"); the other columns are shown because picking the leader on the same folds that score it flatters it a little.

| Team | **censored_normal** | catboost | recent_win_share |
|---|---:|---:|---:|
| Mercedes | 25.0% | 9.2% | 16.0% |
| Red Bull Racing | 20.9% | 10.8% | 12.6% |
| Audi | 13.2% | 14.9% | 10.3% |
| Racing Bulls | 11.2% | 18.3% | 11.8% |
| Williams | 9.7% | 27.6% | 9.6% |
| Ferrari | 8.2% | 9.8% | 9.3% |
| McLaren | 7.3% | 5.7% | 11.0% |
| Aston Martin | 2.4% | 1.2% | 4.8% |
| Alpine | 1.9% | 0.9% | 4.8% |
| Haas F1 Team | 0.2% | 0.8% | 4.8% |
| Cadillac | 0.0% | 0.7% | 4.8% |

Predicted winning time: **2.17 s** (80% range 1.86–2.46 s), from censored_normal.

## Training races

1. Australian Grand Prix (2026-03-08 04:00 UTC): Mercedes 2.17 s
2. Chinese Grand Prix (2026-03-15 07:00 UTC): Ferrari 2.29 s
3. Japanese Grand Prix (2026-03-29 05:00 UTC): Ferrari 2.00 s
4. Miami Grand Prix (2026-05-03 17:00 UTC): Racing Bulls 2.08 s
5. Canadian Grand Prix (2026-05-24 20:00 UTC): Racing Bulls 2.20 s
6. Monaco Grand Prix (2026-06-07 13:00 UTC): Mercedes 2.17 s
7. Barcelona Grand Prix (2026-06-14 13:00 UTC): McLaren 2.13 s
8. Austrian Grand Prix (2026-06-28 13:00 UTC): Racing Bulls 2.03 s
9. British Grand Prix (2026-07-05 14:00 UTC): Mercedes 2.18 s
10. Belgian Grand Prix (2026-07-19 13:00 UTC): Ferrari 2.30 s
11. Hungarian Grand Prix (2026-07-26 13:00 UTC): Racing Bulls 1.99 s
12. Dutch Grand Prix (2026-08-23 13:00 UTC): Audi 2.30 s
13. Italian Grand Prix (2026-09-06 13:00 UTC): Audi 2.44 s
14. Spanish Grand Prix (2026-09-13 13:00 UTC): Mercedes 2.14 s
15. Azerbaijan Grand Prix (2026-09-26 11:00 UTC): Mercedes 2.33 s
16. Bahrain Grand Prix (2026-10-04 07:00 UTC): Red Bull Racing 2.09 s
17. Singapore Grand Prix (2026-10-11 12:00 UTC): Red Bull Racing 2.20 s
18. United States Grand Prix (2026-10-25 20:00 UTC): McLaren 2.11 s
19. Mexico City Grand Prix (2026-11-01 20:00 UTC): Williams 2.11 s

## Walk-forward validation

Each fold trains on the races before it (by race start) and predicts the next one: races 5–19, 15 folds. With so few folds every number is noisy. Lower is better for log loss, Brier and winner rank.

| Model | Folds | Log loss | Brier | Top-1 | Winner rank |
|---|---:|---:|---:|---:|---:|
| uniform | 15 | 2.398 | 0.909 | 9.1% | 6.00 |
| win_share | 15 | 2.328 | 0.903 | 7.8% | 4.53 |
| recent_win_share | 15 | 2.297 | 0.896 | 20.0% | 4.27 |
| **censored_normal** | 15 | 1.937 | 0.845 | 26.7% | 3.53 |
| catboost | 15 | 2.741 | 1.070 | 6.7% | 4.23 |

| Winning time | Folds | MAE | In 80% range |
|---|---:|---:|---:|
| censored_normal | 15 | 0.094 s | 93.3% |
| median of earlier winning times | 15 | 0.095 s | 60.0% |

## Model choice

Rule fixed before running: the lower mean log loss of censored_normal and catboost leads, if it also beats recent_win_share; otherwise the best baseline leads.

censored_normal has the lower mean log loss of the two models (1.937 vs catboost 2.741) and beats recent_win_share (2.297).

## Half-life sensitivity

Mean log loss by recency half-life (races). For information only: the prediction always uses 8, fixed up front.

| Half-life | Folds | recent_win_share | censored_normal | catboost |
|---|---:|---:|---:|---:|
| 4 | 15 | 2.291 | 1.952 | 2.654 |
| 8 | 15 | 2.297 | 1.937 | 2.741 |
| ∞ (no decay) | 15 | 2.328 | 1.941 | 2.635 |

## Limits

- DHL lists only the top 10 stops of each race, so a missing team is only known to be slower than the cut-off; censored_normal treats it that way.
- The model assumes a typical race. It cannot know the number of stops, rain, safety-car timing or double stacks.
- There is no São Paulo history: the race offset is drawn from the spread of earlier races.
- The normal noise is symmetric, but stop times have a hard floor and a long slow tail, so the low end of the time range is likely too low. Check the "In 80% range" column above before trusting the range.
- Best stops slower than 3.0 s count only as "slower than 3.0 s" in censored_normal (Monza listed bests up to 6.9 s).
