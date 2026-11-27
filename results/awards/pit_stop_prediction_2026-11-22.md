# DHL Fastest Pit Stop prediction: 2026 Las Vegas Grand Prix

Target: Las Vegas Grand Prix (round 21), race start 2026-11-22 04:00 UTC.
Made at 2026-11-15 07:31 UTC from DHL's top-10 stops of the 20 earlier Grands Prix of 2026. The target race's stops are never used.

## Prediction

Team odds of the fastest stop. **censored_normal** leads (see "Model choice"); the other columns are shown because picking the leader on the same folds that score it flatters it a little.

| Team | **censored_normal** | catboost | recent_win_share |
|---|---:|---:|---:|
| Mercedes | 22.5% | 16.7% | 14.9% |
| Red Bull Racing | 20.8% | 17.3% | 11.8% |
| Audi | 15.2% | 15.1% | 14.6% |
| Racing Bulls | 12.5% | 17.1% | 11.2% |
| McLaren | 8.5% | 7.9% | 10.4% |
| Williams | 7.8% | 10.4% | 9.2% |
| Ferrari | 7.6% | 11.2% | 8.9% |
| Aston Martin | 3.3% | 1.4% | 4.8% |
| Alpine | 1.6% | 1.6% | 4.8% |
| Haas F1 Team | 0.2% | 0.7% | 4.8% |
| Cadillac | 0.0% | 0.7% | 4.8% |

Predicted winning time: **2.17 s** (80% range 1.87–2.45 s), from censored_normal.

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
20. São Paulo Grand Prix (2026-11-08 17:00 UTC): Audi 2.13 s

## Walk-forward validation

Each fold trains on the races before it (by race start) and predicts the next one: races 5–20, 16 folds. With so few folds every number is noisy. Lower is better for log loss, Brier and winner rank.

| Model | Folds | Log loss | Brier | Top-1 | Winner rank |
|---|---:|---:|---:|---:|---:|
| uniform | 16 | 2.398 | 0.909 | 9.1% | 6.00 |
| win_share | 16 | 2.327 | 0.904 | 7.3% | 4.56 |
| recent_win_share | 16 | 2.295 | 0.896 | 18.8% | 4.31 |
| **censored_normal** | 16 | 1.943 | 0.848 | 25.0% | 3.50 |
| catboost | 16 | 2.573 | 1.020 | 12.5% | 4.06 |

| Winning time | Folds | MAE | In 80% range |
|---|---:|---:|---:|
| censored_normal | 16 | 0.091 s | 93.8% |
| median of earlier winning times | 16 | 0.091 s | 62.5% |

## Model choice

Rule fixed before running: the lower mean log loss of censored_normal and catboost leads, if it also beats recent_win_share; otherwise the best baseline leads.

censored_normal has the lower mean log loss of the two models (1.943 vs catboost 2.573) and beats recent_win_share (2.295).

## Half-life sensitivity

Mean log loss by recency half-life (races). For information only: the prediction always uses 8, fixed up front.

| Half-life | Folds | recent_win_share | censored_normal | catboost |
|---|---:|---:|---:|---:|
| 4 | 16 | 2.294 | 1.957 | 2.629 |
| 8 | 16 | 2.295 | 1.943 | 2.573 |
| ∞ (no decay) | 16 | 2.327 | 1.955 | 2.589 |

## Limits

- DHL lists only the top 10 stops of each race, so a missing team is only known to be slower than the cut-off; censored_normal treats it that way.
- The model assumes a typical race. It cannot know the number of stops, rain, safety-car timing or double stacks.
- The model has no circuit history for the Las Vegas Grand Prix: the race offset is drawn from the spread of earlier races.
- The normal noise is symmetric, but stop times have a hard floor and a long slow tail, so the low end of the time range is likely too low. Check the "In 80% range" column above before trusting the range.
- Best stops slower than 3.0 s count only as "slower than 3.0 s" in censored_normal (Monza listed bests up to 6.9 s).
