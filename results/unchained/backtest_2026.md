# UNCHAINED RaceWeek: walk-forward backtest

Each fold fits on the Grands Prix before the target's lock, chooses picks without the target's qualifying or race, and scores them with the game's rules. 16 folds. The baseline reads its picks off the championship tables before the race.

| Race | Training races | Model | Baseline | Model expected |
|---|---:|---:|---:|---:|
| Canadian Grand Prix | 4 | 17 | 22 | 47.5 |
| Monaco Grand Prix | 5 | 45 | 44 | 42.7 |
| Barcelona Grand Prix | 6 | 35 | 23 | 39.9 |
| Austrian Grand Prix | 7 | 47 | 50 | 41.0 |
| British Grand Prix | 8 | 22 | 37 | 41.6 |
| Belgian Grand Prix | 9 | 43 | 34 | 39.1 |
| Hungarian Grand Prix | 10 | 39 | 31 | 37.1 |
| Dutch Grand Prix | 11 | 60 | 45 | 41.1 |
| Italian Grand Prix | 12 | 51 | 44 | 39.9 |
| Spanish Grand Prix | 13 | 41 | 38 | 41.6 |
| Azerbaijan Grand Prix | 14 | 50 | 15 | 41.8 |
| Bahrain Grand Prix | 15 | 35 | 34 | 37.6 |
| Singapore Grand Prix | 16 | 47 | 23 | 40.6 |
| United States Grand Prix | 17 | 21 | 21 | 37.0 |
| Mexico City Grand Prix | 18 | 38 | 10 | 38.6 |
| São Paulo Grand Prix | 19 | 48 | 35 | 37.6 |
| **Total** | | **639** | **506** | |
| **Mean** | | **39.9** | **31.6** | **40.3** |

Mean difference (model − baseline): +8.3 points per race, 95% bootstrap interval +2.6 to +14.6. The model scored more in 12 races and fewer in 3.

| Category | Model | Baseline |
|---|---:|---:|
| Top 5 | 265 | 210 |
| Pole position | 30 | 24 |
| Fastest lap | 30 | 30 |
| Biggest gainer | 0 | 20 |
| Biggest loser | 0 | 10 |
| Lap 1 shaker | 21 | 7 |
| Q1 basement | 63 | 28 |
| Constructors P1-P3 | 68 | 62 |
| Fastest pit stop | 16 | 16 |
| Efficient duo | 60 | 45 |
| Caddy vs Audi | 62 | 45 |
| First DNF (team) | 8 | -2 |
| Clean sweep bonus | 10 | 5 |
| Grid oracle bonus | 6 | 6 |
| Pit-wall master bonus | 0 | 0 |

## Rule readings

- Constructor P1-P3 are the teams ranked by points scored in that Grand Prix, ties broken by the best finishing position.
- Efficient duo pays a flat 15 to the team with the smallest gap in finishing positions (the page reads "15 — GAP"); a team with a retired car has a gap of 20.
- A first-DNF pick in a race without a retirement is a miss (-2); a voided card pays 0.
- Ties (biggest gainer or loser, opening-lap overtakes, pit stop, efficient duo) pay every tied pick.
- On a sprint weekend picks lock at the earlier of Sprint Qualifying and Qualifying, and the picks are for the Grand Prix.
- The grid is the qualifying order: grid penalties are not modelled.
- The entry list is the latest earlier race's: after a one-race stand-in, the stand-in is assumed to race again and the regular driver cannot be picked.
