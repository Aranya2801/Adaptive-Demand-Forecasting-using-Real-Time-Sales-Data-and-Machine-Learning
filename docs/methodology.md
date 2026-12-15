# Methodology

Notes on how the experiments are set up and why. The README has the results.

## Problem

Daily sales for N stores. On day r we know every store's sales up to r, plus the
promotion and holiday calendar for the coming days, and we must forecast
sales on day r + h. Then time moves on, day r + 1 is revealed, and so on. The
question is what to do with the model as the data keeps arriving and the
process behind it changes.

## Evaluation protocol

Prequential (test-then-train) replay, as in Gama et al. (2013). The first
365 days are the initial training window. The remaining 730 days are replayed
one at a time. For target day t:

1. Day r = t - h has just been revealed. Each strategy gets those rows: online
   models update, forecasts made earlier for day r are scored against the
   truth, drift detectors get the new errors, and a strategy may retrain on
   rows with date <= r.
2. Each strategy forecasts day t.

Every forecast is therefore a true out-of-sample h-step-ahead forecast made
with information available at the time. Two tests guard this:
`test_no_future_leak` (features) and `test_no_lookahead` (the replay loop).

Features are computed once for the whole series. This is safe because every
sales-derived feature is shifted by at least h days; the test changes future
sales and checks that no earlier feature row moves.

## Data

### Simulator (`adf/data/simulate.py`)

Public retail datasets have drift, but nobody labels it. To measure recovery
after a change, the change dates have to be known, so the main benchmark uses
a simulator with planted events. Sales are multiplicative:

    sales = level(t) x weekday(t) x season(t) x promo_lift^promo x holiday x shock(t) x noise

with log-normal noise (sigma = 0.12). Store parameters are drawn at random
(base level log-normal around 5,000/day, yearly growth N(4%, 5%), promo lift
U(1.25, 1.6)). After the 365-day burn-in the simulator plants:

| Event | Stores | What changes |
|---|---|---|
| level_shift | 35% | sales move -20% to -40% (70% of cases) or +20% to +40% overnight |
| weekly_drift | 25% | weekend share rises by 35% over 120 days |
| promo_change | 25% | promotion lift falls to 10-40% of its old value |
| global_shock | all | -35% on one day, recovers with a 25-day time constant |

Because the simulator knows the noise-free expected sales, we can also score
an oracle that forecasts the median of the true distribution. Its WAPE (about
0.095) is the floor no forecaster can beat on average, so results can be read
as "how much of the avoidable error is left".

### Real data

`adf/data/loaders.py` reads Rossmann `train.csv` and any generic
(date, id, sales) CSV. Rossmann stores with long gaps (the 2014 refits) are
dropped; closed days stay in the grid with a missing target and are never
scored. `scripts/run_rossmann.py` runs the full line-up.

## Features (`adf/features.py`)

All on log1p(sales), for horizon h:

- lags h, 7, 14, 21, 28, 364 (those >= h) and the closest same-weekday lag
- rolling mean over 7, 28 and 91 days and rolling std over 28 days, of the
  series shifted by h
- `level_gap` = rolling 7 minus rolling 91, a cheap "something changed" signal
- mean of the last four allowed same-weekday values
- calendar: weekday, month, day of month, sin/cos day of year
- promo and holiday flags for the day, the day before and the day after
- store id (categorical in LightGBM)

## Models

Seasonal naive and same-weekday mean are the baselines.

GBM is one global LightGBM model for all stores (300 trees, 31 leaves,
learning rate 0.07) trained on log sales. There is also a `target="level"`
option that predicts log sales minus the 28-day rolling level and adds the
level back afterwards. I expected it to follow level shifts without
refitting; the ablation shows it makes almost no difference, so the default is
the plain target.

Online RLS is one linear model per store on top of its 28-day level, updated
every day by recursive least squares with forgetting factor lambda. Its
memory is about 1 / (1 - lambda) days. All stores are updated in one
vectorised step.

## Update policies

- static: fit once on the first year.
- periodic: refit every 30 days on the last 730 days.
- drift: one Page-Hinkley detector per store on the absolute log error of the
  model's own forecasts. A refit happens when at least 2 stores alarmed in the
  last 14 days and at least 21 days passed since the last fit. Monitoring the
  error, not the inputs, means we only react to drift that hurts the forecast.
- bias correction: an exponentially weighted mean (alpha = 0.1) of each store's
  recent residuals is added to the forecast.

## Adaptive ensemble

Discounted Hedge (exponentially weighted average forecaster; Cesa-Bianchi
and Lugosi 2006), run per store:

    L_i <- gamma * L_i + |log error_i|
    w_i proportional to exp(-eta * L_i)

with eta = 2 and gamma = 0.97 (memory about 33 days). The discount lets the
weights move back towards a member that was bad and got better, for example a
GBM right after it refits. Weights used for day t only include losses up to
t - h. Members: GBM with drift refits and the per-store online RLS. They fail
in different ways (a global batch model that is slow to react, a small
per-store model that reacts fast but is noisier), which is what an ensemble
needs.

## Choosing settings

All tuning (Hedge eta and gamma, ensemble members, RLS lambda, GBM target,
drift threshold) was done on simulator seeds 100-102 with
`scripts/run_ablations.py`. The benchmark reports seeds 0-4, which were not
used for any choice. Some first guesses lost on the validation seeds and were
changed: the ensemble first had three members including the same-weekday
mean and a bias-corrected GBM, RLS used lambda = 0.99, and the GBM used the
level target.

## Metrics

WAPE (sum |error| / sum sales) is the headline number. It ranks models the
same way as MAE but can be compared across datasets. We also report MAE,
RMSE, sMAPE and MASE (scaled by the in-sample MAE of the weekly seasonal naive
forecast, per store). Only open days are scored. Everything is averaged over
5 simulator seeds and the std across seeds is shown.

For the event analysis we pool, over all events of one kind and all seeds,
the absolute error and sales of the affected stores at each day offset from
the event, and report WAPE per offset.

## Limits

- The main numbers come from simulated data. The simulator is built to
  include the kinds of drift that matter in retail, but it is still a model of
  the world. The Rossmann script exists so the same code can be checked on
  real sales.
- Promotions and holidays are treated as known in advance, which holds for
  Rossmann but not everywhere.
- Point forecasts only; no prediction intervals yet.
- The replay is single-process. A Kafka or similar consumer would call the
  same `observe`/`predict` methods; that wiring is not part of this repo.

## References

- J. Gama, R. Sebastiao, P. P. Rodrigues. On evaluating stream learning
  algorithms. Machine Learning 90, 317-346 (2013).
- E. S. Page. Continuous inspection schemes. Biometrika 41, 100-115 (1954).
- A. Bifet, R. Gavalda. Learning from time-changing data with adaptive
  windowing. SDM 2007.
- N. Cesa-Bianchi, G. Lugosi. Prediction, Learning, and Games. Cambridge
  University Press (2006).
- S. Makridakis, E. Spiliotis, V. Assimakopoulos. M5 accuracy competition:
  results, findings, and conclusions. International Journal of Forecasting 38,
  1346-1364 (2022).
