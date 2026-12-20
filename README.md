# Adaptive demand forecasting on streaming sales data

Live demo: https://aranya2801.github.io/Adaptive-Demand-Forecasting-using-Real-Time-Sales-Data-and-Machine-Learning/

A forecasting model for daily store sales is usually trained once and then
left alone, while the sales behind it keep changing: a competitor opens next
door, promotions stop working, a shock hits every store at once. This project
replays two years of daily sales one day at a time and measures what each way
of keeping a model up to date actually buys you, in accuracy and in refits.

The setup:

- 40 stores, 7-day-ahead forecasts (1 and 14 days also reported), evaluated
  prequentially: on each day the models see only what had been revealed by then.
- Strategies compared: a LightGBM model fit once, refit every 30 days, refit
  when a Page-Hinkley test on its own errors fires, a per-store online
  recursive least squares model, and a discounted Hedge ensemble of the last two.
- Data with planted drift (level shifts, weekday pattern drift, promotion
  decay, one global shock), so recovery after each event can be measured, plus
  a loader and runner for the Rossmann Kaggle data.
- An oracle that knows the true expected sales gives the noise floor, so the
  numbers say how much of the avoidable error each method removes.

![Error over time](results/figures/timeline_seed0.png)

## Results

7-day-ahead, mean over 5 simulator seeds (std in brackets). WAPE is total
absolute error divided by total sales. MASE is relative to the weekly
seasonal naive forecast in the training year.

| Strategy | WAPE | MASE | Refits in 2 years | Fit + update time (s) |
|---|---|---|---|---|
| Seasonal naive (same weekday last week) | 0.216 (0.0039) | 0.98 | 0 | 0.1 |
| Same-weekday mean, last 4 weeks | 0.178 (0.0028) | 0.81 | 0 | 0.1 |
| GBM, fit once | 0.134 (0.0039) | 0.61 | 0 | 2.2 |
| Online RLS, per store | 0.122 (0.0004) | 0.56 | 0 | 1.0 |
| GBM, refit on drift alarm | 0.121 (0.0019) | 0.55 | 5.4 | 6.0 |
| GBM, refit on drift + bias correction | 0.120 (0.0011) | 0.55 | 5.4 | 6.0 |
| GBM, refit every 30 days | 0.118 (0.0012) | 0.54 | 24 | 18.4 |
| Adaptive ensemble (GBM-drift + RLS, Hedge) | 0.115 (0.0008) | 0.53 | 5.4 | 7.2 |
| Oracle (true median) | 0.095 | | | |

![Benchmark](results/figures/benchmark_h7.png)

WAPE by horizon (5 seeds):

| Strategy | h=1 | h=7 | h=14 |
|---|---|---|---|
| GBM, fit once | 0.129 | 0.134 | 0.144 |
| GBM, refit every 30 days | 0.115 | 0.118 | 0.125 |
| GBM, refit on drift alarm | 0.117 | 0.121 | 0.128 |
| Online RLS | 0.116 | 0.122 | 0.129 |
| Adaptive ensemble | 0.111 | 0.115 | 0.122 |

All numbers come from `results/benchmark_summary.csv`, which
`scripts/run_benchmark.py` writes.

## What I found

1. A model that is never refit loses a lot. Over two years the static GBM's
   error above the noise floor is 0.039 WAPE and the ensemble's is 0.020, so
   keeping the model current removes about half of the avoidable error.

2. The ensemble beat every other strategy on all 15 seed and horizon
   combinations, including monthly refits, while refitting the GBM only about
   5 times instead of 24. Its two members fail in different places. RLS
   recovers from a store-level shift in about four weeks but has no Christmas
   features, so its December WAPE jumps to 0.178 (0.116 the rest of the year,
   seed 0). The GBM handles holidays (0.129 in December) but is slow to follow
   a single store. The Hedge weights move
   to whichever is doing better at the time (below).

   ![Ensemble weights](results/figures/ensemble_weights.png)

3. Drift-triggered refits were no better than a fixed schedule with the same
   number of refits. I expected the opposite. With the alarm threshold swept on
   the validation seeds, the Page-Hinkley curve sits on or slightly above the
   periodic curve everywhere. With 40 stores and random event dates, something
   is always drifting somewhere, so "refit every N days" ends up close to
   "refit when something drifts". The detector still earns its place inside
   the ensemble, where it keeps the GBM member fresh for a quarter of the cost
   of monthly refits.

   ![Refit cost](results/figures/retrain_cost.png)

4. Recovery after a store-level shift is where the strategies differ most. In
   the 8 weeks after a shift, WAPE on the affected stores is 0.222 for the
   static GBM, 0.193 with monthly refits, 0.171 for RLS and 0.173 for the
   ensemble (all were around 0.11 before). Refitting a global model does not
   help one store much because that store is 1 of 40 in the training data.

   ![Recovery curves](results/figures/recovery_curves.png)

5. Shocks come back a year later. The bump in mid-2023 in the first figure is
   exactly one year after the global shock: the 364-day lag feature replays
   it. In the four weeks after the anniversary, dropping `lag_364` cuts the
   drift GBM's WAPE from 0.165 to 0.140 (seed 0) and from 0.158 to 0.131
   (seed 1). Over the whole two years it makes no visible difference, which
   is why it is easy to miss. Retail forecasters ran into the same thing a
   year after the first COVID lockdowns.

6. Some things did not help (numbers on the validation seeds unless noted):
   - Online bias correction: a per-store moving average of recent residuals
     is the best single trick right after a level shift (0.161 vs 0.203 on the
     test seeds) but costs accuracy at h=14 and does nothing for the ensemble
     (0.1155 vs 0.1153).
   - Training on log sales minus the 28-day level, which I thought would make
     the GBM follow level shifts on its own: 0.133 vs 0.134 for the static
     model, and slightly worse with refits. The raw model already has rolling means
     as features.
   - Recency weighting of training rows (90-day half-life) was a little
     worse than plain monthly refits (0.120 vs 0.118).
   - Hedge without discounting (gamma = 1) is clearly worse (0.118 vs 0.115):
     the weights have to be able to move back.

Example of one store losing a third of its sales overnight:

![Example](results/figures/example_level_shift.png)

## How the evaluation works

On day r every model has seen sales up to r and forecasts day r + h. When
day r + 1 is revealed, online models update, old forecasts are scored, drift
detectors get the new errors, and a model may refit on data up to that day.
No forecast ever uses information from after it was made; two tests
(`test_no_future_leak`, `test_no_lookahead`) check this.

All settings (Hedge eta and gamma, ensemble members, RLS forgetting factor,
drift threshold, GBM target) were chosen on simulator seeds 100-102. The
results above are on seeds 0-4, which were not used for any choice. Some of my
first guesses lost on the validation seeds and were changed; they are listed
in [docs/methodology.md](docs/methodology.md) along with the full protocol,
the simulator, the features and the references.

## Running it

Python 3.10+.

```bash
pip install -r requirements.txt
pytest -q                                   # 24 tests, ~15 s

python scripts/run_benchmark.py             # 5 seeds x 3 horizons, ~20 min on 2 cores
python scripts/run_ablations.py             # validation seeds, ~30 min
python scripts/make_figures.py

python scripts/run_benchmark.py --seeds 0 --horizons 7   # one run, ~1 min
```

Settings live in `configs/default.yaml`.

The [live demo](https://aranya2801.github.io/Adaptive-Demand-Forecasting-using-Real-Time-Sales-Data-and-Machine-Learning/) replays the seed 0 run day by day: pick a store, watch the
forecasts drift after a planted event, and see the running WAPE of every strategy.
It is a static page (`docs/index.html`) reading `docs/demo.json`, which
`python scripts/export_demo.py` writes from `results/` after a benchmark run.

On real data (Rossmann needs a Kaggle login, so it is not downloaded for you):

```bash
python scripts/run_rossmann.py --path data/rossmann/train.csv --stores 100
```

Any CSV with a date, a series id and a sales column works through
`adf.data.loaders.load_csv`; transactions are summed to daily totals.

Using the pieces directly:

```python
from adf.data.simulate import simulate, SimConfig
from adf.experiment import evaluate

sim = simulate(SimConfig(n_stores=20, seed=1))
table, run = evaluate(sim.sales.assign(open=1), h=7, test_start="2022-01-01")
print(table[["WAPE", "MASE", "retrains"]])
```

## Layout

```
adf/
  data/simulate.py     sales simulator with planted drift events
  data/loaders.py      Rossmann and generic CSV loaders
  features.py          lag / rolling / calendar features, shifted by the horizon
  models/baselines.py  seasonal naive, same-weekday mean
  models/gbm.py        global LightGBM model
  models/online.py     per-store recursive least squares with forgetting
  drift.py             Page-Hinkley (vectorised over stores), simplified ADWIN
  stream.py            day-by-day replay, update policies, Hedge ensemble
  metrics.py           WAPE, MAE, RMSE, sMAPE, MASE
  experiment.py        the strategy line-up used in the benchmark
scripts/               benchmark, ablations, figures, Rossmann runner
docs/index.html        static replay page for GitHub Pages (data in docs/demo.json)
configs/default.yaml
results/               CSVs and figures from the runs above
docs/methodology.md
tests/
```

## Limitations

- The headline numbers are on simulated data. The simulator includes the kinds
  of drift that hurt retail forecasts, but it is a simplification. I have not
  yet put Rossmann numbers in this README; the script to produce them is
  included.
- Point forecasts only. Inventory decisions need quantiles, which LightGBM
  and the Hedge combination could both produce; that is the next thing I want
  to add.
- Promotions and holidays are assumed known in advance.
- "Real time" here means the models are updated after every day of data in a
  replay loop. Hooking `observe()` and `predict()` up to a message queue is
  straightforward but not part of this repo.

## License

MIT
