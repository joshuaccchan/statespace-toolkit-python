"""your_data - compare the volatility forecasts of the six models on your own series

Estimates the models in `models` (the EWMA of RiskMetrics and the stochastic volatility models
SV, SV-t, SV-RW, SV-RW-t and SV-MA) on all the returns up to each of the last nfc days, or on the
last W returns before each, with the priors of build.py, and scores their forecasts of the next
day's return by the sum of log predictive likelihoods, and the forecasts of its variance by QLIKE
and the mean squared error against the squared return. With latest = True each model also
forecasts the day after the last one. The defaults use the tutorial's dollar-euro rate and take
about a minute; their chains and forecast window are far too short for the numbers on the page,
which come from build.py. The report goes to outdir, the temporary directory by default.

The series is a daily price or exchange rate, from which the script takes 100 times the log
change (kind = 'price'), or a daily return in percent (kind = 'return'), the scale the priors are
set for, in one column of a csv file with a date column. Rows without a value, such as holidays,
are dropped; a series with fewer than 200 returns before the first origin (or W, if W is finite),
a constant series, a price that is not positive and dates that are not increasing or not daily
stop the script.
"""

import datetime
import json
import os
import platform
import sys
import tempfile

# one BLAS thread, set before NumPy loads
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402

import statespace_toolkit as ssm  # noqa: E402

TDIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(TDIR))
sys.path.insert(0, TDIR)
from sv_helpers import fc_origin  # noqa: E402

# ---- settings ----
file = os.path.join(REPO, 'data', 'USDEUR_daily.csv')
col = 'USD_EUR'                    # the series, by name
datecol = 'observation_date'
kind = 'price'                     # 'price': 100 times the log change; 'return': as it is
models = ['EWMA', 'SV', 'SV-t', 'SV-RW', 'SV-RW-t', 'SV-MA']   # delete one to leave it out
W = np.inf                         # estimation window: np.inf for every return up to the origin
nfc = 6                            # origins: the last nfc days with a return after them
nsim, burnin = 400, 200            # draws per model and origin
seed = 1
latest = True                      # also forecast the day after the last one
outdir = tempfile.gettempdir()     # where the report goes; '' for none

# ---- data ----
tbl = pd.read_csv(file, float_precision='round_trip')
x = tbl[col].to_numpy(dtype=float)
dates = pd.to_datetime(tbl[datecol]).to_numpy().astype('datetime64[D]')
keep = ~np.isnan(x)
x, dates = x[keep], dates[keep]
assert np.all(np.diff(dates) > np.timedelta64(0, 'D')), 'your_data: the dates are not increasing'
if kind == 'price':
    assert np.all(x > 0), f'your_data: {col} has values that are not positive'
    y, dates = 100 * np.diff(np.log(x)), dates[1:]
elif kind == 'return':
    y = x
else:
    raise ValueError("your_data: kind must be 'price' or 'return'")
T = y.size
assert T - nfc >= min(W, 200) and np.std(y, ddof=1) > 0, \
    f'your_data: {col} is too short or constant'
assert np.median(np.diff(dates).astype(float)) <= 3, 'your_data: the dates are not daily'
wl = 'all returns up to each origin' if np.isinf(W) else f'the last {W} returns'
print(f'\n{col}, {dates[0]} to {dates[-1]}, T = {T} returns; forecasts from {nfc} origins, '
      f'estimated on {wl}')

# ---- recursive forecasts ----
orig = np.arange(T - nfc, T)       # the forecast of y[t] is made from y[:t]
fc = dict(nsim=nsim, burnin=burnin)
nm = len(models)
yy = y[orig]
res = np.zeros((nm, 3))            # [LPL QLIKE MSE] by model
for k in range(nm):
    r = np.array([fc_origin(y, t, W, models[k], fc, seed + 10000 * k + t) for t in orig])
    f2 = r[:, 1] + r[:, 0]**2      # the forecast of the squared return
    res[k] = [np.sum(r[:, 2]), np.mean(np.log(f2) + yy**2 / f2), np.mean((yy**2 - f2)**2)]
print('\n| Model | log predictive likelihood | QLIKE | MSE |\n|---|---|---|---|')
for k in range(nm):
    print(f'| {models[k]} | {res[k, 0]:.1f} | {res[k, 1]:.3f} | {res[k, 2]:.3f} |')
print(f'{orig.size} one-day-ahead forecasts; QLIKE is log(f) + y^2/f for the forecast f of y^2')

# ---- the forecast from the last day ----
nxt = np.full((nm, 4), np.nan)     # [mean volatility lower_90 upper_90] by model
if latest:
    print(f"\nThe day after {dates[-1]}, from {wl.replace('each origin', 'the last day')}:")
    print('| Model | mean | volatility | 90% interval |\n|---|---|---|---|')
    for k in range(nm):
        r = fc_origin(y, T, W, models[k], fc, seed + 10000 * k + T)
        nxt[k] = [r[0], np.sqrt(r[1]), r[4], r[5]]
        print(f'| {models[k]} | {nxt[k, 0]:.3f} | {nxt[k, 1]:.3f} | '
              f'({nxt[k, 2]:.3f}, {nxt[k, 3]:.3f}) |')

# ---- the report ----
if outdir:
    os.makedirs(outdir, exist_ok=True)
    report = pd.DataFrame(np.c_[res, nxt], columns=[
        'log_predictive_likelihood', 'qlike', 'mse', 'next_mean', 'next_volatility',
        'next_lower_90', 'next_upper_90'])
    report.insert(0, 'model', models)
    meta = dict(file=file, column=col, kind=kind, first=str(dates[0]), last=str(dates[-1]), T=T,
                window='Inf' if np.isinf(W) else int(W), origins=[str(d) for d in dates[orig - 1]],
                nsim=nsim, burnin=burnin, seed=seed, latest=latest,
                run_time=f'{datetime.datetime.now():%Y-%m-%d %H:%M}',
                python_version=platform.python_version(), numpy_version=np.__version__,
                scipy_version=scipy.__version__, statespace_toolkit_version=ssm.__version__)
    fcsv = os.path.join(outdir, 'sv_volatility_report.csv')
    report.to_csv(fcsv, index=False)
    with open(os.path.join(outdir, 'sv_volatility_report.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f'\nreport written to {fcsv} and .json')
