"""your_data - compare the seven inflation models on your own series

Estimates the models in `models` (an AR(4), UC, UC-SVgap, UCSV, UC-MA, the bounded trend model of
Chan, Koop and Potter (2013) and M1 of Chan, Clark and Koop (2018)) on one quarterly series, with
the priors of build.py, recursively over the last nfc origins at which the next four quarters are
observed, and scores the forecasts of the average inflation over those four quarters by the root
mean squared forecast error and the sum of log predictive likelihoods. With latest = True each
model also forecasts the average over the four quarters after the last one, from all the data. M1
(CCK) also needs a long-run inflation expectation; with zfile = '' it is left out. The forecasts
run on parallel worker processes. The defaults use the tutorial's quarterly CPI inflation and the
SPF 10-year CPI expectation and take less than a minute; their chains and forecast window are far
too short for the numbers on the page, which come from build.py. The report goes to outdir, the
temporary directory by default.

The series is an inflation rate in annualized percent, the scale the priors are set for, in one
column of a csv file with a date column, one row per quarter. Its first value is the presample of
the bounded model, whose trend lies between 0 and 5. Missing values at either end are dropped; a
missing value inside the sample, a constant series or dates that are not quarterly stop the
script, and so does a new file with zfile still the US SPF expectation. The expectation, in
percent per year, is matched to the series by date; its first quarter is the presample of M1, and
it may start later than the series but must have no gap after that.
"""

import datetime
import json
import multiprocessing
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
from uc_helpers import fc_origin  # noqa: E402

# ---- settings ----
file = os.path.join(REPO, 'data', 'USCPI_quarterly.csv')
col = 'inflation'                  # the series, by name
datecol = 'observation_date'
zfile = os.path.join(REPO, 'data', 'USCPI10_SPF.csv')   # '' to leave out CCK
zcol = 'CPI10'
models = [('AR4', 'AR(4)'),        # delete a row to leave a model out
          ('UC', 'UC'),
          ('UC-SVgap', 'UC-SVgap'),
          ('UCSV', 'UCSV'),
          ('UC-MA', 'UC-MA'),
          ('ARbound', 'AR-trend-bound'),
          ('CCK', 'CCK')]
nfc = 6                            # origins: the last nfc with four quarters after them
nsim, burnin = 1000, 500           # draws per model and origin
seed = 1
latest = True                      # also forecast the four quarters after the last one
outdir = tempfile.gettempdir()     # where the report goes; '' for none
workers = max(1, (os.cpu_count() or 1) - 4)   # worker processes; 1 runs the forecasts in turn


def same_file(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def qlab(d):
    return f'{d.year}Q{d.quarter}'


def main():
    # ---- data ----
    cpi = os.path.join(REPO, 'data', 'USCPI_quarterly.csv')
    spf = os.path.join(REPO, 'data', 'USCPI10_SPF.csv')
    assert not (zfile and same_file(zfile, spf)) or same_file(file, cpi), (
        'your_data: zfile is the US SPF expectation, which goes with the US CPI series; set '
        "zfile to the expectation that matches your series, or to '' to leave out CCK")
    tbl = pd.read_csv(file, float_precision='round_trip')
    y = tbl[col].to_numpy(dtype=float)
    dates = pd.to_datetime(tbl[datecol])
    keep = ~np.isnan(y)
    assert np.any(keep), f'your_data: {col} has no values'
    lo, hi = np.flatnonzero(keep)[[0, -1]]
    assert np.all(keep[lo:hi + 1]), f'your_data: {col} has missing values inside the sample'
    y, dates = y[lo:hi + 1], dates.iloc[lo:hi + 1].reset_index(drop=True)
    T = y.size
    assert T > nfc + 44 and np.std(y, ddof=1) > 0, f'your_data: {col} is too short or constant'
    gap = np.diff(dates.to_numpy()).astype('timedelta64[D]').astype(int)
    assert np.all((gap >= 89) & (gap <= 93)), 'your_data: the dates are not one quarter apart'
    use = [m for m in models if zfile or m[0] != 'CCK']
    names, labels = [m[0] for m in use], [m[1] for m in use]
    z = np.full(T, np.nan)
    if zfile:
        zt = pd.read_csv(zfile, float_precision='round_trip')
        _, ia, ib = np.intersect1d(dates.to_numpy(), pd.to_datetime(zt[datecol]).to_numpy(),
                                   return_indices=True)
        z[ia] = zt[zcol].to_numpy(dtype=float)[ib]
        i0 = np.flatnonzero(~np.isnan(z))
        assert i0.size > 0 and not np.any(np.isnan(z[i0[0]:])), \
            f'your_data: {zcol} must cover the end of the sample without a gap'
        assert T - 3 - nfc - (i0[0] + 1) > 20, \
            f'your_data: {zcol} starts too late for the first origin'
    print(f'\n{col}, {qlab(dates.iloc[0])} to {qlab(dates.iloc[-1])}, T = {T}; forecasts from '
          f'{nfc} origins')

    # ---- recursive forecasts ----
    orig = np.arange(T - 3 - nfc, T - 3)   # the origins t: the forecasts from y[:t] of y[t:t+4]
    fc = dict(nsim=nsim, burnin=burnin)
    nm = len(names)
    y4 = np.array([np.mean(y[t:t + 4]) for t in orig])
    tasks = [(y, z, int(t), names[k], fc, seed + 1000 * (k + 1) + int(t)) for k in range(nm)
             for t in orig]
    if latest:                         # and the forecasts from the last quarter
        tasks += [(y, z, T, names[k], fc, seed + 1000 * (k + 1) + T) for k in range(nm)]
    nw = min(workers, len(tasks))
    if nw > 1:
        with multiprocessing.get_context('spawn').Pool(nw) as pool:
            R = np.array(pool.starmap(fc_origin, tasks, chunksize=1))
    else:
        R = np.array([fc_origin(*a) for a in tasks])
    res = np.zeros((nm, 2))            # [RMSFE LPL] by model
    for k in range(nm):
        r = R[k * orig.size:(k + 1) * orig.size]
        res[k] = [np.sqrt(np.mean((r[:, 2] - y4)**2)), np.sum(r[:, 3])]
    print('\n| Model | RMSFE | log predictive likelihood |\n|---|---|---|')
    for k in range(nm):
        print(f'| {labels[k]} | {res[k, 0]:.2f} | {res[k, 1]:.1f} |')
    print(f'{orig.size} forecasts of the average over the next four quarters')

    # ---- the forecast from the last quarter ----
    fut = np.full((nm, 3), np.nan)     # [point lower_90 upper_90] by model
    if latest:
        nxt = [dates.iloc[-1] + pd.DateOffset(months=3 * j) for j in (1, 4)]
        print(f'\nThe average over {qlab(nxt[0])} to {qlab(nxt[1])}, from all {T} quarters:')
        print('| Model | point forecast | 90% interval |\n|---|---|---|')
        for k in range(nm):
            fut[k] = R[nm * orig.size + k, [2, 4, 5]]
            print(f'| {labels[k]} | {fut[k, 0]:.2f} | ({fut[k, 1]:.2f}, {fut[k, 2]:.2f}) |')

    # ---- the report ----
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        report = pd.DataFrame(np.c_[res, fut], columns=[
            'rmsfe', 'log_predictive_likelihood', 'forecast_next4', 'forecast_lower_90',
            'forecast_upper_90'])
        report.insert(0, 'id', names)
        report.insert(0, 'model', labels)
        meta = dict(file=file, column=col, zfile=zfile, zcolumn=zcol,
                    first=str(dates.iloc[0].date()), last=str(dates.iloc[-1].date()), T=T,
                    origins=[str(dates.iloc[t - 1].date()) for t in orig], nsim=nsim, burnin=burnin,
                    seed=seed, latest=latest, run_time=f'{datetime.datetime.now():%Y-%m-%d %H:%M}',
                    python_version=platform.python_version(), numpy_version=np.__version__,
                    scipy_version=scipy.__version__, statespace_toolkit_version=ssm.__version__)
        fcsv = os.path.join(outdir, 'uc_specification_report.csv')
        report.to_csv(fcsv, index=False)
        with open(os.path.join(outdir, 'uc_specification_report.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2)
        print(f'\nreport written to {fcsv} and .json')


if __name__ == '__main__':
    main()
