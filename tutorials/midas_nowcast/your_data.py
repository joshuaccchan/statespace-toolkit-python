"""your_data - nowcast a quarterly series with MIDAS regressions, on your own data

Runs the comparison of build.py, an AR(2) and the MIDAS regressions of Chan, Poon and
Zhu (2026) listed in `models`, on a quarterly target with monthly predictors, each
entering as its three latest available months, and weekly or daily predictors, each
with a Fourier weighting function over the three months ending at the origin. The last
nfc quarters are nowcast at the end of each month of the quarter (h = 2/3, 1/3 and 0)
and scored by the root mean squared forecast error and the sum of log predictive
likelihoods. With latest = True each model also nowcasts the quarter after the last
one observed, at the latest month-end the predictors reach: the monthly ones up to their
release lag, and each weekly or daily one with a release in the last seven days of the
month. The defaults use the tutorial's data with short chains and take about a minute;
the numbers on the page come from build.py. The report goes to outdir, the temporary
directory by default.

Every file is a csv with a date column. The target is in levels turned into 400 times
their log changes (qtransform = 'dlog400') or used as it is ('none'). Keep the target
in percent, as such log changes are, since the volatility step adds 1e-4 to each
squared error before it takes the log. The monthly predictors are columns of one file,
log-differenced (mtransform = 'dlog') or not ('none') and then multiplied by mscale; a
numeric date column is read as year + month/12, the convention of the FRED-MD file.
The weekly and daily predictors are used as they are, each value from its release date:
hrelease holds, for each of them, a function that turns its dates into release dates,
or None when its values are released on their dates. Each predictor must cover the
quarters from qfirst to the end of the sample, the monthly ones from five months
earlier.
"""

import csv
import datetime
import json
import os
import platform
import sys
import tempfile

# one BLAS thread, set before NumPy loads
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import ndtr  # noqa: E402

import statespace_toolkit as ssm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from midas_nowcast_helpers import (add_months, ar_nowcast, d_mmm, latest_origin,  # noqa: E402
                                   mmm_yyyy, month, nfci_release, nowcast_design, read_series,
                                   year)

# ---- settings ----
d = os.path.join(REPO, 'data')
qfile = os.path.join(d, 'USGDP.csv')
qcol = 'GDPC1'
qtransform = 'dlog400'
mfile = os.path.join(d, 'FRED-MD.csv')
mcols = ['INDPRO']
mtransform = 'none'
mscale = 100
mlag = 1                           # months by which the monthly predictors are released late
hfiles = [os.path.join(d, 'NFCI_weekly.csv'), os.path.join(d, 'T10Y3M_daily.csv')]
hcols = ['NFCI', 'T10Y3M']
hrelease = [nfci_release, None]    # the release dates of each weekly or daily predictor
qfirst = '1982-04-01'              # the first quarter of the estimation sample
models = ['AR(2)',                 # delete a row to leave a model out
          'MIDAS',
          'MIDAS-SV',
          'TVP-MIDAS-SV',
          'TVP-MIDAS-SV-R1',
          'TVP-MIDAS-SV-R2']
nfc = 2                            # the last nfc observed quarters are nowcast; 20 must remain
nsim, burnin = 200, 100            # draws per model, quarter and horizon
seed = 1
latest = True                      # also nowcast the quarter after the last one observed
outdir = tempfile.gettempdir()     # where the report goes; '' for none


def one_model(name, flags, r, iq, nsim, burnin, rng):
    """one model estimated on the quarters before row iq of r, nowcasting row iq"""
    if name == 'AR(2)':
        return ar_nowcast(r.y[:iq], np.column_stack([np.ones(iq), r.X0[:iq, 1], r.y2[:iq]]),
                          np.array([1, r.X0[iq, 1], r.y2[iq]]), nsim, burnin, rng=rng)
    fl = flags[name]
    J = len(r.W)                       # row iq of X, W and A is the quarter to nowcast
    fr = ssm.models.tvp_midas(r.y[:iq], r.X0[:iq + 1], [w[:iq + 1] for w in r.W],
                              [a[:iq + 1] for a in r.A], tvb=fl[0] == 1,
                              tvtheta=fl[1] == 1 and J > 0, sv=fl[2] == 1, nsim=nsim,
                              burnin=burnin, rng=rng)
    return ssm.Struct(m=fr.nowcast.m, v=fr.nowcast.v)


def mixquantile(p, m, v):
    """the p-quantile of the equally weighted mixture of N(m_i, v_i)"""
    s = np.sqrt(v)
    return brentq(lambda q: np.mean(ndtr((q - m) / s)) - p, np.min(m - 8 * s),
                  np.max(m + 8 * s), xtol=1e-14, rtol=4 * np.finfo(float).eps)


def release_rule(f):
    """the release rule of a weekly or daily predictor, as text for the report"""
    return 'on its dates' if f is None else f.__name__


def qlab(q):
    return f'{int(np.floor(q))}Q{int(round(4 * (q - np.floor(q)))) + 1}'


# ---- data ----
qd, v = read_series(qfile, qcol)
qd = add_months(qd, -((month(qd) - 1) % 3))               # the first day of the quarter
if qtransform == 'dlog400':
    assert np.all(v[~np.isnan(v)] > 0), "your_data: qtransform = 'dlog400' needs positive levels"
    y = 400 * np.diff(np.log(v))
    qd = qd[1:]
elif qtransform == 'none':
    y = v
else:
    raise ValueError("your_data: qtransform must be 'dlog400' or 'none'")
keep = np.flatnonzero(~np.isnan(y))
y, qd = y[keep[0]:keep[-1] + 1], qd[keep[0]:keep[-1] + 1]
assert not np.any(np.isnan(y)) and np.all(np.diff(qd.astype('datetime64[M]').astype(np.int64))
                                          == 3), \
    'your_data: the target must be quarterly, without gaps'
assert np.var(y) > 0, 'your_data: the target is constant'
md, X = read_series(mfile, mcols)
md = add_months(md, 0)                                    # the first day of the month
if mtransform == 'dlog':
    assert np.all(X[~np.isnan(X)] > 0), "your_data: mtransform = 'dlog' needs positive levels"
    X = np.diff(np.log(X), axis=0)
    md = md[1:]
elif mtransform != 'none':
    raise ValueError("your_data: mtransform must be 'dlog' or 'none'")
X = mscale * X
ok = np.all(~np.isnan(X), axis=1)
md, X = md[ok], X[ok]
assert np.all(np.diff(md.astype('datetime64[M]').astype(np.int64)) == 1), \
    'your_data: the monthly predictors must be monthly, without gaps'
assert len(hcols) == len(hfiles) and len(hrelease) == len(hfiles), \
    'your_data: hfiles, hcols and hrelease must have one entry per weekly or daily predictor'
hf = []
for k in range(len(hfiles)):
    hd, hx = read_series(hfiles[k], hcols[k])
    hf.append({'d': hd[~np.isnan(hx)], 'x': hx[~np.isnan(hx)]})
    if hrelease[k] is not None:
        hf[k]['r'] = hrelease[k](hf[k]['d'])
first = np.flatnonzero(qd == np.datetime64(qfirst, 'D'))
assert first.size == 1 and first[0] >= 2, \
    'your_data: qfirst must be a quarter of the target, after its second'
first = int(first[0])
R = [nowcast_design(qd, y, {'d': md, 'X': X}, hf, j, mlag, first) for j in (1, 2, 3)]
assert np.all(R[0].m > 0) and np.all(R[2].m > 0), \
    'your_data: a weekly or daily predictor has no observation in some window'
T = R[0].y.size
assert np.ndim(nfc) == 0 and nfc >= 1 and nfc == int(nfc) and T - nfc >= 20, \
    'your_data: nfc must be a positive integer that leaves at least 20 quarters before the ' \
    'first nowcast'
print(f'\n{qcol}, {qlab(R[0].q[0])} to {qlab(R[0].q[-1])}, {T} quarters; {len(mcols)} monthly '
      f'and {len(hf)} weekly or daily predictors')

# ---- nowcasts of the last nfc quarters ----
flags = {'MIDAS': [0, 0, 0], 'MIDAS-SV': [0, 0, 1], 'TVP-MIDAS-SV': [1, 1, 1],
         'TVP-MIDAS-SV-R1': [1, 0, 1], 'TVP-MIDAS-SV-R2': [0, 1, 1]}
names = ['AR(2)', 'MIDAS', 'MIDAS-SV', 'TVP-MIDAS-SV', 'TVP-MIDAS-SV-R1', 'TVP-MIDAS-SV-R2']
assert all(m in names for m in models), f'your_data: models may hold only {", ".join(names)}'
nm = len(models)
tg = np.arange(T - nfc, T)
res = np.zeros((nm, 3, 2))                     # [RMSFE LPL] by model and horizon
for k in range(nm):
    idm = names.index(models[k])               # the seeds follow the model, whatever its row
    for j in range(3):
        if idm == 0 and j > 0:                 # the AR(2) nowcast is the same at every h
            res[k, j] = res[k, 0]
            continue
        e, lv = np.zeros(nfc), np.zeros(nfc)
        for i in range(nfc):
            f = one_model(models[k], flags, R[j], tg[i], nsim, burnin,
                          seed + 1000 * (idm + 1) + 100 * (j + 1) + tg[i] + 1)
            e[i] = np.mean(f.m) - R[j].y[tg[i]]
            lp = -.5 * np.log(2 * np.pi * f.v) - .5 * (R[j].y[tg[i]] - f.m)**2 / f.v
            lv[i] = np.max(lp) + np.log(np.mean(np.exp(lp - np.max(lp))))
        res[k, j] = [np.sqrt(np.mean(e**2)), np.sum(lv)]
print(f'\n{nfc} nowcasts per model and horizon, {qlab(R[0].q[tg[0]])} to {qlab(R[0].q[-1])}')
print('| Model | RMSFE, h = 2/3, 1/3, 0 | log predictive likelihood, h = 2/3, 1/3, 0 |\n'
      '|---|---|---|')
for k in range(nm):
    print(f'| {models[k]} | {res[k, 0, 0]:.2f}, {res[k, 1, 0]:.2f}, {res[k, 2, 0]:.2f} | '
          f'{res[k, 0, 1]:.1f}, {res[k, 1, 1]:.1f}, {res[k, 2, 1]:.1f} |')

# ---- the nowcast of the next quarter ----
fut, jl, ql = np.full((nm, 3), np.nan), None, ''
if latest:
    qn = add_months(qd[-1], 3)
    jl = latest_origin(qn, md, mlag, hf)       # the latest month-end the predictors reach
    if jl is None:
        print(f'\nthe predictors do not reach into {qlab(year(qn) + (month(qn) - 1) // 3 / 4)}; '
              'no nowcast of it')
    else:
        Rn = nowcast_design(np.append(qd, qn), np.append(y, np.nan), {'d': md, 'X': X}, hf, jl,
                            mlag, first)
        ql = qlab(Rn.q[-1])
        hl = ['2/3', '1/3', '0']
        print(f'\nnowcasts of {ql} at the end of its month {jl} (h = {hl[jl - 1]})')
        print(f'latest values used: the monthly predictors {mmm_yyyy(Rn.iplast[-1])}'
              + ''.join(f', {hcols[k]} {d_mmm(Rn.hlast[-1, k], yyyy=True)}'
                        for k in range(len(hf))))
        print('| Model | nowcast | 90% interval |\n|---|---|---|')
        for k in range(nm):
            f = one_model(models[k], flags, Rn, Rn.y.size - 1, nsim, burnin,
                          seed + 1000 * (names.index(models[k]) + 1) + 999)
            fut[k] = [np.mean(f.m), mixquantile(.05, f.m, f.v), mixquantile(.95, f.m, f.v)]
            print(f'| {models[k]} | {fut[k, 0]:.2f} | ({fut[k, 1]:.2f}, {fut[k, 2]:.2f}) |')

# ---- the report ----
if outdir:
    os.makedirs(outdir, exist_ok=True)
    cols = ['model', 'rmsfe_h2_3', 'rmsfe_h1_3', 'rmsfe_h0', 'lpl_h2_3', 'lpl_h1_3', 'lpl_h0',
            'nowcast', 'nowcast_lower_90', 'nowcast_upper_90']
    with open(os.path.join(outdir, 'midas_nowcast_report.csv'), 'w', newline='',
              encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for k in range(nm):
            w.writerow([models[k]] + [f'{x:.15g}' for x in np.concatenate(
                [res[k, :, 0], res[k, :, 1], fut[k]])])
    meta = dict(qfile=qfile, qcol=qcol, qtransform=qtransform, mfile=mfile, mcols=mcols,
                mtransform=mtransform, mscale=mscale, mlag=mlag, hfiles=hfiles, hcols=hcols,
                hrelease=[release_rule(f) for f in hrelease], qfirst=qfirst, nfc=nfc, nsim=nsim,
                burnin=burnin, seed=seed, nowcast_quarter=ql, nowcast_month=jl,
                run_time=datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
                python_version=platform.python_version(), numpy_version=np.__version__,
                scipy_version=scipy.__version__, statespace_toolkit_version=ssm.__version__,
                columns=cols, report=[[models[k]] + [None if np.isnan(x) else float(x) for x in
                                                     np.concatenate([res[k, :, 0], res[k, :, 1],
                                                                     fut[k]])] for k in range(nm)])
    with open(os.path.join(outdir, 'midas_nowcast_report.json'), 'w', encoding='utf-8') as fh:
        json.dump(meta, fh, indent=2)
    print(f'\nreport written to {os.path.join(outdir, "midas_nowcast_report.csv")} and .json')
