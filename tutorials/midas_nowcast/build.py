"""build - regenerate the numbers of tutorials/midas_nowcast/README.md

Nowcasts of US real GDP growth for 1990Q1-2019Q4, made at the end of each month of the
quarter (h = 2/3, 1/3 and 0), from an AR(2) and five MIDAS regressions of Chan, Poon
and Zhu (2026), estimated by ssm.models.tvp_midas: MIDAS, MIDAS-SV, TVP-MIDAS-SV, and
TVP-MIDAS-SV-R1 and -R2, in which only the coefficients or only the weights vary over
time. The predictors are monthly industrial production, the weekly NFCI and the daily
10-year minus 3-month spread. Every model is re-estimated at every origin on today's data
with the release lags of the paper's Table 2 (pseudo real time), each weekly value of the
NFCI from its release day (nfci_release). Part 0 checks the data files against their md5
sums, and the data. Part 1 checks TVP-MIDAS-SV on data generated from it, with every
variance estimated. Part 2 runs the nowcasts on nworkers parallel worker processes, or one
after another when nworkers is 0, each with its own seed and its own file in runs/, so that
a serial run gives the same numbers and an interrupted build resumes; a file is reused only
if its key matches the settings, the code version cver and a digest of the run's data. Part
2 also runs the two models whose weights vary, TVP-MIDAS-SV and TVP-MIDAS-SV-R2, at h = 0
with the prior of the variances of the weights at the scale of the paper, the prior check of
the README. Part 3 scores the nowcasts, over the whole sample and by subperiod, writes
nowcasts.csv and draws the figures. Everything printed goes to a log in the temporary
directory.

Usage, from the root of the repository:  python tutorials/midas_nowcast/build.py
"""

import argparse
import datetime
import hashlib
import os
import platform
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial

# one BLAS thread, set before NumPy loads
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import ndtr  # noqa: E402

import statespace_toolkit as ssm  # noqa: E402

TDIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(TDIR))
sys.path.insert(0, TDIR)
from midas_nowcast_helpers import (ar_nowcast, d_mmm, days, mmm_yyyy, nfci_release,  # noqa: E402
                                   nowcast_rows)

DATA = {'USGDP.csv': '3404f6c4e85f83ba5cc9266c0f565a05',
        'FRED-MD.csv': '726a626d928eba7a7f1162acc8c80343',
        'NFCI_weekly.csv': '1e3f8f01ac4c194d39347f70cf497e6d',
        'T10Y3M_daily.csv': '06fd490b8eb7508c30ada11de7446096'}
MODELS = [dict(name='AR(2)', file='AR2', tvb=False, tvtheta=False, sv=False),
          dict(name='MIDAS', file='MIDAS', tvb=False, tvtheta=False, sv=False),
          dict(name='MIDAS-SV', file='MIDAS_SV', tvb=False, tvtheta=False, sv=True),
          dict(name='TVP-MIDAS-SV', file='TVP_MIDAS_SV', tvb=True, tvtheta=True, sv=True),
          dict(name='TVP-MIDAS-SV-R1', file='TVP_MIDAS_SV_R1', tvb=True, tvtheta=False, sv=True),
          dict(name='TVP-MIDAS-SV-R2', file='TVP_MIDAS_SV_R2', tvb=False, tvtheta=True, sv=True)]
HL = ['2/3', '1/3', '0']
LINES = [(0, .447, .741), (.85, .325, .098), (.929, .694, .125), (.494, .184, .556),
         (.466, .674, .188), (.301, .745, .933)]          # MATLAB's lines(6)


class Tee:
    """Print to the screen and to a log file."""

    def __init__(self, path):
        self.file = open(path, 'w', encoding='utf-8')
        self.screen = sys.stdout

    def write(self, s):
        self.screen.write(s)
        self.file.write(s)
        self.flush()

    def flush(self):
        self.screen.flush()
        self.file.flush()


def qlab(q):
    return f'{int(np.floor(q))}Q{int(round(4 * (q - np.floor(q)))) + 1}'


def main(quick=None):
    tdir = TDIR if quick is None else os.path.abspath(quick)
    os.makedirs(tdir, exist_ok=True)
    logf = os.path.join(tempfile.gettempdir() if quick is None else tdir,
                        'statespace_toolkit_python_midas_nowcast_build_log.txt')
    sys.stdout = Tee(logf)
    print(f'build.py of tutorials/midas_nowcast, {datetime.datetime.now():%Y-%m-%d %H:%M}, '
          f'Python {platform.python_version()}, NumPy {np.__version__}, '
          f'SciPy {scipy.__version__}, statespace_toolkit {ssm.__version__}')
    t0 = time.perf_counter()

    # settings
    seed = 20261004
    nsim, burnin = 10000, 5000                      # the paper's chain length
    nworkers = 10                                   # parallel workers; 0 runs them in turn
    cver = 1                                        # in every cache key
    targets = np.arange(1990, 2020, .25)            # 1990Q1-2019Q4
    if quick is not None:
        nsim, burnin, nworkers = 200, 100, 3
        targets = np.array([2000, 2008.75, 2019.75])
        print(f'--quick: targets {", ".join(qlab(q) for q in targets)}, {nsim} draws after '
              f'{burnin}, everything written to {tdir}')
    models = MODELS

    # ---- Part 0: the data ----
    print('\n=== Part 0: the data ===')
    for f, h in DATA.items():
        with open(os.path.join(REPO, 'data', f), 'rb') as fh:
            m5 = hashlib.md5(fh.read()).hexdigest()
        assert m5 == h, f'build: data/{f} has md5 {m5}, not {h} (data/README.md)'
    print(f'md5 sums of {", ".join(DATA)}: those of data/README.md')
    R = []
    for j in range(3):
        R.append(nowcast_rows(REPO, j + 1))
        r = R[j]
        assert not np.any(np.isnan(np.concatenate([r.y, r.y2, r.X0.ravel(), r.W[0].ravel(),
                                                   r.W[1].ravel(), r.A[0].ravel(),
                                                   r.A[1].ravel()]))), \
            f'build: missing values in the rows of h = {HL[j]}'
        assert np.all(np.abs(np.concatenate([r.A[0][:, 0], r.A[1][:, 0]]) - 1) < 1e-12), \
            'build: the first basis must average to 1'
        print(f'h = {HL[j]:<3s} {r.y.size} quarters, {qlab(r.q[0])} to {qlab(r.q[-1])}; weekly '
              f'observations per window {r.m[:, 0].min():.0f}-{r.m[:, 0].max():.0f}, daily '
              f'{r.m[:, 1].min():.0f}-{r.m[:, 1].max():.0f}')
    # the prior check: the paper's IG(10, .001) applies to weights theta'*v(s) on the
    # observations themselves; the weights here are theta'*v(s)/m, so at the typical count m
    # of a window that prior is IG(10, .001*m^2)
    mt = np.median(R[2].m, axis=0)
    pc = {'xi2': np.array([[10, .001 * mt[0]**2], [10, .001 * mt[1]**2]])}
    print(f'the prior check: typical counts {mt[0]:g} (NFCI) and {mt[1]:g} (spread), so xi2 ~ '
          f'IG(10, {pc["xi2"][0, 1]:.3f}) and IG(10, {pc["xi2"][1, 1]:.3f})')
    # Table 2 of the paper: for 2000Q1 the latest industrial production is December, January
    # and February at the three origins, and every quarter shifts the same way
    i0 = int(np.flatnonzero(R[0].q == 2000)[0])
    assert np.array_equal([R[0].iplast[i0], R[1].iplast[i0], R[2].iplast[i0]],
                          days(['1999-12-01', '2000-01-01', '2000-02-01'])), \
        'build: the information sets differ from Table 2'
    assert np.array_equal(R[1].X0[:, 2:4], R[0].X0[:, 3:5]) and \
        np.array_equal(R[2].X0[:, 2:4], R[1].X0[:, 3:5]), \
        'build: the monthly regressors do not move one month per origin'
    assert np.all((R[0].y == R[1].y) & (R[1].y == R[2].y)), \
        'build: the horizons must share the target'
    # with a_jt of full column rank, theta = e_1 (equal weights) is the only fixed theta that
    # meets every quarter's restriction a_jt'*theta = 1
    for j in range(3):
        assert np.linalg.matrix_rank(R[j].A[0]) == 5 and np.linalg.matrix_rank(R[j].A[1]) == 5, \
            'build: the basis averages lack full rank'
    print('the basis averages of each predictor have rank 5: of the fixed weights, only equal '
          "ones meet every quarter's restriction")
    print(f'information sets of Table 2: industrial production to {mmm_yyyy(R[0].iplast[i0])}, '
          f'{mmm_yyyy(R[1].iplast[i0])} and {mmm_yyyy(R[2].iplast[i0])} for 2000Q1')
    print(f'the NFCI at the end of January 2000: the latest value used is that of '
          f'{d_mmm(R[0].hlast[i0, 0])}, released on '
          f'{d_mmm(nfci_release(R[0].hlast[i0:i0 + 1, 0])[0])}')

    # ---- Part 1: TVP-MIDAS-SV on generated data, with the regressors of h = 0 to 2019Q3 ----
    print('\n=== Part 1: TVP-MIDAS-SV on generated data ===')
    rs = ssm.Stream(np.random.default_rng(seed))
    r = R[2]
    n = int(np.flatnonzero(np.abs(r.q - 2019.75) < 1e-9)[0])
    X0 = r.X0[:n]
    W = [r.W[0][:n], r.W[1][:n]]
    om2, xi2, sig2g = 1e-3 * np.ones(7), 1e-4 * np.ones(5), .01   # near their prior means
    Btrue = np.array([1, .3, .2, .2, .2, -1, .5]) \
        + np.vstack([np.zeros(7), np.cumsum(np.sqrt(om2) * rs.randn(n - 1, 7), axis=0)])
    # the weights from their prior, a random walk with theta_1 ~ N(0, 10 I) conditioned on
    # every restriction a_t'*theta_t = 1, the target quarter's included, as in the model
    ne = n + 1
    A = [r.A[0][:ne], r.A[1][:ne]]
    H5 = sp.kron(ssm.diffmat(ne), sp.eye_array(5), format='csc')
    P5 = H5.T @ sp.diags_array(np.concatenate([np.ones(5) / 10, np.tile(1 / xi2, ne - 1)])) @ H5
    Thtrue = []
    for k in range(2):
        th, _, C5 = ssm.simulate_states(P5, np.zeros(5 * ne), rng=rs)
        M5 = sp.csr_array((A[k].ravel(), (np.repeat(np.arange(ne), 5), np.arange(5 * ne))),
                          shape=(ne, 5 * ne))
        Thtrue.append(ssm.restrict(th, C5, M5, np.ones(ne))[0].reshape(ne, 5)[:n])
    gtrue = np.log(2) + np.concatenate([[0], np.cumsum(np.sqrt(sig2g) * rs.randn(n - 1))])
    yg = np.sum(X0 * Btrue[:, :5], axis=1) + Btrue[:, 5] * np.sum(Thtrue[0] * W[0], axis=1) \
        + Btrue[:, 6] * np.sum(Thtrue[1] * W[1], axis=1) + np.exp(gtrue / 2) * rs.randn(n)
    t1 = time.perf_counter()
    fg = ssm.models.tvp_midas(yg, r.X0[:n + 1], [r.W[0][:n + 1], r.W[1][:n + 1]],
                              [r.A[0][:n + 1], r.A[1][:n + 1]], nsim=nsim, burnin=burnin,
                              thin=10, rng=rs)
    print(f'{n} quarters, {nsim} draws after {burnin}, {time.perf_counter() - t1:.1f} s; '
          f'largest restriction residual {fg.max_resid:.1e}')
    print(f'{"paths":<26s} {"RMSE":>9s} {"post sd":>9s} {"coverage":>9s}')
    cvg = np.zeros(3)
    cvg[0] = report('coefficients b_t', fg.draws.b, Btrue)
    cvg[1] = report('NFCI weights theta_t', fg.draws.theta[0], Thtrue[0])
    cvg[2] = report('spread weights theta_t', fg.draws.theta[1], Thtrue[1])
    # the data say little about the shape of the weights, so their bands follow the restricted
    # prior, and their coverage depends on where in that prior the drawn truth lies; the short
    # chains of --quick are not held to a coverage
    assert (cvg[0] > .75 or quick is not None) and fg.max_resid < 1e-8, \
        'build: the sampler does not recover the generated coefficients'

    # ---- Part 2: the nowcasts ----
    print('\n=== Part 2: nowcasts ===')
    rdir = os.path.join(tdir, 'runs')
    os.makedirs(rdir, exist_ok=True)
    nm, nt = len(models), targets.size
    jobs = []                       # [model horizon target prior]; prior 1 is the prior check
    for k in range(nm):
        for it in range(nt):
            for j in range(3):
                if k == 0 and j > 0:                # the AR(2) nowcast is the same at every h
                    continue
                jobs.append([k, j, it, 0])
    for k in (3, 5):                                # the prior check: the weights vary, h = 0
        for it in range(nt):
            jobs.append([k, 2, it, 1])
    jobs = np.array(jobs)
    heavy = [int(models[k]['tvtheta']) for k in jobs[:, 0]]
    jobs = jobs[sorted(range(len(jobs)), key=lambda i: (-heavy[i], -jobs[i, 2]))]  # longest first
    nj = len(jobs)
    nw = nworkers
    print(f'{nj} runs on {nw} parallel workers (0: serial), {nsim} draws after {burnin} each')
    t2 = time.perf_counter()
    out = np.zeros((nj, 38))
    job = partial(one_job, rdir, R, pc, models, targets=targets, nsim=nsim, burnin=burnin,
                  seed=seed, cver=cver)
    step = max(1, nj // 10)
    if nw == 0:
        for ii in range(nj):
            out[ii] = job(jobs[ii])
            if (ii + 1) % step == 0:
                print(f'  {ii + 1} of {nj} runs, {(time.perf_counter() - t2) / 60:.1f} minutes')
    else:
        with ProcessPoolExecutor(max_workers=nw) as ex:
            fut = {ex.submit(job, jobs[ii]): ii for ii in range(nj)}
            for done, f in enumerate(as_completed(fut), 1):
                out[fut[f]] = f.result()
                if done % step == 0:
                    print(f'  {done} of {nj} runs, {(time.perf_counter() - t2) / 60:.1f} minutes')
    print(f'done in {(time.perf_counter() - t2) / 60:.1f} minutes; the runs themselves took '
          f'{np.sum(out[:, 7]) / 3600:.1f} hours in all')
    assert np.max(out[:, 6]) < 1e-8, 'build: a restriction is not met'
    print(f'largest restriction residual over every draw of every nowcast: {np.max(out[:, 6]):.1e}')
    acc = out[np.isin(jobs[:, 0], [k for k in range(nm) if models[k]['tvtheta']]), 8:18]
    print(f'acceptance rates of the steps for the variances of the weights, after the burn-in: '
          f'{acc.min():.2f} to {acc.max():.2f}, mean {acc.mean():.2f}')

    # ---- Part 3: scores ----
    print('\n=== Part 3: scores ===')
    S = np.full((nm, nt, 3, 6), np.nan)             # [point lpl q05 q10 q50 q95]
    Sp = np.full((2, nt, 2), np.nan)                # the prior check: [point lpl] of models 3, 5
    for ii in range(nj):
        k, j, it, b = jobs[ii]
        if b == 1:
            Sp[int(k == 5), it] = out[ii, :2]
        elif k == 0:
            S[k, it] = out[ii, :6]                  # the same at every horizon
        else:
            S[k, it, j] = out[ii, :6]
    iq = np.array([int(np.flatnonzero(np.abs(R[0].q - q) < 1e-9)[0]) for q in targets])
    yv = R[0].y[iq]
    print(f'{nt} nowcasts per model and horizon, {qlab(targets[0])} to {qlab(targets[-1])}; '
          'relative to the AR(2): RMSFE ratio, difference in the sum of log predictive '
          'likelihoods, and ratio of the mean quantile score at 10%')
    for j in range(3):
        print(f'\nh = {HL[j]}\n| Model | RMSFE | relative RMSFE | log predictive likelihood | '
              'difference | quantile score | relative QS | 90% coverage |\n'
              '|---|---|---|---|---|---|---|---|')
        rm, lp, qs = np.zeros(nm), np.zeros(nm), np.zeros(nm)
        for k in range(nm):
            rm[k] = np.sqrt(np.mean((S[k, :, j, 0] - yv)**2))
            lp[k] = np.sum(S[k, :, j, 1])
            q10 = S[k, :, j, 3]
            qs[k] = np.mean(((yv <= q10) - .1) * (q10 - yv))
            cv = np.mean((yv >= S[k, :, j, 2]) & (yv <= S[k, :, j, 5]))
            print(f'| {models[k]["name"]} | {rm[k]:.3f} | {rm[k] / rm[0]:.3f} | {lp[k]:.1f} | '
                  f'{lp[k] - lp[0]:.1f} | {qs[k]:.3f} | {qs[k] / qs[0]:.3f} | {cv:.2f} |')

    # quarter by quarter, and by subperiod
    tq = targets
    lpd = S[:, :, :, 1]                             # model x target x horizon
    pe = S[:, :, :, 0] - yv[None, :, None]          # point errors
    print('\nshare of the quarters in which each model beats the AR(2) in log predictive '
          'density, h = 2/3, 1/3, 0')
    for k in range(1, nm):
        print(f'{models[k]["name"]:<16s} '
              + ''.join(f'{v:.2f} ' for v in np.mean(lpd[k] > lpd[0], axis=0)))
    sub = [tq < 2008, tq >= 2008]
    spl = ['1990Q1-2007Q4', '2008Q1-2019Q4']
    print(f'\nrelative RMSFE against the AR(2) by subperiod\n| Model | {spl[0]}, h = 2/3 | 1/3 | '
          f'0 | {spl[1]}, h = 2/3 | 1/3 | 0 |\n|---|---|---|---|---|---|---|')
    for k in range(1, nm):
        v = [np.sqrt(np.mean(pe[k, sub[p], j]**2)) / np.sqrt(np.mean(pe[0, sub[p], j]**2))
             for p in range(2) for j in range(3)]
        print(f'| {models[k]["name"]} | ' + ''.join(f'{x:.3f} | ' for x in v))
    # pairs of models that differ in one feature: the sum of the differences in log
    # predictive density, by subperiod and over the whole sample
    pairs = [(4, 2), (3, 4), (5, 2)]
    pname = ['coefficients vary: TVP-MIDAS-SV-R1 minus MIDAS-SV',
             'weights vary: TVP-MIDAS-SV minus TVP-MIDAS-SV-R1',
             'weights vary: TVP-MIDAS-SV-R2 minus MIDAS-SV']
    print(f'\ndifference in the sum of log predictive likelihoods\n| Comparison | {spl[0]}, '
          f'h = 2/3 | 1/3 | 0 | {spl[1]}, h = 2/3 | 1/3 | 0 | all, h = 2/3 | 1/3 | 0 |\n'
          '|---|---|---|---|---|---|---|---|---|---|')
    for p in range(3):
        dl = lpd[pairs[p][0]] - lpd[pairs[p][1]]
        v = np.concatenate([np.sum(dl[sub[0]], axis=0), np.sum(dl[sub[1]], axis=0),
                            np.sum(dl, axis=0)])
        print(f'| {pname[p]} | ' + ''.join(f'{x:.1f} | ' for x in v))

    # the prior check: the models whose weights vary at h = 0, with the tutorial's prior of the
    # variances of the weights and with that prior at the scale of the paper (pc, Part 0)
    def rmse(e):
        return np.sqrt(np.mean(e**2))
    r0, l0 = rmse(S[0, :, 2, 0] - yv), np.sum(S[0, :, 2, 1])
    print('\nthe prior check at h = 0, relative to the AR(2): RMSFE ratio and difference in the '
          'sum of log predictive likelihoods\n| Model | prior of the tutorial | prior at the '
          'scale of the paper |\n|---|---|---|')
    for k in (3, 5):
        kp = int(k == 5)
        print(f'| {models[k]["name"]} | {rmse(S[k, :, 2, 0] - yv) / r0:.3f}, '
              f'{np.sum(S[k, :, 2, 1]) - l0:.1f} | {rmse(Sp[kp, :, 0] - yv) / r0:.3f}, '
              f'{np.sum(Sp[kp, :, 1]) - l0:.1f} |')
    print('weights vary, the difference in the sum of log predictive likelihoods at h = 0 with '
          "the tutorial's prior and at the scale of the paper: TVP-MIDAS-SV minus "
          f'TVP-MIDAS-SV-R1 {np.sum(S[3, :, 2, 1]) - np.sum(S[4, :, 2, 1]):.1f} and '
          f'{np.sum(Sp[0, :, 1]) - np.sum(S[4, :, 2, 1]):.1f}; TVP-MIDAS-SV-R2 minus MIDAS-SV '
          f'{np.sum(S[5, :, 2, 1]) - np.sum(S[2, :, 2, 1]):.1f} and '
          f'{np.sum(Sp[1, :, 1]) - np.sum(S[2, :, 2, 1]):.1f}')
    # what the data say about the variances of the weights: their posterior means in
    # TVP-MIDAS-SV at h = 0 over their prior means, S/(nu - 1)
    pm = [np.array([.001, .001]) / 9, pc['xi2'][:, 1] / 9]
    pl = ["tutorial's prior", 'prior at the scale of the paper']
    for b in range(2):
        xm = out[(jobs[:, 0] == 3) & (jobs[:, 1] == 2) & (jobs[:, 3] == b), 28:38] \
            / np.repeat(pm[b], 5)
        print(f'TVP-MIDAS-SV, h = 0, {pl[b]}: posterior means of the variances of the weights '
              f'over their prior means, {xm.min():.2f} to {xm.max():.2f}, median '
              f'{np.median(xm):.2f}')

    # the fixed weights meet the restriction on average: the sums of the weights of each
    # quarter in TVP-MIDAS-SV-R1 at h = 0 for the last target, at the posterior mean
    ii = int(np.flatnonzero((jobs[:, 0] == 4) & (jobs[:, 1] == 2) & (jobs[:, 2] == nt - 1)
                            & (jobs[:, 3] == 0))[0])
    iT = int(np.flatnonzero(np.abs(R[2].q - targets[-1]) < 1e-9)[0])
    pn = ['NFCI', 'spread']
    for k in range(2):
        s = R[2].A[k][:iT + 1] @ out[ii, 18 + 5 * k:23 + 5 * k]
        print(f'TVP-MIDAS-SV-R1, h = 0, {qlab(targets[-1])}: the {pn[k]} weights of a quarter '
              f'sum to {s.min():.3f} to {s.max():.3f}')

    # every nowcast, for reuse: nowcasts.csv next to this file
    rows = 0
    with open(os.path.join(tdir, 'nowcasts.csv'), 'w', encoding='utf-8', newline='') as fh:
        fh.write('model,target,horizon,realized,point_nowcast,q05,q10,q50,q95,'
                 'log_predictive_density\n')
        for j in range(3):
            for it in range(nt):
                for k in range(nm):
                    v = S[k, it, j]
                    fh.write(f'{models[k]["name"]},{qlab(targets[it])},{HL[j]},'
                             + ','.join(f'{x:.15g}' for x in (yv[it], v[0], v[2], v[3], v[4],
                                                               v[5], v[1])) + '\n')
                    rows += 1
    print(f'\nnowcasts.csv: {rows} rows written')

    # the figures
    lname = ['MIDAS', 'MIDAS-SV', 'TVP-MIDAS-SV (coefficients and weights vary)',
             'TVP-MIDAS-SV-R1 (coefficients vary, fixed weights)',
             'TVP-MIDAS-SV-R2 (fixed coefficients, weights vary)']
    cm = 1 / 2.54
    fig, ax = plt.subplots(figsize=(18 * cm, 10 * cm))
    ax.axhline(0, color=(.6, .6, .6), linewidth=.5)
    for k in range(1, nm):
        ax.plot(tq, np.cumsum(S[k, :, 2, 1] - S[0, :, 2, 1]), color=LINES[k], linewidth=1.3,
                label=lname[k - 1])
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(tq[0], tq[-1])
    ax.set_ylabel('cumulative log score gain over the AR(2)')
    ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(tdir, 'fig_score.png'), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(18 * cm, 9 * cm), sharey=True)
    ptitle = ['coefficients vary:\nTVP-MIDAS-SV-R1 minus MIDAS-SV',
              'weights vary:\nTVP-MIDAS-SV minus TVP-MIDAS-SV-R1']
    for p, ax in enumerate(axes):
        ax.axhline(0, color=(.6, .6, .6), linewidth=.5)
        for j in range(3):
            ax.plot(tq, np.cumsum(lpd[pairs[p][0], :, j] - lpd[pairs[p][1], :, j]),
                    color=LINES[j], linewidth=1.3, label=f'h = {HL[j]}')
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlim(tq[0], tq[-1])
        ax.set_title(ptitle[p], fontsize=10)
        if p == 0:
            ax.set_ylabel('cumulative difference in log score')
            ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(tdir, 'fig_compare.png'), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(18 * cm, 9 * cm))
    hb = ssm.shaded_band(tq, S[4, :, 2, 2], S[4, :, 2, 5], ax=ax)
    hn, = ax.plot(tq, S[4, :, 2, 0], color=LINES[4], linewidth=1.3)
    ha, = ax.plot(tq, yv, 'k.', markersize=6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(tq[0], tq[-1])
    ax.set_ylabel('annualized GDP growth (%)')
    ax.legend([ha, hn, hb], ['GDP growth', 'nowcast, TVP-MIDAS-SV-R1 at h = 0',
                             '90% predictive interval'], loc='lower left', frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(tdir, 'fig_nowcast.png'), dpi=150)
    plt.close(fig)

    print(f'\nbuild finished in {(time.perf_counter() - t0) / 60:.1f} minutes')
    sys.stdout.file.close()
    sys.stdout = sys.stdout.screen


def one_job(rdir, R, pc, models, job, targets, nsim, burnin, seed, cver):
    """one model, horizon, target and prior (0 the defaults, 1 pc, the prior check): load the
    result saved under its key, or compute and save it. The result is that of one_run."""
    k, j, it, b = (int(v) for v in job)
    rr = R[j]
    iq = int(np.flatnonzero(np.abs(rr.q - targets[it]) < 1e-9)[0])
    sd = seed + 100000 * (k + 1) + 1000 * (j + 1 + 3 * b) + iq + 1
    tag = ['', '_check']
    pr, pv = (None, np.zeros(0)) if b == 0 else (pc, pc['xi2'].ravel(order='F'))
    file = os.path.join(rdir, f'{models[k]["file"]}{tag[b]}_h{j + 1}_{iq}.npz')
    m = models[k]
    key = np.array([nsim, burnin, sd, cver], dtype=float)
    data = md5hex(rr.y[:iq], rr.y2[:iq], rr.X0[:iq + 1], rr.W[0][:iq + 1], rr.W[1][:iq + 1],
                  rr.A[0][:iq + 1], rr.A[1][:iq + 1], [m['tvb'], m['tvtheta'], m['sv']], pv)
    if os.path.exists(file):
        with np.load(file, allow_pickle=False) as s:
            if np.array_equal(s['key'], key) and str(s['data']) == data:
                return s['r']
    r = one_run(rr, iq, m, nsim, burnin, pr, sd)
    with open(file + '.part', 'wb') as fh:          # renamed once complete, so an interrupted
        np.savez(fh, key=key, data=data, r=r)       # save leaves no file under the right name
    os.replace(file + '.part', file)
    return r


def one_run(rr, iq, model, nsim, burnin, prior, rng):
    """the nowcast of row iq of the rows rr by one model, estimated on the quarters before it,
    and its scores: [point lpl q05 q10 q50 q95 residual seconds, the acceptance rates of the
    steps for the variances of the weights (2 x 5, by row; zeros for fixed weights), the
    posterior means of the target quarter's weights (2 x 5, by row), the posterior means of
    the variances of the weights (2 x 5, by row; zeros for fixed weights)]"""
    t1 = time.perf_counter()
    o = slice(0, iq)
    if model['name'] == 'AR(2)':
        f = ar_nowcast(rr.y[o], np.column_stack([np.ones(iq), rr.X0[o, 1], rr.y2[o]]),
                       np.array([1, rr.X0[iq, 1], rr.y2[iq]]), nsim, burnin, rng=rng)
        f.update(res=0.0, acc=np.zeros((2, 5)), th=np.zeros((2, 5)), xi2=np.zeros((2, 5)))
    else:                                           # row iq of X, W and A is the target
        fr = ssm.models.tvp_midas(rr.y[o], rr.X0[:iq + 1], [w[:iq + 1] for w in rr.W],
                                  [a[:iq + 1] for a in rr.A], tvb=model['tvb'],
                                  tvtheta=model['tvtheta'], sv=model['sv'], nsim=nsim,
                                  burnin=burnin, prior=prior, rng=rng)
        f = ssm.Struct(m=fr.nowcast.m, v=fr.nowcast.v, res=fr.max_resid, acc=fr.acc,
                       th=np.vstack([np.mean(t, axis=0) for t in fr.nowcast.theta]),
                       xi2=fr.xi2_mean)
    y = rr.y[iq]
    lv = -.5 * np.log(2 * np.pi * f.v) - .5 * (y - f.m)**2 / f.v
    q = [mixquantile(p, f.m, f.v) for p in (.05, .1, .5, .95)]
    return np.concatenate([[np.mean(f.m), np.max(lv) + np.log(np.mean(np.exp(lv - np.max(lv))))],
                           q, [f.res, time.perf_counter() - t1], f.acc.ravel(), f.th.ravel(),
                           f.xi2.ravel()])


def md5hex(*args):
    """the MD5 digest, in hex, of the shapes and values of numeric and logical arrays"""
    md = hashlib.md5()
    for v in args:
        v = np.asarray(v, dtype=float)
        md.update(np.concatenate([np.array(v.shape, dtype=float), v.ravel(order='F')]).tobytes())
    return md.hexdigest()


def mixquantile(p, m, v):
    """the p-quantile of the equally weighted mixture of N(m_i, v_i)"""
    s = np.sqrt(v)
    return brentq(lambda q: np.mean(ndtr((q - m) / s)) - p, np.min(m - 8 * s),
                  np.max(m + 8 * s), xtol=1e-14, rtol=4 * np.finfo(float).eps)


def report(name, D, truth):
    """RMSE of the posterior mean, mean posterior sd and 90% coverage of draws D (draws x ...)
    against truth"""
    m, sdv = np.mean(D, axis=0), np.std(D, axis=0, ddof=1)
    b = np.quantile(D, [.05, .95], axis=0, method='hazen')
    c = np.mean((truth >= b[0]) & (truth <= b[1]))
    print(f'{name:<26s} {np.sqrt(np.mean((m - truth)**2)):9.3f} {np.mean(sdv):9.3f} '
          f'{100 * c:8.1f}%')
    return c


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='regenerate the numbers of '
                                 'tutorials/midas_nowcast/README.md')
    ap.add_argument('--quick', metavar='folder',
                    help='three targets with short chains, everything written to folder')
    main(ap.parse_args().quick)
