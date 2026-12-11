"""build - regenerate the figures and numbers of tutorials/uc_specification/README.md

Seven models of quarterly US CPI inflation, 1948Q1-2025Q3 (data/USCPI_quarterly.csv), with common
priors for the parameters the unobserved components models share: an AR(4) benchmark; UC,
UC-SVgap (UC with stochastic volatility in the gap), UCSV and UC-MA, estimated by ssm.models.uc
and forecast by ssm.models.uc_forecast; the bounded trend model of Chan, Koop and Potter (2013);
and M1 of Chan, Clark and Koop (2018), which adds the SPF 10-year CPI expectation from 1991Q4
(data/USCPI10_SPF.csv). Each model is re-estimated on the data up to each origin, 1999Q4 to
2024Q3, and its forecast of the average inflation over the next four quarters is scored by the
root mean squared forecast error and the log predictive likelihood, as in the forecasting code of
Chan, Koop and Potter (2016) and Chan, Clark and Koop (2018). Part 0 checks the predictive
densities; Part 1 runs one chain per model on the whole sample; Part 2 runs the recursive
forecasts, saved in runs/ so that an interrupted build resumes; Part 3 prints the table and draws
the figures, written next to this file. The checks, the chains and the forecasts run on parallel
worker processes. Everything printed goes to a log in the temporary directory.

Usage, from the root of the repository:  python tutorials/uc_specification/build.py
"""

import datetime
import functools
import hashlib
import multiprocessing
import os
import platform
import sys
import tempfile
import time

# one BLAS thread, set before NumPy loads; the worker processes inherit it
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.signal import lfilter  # noqa: E402
from scipy.special import ndtr  # noqa: E402

import statespace_toolkit as ssm  # noqa: E402

TDIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(TDIR))
sys.path.insert(0, TDIR)
from uc_helpers import (ar_model, cck_forecast, cck_sampler, ckp_forecast, ckp_run,  # noqa: E402
                        fc_origin, stream, uc_options)

DATA_MD5 = {'USCPI_quarterly.csv': 'ecb95518cdd29ad6dc635820829177f1',
            'USCPI10_SPF.csv': '3fbe8aa8befc0c0e91c426b72dfc32bd'}
COLORS = [(.066, .443, .745), (.866, .329, 0), (.929, .694, .125), (.521, .086, .819),
          (.231, .666, .196), (.184, .745, .937), (.819, .015, .545)]   # MATLAB's lines(7)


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


def main():
    # a test run: with UC_SPECIFICATION_SMOKE set to a folder, four origins with short chains,
    # everything written to that folder
    smoke = os.environ.get('UC_SPECIFICATION_SMOKE', '')
    out = smoke or TDIR
    log = os.path.join(tempfile.gettempdir(),
                       'statespace_toolkit_python_uc_specification_build_log.txt')
    sys.stdout = Tee(log)
    print(f'build.py of tutorials/uc_specification, {datetime.datetime.now():%Y-%m-%d %H:%M}, '
          f'Python {platform.python_version()}, NumPy {np.__version__}, '
          f'SciPy {scipy.__version__}, statespace_toolkit {ssm.__version__}')
    t0 = time.perf_counter()

    # settings
    seed = 20260922
    names = ['UC', 'UC-MA', 'UCSV', 'ARbound', 'CCK', 'AR4', 'UC-SVgap']
    labels = ['UC', 'UC-MA', 'UCSV', 'AR-trend-bound', 'CCK', 'AR(4)', 'UC-SVgap']
    order = [5, 0, 6, 2, 1, 3, 4]                   # the order of the table
    isuc = [0, 1, 2, 6]                             # the models of ssm.models.uc
    nsim, burnin, thin = 50000, 5000, 10            # whole sample, the models of ssm.models.uc
    ckp = dict(nloop=35000, burnin=5000)            # whole sample, the archived run length
    fc = [dict(nsim=20000, burnin=5000) for _ in names]   # each origin
    fc[4] = dict(nsim=10000, burnin=1000)           # CCK
    first_target = 2000                             # 2000Q1
    chk = dict(nsim=2000, burnin=1000, ckp=3000, R=50)    # the chains of Part 0 (b)
    cver = 1                                        # cache version, in every key
    workers = max(1, (os.cpu_count() or 1) - 4)     # worker processes; 1 runs every task in turn
    if smoke:
        nsim, burnin, ckp = 1000, 200, dict(nloop=1200, burnin=200)
        fc = [dict(nsim=300, burnin=100) for _ in names]
        chk = dict(nsim=400, burnin=100, ckp=500, R=250)
        print(f'UC_SPECIFICATION_SMOKE: four origins, short chains, output to {smoke}')

    for f, md5 in DATA_MD5.items():
        with open(os.path.join(REPO, 'data', f), 'rb') as fh:
            assert hashlib.md5(fh.read()).hexdigest() == md5, \
                f'build: data/{f} is not the file this page was built from'
    data = pd.read_csv(os.path.join(REPO, 'data', 'USCPI_quarterly.csv'),
                       float_precision='round_trip')
    y = data['inflation'].to_numpy(dtype=float)
    T = y.size
    dates = pd.to_datetime(data['observation_date'])
    assert T == 311 and abs(y[0] - 8.3865) < 1e-4 and abs(y[-1] - 3.0426) < 1e-4 \
        and dates.iloc[0] == pd.Timestamp(1948, 1, 1) \
        and dates.iloc[-1] == pd.Timestamp(2025, 7, 1), \
        'build: data/USCPI_quarterly.csv is not the file this page was built from'
    spf = pd.read_csv(os.path.join(REPO, 'data', 'USCPI10_SPF.csv'), float_precision='round_trip')
    z = np.full(T, np.nan)
    _, ia, ib = np.intersect1d(dates.to_numpy(), pd.to_datetime(spf['observation_date']).to_numpy(),
                               return_indices=True)
    z[ia] = spf['CPI10'].to_numpy(dtype=float)[ib]
    i0 = int(np.flatnonzero(~np.isnan(z))[0])
    assert dates.iloc[i0] == pd.Timestamp(1991, 10, 1) and not np.any(np.isnan(z[i0:])) \
        and abs(z[i0] - 4) < 1e-12 and abs(z[-1] - 2.305) < 1e-12, \
        'build: data/USCPI10_SPF.csv is not the file this page was built from'
    tid = 1948 + np.arange(T) / 4

    def qlab(i):                                    # the quarter of y[i]
        return f'{1948 + i // 4}Q{i % 4 + 1}'

    def lme(x):
        return np.max(x) + np.log(np.mean(np.exp(x - np.max(x))))

    def lnpdf(x, m, v):
        return -.5 * np.log(2 * np.pi * v) - .5 * (x - m)**2 / v

    # the tasks of Parts 0 to 2, on the worker processes in the order given, the longest first
    # within each part; a forecast is saved as soon as it arrives
    rdir = os.path.join(out, 'runs')
    os.makedirs(rdir, exist_ok=True)
    # the origins t, 1999Q4 to 2024Q3: the forecasts from t use y[:t]
    orig = np.arange(int(np.flatnonzero(tid == first_target)[0]), T - 3)
    if smoke:
        orig = orig[::33]
    no = orig.size
    longest = [4, 3, 1, 2, 6, 0, 5]                 # the models, by the run time of a task
    fc_file = [[os.path.join(rdir, f"fc_{names[k].replace('-', '_')}_{t}.npz") for t in orig]
               for k in range(7)]
    fc_key = [[[fc[k]['nsim'], fc[k]['burnin'], seed + 1000 * (k + 1) + t, cver] for t in orig]
              for k in range(7)]
    ch_file = [os.path.join(rdir, f"{names[k].replace('-', '_')}_chain.npz") for k in range(7)]
    ch_key = [None] * 7
    for k in isuc:
        ch_key[k] = [nsim, burnin, thin, seed + k + 1, cver]
    ch_key[3] = [ckp['nloop'], ckp['burnin'], thin, seed + 4, cver]
    ch_key[4] = [nsim, burnin, seed + 5, cver]
    nw = workers
    pool = multiprocessing.get_context('spawn').Pool(nw) if nw > 1 else Serial()
    try:
        checks, chains, sc = [None] * 7, [None] * 7, [[None] * no for _ in range(7)]
        for k in longest:
            checks[k] = pool.apply_async(check_task, (names[k], y, z, i0, chk, seed + k + 1))
        nch = todo = 0
        for k in longest[:-1]:
            chains[k] = load(ch_file[k], ch_key[k])
            if chains[k] is None:
                nch += 1
                chains[k] = pool.apply_async(
                    chain_task, (names[k], y, z, i0, nsim, burnin, thin, ckp, seed + k + 1),
                    callback=functools.partial(save, ch_file[k], ch_key[k]))
        for k in longest:
            for i, t in enumerate(orig):
                sc[k][i] = load(fc_file[k][i], fc_key[k][i])
                if sc[k][i] is None:
                    todo += 1
                    sc[k][i] = pool.apply_async(
                        fc_task, (y, z, int(t), names[k], fc[k], fc_key[k][i][2]),
                        callback=functools.partial(save, fc_file[k][i], fc_key[k][i]))
        print(f'{nch} of 6 whole-sample chains and {todo} of {7 * no} forecasts to compute, on '
              f'{nw} worker process' + ('es' if nw > 1 else ''))

        # ---- Part 0: checks ----
        print('\n=== Part 0: checks ===')
        # (a) UC at fixed variances: the predictive density of y_{T+1}, averaged over draws of
        # tau_T from ssm.simulate_states, against the exact value from ssm.intlike
        s2, n, M = np.array([1.5, .1]), T - 1, 20000
        H = ssm.diffmat(n)
        P = H.T @ sp.diags_array(np.r_[1 / (100 + s2[1]), np.ones(n - 1) / s2[1]]) @ H
        K = sp.eye_array(n) / s2[0] + P
        bK = y[:n] / s2[0] + P @ (5 * np.ones(n))
        r = stream(seed)
        tauT = ssm.simulate_states(K, bK, M, rng=r)[0][n - 1]
        res = ssm.Struct(spec=dict(gap=dict(type='const'), trend=dict(type='const'), ma=0),
                         params=np.tile(np.log(s2), (M, 1)),
                         last=np.column_stack([tauT, np.tile(np.log(s2), (M, 1)), np.zeros(M)]))
        f = four_quarter(res, r)
        lw = lnpdf(y[-1], f.m1, f.v1)
        w = np.exp(lw - np.max(lw))
        se = np.std(w, ddof=1) / np.mean(w) / np.sqrt(M)
        Hn = ssm.diffmat(T)
        Pn = Hn.T @ sp.diags_array(np.r_[1 / (100 + s2[1]), np.ones(T - 1) / s2[1]]) @ Hn
        ex = (ssm.intlike(y, sp.eye_array(T), sp.eye_array(T) / s2[0], Pn, 5 * np.ones(T))[0]
              - ssm.intlike(y[:n], sp.eye_array(n), sp.eye_array(n) / s2[0], P, 5 * np.ones(n))[0])
        assert abs(lme(lw) - ex) < 4 * se + 1e-3, \
            'build: the UC predictive density differs from ssm.intlike'
        print(f'(a) UC, log p(y_T | y_1:T-1) at fixed variances: {lme(lw):.4f} ({se:.4f}) '
              f'against ssm.intlike {ex:.4f}')

        # (b) every model: the predictive mixtures of both targets against paths of y simulated
        # forward from the same posterior draws, compared by their distribution functions at the
        # 5th, ..., 95th percentiles of the simulated values
        for k in range(7):
            d = checks[k].get()
            assert np.all(d < .01), \
                f'build: the predictive density of {labels[k]} differs from simulated paths'
            print(f'(b) {labels[k]:<14s} largest difference in the distribution function: next '
                  f'quarter {d[0]:.4f}, four-quarter average {d[1]:.4f}')

        # ---- Part 1: the whole sample ----
        print('\n=== Part 1: the whole sample ===')
        ch = [value(c) for c in chains]
        for k in isuc:
            print(f'{labels[k]:<14s} {nsim} draws after {burnin} burn-in')
        # UC-MA forecasts from u_T: it must be the error of the stored tau under the stored psi
        i = np.arange(thin - 1, nsim, thin)
        ps = np.tanh(ch[1]['phi'][i, -1])
        e = np.zeros(i.size)
        for j in range(i.size):
            u = lfilter([1.0], [1.0, ps[j]], y - ch[1]['tau'][j])
            e[j] = abs(u[-1] - ch[1]['last'][i[j], 3])
        assert np.max(e) < 1e-8, "build: UC-MA's u_T does not match its tau and psi"
        print(f"UC-MA acceptance: psi {ch[1]['acc'][0]:.2f}, AR coefficient of the "
              f"log-volatility {ch[1]['acc'][1]:.2f}")
        ch[3]['phi'] = np.log(ch[3]['sig'])
        print(f"{labels[3]:<14s} {ckp['nloop'] - ckp['burnin']} draws after {ckp['burnin']} "
              f"burn-in; acceptance of tau, rho, h {mat2str(ch[3]['acc'], 2)}")
        print(f'{labels[4]:<14s} {nsim} draws after {burnin} burn-in, {qlab(i0 + 1)}-'
              f'{qlab(T - 1)}; acceptance of the blocks of b, psi, sigb2 '
              f"{mat2str(ch[4]['acc'], 2)}")
        ps = np.tanh(ch[1]['phi'][:, -1])
        q = np.quantile(ps, [.05, .95], method='hazen')
        print(f'UC-MA, MA coefficient psi: posterior mean {np.mean(ps):.3f}, 90% interval '
              f'({q[0]:.3f}, {q[1]:.3f})')
        print('Inefficiency factors (Bartlett, 100 lags) of the free parameters:')
        for k in [*isuc, 3]:
            print(f"{labels[k]:<14s} {mat2str(ssm.inefficiency_factor(ch[k]['phi'], 100), 3)}")
        print(f"{labels[4]:<14s} {mat2str(ssm.inefficiency_factor(ch[4]['theta'], 100), 3)}")
        # the weight of the current gap in the forecast of the four-quarter average at the end of
        # the sample, posterior mean: psi/4 in UC-MA, and the mean over j = 1, ..., 4 of
        # rho_T^j and of b_T^j, the coefficient of the gap held at its last value, in
        # AR-trend-bound and CCK
        wg = [np.mean(ps / 4),
              np.mean(np.mean(ch[3]['last'][:, [1]]**np.arange(1, 5), axis=1)),
              np.mean(np.mean(ch[4]['last'][:, [1]]**np.arange(1, 5), axis=1))]
        print(f'Weight of the current gap in the four-quarter forecast at the end of the sample: '
              f'UC-MA {wg[0]:.2f}, AR-trend-bound {wg[1]:.2f}, CCK {wg[2]:.2f}')

        # ---- Part 2: the recursive forecasts ----
        print('\n=== Part 2: recursive forecasts ===')
        S = np.zeros((7, no, 6))                    # [point1 lpl1 point4 lpl4 lo4 hi4]
        secs = np.zeros(7)
        for k in range(7):
            for i in range(no):
                s = value(sc[k][i])
                S[k, i], secs[k] = s['r'], secs[k] + float(s['seconds'])
            print(f"{labels[k]:<14s} {no} origins, {qlab(orig[0] - 1)} to {qlab(orig[-1] - 1)}, "
                  f"{fc[k]['nsim']} draws after {fc[k]['burnin']}, {secs[k] / 60:.1f} minutes on "
                  'one process')
    finally:
        if hasattr(pool, 'terminate'):
            pool.terminate()

    # ---- Part 3: table and figures ----
    print('\n=== Part 3: table and figures ===')
    y4 = np.array([np.mean(y[t:t + 4]) for t in orig])

    def rm(k):
        return np.sqrt(np.mean((S[k, :, 2] - y4)**2))
    print(f'{no} forecasts of the average inflation over the next four quarters, '
          f'{qlab(orig[0])}-{qlab(orig[0] + 3)} to {qlab(orig[-1])}-{qlab(orig[-1] + 3)}')
    print('| Model | RMSFE | RMSFE relative to AR(4) | log predictive likelihood | '
          'difference in log predictive score against AR(4) |\n|---|---|---|---|---|')
    for k in order:
        print(f'| {labels[k]} | {rm(k):.2f} | {rm(k) / rm(5):.2f} | {np.sum(S[k, :, 3]):.1f} | '
              f'{np.sum(S[k, :, 3] - S[5, :, 3]):.1f} |')
    print('\nMean absolute change in the point forecast from one origin to the next:')
    for k in order:
        print(f'{labels[k]:<14s} {np.mean(np.abs(np.diff(S[k, :, 2]))):.3f}')
    print('\n90% predictive interval: share of the outcomes inside it, average width')
    for k in order:
        print(f'{labels[k]:<14s} {np.mean((y4 >= S[k, :, 4]) & (y4 <= S[k, :, 5])):.2f} '
              f'{np.mean(S[k, :, 5] - S[k, :, 4]):.2f}')

    # every forecast, for reuse: forecasts.csv next to this file
    nm = len(order)
    ok = np.tile(orig, nm)
    Sv = np.concatenate([S[k] for k in order])
    fcsv = pd.DataFrame({'model': np.repeat(np.array(labels)[order], no),
                         'origin': [qlab(t - 1) for t in ok], 'target_first': [qlab(t) for t in ok],
                         'target_last': [qlab(t + 3) for t in ok], 'realized': np.tile(y4, nm),
                         'point_forecast': Sv[:, 2], 'lower_90': Sv[:, 4], 'upper_90': Sv[:, 5],
                         'log_predictive_density': Sv[:, 3]})
    fcsv.to_csv(os.path.join(out, 'forecasts.csv'), index=False, float_format='%.15g',
                lineterminator='\n')
    print(f'forecasts.csv: {len(fcsv)} rows written')

    # the trend under the six trend models, whole sample
    fig, axes = plt.subplots(2, 1, figsize=(18 / 2.54, 14 / 2.54), layout='constrained')
    panels = [[0, 6, 2], [1, 3, 4]]
    for ax, pk in zip(axes, panels):
        ax.plot(tid, y, color=(.75, .75, .75), linewidth=.8, label='CPI inflation')
        for k in pk:
            if k == 4:
                ax.plot(tid[i0 + 1:], ch[4]['pistar'], color=COLORS[k], linewidth=1.3,
                        label=labels[k])
            else:                                   # the bounded model starts in 1948Q2
                tau = ch[k]['tau']
                ax.plot(tid[T - tau.shape[1]:], np.mean(tau, axis=0), color=COLORS[k],
                        linewidth=1.3, label=labels[k])
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlim(tid[0], tid[-1])
        ax.set_ylim(-10, 16)
        ax.legend(loc='upper right', ncols=2, frameon=False)
    fig.savefig(os.path.join(out, 'fig_trend.png'), dpi=150)
    plt.close(fig)

    # cumulative log predictive likelihood against AR(4), four-quarter average
    fig, ax = plt.subplots(figsize=(18 / 2.54, 9 / 2.54), layout='constrained')
    ax.axhline(0, color=(.6, .6, .6), linewidth=.8)
    for k in order[1:]:
        ax.plot(tid[orig - 1] + .25, np.cumsum(S[k, :, 3] - S[5, :, 3]), color=COLORS[k],
                linewidth=1.3, label=labels[k])
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(tid[orig[0] - 1] + .25, tid[orig[-1] - 1] + .25)
    fig.legend(loc='outside lower center', ncols=len(order) - 1, frameon=False)
    fig.savefig(os.path.join(out, 'fig_score.png'), dpi=150)
    plt.close(fig)

    print(f'\nbuild finished in {(time.perf_counter() - t0) / 60:.1f} minutes')
    sys.stdout.file.close()
    sys.stdout = sys.stdout.screen


# ---- local functions ----
class Serial:
    """apply_async of a pool, for one process: a task runs when its result is asked for"""

    def apply_async(self, fn, args=(), callback=None):
        return _Deferred(fn, args, callback)


class _Deferred:
    def __init__(self, fn, args, callback):
        self.fn, self.args, self.callback, self.done, self.value = fn, args, callback, False, None

    def get(self):
        if not self.done:
            self.value, self.done = self.fn(*self.args), True
            if self.callback:
                self.callback(self.value)
        return self.value


def value(x):
    """a result loaded from runs/, or that of a task, when it is done"""
    return x if x is None or isinstance(x, dict) else x.get()


def mat2str(x, p):
    """a row of numbers as MATLAB's mat2str(x, p) writes it"""
    return '[' + ' '.join(f'{v:.{p}g}' for v in np.ravel(x)) + ']'


def load(file, key):
    """the result saved under key, or None"""
    if os.path.exists(file):
        with np.load(file, allow_pickle=False) as s:
            if np.array_equal(s['key'], np.asarray(key, dtype=float)):
                return {k: s[k] for k in s.files if k != 'key'}
    return None


def save(file, key, r):
    """save the dict of arrays r under key, through a temporary file"""
    tmp = file[:-4] + '_part.npz'
    np.savez(tmp, key=np.asarray(key, dtype=float), **r)
    os.replace(tmp, file)


def fc_task(y, z, t, name, fc, sd):
    """the forecasts of one model from the origin t, with its run time"""
    t1 = time.perf_counter()
    r = fc_origin(y, z, t, name, fc, sd)
    return {'r': r, 'seconds': np.array(time.perf_counter() - t1)}


def chain_task(name, y, z, i0, nsim, burnin, thin, ckp, sd):
    """one whole-sample chain, in the fields the build reads"""
    if name == 'ARbound':
        r = ckp_run(y, ckp['nloop'], ckp['burnin'], thin, rng=sd)
        return {f: r[f] for f in ('sig', 'last', 'tau', 'rho', 'h', 'acc')}
    if name == 'CCK':
        r = cck_sampler(y[i0 + 1:], y[i0], z[i0 + 1:], nsim, burnin, rng=sd)
        return {f: r[f] for f in ('theta', 'last', 'pistar', 'acc')}
    res = ssm.models.uc(y, **uc_options(name), nsim=nsim, burnin=burnin, thin=thin, horizon=0,
                        rng=sd)
    return {'phi': res.params, 'tau': res.draws.tau, 'sdh': res.draws.sdh, 'sdg': res.draws.sdg,
            'last': res.last, 'acc': np.array([res.acc.psi, res.acc.gap_phi, res.acc.trend_phi])}


def check_task(name, y, z, i0, chk, sd):
    """Part 0 (b) for one model: the largest difference between the distribution functions of
    the predictive mixtures and of the simulated paths, next quarter and four-quarter average"""
    r = stream(sd)
    T = y.size
    if name == 'ARbound':
        out = ckp_run(y, chk['ckp'], chk['burnin'], None, rng=r)
        def fk(): return ckp_forecast(out, y[-1], rng=r)
        def sk(): return sim_ckp(out, y[-1], rng=r)
    elif name == 'CCK':
        out = cck_sampler(y[i0 + 1:T], y[i0], z[i0 + 1:T], chk['nsim'], chk['burnin'], rng=r)
        def fk(): return cck_forecast(out, y[-1], rng=r)
        def sk(): return sim_cck(out, y[-1], rng=r)
    elif name == 'AR4':
        f6 = ar_model(y, 4, chk['nsim'], chk['burnin'], rng=r)
        def fk(): return f6
        def sk(): return sim_ar(f6, y, rng=r)
    else:
        out = ssm.models.uc(y, **uc_options(name), nsim=chk['nsim'], burnin=chk['burnin'],
                            horizon=0, rng=r)
        def fk(): return four_quarter(out, r)
        def sk(): return sim_uc(out, rng=r)
    F, S = [], []
    for _ in range(chk['R']):
        F.append(fk())
        S.append(sk())
    p = np.arange(1, 20) / 20
    d = np.zeros(2)
    for h, (fm, fv, sy) in enumerate((('m1', 'v1', 'y1'), ('m4', 'v4', 'y4'))):
        mm = np.concatenate([f[fm] for f in F])
        sv = np.sqrt(np.concatenate([f[fv] for f in F]))
        q = np.quantile(np.concatenate([s[sy] for s in S]), p, method='hazen')
        Fq = np.array([np.mean(ndtr((x - mm) / sv)) for x in q])
        d[h] = np.max(np.abs(Fq - p))
    return d


def four_quarter(res, rng):
    """the predictive densities of y_{T+1} and of the average of y_{T+1}, ..., y_{T+4}"""
    fc = ssm.models.uc_forecast(res, 4, rng=rng)
    return ssm.Struct(m1=fc.m[:, 0], v1=fc.v[:, 0], m4=fc.mavg, v4=fc.vavg)


def sim_uc(out, rng=None):
    """one path of y_{T+1}, ..., y_{T+4} per posterior draw of ssm.models.uc, by forward
    simulation of every state; returns y_{T+1} and the four-quarter average"""
    r = stream(rng)
    ph = np.atleast_2d(np.asarray(out['params'], dtype=float))
    last = np.atleast_2d(np.asarray(out['last'], dtype=float))
    n, j, m = ph.shape[0], 0, out['spec']
    x, xT = [None, None], [last[:, 1], last[:, 2]]
    for i, c in enumerate(('gap', 'trend')):
        k = m[c]['type']
        x[i], prev = np.zeros((n, 4)), xT[i]
        for q in range(4):
            if k == 'const':
                prev = ph[:, j]
            elif k == 'rw':
                prev = prev + np.sqrt(np.exp(ph[:, j + 1])) * r.randn(n)
            else:
                prev = (ph[:, j] + np.tanh(ph[:, j + 1]) * (prev - ph[:, j])
                        + np.sqrt(np.exp(ph[:, j + 2])) * r.randn(n))
            x[i][:, q] = prev
        j += {'const': 1, 'rw': 2, 'ar1': 3}[k]
    psi = np.tanh(ph[:, -1]) if m['ma'] else np.zeros(n)
    tau, u, yy = last[:, 0], last[:, 3], np.zeros((n, 4))
    for q in range(4):
        tau = tau + np.sqrt(np.exp(x[1][:, q])) * r.randn(n)
        un = np.sqrt(np.exp(x[0][:, q])) * r.randn(n)
        yy[:, q] = tau + un + psi * u
        u = un
    return ssm.Struct(y1=yy[:, 0], y4=np.mean(yy, axis=1))


def sim_ckp(r, yT, rng=None):
    """the same for the bounded model"""
    g = stream(rng)
    sig, last = np.asarray(r['sig'], dtype=float), np.asarray(r['last'], dtype=float)
    n = sig.shape[0]
    tau, rho, h = last[:, 0], last[:, 1], last[:, 2]
    c, yy = yT - tau, np.zeros((n, 4))
    for q in range(4):
        tau = ssm.tnormrnd(tau, sig[:, 0], 0, 5, rng=g)
        rho = ssm.tnormrnd(rho, sig[:, 1], 0, 1, rng=g)
        h = h + np.sqrt(sig[:, 2]) * g.randn(n)
        c = rho * c + np.exp(h / 2) * g.randn(n)
        yy[:, q] = tau + c
    return ssm.Struct(y1=yy[:, 0], y4=np.mean(yy, axis=1))


def sim_cck(out, piT, rng=None):
    """the same for M1 of Chan, Clark and Koop (2018)"""
    r = stream(rng)
    last, th = np.asarray(out['last'], dtype=float), np.asarray(out['theta'], dtype=float)
    n = last.shape[0]
    ps, b, lv, ln = last[:, 0], last[:, 1], last[:, 2], last[:, 3]
    c, yy = piT - ps, np.zeros((n, 4))
    for q in range(4):
        lv = lv + np.sqrt(th[:, 9]) * r.randn(n)
        ln = ln + np.sqrt(th[:, 10]) * r.randn(n)
        b = ssm.tnormrnd(b, th[:, 7], 0, 1, rng=r)
        ps = ps + np.exp(ln / 2) * r.randn(n)
        c = b * c + np.exp(lv / 2) * r.randn(n)
        yy[:, q] = ps + c
    return ssm.Struct(y1=yy[:, 0], y4=np.mean(yy, axis=1))


def sim_ar(f, y, rng=None):
    """the same for the AR(4)"""
    r = stream(rng)
    beta = np.atleast_2d(np.asarray(f['beta'], dtype=float))
    sig2 = np.asarray(f['sig2'], dtype=float)
    n, p = beta.shape[0], beta.shape[1] - 1
    lag, yy = np.tile(np.asarray(y, dtype=float)[::-1][:p], (n, 1)), np.zeros((n, 4))
    for q in range(4):
        yy[:, q] = beta[:, 0] + np.sum(beta[:, 1:] * lag, axis=1) + np.sqrt(sig2) * r.randn(n)
        lag = np.column_stack([yy[:, q], lag[:, :-1]])
    return ssm.Struct(y1=yy[:, 0], y4=np.mean(yy, axis=1))


if __name__ == '__main__':
    main()
