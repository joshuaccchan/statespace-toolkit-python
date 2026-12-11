"""build - regenerate the figures and numbers of tutorials/sv_volatility/README.md

Five stochastic volatility models of the daily return on the dollar-euro exchange rate, 100 times
the log change in the ECB reference rate (data/USDEUR_daily.csv), against the exponentially
weighted moving average (EWMA) of RiskMetrics. SV, SV-t and SV-MA are models of Chan and Grant
(2016), with their priors, which are the defaults of ssm.models.sv; SV-RW and SV-RW-t have a
random-walk log-volatility. At each origin from the last day of 2019 to the day before the last,
every model is estimated on all the returns up to the origin, an expanding window as in the
forecasting code of Chan and Grant (2016), and forecasts the next day's return by
ssm.models.sv_forecast. The forecasts are scored by the log predictive likelihood, as in Chan and
Grant (2016), and the variance forecasts by QLIKE and the squared error against the squared
return (Patton, 2011). Part 0 checks the predictive distributions; Part 1 runs one chain per model
on the whole sample; Part 2 runs the recursive forecasts, on parallel workers, saved in runs/
so that an interrupted build resumes; Part 3 prints the tables and draws the figures,
written next to this file. For Figure 2 it reruns the SV and SV-t chains of one origin, with
their seeds of Part 2. Everything printed goes to a log in the temporary directory.

Usage, from the root of the repository:  python tutorials/sv_volatility/build.py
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
from scipy.stats import kurtosis  # noqa: E402

import statespace_toolkit as ssm  # noqa: E402

TDIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(TDIR))
sys.path.insert(0, TDIR)
from sv_helpers import ewma, fc_origin, stream, sv_options, window  # noqa: E402

DATA_MD5 = '8a04267a3330ce6945fbeafb051288bc'
COLORS = [(0, .447, .741), (.85, .325, .098), (.929, .694, .125), (.494, .184, .556),
          (.466, .674, .188), (.301, .745, .933)]           # MATLAB's lines(6)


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


def ds(d):
    return str(np.datetime64(d, 'D'))


def main():
    # a test run: with SV_VOLATILITY_SMOKE set to a folder, the last 60 origins with short
    # chains, everything written to that folder
    smoke = os.environ.get('SV_VOLATILITY_SMOKE', '')
    out = smoke or TDIR
    log = os.path.join(tempfile.gettempdir(),
                       'statespace_toolkit_python_sv_volatility_build_log.txt')
    sys.stdout = Tee(log)
    print(f'build.py of tutorials/sv_volatility, {datetime.datetime.now():%Y-%m-%d %H:%M}, '
          f'Python {platform.python_version()}, NumPy {np.__version__}, '
          f'SciPy {scipy.__version__}, statespace_toolkit {ssm.__version__}')
    t0 = time.perf_counter()

    # settings
    seed = 20261114
    names = ['EWMA', 'SV', 'SV-t', 'SV-RW', 'SV-RW-t', 'SV-MA']
    nm = len(names)
    issv = list(range(1, nm))
    W = np.inf                                  # estimation window: every return up to the origin
    whole = dict(nsim=10000, burnin=1000)       # whole sample, the run length of Chan and
                                                # Grant (2016)
    fc = dict(nsim=5000, burnin=1000)           # each origin
    first_target = np.datetime64('2020-01-01')  # the first day forecast is the first after this
    blk = 50                                    # origins per file in runs/
    cver = 1                                    # cache version, in every key
    workers = max(1, (os.cpu_count() or 1) - 4)  # worker processes; 1 runs the forecasts in turn
    if smoke:
        whole, fc = dict(nsim=500, burnin=100), dict(nsim=100, burnin=50)
        print(f'SV_VOLATILITY_SMOKE: the last 60 origins, short chains, output to {smoke}')

    file = os.path.join(REPO, 'data', 'USDEUR_daily.csv')
    with open(file, 'rb') as f:
        assert hashlib.md5(f.read()).hexdigest() == DATA_MD5, \
            'build: data/USDEUR_daily.csv is not the file this page was built from'
    data = pd.read_csv(file, float_precision='round_trip')
    ok = data['USD_EUR'].notna().to_numpy()
    p = data['USD_EUR'].to_numpy(dtype=float)[ok]
    d = pd.to_datetime(data['observation_date']).to_numpy().astype('datetime64[D]')[ok]
    y = 100 * np.diff(np.log(p))
    dates = d[1:]
    T = y.size
    print(f'{T} daily returns, {ds(dates[0])} to {ds(dates[-1])}: mean {np.mean(y):.4f}, '
          f'sd {np.std(y, ddof=1):.3f}, kurtosis {kurtosis(y, fisher=False):.2f}, '
          f'first autocorrelation {np.corrcoef(y[:-1], y[1:])[0, 1]:.3f}')
    print(f'mean squared return {np.mean(y**2):.4f}; {np.sum(y == 0)} returns are zero')

    # ---- Part 0: checks ----
    print('\n=== Part 0: checks ===')
    # (a) the EWMA recursion against its loop
    yw = y[window(T, W):T]
    s2 = np.mean(yw**2)
    for x in yw:
        s2 = .94 * s2 + .06 * x**2
    assert abs(ewma(yw, .94) / s2 - 1) < 1e-12, \
        'build: the EWMA variance differs from its recursion'
    print(f'(a) EWMA variance for the day after the sample: {ewma(yw, .94):.4f}, '
          f'the recursion {s2:.4f}')

    # (b) each stochastic volatility model, on the window of the last origin: the predictive
    # distribution of ssm.models.sv_forecast against y_{T+1} simulated forward from the same
    # draws, compared by the distribution functions at the 5th, ..., 95th percentiles of the
    # simulated values
    R, pr = 20, np.arange(1, 20) / 20
    for k in issv:
        r = stream(seed + k)
        res = ssm.models.sv(yw, **sv_options(names[k]), nsim=2000, burnin=1000, rng=r)
        F, ys = [], np.zeros((2000, R))
        for i in range(R):
            F.append(ssm.models.sv_forecast(res, rng=r))
            ys[:, i] = sim_next(res, r)
        q = np.quantile(ys, pr, method='hazen')
        Fq = np.mean([f.cdf(q) for f in F], axis=0)
        dk = np.max(np.abs(Fq - pr))
        assert dk < .01, \
            f'build: the predictive distribution of {names[k]} differs from simulated values'
        print(f'(b) {names[k]:<8s} largest difference in the distribution function: {dk:.4f}')

    # ---- Part 1: the whole sample ----
    print('\n=== Part 1: the whole sample ===')
    rdir = os.path.join(out, 'runs')
    os.makedirs(rdir, exist_ok=True)
    ch = [None] * nm
    for k in issv:
        ch[k] = cached(os.path.join(rdir, names[k].replace('-', '_') + '_chain.npz'),
                       [whole['nsim'], whole['burnin'], seed + k, cver],
                       functools.partial(run_chain, y, names[k], whole, seed + k))
        P = ch[k]['params']
        q = np.quantile(P, [.05, .95], axis=0, method='hazen')
        print(f"{names[k]:<8s} {whole['nsim']} draws after {whole['burnin']} burn-in; "
              'posterior mean (90% interval):')
        for j, pn in enumerate(ch[k]['param_names']):
            print(f'    {pn:<7s} {np.mean(P[:, j]):8.4f} ({q[0, j]:.4f}, {q[1, j]:.4f})')
        IF = ssm.inefficiency_factor(P, 100)
        print('    inefficiency factors (Bartlett, 100 lags): ['
              + ' '.join(f'{v:.3g}' for v in IF) + ']')
        for f, a in zip(ch[k]['acc_names'], ch[k]['acc']):
            print(f'    acceptance of {f}: {a:.2f}')

    # ---- Part 2: the recursive forecasts ----
    print('\n=== Part 2: recursive forecasts ===')
    i0 = int(np.flatnonzero(dates > first_target)[0])
    orig = np.arange(i0, T)                         # the forecast of y[t] is made from y[:t]
    if smoke:
        orig = orig[-60:]
    no = orig.size
    wl = 'all returns up to the origin' if np.isinf(W) else f'the last {W} returns'
    print(f"{no} origins, {ds(dates[orig[0] - 1])} to {ds(dates[orig[-1] - 1])}; targets "
          f"{ds(dates[orig[0]])} to {ds(dates[orig[-1]])}; estimated on {wl}; {fc['nsim']} draws "
          f"after {fc['burnin']}")
    sc = np.full((no, 7, nm), np.nan)               # [m v lpl q01 q05 q95 q99] by origin and model
    nb = -(-no // blk)
    blocks = [np.arange(b * blk, min((b + 1) * blk, no)) for b in range(nb)]
    files = [os.path.join(rdir, f'fc_block_{b + 1:03d}.npz') for b in range(nb)]
    keys = [[W, fc['nsim'], fc['burnin'], seed, cver, orig[i[0]], orig[i[-1]]] for i in blocks]
    saved = [load(files[b], keys[b]) for b in range(nb)]
    todo = [orig[i] for b in range(nb) if saved[b] is None for i in blocks[b]]
    one = functools.partial(run_origin, y=y, W=W, names=names, fc=fc, seed=seed)
    nw = min(workers, len(todo))
    pool = multiprocessing.get_context('spawn').Pool(nw) if nw > 1 else None
    if todo:
        print(f'{len(todo)} origins to compute, on {nw} worker process' + ('es' if nw > 1 else ''))
    res_it = pool.imap(one, todo) if pool else map(one, todo)
    t1 = time.perf_counter()
    try:
        for b in range(nb):
            idx = blocks[b]
            if saved[b] is None:
                saved[b] = {'sc': np.stack([next(res_it) for _ in idx])}
                save(files[b], keys[b], saved[b])
            sc[idx] = saved[b]['sc']
            print(f'block {b + 1} of {nb}, {ds(dates[orig[idx[0]] - 1])} to '
                  f'{ds(dates[orig[idx[-1]] - 1])}, '
                  f'{(time.perf_counter() - t1) / 60:.1f} minutes so far')
    finally:
        if pool:
            pool.terminate()

    # ---- Part 3: table and figures ----
    print('\n=== Part 3: table and figures ===')
    yy = y[orig]
    m, v, lpl = sc[:, 0, :], sc[:, 1, :], sc[:, 2, :]
    f2 = v + m**2                                   # the forecast of the squared return
    ql = np.log(f2) + yy[:, None]**2 / f2           # QLIKE, up to terms free of the forecast
    se = (yy[:, None]**2 - f2)**2
    in90 = (yy[:, None] >= sc[:, 4, :]) & (yy[:, None] <= sc[:, 5, :])
    in98 = (yy[:, None] >= sc[:, 3, :]) & (yy[:, None] <= sc[:, 6, :])
    L = 10                                          # lags of the Newey-West standard errors

    def nwse(x):                                    # the standard error of the mean of x
        return float(np.sqrt(ssm.specvar0(x, L))[0])

    print(f'{no} one-day-ahead forecasts, {ds(dates[orig[0]])} to {ds(dates[orig[-1]])}; '
          f'standard errors: Newey-West, Bartlett, {L} lags')
    print('| Model | Log predictive likelihood | Difference against EWMA (s.e.) | '
          'QLIKE difference against EWMA (s.e.) | MSE relative to EWMA | 90% interval coverage | '
          '98% interval coverage |\n|---|---|---|---|---|---|---|')
    for k in range(nm):
        dl, dq = lpl[:, k] - lpl[:, 0], ql[:, k] - ql[:, 0]
        c = ['0.0', '0.0000']
        if k > 0:
            c = [f'{np.sum(dl):.1f} ({no * nwse(dl):.1f})', f'{np.mean(dq):.4f} ({nwse(dq):.4f})']
        print(f'| {names[k]} | {np.sum(lpl[:, k]):.1f} | {c[0]} | {c[1]} | '
              f'{np.mean(se[:, k]) / np.mean(se[:, 0]):.3f} | {np.mean(in90[:, k]):.3f} | '
              f'{np.mean(in98[:, k]):.3f} |')
    # pairs of models that differ in one feature: (feature, model, the model compared with)
    pairs = [('Student-t errors', 'SV-t', 'SV'),
             ('Student-t errors', 'SV-RW-t', 'SV-RW'),
             ('Random-walk log-volatility', 'SV-RW', 'SV'),
             ('Random-walk log-volatility', 'SV-RW-t', 'SV-t'),
             ('MA(1) errors', 'SV-MA', 'SV')]
    print('\nPairs of models that differ in one feature:')
    print('| Feature | Comparison | Log predictive likelihood difference (s.e.) | '
          'QLIKE mean difference (s.e.) |\n|---|---|---|---|')
    for feat, ma, mb in pairs:
        a, b = names.index(ma), names.index(mb)
        dl, dq = lpl[:, a] - lpl[:, b], ql[:, a] - ql[:, b]
        print(f'| {feat} | {ma} minus {mb} | {np.sum(dl):.1f} ({no * nwse(dl):.1f}) | '
              f'{np.mean(dq):.4f} ({nwse(dq):.4f}) |')
    print('\nCorrelation of the forecast volatility with |y(t+1)|:')
    for k in range(nm):
        print(f'{names[k]:<8s} {np.corrcoef(np.sqrt(f2[:, k]), np.abs(yy))[0, 1]:.3f}')
    td = dates[orig]                                # the target days
    yr = td.astype('datetime64[Y]').astype(int) + 1970
    print('\nLog predictive likelihood by year, difference against EWMA:')
    for yv in np.unique(yr):
        j = yr == yv
        print(f'{yv} ({np.sum(j):3d} days) '
              + ''.join(f'{x:8.1f}' for x in np.sum(lpl[j][:, issv] - lpl[j, :1], axis=0)))

    # the days on which SV-t gains most on the EWMA, with the volatility forecasts for each of
    # them and for the day after
    ix = [names.index(s) for s in ('EWMA', 'SV', 'SV-t')]
    g = lpl[:, ix[2]] - lpl[:, ix[0]]
    j = np.argsort(-g, kind='stable')[:10]
    vf = np.sqrt(f2[:, ix])
    print(f'\nSV-t against EWMA: a higher log predictive likelihood on {np.sum(g > 0)} of {no} '
          f'days; the 10 largest gains add up to {np.sum(g[j]):.1f} of {np.sum(g):.1f}')
    print('| Day | Return | Return over the EWMA volatility | Gain | Volatility forecast: EWMA | '
          'SV | SV-t | For the next day: EWMA | SV | SV-t |\n'
          '|---|---|---|---|---|---|---|---|---|---|')
    for i in j:
        nx = vf[i + 1] if i < no - 1 else np.full(3, np.nan)
        print(f'| {ds(td[i])} | {yy[i]:.2f} | {yy[i] / vf[i, 0]:.1f} | {g[i]:.1f} | '
              + ' | '.join(f'{x:.2f}' for x in np.r_[vf[i], nx]) + ' |')

    # every forecast, for reuse: forecasts.csv next to this file
    rep = np.repeat(np.arange(nm), no)              # model by model, origin by origin
    io = np.tile(np.arange(no), nm)
    fcsv = pd.DataFrame({'model': np.array(names)[rep],
                         'origin': [ds(x) for x in dates[orig - 1][io]],
                         'target': [ds(x) for x in td[io]], 'realized': yy[io],
                         'mean': m.ravel(order='F'), 'variance': v.ravel(order='F'),
                         'log_predictive_density': lpl.ravel(order='F')})
    for jj, nmj in zip(range(3, 7), ['lower_98', 'lower_90', 'upper_90', 'upper_98']):
        fcsv[nmj] = sc[:, jj, :].ravel(order='F')
    fcsv.to_csv(os.path.join(out, 'forecasts.csv'), index=False, float_format='%.15g',
                lineterminator='\n')
    print(f'forecasts.csv: {len(fcsv)} rows written')

    # Figure 1: the cumulative log predictive likelihood against the EWMA
    fig, ax = plt.subplots(figsize=(18 / 2.54, 10 / 2.54), layout='constrained')
    for k in issv:
        ax.plot(td, np.cumsum(lpl[:, k] - lpl[:, 0]), color=COLORS[k], linewidth=1.3,
                label=names[k])
    ax.axhline(0, color=(.6, .6, .6), linewidth=.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(td[0], td[-1])
    fig.legend(loc='outside lower center', ncols=len(issv), frameon=False)
    fig.savefig(os.path.join(out, 'fig_score.png'), dpi=150)
    plt.close(fig)

    # Figure 2: the day of the largest gain of SV-t over the EWMA. (a) The log predictive
    # densities of the EWMA, SV and SV-t for that day, recomputed with the seeds of Part 2;
    # (b) their volatility forecasts from 20 days before that day to 40 days after it
    i1 = int(np.argmax(g))
    t1 = int(orig[i1])
    xg = np.round(np.arange(-350, 351) / 100, 2)
    lg = cached(os.path.join(rdir, f'density_{t1}.npz'),
                [W, fc['nsim'], fc['burnin'], seed, cver, t1, xg[0], xg[-1], xg.size],
                functools.partial(day_density, y, t1, W, [names[k] for k in ix], ix, fc, seed,
                                  xg))['lg']
    d1 = np.max(np.abs(lg[-1] - lpl[i1, ix]))
    w = np.arange(max(0, i1 - 20), min(no, i1 + 41))
    print(f'\n{ds(td[i1])}, the largest gain of SV-t: log predictive densities at the outcome '
          + ''.join(f'{x:.2f} ' for x in lg[-1])
          + f'(EWMA, SV, SV-t), recomputed; largest difference from Part 2 {d1:.1e}; gains over '
          f'the EWMA: SV {lg[-1, 1] - lg[-1, 0]:.1f}, SV-t {lg[-1, 2] - lg[-1, 0]:.1f}; panel (b) '
          f'{ds(td[w[0]])} to {ds(td[w[-1]])}')
    assert d1 < 1e-8, 'build: the recomputed densities differ from those of Part 2'
    day = pd.Timestamp(td[i1])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18 / 2.54, 9 / 2.54), layout='constrained')
    hd = [ax1.plot(xg, lg[:-1, i], color=COLORS[ix[i]], linewidth=1.3)[0] for i in range(3)]
    hy = ax1.axvline(yy[i1], linestyle='--', color=(.3, .3, .3), linewidth=.8)
    ax1.set_xlim(xg[0], xg[-1])
    ax1.set_xlabel('return')
    ax1.set_title(f'(a) Log predictive density, {day.day} {day:%B %Y}', fontsize=10)
    hb = ax2.bar(td[w], np.abs(yy[w]), width=.8, color=(.8, .8, .8), edgecolor='none')
    for i in range(3):
        ax2.plot(td[w], vf[w, i], color=COLORS[ix[i]], linewidth=1.3)
    one_day = np.timedelta64(1, 'D')
    ax2.set_xlim(td[w[0]] - one_day, td[w[-1]] + one_day)
    one_month = np.timedelta64(1, 'M')
    ticks = np.arange(td[w[0]].astype('datetime64[M]') + one_month,
                      td[w[-1]].astype('datetime64[M]') + one_month).astype('datetime64[D]')
    ax2.set_xticks(ticks, [f'{x.day} {x:%b %Y}' for x in pd.to_datetime(ticks)])
    ax2.set_title('(b) Volatility forecast and absolute return', fontsize=10)
    for ax in (ax1, ax2):
        ax.spines[['top', 'right']].set_visible(False)
    fig.legend(hd + [hb, hy], [names[k] for k in ix] + ['absolute return', 'outcome'],
               loc='outside lower center', ncols=5, frameon=False)
    fig.savefig(os.path.join(out, 'fig_largest_gain.png'), dpi=150)
    plt.close(fig)

    print(f'\nbuild finished in {(time.perf_counter() - t0) / 60:.1f} minutes')
    sys.stdout.file.close()
    sys.stdout = sys.stdout.screen


# ---- local functions ----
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


def cached(file, key, fun):
    """load the result saved under key, or compute it and save it"""
    r = load(file, key)
    if r is None:
        r = fun()
        save(file, key, r)
    return r


def run_chain(y, name, whole, sd):
    """one whole-sample chain of ssm.models.sv, in the fields the build reads"""
    res = ssm.models.sv(y, **sv_options(name), nsim=whole['nsim'], burnin=whole['burnin'], rng=sd)
    return dict(params=res.params, param_names=np.array(res.param_names),
                sdh_mean=res.sdh_mean, acc_names=np.array(list(res.acc)),
                acc=np.array(list(res.acc.values())))


def run_origin(t, y, W, names, fc, seed):
    """the forecasts of every model from the origin t, a 7 x nm array, one origin per task of
    the worker processes; model k is seeded with seed + 10000*k + t"""
    return np.column_stack([fc_origin(y, t, W, nm, fc, seed + 10000 * k + t)
                            for k, nm in enumerate(names)])


def day_density(y, t, W, nms, kk, fc, seed, x):
    """the log predictive densities for y[t] of the models nms, at x and, in the last row, at
    y[t]; model nms[k] is model kk[k] of the build, with its seed of Part 2"""
    yw = y[window(t, W):t]
    lg = np.full((x.size + 1, len(nms)), np.nan)
    for k, name in enumerate(nms):
        if name == 'EWMA':
            v = ewma(yw, .94)
            s = np.sqrt(v)

            def lp(z):
                return -.5 * np.log(2 * np.pi * v) - .5 * (z / s)**2
        else:
            r = stream(seed + 10000 * kk[k] + t)
            res = ssm.models.sv(yw, **sv_options(name), nsim=fc['nsim'], burnin=fc['burnin'], rng=r)
            lp = ssm.models.sv_forecast(res, rng=r).logpdf
        lg[:, k] = lp(np.r_[x, y[t]])
    return {'lg': lg}


def sim_next(res, rng):
    """y_{T+1} simulated forward from each posterior draw of ssm.models.sv"""
    r = stream(rng)
    P = res['params']
    n = P.shape[0]
    m = res['spec']
    names = list(res['param_names'])

    def g(s):
        return P[:, names.index(s)]
    mu = rho = psi = np.zeros(n)
    if m['mean']:
        mu = g('mu')
    if m['errors'] == 'arma':
        rho = g('rho')
    if m['errors'] != 'iid':
        psi = g('psi')
    last = res['last']
    hT = last[:, 0]
    a = g('mu_h') + g('phi') * (hT - g('mu_h')) if m['vol'] == 'ar1' else hT
    h = a + np.sqrt(g('sig2_h')) * r.randn(n)
    lam = 1 / r.gamrnd(g('nu') / 2, 2 / g('nu')) if m['dist'] == 't' else 1
    return mu + rho * last[:, 1] + psi * last[:, 2] + np.sqrt(lam) * np.exp(h / 2) * r.randn(n)


if __name__ == '__main__':
    main()
