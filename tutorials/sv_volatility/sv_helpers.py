"""sv_helpers - the helpers of build.py and your_data.py: the EWMA variance, the options of each
model and the forecast from one origin."""

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.special import ndtr

import statespace_toolkit as ssm


def ewma(y, lam):
    """ewma - the RiskMetrics variance of the day after y[-1], with mean zero:
    s2_{k+1} = lam*s2_k + (1 - lam)*y_k^2, started at s2_1 = mean(y**2), the mean squared
    return of all of y"""
    y2 = np.asarray(y, dtype=float) ** 2
    s = lfilter([1 - lam], [1, -lam], y2, zi=[lam * np.mean(y2)])[0]
    return float(s[-1])


def sv_options(name):
    """sv_options - the keyword arguments of ssm.models.sv for each stochastic volatility model of
    the tutorial; every model keeps the default priors and a mean"""
    o = {'SV': {}, 'SV-t': {'dist': 't'}, 'SV-RW': {'vol': 'rw'},
         'SV-RW-t': {'vol': 'rw', 'dist': 't'}, 'SV-MA': {'errors': 'ma'}}
    if name not in o:
        raise ValueError(f"sv_options: unknown model '{name}'")
    return dict(o[name])


def fc_origin(y, t, W, name, fc, rng=None):
    """fc_origin - estimate one model on the W returns y[t-W:t], or on all the returns y[:t]
    when W = inf, and forecast y[t]: r = [m v lpl q01 q05 q95 q99], the mean and variance
    of the predictive distribution, the log of the predictive density at y[t] (NaN when
    t = len(y)), and the 1st, 5th, 95th and 99th percentiles of the predictive
    distribution. The stochastic volatility models keep fc['nsim'] draws after fc['burnin'],
    from a chain drawn with rng (None, an integer seed, a numpy.random.Generator or a
    ssm.Stream); 'EWMA' needs no draws."""
    y = np.asarray(y, dtype=float)
    yw = y[window(t, W):t]
    if name == 'EWMA':
        m, v = 0.0, ewma(yw, .94)
        s = np.sqrt(v)

        def lp(x):
            return -.5 * np.log(2 * np.pi * v) - .5 * (np.asarray(x) / s)**2

        def F(x):
            return ndtr(np.asarray(x) / s)
    else:
        r = stream(rng)
        res = ssm.models.sv(yw, **sv_options(name), nsim=fc['nsim'], burnin=fc['burnin'], rng=r)
        f = ssm.models.sv_forecast(res, rng=r)
        m, v = np.mean(f.m), np.mean(f.v) + np.var(f.m)
        lp, F = f.logpdf, f.cdf
    out = np.full(7, np.nan)
    out[:2] = m, v
    if t < y.size:
        out[2] = np.ravel(lp(y[t]))[0]
    for j, p in enumerate((.01, .05, .95, .99)):
        out[3 + j] = brentq(lambda q: np.ravel(F(q))[0] - p, m - 50 * np.sqrt(v),
                            m + 50 * np.sqrt(v), xtol=1e-15)
    return out


def window(t, W):
    """the first position of the estimation window of origin t: 0 when W = inf"""
    return 0 if np.isinf(W) else max(0, t - int(W))


def stream(rng):
    """the ssm.Stream behind an rng argument, so that the chain and the forecast share it"""
    if isinstance(rng, ssm.Stream):
        return rng
    if isinstance(rng, np.random.Generator):
        return ssm.Stream(rng)
    return ssm.Stream(np.random.default_rng(rng))
