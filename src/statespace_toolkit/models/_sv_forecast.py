import numpy as np
from scipy import special, stats

from .._rng import as_rng
from .._struct import Struct


def sv_forecast(res, rng=None):
    """ssm.models.sv_forecast - the predictive distribution of y_{T+1} at each posterior draw of
    ssm.models.sv. Written for this toolkit.

      f = ssm.models.sv_forecast(res)
      f = ssm.models.sv_forecast(res, rng)

      res : the output of ssm.models.sv, or any Struct or dict with its keys spec, params,
            param_names and last
      rng : None, an integer seed, a numpy.random.Generator or a ssm.Stream
      f.m      : nsim-vector of the means of y_{T+1} given each draw, mu + rho*e_T + psi*u_T
      f.h      : nsim-vector of draws of h_{T+1}, one per draw
      f.nu     : nsim-vector of degrees of freedom, inf under normal errors
      f.v      : nsim-vector of the variances of y_{T+1} given each draw, with h_{T+1}
                 integrated out
      f.logpdf : function; f.logpdf(x) is the log predictive density at each element of x
      f.cdf    : function; f.cdf(x) is the predictive distribution function at each element of x

    Given a draw and h_{T+1}, y_{T+1} is normal with mean f.m and variance exp(h_{T+1}), or
    Student-t with f.nu degrees of freedom, location f.m and scale exp(h_{T+1}/2). The mean of
    h_{T+1} is a = mu_h + phi*(h_T - mu_h) under an AR(1) and a = h_T under a random walk, so
    f.v = exp(a + sig2_h/2), times nu/(nu - 2) under Student-t errors. The predictive density
    is the equally weighted mixture of the densities given f.h over the draws. Its mean is
    mean(f.m) and its variance mean(f.v) + var(f.m). Random numbers: randn(nsim).
    """
    r = as_rng(rng)
    names = res['param_names']
    names = [names] if isinstance(names, str) else list(names)
    P = np.asarray(res['params'], dtype=float)
    P = P.reshape(-1, len(names))
    last = np.asarray(res['last'], dtype=float).reshape(-1, 3)
    n = P.shape[0]
    m = res['spec']

    def col(name):
        return P[:, names.index(name)]
    hT, eT, uT = last[:, 0], last[:, 1], last[:, 2]
    mu = col('mu') if m['mean'] else np.zeros(n)
    f = Struct()
    if m['errors'] == 'iid':
        f.m = mu
    elif m['errors'] == 'ma':
        f.m = mu + col('psi') * uT
    else:
        f.m = mu + col('rho') * eT + col('psi') * uT
    s2 = col('sig2_h')
    if m['vol'] == 'ar1':
        muh = col('mu_h')
        a = muh + col('phi') * (hT - muh)
    else:
        a = hT
    f.h = a + np.sqrt(s2) * r.randn(n)
    f.v = np.exp(a + s2 / 2)
    is_t = m['dist'] == 't'
    if is_t:
        f.nu = col('nu')
        f.v = f.v * f.nu / (f.nu - 2)
    else:
        f.nu = np.full(n, np.inf)
    mm, s, nu = f.m, np.exp(f.h / 2), f.nu
    f.logpdf = lambda x: _logpdf(x, mm, s, nu, is_t)
    f.cdf = lambda x: _cdf(x, mm, s, nu, is_t)
    return f


def _logpdf(x, m, s, nu, is_t):
    """the log of the mean over draws of the density at each element of x"""
    x = np.atleast_1d(np.asarray(x, dtype=float)).ravel()[None, :]
    m, s, nu = m[:, None], s[:, None], nu[:, None]
    z = (x - m) / s
    if is_t:
        lw = (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - .5 * np.log(nu * np.pi)
              - np.log(s) - (nu + 1) / 2 * np.log1p(z**2 / nu))
    else:
        lw = -.5 * np.log(2 * np.pi) - np.log(s) - .5 * z**2
    c = np.max(lw, axis=0)
    return c + np.log(np.mean(np.exp(lw - c), axis=0))


def _cdf(x, m, s, nu, is_t):
    """the mean over draws of the distribution function at each element of x"""
    x = np.atleast_1d(np.asarray(x, dtype=float)).ravel()[None, :]
    z = (x - m[:, None]) / s[:, None]
    if is_t:
        return np.mean(stats.t.cdf(z, nu[:, None]), axis=0)
    return np.mean(special.ndtr(z), axis=0)
