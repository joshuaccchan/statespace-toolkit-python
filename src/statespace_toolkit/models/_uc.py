import numpy as np
import scipy.sparse as sp
from scipy.signal import lfilter

from .._diffmat import diffmat
from .._ksc_ar1_mean import ksc_ar1_mean
from .._ksc_rw_h0 import ksc_rw_h0
from .._ma_params import ma_params
from .._rng import as_rng
from .._simulate_states import simulate_states
from .._struct import Struct
from ._mix import mixquantile
from ._uc_forecast import uc_forecast


def uc(y, gap='rw', trend='rw', ma=False, prior=None, nsim=10000, burnin=1000, rng=None, thin=0,
       horizon=4, quantiles=(.05, .1, .5, .9, .95)):
    """ssm.models.uc - posterior sampler for an unobserved components model, a random-walk trend
    plus a gap whose log variances can each be constant or vary over time, with an optional
    MA(1) term in the gap, and its forecasts. Its special cases include UC and UCSV (Stock and
    Watson, 2007), and its gap can have the MA(1) errors with stochastic volatility of Chan
    (2013). Written for this toolkit.

      res = ssm.models.uc(y)
      res = ssm.models.uc(y, gap='rw', trend='const', ma=False, nsim=20000, burnin=5000,
                          horizon=4)

      y : T-vector

      gap     : the log variance h_t of the gap: 'const', 'rw' (a random walk) or 'ar1' (a
                stationary AR(1)); default 'rw'
      trend   : the log variance g_t of the trend innovations, the same choices; default 'rw'
      ma      : True adds the term psi*u_{t-1} to the gap; default False
      prior   : dict with any of the keys gap and trend, each a dict with any of nu and S, m0
                and V0, phi0 and Vphi (see the model below), and tau1, a dict with any of a0,
                b0, V1a and V1b
      nsim    : draws kept, default 10000;  burnin : draws discarded first, default 1000
      rng     : None, an integer seed, a numpy.random.Generator or a ssm.Stream
      thin    : k > 0 also keeps every kth kept draw of the paths in res.draws; default 0
      horizon : H > 0 also forecasts y_{T+1}, ..., y_{T+H} and their average with
                ssm.models.uc_forecast; default 4; 0 for no forecasts
      quantiles : probabilities of the forecast quantiles, default (.05, .1, .5, .9, .95);
                None or () for none

      res.tau_mean, res.sdh_mean, res.sdg_mean : T-vectors of the posterior means of the trend
                and of the standard deviations exp(h_t/2) and exp(g_t/2)
      res.params : nsim x k draws of the free parameters, named in res.param_names: for each
                component, log s2 of a constant variance; x0 and log s2 of a random walk;
                mu, atanh(phi) and log s2 of an AR(1); then atanh(psi) with the MA term
      res.last   : nsim x 4 draws of [tau_T h_T g_T u_T], where the forecasts start
      res.acc    : acceptance rates over all sweeps of the Metropolis-Hastings steps for psi and
                for the AR(1) coefficients of the gap and of the trend
      res.forecast : with horizon > 0, the keys m, v, mavg and vavg of ssm.models.uc_forecast;
                mean (H-vector) and avg_mean, the means of the predictive mixtures of y_{T+h}
                and of the average; and, unless quantiles is empty, their quantiles q
                (len(quantiles) x H) and avg_q, and probs
      res.draws  : with thin > 0, tau, sdh and sdg, each draws x T
      res.spec, and the settings

    The model is
      y_t = tau_t + u_t + psi*u_{t-1},  u_t ~ N(0, exp(h_t)),  u_0 = 0,
      tau_t = tau_{t-1} + e_t,  e_t ~ N(0, exp(g_t)),  tau_1 ~ N(tau0, V1a + V1b*exp(g_1)),
    with tau0 ~ N(a0, b0), or fixed at a0 when b0 = 0, and psi ~ N(0, 1) on (-1, 1). A log
    variance is a constant log(s2), s2 ~ IG(nu, S); a random walk x_t = x_{t-1} + N(0, s2),
    x_1 ~ N(x0, s2), x0 ~ N(m0, V0), s2 ~ IG(nu, S); or an AR(1)
    x_t = mu + phi*(x_{t-1} - mu) + N(0, s2) started from its stationary distribution,
    mu ~ N(m0, V0), phi ~ N(phi0, Vphi) on (-1, 1), s2 ~ IG(nu, S). IG(nu, S) has density
    proportional to x^(-nu-1)*exp(-S/x). The default priors are a constant variance IG(3, 2)
    for the gap and IG(10, .18) for the trend; a random walk with
    m0 = 0, V0 = 5 and IG(10, .45); an AR(1) with m0 = 0, V0 = 5, phi0 = .9, Vphi = 1 and
    IG(10, .45); and tau1 with a0 = 0, b0 = 5, V1a = 0 and V1b = 1 when the trend's log
    variance is a random walk, as in UCSV, and with a0 = 0, b0 = 0, V1a = 5 and V1b = 0
    otherwise. Exactly one of V1a and V1b is positive.

    Each sweep draws the trend in one block by ssm.simulate_states (with the MA term, through
    s = Hpsi^{-1} tau, whose gap errors are independent); each log variance and its parameters,
    a random walk by ssm.ksc_rw_h0 and an AR(1) by ssm.ksc_ar1_mean, its AR coefficient by
    independence Metropolis-Hastings; tau0; and psi by ssm.ma_params. The auxiliary mixture
    works on log(e**2 + 1e-4).

    See:
    Chan, J.C.C. (2013). Moving Average Stochastic Volatility Models with Application to
    Inflation Forecast, Journal of Econometrics, 176(2): 162-172.
    Chan, J.C.C. (2027). Bayesian Macroeconometrics: Methods and Applications,
    Chapman & Hall/CRC.
    Chan, J.C.C. and Jeliazkov, I. (2009). Efficient Simulation and Integrated Likelihood
    Estimation in State Space Models, International Journal of Mathematical Modelling and
    Numerical Optimisation, 1(1/2): 101-120.
    Kim, S., Shephard, N. and Chib, S. (1998). Stochastic Volatility: Likelihood Inference
    and Comparison with ARCH Models, Review of Economic Studies, 65(3): 361-393.
    Stock, J.H. and Watson, M.W. (2007). Why Has U.S. Inflation Become Harder to Forecast?,
    Journal of Money, Credit and Banking, 39(s1): 3-33.
    """
    y = np.asarray(y, dtype=float).ravel()
    T = y.size
    if T < 5 or not np.all(np.isfinite(y)):
        raise ValueError('y must hold at least five finite values')
    if not (np.ndim(nsim) == 0 and nsim >= 1 and nsim == int(nsim) and np.ndim(burnin) == 0
            and burnin >= 0 and burnin == int(burnin)):
        raise ValueError('nsim must be a positive integer and burnin a nonnegative integer')
    nsim, burnin, thin, horizon = int(nsim), int(burnin), int(thin), int(horizon)
    probs = None if quantiles is None else np.atleast_1d(np.asarray(quantiles, dtype=float))
    m = _spec(gap, trend, ma, {} if prior is None else prior)
    seed = int(rng) if isinstance(rng, (int, np.integer)) else None
    r = as_rng(rng)

    H = diffmat(T)
    # initial values
    st = Struct(gap=_init(m.gap, np.log(np.var(y, ddof=1) / 2), T),
                trend=_init(m.trend, np.log(np.var(y, ddof=1) / 20), T))
    tau0, psi = float(m.tau1.a0), 0.0
    params, last = np.zeros((nsim, len(m.free))), np.zeros((nsim, 4))
    tau_sum, sdh_sum, sdg_sum = np.zeros(T), np.zeros(T), np.zeros(T)
    if thin > 0:
        nsave = nsim // thin
        Dtau, Dsdh, Dsdg = np.zeros((nsave, T)), np.zeros((nsave, T)), np.zeros((nsave, T))
    acc = Struct(psi=0.0, gap_phi=0.0, trend_phi=0.0)

    for loop in range(1, nsim + burnin + 1):
        tau0, psi, tau, u, a = _sweep(m, st, tau0, psi, y, H, r)
        acc.gap_phi += a[0]
        acc.trend_phi += a[1]
        acc.psi += a[2]

        if loop > burnin:
            i = loop - burnin - 1
            params[i] = _free_vector(m, st, psi)
            last[i] = [tau[-1], st.gap.x[-1], st.trend.x[-1], u[-1]]
            tau_sum += tau
            sdh_sum += np.exp(st.gap.x / 2)
            sdg_sum += np.exp(st.trend.x / 2)
            if thin > 0 and (i + 1) % thin == 0:
                k = (i + 1) // thin - 1
                Dtau[k], Dsdh[k], Dsdg[k] = tau, np.exp(st.gap.x / 2), np.exp(st.trend.x / 2)
    for f in acc:
        acc[f] = acc[f] / (nsim + burnin)

    res = Struct(tau_mean=tau_sum / nsim, sdh_mean=sdh_sum / nsim, sdg_mean=sdg_sum / nsim,
                 params=params, param_names=list(m.free), last=last, acc=acc,
                 spec=Struct((k, m[k]) for k in ('gap', 'trend', 'tau1', 'ma')))
    if horizon > 0:
        fc = uc_forecast(res, horizon, rng=r)
        fc.mean = np.mean(fc.m, axis=0)
        fc.avg_mean = np.mean(fc.mavg)
        if probs is not None and probs.size > 0:
            fc.q = np.zeros((probs.size, horizon))
            for h in range(horizon):
                fc.q[:, h] = [mixquantile(p, fc.m[:, h], fc.v[:, h]) for p in probs]
            fc.avg_q = np.array([mixquantile(p, fc.mavg, fc.vavg) for p in probs])
            fc.probs = probs
        res.forecast = fc
    if thin > 0:
        res.draws = Struct(tau=Dtau, sdh=Dsdh, sdg=Dsdg)
    res.update(nsim=nsim, burnin=burnin, seed=seed, thin=thin, horizon=horizon)
    return res


def _sweep(m, st, tau0, psi, y, H, r):
    """one sweep of the sampler from the state (st, tau0, psi): st.gap and st.trend are replaced
    by their new draws; returns tau0, psi, the trend tau, the gap errors u and the acceptance
    flags of the steps for the gap's phi, the trend's phi and psi"""
    T = y.size
    # tau: yt = s + u, and b = G*s - c ~ N(0, diag(v)), with b_1 = tau_1 - tau0
    if m.ma:
        Hpsi = diffmat(T, -psi)
        yt = lfilter([1.0], [1.0, psi], y)
    else:
        Hpsi = sp.eye_array(T, format='csc')
        yt = y
    G = (H @ Hpsi).tocsc()
    eh = np.exp(-st.gap.x)
    v = np.exp(st.trend.x)
    v[0] = m.tau1.V1a + m.tau1.V1b * v[0]
    iv = 1 / v
    c = np.zeros(T)
    c[0] = tau0
    K = G.T @ sp.diags_array(iv) @ G + sp.diags_array(eh)
    s = simulate_states(K, G.T @ (iv * c) + eh * yt, rng=r)[0]
    tau = Hpsi @ s
    u = yt - s
    b = np.concatenate([[tau[0] - tau0], np.diff(tau)])

    # the gap: its errors u
    st.gap, a_gap = _draw_logvar(m.gap, st.gap, u, r)
    # the trend: its innovations b, the first divided by sqrt(V1b); from t = 2 when tau_1 has
    # its own variance V1a
    if m.tau1.V1a == 0:
        e = b.copy()
        e[0] = b[0] / np.sqrt(m.tau1.V1b)
        st.trend, a_trend = _draw_logvar(m.trend, st.trend, e, r)
    else:
        st.trend.x = st.trend.x[1:]
        st.trend, a_trend = _draw_logvar(m.trend, st.trend, b[1:], r)
        st.trend.x = np.concatenate([st.trend.x[:1], st.trend.x])   # x[0] is not used

    # tau0 | tau_1
    if m.tau1.b0 > 0:
        v1 = m.tau1.V1a + m.tau1.V1b * np.exp(st.trend.x[0])
        K0 = 1 / m.tau1.b0 + 1 / v1
        tau0 = (m.tau1.a0 / m.tau1.b0 + tau[0] / v1) / K0 + r.randn() / np.sqrt(K0)

    # psi | y, tau, h, and the errors under the retained psi
    a_psi = 0
    if m.ma:
        psi, u, a_psi = ma_params(y - tau, np.exp(-st.gap.x), psi, {'psi0': 0, 'Vpsi': 1}, rng=r)
    return tau0, psi, tau, u, (a_gap, a_trend, a_psi)


def _spec(gap, trend, ma, pr):
    """the model: each component's type and prior, tau1, the MA term and the free parameters"""
    types = ('const', 'rw', 'ar1')
    if gap not in types or trend not in types:
        raise ValueError("gap and trend must each be 'const', 'rw' or 'ar1'")
    for f in pr:
        if f not in ('gap', 'trend', 'tau1'):
            raise ValueError(f"unknown prior field '{f}'")
    m = Struct()
    for i, (name, typ) in enumerate((('gap', gap), ('trend', trend))):
        if typ == 'const':
            k = Struct(type='const', nu=3, S=2) if i == 0 else Struct(type='const', nu=10, S=.18)
        elif typ == 'rw':
            k = Struct(type='rw', m0=0, V0=5, nu=10, S=.45)
        else:
            k = Struct(type='ar1', m0=0, V0=5, phi0=.9, Vphi=1, nu=10, S=.45)
        m[name] = _override(k, pr, name)
    if trend == 'rw':
        m.tau1 = _override(Struct(a0=0, b0=5, V1a=0, V1b=1), pr, 'tau1')
    else:
        m.tau1 = _override(Struct(a0=0, b0=0, V1a=5, V1b=0), pr, 'tau1')
    t = m.tau1
    if t.b0 < 0 or t.V1a < 0 or t.V1b < 0 or (t.V1a > 0) == (t.V1b > 0):
        raise ValueError('prior.tau1 needs b0 >= 0, and exactly one of V1a and V1b positive')
    m.ma = int(bool(ma))
    m.free = []
    for c in ('gap', 'trend'):
        if m[c].type == 'const':
            m.free += [f'{c} log s2']
        elif m[c].type == 'rw':
            m.free += [f'{c} x0', f'{c} log s2']
        else:
            m.free += [f'{c} mu', f'{c} atanh phi', f'{c} log s2']
    if m.ma:
        m.free += ['atanh psi']
    return m


def _override(k, pr, name):
    """the default prior k with the entries of pr[name], each of which k must have"""
    if name in pr:
        for f, v in pr[name].items():
            if f not in k or f == 'type':
                raise ValueError(f"prior.{name} has no field '{f}' for this model")
            k[f] = float(v)
    return k


def _init(k, lv, T):
    s = Struct(x=lv * np.ones(T), s2=.05, x0=lv, mu=lv, phi=.9)
    if k.type == 'const':
        s.s2 = np.exp(lv)
    return s


def _draw_logvar(k, s, e, r):
    """one component: e are its errors (the gap or the trend innovations); s.x is its log
    variance path of length len(e)"""
    n = e.size
    accepted = 0
    if k.type == 'const':
        s.s2 = 1 / r.gamrnd(k.nu + n / 2, 1 / (k.S + e @ e / 2))
        s.x = np.log(s.s2) * np.ones(n)
    elif k.type == 'rw':
        Ystar = np.log(e**2 + .0001)
        s.x = ksc_rw_h0(Ystar, s.x, s.s2, s.x0, rng=r)
        d = np.concatenate([[s.x[0] - s.x0], np.diff(s.x)])
        s.s2 = 1 / r.gamrnd(k.nu + n / 2, 1 / (k.S + d @ d / 2))
        K0 = 1 / k.V0 + 1 / s.s2
        s.x0 = (k.m0 / k.V0 + s.x[0] / s.s2) / K0 + r.randn() / np.sqrt(K0)
    else:
        Ystar = np.log(e**2 + .0001)
        s.x = ksc_ar1_mean(Ystar, s.x, s.mu, s.phi, s.s2, rng=r)[0]
        x, mu, phi = s.x, s.mu, s.phi
        rr = np.concatenate([[(x[0] - mu) * np.sqrt(1 - phi**2)],
                             x[1:] - phi * x[:-1] - mu * (1 - phi)])
        s.s2 = 1 / r.gamrnd(k.nu + n / 2, 1 / (k.S + rr @ rr / 2))
        # phi: the regression of x_t - mu on x_{t-1} - mu as proposal, the stationary density
        # of x_1 in the acceptance ratio
        X, z = x[:-1] - mu, x[1:] - mu
        D = 1 / (1 / k.Vphi + X @ X / s.s2)
        phic = D * (k.phi0 / k.Vphi + X @ z / s.s2) + np.sqrt(D) * r.randn()

        def g(q):
            return -.5 * np.log(s.s2 / (1 - q**2)) - .5 * (1 - q**2) / s.s2 * (x[0] - mu)**2
        if abs(phic) < .9999 and np.exp(g(phic) - g(phi)) > r.rand():
            s.phi, accepted = phic, 1
        phi = s.phi
        Dmu = 1 / (1 / k.V0 + ((n - 1) * (1 - phi)**2 + (1 - phi**2)) / s.s2)
        muhat = Dmu * (k.m0 / k.V0 + (1 - phi**2) / s.s2 * x[0]
                       + (1 - phi) / s.s2 * np.sum(x[1:] - phi * x[:-1]))
        s.mu = muhat + np.sqrt(Dmu) * r.randn()
    return s, accepted


def _free_vector(m, st, psi):
    v = []
    for c in ('gap', 'trend'):
        k, s = m[c], st[c]
        if k.type == 'const':
            v += [np.log(s.s2)]
        elif k.type == 'rw':
            v += [s.x0, np.log(s.s2)]
        else:
            v += [s.mu, np.arctanh(s.phi), np.log(s.s2)]
    if m.ma:
        v += [np.arctanh(psi)]
    return v
