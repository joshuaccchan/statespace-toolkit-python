import numpy as np
from scipy.signal import lfilter

from .._arma_params import arma_params
from .._ksc_ar1_mean import ksc_ar1_mean
from .._ksc_rw_diffuse import ksc_rw_diffuse
from .._ma_params import ma_params
from .._nu_studentt import nu_studentt
from .._rng import as_rng
from .._struct import Struct
from .._sv_params import sv_params


def sv(y, vol='ar1', errors='iid', dist='normal', mean=True, prior=None, nsim=10000,
       burnin=1000, rng=None, thin=0):
    """ssm.models.sv - posterior sampler for a stochastic volatility model whose log-volatility is
    a stationary AR(1) or a random walk, and whose errors can have an MA(1) or ARMA(1,1) term
    and Student-t tails. Its special cases include SV, SV-t, the MA(1) case of the moving
    average SV model of Chan (2013) and the ARMA(1,1) case of the model of Zhang, Chan and
    Cross (2020). Written for this toolkit.

      res = ssm.models.sv(y)
      res = ssm.models.sv(y, vol='ar1', errors='arma', dist='t', nsim=20000, burnin=1000)

      y : T-vector

      vol    : the log-volatility h_t, 'ar1' (a stationary AR(1)) or 'rw' (a random walk);
               default 'ar1'
      errors : 'iid', 'ma' (an MA(1) term) or 'arma' (ARMA(1,1)); default 'iid'
      dist   : 'normal' or 't'; default 'normal'
      mean   : False fixes mu at 0; default True
      prior  : dict with any of the hyperparameters below that the model uses
      nsim   : draws kept, default 10000;  burnin : draws discarded first, default 1000
      rng    : None, an integer seed, a numpy.random.Generator or a ssm.Stream
      thin   : k > 0 also keeps every kth kept draw of h in res.draws.h; default 0

      res.params   : nsim x k draws, named in res.param_names, of those of mu, rho, psi, mu_h,
                     phi, sig2_h and nu that the model has, in that order
      res.sdh_mean : T-vector, the posterior mean of exp(h_t/2)
      res.lam_mean : with 't', T-vector, the posterior mean of lam_t
      res.acc      : acceptance rates over all sweeps of the Metropolis-Hastings steps for
                     phi, psi and nu that the model has
      res.last     : nsim x 3 draws of [h_T e_T u_T], where the forecasts of
                     ssm.models.sv_forecast start
      res.draws.h  : with thin > 0, draws x T
      res.spec, and the settings

    The model is
      y_t = mu + e_t,  e_t = rho*e_{t-1} + u_t + psi*u_{t-1},  e_0 = u_0 = 0,
      u_t = sqrt(lam_t)*exp(h_t/2)*eps_t,  eps_t ~ N(0, 1),  lam_t ~ IG(nu/2, nu/2),
    with rho = 0 unless 'arma', psi = 0 under 'iid', and lam_t = 1 under 'normal'. The
    log-volatility is either
      h_t = mu_h + phi*(h_{t-1} - mu_h) + N(0, sig2_h),  h_1 ~ N(mu_h, sig2_h/(1 - phi^2)),
    or h_t = h_{t-1} + N(0, sig2_h), h_1 ~ N(h0, Vh). The priors are mu ~ N(mu0, Vmu);
    rho ~ N(rho0, Vrho) and psi ~ N(psi0, Vpsi), each on (-1, 1); mu_h ~ N(muh0, Vmuh);
    phi ~ N(phi0, Vphi) on (-1, 1); sig2_h ~ IG(nuh, Sh), with density proportional to
    x^(-nuh-1)*exp(-Sh/x); and nu ~ U(2, nuub). The defaults are mu0 = 0, Vmu = 10,
    rho0 = psi0 = 0, Vrho = Vpsi = 1, muh0 = 1, Vmuh = 10, phi0 = .97, Vphi = .1^2, nuh = 5,
    h0 = 0, Vh = 10 and nuub = 100, with Sh = .16 for an AR(1) and Sh = .04 for a random walk.
    Those that the SV guides set have the guides' values.

    rho and psi start at the point of a grid on [-0.975, 0.975] that minimizes the sum of
    squared errors u_t, since a chain of ssm.ma_params started far from the mode can keep its
    starting value (see its trap).

    Each sweep draws
      1. mu from its normal conditional, given the errors' coefficients, h and lam;
      2. psi by ssm.ma_params, or rho and psi by ssm.arma_params;
      3. h by the auxiliary mixture sampler of Kim, Shephard and Chib (1998), applied to
         log(u_t^2/lam_t + 1e-4): ssm.ksc_ar1_mean, or ssm.ksc_rw_diffuse on the data and the
         path less h0;
      4. with 't', lam_t from its inverse-gamma conditional, and nu by ssm.nu_studentt;
      5. mu_h, phi and sig2_h by ssm.sv_params, or sig2_h of a random walk from its
         inverse-gamma conditional.
    No step after 3 conditions on the mixture indicators, which ssm.ksc_ar1_mean and
    ssm.ksc_rw_diffuse draw just before h (Del Negro and Primiceri, 2015).

    See:
    Chan, J.C.C. (2013). Moving Average Stochastic Volatility Models with Application to
    Inflation Forecast, Journal of Econometrics, 176(2): 162-172.
    Del Negro, M. and Primiceri, G.E. (2015). Time Varying Structural Vector Autoregressions
    and Monetary Policy: A Corrigendum, Review of Economic Studies, 82(4): 1342-1345.
    Kim, S., Shephard, N. and Chib, S. (1998). Stochastic Volatility: Likelihood Inference
    and Comparison with ARCH Models, Review of Economic Studies, 65(3): 361-393.
    Zhang, B., Chan, J.C.C. and Cross, J.L. (2020). Stochastic Volatility Models with ARMA
    Innovations: An Application to G7 Inflation Forecasts, International Journal of
    Forecasting, 36(4): 1318-1328.
    """
    y = np.asarray(y, dtype=float).ravel()
    T = y.size
    if T < 5 or not np.all(np.isfinite(y)):
        raise ValueError('y must hold at least five finite values')
    if not (np.ndim(nsim) == 0 and nsim >= 1 and nsim == int(nsim) and np.ndim(burnin) == 0
            and burnin >= 0 and burnin == int(burnin)):
        raise ValueError('nsim must be a positive integer and burnin a nonnegative integer')
    nsim, burnin, thin = int(nsim), int(burnin), int(thin)
    has_mean = bool(mean)
    m = _spec(vol, errors, dist, has_mean, {} if prior is None else prior)
    p = m.prior
    is_ar1, is_t = vol == 'ar1', dist == 't'
    seed = int(rng) if isinstance(rng, (int, np.integer)) else None
    r = as_rng(rng)

    # starting values, those of the SV guides
    muh = np.log(np.var(y, ddof=1))
    if muh == 0:
        muh = 1e-8                       # ssm.sv_params skips the draw of mu_h when it is 0
    phi, sig2h = .98, .04
    if not is_ar1:
        sig2h = .01
    h, lam, nu = muh * np.ones(T), np.ones(T), 5.0
    mu = rho = psi = 0.0
    if errors != 'iid':
        e0 = y - has_mean * np.mean(y)
        psig = np.linspace(-.975, .975, 40)
        rhog = psig if errors == 'arma' else [0.0]
        best = np.inf
        for a in rhog:
            ea = e0 - a * np.concatenate([[0.0], e0[:-1]])
            for b in psig:
                ssr = np.sum(lfilter([1.0], [1.0, b], ea)**2)
                if ssr < best:
                    best, rho, psi = ssr, float(a), float(b)
    hyp = Struct(nuh=p.nuh, Sh=p.Sh)
    if is_ar1:
        hyp.update(phi0=p.phi0, Vphi=p.Vphi, mu0=p.muh0, Vmu=p.Vmuh)
    if errors != 'iid':
        hyp.update(psi0=p.psi0, Vpsi=p.Vpsi)
        if errors == 'arma':
            hyp.update(rho0=p.rho0, Vrho=p.Vrho)
    params, last = np.zeros((nsim, len(m.names))), np.zeros((nsim, 3))
    sdh_sum, lam_sum = np.zeros(T), np.zeros(T)
    if thin > 0:
        Dh = np.zeros((nsim // thin, T))
    acc = Struct(phi=0.0, psi=0.0, nu=0.0)

    st = Struct(mu=mu, rho=rho, psi=psi, h=h, lam=lam, nu=nu, muh=muh, phi=phi, sig2h=sig2h)
    for loop in range(1, nsim + burnin + 1):
        e, u, a = _sweep(m, st, y, hyp, r)
        acc.phi += a[0]
        acc.psi += a[1]
        acc.nu += a[2]
        mu, rho, psi, h, lam, nu, muh, phi, sig2h = (
            st.mu, st.rho, st.psi, st.h, st.lam, st.nu, st.muh, st.phi, st.sig2h)

        if loop > burnin:
            i = loop - burnin - 1
            v = np.array([mu, rho, psi, muh, phi, sig2h, nu], dtype=float)
            params[i] = v[m.cols]
            last[i] = [h[-1], e[-1], u[-1]]
            sdh_sum += np.exp(h / 2)
            if is_t:
                lam_sum += lam
            if thin > 0 and (i + 1) % thin == 0:
                Dh[(i + 1) // thin - 1] = h
    keep = {'phi': is_ar1, 'psi': errors != 'iid', 'nu': is_t}
    acc = Struct((f, acc[f] / (nsim + burnin)) for f in ('phi', 'psi', 'nu') if keep[f])

    res = Struct(params=params, param_names=list(m.names), last=last, sdh_mean=sdh_sum / nsim)
    if is_t:
        res.lam_mean = lam_sum / nsim
    res.acc = acc
    if thin > 0:
        res.draws = Struct(h=Dh)
    res.spec = Struct(vol=m.vol, errors=m.errors, dist=m.dist, mean=m.mean, prior=m.prior)
    res.update(nsim=nsim, burnin=burnin, seed=seed, thin=thin)
    return res


def _sweep(m, st, y, hyp, r):
    """one sweep of the sampler from the state st (mu, rho, psi, h, lam, nu, muh, phi, sig2h),
    whose entries are replaced by their new draws; returns the errors e and u and the
    acceptance flags of the steps for phi, psi and nu"""
    p, errors = m.prior, m.errors
    is_ar1, is_t = m.vol == 'ar1', m.dist == 't'
    T = y.size
    offset = 1e-4
    mu, rho, psi, h, lam, nu = st.mu, st.rho, st.psi, st.h, st.lam, st.nu
    muh, phi, sig2h = st.muh, st.phi, st.sig2h
    a_phi = a_psi = a_nu = 0
    w = 1 / (lam * np.exp(h)) if is_t else np.exp(-h)

    # 1. mu: y filtered by the errors' lag polynomials is mu times the filtered ones
    if m.mean:
        ones_T = np.ones(T)
        if errors == 'iid':
            z, x1 = y, ones_T
        elif errors == 'ma':
            z, x1 = lfilter([1.0], [1.0, psi], y), lfilter([1.0], [1.0, psi], ones_T)
        else:
            z = lfilter([1.0, -rho], [1.0, psi], y)
            x1 = lfilter([1.0, -rho], [1.0, psi], ones_T)
        Kmu = 1 / p.Vmu + np.sum(w * x1**2)
        mu = (p.mu0 / p.Vmu + w @ (x1 * z)) / Kmu + r.randn() / np.sqrt(Kmu)

    # 2. the coefficients of the errors
    e = y - mu
    if errors == 'iid':
        u = e
    elif errors == 'ma':
        psi, u, a_psi = ma_params(e, w, psi, hyp, rng=r)
    else:
        rho, psi, u, a_psi = arma_params(e, w, rho, psi, hyp, rng=r)

    # 3. h
    ystar = np.log(u**2 / lam + offset) if is_t else np.log(u**2 + offset)
    if is_ar1:
        h = ksc_ar1_mean(ystar, h, muh, phi, sig2h, rng=r)[0]
    else:
        h = p.h0 + ksc_rw_diffuse(ystar - p.h0, h - p.h0, sig2h, p.Vh, rng=r)[0]

    # 4. lam and nu
    if is_t:
        e2 = u**2 * np.exp(-h)
        lam = 1 / r.gamrnd((nu + 1) / 2, 2 / (nu + e2))
        nu, a_nu, _ = nu_studentt(lam, nu, p.nuub, rng=r)

    # 5. the parameters of h
    if is_ar1:
        muh, phi, sig2h, a_phi = (float(x[0]) for x in sv_params(h, muh, phi, hyp, 1, rng=r))
    else:
        dh = np.diff(h)
        sig2h = 1 / r.gamrnd(p.nuh + (T - 1) / 2, 1 / (p.Sh + dh @ dh / 2))
    st.update(mu=mu, rho=rho, psi=psi, h=h, lam=lam, nu=nu, muh=muh, phi=phi, sig2h=sig2h)
    return e, u, (a_phi, a_psi, a_nu)


def _spec(vol, errors, dist, has_mean, pr):
    """the model: its options, its prior and the names and positions of its parameters"""
    if vol not in ('ar1', 'rw'):
        raise ValueError("vol must be 'ar1' or 'rw'")
    if errors not in ('iid', 'ma', 'arma'):
        raise ValueError("errors must be 'iid', 'ma' or 'arma'")
    if dist not in ('normal', 't'):
        raise ValueError("dist must be 'normal' or 't'")
    p = Struct(nuh=5)
    if has_mean:
        p.update(mu0=0, Vmu=10)
    if errors == 'arma':
        p.update(rho0=0, Vrho=1)
    if errors != 'iid':
        p.update(psi0=0, Vpsi=1)
    if vol == 'ar1':
        p.update(muh0=1, Vmuh=10, phi0=.97, Vphi=.1**2, Sh=.16)
    else:
        p.update(h0=0, Vh=10, Sh=.04)
    if dist == 't':
        p.nuub = 100
    for f, v in pr.items():
        if f not in p:
            raise ValueError(f"prior has no field '{f}' for this model")
        p[f] = float(v)
    all_names = ['mu', 'rho', 'psi', 'mu_h', 'phi', 'sig2_h', 'nu']
    used = [has_mean, errors == 'arma', errors != 'iid', vol == 'ar1', vol == 'ar1', True,
            dist == 't']
    cols = [i for i, u in enumerate(used) if u]
    return Struct(vol=vol, errors=errors, dist=dist, mean=has_mean, prior=p, cols=cols,
                  names=[all_names[i] for i in cols])
