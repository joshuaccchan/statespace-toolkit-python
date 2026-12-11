"""uc_helpers - the helpers of build.py and your_data.py beside ssm.models.uc: fc_origin, the
options of the unobserved components models, the AR(4) benchmark, the bounded trend model of
Chan, Koop and Potter (2013) and M1 of Chan, Clark and Koop (2018). Every function that draws
takes an rng argument: None, an integer seed, a numpy.random.Generator or a ssm.Stream.
"""

import math

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_triangular
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.special import ndtr

import statespace_toolkit as ssm


def stream(rng):
    """the ssm.Stream behind an rng argument"""
    return rng if isinstance(rng, ssm.Stream) else ssm.Stream(np.random.default_rng(rng))


# ---- fc_origin and uc_options ----

def fc_origin(y, z, t, name, fc, rng=None):
    """fc_origin - estimate one model on the data up to quarter t, y[:t], and score its forecasts
    of y[t] and of mean(y[t:t+4]): r = [point1 lpl1 point4 lpl4 lo4 hi4], the posterior
    predictive means, the logs of the predictive densities at the outcomes (NaN where a target
    lies beyond the data), and the 5th and 95th percentiles of the predictive distribution of
    the four-quarter average. z is the long-run expectation, aligned with y and NaN before its
    first quarter, which 'CCK' takes as its presample; the other models ignore it. fc['nsim']
    draws are kept after fc['burnin'].
    """
    r = stream(rng)
    y = np.asarray(y, dtype=float).ravel()
    if name == 'ARbound':
        out = ckp_run(y[:t], fc['nsim'] + fc['burnin'], fc['burnin'], None, rng=r)
        f = ckp_forecast(out, y[t - 1], rng=r)
    elif name == 'CCK':
        z = np.asarray(z, dtype=float).ravel()
        i0 = int(np.flatnonzero(~np.isnan(z))[0])
        out = cck_sampler(y[i0 + 1:t], y[i0], z[i0 + 1:t], fc['nsim'], fc['burnin'], rng=r)
        f = cck_forecast(out, y[t - 1], rng=r)
    elif name == 'AR4':
        f = ar_model(y[:t], 4, fc['nsim'], fc['burnin'], rng=r)
    else:
        res = ssm.models.uc(y[:t], **uc_options(name), nsim=fc['nsim'], burnin=fc['burnin'],
                            horizon=4, quantiles=None, rng=r)
        f = ssm.Struct(m1=res.forecast.m[:, 0], v1=res.forecast.v[:, 0], m4=res.forecast.mavg,
                       v4=res.forecast.vavg)
    out = np.full(6, np.nan)
    out[0] = np.mean(f.m1)
    if t + 1 <= y.size:
        out[1] = _score(y[t], f.m1, f.v1)
    out[2] = np.mean(f.m4)
    if t + 4 <= y.size:
        out[3] = _score(np.mean(y[t:t + 4]), f.m4, f.v4)
    out[4] = _mixquantile(.05, f.m4, f.v4)
    out[5] = _mixquantile(.95, f.m4, f.v4)
    return out


def _mixquantile(p, m, v):
    """the p-quantile of the equally weighted mixture of N(m_i, v_i)"""
    s = np.sqrt(v)
    return brentq(lambda q: np.mean(ndtr((q - m) / s)) - p, np.min(m - 8 * s), np.max(m + 8 * s),
                  xtol=1e-14, rtol=4 * np.finfo(float).eps)


def _score(x, m, v):
    """log of the mean over draws of the normal density at x"""
    lv = -.5 * np.log(2 * np.pi * v) - .5 * (x - m)**2 / v
    return np.max(lv) + np.log(np.mean(np.exp(lv - np.max(lv))))


def uc_options(name):
    """uc_options - the options of ssm.models.uc for the tutorial's models UC, UC-SVgap, UCSV and
    UC-MA, whose priors are the function's defaults, as keyword arguments; the other models have
    samplers of their own"""
    opts = {'UC': dict(gap='const', trend='const'),
            'UC-SVgap': dict(gap='rw', trend='const'),
            'UCSV': dict(gap='rw', trend='rw'),
            'UC-MA': dict(gap='ar1', trend='const', ma=True)}
    if name not in opts:
        raise ValueError(f'uc_options: no model {name}')
    return dict(opts[name])


# ---- the AR(p) benchmark ----

def ar_model(y, p, nsim, burnin, rng=None):
    """ar_model - an AR(p) with intercept and constant variance, estimated on y with its first p
    values as presample, under the independent normal and inverse-gamma prior of the book's
    linreg_indep_predictive.py: beta ~ N(0, 100 I), sigma^2 ~ IG(4, 1). Returns the predictive
    distributions of y_{T+1} and of the average of y_{T+1}, ..., y_{T+4} at each posterior draw,
    both normal given the draw: the means iterate the recursion, and the variance of the average
    is sigma^2 sum_k (w_k/4)^2 with w_k = sum_{j=0}^{4-k} psi_j, the MA weights psi_j.
      f.m1, f.v1, f.m4, f.v4 : nsim-vectors of the means and variances of the two targets
      f.beta, f.sig2         : the posterior draws

    See:
    Chan, J.C.C. (2027). Bayesian Macroeconometrics: Methods and Applications, Chapman &
    Hall/CRC, Chapter 2.
    """
    r = stream(rng)
    y = np.asarray(y, dtype=float).ravel()
    T = y.size - p
    X = np.ones((T, p + 1))
    for j in range(1, p + 1):
        X[:, j] = y[p - j:y.size - j]
    Y = y[p:]
    k = p + 1
    iV = np.eye(k) / 100
    nu0, S0 = 4, 1
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    sig2 = np.mean((Y - X @ beta)**2)
    XX, XY = X.T @ X, X.T @ Y
    f = ssm.Struct(beta=np.zeros((nsim, k)), sig2=np.zeros(nsim))
    for loop in range(1, nsim + burnin + 1):
        C = np.linalg.cholesky(iV + XX / sig2)
        beta = solve_triangular(C, solve_triangular(C, XY / sig2, lower=True), lower=True,
                                trans='T') + solve_triangular(C, r.randn(k), lower=True,
                                                              trans='T')
        e = Y - X @ beta
        sig2 = 1 / r.gamrnd(nu0 + T / 2, 1 / (S0 + e @ e / 2))
        if loop > burnin:
            f.beta[loop - burnin - 1] = beta
            f.sig2[loop - burnin - 1] = sig2
    # the predictive distributions
    lag = np.tile(y[::-1][:p], (nsim, 1))                 # y_T, ..., y_{T-p+1}
    yh = np.zeros((nsim, 4))
    for q in range(4):
        yh[:, q] = f.beta[:, 0] + np.sum(f.beta[:, 1:] * lag, axis=1)
        lag = np.column_stack([yh[:, q], lag[:, :-1]])
    ps = np.zeros((nsim, 4))                              # psi_0, ..., psi_3
    ps[:, 0] = 1
    for j in range(1, 4):
        for i in range(1, min(j, p) + 1):
            ps[:, j] = ps[:, j] + f.beta[:, i] * ps[:, j - i]
    w = np.cumsum(ps, axis=1)                             # w_k = psi_0 + ... + psi_{4-k}
    f.m1, f.v1 = yh[:, 0], f.sig2
    f.m4, f.v4 = np.mean(yh, axis=1), f.sig2 * np.sum((w / 4)**2, axis=1)
    return f


# ---- the bounded trend model of Chan, Koop and Potter (2013) ----

def _tri_quad(dg, sub, v):
    """v' K v for the symmetric tridiagonal K with diagonal dg and subdiagonal sub"""
    return dg @ v**2 + 2 * (sub @ (v[1:] * v[:-1]))


def _tri_chol(dg, sub):
    """the lower Cholesky factor of the symmetric tridiagonal K with diagonal dg and subdiagonal
    sub"""
    ab = np.zeros((2, dg.size))
    ab[0], ab[1, :-1] = dg, sub
    return ssm.BandChol.from_band(ab)


def ckp_run(y, nloop, burnin, thin=None, rng=None):
    """ckp_run - the archived sampler of Chan, Koop and Potter (2013), ARtrend_bound.m of
    replications/chan_koop_potter2013_jbes_trendbound in the MATLAB toolkit, ported line by line,
    run whole on y, whose first value is the presample y0. The port only reads y, sets the run
    length, takes its random numbers from rng and stops before the plots. Returns the draws of
    the variances [sigtau sigrho sigh], the draws of [tau_T rho_T h_T] that the forecasts start
    from, every thin-th draw of the paths tau, rho and h (none when thin is None), and the
    acceptance rates.
    """
    r = stream(rng)
    USCPI_Q = np.asarray(y, dtype=float).ravel()
    y0 = USCPI_Q[0]
    y = USCPI_Q[1:]
    T = y.size

    # prior
    tau0, invVtau = 0, 1 / 5
    invVrho = 1
    invVh = 1 / 5
    nutau0 = 10; Stau0 = .02 * (nutau0 - 1)
    nurho0 = 10; Srho0 = .001 * (nurho0 - 1)
    nuh0 = 10; Sh0 = .05 * (nuh0 - 1)
    a, b = 0, 5                                  # a < tau_t < b
    rhob = 1

    # compute and define a few things
    newnutau = (T - 1) / 2 + nutau0
    newnurho = (T - 1) / 2 + nurho0
    newnuh = (T - 1) / 2 + nuh0
    lg3 = math.log(3)

    # initialize for storage
    nkeep = nloop - burnin
    nthin = 0 if thin is None or np.isinf(thin) else nkeep // int(thin)
    store_sig, store_last = np.zeros((nkeep, 3)), np.zeros((nkeep, 3))
    store_tau, store_rho, store_h = (np.zeros((nthin, T)), np.zeros((nthin, T)),
                                     np.zeros((nthin, T)))
    counttau = counth = countrho = countsigrho = countsigtau = 0

    def kmul(rho, v):                           # Krho*v
        out = v.copy()
        out[1:] -= rho[1:] * v[:-1]
        return out

    def kmul_t(rho, w):                         # Krho'*w
        out = w.copy()
        out[:-1] -= rho[1:] * w[1:]
        return out

    def sy_band(rho, e):                        # Krho'*diag(e)*Krho
        dg = e.copy()
        dg[:-1] += rho[1:]**2 * e[1:]
        return dg, -rho[1:] * e[1:]

    def kh_band(s):                             # Kh'*diag(s)*Kh, Kh the first differences
        dg = s.copy()
        dg[:-1] += s[1:]
        return dg, -s[1:]

    def mu0_of(rho):                            # Krho \ [rho(1)*y0; 0; ...; 0]
        return np.cumprod(np.concatenate([[rho[0] * y0], rho[1:]]))

    def h_mode(h, s2, ksk):                     # Newton steps to the mode of h
        errh, ht = 1, h
        while errh > 1e-3:
            sexpht = s2 / np.exp(ht)
            fh = -.5 + .5 * sexpht
            Gh = .5 * sexpht
            dgh = ksk[0] + Gh
            Ch = _tri_chol(dgh, ksk[1])
            newht = Ch.solve_t(Ch.solve(fh + Gh * ht))
            errh = np.max(np.abs(newht - ht))
            ht = newht
        return ht, dgh, Ch

    # initialize the Markov chain
    sigtau, sigrho, sigh = .01, .001, .1
    h = np.log(np.var(y, ddof=1)) * np.ones(T)
    rho = np.maximum(np.abs(y) / np.max(y) - .1, .5)
    expinvh = np.exp(-h)
    S = np.r_[invVtau, np.full(T - 1, 1 / sigtau)]
    mu0 = mu0_of(rho)
    sy, kh = sy_band(rho, expinvh), kh_band(S)
    cholH = _tri_chol(sy[0] + kh[0], sy[1] + kh[1])
    taut = cholH.solve_t(cholH.solve(kmul_t(rho, expinvh * kmul(rho, y - mu0))))
    taut = np.minimum(taut, b - .1)
    taut = np.maximum(taut, a + .1)
    while True:
        tau = taut + cholH.solve_t(r.randn(T))
        if np.max(tau) <= b and np.min(tau) >= a:
            break
    sqrtsigtau = math.sqrt(sigtau)
    ystar = y - tau
    KSKh = kh_band(np.r_[invVh, np.full(T - 1, 1 / sigh)])
    s2 = (ystar - rho * np.r_[y0, ystar[:-1]])**2
    ht, dgh, Ch = h_mode(h, s2, KSKh)
    h = ht + Ch.solve_t(r.randn(T))

    # MCMC starts here
    for loop in range(1, nloop + 1):

        # sample tau
        mu0 = mu0_of(rho)
        expinvh = np.exp(-h)
        S = np.r_[invVtau, np.full(T - 1, 1 / sigtau)]
        sy, kh = sy_band(rho, expinvh), kh_band(S)
        dgH, subH = sy[0] + kh[0], sy[1] + kh[1]
        cholH = _tri_chol(dgH, subH)
        taut = cholH.solve_t(cholH.solve(kmul_t(rho, expinvh * kmul(rho, y - mu0))))
        taut = np.minimum(taut, b - .05)
        taut = np.maximum(taut, a + .05)

        def ftau(x, v):                         # the log target plus .5*v'*H*v
            u = y - x - mu0
            return (-.5 * (expinvh @ kmul(rho, u)**2) - .5 * (x[0] - tau0)**2 * invVtau
                    - .5 * np.sum(np.diff(x)**2) / sigtau
                    - np.sum(np.log(ndtr((b - x[:-1]) / sqrtsigtau)
                                    - ndtr((a - x[:-1]) / sqrtsigtau)))
                    + .5 * _tri_quad(dgH, subH, v))
        # AR step: the constant c, at the mode of the linear model
        logc = ftau(taut, np.zeros(T)) + lg3
        flag, count = False, 0
        while not flag and count < 1000:        # give up when count >= 1000
            tauc = taut + cholH.solve_t(r.randn(T))
            if np.max(tauc) <= b - .01 and np.min(tauc) >= a + .01:
                alpARc = ftau(tauc, tauc - taut) - logc
                if alpARc > math.log(r.rand()):
                    flag = True
            count += 1
        if flag:
            alpAR = ftau(tau, tau - taut) - logc
            if alpAR < 0:
                alpMH = 1
            elif alpARc < 0:
                alpMH = -alpAR
            else:
                alpMH = alpARc - alpAR
            if alpMH > math.log(r.rand()):
                tau = tauc
                counttau += 1

        # sample rho
        ystar = y - tau
        X = np.r_[y0, ystar[:-1]]
        XinvSy = X * expinvh
        XinvSyX = XinvSy * X
        kr = kh_band(np.r_[invVrho, np.full(T - 1, 1 / sigrho)])
        dgR, subR = XinvSyX + kr[0], kr[1]
        cholHrho = _tri_chol(dgR, subR)
        rhot = cholHrho.solve_t(cholHrho.solve(XinvSy * ystar))
        rhot = np.minimum(rhot, rhob - .05)
        rhot = np.maximum(rhot, .05)
        sqrtsigrho = math.sqrt(sigrho)

        def frho(x, v):
            u = ystar - X * x
            return (-.5 * ((u * expinvh) @ u) - .5 * x[0]**2 * invVrho
                    - .5 * np.sum(np.diff(x)**2) / sigrho
                    - np.sum(np.log(ndtr((rhob - x[:-1]) / sqrtsigrho)
                                    - ndtr(-x[:-1] / sqrtsigrho)))
                    + .5 * _tri_quad(dgR, subR, v))
        logc = frho(rhot, np.zeros(T)) + lg3
        flag, count = False, 0
        while not flag and count < 1000:        # give up when count >= 1000
            rhoc = rhot + cholHrho.solve_t(r.randn(T))
            if np.max(rhoc) <= rhob - .005 and np.min(rhoc) >= .005:
                alpARc = frho(rhoc, rhoc - rhot) - logc
                if alpARc > math.log(r.rand()):
                    flag = True
            count += 1
        if flag:
            alpAR = frho(rho, rho - rhot) - logc
            if alpAR < 0:
                alpMH = 1
            elif alpARc < 0:
                alpMH = -alpAR
            else:
                alpMH = alpARc - alpAR
            if alpMH > math.log(r.rand()):
                rho = rhoc
                countrho += 1

        # sample h
        KSKh = kh_band(np.r_[invVh, np.full(T - 1, 1 / sigh)])
        s2 = (ystar - rho * np.r_[y0, ystar[:-1]])**2
        ht, dgh, cholHh = h_mode(h, s2, KSKh)

        def fh(x, v):
            return (-.5 * _tri_quad(KSKh[0], KSKh[1], x) - .5 * np.sum(x) - .5 * (np.exp(-x) @ s2)
                    + .5 * _tri_quad(dgh, KSKh[1], v))
        # AR step
        logc = fh(ht, np.zeros(T)) + lg3
        while True:
            hc = ht + cholHh.solve_t(r.randn(T))
            alpARc = fh(hc, hc - ht) - logc
            if alpARc > math.log(r.rand()):
                break
        # MH step
        alpAR = fh(h, h - ht) - logc
        if alpAR < 0:
            alpMH = 1
        elif alpARc < 0:
            alpMH = -alpAR
        else:
            alpMH = alpARc - alpAR
        if alpMH > math.log(r.rand()):
            h = hc
            counth += 1

        # sample sigtau
        newStau = Stau0 + np.sum(np.diff(tau)**2) / 2
        sigtauc = 1 / r.gamrnd(newnutau, 1 / newStau)
        sqrtsigtauc = math.sqrt(sigtauc)
        sqrtsigtau = math.sqrt(sigtau)
        siga = a - tau[:-1]
        sigb = b - tau[:-1]
        alpMH = (-np.sum(np.log(ndtr(sigb / sqrtsigtauc) - ndtr(siga / sqrtsigtauc)))
                 + np.sum(np.log(ndtr(sigb / sqrtsigtau) - ndtr(siga / sqrtsigtau))))
        if alpMH > math.log(r.rand()):
            sigtau = sigtauc
            sqrtsigtau = sqrtsigtauc
            countsigtau += 1

        # sample sigrho
        newSrho = Srho0 + np.sum(np.diff(rho)**2) / 2
        sigrhoc = 1 / r.gamrnd(newnurho, 1 / newSrho)
        sqrtsigrhoc = math.sqrt(sigrhoc)
        sqrtsigrho = math.sqrt(sigrho)
        alpMH = (-np.sum(np.log(ndtr((1 - rho) / sqrtsigrhoc) - ndtr(-rho / sqrtsigrhoc)))
                 + np.sum(np.log(ndtr((1 - rho) / sqrtsigrho) - ndtr(-rho / sqrtsigrho))))
        if alpMH > math.log(r.rand()):
            sigrho = sigrhoc
            sqrtsigrho = sqrtsigrhoc
            countsigrho += 1

        # sample sigh
        newS = Sh0 + np.sum(np.diff(h)**2) / 2
        sigh = 1 / r.gamrnd(newnuh, 1 / newS)

        if loop > burnin:
            i = loop - burnin
            store_sig[i - 1] = sigtau, sigrho, sigh
            store_last[i - 1] = tau[-1], rho[-1], h[-1]
            if nthin and i % int(thin) == 0 and i // int(thin) <= nthin:
                k = i // int(thin) - 1
                store_tau[k], store_rho[k], store_h[k] = tau, rho, h

    return ssm.Struct(sig=store_sig, last=store_last, tau=store_tau, rho=store_rho, h=store_h,
                      acc=np.array([counttau, countrho, counth]) / nloop)


def ckp_forecast(r, yT, rng=None):
    """ckp_forecast - the predictive distributions of the bounded trend model of Chan, Koop and
    Potter (2013) at each posterior draw of ckp_run, for y_{T+1} and for the average of
    y_{T+1}, ..., y_{T+4}. Each draw simulates tau, rho and h four quarters ahead: tau and rho as
    random walks truncated to (0, 5) and (0, 1), h as a random walk. Given those paths the gap
    c_t = y_t - tau_t is a Gaussian AR(1) from c_T = yT - tau_T, so both targets are normal:
      y_{T+1}:  mean tau_{T+1} + rho_{T+1}*c_T, variance exp(h_{T+1});
      average:  mean of tau_{T+j} + P_j*c_T over j, with P_j = rho_{T+1}...rho_{T+j},
                variance sum_k w_k^2 exp(h_{T+k}),
                w_k = (1/4) sum_{j>=k} rho_{T+k+1}...rho_{T+j}.
      f.m1, f.v1, f.m4, f.v4 : n-vectors of the means and variances of the two targets
    """
    g = stream(rng)
    sig, last = np.asarray(r['sig'], dtype=float), np.asarray(r['last'], dtype=float)
    n = sig.shape[0]
    tau, rho, h = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4))
    pt, pr, ph = last[:, 0], last[:, 1], last[:, 2]
    for q in range(4):
        pt = ssm.tnormrnd(pt, sig[:, 0], 0, 5, rng=g)
        pr = ssm.tnormrnd(pr, sig[:, 1], 0, 1, rng=g)
        ph = ph + np.sqrt(sig[:, 2]) * g.randn(n)
        tau[:, q], rho[:, q], h[:, q] = pt, pr, ph
    cT = yT - last[:, 0]
    f = ssm.Struct(m1=tau[:, 0] + rho[:, 0] * cT, v1=np.exp(h[:, 0]))
    P = np.cumprod(rho, axis=1)
    f.m4 = np.mean(tau, axis=1) + np.mean(P, axis=1) * cT
    f.v4 = np.zeros(n)
    for k in range(4):
        w, prodk = np.zeros(n), np.ones(n)
        for j in range(k, 4):
            if j > k:
                prodk = prodk * rho[:, j]
            w = w + prodk
        f.v4 = f.v4 + (w / 4)**2 * np.exp(h[:, k])
    return f


# ---- M1 of Chan, Clark and Koop (2018) ----

def _hpsi_cols(psi, s, start, T):
    """Hpsi^{-1} X with Hpsi = I + psi*L, for the X whose column c holds s[c] in row start[c] and
    zeros elsewhere, with the entries of absolute value 1e-6 or less dropped: column c holds
    s[c]*(-psi)^k in row start[c] + k. Returns W, with W[k, c] the entry in row start[c] + k,
    zero where it is dropped or below the last row."""
    K = 1                                       # rows of the longest column kept
    amax, apsi = float(np.max(np.abs(s))), abs(psi)
    while K < T and amax * apsi**K > 1e-6:
        K += 1
    W = np.empty((K, s.size))
    W[0] = s
    W[1:] = -psi
    W = np.cumprod(W, axis=0)
    W[(np.abs(W) <= 1e-6) | (start[None, :] + np.arange(K)[:, None] >= T)] = 0
    return W


def _cross(Wa, Wb, m):
    """sum_i Xa[i, l+m]*Xb[i, l] over l, for the columns Wa and Wb of _hpsi_cols that start in
    row l; Wa and Wb may hold several pairs along a first axis"""
    K, n = Wa.shape[-2:]
    return np.sum(Wa[..., :K - m, m:] * Wb[..., m:, :n - m], axis=-2)


def _xt_v(W, v):
    """X' v for the X of _hpsi_cols whose column j starts in row j"""
    K, n = W.shape
    vp = np.concatenate([v, np.zeros(K)])
    return np.sum(W * vp[np.arange(K)[:, None] + np.arange(n)[None, :]], axis=0)


def _sym_dia(bands):
    """the symmetric dia_array whose entries (c+m, c) and (c, c+m) are bands[m][c]"""
    n = bands[0].size
    M = len(bands) - 1
    data = np.zeros((2 * M + 1, n))
    for m, g in enumerate(bands):
        data[M - m, :n - m] = g[:n - m]
        data[M + m, m:] = g[:n - m]
    return sp.dia_array((data, np.arange(-M, M + 1)), shape=(n, n))


def _logA(x, sb):
    """log(Phi((1-x)/sb) - Phi(-x/sb)) for a scalar x"""
    return math.log(.5 * math.erfc(-(1 - x) / sb / math.sqrt(2))
                    - .5 * math.erfc(x / sb / math.sqrt(2)))


def _draw_b(b, dg, sub, rv, sb, L, r):
    """one sweep over the path b in blocks of L: each block is proposed from its Gaussian
    conditional given the rest, N(K_CC^{-1}(r_C - K_{C,-C} b_{-C}), K_CC^{-1}), and kept if it lies
    in (0,1) and passes the Metropolis-Hastings step for the truncation constants of
    b_t | b_{t-1}, which depend on b_t through 1/A(b_t), A(x) = Phi((1-x)/sb) - Phi(-x/sb), for
    t < T. K is tridiagonal, with diagonal dg and subdiagonal sub. Returns the share of blocks
    kept."""
    T = b.size
    edges = np.unique(np.concatenate([[0], np.arange(r.randi(L) - 1, T, L), [T]])).tolist()
    nb = len(edges) - 1
    bl, dgl, subl, rvl = b.tolist(), dg.tolist(), sub.tolist(), rv.tolist()
    lA = np.log(ndtr((1 - b[:-1]) / sb) - ndtr(-b[:-1] / sb)).tolist()   # log A(b_t), t < T
    kept = 0
    for j in range(nb):
        c0, c1 = edges[j], edges[j + 1]
        n = c1 - c0
        # r_C - K(C,:)*b + K_CC*b_C: only the neighbours outside the block remain
        rhs = rvl[c0:c1]
        if c0 > 0:
            rhs[0] -= subl[c0 - 1] * bl[c0 - 1]
        if c1 < T:
            rhs[-1] -= subl[c1 - 1] * bl[c1]
        # the lower Cholesky factor of K_CC: diagonal l, subdiagonal m
        l, m = [0.0] * n, [0.0] * n
        l[0] = math.sqrt(dgl[c0])
        for i in range(n - 1):
            m[i] = subl[c0 + i] / l[i]
            l[i + 1] = math.sqrt(dgl[c0 + i + 1] - m[i] * m[i])
        w = [0.0] * n                           # Ch \ rhs
        w[0] = rhs[0] / l[0]
        for i in range(1, n):
            w[i] = (rhs[i] - m[i - 1] * w[i - 1]) / l[i]
        e = r.randn(n).tolist()
        mean, dev = [0.0] * n, [0.0] * n        # Ch' \ w and Ch' \ e
        mean[n - 1], dev[n - 1] = w[n - 1] / l[n - 1], e[n - 1] / l[n - 1]
        for i in range(n - 2, -1, -1):
            mean[i] = (w[i] - m[i] * mean[i + 1]) / l[i]
            dev[i] = (e[i] - m[i] * dev[i + 1]) / l[i]
        bc = [mean[i] + dev[i] for i in range(n)]
        u = r.rand()
        if all(0 < x < 1 for x in bc):
            nt = min(c1, T - 1) - c0            # the periods t < T of the block
            lc = [_logA(bc[i], sb) for i in range(nt)]
            if math.log(u) < sum(lA[c0:c0 + nt]) - sum(lc):
                bl[c0:c1] = bc
                lA[c0:c0 + nt] = lc
                kept += 1
    b[:] = bl
    return b, kept / nb


def cck_sampler(pi, pi0, z, nsim, burnin, rng=None):
    """cck_sampler - Gibbs sampler for M1 of Chan, Clark and Koop (2018), inflation pi_t with the
    long-run expectation z_t:
      pi_t - pistar_t = b_t (pi_{t-1} - pistar_{t-1}) + v_t,  v_t ~ N(0, exp(lv_t)),
      z_t = d0_t + d1_t pistar_t + w_t + psi w_{t-1},  w_t ~ N(0, sigw2),  w_0 = 0,
      pistar_t = pistar_{t-1} + n_t,  n_t ~ N(0, exp(ln_t)) for t > 1,  pistar_1 ~ N(0, 5),
      b_t | b_{t-1} ~ N(b_{t-1}, sigb2) truncated to (0,1),  b_1 ~ N(0, Vb) on (0,1),
      d_t = mud + rhod.*(d_{t-1} - mud) + N(0, diag(sigd2)),  d_1 from its stationary law,
      lv_t (t >= 1) and ln_t (t >= 2) random walks with variances phiv, phin,
      lv_1, ln_2 ~ N(0, 5),
    with pi_0 = pi0 and pistar_0 = 0 in the first gap. The priors of pistar_1, b, the
    log-volatilities and their variances are the tutorial's common priors, those of the bounded
    trend model; the rest are those of the paper's main_forecasting.m. pi, z are T-vectors, from
    the quarter after pi0.

    Blocks, in the order of forecast_M1.m: pistar by ssm.simulate_states, with the MA error of z
    projected out through Hpsi^{-1} as in the published code (entries below 1e-6 dropped); b in
    blocks of five (_draw_b); d by ssm.simulate_states; psi by ma1_psi; mud; rhod (independence
    Metropolis-Hastings); lv and ln by ssm.ksc_rw_diffuse; sigb2 (Metropolis-Hastings for the
    truncation constants of b_1, ..., b_{T-1}); sigd2; sigw2; phiv; phin. d_1 has its stationary
    precision (1-rhod^2)/sigd2 in every d step.
      out.theta : nsim x 11 [psi mud' rhod' sigd2' sigb2 sigw2 phiv phin]
      out.last  : nsim x 4 [pistar_T b_T lv_T ln_T], the states the forecasts start from
      out.pistar: posterior mean of the path pistar
      out.acc   : acceptance rates of the blocks of b, of psi and of sigb2
    """
    r = stream(rng)
    pi = np.asarray(pi, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()
    T = pi.size
    # priors: Vpi1, Vb, nub0/Sb0, nuv0/Sv0, nun0/Sn0 and Vlam are the common ones, the rest
    # those of main_forecasting.m
    Vpi1, Vb, Vpsi = 5, 1, .25**2
    mud0, Vmud = np.array([0., 1.]), np.array([.1**2, .1**2])
    rhod0, Vrhod = np.array([.95, .95]), np.array([.1**2, .1**2])
    nud0 = 5 * np.ones(2)
    Sd0 = np.array([.01, .001]) * (nud0 - 1)
    nub0 = 10; Sb0 = .001 * (nub0 - 1)
    nuw0 = 5; Sw0 = .01 * (nuw0 - 1)
    nuv0 = 10; Sv0 = .05 * (nuv0 - 1)
    nun0 = 10; Sn0 = .05 * (nun0 - 1)
    Vlam = 5
    # initial values (forecast_M1.m)
    sigd2 = .001 * np.ones(2)
    sigb2, sigw2, phiv, phin = .01, .2, .1, .1
    lv = np.log(np.var(pi, ddof=1) / 2) * np.ones(T)
    ln = lv.copy()
    mud, rhod = np.array([0., 1.]), np.array([.98, .98])
    d = np.tile(mud, T)
    b = .3 + .05 * r.rand(T)
    psi = 0.0
    t0 = np.arange(T)
    ones = np.ones(T)

    out = ssm.Struct(theta=np.zeros((nsim, 11)), last=np.zeros((nsim, 4)), pistar=np.zeros(T))
    acc = np.zeros(3)
    L = 5
    for loop in range(1, nsim + burnin + 1):
        # pistar: K = Hb'*iLv*Hb + Xp'*Xp/sigw2 + H'*diag([1/Vpi1; exp(-ln(2:end))])*H, with
        # Hb = I - b_t L and Xp = Hpsi^{-1} diag(D(:,2))
        eLv = np.exp(-lv)
        D1, D2 = d[0::2], d[1::2]
        Wp = _hpsi_cols(psi, D2, t0, T)
        zt = lfilter([1.0], [1.0, psi], z - D1)
        pr = np.concatenate([[1 / Vpi1], np.exp(-ln[1:])])
        band = [_cross(Wp, Wp, m) / sigw2 for m in range(max(Wp.shape[0], 2))]
        band[0] = band[0] + eLv + pr
        band[0][:-1] += b[1:]**2 * eLv[1:] + pr[1:]
        band[1] = band[1] - b[1:] * eLv[1:] - pr[1:]
        Hbpi = pi.copy()                        # Hb*pi - cb
        Hbpi[1:] -= b[1:] * pi[:-1]
        Hbpi[0] -= b[0] * pi0
        w = eLv * Hbpi
        cp = w.copy()
        cp[:-1] -= b[1:] * w[1:]
        pistar = ssm.simulate_states(_sym_dia(band), cp + _xt_v(Wp, zt) / sigw2, rng=r)[0]

        # b, in blocks of L at a random offset
        gap = pi - pistar
        xb = np.concatenate([[pi0], gap[:-1]])
        sb = np.full(T, 1 / sigb2)
        sb[0] = 1 / Vb
        dgK = xb**2 * eLv + sb
        dgK[:-1] += sb[1:]
        b, a = _draw_b(b, dgK, -sb[1:], xb * gap * eLv, math.sqrt(sigb2), L, r)
        acc[0] += a

        # d: K = Pd + Xt'*Xt/sigw2, with Xt = Hpsi^{-1} surform([ones(T,1) pistar]) and
        # Pd = Hr'*diag(.)*Hr, Hr = I - rhod L^2
        W = _hpsi_cols(psi, np.concatenate([ones, pistar]), np.concatenate([t0, t0]), T)
        W1, Wq, K = W[:, :T], W[:, T:], W.shape[0]
        nband = max(2 * K, 3)
        band = [np.zeros(2 * T - o) for o in range(nband)]
        Wa, Wb = np.stack([W1, Wq, Wq, W1]), np.stack([W1, Wq, W1, Wq])
        for mm in range(K):
            C = _cross(Wa, Wb, mm)
            band[2 * mm][0::2], band[2 * mm][1::2], band[2 * mm + 1][0::2] = C[0], C[1], C[2]
            if mm > 0:
                band[2 * mm - 1][1::2] = C[3]
        band = [g / sigw2 for g in band]
        e0 = np.concatenate([(1 - rhod**2) / sigd2, np.tile(1 / sigd2, T - 1)])
        rr = np.tile(rhod, T - 1)
        dPd = e0.copy()
        dPd[:-2] += rr**2 * e0[2:]
        sPd = -rr * e0[2:]
        band[0] = band[0] + dPd
        band[2] = band[2] + sPd
        deld = np.empty(2 * T)
        for i in range(2):
            deld[i::2] = lfilter([1.0], [1.0, -rhod[i]],
                                 np.concatenate([[mud[i]], np.full(T - 1, (1 - rhod[i]) * mud[i])]))
        Pdd = dPd * deld
        Pdd[2:] += sPd * deld[:-2]
        Pdd[:-2] += sPd * deld[2:]
        zs = lfilter([1.0], [1.0, psi], z)
        cd = np.empty(2 * T)
        cd[0::2], cd[1::2] = _xt_v(W1, zs), _xt_v(Wq, zs)
        d = ssm.simulate_states(_sym_dia(band), Pdd + cd / sigw2, rng=r)[0]
        D = d.reshape(T, 2)

        # psi
        xd = D[:, 0] + pistar * D[:, 1]
        psi, a = ma1_psi(psi, z - xd, ones / sigw2, Vpsi, .99, rng=r)
        acc[1] += a

        # mud and rhod
        for i in range(2):
            Dm = 1 / (1 / Vmud[i] + ((T - 1) * (1 - rhod[i])**2 + (1 - rhod[i]**2)) / sigd2[i])
            mh = Dm * (mud0[i] / Vmud[i] + (1 - rhod[i]**2) / sigd2[i] * D[0, i]
                       + (1 - rhod[i]) / sigd2[i] * np.sum(D[1:, i] - rhod[i] * D[:-1, i]))
            mud[i] = mh + math.sqrt(Dm) * r.randn()
        for i in range(2):
            X, Y = D[:-1, i] - mud[i], D[1:, i] - mud[i]
            Dr = 1 / (1 / Vrhod[i] + X @ X / sigd2[i])
            rc = Dr * (rhod0[i] / Vrhod[i] + X @ Y / sigd2[i]) + math.sqrt(Dr) * r.randn()

            def g(x):
                return (-.5 * math.log(sigd2[i] / (1 - x**2))
                        - .5 * (1 - x**2) / sigd2[i] * (D[0, i] - mud[i])**2)
            if abs(rc) < .98 and math.exp(g(rc) - g(rhod[i])) > r.rand():
                rhod[i] = rc

        # the log-volatilities
        lv = ssm.ksc_rw_diffuse(np.log((gap - b * xb)**2 + .0001), lv, phiv, Vlam, rng=r)[0]
        dps = pistar[1:] - pistar[:-1]
        lnn = ssm.ksc_rw_diffuse(np.log(dps**2 + .0001), ln[1:], phin, Vlam, rng=r)[0]
        ln = np.concatenate([lnn[:1], lnn])     # ln[0] is not used

        # sigb2, with the truncation constants of b_1, ..., b_{T-1}
        db = b[1:] - b[:-1]
        sc = 1 / r.gamrnd(nub0 + (T - 1) / 2, 1 / (Sb0 + np.sum(db**2) / 2))

        def lz(s):
            return np.sum(np.log(ndtr((1 - b[:-1]) / math.sqrt(s)) - ndtr(-b[:-1] / math.sqrt(s))))
        if lz(sigb2) - lz(sc) > math.log(r.rand()):
            sigb2 = sc
            acc[2] += 1

        # sigd2, sigw2, phiv, phin
        for i in range(2):
            e = np.concatenate([[(D[0, i] - mud[i]) * math.sqrt(1 - rhod[i]**2)],
                                D[1:, i] - rhod[i] * D[:-1, i] - mud[i] * (1 - rhod[i])])
            sigd2[i] = 1 / r.gamrnd(nud0[i] + T / 2, 1 / (Sd0[i] + e @ e / 2))
        e = lfilter([1.0], [1.0, psi], z - xd)
        sigw2 = 1 / r.gamrnd(nuw0 + T / 2, 1 / (Sw0 + e @ e / 2))
        dl = lv[1:] - lv[:-1]
        phiv = 1 / r.gamrnd(nuv0 + (T - 1) / 2, 1 / (Sv0 + np.sum(dl**2) / 2))
        dl = ln[2:] - ln[1:-1]
        phin = 1 / r.gamrnd(nun0 + (T - 2) / 2, 1 / (Sn0 + np.sum(dl**2) / 2))

        if loop > burnin:
            i = loop - burnin - 1
            out.theta[i] = (psi, mud[0], mud[1], rhod[0], rhod[1], sigd2[0], sigd2[1], sigb2,
                            sigw2, phiv, phin)
            out.last[i] = pistar[-1], b[-1], lv[-1], ln[-1]
            out.pistar = out.pistar + pistar / nsim
    out.acc = acc / (nsim + burnin)
    return out


def cck_forecast(out, piT, rng=None):
    """cck_forecast - the predictive distributions of inflation under M1 of Chan, Clark and Koop
    (2018) at each posterior draw of cck_sampler, for pi_{T+1} and for the average of
    pi_{T+1}, ..., pi_{T+4}. Each draw simulates b (truncated to (0,1)) and the two
    log-volatilities four quarters ahead; given those, both targets are normal, with the trend
    innovations and the gap integrated out. With c_T = piT - pistar_T, N_j = exp(ln_{T+j}),
    V_j = exp(lv_{T+j}) and P_j = b_{T+1}...b_{T+j}:
      pi_{T+1}:  mean pistar_T + b_{T+1} c_T,  variance N_1 + V_1;
      average:   mean pistar_T + c_T mean_j P_j,  variance (16N_1 + 9N_2 + 4N_3 + N_4)/16
                 + sum_k (w_k/4)^2 V_k,  w_k = sum_{j>=k} b_{T+k+1}...b_{T+j}.
    forecast_M1.m of the paper draws the trend path as well and uses the same formulas given it.
      f.m1, f.v1, f.m4, f.v4 : nsim-vectors of the means and variances of the two targets
    """
    r = stream(rng)
    last, theta = np.asarray(out['last'], dtype=float), np.asarray(out['theta'], dtype=float)
    n = last.shape[0]
    sigb2, phiv, phin = theta[:, 7], theta[:, 9], theta[:, 10]
    b, lv, ln = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4))
    pb, pv, pn = last[:, 1], last[:, 2], last[:, 3]
    for q in range(4):
        pv = pv + np.sqrt(phiv) * r.randn(n)
        pn = pn + np.sqrt(phin) * r.randn(n)
        pb = ssm.tnormrnd(pb, sigb2, 0, 1, rng=r)
        lv[:, q], ln[:, q], b[:, q] = pv, pn, pb
    N, V = np.exp(ln), np.exp(lv)
    cT = piT - last[:, 0]
    f = ssm.Struct(m1=last[:, 0] + b[:, 0] * cT, v1=N[:, 0] + V[:, 0])
    f.m4 = last[:, 0] + np.mean(np.cumprod(b, axis=1), axis=1) * cT
    f.v4 = (16 * N[:, 0] + 9 * N[:, 1] + 4 * N[:, 2] + N[:, 3]) / 16
    for k in range(4):
        w, pk = np.zeros(n), np.ones(n)
        for j in range(k, 4):
            if j > k:
                pk = pk * b[:, j]
            w = w + pk
        f.v4 = f.v4 + (w / 4)**2 * V[:, k]
    return f


def ma1_psi(psi, x, iv, Vpsi, bound, rng=None):
    """ma1_psi - one independence Metropolis-Hastings step for the coefficient of an MA(1) error,
    x_t = u_t + psi*u_{t-1}, u_t ~ N(0, 1/iv_t), u_0 = 0, with prior psi ~ N(0, Vpsi) on
    (-bound, bound). The proposal is normal at the mode of the conditional density, found by
    Newton steps from the best of 40 grid points, with the curvature there as its precision; the
    derivatives of u come from the same recursion as u. Returns psi and whether the step
    accepted.
      Random numbers: randn, then rand.
    """
    r = stream(rng)
    x = np.asarray(x, dtype=float).ravel()
    iv = np.asarray(iv, dtype=float).ravel()
    grid = np.linspace(-.975, .975, 40) * bound
    U = np.tile(x[:, None], (1, grid.size))    # u at every grid point: the recursion of u
    A, k = -grid, 1                            # unrolled by doubling, u_t = sum_j A^j x_{t-j}
    while k < x.size:
        U[k:] += A * U[:-k]
        A, k = A * A, 2 * k
    fc = -.5 * (iv @ U**2) - .5 * grid**2 / Vpsi
    j = int(np.argmax(fc))
    pm, Dp = _mode_newton(grid[j], x, iv, Vpsi, bound)
    pc = pm + math.sqrt(Dp) * r.randn()
    ua = r.rand()
    accepted = False
    if abs(pc) < bound:
        la = (_logcond(pc, x, iv, Vpsi) - _logcond(psi, x, iv, Vpsi)
              + .5 * (pc - pm)**2 / Dp - .5 * (psi - pm)**2 / Dp)
        if math.log(ua) < la:
            psi, accepted = pc, True
    return psi, accepted


def _logcond(q, x, iv, Vpsi):
    u = lfilter([1.0], [1.0, q], x)
    return -.5 * (iv @ u**2) - .5 * q**2 / Vpsi


def _mode_newton(p, x, iv, Vpsi, bound):
    def derivs(q):
        u = lfilter([1.0], [1.0, q], x)
        v = lfilter([1.0], [1.0, q], -np.concatenate([[0], u[:-1]]))
        w = lfilter([1.0], [1.0, q], -2 * np.concatenate([[0], v[:-1]]))
        d1 = -np.sum(iv * u * v) - q / Vpsi
        d2 = -np.sum(iv * (v**2 + u * w)) - 1 / Vpsi
        return d1, d2
    for _ in range(100):
        d1, d2 = derivs(p)
        if d2 >= 0:
            break
        pn = min(max(p - d1 / d2, -bound + 1e-3), bound - 1e-3)
        if abs(pn - p) < 1e-10:
            p = pn
            break
        p = pn
    d2 = derivs(p)[1]
    Dp = -1 / d2 if d2 < 0 else .05**2
    return p, Dp
