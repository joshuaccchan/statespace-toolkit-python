import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_triangular

from .._diffmat import diffmat
from .._ksc_rw_diffuse import ksc_rw_diffuse
from .._restrict import restrict
from .._rng import as_rng
from .._simulate_states import simulate_states
from .._struct import Struct
from .._surform import surform
from ._mix import mixquantile


def tvp_midas(y, X, W, A, tvb=True, tvtheta=True, sv=True, prior=None, nsim=10000, burnin=5000,
              rng=None, thin=0, quantiles=(.05, .1, .5, .9, .95)):
    """ssm.models.tvp_midas - posterior sampler for the MIDAS regressions of Chan, Poon and
    Zhu (2026), whose coefficients, weights and volatility can each vary over time, and the
    nowcast of the next period. Written for this toolkit.

      res = ssm.models.tvp_midas(y, X, W, A)
      res = ssm.models.tvp_midas(y, X, W, A, tvb=True, tvtheta=False, sv=True, nsim=10000,
                                 burnin=5000)

      y    : T-vector, the low-frequency series
      X    : regressors with coefficients of their own, such as an intercept, lags of y and
             monthly predictors, T x k0; a row T+1 holds the regressors of the period to
             nowcast
      W, A : lists of the regressors w_jt' and the restriction rows a_jt' of the J
             high-frequency predictors (ssm.midas_basis), each with as many rows as X; the
             first column of each A[j] is positive: ones with the default scale of
             ssm.midas_basis, the numbers of observations with its 'sum' scale

      tvb     : True lets the coefficients follow random walks; default True
      tvtheta : True lets the weights follow random walks; default True
      sv      : True lets the log-volatility follow a random walk; default True
      prior   : dict with any of the keys Vb and Vtheta, the prior variances of the first or
                constant coefficients and weights (default 10 each); omega2 and xi2, [nu S]
                of the IG priors of the random-walk variances of the coefficients and of the
                weights (defaults [5 .004] and [10 .001]; xi2 may have one row per predictor,
                J x 2); Vg, the prior variance of g_1 (default 10); sigma2g, [nu S] of the IG
                prior of the variance of its random walk (default [5 .04]); and sigma2, [nu S]
                of the IG prior of a constant error variance (default [5 16])
      nsim    : draws kept, default 10000;  burnin : draws discarded first, default 5000
      rng     : None, an integer seed, a numpy.random.Generator or a ssm.Stream
      thin    : k > 0 also keeps every kth kept draw of the paths in res.draws; default 0
      quantiles : probabilities in (0, 1) of the nowcast quantiles, default
                (.05, .1, .5, .9, .95)

      res.b_mean     : T x (k0+J) posterior means of the coefficients, those on X first
      res.theta_mean : list of J arrays, the T x 5 posterior means of the weights
      res.g_mean     : T-vector, the posterior mean of the log-volatility
      res.xi2_mean   : J x 5 posterior means of the random-walk variances of the weights;
                       zeros for constant weights
      res.max_resid  : largest |a_jt'*theta_jt - 1| over the kept draws, the target period
                       included; for constant weights, of the restriction averaged over the
                       periods
      res.acc        : J x 5 acceptance rates of the steps for the random-walk variances of
                       the weights, after the burn-in; zeros for constant weights
      res.nowcast    : with a row to nowcast, m and v (nsim-vectors), the mean and variance of
                       the normal density of y_{T+1} given each draw; mean and q, the mean
                       and the quantiles of their equally weighted mixture, the predictive
                       density; probs; and theta, a list of J arrays, the nsim x 5 draws of
                       the weights of the period to nowcast
      res.draws      : with thin > 0, b (draws x T x (k0+J)) and theta (list of J arrays,
                       draws x T x 5)
      res.prior, and the settings

    The model is y_t = x_t'*c_t + sum_j beta_jt*theta_jt'*w_jt + e_t, e_t ~ N(0, exp(g_t)),
    with a_jt'*theta_jt = 1, which identifies beta_jt as the overall impact of predictor j.
    The coefficients b_t = [c_t; beta_t] and each theta_jt start from N(0, Vb*I) and
    N(0, Vtheta*I) and follow random walks with diagonal covariances, whose entries have the
    priors IG(omega2) and IG(xi2); constant ones have the priors N(0, Vb*I) and
    N(0, Vtheta*I), and constant weights meet the restriction averaged over the periods.
    g_t starts from N(0, Vg) and follows a random walk with an IG(sigma2g) variance; a
    constant error variance has the prior IG(sigma2). IG(nu, S) has density proportional to
    x^(-nu-1)*exp(-S/x). Each sweep draws b given the weights (ssm.simulate_states), the
    weights of each predictor given b and the other weights (ssm.simulate_states, then
    ssm.restrict), g (ssm.ksc_rw_diffuse) and the random-walk variances. The variances of
    the weights are drawn one at a time by random-walk Metropolis-Hastings on their logs,
    with step sizes tuned toward an acceptance rate of 0.44 during the burn-in: their full
    conditional is the inverse-gamma one of the unrestricted random walk divided by
    N(1; 0, Q), with Q = Vtheta*A*A' + (A*diag(xi2)*A').*Lmin and Lmin(t,s) = min(t,s) - 1,
    the covariance of the values a_t'*theta_t under that random walk.

    A row to nowcast makes the period to nowcast period T+1 of the weights. It has no
    observation, and its restriction enters every draw of the weights, their average for
    constant weights, and the Q of their variances. Each kept draw then moves the
    coefficients and the log-volatility one period on along their random walks. These moves
    use random numbers, so a run with a row to nowcast draws other values than the same seed
    without one.

    See:
    Chan, J.C.C., Poon, A. and Zhu, D. (2026). Time-Varying Parameter MIDAS Models:
    Application to Nowcasting US Real GDP, Journal of Econometrics, forthcoming.
    Chan, J.C.C. and Jeliazkov, I. (2009). Efficient Simulation and Integrated Likelihood
    Estimation in State Space Models, International Journal of Mathematical Modelling and
    Numerical Optimisation, 1(1/2): 101-120.
    Kim, S., Shephard, N. and Chib, S. (1998). Stochastic Volatility: Likelihood Inference
    and Comparison with ARCH Models, Review of Economic Studies, 65(3): 361-393.
    Rue, H. and Held, L. (2005). Gaussian Markov Random Fields: Theory and Applications,
    Chapman & Hall/CRC, Algorithm 2.6.
    """
    pr = Struct(Vb=10.0, Vtheta=10.0, omega2=np.array([5, .004]), xi2=np.array([10, .001]),
                Vg=10.0, sigma2g=np.array([5, .04]), sigma2=np.array([5, 16.0]))
    for f, v in ({} if prior is None else prior).items():
        if f not in pr:
            raise ValueError(f"unknown prior field '{f}'")
        pr[f] = v

    # checks, and the row to nowcast
    y = np.asarray(y, dtype=float).ravel()
    n = y.size
    if not isinstance(W, (list, tuple)) or not isinstance(A, (list, tuple)) or len(W) != len(A):
        raise ValueError('W and A must be lists with one entry per predictor')
    W = [np.atleast_2d(np.asarray(w, dtype=float)) for w in W]
    A = [np.atleast_2d(np.asarray(a, dtype=float)) for a in A]
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    J, nr = len(W), X.shape[0]
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(X)):
        raise ValueError('y and X must be finite')
    if nr != n and nr != n + 1:
        raise ValueError(f'X has {nr} rows; it needs T = {n}, or T+1 with a row to nowcast')
    kt = W[0].shape[1] if J > 0 else 5
    for j in range(J):
        if W[j].shape != (nr, kt) or A[j].shape != (nr, kt):
            raise ValueError(f'W[{j}] and A[{j}] must be {nr} x {kt}, as many rows as X')
        if not (np.all(np.isfinite(W[j])) and np.all(np.isfinite(A[j]))) or np.any(A[j][:, 0] <= 0):
            raise ValueError(f'W[{j}] and A[{j}] must be finite, and the first column of A[{j}] '
                             'positive')
    if not (np.ndim(nsim) == 0 and nsim >= 1 and nsim == int(nsim) and np.ndim(burnin) == 0
            and burnin >= 0 and burnin == int(burnin)):
        raise ValueError('nsim must be a positive integer and burnin a nonnegative integer')
    if not (np.ndim(thin) == 0 and thin >= 0 and thin == int(thin) and np.ndim(tvb) == 0
            and np.ndim(tvtheta) == 0 and np.ndim(sv) == 0):
        raise ValueError('thin must be a nonnegative integer, and tvb, tvtheta and sv scalars')
    probs = np.array([]) if quantiles is None else np.atleast_1d(np.asarray(quantiles, float))
    if not (probs.size == 0 or (probs.ndim == 1 and np.all((probs > 0) & (probs < 1)))):
        raise ValueError('the quantiles must lie strictly between 0 and 1')

    def pos(v):
        v = np.asarray(v)
        return np.issubdtype(v.dtype, np.number) and np.all(np.isfinite(v)) and np.all(v > 0)
    xp = np.atleast_2d(np.asarray(pr.xi2, dtype=float))
    if not (all(np.size(v) == 1 and pos(v) for v in (pr.Vb, pr.Vtheta, pr.Vg))
            and all(np.size(v) == 2 and pos(v) for v in (pr.omega2, pr.sigma2g, pr.sigma2))
            and pos(xp) and xp.shape[1] == 2 and xp.shape[0] in (1, max(J, 1))):
        raise ValueError('the prior needs positive scalars Vb, Vtheta and Vg, positive pairs '
                         '[nu S] for omega2, sigma2g and sigma2, and for xi2 one pair or one per '
                         'predictor')
    if np.var(y) == 0:
        raise ValueError('y is constant')
    nsim, burnin, thin = int(nsim), int(burnin), int(thin)
    tvb, tvtheta, sv = bool(tvb), bool(tvtheta), bool(sv)
    nowcast = nr == n + 1
    ne = nr                                    # the periods of the weights, the target's too
    if nowcast:
        xT_x0 = X[n]
        xT_w = [W[j][n] for j in range(J)]
        W = [W[j][:n] for j in range(J)]       # A[j] keeps the target's row
        X = X[:n]
    seed = int(rng) if isinstance(rng, (int, np.integer)) else None
    r = as_rng(rng)

    # priors and the matrices of the random walks
    k0 = X.shape[1]
    kb = k0 + J
    Vb, Vth = float(pr.Vb), float(pr.Vtheta)
    nuom, Som = np.ravel(pr.omega2).astype(float)
    if xp.shape[0] == 1:
        xp = np.repeat(xp, max(J, 1), axis=0)  # one row per predictor
    nuxi, Sxi = xp[:, 0], xp[:, 1]
    nug, Sg = np.ravel(pr.sigma2g).astype(float)
    Vg = float(pr.Vg)
    nus, Ss = np.ravel(pr.sigma2).astype(float)
    H7 = sp.kron(diffmat(n), sp.eye_array(kb), format='csc')
    H5 = sp.kron(diffmat(ne), sp.eye_array(kt), format='csc')
    Mr = []
    for j in range(J):
        if tvtheta:
            Mr.append(sp.csr_array((A[j].ravel(), (np.repeat(np.arange(ne), kt),
                                                   np.arange(ne * kt))), shape=(ne, ne * kt)))
        else:
            Mr.append(np.mean(A[j], axis=0, keepdims=True))
    if tvtheta:
        Lmin = np.minimum.outer(np.arange(ne), np.arange(ne)).astype(float)   # min(t,s) - 1
        AA = [Vth * (A[j] @ A[j].T) for j in range(J)]
        step, nacc, nbatch = .3 * np.ones((J, kt)), np.zeros((J, kt)), np.zeros((J, kt))

    # initial values: theta_t = e_1/a_t1 meets each restriction, as a_t1, the sum or the mean
    # of the constant basis function, is positive; theta = e_1/mean(a_t1) meets their average
    Th = []
    for j in range(J):
        if tvtheta:
            Th.append(np.hstack([1 / A[j][:, :1], np.zeros((ne, kt - 1))]))
        else:
            Th.append(np.tile(np.r_[1 / np.mean(A[j][:, 0]), np.zeros(kt - 1)], (ne, 1)))
    g, sig2g = np.log(np.var(y, ddof=1)) * np.ones(n), .1
    om2, xi2 = .01 * np.ones(kb), [.001 * np.ones(kt) for _ in range(J)]
    ym, yv, mres = np.zeros(nsim), np.zeros(nsim), 0.0
    thn = [np.zeros((nsim, kt)) for _ in range(J)]
    b_sum, g_sum = np.zeros((n, kb)), np.zeros(n)
    th_sum = [np.zeros((n, kt)) for _ in range(J)]
    xi2_sum = np.zeros((J, kt))
    if thin > 0:
        ns = nsim // thin
        Db, Dth = np.zeros((ns, n, kb)), [np.zeros((ns, n, kt)) for _ in range(J)]

    c = Struct(X=X, W=W, A=A, n=n, ne=ne, J=J, k0=k0, kb=kb, kt=kt, tvb=tvb, tvtheta=tvtheta,
               sv=sv, Vb=Vb, Vth=Vth, nuom=nuom, Som=Som, nuxi=nuxi, Sxi=Sxi, nug=nug, Sg=Sg,
               Vg=Vg, nus=nus, Ss=Ss, H7=H7, H5=H5, Mr=Mr)
    if tvtheta:
        c.update(AA=AA, Lmin=Lmin)
    st = Struct(Th=Th, g=g, sig2g=sig2g, om2=om2, xi2=xi2)
    for loop in range(1, nsim + burnin + 1):
        B, a = _sweep(c, st, y, step if tvtheta else None, r)
        Th, g, sig2g, om2, xi2 = st.Th, st.g, st.sig2g, st.om2, st.xi2
        if tvtheta:
            for j in range(J):
                if loop <= burnin:
                    nbatch[j] += a[j]
                    if loop % 100 == 0:        # aim at acceptance rates near 0.44
                        step[j] = step[j] * np.exp(nbatch[j] / 100 - .44)
                        nbatch[j] = 0
                else:
                    nacc[j] += a[j]
        if loop > burnin:
            i = loop - burnin - 1
            for j in range(J):
                if tvtheta:
                    mres = max(mres, np.max(np.abs(Mr[j] @ Th[j].ravel() - 1)))
                    xi2_sum[j] += xi2[j]
                else:
                    mres = max(mres, abs(float((Mr[j] @ Th[j][0])[0]) - 1))
            # the period to nowcast: the coefficients and the log-volatility one period on,
            # and the weights of period T+1, drawn with every restriction
            if nowcast:
                bT = B[n - 1].copy()
                if tvb:
                    bT = bT + np.sqrt(om2) * r.randn(kb)
                mT = xT_x0 @ bT[:k0]
                for j in range(J):
                    thn[j][i] = Th[j][ne - 1]
                    mT = mT + bT[k0 + j] * (xT_w[j] @ Th[j][ne - 1])
                gT = g[n - 1] + np.sqrt(sig2g) * r.randn() if sv else g[n - 1]
                ym[i], yv[i] = mT, np.exp(gT)
            b_sum += B
            g_sum += g
            for j in range(J):
                th_sum[j] += Th[j][:n]
            if thin > 0 and (i + 1) % thin == 0:
                k = (i + 1) // thin - 1
                Db[k] = B
                for j in range(J):
                    Dth[j][k] = Th[j][:n]

    res = Struct(b_mean=b_sum / nsim, theta_mean=[s / nsim for s in th_sum], g_mean=g_sum / nsim,
                 xi2_mean=xi2_sum / nsim, max_resid=mres,
                 acc=nacc / nsim if tvtheta else np.zeros((J, kt)))
    if nowcast:
        q = np.array([mixquantile(p, ym, yv) for p in probs])
        res.nowcast = Struct(m=ym, v=yv, mean=np.mean(ym), q=q, probs=probs, theta=thn)
    if thin > 0:
        res.draws = Struct(b=Db, theta=Dth)
    res.prior = pr
    res.update(tvb=tvb, tvtheta=tvtheta, sv=sv, nsim=nsim, burnin=burnin, seed=seed, thin=thin)
    return res


def _sweep(c, st, y, step, r):
    """one sweep of the sampler from the state st (Th, g, sig2g, om2, xi2), whose entries are
    replaced by their new draws; c holds the data, the priors and the matrices of the random
    walks, and step the proposal standard deviations of the steps for xi2; returns the
    coefficients B and the J x kt acceptance flags of those steps (zeros for constant weights)"""
    X, W, A, Mr = c.X, c.W, c.A, c.Mr
    n, ne, J, k0, kb, kt = c.n, c.ne, c.J, c.k0, c.kb, c.kt
    tvb, tvtheta, sv = c.tvb, c.tvtheta, c.sv
    Vb, Vth, Vg = c.Vb, c.Vth, c.Vg
    Th, g, sig2g, om2, xi2 = st.Th, st.g, st.sig2g, st.om2, st.xi2
    ie = np.exp(-g)
    z = np.zeros((n, J))
    for j in range(J):
        z[:, j] = np.sum(Th[j][:n] * W[j], axis=1)
    # the coefficients, given the weights
    Xb = np.hstack([X, z])
    if tvb:
        Z = surform(Xb)
        iS = sp.diags_array(np.concatenate([np.ones(kb) / Vb, np.tile(1 / om2, n - 1)]))
        K = c.H7.T @ iS @ c.H7 + Z.T @ sp.diags_array(ie) @ Z
        B = simulate_states(K, Z.T @ (ie * y), rng=r)[0].reshape(n, kb)
    else:
        K = np.eye(kb) / Vb + Xb.T @ (ie[:, None] * Xb)
        B = np.tile(simulate_states(K, Xb.T @ (ie * y), rng=r)[0], (n, 1))
    # the weights of each predictor, given the coefficients and the other weights
    for j in range(J):
        o = [i for i in range(J) if i != j]
        yt = (y - np.sum(X * B[:, :k0], axis=1)
              - np.sum(B[:, [k0 + i for i in o]] * z[:, o], axis=1))
        Xt = B[:, k0 + j][:, None] * W[j]
        if tvtheta:                        # the period to nowcast has no observation
            Zt = surform(np.vstack([Xt, np.zeros((ne - n, kt))]))
            iee = np.concatenate([ie, np.zeros(ne - n)])
            iS = sp.diags_array(np.concatenate([np.ones(kt) / Vth, np.tile(1 / xi2[j], ne - 1)]))
            K = c.H5.T @ iS @ c.H5 + Zt.T @ sp.diags_array(iee) @ Zt
            th, _, C = simulate_states(K, Zt.T @ (iee * np.concatenate([yt, np.zeros(ne - n)])),
                                       rng=r)
            th = restrict(th, C, Mr[j], np.ones(ne))[0]
            Th[j] = th.reshape(ne, kt)
        else:
            K = np.eye(kt) / Vth + Xt.T @ (ie[:, None] * Xt)
            th, _, C = simulate_states(K, Xt.T @ (ie * yt), rng=r)
            th = restrict(th, C, Mr[j], 1.0)[0]
            Th[j] = np.tile(th, (ne, 1))
        z[:, j] = np.sum(Th[j][:n] * W[j], axis=1)
    # the volatility
    e = y - np.sum(X * B[:, :k0], axis=1) - np.sum(B[:, k0:] * z, axis=1)
    if sv:
        g = ksc_rw_diffuse(np.log(e**2 + 1e-4), g, sig2g, Vg, rng=r)[0]
        sig2g = 1 / r.gamrnd(c.nug + (n - 1) / 2, 1 / (c.Sg + np.sum(np.diff(g)**2) / 2))
    else:
        g = np.log(1 / r.gamrnd(c.nus + n / 2, 1 / (c.Ss + e @ e / 2))) * np.ones(n)
    # the random-walk variances
    if tvb:
        om2 = 1 / r.gamrnd(c.nuom + (n - 1) / 2, 1 / (c.Som + np.sum(np.diff(B, axis=0)**2, axis=0) / 2))
    acc = np.zeros((J, kt))
    if tvtheta:
        for j in range(J):
            xi2[j], acc[j] = _xi2_mh(xi2[j], np.sum(np.diff(Th[j], axis=0)**2, axis=0), A[j],
                                     c.AA[j], c.Lmin, c.nuxi[j], c.Sxi[j], step[j], r)
    st.update(Th=Th, g=g, sig2g=sig2g, om2=om2, xi2=xi2)
    return B, acc


def _xi2_mh(xi2, SS, A, AA, Lmin, nu, S, step, r):
    """one sweep of random-walk Metropolis-Hastings on log xi2, one component at a time; SS
    holds the sums of squared increments of theta, AA = Vtheta*A*A', and step the proposal
    standard deviations"""
    n = A.shape[0]
    a, b = nu + (n - 1) / 2, S + SS / 2
    v = np.log(xi2)
    lc = _logpost(v, a, b, A, AA, Lmin)
    acc = np.zeros(v.size)
    for i in range(v.size):
        vp = v.copy()
        vp[i] = v[i] + step[i] * r.randn()
        lp = _logpost(vp, a, b, A, AA, Lmin)
        if np.log(r.rand()) < lp - lc:
            v, lc, acc[i] = vp, lp, 1
    return np.exp(v), acc


def _logpost(v, a, b, A, AA, Lmin):
    """log full conditional of v = log xi2, up to a constant: the inverse-gamma kernel with its
    Jacobian, minus log N(1; 0, Q)"""
    try:
        C = np.linalg.cholesky(AA + ((A * np.exp(v)) @ A.T) * Lmin)
    except np.linalg.LinAlgError:
        return -np.inf
    u = solve_triangular(C, np.ones(A.shape[0]), lower=True)
    return np.sum(-a * v - b * np.exp(-v)) + np.sum(np.log(np.diag(C))) + .5 * (u @ u)
