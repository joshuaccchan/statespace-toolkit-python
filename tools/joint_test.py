"""joint_test - the joint distribution test of Geweke (2004) for the samplers of ssm.models.

  python tools/joint_test.py                      all configurations
  python tools/joint_test.py ucsv sv_t --sweeps 50000 --workers 4

For each configuration, the test compares the means of functions of the parameters and
states under two simulators of their joint distribution with the data. The
marginal-conditional simulator draws them from the prior and then the data. The
successive-conditional simulator alternates one sweep of the sampler with a draw of the data
given the parameters and states. A correct sampler gives the same means; |z| above 4 flags
an error. The standard error of the mean of M sweeps is ssm.mcse with the lag M/100.

The priors here are tighter than the defaults. Data of T = 20 periods then add less
information to the prior, and the successive-conditional chain mixes within a few hundred
sweeps. The priors also keep the log variances well above log(1e-4) = -9.2, where the offset
of the auxiliary mixture of Kim, Shephard and Chib (1998) starts to matter; the mixture itself
approximates the conditional of the log variances. The configurations whose names end in
_wrong use a prior in the data generator that differs from the sampler's, and must fail.
sv_rw_ma_exact replaces the mixture by an exact step for the log variances, so that its
comparison with sv_rw_ma shows the effect of the mixture. The test is slow and is not part of
the test suite. Run it when a sampler is written and again when its draws change.

See:
Geweke, J. (2004). Getting It Right: Joint Distribution Tests of Posterior Simulators,
Journal of the American Statistical Association, 99(467): 799-804.
Kim, S., Shephard, N. and Chib, S. (1998). Stochastic Volatility: Likelihood Inference and
Comparison with ARCH Models, Review of Economic Studies, 65(3): 361-393.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')        # one thread per worker; the workers run in parallel
import numpy as np
import scipy.sparse as sp
from scipy.signal import lfilter

import statespace_toolkit as ssm
from statespace_toolkit._ma_params import ma_params
from statespace_toolkit._rng import as_rng
from statespace_toolkit.models import _sv, _tvp_midas, _uc

T = 20


def tn(g, m, v, lo, hi):
    """N(m, v) truncated to (lo, hi), by rejection"""
    while True:
        x = m + np.sqrt(v) * g.standard_normal()
        if lo < x < hi:
            return x


def ig(g, nu, S, size=None):
    """IG(nu, S), with density proportional to x^(-nu-1)*exp(-S/x)"""
    return 1 / g.gamma(nu, 1 / S, size)


def ar1(g, mu, phi, s2, n):
    x = np.zeros(n)
    x[0] = mu + np.sqrt(s2 / (1 - phi**2)) * g.standard_normal()
    for t in range(1, n):
        x[t] = mu + phi * (x[t - 1] - mu) + np.sqrt(s2) * g.standard_normal()
    return x


# ---------------------------------------------------------------- ssm.models.uc
def uc_component(k, n, g):
    s = ssm.Struct(x0=0.0, mu=0.0, phi=.9, s2=ig(g, k.nu, k.S))
    if k.type == 'const':
        s.x = np.log(s.s2) * np.ones(n)
    elif k.type == 'rw':
        s.x0 = k.m0 + np.sqrt(k.V0) * g.standard_normal()
        s.x = s.x0 + np.cumsum(np.sqrt(s.s2) * g.standard_normal(n))
    else:
        s.mu = k.m0 + np.sqrt(k.V0) * g.standard_normal()
        s.phi = tn(g, k.phi0, k.Vphi, -.9999, .9999)
        s.x = ar1(g, s.mu, s.phi, s.s2, n)
    return s


class UC:
    def __init__(self, gen, samp):
        self.m, self.mg = _uc._spec(**samp), _uc._spec(**gen)
        self.H = ssm.diffmat(T)

    def prior(self, g):
        m = self.mg
        st = ssm.Struct(gap=uc_component(m.gap, T, g))
        if m.tau1.V1a == 0:
            st.trend = uc_component(m.trend, T, g)
        else:                                   # the log variance of the trend from t = 2
            st.trend = uc_component(m.trend, T - 1, g)
            st.trend.x = np.concatenate([[0.0], st.trend.x])
        st.tau0 = m.tau1.a0 + np.sqrt(m.tau1.b0) * g.standard_normal()
        st.psi = tn(g, 0, 1, -1, 1) if m.ma else 0.0
        v = np.exp(st.trend.x)
        v[0] = m.tau1.V1a + m.tau1.V1b * v[0]
        st.tau = st.tau0 + np.cumsum(np.sqrt(v) * g.standard_normal(T))
        return st

    def data(self, st, g):
        u = np.exp(st.gap.x / 2) * g.standard_normal(T)
        return st.tau + u + st.psi * np.concatenate([[0.0], u[:-1]])

    def sweep(self, st, y, r):
        core = ssm.Struct(gap=st.gap, trend=st.trend)
        st.tau0, st.psi, st.tau, _, _ = _uc._sweep(self.m, core, st.tau0, st.psi, y, self.H, r)
        st.gap, st.trend = core.gap, core.trend

    def funcs(self, st):
        m = self.m
        f = list(_uc._free_vector(m, st, st.psi))
        names = list(m.free)
        trend = st.trend.x if m.tau1.V1a == 0 else st.trend.x[1:]
        f += [x**2 for x in f]
        names += [n + '^2' for n in names]
        f += [np.mean(st.gap.x), np.mean(trend), st.tau[-1]]
        names += ['mean gap x', 'mean trend x', 'tau_T']
        if m.tau1.b0 > 0:
            f.append(st.tau0)
            names.append('tau0')
        return np.array(f), names


# ---------------------------------------------------------------- ssm.models.sv
class SV:
    def __init__(self, gen, samp):
        self.m, self.mg = _sv._spec(**samp), _sv._spec(**gen)
        p = self.m.prior
        self.hyp = ssm.Struct(nuh=p.nuh, Sh=p.Sh)
        if self.m.vol == 'ar1':
            self.hyp.update(phi0=p.phi0, Vphi=p.Vphi, mu0=p.muh0, Vmu=p.Vmuh)
        if self.m.errors != 'iid':
            self.hyp.update(psi0=p.psi0, Vpsi=p.Vpsi)
            if self.m.errors == 'arma':
                self.hyp.update(rho0=p.rho0, Vrho=p.Vrho)

    def prior(self, g):
        m = self.mg
        p = m.prior
        st = ssm.Struct(mu=0.0, rho=0.0, psi=0.0, nu=5.0, muh=1.0, phi=.9, lam=np.ones(T))
        if m.mean:
            st.mu = p.mu0 + np.sqrt(p.Vmu) * g.standard_normal()
        if m.errors == 'arma':
            st.rho = tn(g, p.rho0, p.Vrho, -1, 1)
        if m.errors != 'iid':
            st.psi = tn(g, p.psi0, p.Vpsi, -1, 1)
        st.sig2h = ig(g, p.nuh, p.Sh)
        if m.vol == 'ar1':
            st.muh = p.muh0 + np.sqrt(p.Vmuh) * g.standard_normal()
            st.phi = tn(g, p.phi0, p.Vphi, -1, 1)
            st.h = ar1(g, st.muh, st.phi, st.sig2h, T)
        else:
            e = np.sqrt(st.sig2h) * g.standard_normal(T)
            e[0] = np.sqrt(p.Vh) * g.standard_normal()
            st.h = p.h0 + np.cumsum(e)
        if m.dist == 't':
            st.nu = g.uniform(2, p.nuub)
            st.lam = 1 / g.gamma(st.nu / 2, 2 / st.nu, T)
        return st

    def data(self, st, g):
        u = np.sqrt(st.lam) * np.exp(st.h / 2) * g.standard_normal(T)
        return st.mu + lfilter([1.0, st.psi], [1.0, -st.rho], u)

    def sweep(self, st, y, r):
        _sv._sweep(self.m, st, y, self.hyp, r)

    def funcs(self, st):
        m = self.m
        v = np.array([st.mu, st.rho, st.psi, st.muh, st.phi, np.log(st.sig2h), st.nu])[m.cols]
        names = [n if n != 'sig2_h' else 'log sig2_h' for n in m.names]
        f = list(v) + list(v**2) + [np.mean(st.h), st.h[-1]]
        names += [n + '^2' for n in names] + ['mean h', 'h_T']
        if m.dist == 't':
            f.append(np.mean(np.log(st.lam)))
            names.append('mean log lam')
        return np.array(f), names


class SVExactH(SV):
    """ssm.models.sv with a random-walk log-volatility, normal errors and no mean, whose step
    for h is exact: five passes of single-site random-walk Metropolis-Hastings on each h_t,
    each pass ending with a shift of the whole path, in place of the auxiliary mixture"""

    def __init__(self, gen, samp):
        super().__init__(gen, samp)
        m = self.m
        assert m.vol == 'rw' and m.dist == 'normal' and not m.mean and m.errors != 'arma'

    def sweep(self, st, y, r):
        p = self.m.prior
        w = np.exp(-st.h)
        u = y
        if self.m.errors == 'ma':
            st.psi, u, _ = ma_params(y, w, st.psi, self.hyp, rng=r)
        st.h = self.exact_h(st.h.copy(), u, st.sig2h, r)
        dh = np.diff(st.h)
        st.sig2h = 1 / r.gamrnd(p.nuh + (T - 1) / 2, 1 / (p.Sh + dh @ dh / 2))

    def exact_h(self, h, u, sig2h, r, passes=5, step=.8):
        p = self.m.prior
        for _ in range(passes):
            for t in range(T):
                def lp(x):
                    v = -.5 * x - .5 * u[t]**2 * np.exp(-x)
                    if t == 0:
                        v -= .5 * (x - p.h0)**2 / p.Vh
                    else:
                        v -= .5 * (x - h[t - 1])**2 / sig2h
                    if t < T - 1:
                        v -= .5 * (h[t + 1] - x)**2 / sig2h
                    return v
                prop = h[t] + step * np.sqrt(min(sig2h, 1.0)) * r.randn()
                if np.log(r.rand()) < lp(prop) - lp(h[t]):
                    h[t] = prop

            def lq(x):                         # a shift leaves the increments unchanged
                return np.sum(-.5 * x - .5 * u**2 * np.exp(-x)) - .5 * (x[0] - p.h0)**2 / p.Vh
            hp = h + .3 * r.randn()
            if np.log(r.rand()) < lq(hp) - lq(h):
                h = hp
        return h


# ---------------------------------------------------------------- ssm.models.tvp_midas
def midas_design(J, nowcast, g):
    """X (intercept and a normal regressor) and W, A of ssm.midas_basis on irregular dates"""
    ne = T + 1 if nowcast else T
    X = np.column_stack([np.ones(ne), g.standard_normal(ne)])
    wend = 30.0 * np.arange(1, ne + 1)
    W, A = [], []
    for _ in range(J):
        d = np.sort(np.concatenate([30 * t + 30 * g.uniform(size=g.integers(4, 12))
                                    for t in range(ne)]))
        w, a, _ = ssm.midas_basis(d, g.standard_normal(d.size), wend - 30, wend)
        W.append(w)
        A.append(a)
    return X, W, A


class MIDAS:
    def __init__(self, gen, samp):
        g = np.random.default_rng(2026)
        X, W, A = midas_design(samp['J'], samp['nowcast'], g)
        self.c = self.consts(X, W, A, samp)
        self.cg = self.consts(X, W, A, gen)
        self.step = .3 * np.ones((self.c.J, self.c.kt))

    @staticmethod
    def consts(X, W, A, o):
        """the constants of ssm.models.tvp_midas, as it sets them up"""
        pr = ssm.Struct(Vb=10.0, Vtheta=10.0, omega2=np.array([5, .004]),
                        xi2=np.array([10, .001]), Vg=10.0, sigma2g=np.array([5, .04]),
                        sigma2=np.array([5, 16.0]))
        pr.update(o.get('prior', {}))
        tvb, tvtheta, sv = o['tvb'], o['tvtheta'], o['sv']
        n, J, kt = T, len(W), W[0].shape[1]
        ne = X.shape[0]
        if ne == n + 1:
            X, W = X[:n], [w[:n] for w in W]
        k0 = X.shape[1]
        kb = k0 + J
        xp = np.repeat(np.atleast_2d(pr.xi2), J, axis=0)
        c = ssm.Struct(X=X, W=W, A=A, n=n, ne=ne, J=J, k0=k0, kb=kb, kt=kt, tvb=tvb,
                       tvtheta=tvtheta, sv=sv, Vb=pr.Vb, Vth=pr.Vtheta, nuom=pr.omega2[0],
                       Som=pr.omega2[1], nuxi=xp[:, 0], Sxi=xp[:, 1], nug=pr.sigma2g[0],
                       Sg=pr.sigma2g[1], Vg=pr.Vg, nus=pr.sigma2[0], Ss=pr.sigma2[1],
                       H7=sp.kron(ssm.diffmat(n), sp.eye_array(kb), format='csc'),
                       H5=sp.kron(ssm.diffmat(ne), sp.eye_array(kt), format='csc'))
        if tvtheta:
            c.Mr = [sp.csr_array((a.ravel(), (np.repeat(np.arange(ne), kt), np.arange(ne * kt))),
                                 shape=(ne, ne * kt)) for a in A]
            c.Lmin = np.minimum.outer(np.arange(ne), np.arange(ne)).astype(float)
            c.AA = [pr.Vtheta * (a @ a.T) for a in A]
        else:
            c.Mr = [np.mean(a, axis=0, keepdims=True) for a in A]
        return c

    def prior(self, g):
        c = self.cg
        r = as_rng(g)
        n, ne, kb, kt = c.n, c.ne, c.kb, c.kt
        st = ssm.Struct(om2=.01 * np.ones(kb), sig2g=.1, Th=[], xi2=[])
        if c.tvb:
            st.om2 = ig(g, c.nuom, c.Som, kb)
            e = np.sqrt(st.om2) * g.standard_normal((n, kb))
            e[0] = np.sqrt(c.Vb) * g.standard_normal(kb)
            st.B = np.cumsum(e, axis=0)
        else:
            st.B = np.tile(np.sqrt(c.Vb) * g.standard_normal(kb), (n, 1))
        for j in range(c.J):
            if c.tvtheta:
                xi2 = ig(g, c.nuxi[j], c.Sxi[j], kt)
                iS = sp.diags_array(np.concatenate([np.ones(kt) / c.Vth,
                                                    np.tile(1 / xi2, ne - 1)]))
                th, _, C = ssm.simulate_states((c.H5.T @ iS @ c.H5).tocsc(), np.zeros(ne * kt),
                                               rng=r)
                st.Th.append(ssm.restrict(th, C, c.Mr[j], np.ones(ne))[0].reshape(ne, kt))
            else:
                xi2 = .001 * np.ones(kt)
                th, _, C = ssm.simulate_states(np.eye(kt) / c.Vth, np.zeros(kt), rng=r)
                st.Th.append(np.tile(ssm.restrict(th, C, c.Mr[j], 1.0)[0], (ne, 1)))
            st.xi2.append(xi2)
        if c.sv:
            st.sig2g = ig(g, c.nug, c.Sg)
            e = np.sqrt(st.sig2g) * g.standard_normal(n)
            e[0] = np.sqrt(c.Vg) * g.standard_normal()
            st.g = np.cumsum(e)
        else:
            st.g = np.log(ig(g, c.nus, c.Ss)) * np.ones(n)
        return st

    def data(self, st, g):
        c = self.c
        m = np.sum(c.X * st.B[:, :c.k0], axis=1)
        for j in range(c.J):
            m = m + st.B[:, c.k0 + j] * np.sum(st.Th[j][:c.n] * c.W[j], axis=1)
        return m + np.exp(st.g / 2) * g.standard_normal(c.n)

    def sweep(self, st, y, r):
        st.B, _ = _tvp_midas._sweep(self.c, st, y, self.step, r)

    def funcs(self, st):
        c = self.c
        f, names = [], []
        if c.tvb:
            f += list(np.log(st.om2))
            names += [f'log om2_{i}' for i in range(c.kb)]
        if c.tvtheta:
            for j in range(c.J):
                f += list(np.log(st.xi2[j]))
                names += [f'log xi2_{j}{i}' for i in range(c.kt)]
        f += [np.log(st.sig2g) if c.sv else st.g[0], np.mean(st.g)]
        names += ['log sig2g' if c.sv else 'g', 'mean g']
        f += list(st.B[0]) + list(st.B[-1])
        names += [f'b_1,{i}' for i in range(c.kb)] + [f'b_T,{i}' for i in range(c.kb)]
        for j in range(c.J):
            f += list(st.Th[j][0]) + list(st.Th[j][-1])
            names += [f'th{j}_1,{i}' for i in range(c.kt)] + [f'th{j}_e,{i}' for i in range(c.kt)]
        return np.array(f), names


# ---------------------------------------------------------------- configurations
def uc_opts(gap, trend, ma=False, prior=None):
    return dict(gap=gap, trend=trend, ma=ma, pr=prior or {})


def sv_opts(vol, errors, dist, mean=True, prior=None):
    return dict(vol=vol, errors=errors, dist=dist, has_mean=mean, pr=prior or {})


def midas_opts(tvb, tvtheta, sv, J=2, nowcast=True, prior=None):
    return dict(tvb=tvb, tvtheta=tvtheta, sv=sv, J=J, nowcast=nowcast, prior=prior or {})


AR1 = {'phi0': .5, 'Vphi': .1, 'V0': 1}
RW1 = {'V0': 1}
TAU = {'b0': 1}
SVP = {'muh0': 1, 'Vmuh': 1, 'phi0': .8, 'Vphi': .01}
RWP = {'h0': 1, 'Vh': 1}
MIDASP = {'Vb': 1.0, 'Vtheta': 1.0, 'omega2': np.array([5, .2]), 'xi2': np.array([10, .1]),
          'Vg': 1.0}
CONFIGS = {
    'uc': (UC, uc_opts('const', 'const')),
    'ucsv': (UC, uc_opts('rw', 'rw', prior={'gap': RW1, 'trend': RW1, 'tau1': TAU})),
    'uc_ma': (UC, uc_opts('rw', 'const', ma=True, prior={'gap': RW1})),
    'uc_ar1': (UC, uc_opts('ar1', 'ar1', prior={'gap': AR1, 'trend': AR1})),
    'uc_ar1_rw_ma': (UC, uc_opts('ar1', 'rw', ma=True,
                                 prior={'gap': AR1, 'trend': RW1, 'tau1': TAU})),
    'uc_V1b': (UC, uc_opts('rw', 'rw', prior={'gap': RW1, 'trend': RW1,
                                              'tau1': {**TAU, 'V1b': 4}})),
    'ucsv_wrong': (UC, uc_opts('rw', 'rw', prior={'gap': {**RW1, 'S': .5}, 'trend': RW1,
                                                  'tau1': TAU}),
                   uc_opts('rw', 'rw', prior={'gap': RW1, 'trend': RW1, 'tau1': TAU})),
    'sv': (SV, sv_opts('ar1', 'iid', 'normal', prior=SVP)),
    'sv_t': (SV, sv_opts('ar1', 'iid', 't', prior=SVP)),
    'sv_ma': (SV, sv_opts('ar1', 'ma', 'normal', prior=SVP)),
    'sv_arma_t': (SV, sv_opts('ar1', 'arma', 't', prior=SVP)),
    'sv_rw_ma_t': (SV, sv_opts('rw', 'ma', 't', mean=False, prior=RWP)),
    'sv_rw': (SV, sv_opts('rw', 'iid', 'normal', mean=False, prior=RWP)),
    'sv_rw_t': (SV, sv_opts('rw', 'iid', 't', mean=False, prior=RWP)),
    'sv_rw_ma': (SV, sv_opts('rw', 'ma', 'normal', mean=False, prior=RWP)),
    'sv_rw_ma_exact': (SVExactH, sv_opts('rw', 'ma', 'normal', mean=False, prior=RWP)),
    'sv_wrong': (SV, sv_opts('ar1', 'iid', 'normal', prior={**SVP, 'Sh': .2}),
                 sv_opts('ar1', 'iid', 'normal', prior=SVP)),
    'midas': (MIDAS, midas_opts(True, True, True, prior=MIDASP)),
    'midas_ctheta': (MIDAS, midas_opts(True, False, True, prior=MIDASP)),
    'midas_cb_csv': (MIDAS, midas_opts(False, True, False, J=1, nowcast=False, prior=MIDASP)),
    'midas_const': (MIDAS, midas_opts(False, False, False, J=1, prior=MIDASP)),
    'midas_wrong': (MIDAS, midas_opts(True, True, True,
                                      prior={**MIDASP, 'xi2': np.array([10, .12])}),
                    midas_opts(True, True, True, prior=MIDASP)),
}


def run(name, M, seed, burn=1000, L=None):
    cls, gen, *samp = CONFIGS[name]
    model = cls(gen, samp[0] if samp else gen)
    g = np.random.default_rng(seed)
    r = as_rng(np.random.default_rng(seed + 1))
    t0 = time.time()
    A = np.array([model.funcs(model.prior(g))[0] for _ in range(M)])
    st = model.prior(g)
    y = model.data(st, g)
    B = np.zeros_like(A)
    for i in range(M + burn):
        model.sweep(st, y, r)
        y = model.data(st, g)
        if i >= burn:
            B[i - burn] = model.funcs(st)[0]
    names = model.funcs(st)[1]
    L = L or max(100, M // 100)
    z = (A.mean(0) - B.mean(0)) / np.sqrt(A.var(0, ddof=1) / M + ssm.mcse(B, L)**2)
    return name, z, names, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*')
    ap.add_argument('--sweeps', type=int, default=100000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--workers', type=int, default=4)
    o = ap.parse_args()
    names = o.names or list(CONFIGS)
    for nm in names:
        if nm not in CONFIGS:
            sys.exit(f'unknown configuration {nm}; choose from {", ".join(CONFIGS)}')
    with ProcessPoolExecutor(o.workers) as ex:
        futs = [ex.submit(run, nm, o.sweeps, o.seed) for nm in names]
        for fu in futs:
            name, z, fn, sec = fu.result()
            k = int(np.argmax(np.abs(z)))
            flag = 'FAIL' if np.max(np.abs(z)) > 4 else 'ok'
            print(f'{name:14s} {flag:4s} max|z| = {abs(z[k]):6.2f} ({fn[k]}), '
                  f'{len(z)} functions, {sec / 60:.1f} min', flush=True)
            big = [f'{fn[i]} {z[i]:.2f}' for i in np.argsort(-np.abs(z)) if abs(z[i]) > 3]
            if big:
                print('    |z| > 3: ' + '; '.join(big), flush=True)


if __name__ == '__main__':
    main()
