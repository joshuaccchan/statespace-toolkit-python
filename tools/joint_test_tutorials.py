"""joint_test_tutorials - the joint distribution test of Geweke (2004) for the samplers that the
tutorials define beside ssm.models.

  python tools/joint_test_tutorials.py                    all configurations
  python tools/joint_test_tutorials.py cck ckp --sweeps 100000 --workers 2

The samplers are ar_model, ckp_run and cck_sampler of tutorials/uc_specification/uc_helpers.py
and ar_nowcast of tutorials/midas_nowcast/midas_nowcast_helpers.py. Each runs a whole chain
from starting values of its own. The test reads each function's source and patches it to start
from a given state and to return the state it ends in, so that a call with one draw and no
burn-in is one sweep; each patch must match exactly once. The rest of the source runs as it is.
The test then compares the two simulators of tools/joint_test.py, with T = 20 periods; |z|
above 4 flags an error.

The priors are those the samplers set, with three groups of exceptions. The AR(4)
coefficients of ar_model have prior variance 0.1 in place of 100, which keeps the simulated
series from exploding. In cck_sampler, the start of the trend and of the log-volatilities has
prior variance 1 in place of 5, and the variance of the expectation equation has prior
IG(5, 4) in place of IG(5, 0.04). Under the sampler's own priors the simulated expectations pin
the trend down to about 0.1 against a prior spread of 5 to 10, and the successive-conditional
chain of the trend does not mix in a feasible number of sweeps. Data come from fixed presample
values, and the regressors of ar_nowcast are fixed. The test is slow and is not part of the
test suite. Run it when a sampler is written and again when its draws change.

See:
Geweke, J. (2004). Getting It Right: Joint Distribution Tests of Posterior Simulators,
Journal of the American Statistical Association, 99(467): 799-804.
"""
import argparse
import inspect
import math
import os
import sys
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')        # one thread per worker; the workers run in parallel
import numpy as np

import statespace_toolkit as ssm
from statespace_toolkit._rng import as_rng

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'tutorials', 'uc_specification'),
                os.path.join(ROOT, 'tutorials', 'midas_nowcast')]
import midas_nowcast_helpers  # noqa: E402
import uc_helpers  # noqa: E402

T = 20


def patched(func, reps, cut=None, **consts):
    """func rebuilt from its source after the replacements reps, each asserted to match once;
    cut = (start, end, new) also replaces the text from start up to end, both asserted once.
    consts are added to the globals the rebuilt function sees."""
    src = textwrap.dedent(inspect.getsource(func))
    if cut:
        start, end, new = cut
        assert src.count(start) == 1 and src.count(end) == 1, (func.__name__, start, end)
        i, j = src.index(start), src.index(end)
        assert i < j
        src = src[:i] + new + src[j:]
    for old, new in reps:
        assert src.count(old) == 1, (func.__name__, old)
        src = src.replace(old, new)
    ns = dict(func.__globals__, **consts)
    exec(compile(src, f'<patched {func.__name__}>', 'exec'), ns)
    return ns[func.__name__]


def tn(g, m, v, lo, hi):
    """N(m, v) truncated to (lo, hi), by rejection"""
    while True:
        x = m + math.sqrt(v) * g.standard_normal()
        if lo < x < hi:
            return x


def ig(g, nu, S):
    """IG(nu, S), with density proportional to x^(-nu-1)*exp(-S/x)"""
    return 1 / g.gamma(nu, 1 / S)


def tn_walk(g, x1, s2, lo, hi, n):
    """x_1 = x1, then x_t ~ N(x_{t-1}, s2) truncated to (lo, hi)"""
    x = np.empty(n)
    x[0] = x1
    for t in range(1, n):
        x[t] = tn(g, x[t - 1], s2, lo, hi)
    return x


def summary(pairs):
    """the values and names of the functions: each scalar, then its square"""
    names = [n for n, _ in pairs]
    f = [float(v) for _, v in pairs]
    return np.array(f + [x * x for x in f]), names + [n + '^2' for n in names]


# ---------------------------------------------------------------- ar_model (uc_helpers)
class ARModel:
    """the AR(4) benchmark of the unobserved components tutorial"""
    P, VB = 4, .1
    Y0 = np.array([.3, -.1, .2, 0.])            # y_{-3}, ..., y_0

    def __init__(self, gen):
        self.f = patched(uc_helpers.ar_model, [
            ('def ar_model(y, p, nsim, burnin, rng=None):',
             'def ar_model(y, p, nsim, burnin, rng=None, INIT=None):'),
            ('iV = np.eye(k) / 100', 'iV = np.eye(k) / VB_'),
            ('beta = np.linalg.lstsq(X, Y, rcond=None)[0]\n    sig2 = np.mean((Y - X @ beta)**2)',
             "beta = INIT['beta']\n    sig2 = INIT['sig2']")], VB_=self.VB)
        self.S = gen.get('S', 1.)

    def prior(self, g):
        return dict(beta=math.sqrt(self.VB) * g.standard_normal(self.P + 1),
                    sig2=ig(g, 4, self.S))

    def data(self, st, g):
        y = list(self.Y0)
        for _ in range(T):
            y.append(st['beta'][0] + st['beta'][1:] @ np.array(y[-1:-self.P - 1:-1])
                     + math.sqrt(st['sig2']) * g.standard_normal())
        return np.array(y)

    def sweep(self, st, y, r):
        o = self.f(y, self.P, 1, 0, rng=r, INIT=st)
        st['beta'], st['sig2'] = o.beta[0].copy(), o.sig2[0]

    def funcs(self, st):
        b = st['beta']
        return summary([(f'beta{i}', b[i]) for i in range(b.size)]
                       + [('log sig2', math.log(st['sig2']))])


# ---------------------------------------------------------------- ar_nowcast (midas helpers)
class ARNowcast:
    """the AR(2) benchmark of the MIDAS tutorial, with fixed regressors"""

    def __init__(self, gen):
        self.f = patched(midas_nowcast_helpers.ar_nowcast, [
            ('def ar_nowcast(y, X, xT, nsim, burnin, rng=None):',
             'def ar_nowcast(y, X, xT, nsim, burnin, rng=None, INIT=None):'),
            ('s2 = np.var(y, ddof=1)', 's2 = INIT'),
            ('f.m[loop - burnin - 1], f.v[loop - burnin - 1] = xT @ beta, s2',
             'f.m[loop - burnin - 1], f.v[loop - burnin - 1] = xT @ beta, s2\n'
             '            f.beta = beta.copy()')])
        x = np.random.default_rng(0).standard_normal((T, 2))
        self.X = np.column_stack([np.ones(T), x])
        self.S = gen.get('S', 16.)

    def prior(self, g):
        return dict(beta=math.sqrt(10) * g.standard_normal(3), s2=ig(g, 5, self.S))

    def data(self, st, g):
        return self.X @ st['beta'] + math.sqrt(st['s2']) * g.standard_normal(T)

    def sweep(self, st, y, r):
        o = self.f(y, self.X, self.X[-1], 1, 0, rng=r, INIT=st['s2'])
        st['beta'], st['s2'] = o.beta, o.v[0]

    def funcs(self, st):
        b = st['beta']
        return summary([(f'beta{i}', b[i]) for i in range(3)] + [('log s2', math.log(st['s2']))])


# ---------------------------------------------------------------- ckp_run (uc_helpers)
class CKP:
    """AR-trend-bound, the port of the archived sampler of Chan, Koop and Potter (2013)"""
    Y0 = 1.

    def __init__(self, gen):
        self.f = patched(
            uc_helpers.ckp_run,
            [('def ckp_run(y, nloop, burnin, thin=None, rng=None):',
              'def ckp_run(y, nloop, burnin, thin=None, rng=None, INIT=None):')],
            cut=('    # initialize the Markov chain\n', '    # MCMC starts here\n',
                 "    sigtau, sigrho, sigh = INIT['sigtau'], INIT['sigrho'], INIT['sigh']\n"
                 "    tau, rho, h = INIT['tau'].copy(), INIT['rho'].copy(), INIT['h'].copy()\n"
                 '    sqrtsigtau = math.sqrt(sigtau)\n\n'))
        self.Sh = gen.get('Sh', .45)

    def prior(self, g):
        st = dict(sigtau=ig(g, 10, .18), sigrho=ig(g, 10, .009), sigh=ig(g, 10, self.Sh))
        st['tau'] = tn_walk(g, tn(g, 0, 5, 0, 5), st['sigtau'], 0, 5, T)
        st['rho'] = tn_walk(g, tn(g, 0, 1, 0, 1), st['sigrho'], 0, 1, T)
        st['h'] = math.sqrt(5) * g.standard_normal() + np.concatenate(
            [[0], np.cumsum(math.sqrt(st['sigh']) * g.standard_normal(T - 1))])
        return st

    def data(self, st, g):
        gap, prev = np.empty(T), self.Y0         # the gap before the sample is y0
        for t in range(T):
            prev = st['rho'][t] * prev + math.exp(st['h'][t] / 2) * g.standard_normal()
            gap[t] = prev
        return np.concatenate([[self.Y0], st['tau'] + gap])

    def sweep(self, st, y, r):
        o = self.f(y, 1, 0, thin=1, rng=r, INIT=st)
        st['sigtau'], st['sigrho'], st['sigh'] = o.sig[0]
        st['tau'], st['rho'], st['h'] = o.tau[0].copy(), o.rho[0].copy(), o.h[0].copy()

    def funcs(self, st):
        p = [(n, st[n]) for n in ('sigtau', 'sigrho', 'sigh')]
        for n in ('tau', 'rho', 'h'):
            x = st[n]
            p += [(n + '_1', x[0]), (n + '_T', x[-1]), ('mean ' + n, np.mean(x))]
        return summary(p)


# ---------------------------------------------------------------- cck_sampler (uc_helpers)
class CCK:
    """M1 of Chan, Clark and Koop (2018), the sampler written for the tutorial, with a tighter
    prior on the start of the trend and of the log-volatilities and a looser one on the
    variance of the expectation equation"""
    PI0 = 1.

    def __init__(self, gen):
        self.f = patched(
            uc_helpers.cck_sampler,
            [('def cck_sampler(pi, pi0, z, nsim, burnin, rng=None):',
              'def cck_sampler(pi, pi0, z, nsim, burnin, rng=None, INIT=None):'),
             ('Vpi1, Vb, Vpsi = 5, 1, .25**2', 'Vpi1, Vb, Vpsi = 1, 1, .25**2'),
             ('nuw0 = 5; Sw0 = .01 * (nuw0 - 1)', 'nuw0 = 5; Sw0 = 1. * (nuw0 - 1)'),
             ('    Vlam = 5\n', '    Vlam = 1\n'),
             ('    out.acc = acc / (nsim + burnin)\n    return out',
              '    out.acc = acc / (nsim + burnin)\n'
              '    out.state = dict(sigd2=sigd2.copy(), sigb2=sigb2, sigw2=sigw2, phiv=phiv,\n'
              '                     phin=phin, lv=lv.copy(), ln=ln.copy(), mud=mud.copy(),\n'
              '                     rhod=rhod.copy(), d=d.copy(), b=b.copy(), psi=psi,\n'
              '                     pistar=pistar.copy())\n'
              '    return out')],
            cut=('    # initial values (forecast_M1.m)\n', '    t0 = np.arange(T)\n',
                 "    sigd2 = INIT['sigd2'].copy()\n"
                 "    sigb2, sigw2, phiv, phin = INIT['sigb2'], INIT['sigw2'], INIT['phiv'], "
                 "INIT['phin']\n"
                 "    lv, ln = INIT['lv'].copy(), INIT['ln'].copy()\n"
                 "    mud, rhod = INIT['mud'].copy(), INIT['rhod'].copy()\n"
                 "    d, b, psi = INIT['d'].copy(), INIT['b'].copy(), INIT['psi']\n"))
        self.Sw = gen.get('Sw', 4.)

    def prior(self, g):
        st = dict(psi=tn(g, 0, .25**2, -.99, .99),
                  mud=np.array([0., 1.]) + .1 * g.standard_normal(2),
                  rhod=np.array([tn(g, .95, .1**2, -.98, .98) for _ in range(2)]),
                  sigd2=np.array([ig(g, 5, .04), ig(g, 5, .004)]),
                  sigb2=ig(g, 10, .009), sigw2=ig(g, 5, self.Sw),
                  phiv=ig(g, 10, .45), phin=ig(g, 10, .45))
        st['lv'] = g.standard_normal() + np.concatenate(
            [[0], np.cumsum(math.sqrt(st['phiv']) * g.standard_normal(T - 1))])
        ln = g.standard_normal() + np.concatenate(
            [[0], np.cumsum(math.sqrt(st['phin']) * g.standard_normal(T - 2))])
        st['ln'] = np.concatenate([ln[:1], ln])  # ln_1 is not used; the sampler copies ln_2
        st['pistar'] = g.standard_normal() + np.concatenate(
            [[0], np.cumsum(np.exp(st['ln'][1:] / 2) * g.standard_normal(T - 1))])
        st['b'] = tn_walk(g, tn(g, 0, 1, 0, 1), st['sigb2'], 0, 1, T)
        D = np.empty((T, 2))
        for i in range(2):
            mu, rh, s2 = st['mud'][i], st['rhod'][i], st['sigd2'][i]
            D[0, i] = mu + math.sqrt(s2 / (1 - rh**2)) * g.standard_normal()
            for t in range(1, T):
                D[t, i] = mu + rh * (D[t - 1, i] - mu) + math.sqrt(s2) * g.standard_normal()
        st['d'] = D.ravel()                     # d0_1, d1_1, d0_2, d1_2, ...
        return st

    def data(self, st, g):
        gap, prev = np.empty(T), self.PI0       # pistar_0 = 0, so the first gap uses pi0
        for t in range(T):
            prev = st['b'][t] * prev + math.exp(st['lv'][t] / 2) * g.standard_normal()
            gap[t] = prev
        pi = st['pistar'] + gap
        w = math.sqrt(st['sigw2']) * g.standard_normal(T)
        D = st['d'].reshape(T, 2)
        z = D[:, 0] + D[:, 1] * st['pistar'] + w + st['psi'] * np.concatenate([[0], w[:-1]])
        return pi, z

    def sweep(self, st, y, r):
        st.update(self.f(y[0], self.PI0, y[1], 1, 0, rng=r, INIT=st).state)

    def funcs(self, st):
        p = [('psi', st['psi']), ('sigb2', st['sigb2']), ('sigw2', st['sigw2']),
             ('phiv', st['phiv']), ('phin', st['phin'])]
        for i in range(2):
            p += [(f'mud{i}', st['mud'][i]), (f'rhod{i}', st['rhod'][i]),
                  (f'sigd2{i}', st['sigd2'][i])]
        D = st['d'].reshape(T, 2)
        for n, x in (('pistar', st['pistar']), ('b', st['b']), ('lv', st['lv']),
                     ('ln', st['ln'][1:]), ('d0', D[:, 0]), ('d1', D[:, 1])):
            p += [(n + '_T', x[-1]), ('mean ' + n, np.mean(x))]
        return summary(p)


CONFIGS = {
    'ar_model': (ARModel, {}),
    'ar_nowcast': (ARNowcast, {}),
    'ckp': (CKP, {}),
    'cck': (CCK, {}),
    'ckp_wrong': (CKP, {'Sh': .9}),
    'cck_wrong': (CCK, {'Sw': 8.}),
}


def run(name, M, seed, burn=1000, L=None):
    cls, gen = CONFIGS[name]
    model = cls(gen)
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
    ap.add_argument('--workers', type=int, default=2)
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
            print(f'{name:12s} {flag:4s} max|z| = {abs(z[k]):6.2f} ({fn[k]}), '
                  f'{len(z)} functions, {sec / 60:.1f} min', flush=True)
            big = [f'{fn[i]} {z[i]:.2f}' for i in np.argsort(-np.abs(z)) if abs(z[i]) > 3]
            if big:
                print('    |z| > 3: ' + '; '.join(big), flush=True)


if __name__ == '__main__':
    main()
