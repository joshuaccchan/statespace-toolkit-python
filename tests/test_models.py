"""Complete samplers: short chains of ssm.models.uc, sv and tvp_midas and their forecasts,
compared with MATLAB draw for draw on the replay stream."""

import numpy as np
import pytest

import statespace_toolkit as ssm
from conftest import cases, check, close, fixtures, outputs, run

FX = fixtures('models')


def as_list(x):
    """a MATLAB cell array as a list: loadmat returns a cell of strings as an object array and
    a 1 x 1 cell as its content"""
    if isinstance(x, (list, tuple)) or (isinstance(x, np.ndarray) and x.dtype == object):
        return list(x)
    return [x]


def compare(py, ml, fields, floor=1e-14):
    for f in fields:
        close(py[f], ml[f], floor=floor)


# ssm.models.tvp_midas: the weights near zero come out of ssm.restrict as differences of nearly
# equal numbers, so their rounding is about 1e-13 of the largest weight
MIDAS = 1e-12


@pytest.mark.parametrize('case', cases(FX, 'uc'), ids=lambda c: str(c['seed']))
def test_uc(case):
    res, = run(ssm.models.uc, case)
    ml, = outputs(case)
    compare(res, ml, ('tau_mean', 'sdh_mean', 'sdg_mean', 'params', 'last'))
    assert res.param_names == as_list(ml['param_names'])
    compare(res.acc, ml['acc'], ('psi', 'gap_phi', 'trend_phi'))
    for c in ('gap', 'trend'):
        assert res.spec[c].type == ml['spec'][c]['type']
        compare(res.spec[c], ml['spec'][c], [f for f in ml['spec'][c] if f != 'type'])
    compare(res.spec.tau1, ml['spec']['tau1'], ('a0', 'b0', 'V1a', 'V1b'))
    assert res.spec.ma == ml['spec']['ma']
    assert ('forecast' in res) == ('forecast' in ml)
    if 'forecast' in ml:
        f = [k for k in ('m', 'v', 'mavg', 'vavg', 'mean', 'avg_mean', 'q', 'avg_q', 'probs')
             if k in ml['forecast']]
        assert sorted(f) == sorted(res.forecast)
        compare(res.forecast, ml['forecast'], f)
    assert ('draws' in res) == ('draws' in ml)
    if 'draws' in ml:
        compare(res.draws, ml['draws'], ('tau', 'sdh', 'sdg'))


@pytest.mark.parametrize('case', cases(FX, 'uc_forecast'), ids=lambda c: str(c['seed']))
def test_uc_forecast(case):
    def adapt(args, kwargs):
        args[1] = int(args[1])
        return args, kwargs
    f, = run(ssm.models.uc_forecast, case, adapt)
    compare(f, outputs(case)[0], ('m', 'v', 'mavg', 'vavg'))


@pytest.mark.parametrize('case', cases(FX, 'sv'), ids=lambda c: str(c['seed']))
def test_sv(case):
    res, = run(ssm.models.sv, case)
    ml, = outputs(case)
    compare(res, ml, ('params', 'last', 'sdh_mean'))
    assert res.param_names == as_list(ml['param_names'])
    assert sorted(res.acc) == sorted(ml['acc'])
    compare(res.acc, ml['acc'], list(ml['acc']))
    assert ('lam_mean' in res) == ('lam_mean' in ml)
    if 'lam_mean' in ml:
        close(res.lam_mean, ml['lam_mean'])
    assert ('draws' in res) == ('draws' in ml)
    if 'draws' in ml:
        close(res.draws.h, ml['draws']['h'])
    for f in ('vol', 'errors', 'dist'):
        assert res.spec[f] == ml['spec'][f]
    assert res.spec.mean == bool(ml['spec']['mean'])
    assert sorted(res.spec.prior) == sorted(ml['spec']['prior'])
    compare(res.spec.prior, ml['spec']['prior'], list(ml['spec']['prior']))


def sv_forecast_grid(res, x, rng=None):
    """ssm.models.sv_forecast, with its log density and distribution function evaluated at x,
    as the MATLAB wrapper of export_fixtures.m returns it"""
    f = ssm.models.sv_forecast(res, rng=rng)
    return f.m, f.h, f.nu, f.v, f.logpdf(x), f.cdf(x)


@pytest.mark.parametrize('case', cases(FX, 'sv_forecast'), ids=lambda c: str(c['seed']))
def test_sv_forecast(case):
    check(sv_forecast_grid, case)


@pytest.mark.parametrize('case', cases(FX, 'tvp_midas'), ids=lambda c: str(c['seed']))
def test_tvp_midas(case):
    def adapt(args, kwargs):
        args[2], args[3] = as_list(args[2]), as_list(args[3])
        if 'prior' in kwargs:
            kwargs['prior'] = dict(kwargs['prior'])
        return args, kwargs
    res, = run(ssm.models.tvp_midas, case, adapt)
    ml, = outputs(case)
    compare(res, ml, ('b_mean', 'g_mean', 'xi2_mean', 'acc'), MIDAS)
    th = as_list(ml['theta_mean'])
    assert len(res.theta_mean) == len(th)
    for a, b in zip(res.theta_mean, th):
        close(a, b, floor=MIDAS)
    assert res.max_resid < 1e-10 and ml['max_resid'] < 1e-10
    assert ('nowcast' in res) == ('nowcast' in ml)
    if 'nowcast' in ml:
        compare(res.nowcast, ml['nowcast'], ('m', 'v', 'mean', 'q', 'probs'), MIDAS)
        for a, b in zip(res.nowcast.theta, as_list(ml['nowcast']['theta'])):
            close(a, b, floor=MIDAS)
    assert ('draws' in res) == ('draws' in ml)
    if 'draws' in ml:
        close(res.draws.b, ml['draws']['b'], floor=MIDAS)
        for a, b in zip(res.draws.theta, as_list(ml['draws']['theta'])):
            close(a, b, floor=MIDAS)


def test_uc_trend_ar1_runs():
    """A trend with an AR(1) log variance has a variance of its own for tau_1, so its log
    variance is drawn from the innovations from t = 2 on."""
    y = np.cumsum(np.random.default_rng(1).standard_normal(60)) * .3
    for prior in (None, {'tau1': {'V1a': 2, 'V1b': 0}}):
        trend = 'ar1' if prior is None else 'rw'
        res = ssm.models.uc(y, gap='ar1', trend=trend, prior=prior, nsim=50, burnin=10, rng=2)
        assert res.sdg_mean.shape == (60,) and np.all(np.isfinite(res.sdg_mean))
        assert np.all(np.isfinite(res.forecast.q))


@pytest.mark.parametrize('fn, kwargs, msg', [
    (ssm.models.uc, {'gap': 'garch'}, "gap and trend must each be"),
    (ssm.models.uc, {'prior': {'trend2': {}}}, "unknown prior field 'trend2'"),
    (ssm.models.uc, {'prior': {'gap': {'phi0': .5}}}, "prior.gap has no field 'phi0'"),
    (ssm.models.uc, {'prior': {'tau1': {'V1a': 2}}}, 'exactly one of V1a and V1b positive'),
    (ssm.models.uc, {'nsim': 0}, 'nsim must be a positive integer'),
    (ssm.models.sv, {'vol': 'ar2'}, "vol must be 'ar1' or 'rw'"),
    (ssm.models.sv, {'errors': 'ar'}, "errors must be 'iid', 'ma' or 'arma'"),
    (ssm.models.sv, {'dist': 'skew'}, "dist must be 'normal' or 't'"),
    (ssm.models.sv, {'prior': {'nuub': 50}}, "prior has no field 'nuub'"),
])
def test_bad_options(fn, kwargs, msg):
    y = np.random.default_rng(3).standard_normal(30)
    with pytest.raises(ValueError, match=msg):
        fn(y, **kwargs)


def test_bad_data():
    with pytest.raises(ValueError, match='at least five finite values'):
        ssm.models.uc([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    with pytest.raises(ValueError, match='at least five finite values'):
        ssm.models.sv([1.0, 2.0, 3.0])
    y = np.random.default_rng(4).standard_normal(20)
    X = np.ones((20, 1))
    W, A = [np.ones((20, 5))], [np.ones((20, 5))]
    with pytest.raises(ValueError, match='W and A must be lists'):
        ssm.models.tvp_midas(y, X, W[0], A[0])
    with pytest.raises(ValueError, match='X has 19 rows'):
        ssm.models.tvp_midas(y, X[:19], W, A)
    with pytest.raises(ValueError, match='first column of A'):
        ssm.models.tvp_midas(y, X, W, [-np.ones((20, 5))])
    with pytest.raises(ValueError, match='y is constant'):
        ssm.models.tvp_midas(np.ones(20), X, W, A)
    with pytest.raises(ValueError, match="unknown prior field 'xi3'"):
        ssm.models.tvp_midas(y, X, W, A, prior={'xi3': 1})
