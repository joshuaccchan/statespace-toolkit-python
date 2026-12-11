"""The helpers of tutorials/uc_specification: uc_options, ar_model, ma1_psi, ckp_run,
cck_sampler, ckp_forecast, cck_forecast and fc_origin, and the sim_uc, sim_ckp, sim_cck and sim_ar
of build.py, compared with MATLAB, every drawing function draw for draw on the replay stream; and
the parallel forecasts of the build against the forecasts made one at a time."""

import importlib.util
import multiprocessing
import pathlib

import numpy as np
import pytest

import statespace_toolkit as ssm
from conftest import cases, close, fixtures, outputs, run

TDIR = pathlib.Path(__file__).resolve().parents[1] / 'tutorials' / 'uc_specification'
_spec = importlib.util.spec_from_file_location('uc_specification_build', TDIR / 'build.py')
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)                 # puts the tutorial folder on the path
import uc_helpers as H  # noqa: E402

FX = fixtures('uc_specification')
FC0 = cases(FX, 'fc_origin')[0]
Y, Z = FC0['in1'], FC0['in2']               # quarterly CPI inflation and the SPF expectation


def same(py, ml, tol=1e-10):
    """compare a result with MATLAB's, field by field when it is a struct; a matrix with no rows
    matches an empty MATLAB result"""
    if isinstance(ml, dict):
        for f in ml:
            same(py[f], ml[f], tol)
    elif np.size(ml) == 0:
        assert np.size(py) == 0
    else:
        close(py, ml, tol)


def check_all(fn, case, adapt=None, tol=1e-10):
    out = run(fn, case, adapt)
    expected = outputs(case)
    assert len(out) == len(expected)
    for o, e in zip(out, expected):
        same(o, e, tol)


def ints(*pos):
    """adapt: the inputs at the positions pos as integers"""
    def adapt(args, kwargs):
        for i in pos:
            args[i] = int(args[i])
        return args, kwargs
    return adapt


def test_uc_options():
    for case in cases(FX, 'uc_options'):
        o = H.uc_options(case['in1'])
        assert ','.join(f'{k},{str(v).lower()}' for k, v in o.items()) == case['out1']


def test_uc_options_unknown():
    with pytest.raises(ValueError, match='uc_options: no model CCK'):
        H.uc_options('CCK')


@pytest.mark.parametrize('case', cases(FX, 'ar_model'), ids=lambda c: f"p{c['in2']:.0f}")
def test_ar_model(case):
    check_all(H.ar_model, case, ints(1, 2, 3))


@pytest.mark.parametrize('case', cases(FX, 'ma1_psi'), ids=lambda c: str(c['seed']))
def test_ma1_psi(case):
    check_all(H.ma1_psi, case)


@pytest.mark.parametrize('case', cases(FX, 'ckp_run'), ids=lambda c: f"thin{c['in4']:g}")
def test_ckp_run(case):
    def adapt(args, kwargs):
        y, nloop, burnin, thin, _ = args
        return [y, int(nloop), int(burnin), None if np.isinf(thin) else int(thin)], kwargs
    check_all(H.ckp_run, case, adapt)


@pytest.mark.parametrize('case', cases(FX, 'cck_sampler'), ids=lambda c: str(c['seed']))
def test_cck_sampler(case):
    check_all(H.cck_sampler, case, ints(3, 4))


@pytest.mark.parametrize('case', cases(FX, 'ckp_forecast'))
def test_ckp_forecast(case):
    check_all(H.ckp_forecast, case)


@pytest.mark.parametrize('case', cases(FX, 'cck_forecast'))
def test_cck_forecast(case):
    check_all(H.cck_forecast, case)


def fc_adapt(args, kwargs):
    y, z, t, name, fc, _ = args
    return [y, z, int(t), name, {k: int(v) for k, v in fc.items()}], kwargs


@pytest.mark.parametrize('case', cases(FX, 'fc_origin'), ids=lambda c: f"{c['in4']}-{c['in3']:.0f}")
def test_fc_origin(case):
    check_all(H.fc_origin, case, fc_adapt)


@pytest.mark.parametrize('case', cases(FX, 'sim_uc'), ids=lambda c: str(c['seed']))
def test_sim_uc(case):
    check_all(B.sim_uc, case)


@pytest.mark.parametrize('name', ['sim_ckp', 'sim_cck', 'sim_ar'])
def test_sim(name):
    for case in cases(FX, name):
        check_all(getattr(B, name), case)


FC = dict(nsim=30, burnin=10)


def test_fc_origin_rng_forms():
    """an integer seed, a Generator and a Stream of the same seed give the same forecast"""
    r = [H.fc_origin(Y, Z, 280, 'UC-MA', FC, rng) for rng in
         (5, np.random.default_rng(5), ssm.Stream(np.random.default_rng(5)))]
    assert np.array_equal(r[0], r[1]) and np.array_equal(r[0], r[2])


def test_parallel_equals_serial():
    """forecasts made by worker processes equal those made one after another"""
    tasks = [(Y, Z, t, name, FC, 100 + t) for t in (250, 307) for name in ('UC', 'CCK', 'ARbound')]
    serial = [H.fc_origin(*a) for a in tasks]
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        parallel = pool.starmap(H.fc_origin, tasks)
    for a, b in zip(serial, parallel):
        assert np.array_equal(a, b, equal_nan=True)
