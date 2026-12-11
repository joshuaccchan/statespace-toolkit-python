"""The helpers of tutorials/sv_volatility: ewma, sv_options, fc_origin and the sim_next of
build.py compared with MATLAB, fc_origin and sim_next draw for draw on the replay stream; and
the recomputed densities of Figure 2 and the parallel forecasts of the build against the
forecasts made one at a time."""

import importlib.util
import multiprocessing
import pathlib

import numpy as np
import pytest

import statespace_toolkit as ssm
from conftest import cases, check, close, fixtures

TDIR = pathlib.Path(__file__).resolve().parents[1] / 'tutorials' / 'sv_volatility'
_spec = importlib.util.spec_from_file_location('sv_volatility_build', TDIR / 'build.py')
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)                 # puts the tutorial folder on the path
import sv_helpers as H  # noqa: E402

FX = fixtures('sv_volatility')
Y = cases(FX, 'ewma')[0]['in1']             # the last 300 returns of the dollar-euro rate


def ids(c):
    return f"{c['in4']}-{c['in2']:.0f}-{c['in3']:g}" if 'in4' in c else str(c.get('seed', ''))


@pytest.mark.parametrize('case', cases(FX, 'ewma'), ids=lambda c: str(c['in1'].size))
def test_ewma(case):
    check(H.ewma, case)


def test_ewma_recursion():
    s2 = np.mean(Y**2)
    for x in Y:
        s2 = .94 * s2 + .06 * x**2
    assert abs(H.ewma(Y, .94) / s2 - 1) < 1e-12


@pytest.mark.parametrize('case', cases(FX, 'sv_options'), ids=lambda c: c['in1'])
def test_sv_options(case):
    expected = case['out1'] if isinstance(case['out1'], str) else ''
    assert ','.join(f'{k},{v}' for k, v in H.sv_options(case['in1']).items()) == expected


def test_sv_options_unknown():
    with pytest.raises(ValueError, match="unknown model 'GARCH'"):
        H.sv_options('GARCH')


@pytest.mark.parametrize('case', cases(FX, 'fc_origin'), ids=ids)
def test_fc_origin(case):
    def adapt(args, kwargs):
        args[1] = int(args[1])
        return (args[:5] if 'seed' in case else args), kwargs
    check(H.fc_origin, case, adapt)


@pytest.mark.parametrize('case', cases(FX, 'sim_next'), ids=lambda c: str(c['seed']))
def test_sim_next(case):
    check(B.sim_next, case)


FC = dict(nsim=30, burnin=10)


def test_fc_origin_rng_forms():
    """an integer seed, a Generator and a Stream of the same seed give the same forecast"""
    r = [H.fc_origin(Y, 280, np.inf, 'SV-t', FC, rng) for rng in
         (5, np.random.default_rng(5), ssm.Stream(np.random.default_rng(5)))]
    assert np.array_equal(r[0], r[1]) and np.array_equal(r[0], r[2])


def test_day_density():
    """the densities of Figure 2 at the outcome are those of the forecasts, with their seeds"""
    t, seed, ix = 290, 7, [0, 1, 2]
    x = np.linspace(-1, 1, 5)
    lg = B.day_density(Y, t, np.inf, ['EWMA', 'SV', 'SV-t'], ix, FC, seed, x)['lg']
    r = B.run_origin(t, Y, np.inf, ['EWMA', 'SV', 'SV-t'], FC, seed)
    close(lg[-1], r[2], tol=1e-12)
    assert lg.shape == (6, 3)


def test_parallel_equals_serial():
    """forecasts made by worker processes equal those made one after another"""
    tasks = [(Y, t, np.inf, name, FC, 100 + t) for t in (270, 299) for name in ('SV', 'SV-MA')]
    serial = [H.fc_origin(*a) for a in tasks]
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        parallel = pool.starmap(H.fc_origin, tasks)
    for a, b in zip(serial, parallel):
        assert np.array_equal(a, b, equal_nan=True)

