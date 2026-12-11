"""The helpers of the MIDAS nowcasting tutorial (tutorials/midas_nowcast) and the nowcasts of
its build.py, against the cases that tools/matlab/cases_midas_nowcast.m exports from MATLAB, on
the data of data/, and the checks of the MATLAB unit test test_midas_nowcast_helpers.m. Dates
in the cases are days since 1 January 1970."""

import importlib.util
import pathlib
import sys

import numpy as np
import pytest

import statespace_toolkit as ssm
from conftest import cases, check, close, fixtures, outputs, run

ROOT = pathlib.Path(__file__).resolve().parents[1]
TUT = ROOT / 'tutorials' / 'midas_nowcast'
sys.path.insert(0, str(TUT))
import midas_nowcast_helpers as mh  # noqa: E402

FX = fixtures('midas_nowcast')
EPOCH = np.datetime64('1970-01-01', 'D')


def day(x):
    """days since 1 January 1970 as dates"""
    return EPOCH + np.round(np.asarray(x, dtype=float)).astype(np.int64) * mh.DAY


def num(d):
    """dates as days since 1 January 1970"""
    return (mh.days(d) - EPOCH).astype(np.int64).astype(float)


def load_build():
    """build.py of the tutorial, under a name of its own"""
    spec = importlib.util.spec_from_file_location('midas_nowcast_build', TUT / 'build.py')
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    return b


ROWS = {j: mh.nowcast_rows(ROOT, j) for j in (1, 2, 3)}


@pytest.mark.parametrize('case', cases(FX, 'nfci_release'), ids=['unit test', 'data'])
def test_nfci_release(case):
    check(lambda x: num(mh.nfci_release(day(x))), case, tol=0)


@pytest.mark.parametrize('case', cases(FX, 'nowcast_rows'), ids=['h = 2/3', 'h = 1/3', 'h = 0'])
def test_nowcast_rows(case):
    j, idx = int(case['in1']), np.atleast_1d(case['in2']).astype(int) - 1
    R = ROWS[j]
    q, m, iplast, hlast, y, y2, X0, W1, W2, A1, A2 = outputs(case)
    for a, b in ((R.q, q), (R.m, m), (num(R.iplast), iplast), (num(R.hlast), hlast)):
        assert np.array_equal(np.squeeze(a), np.squeeze(b))
    for a, b in ((R.y[idx], y), (R.y2[idx], y2), (R.X0[idx], X0), (R.W[0][idx], W1),
                 (R.W[1][idx], W2), (R.A[0][idx], A1), (R.A[1][idx], A2)):
        close(a, b)


def latest(qn, mlast, hcut):
    """latest_origin for the quarter that starts on day qn, on the data with the monthly
    predictor cut at the month mlast and the NFCI and the spread at the dates hcut, NaN if
    none; latest_case of cases_midas_nowcast.m"""
    hcut = day(hcut)
    md, _ = mh.read_series(ROOT / 'data' / 'FRED-MD.csv', 'INDPRO')
    nd, _ = mh.read_series(ROOT / 'data' / 'NFCI_weekly.csv', 'NFCI')
    sd, sx = mh.read_series(ROOT / 'data' / 'T10Y3M_daily.csv', 'T10Y3M')
    sd = sd[~np.isnan(sx)]
    nd, sd = nd[nd <= hcut[0]], sd[sd <= hcut[1]]
    j = mh.latest_origin(day(qn), md[md <= day(mlast)], 1, [{'d': nd, 'r': mh.nfci_release(nd)},
                                                            {'d': sd}])
    return np.nan if j is None else float(j)


@pytest.mark.parametrize('case', cases(FX, 'latest_origin'), ids=lambda c: str(day(c['in1'])))
def test_latest_origin(case):
    check(latest, case, tol=0)


@pytest.mark.parametrize('case', cases(FX, 'ar_nowcast'), ids=lambda c: str(c['seed']))
def test_ar_nowcast(case):
    def ar_mv(y, X, xT, nsim, burnin, rng=None):
        f = mh.ar_nowcast(y, X, xT, int(nsim), int(burnin), rng=rng)
        return f.m, f.v
    check(ar_mv, case)


@pytest.mark.parametrize('case', cases(FX, 'one_run'), ids=lambda c: str(c['seed']))
def test_one_run(case):
    """the nowcast and scores of one run of build.py; the seconds are left out"""
    b = load_build()
    mt = np.median(ROWS[3].m, axis=0)
    pc = {'xi2': np.array([[10, .001 * mt[0]**2], [10, .001 * mt[1]**2]])}

    def one_run(k, j, iq, prior, rng=None):
        r = b.one_run(ROWS[int(j)], int(iq) - 1, b.MODELS[int(k) - 1], 3, 2,
                      None if prior == 1 else pc, rng)
        r[7] = 0
        return r
    out, = run(one_run, case)
    close(out, outputs(case)[0], floor=1e-12)


# ---- the checks of tests/unit/test_midas_nowcast_helpers.m of the MATLAB toolkit ----

def test_nfci_release_days():
    """Wednesday, or Thursday after Memorial Day, a Sunday Independence Day observed on
    Monday, Columbus Day, New Year's Day, Martin Luther King Jr. Day and Christmas Day;
    Thanksgiving falls on a Thursday and moves nothing"""
    fri = mh.days(['2017-06-02', '2017-05-26', '2021-07-02', '2026-10-09', '2019-12-27',
                   '2000-01-14', '2018-12-21', '2018-11-16'])
    rel = mh.days(['2017-06-07', '2017-06-01', '2021-07-08', '2026-10-15', '2020-01-02',
                   '2000-01-20', '2018-12-27', '2018-11-21'])
    assert np.array_equal(mh.nfci_release(fri), rel), 'nfci_release: wrong release days'
    with pytest.raises(ValueError, match='Fridays'):
        mh.nfci_release(mh.days(['2017-06-01']))


def ragged(release=True, scale='mean'):
    """nowcast_design at a ragged edge: the monthly data end in December 2025 and the origin
    is 31 January 2026; the value of a month is its position"""
    rng = np.random.default_rng(1)
    qd = mh.add_months(np.datetime64('2000-01-01'), np.arange(0, 313, 3))
    md = mh.add_months(np.datetime64('1999-01-01'), np.arange(324))
    dd = np.arange(np.datetime64('1999-01-01'), np.datetime64('2026-02-01'), mh.DAY)
    wk = np.arange(np.datetime64('1999-01-01'), np.datetime64('2026-02-01'), 7 * mh.DAY)  # Fridays
    weekly = {'d': wk, 'x': rng.standard_normal(wk.size)}
    if release:
        weekly['r'] = wk + 5 * mh.DAY
    hf = [{'d': dd, 'x': rng.standard_normal(dd.size)}, weekly]
    return mh.nowcast_design(qd, rng.standard_normal(qd.size), {'d': md, 'X': np.arange(md.size)},
                             hf, 1, 1, 2, scale), md


def test_nowcast_design_ragged_edge():
    R, md = ragged()
    assert R.iplast[-1] == np.datetime64('2025-12-01')
    assert np.array_equal(R.X0[-1, 2:5], np.flatnonzero(np.isin(md, mh.days(
        ['2025-10-01', '2025-11-01', '2025-12-01'])))), \
        'nowcast_design: wrong months at the ragged edge'


def test_nowcast_design_release():
    """the weekly values enter from their release: at the origin 31 January 2026, a Saturday,
    the value of Friday 30 January is not out, and that of 23 January is"""
    R, _ = ragged()
    assert R.hlast[-1, 1] == np.datetime64('2026-01-23') and \
        R.hlast[-1, 0] == np.datetime64('2026-01-31'), \
        'nowcast_design: a weekly value is used before its release'
    Rd, _ = ragged(release=False)
    assert Rd.hlast[-1, 1] == np.datetime64('2026-01-30') and np.all(Rd.m[:, 1] - R.m[:, 1] >= 0), \
        'nowcast_design: without release dates the weekly values enter on their dates'


def test_nowcast_design_scale():
    """the scales of ssm.midas_basis"""
    R, _ = ragged()
    Rs, _ = ragged(scale='sum')
    assert np.all(R.A[0][:, 0] == 1) and np.array_equal(Rs.A[0][:, 0], Rs.m[:, 0]), \
        'nowcast_design: wrong scale'


def test_latest_origin_months():
    """March is complete only when every predictor reaches its last seven days"""
    qn = np.datetime64('2025-01-01')
    mdl = mh.add_months(np.datetime64('2020-01-01'), np.arange(71))     # to November 2025

    def dly(last):
        return {'d': np.arange(np.datetime64('2020-01-01'), np.datetime64(last) + mh.DAY, mh.DAY)}

    def wkl(last):
        return {'d': np.arange(np.datetime64('2020-01-03'), np.datetime64(last) + mh.DAY,
                               7 * mh.DAY)}
    assert mh.latest_origin(qn, mdl, 1, [dly('2025-03-03'), wkl('2025-03-07')]) == 2, \
        'latest_origin: an incomplete March passed'
    assert mh.latest_origin(qn, mdl, 1, [dly('2025-03-28'), wkl('2025-03-28')]) == 3, \
        'latest_origin: a complete March failed'
    assert mh.latest_origin(qn, mdl, 1, [dly('2025-03-31'), wkl('2025-03-21')]) == 2, \
        'latest_origin: a weekly series without the last week of March passed'
    assert mh.latest_origin(qn, mdl[mdl < np.datetime64('2024-12-01')], 1,
                            [dly('2025-03-31')]) is None, \
        'latest_origin: a quarter without monthly data passed'


def test_read_series_dates():
    """the three date formats of read_series: M/d/yyyy, yyyy-MM-dd and year + month/12"""
    gd, _ = mh.read_series(ROOT / 'data' / 'USGDP.csv', 'GDPC1')
    nd, _ = mh.read_series(ROOT / 'data' / 'NFCI_weekly.csv', ['NFCI'])
    md, X = mh.read_series(ROOT / 'data' / 'FRED-MD.csv', ['INDPRO', 'UNRATE'])
    assert gd[0] == np.datetime64('1947-01-01') and gd[-1] == np.datetime64('2024-10-01')
    assert nd[0] == np.datetime64('1971-01-08')
    assert md[0] == np.datetime64('1959-03-01') and md[-1] == np.datetime64('2025-11-01')
    assert X.shape == (md.size, 2)
