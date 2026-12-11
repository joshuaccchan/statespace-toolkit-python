"""midas_nowcast_helpers - the helpers of build.py and your_data.py: the real-time information
sets of each origin (nowcast_rows, nowcast_design, nfci_release, latest_origin), the AR(2)
benchmark (ar_nowcast) and the reading of a csv file (read_series). Dates are numpy datetime64
values in days."""

import csv
import os

import numpy as np

import statespace_toolkit as ssm

DAY = np.timedelta64(1, 'D')
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']


def days(d):
    """dates as numpy datetime64 values in days"""
    return np.asarray(d, dtype='datetime64[D]')


def add_months(d, k):
    """the first days of the months k months after those of the dates d"""
    return (days(d).astype('datetime64[M]')
            + np.asarray(k, dtype=np.int64).astype('timedelta64[M]')).astype('datetime64[D]')


def weekday(d):
    """the day of the week, as MATLAB's weekday: 1 for Sunday to 7 for Saturday"""
    return (days(d).astype(np.int64) + 4) % 7 + 1


def year(d):
    return days(d).astype('datetime64[Y]').astype(np.int64) + 1970


def month(d):
    return days(d).astype('datetime64[M]').astype(np.int64) % 12 + 1


def mmm_yyyy(d):
    """a date as MATLAB writes it with the format 'MMM yyyy'"""
    return f'{MONTHS[int(month(d)) - 1]} {int(year(d))}'


def d_mmm(d, yyyy=False):
    """a date as MATLAB writes it with the format 'd MMM', or 'd MMM yyyy'"""
    s = f'{int(str(days(d))[8:10])} {MONTHS[int(month(d)) - 1]}'
    return f'{s} {int(year(d))}' if yyyy else s


def read_series(file, cols):
    """the date column (the first) and the named columns of a csv file; a numeric date column
    is read as year + month/12, and text dates as yyyy-MM-dd or M/d/yyyy. cols is one name,
    which gives a vector, or a list of names, which gives one column per name."""
    with open(file, newline='', encoding='utf-8-sig') as fh:
        rows = [r for r in csv.reader(fh) if r]
    head, rows = [h.strip() for h in rows[0]], rows[1:]
    dc = [r[0].strip() for r in rows]
    try:
        num = np.array([float(s) for s in dc])
    except ValueError:
        num = None
    if num is not None:
        yr = np.floor(num)
        mo = np.floor(12 * (num - yr) + .5)              # round, as MATLAB
        dt = (np.datetime64('1970-01', 'M') + ((yr - 1970) * 12 + mo - 1).astype(np.int64)
              .astype('timedelta64[M]')).astype('datetime64[D]')
    elif all('/' in s for s in dc):
        mdy = [s.split('/') for s in dc]
        dt = np.array([f'{int(c):04d}-{int(a):02d}-{int(b):02d}' for a, b, c in mdy],
                      dtype='datetime64[D]')
    else:
        dt = np.array(dc, dtype='datetime64[D]')

    def value(s):
        try:
            return float(s)
        except ValueError:
            return np.nan
    names = [cols] if isinstance(cols, str) else list(cols)
    v = np.array([[value(r[head.index(c)]) for c in names] for r in rows]).reshape(len(rows), -1)
    return dt, (v[:, 0] if isinstance(cols, str) else v)


def nfci_release(d):
    """nfci_release - the release dates of the weekly values of the NFCI dated d, the Fridays
    that end their weeks. The Federal Reserve Bank of Chicago releases each value on the
    Wednesday after its Friday, or on the Thursday when a federal holiday falls on the Monday,
    Tuesday or Wednesday of that week. A holiday on a Sunday counts on the Monday after."""
    d = days(d)
    if not np.all(weekday(d) == 6):
        raise ValueError('nfci_release: the dates must be Fridays')
    r = d + 5 * DAY
    hol = _federal_holidays(np.unique(year(np.concatenate([d.ravel(), r.ravel()]))))
    late = np.isin(d + 3 * DAY, hol) | np.isin(d + 4 * DAY, hol) | np.isin(d + 5 * DAY, hol)
    return r + late.astype(np.int64) * DAY


def _federal_holidays(yrs):
    """the federal holidays of the years yrs that can fall on a Monday, Tuesday or Wednesday, a
    Sunday one moved to the Monday after: New Year's Day, Martin Luther King Jr. Day (from
    1986), Washington's Birthday, Memorial Day, Juneteenth (from 2021), Independence Day,
    Labor Day, Columbus Day, Veterans Day and Christmas Day"""
    h = []
    for y in yrs:
        fixed = [f'{y:04d}-01-01', f'{y:04d}-07-04', f'{y:04d}-11-11', f'{y:04d}-12-25']
        if y >= 2021:
            fixed.append(f'{y:04d}-06-19')
        fixed = np.array(fixed, dtype='datetime64[D]')
        fixed = fixed + (weekday(fixed) == 1).astype(np.int64) * DAY
        mondays = [_nthmonday(y, 2, 3), _lastmonday(y, 5), _nthmonday(y, 9, 1),
                   _nthmonday(y, 10, 2)]
        if y >= 1986:
            mondays.append(_nthmonday(y, 1, 3))
        h.extend(fixed)
        h.extend(mondays)
    return np.array(h, dtype='datetime64[D]')


def _nthmonday(y, m, n):
    """the nth Monday of month m of year y"""
    first = np.datetime64(f'{y:04d}-{m:02d}-01', 'D')
    return first + int((2 - weekday(first)) % 7 + 7 * (n - 1)) * DAY


def _lastmonday(y, m):
    """the last Monday of month m of year y"""
    last = add_months(np.datetime64(f'{y:04d}-{m:02d}-01', 'D'), 1) - DAY
    return last - int((weekday(last) - 2) % 7) * DAY


def latest_origin(qn, md, mlag, hf):
    """latest_origin - the latest month j (1, 2 or 3) of the quarter that starts on qn at whose
    end every predictor is complete, or None if there is none. The monthly predictors must
    hold the month mlag months before the origin's month. Each weekly or daily predictor must
    have a value released in the last seven days of the month, which always hold a weekly
    release and a business day.
      md : the first days of the months of the monthly predictors
      hf : list of the J weekly and daily predictors, each a dict with the key d (dates), and
           r (release dates) when its values are released after their dates"""
    md = days(md)
    for m in (3, 2, 1):
        oend = add_months(qn, m) - DAY
        if np.any(md == add_months(oend, -mlag)) and \
                all(np.max(_released(h)) > oend - 7 * DAY for h in hf):
            return m
    return None


def _released(h):
    """the release dates of the values of a weekly or daily predictor"""
    return days(h['r'] if 'r' in h else h['d'])


def nowcast_design(qd, y, mon, hf, j, mlag, first, scale='mean'):
    """nowcast_design - the regressors of every quarter for nowcasts made at the end of month j
    (1, 2 or 3) of the quarter, with the information set of Table 2 of Chan, Poon and Zhu
    (2026) applied to every quarter alike. Quarter t has the target y_t and the regressors
    [1, y_{t-1}, the three latest months of each monthly predictor available at the origin],
    and, for each high-frequency predictor, W[k][t] and A[k][t] from ssm.midas_basis
    over the three months ending at the origin, with the observations released by then.
      qd, y    : Q-vectors of the first days of the quarters and the target (y[:2] only as
                 lags)
      mon      : monthly predictors, a dict with the keys d (first days of the months,
                 increasing) and X (months x km); only the three months each origin uses need
                 a row
      hf       : list of the J high-frequency predictors, each a dict with the keys d (dates)
                 and x, and r (release dates) when its values are released after their dates
      mlag     : the months by which the monthly predictors are released late
      first    : the position in qd of the first quarter to return; it needs y[first-2]
      scale    : that of ssm.midas_basis, 'mean' by default
      R.q, R.y, R.y2 : T-vectors of the quarter labels (year + (quarter-1)/4), y_t and y_{t-2}
      R.X0     : T x (2 + 3*km);  R.W, R.A : lists of J arrays, T x 5;  R.m : T x J counts
      R.iplast : T-vector, the month of the latest monthly value used
      R.hlast  : T x J dates of the latest high-frequency values used"""
    if not (np.ndim(mlag) == 0 and mlag >= 0 and mlag == int(mlag)):
        raise ValueError('nowcast_design: mlag must be a nonnegative integer')
    mlag = int(mlag)
    qd, y = days(qd), np.asarray(y, dtype=float)
    md = days(mon['d'])
    Xm = np.asarray(mon['X'], dtype=float).reshape(md.size, -1)
    if not np.all(np.diff(md.astype(np.int64)) > 0):
        raise ValueError('nowcast_design: the months must increase')
    qs = np.arange(first, qd.size)
    T, J, km = qs.size, len(hf), Xm.shape[1]
    R = ssm.Struct()
    R.q = year(qd[qs]) + (month(qd[qs]) - 1) // 3 / 4
    R.y = y[qs]
    R.y2 = y[qs - 2]
    R.X0 = np.zeros((T, 2 + 3 * km))
    R.iplast = np.zeros(T, dtype='datetime64[D]')
    oend = add_months(qd[qs], j) - DAY                   # the origin: end of month j
    wstart = add_months(qd[qs], j - 3) - DAY             # the window is (wstart, oend]
    pos = {int(m): i for i, m in enumerate(md.astype(np.int64))}
    for i in range(T):
        last = add_months(oend[i], -mlag)                # the latest month released
        need = add_months(last, np.arange(-2, 1)).astype(np.int64)
        if not all(int(m) in pos for m in need):
            raise ValueError(f'nowcast_design: no monthly data for the three months to '
                             f'{mmm_yyyy(last)}')
        im = [pos[int(m)] for m in need]
        R.X0[i] = np.concatenate([[1, y[qs[i] - 1]], Xm[im].ravel(order='F')])
        R.iplast[i] = md[im[2]]
    R.W, R.A, R.m = [], [], np.zeros((T, J))
    R.hlast = np.zeros((T, J), dtype='datetime64[D]')
    for k in range(J):
        d, x, r = days(hf[k]['d']), np.asarray(hf[k]['x'], dtype=float), _released(hf[k])
        W, A, R.m[:, k] = ssm.midas_basis(d, x, wstart, oend, scale=scale, release=r)
        R.W.append(W)
        R.A.append(A)
        for i in range(T):
            R.hlast[i, k] = np.max(d[(d > wstart[i]) & (d <= oend[i]) & (r <= oend[i])
                                     & ~np.isnan(x)])
    return R


def nowcast_rows(repo, j, scale='mean'):
    """nowcast_rows - the rows of nowcast_design for the tutorial's data, nowcasts made at the
    end of month j of the quarter: GDP growth (400 times the log change of GDPC1, from
    data/USGDP.csv), with industrial production (100 times the log change, from the FRED-MD
    file, released a month late) as the monthly predictor, and the weekly NFCI, each value
    from its release day (nfci_release), and the daily 10-year minus 3-month spread as the
    high-frequency predictors. The rows start in 1982Q2. scale is that of ssm.midas_basis,
    'mean' by default."""
    d = os.path.join(repo, 'data')
    gd, gdp = read_series(os.path.join(d, 'USGDP.csv'), 'GDPC1')
    yq = 400 * np.diff(np.log(gdp))                      # growth, from 1947Q2
    gd = gd[1:]
    ipd, ip = read_series(os.path.join(d, 'FRED-MD.csv'), 'INDPRO')
    ip = 100 * ip                                        # FRED-MD holds dlog(INDPRO)
    if not np.all(np.isin(np.diff(ipd).astype(np.int64), np.arange(28, 32))):
        raise ValueError('nowcast_rows: the FRED-MD dates are not monthly')
    nd, nx = read_series(os.path.join(d, 'NFCI_weekly.csv'), 'NFCI')
    sd, sx = read_series(os.path.join(d, 'T10Y3M_daily.csv'), 'T10Y3M')
    ok = ~np.isnan(sx)
    hf = [{'d': nd, 'x': nx, 'r': nfci_release(nd)}, {'d': sd[ok], 'x': sx[ok]}]
    first = int(np.flatnonzero(gd == np.datetime64('1982-04-01'))[0])
    return nowcast_design(gd, yq, {'d': ipd, 'X': ip}, hf, j, 1, first, scale)


def ar_nowcast(y, X, xT, nsim, burnin, rng=None):
    """ar_nowcast - Gibbs sampler for the AR(2) benchmark y_t = X[t] @ beta + e_t,
    e_t ~ N(0, sig2), with X[t] = [1, y_{t-1}, y_{t-2}], beta ~ N(0, 10 I) and
    sig2 ~ IG(5, 16), the priors of the constant-parameter MIDAS regressions, and the
    predictive distribution of the target quarter, whose regressors are xT (3-vector).
      f.m, f.v : nsim-vectors of the predictive means and variances
      rng      : None, an integer seed, a numpy.random.Generator or a ssm.Stream"""
    r = rng if isinstance(rng, ssm.Stream) else ssm.Stream(
        rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng))
    y, X, xT = np.asarray(y, float), np.asarray(X, float), np.asarray(xT, float)
    k = X.shape[1]
    s2 = np.var(y, ddof=1)
    f = ssm.Struct(m=np.zeros(nsim), v=np.zeros(nsim))
    for loop in range(1, nsim + burnin + 1):
        beta = ssm.simulate_states(np.eye(k) / 10 + X.T @ X / s2, X.T @ y / s2, rng=r)[0]
        e = y - X @ beta
        s2 = 1 / r.gamrnd(5 + y.size / 2, 1 / (16 + e @ e / 2))
        if loop > burnin:
            f.m[loop - burnin - 1], f.v[loop - burnin - 1] = xT @ beta, s2
    return f
