import numpy as np

from .._rng import as_rng
from .._struct import Struct


def uc_forecast(res, H, rng=None):
    """ssm.models.uc_forecast - the predictive distributions of y_{T+1}, ..., y_{T+H} and of their
    average at each posterior draw of ssm.models.uc. Written for this toolkit.

      f = ssm.models.uc_forecast(res, H)
      f = ssm.models.uc_forecast(res, H, rng)

      res : the output of ssm.models.uc, or any Struct or dict with its keys spec (spec.gap.type,
            spec.trend.type and spec.ma), params and last
      H   : the number of periods ahead
      rng : None, an integer seed, a numpy.random.Generator or a ssm.Stream
      f.m, f.v       : nsim x H means and variances of the normal densities of y_{T+h} given
                       each draw
      f.mavg, f.vavg : nsim-vectors of the means and variances of the normal densities of the
                       average of y_{T+1}, ..., y_{T+H} given each draw

    Each draw simulates the log variances H periods ahead from its parameters and from h_T and
    g_T. Given those, y_{T+h} and the average are normal, with the trend and the gap integrated
    out. With G_j = exp(g_{T+j}) and H_j = exp(h_{T+j}), y_{T+h} has mean tau_T + psi*u_T for
    h = 1 and tau_T after, and variance G_1 + ... + G_h + H_h, plus psi^2*H_{h-1} for h > 1; the
    average has mean tau_T + psi*u_T/H and variance
    (sum_j (H-j+1)^2*G_j + (1+psi)^2*(H_1 + ... + H_{H-1}) + H_H)/H^2. The predictive density
    of each target is the equally weighted mixture of these normals over the draws. Random
    numbers: randn(nsim) per period ahead, the gap first, for each component whose log
    variance is not constant.
    """
    r = as_rng(rng)
    H = int(H)
    P = np.atleast_2d(np.asarray(res['params'], dtype=float))      # every model has k >= 2
    last = np.atleast_2d(np.asarray(res['last'], dtype=float))
    n = P.shape[0]
    m = res['spec']
    xg, j = _path(m['gap'], P, 0, last[:, 1], n, H, r)
    xt, _ = _path(m['trend'], P, j, last[:, 2], n, H, r)
    Hv, G = np.exp(xg), np.exp(xt)
    psi = np.tanh(P[:, -1]) if m['ma'] else np.zeros(n)
    tauT, uT = last[:, 0], last[:, 3]
    fm = np.repeat(tauT[:, None], H, axis=1)
    fm[:, 0] = tauT + psi * uT
    fv = np.cumsum(G, axis=1) + Hv
    fv[:, 1:] = fv[:, 1:] + psi[:, None]**2 * Hv[:, :-1]
    tv = H**2 * G[:, 0]
    for q in range(2, H + 1):
        tv = tv + (H - q + 1)**2 * G[:, q - 1]
    mavg = tauT + psi * uT / H
    vavg = (tv + (1 + psi)**2 * np.sum(Hv[:, :H - 1], axis=1) + Hv[:, H - 1]) / H**2
    return Struct(m=fm, v=fv, mavg=mavg, vavg=vavg)


def _path(k, P, j, xT, n, H, r):
    """the log variance in periods T+1, ..., T+H from the columns of P from position j on"""
    x = np.zeros((n, H))
    if k['type'] == 'const':
        x = np.repeat(P[:, [j]], H, axis=1)
        j += 1
    elif k['type'] == 'rw':
        s = np.sqrt(np.exp(P[:, j + 1]))
        j += 2
        prev = xT
        for q in range(H):
            prev = prev + s * r.randn(n)
            x[:, q] = prev
    else:
        mu, rho, s = P[:, j], np.tanh(P[:, j + 1]), np.sqrt(np.exp(P[:, j + 2]))
        j += 3
        prev = xT
        for q in range(H):
            prev = mu + rho * (prev - mu) + s * r.randn(n)
            x[:, q] = prev
    return x, j
