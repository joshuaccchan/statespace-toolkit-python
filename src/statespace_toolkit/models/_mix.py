import numpy as np
from scipy import special
from scipy.optimize import brentq


def mixquantile(p, m, v):
    """The p-quantile of the equally weighted mixture of N(m_i, v_i)."""
    m = np.asarray(m, dtype=float).ravel()
    s = np.sqrt(np.asarray(v, dtype=float).ravel())
    return brentq(lambda q: np.mean(special.ndtr((q - m) / s)) - p,
                  np.min(m - 8 * s), np.max(m + 8 * s), xtol=1e-14, rtol=4 * np.finfo(float).eps)
