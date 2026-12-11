# statespace-toolkit for Python

[statespace-toolkit](https://github.com/joshuaccchan/statespace-toolkit) is a MATLAB library for
Bayesian state space models. It is built around the precision sampler of Chan and Jeliazkov
(2009), which draws the whole path of the states at once, with samplers for unobserved
components, time-varying parameter and stochastic volatility models. This repository is its
Python version: the same functions under the same names, each tested against its MATLAB twin,
and the toolkit's tutorials and how-to guides with Python code.

It covers all 31 core functions, the three tutorials and the ten how-to guides.
[PARITY.md](https://github.com/joshuaccchan/statespace-toolkit-python/blob/main/PARITY.md)
lists the functions and how each is checked.

## Installation

```
pip install statespace-toolkit
```

installs the package with the NumPy, SciPy, pandas and matplotlib it needs. The tutorials and
the guides read the data in this repository, so to run them, install from a clone instead:

```
git clone https://github.com/joshuaccchan/statespace-toolkit-python.git
cd statespace-toolkit-python
pip install -e .
```

## A First Example

The trend of a local level model, drawn given its parameters:

```python
import numpy as np
import scipy.sparse as sp
import statespace_toolkit as ssm

T, sig2, omega2 = 200, 1.0, .05
rng = np.random.default_rng(1)
y = np.cumsum(np.sqrt(omega2) * rng.standard_normal(T)) + np.sqrt(sig2) * rng.standard_normal(T)
H = ssm.diffmat(T)                                   # first differences
K = H.T @ H / omega2 + sp.eye_array(T) / sig2        # the precision of the trend given y
draws, tauhat, C = ssm.simulate_states(K, y / sig2, 1000, rng=rng)
```

[How to Draw the States of an Unobserved Components Model](https://github.com/joshuaccchan/statespace-toolkit-python/tree/main/guides/uc_states/)
explains each line.

## The Models

`ssm.models` holds complete samplers, one call each. `ssm.models.uc` estimates unobserved
components models, such as UC and UCSV, and `ssm.models.sv` estimates stochastic volatility
models whose errors can have an MA(1) or ARMA(1,1) term and Student-t tails. `ssm.models.uc_forecast` and
`ssm.models.sv_forecast` give their predictive densities. `ssm.models.tvp_midas` estimates the
MIDAS regressions with time-varying parameters of Chan, Poon and Zhu (2026) and nowcasts the
next period. For example, UCSV on a series `y`:

```python
res = ssm.models.uc(y, gap='rw', trend='rw', nsim=10000, burnin=1000, rng=1)
```

## Tutorials

Each tutorial answers one empirical question with published models, on data in
[`data/`](https://github.com/joshuaccchan/statespace-toolkit-python/tree/main/data/).

| Question | MATLAB version |
|---|---|
| [Which Unobserved Components Model Should I Use for Inflation?](https://github.com/joshuaccchan/statespace-toolkit-python/tree/main/tutorials/uc_specification/) | [uc_specification](https://github.com/joshuaccchan/statespace-toolkit/tree/main/tutorials/uc_specification) |
| [Which Parameters of a GDP Nowcasting Model Should Vary over Time?](https://github.com/joshuaccchan/statespace-toolkit-python/tree/main/tutorials/midas_nowcast/) | [midas_nowcast](https://github.com/joshuaccchan/statespace-toolkit/tree/main/tutorials/midas_nowcast) |
| [Which Stochastic Volatility Model Forecasts Best?](https://github.com/joshuaccchan/statespace-toolkit-python/tree/main/tutorials/sv_volatility/) | [sv_volatility](https://github.com/joshuaccchan/statespace-toolkit/tree/main/tutorials/sv_volatility) |

## How-To Guides

The ten [how-to guides](https://github.com/joshuaccchan/statespace-toolkit-python/tree/main/guides/)
show how to use the core functions, each on one small example with generated data.

## Citing

[`CITATION.cff`](https://github.com/joshuaccchan/statespace-toolkit-python/blob/main/CITATION.cff)
gives the citation of this package, and
[`CITING.md`](https://github.com/joshuaccchan/statespace-toolkit/blob/main/CITING.md) of the
MATLAB toolkit lists the paper behind each function.

## License

MIT; see [LICENSE](https://github.com/joshuaccchan/statespace-toolkit-python/blob/main/LICENSE).
