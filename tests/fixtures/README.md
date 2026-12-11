# Test Fixtures

- The `.mat` files hold the cases that `tools/matlab/export_fixtures.m` exports from the MATLAB
  toolkit. The `meta` field of each file records the MATLAB commit, release and date:
  statespace-toolkit `cbdee6a`, MATLAB R2025b.
  - `core.mat` and `replay.mat`: the core functions and the replay stream.
  - `models.mat`: the five `ssm.models` functions.
  - `uc_specification.mat`, `midas_nowcast.mat` and `sv_volatility.mat`: the helpers of the
    three tutorials, from the cases in `tools/matlab/cases_*.m`.
- `bvar-toolkit-python/` holds the files of the Python bvar-toolkit that this package shares, as
  they stand at its commit `7fbddd9`, with their MD5 sums in `MD5SUMS`. `tests/test_twins.py`
  checks that the shared modules keep their code. The replay functions in `tools/matlab` are
  copies from the same commit.
