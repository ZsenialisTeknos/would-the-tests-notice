# Results of the pilot, 30 December 2026

Made by `python pilot/summary.py` from `results.csv`. An unnoticed mistake is a gap in the tests, not a bug in the package.

| Tests | Tests that call the functions | Mistakes noticed | Missed, and an ordinary call gives a different result |
|---|---|---|---|
| the package's own tests | 54 | 44 of 50 | 3 |
| written by Claude Opus 5.6 | 160 | 47 of 50 | 0 |
| written by Claude Haiku 5.5 | 55 | 37 of 50 | 9 |

| Function | the package's own tests | written by Claude Opus 5.6 | written by Claude Haiku 5.5 |
|---|---|---|---|
| `astropy.units.equivalencies.thermodynamic_temperature` | 4 of 5 | 4 of 5 | 4 of 5 |
| `astropy.stats.jackknife.jackknife_stats` | 5 of 5 | 5 of 5 | 5 of 5 |
| `metpy.calc.kinematics.frontogenesis` | 5 of 5 | 5 of 5 | 2 of 5 |
| `metpy.calc.turbulence.tke` | 5 of 5 | 5 of 5 | 2 of 5 |
| `pvlib.shading.masking_angle_passias` | 4 of 5 | 5 of 5 | 5 of 5 |
| `pvlib.atmosphere.gueymard94_pw` | 4 of 5 | 5 of 5 | 3 of 5 |
| `scipy.stats._morestats.bartlett` | 5 of 5 | 4 of 5 | 3 of 5 |
| `scipy.signal._filter_design.cheb2ord` | 4 of 5 | 4 of 5 | 3 of 5 |
| `statsmodels.stats.nonparametric.rank_compare_2ordinal` | 3 of 5 | 5 of 5 | 5 of 5 |
| `statsmodels.tools.sequences.discrepancy` | 5 of 5 | 5 of 5 | 5 of 5 |

Mistakes that at least one set of tests did not notice:

| Function, line | Planted | Effect on the sample data | Not noticed by |
|---|---|---|---|
| `thermodynamic_temperature`, 744 | `np.expm1(x)` → `np.exp(x) - 1` | none | own tests, Claude Opus 5.6, Claude Haiku 5.5 |
| `frontogenesis`, 726 | `0.5 * np.arctan2(shrd, strd)` → `np.arctan2(shrd, strd)` | -1.46447e-07 becomes -2.37382e-07 | Claude Haiku 5.5 |
| `frontogenesis`, 738 | `2 * sin_beta ** 2` → `sin_beta ** 2` | -1.46447e-07 becomes -1.26665e-07 | Claude Haiku 5.5 |
| `frontogenesis`, 738 | `sin_beta ** 2` → `sin_beta * 2` | -1.46447e-07 becomes -2.95823e-07 | Claude Haiku 5.5 |
| `tke`, 106 | `np.mean(u ** 2, axis=axis)` → `np.median(u ** 2, axis=axis)` | 0.625234 becomes 0.615234 | Claude Haiku 5.5 |
| `tke`, 107 | `np.mean(v ** 2, axis=axis)` → `np.median(v ** 2, axis=axis)` | 0.625234 becomes 0.610234 | Claude Haiku 5.5 |
| `tke`, 108 | `np.mean(w ** 2, axis=axis)` → `np.median(w ** 2, axis=axis)` | 0.625234 becomes 0.624453 | Claude Haiku 5.5 |
| `masking_angle_passias`, 181 | `X ** 2` → `X * 2` | 2.73451 becomes 12.3222 | own tests |
| `gueymard94_pw`, 329 | `273.15` → `273.0` | 0.753025 becomes 0.746296 | Claude Haiku 5.5 |
| `gueymard94_pw`, 332 | `273.15` → `273.0` | 0.753025 becomes 0.752308 | own tests, Claude Haiku 5.5 |
| `bartlett`, 3360 | `samples[0].shape[:-1]` → `samples[0].shape[:-2]` | your sample data now give an error: ValueError | Claude Haiku 5.5 |
| `bartlett`, 3379 | `xp.clip(T, min=0.0, max=xp.inf)` → `T` | none | Claude Opus 5.6, Claude Haiku 5.5 |
| `cheb2ord`, 4515 | `builtins.abs(gpass)` → `gpass` | none | own tests, Claude Opus 5.6, Claude Haiku 5.5 |
| `cheb2ord`, 4537 | `new_freq ** 2` → `new_freq * 2` | none | Claude Haiku 5.5 |
| `rank_compare_2ordinal`, 738 | `vn2 ** 2 / (nobs2 - 1)` → `vn2 ** 2 / nobs2` | 39.4014 becomes 40.7998 | own tests |
| `rank_compare_2ordinal`, 745 | `prob1 * 2` → `prob1` | none | own tests |

## Repeat it

Python 3.12, Windows 11. pvlib and MetPy do not install their tests, so their source packages are needed too.

```
pip install -r pilot/requirements.txt
pip download --no-deps --no-binary :all: pvlib==0.16.2 metpy==1.7.1
tar -xzf pvlib-0.16.2.tar.gz
tar -xzf metpy-1.7.1.tar.gz
python pilot/run.py --pvlib pvlib-0.16.2 --metpy metpy-1.7.1
python pilot/summary.py
```
