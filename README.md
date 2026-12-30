# Would the tests notice?

A passing test says that the code does what the test expects. It does not say what the test would miss.

This tool puts a realistic scientific mistake into one function, for example "missing values count as zero", and runs the project's own tests. If they still pass, it tells the reviewer in plain words that nobody would have noticed. Then it takes the mistake out and tries the next one.

This matters most when an AI model writes both the code and its tests, because the two can share the same mistake.

**Status:** a first working demo for Python, made to test the idea. The collection has 17 mistakes.

## An example

`examples/monthly_mean` holds a small function that averages daily temperatures, with three tests that all pass. The tool finds that they would miss four of four planted mistakes. This is part of its report:

```
monthly_mean(): 4 mistakes planted, 0 noticed, 4 not noticed.
2 passing tests call this function.

Not noticed (1 of 3), line 12: Missing values count as zero.
  Planted:  np.nanmean(daily)  ->  np.mean(np.nan_to_num(daily))
  On your sample data: 21.4 becomes 19.329.
  What a reader would see: Averages and totals move towards zero wherever data are missing.
  A check that would notice it: Removing the missing values first must not change the result.
```

## Try it

You need Python 3.11 or newer.

```
git clone https://github.com/ZsenialisTeknos/would-the-tests-notice
cd would-the-tests-notice
pip install .
wtn climate monthly_mean --cwd examples/monthly_mean --tests test_climate.py --sample "f([21.4]*28 + [np.nan]*3)" --sample "f([20.0, 26.0], [0.5, 1.0])"
```

For your own code:

```
wtn mypackage.stats my_function --tests tests/test_stats.py --sample "f(np.array([1.0, 2.5, 4.0]))"
```

`--sample` is a normal call of your function on typical data. The tool uses it to show what an unnoticed mistake would do to your results. The exit code is 1 if a mistake went unnoticed, so the tool can also run in an automatic check.

## How it works

1. It runs the tests once and records which ones pass and call the function. It runs those a second time and drops any that no longer pass.
2. It searches the function for places where a mistake from [the collection](wtn/mistakes.toml) fits. **Fixed rules do this, no language model takes part**, so the outcome does not depend on the model that may have written the code.
3. For each mistake it runs those tests again in a separate process. The changed code is a temporary file. Your files and the installed packages are never touched.
4. It reports the mistakes that no test noticed. A mistake that changes nothing on your sample data is listed separately.

The tool never says that the code is correct.

## First results

I ran the tool on ten functions from five open research packages: astropy, MetPy, pvlib, SciPy and statsmodels. Each function got five mistakes. The functions and the mistakes were fixed by the rules in [pilot/plan.toml](pilot/plan.toml) before the first run.

Two AI models also wrote tests for the same functions. They could read the code of the functions, but they did not see this tool, the mistakes or the packages' own tests. Both got the same short instruction: write a normal set of tests for a pull request, not an exhaustive one, in about five minutes for all ten functions.

| Tests | Tests that call the functions | Mistakes noticed | Missed, and an ordinary call gives a different result |
|---|---|---|---|
| the package's own tests | 54 | 44 of 50 | 3 |
| written by Claude Opus 5.6 | 160 | 47 of 50 | 0 |
| written by Claude Haiku 5.5 | 55 | 37 of 50 | 9 |

**An example.** A shading formula in pvlib contains the square of a value `X`. The package's tests only use inputs for which `X` is 2, and there `X**2` and `X*2` are the same. When the tool replaces the square with a doubling, all of pvlib's tests still pass, but for an ordinary input the result changes from 2.7 to 12.3 degrees. The code in pvlib is right. The tests would not have noticed if someone had broken it.

**How to read this.** Fifty mistakes are few, and no scientist has checked the rules yet. These packages are among the best tested in science. The AI models wrote tests for correct code written by people, and they may have seen the packages' tests in their training. So the numbers show that the method works. They do not show how good AI-written tests are in general, and they say nothing yet about code that an AI wrote itself.

Every planted mistake is in [pilot/results.csv](pilot/results.csv), and the ones that were missed are in [pilot/RESULTS.md](pilot/RESULTS.md).

## Limits

- Python only, one function at a time, and only inside the body of that function.
- The 17 mistakes and the rules that plant them are a first choice, made for this demo. The next step is to replace and extend them with bugs that research projects really had to fix, chosen by scientists.
- A mistake can fit the pattern and still make little sense in one place. The report shows every change, so that a person can judge it.
- An unnoticed mistake is not a bug in the code. It is a gap in the tests.

## Test the tool itself

```
pip install pytest
python -m pytest tests
```

## Licence

Code: [MIT](LICENSE). The texts in `wtn/mistakes.toml` and the data in `pilot/results.csv`: [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
