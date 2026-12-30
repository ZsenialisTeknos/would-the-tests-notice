"""Tests of the tool itself. Run them with: python -m pytest tests"""

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from wtn.planting import COLLECTION, pick, plant_all  # noqa: E402
from wtn.report import as_text  # noqa: E402
from wtn.runner import Project  # noqa: E402

EXAMPLE = ROOT / "examples" / "monthly_mean"

ONE_OF_EACH = {
    "missing-as-zero": ("np.nanmean(x)", "np.mean(np.nan_to_num(x))"),
    "wrong-axis": ("x.sum(axis=0)", "x.sum(axis=1)"),
    "sample-or-population": ("total / (n - 1)", "total / n"),
    "root-lost": ("np.sqrt(x)", "x"),
    "sign-cancels": ("np.abs(x)", "x"),
    "factor-of-two": ("2 * x", "x"),
    "mean-or-median": ("np.mean(x)", "np.median(x)"),
    "weights-ignored": ("np.average(x, weights=w)", "np.average(x)"),
    "degrees-as-radians": ("np.deg2rad(x)", "x"),
    "scale-factor-lost": ("x * 1000", "x"),
    "kelvin-offset": ("x + 273.15", "273.0"),
    "log-base": ("np.log(x)", "np.log10(x)"),
    "square-as-double": ("x ** 2", "x * 2"),
    "limit-ignored": ("np.maximum(x, 0)", "x"),
    "off-by-one": ("range(n)", "range(n - 1)"),
    "precision-lost": ("np.log1p(x)", "np.log(1 + x)"),
    "seed-ignored": ("np.random.default_rng(seed)", "np.random.default_rng()"),
}


def planted_in(expression):
    return plant_all(f"import numpy as np\n\ndef f(x, w, n, total, seed):\n    return {expression}\n", "f")


def test_every_mistake_in_the_collection_has_an_example_here():
    assert set(ONE_OF_EACH) == set(COLLECTION)


@pytest.mark.parametrize("id_", ONE_OF_EACH)
def test_each_mistake_is_planted_as_described(id_):
    before, after = ONE_OF_EACH[id_]
    assert after in [p.after for p in planted_in(before) if p.id == id_]


def test_only_one_place_changes_and_the_rest_of_the_file_stays():
    source = "import numpy as np\n\ndef f(x):  # a comment stays\n    a = np.abs(x)\n    return np.sqrt(a)\n\ndef other(x):\n    return np.abs(x)\n"
    for p in plant_all(source, "f"):
        old, new = source.splitlines(), p.source.splitlines()
        assert [i for i, (o, n) in enumerate(zip(old, new)) if o != n] == [p.line - 1]
        ast.parse(p.source)


def test_text_outside_ascii_does_not_shift_the_change():
    source = 'def f(x):\n    note = "Győr, 21 °C"; y = abs(x)\n    return y, note\n'
    assert plant_all(source, "f")[0].source == source.replace("abs(x)", "(x)")


def test_an_ordinary_minus_one_point_zero_is_not_called_a_statistics_mistake():
    assert planted_in("total / (n - 1.0)") == []


def test_the_choice_is_the_same_every_time_and_prefers_different_kinds():
    many = planted_in("np.sqrt(np.abs(x)) + np.abs(w) + 2 * total + np.log(n)")
    first = pick(many, 4, "seed")
    assert first == pick(many, 4, "seed")
    assert len({p.id for p in first}) == 4


def example(tests, samples=("f([21.4]*28 + [np.nan]*3)",)):
    return Project("climate", "monthly_mean", tests, cwd=str(EXAMPLE)).check(samples=list(samples))


def test_weak_tests_miss_that_missing_days_count_as_zero():
    before = (EXAMPLE / "climate.py").read_bytes()
    result = example(["test_climate.py"])
    missed = {f.planted.id: f for f in result.findings if not f.noticed}
    assert "missing-as-zero" in missed
    assert re.fullmatch(r"21\.4 becomes 19\.329", missed["missing-as-zero"].example)
    assert (EXAMPLE / "climate.py").read_bytes() == before, "the original file must never change"


def test_a_better_test_notices_it(tmp_path):
    better = tmp_path / "test_better.py"
    better.write_text("import numpy as np\nfrom climate import monthly_mean\n\ndef test_days_without_data_do_not_change_the_mean():\n    assert np.isclose(monthly_mean([20.0, 22.0, np.nan]), 21.0)\n", encoding="utf-8")
    result = example([str(better)])
    assert next(f for f in result.findings if f.planted.id == "missing-as-zero").noticed


def test_the_report_says_so_when_no_test_calls_the_function(tmp_path):
    nothing = tmp_path / "test_nothing.py"
    nothing.write_text("def test_nothing():\n    assert True\n", encoding="utf-8")
    text = as_text(example([str(nothing)]))
    assert "No passing test calls this function" in text


def test_a_missing_test_file_is_an_error_and_not_a_result():
    with pytest.raises(RuntimeError, match="could not run"):
        example(["test_that_does_not_exist.py"])


def test_unreliable_tests_are_left_out(tmp_path):
    flaky = tmp_path / "test_flaky.py"
    flaky.write_text("from pathlib import Path\nfrom climate import monthly_mean\n\ndef test_passes_only_the_first_time():\n    monthly_mean([1.0])\n    mark = Path(__file__).with_suffix('.mark')\n    first = not mark.exists()\n    mark.write_text('seen')\n    assert first\n", encoding="utf-8")
    assert example([str(flaky)]).tests_reaching == 0


def test_command_line_and_exit_code():
    done = subprocess.run([sys.executable, "-m", "wtn", "climate", "monthly_mean", "--cwd", str(EXAMPLE), "--tests", "test_climate.py"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 1
    assert done.stdout.startswith("monthly_mean(): 4 mistakes planted, 0 noticed, 4 not noticed.")
