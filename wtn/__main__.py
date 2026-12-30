"""python -m wtn climate monthly_mean --tests test_climate.py --sample "f([21.0, None])" """

import argparse
import sys

from .report import as_text
from .runner import Project


def main() -> int:
    p = argparse.ArgumentParser(prog="wtn", description="Plants realistic scientific mistakes in one function and shows which ones the tests miss.")
    p.add_argument("module", help="the module, for example climate or mypackage.stats")
    p.add_argument("function", help="the function in that module")
    p.add_argument("--tests", nargs="+", required=True, help="test files or folders")
    p.add_argument("--sample", action="append", default=[], help="a call on typical data, written as f(...); np is numpy. May be repeated")
    p.add_argument("--number", type=int, help="plant only this many mistakes, chosen by a fixed rule")
    p.add_argument("--cwd", default=".", help="folder in which the tests run")
    a = p.parse_args()
    result = Project(a.module, a.function, a.tests, a.cwd).check(a.number, a.sample)
    sys.stdout.reconfigure(encoding="utf-8")
    print(as_text(result))
    return 1 if any(not f.noticed for f in result.findings) else 0


if __name__ == "__main__":
    sys.exit(main())
