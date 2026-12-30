"""Repeats the pilot: python pilot/run.py --pvlib <source folder> --metpy <source folder>

The two folders are the unpacked source packages from PyPI, because pvlib and MetPy do
not install their tests. The other packages bring their tests with them.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import sysconfig
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from wtn.runner import Project  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pvlib", required=True)
    p.add_argument("--metpy", required=True)
    p.add_argument("--function", help="only this one")
    p.add_argument("--set", action="append", help="own, or the name of a folder in ai_tests. May be repeated")
    p.add_argument("--out", default=str(HERE / "results.csv"))
    p.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) // 3))
    a = p.parse_args()
    plan = tomllib.loads((HERE / "plan.toml").read_text(encoding="utf-8"))
    places = {"site": sysconfig.get_paths()["purelib"], "pvlib": a.pvlib, "metpy": a.metpy}
    sets = a.set or ["own", *sorted(d.name for d in (HERE / "ai_tests").iterdir() if d.is_dir())]
    jobs = [(f, s) for f in plan["function"] if a.function in (None, f["name"]) for s in sets]

    def one(job):
        spec, chosen = job
        start = time.time()
        if chosen == "own":
            tests = [t.format(**places) for t in spec["tests"]]
        else:
            tests = [str(HERE / "ai_tests" / chosen / f"test_{spec['name']}.py")]
        root = Path(tests[0]).parent
        # every test file is searched on its own, at the same time as the others
        with ThreadPoolExecutor(len(tests)) as pool:
            found = list(pool.map(lambda t: Project(spec["module"], spec["name"], [t], cwd=str(root), timeout=900, project_settings=False).reaching_tests(), tests))
        used = [t for t, r in zip(tests, found) if r]
        project = Project(spec["module"], spec["name"], used or tests, cwd=str(root), timeout=900, project_settings=False)
        result = project.check(plan["mistakes_per_function"], spec["samples"], workers=5, only=[n for r in found for n in r])
        print(f"{chosen:10} {spec['name']:28} {result.tests_reaching:4} tests  {result.noticed} of {len(result.findings)} noticed  {time.time() - start:.0f} s", flush=True)
        return spec, chosen, result

    with ThreadPoolExecutor(a.workers) as pool:
        done = list(pool.map(one, jobs))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["package", "function", "tests", "tests_calling_it", "line", "mistake", "original", "planted", "noticed", "noticed_by", "effect_on_sample"])
        for spec, chosen, r in done:
            for x in r.findings:
                w.writerow([spec["package"], f"{spec['module']}.{spec['name']}", chosen, r.tests_reaching, x.planted.line, x.planted.id, x.planted.before, x.planted.after, "yes" if x.noticed else "no", x.how, x.example])


if __name__ == "__main__":
    main()
