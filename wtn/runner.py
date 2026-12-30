"""Plants mistakes one at a time, runs the tests that reach the function, and records what they notice."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .planting import Planted, find_function, pick, plant_all

QUIET = ["-q", "-x", "--no-header", "--tb=no", "-p", "no:cacheprovider", "-W", "ignore"]


@dataclass
class Finding:
    planted: Planted
    noticed: bool
    how: str = ""
    example: str = ""  # what changes on the sample data, empty if nothing does


@dataclass
class Result:
    module: str
    function: str
    tests_reaching: int
    findings: list[Finding] = field(default_factory=list)
    places: int = 0
    had_sample: bool = False

    @property
    def noticed(self) -> int:
        return sum(f.noticed for f in self.findings)


class Project:
    """One function in one module, with the tests that belong to it."""

    def __init__(self, module: str, function: str, tests: list[str], cwd: str = ".", timeout: int = 180, project_settings: bool = True):
        self.module, self.function, self.cwd, self.timeout = module, function, str(Path(cwd).resolve()), timeout
        self.project_settings = project_settings  # False: ignore the pytest settings of the project
        self.tests = tests
        self.path = self._locate()
        self.source = self.path.read_text(encoding="utf-8")

    def _locate(self) -> Path:
        code = f"import importlib.util as u; print(u.find_spec({self.module!r}).origin)"
        done = subprocess.run([sys.executable, "-c", code], cwd=self.cwd, env=self._env(), capture_output=True, text=True)
        if done.returncode:
            raise LookupError(f"cannot find module {self.module!r}: {done.stderr.strip()[-300:]}")
        return Path(done.stdout.strip().splitlines()[-1])

    def _env(self, settings: Path | None = None) -> dict:
        here = str(Path(__file__).resolve().parent.parent)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([here, self.cwd]), PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        env.pop("WTN_SETTINGS", None)
        if settings:
            env["WTN_SETTINGS"] = str(settings)
        return env

    def _pytest(self, folder: Path, source: str, only: list[str] | None, stop: bool) -> tuple[dict | None, str]:
        """Runs the tests once in a process of its own, with its own temporary folder."""
        changed, settings, result = folder / "changed.py", folder / "settings.json", folder / "result.json"
        changed.write_text(source, encoding="utf-8")
        settings.write_text(json.dumps({"module": self.module, "source": str(changed), "only": only, "result": str(result)}), encoding="utf-8")
        flags = QUIET if stop else [q for q in QUIET if q != "-x"]
        # without a folder of its own, a run can delete the temporary files of another run
        command = [sys.executable, "-m", "pytest", "-p", "wtn.hook", f"--basetemp={folder / 'tmp'}", *flags, *self.tests]
        if not self.project_settings:
            neutral = folder / "neutral.ini"
            neutral.write_text("[pytest]\n", encoding="utf-8")
            command += ["-c", str(neutral), f"--rootdir={self.cwd}"]
        try:
            done = subprocess.run(command, cwd=self.cwd, env=self._env(settings), capture_output=True, text=True, timeout=self.timeout, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            return None, "timeout"
        log = (done.stdout + done.stderr)[-1500:]
        if done.returncode in (3, 4):  # pytest itself broke, or a test file is missing
            raise RuntimeError(f"pytest could not run {self.tests}: {log}")
        data = json.loads(result.read_text(encoding="utf-8")) if result.exists() else None
        return data, log

    def reaching_tests(self) -> list[str]:
        """The tests that pass today and call the function at least once."""
        first = find_function(ast.parse(self.source), self.function).body[0]
        lines = self.source.splitlines(keepends=True)
        lines.insert(first.lineno - 1, " " * first.col_offset + "__import__('wtn.hook').hook.reached()\n")
        # a docstring must stay the first statement, so the marker goes after it
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            lines = self.source.splitlines(keepends=True)
            lines.insert(first.end_lineno, " " * first.col_offset + "__import__('wtn.hook').hook.reached()\n")
        with tempfile.TemporaryDirectory() as t:
            data, log = self._pytest(Path(t), "".join(lines), None, stop=False)
        if data is None:
            raise RuntimeError(f"the tests did not run: {log}")
        reaching = [n for n in data["reached"] if data["outcomes"].get(n) == "passed"]
        if not reaching:
            return []
        # the control: the same tests once more, without a mistake. Whatever fails now is unreliable
        with tempfile.TemporaryDirectory() as t:
            control, log = self._pytest(Path(t), self.source, reaching, stop=False)
        if control is None:
            raise RuntimeError(f"the control run failed: {log}")
        return [n for n in reaching if control["outcomes"].get(n) == "passed"]

    def _noticed(self, planted: Planted, only: list[str]) -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as t:
            data, log = self._pytest(Path(t), planted.source, only, stop=True)
        if data is None:
            return True, "the tests did not finish" if log == "timeout" else "the module could not be loaded"
        failed = [n for n, o in data["outcomes"].items() if o == "failed"]
        if failed:
            return True, failed[0].split("::")[-1]
        if not data["outcomes"]:
            return True, "the tests could not be loaded"
        return False, ""

    def _sample(self, source: str, samples: list[str]) -> list:
        code = (
            "import json, sys, wtn.hook, importlib, warnings\nwarnings.simplefilter('ignore')\n"
            "import numpy as np\n"
            f"f = getattr(importlib.import_module({self.module!r}), {self.function!r})\n"
            "out = []\n"
            f"for s in {samples!r}:\n"
            "    try:\n"
            "        v = eval(s)\n"
            "        v = getattr(v, 'magnitude', getattr(v, 'value', v))\n"
            "        parts = v if isinstance(v, tuple) else (v,)\n"
            "        nums = [float(x) for p in parts if p is not None for x in np.ravel(np.asarray(getattr(p, 'magnitude', getattr(p, 'value', p)), dtype=float))]\n"
            "        out.append(nums)\n"
            "    except Exception as e:\n"
            "        out.append('error: ' + type(e).__name__)\n"
            "print('@@' + json.dumps(out))\n"
        )
        with tempfile.TemporaryDirectory() as t:
            changed, settings = Path(t) / "changed.py", Path(t) / "settings.json"
            changed.write_text(source, encoding="utf-8")
            settings.write_text(json.dumps({"module": self.module, "source": str(changed), "result": str(Path(t) / "r.json")}), encoding="utf-8")
            done = subprocess.run([sys.executable, "-c", code], cwd=self.cwd, env=self._env(settings), capture_output=True, text=True, timeout=self.timeout)
        if "@@" not in done.stdout:
            raise RuntimeError(f"the sample did not run: {done.stderr[-600:]}")
        return json.loads(done.stdout.split("@@")[-1])

    def _effect(self, planted: Planted, samples: list[str], right: list) -> str:
        for old, new in zip(right, self._sample(planted.source, samples)):
            if isinstance(new, str) or isinstance(old, str):
                if new != old:
                    return f"your sample data now give an {new}" if isinstance(new, str) else "the result changes"
                continue
            for a, b in zip(old, new):
                same = (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-15)
                if not same:
                    return f"{a:.6g} becomes {b:.6g}"
            if len(old) != len(new):
                return "the shape of the result changes"
        return ""

    def check(self, number: int | None = None, samples: list[str] | None = None, workers: int = 6, only: list[str] | None = None) -> Result:
        everything = plant_all(self.source, self.function)
        chosen = pick(everything, number, f"{self.module}.{self.function}") if number else everything
        reaching = only if only is not None else self.reaching_tests()
        result = Result(self.module, self.function, len(reaching), places=len(everything), had_sample=bool(samples))
        right = self._sample(self.source, samples) if samples else []

        def one(planted: Planted) -> Finding:
            noticed, how = self._noticed(planted, reaching) if reaching else (False, "")
            example = self._effect(planted, samples, right) if samples and not noticed else ""
            return Finding(planted, noticed, how, example)

        with ThreadPoolExecutor(workers) as pool:
            result.findings = list(pool.map(one, chosen))
        return result
