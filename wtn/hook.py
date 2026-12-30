"""Runs inside pytest. Swaps in the changed source of one module and records which tests reach it.

The installed package on disk is never touched: the changed source is a temporary
file that Python loads instead of the original module.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import json
import os
import sys
from pathlib import Path

_settings_file = os.environ.get("WTN_SETTINGS")
SETTINGS = json.loads(Path(_settings_file).read_text(encoding="utf-8")) if _settings_file else {}
_current: str | None = None
_reached: set[str] = set()
_outcomes: dict[str, str] = {}


class _Swap(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == SETTINGS["module"]:
            return importlib.util.spec_from_file_location(name, SETTINGS["source"])
        return None


if SETTINGS and SETTINGS["module"] not in sys.modules:
    sys.meta_path.insert(0, _Swap())


def reached() -> None:
    """Called from the first line of the function under test during the first run."""
    if _current:
        _reached.add(_current)


def pytest_collection_modifyitems(items):
    only = SETTINGS.get("only")
    if only is not None:
        items[:] = [i for i in items if i.nodeid in set(only)]


def pytest_runtest_logstart(nodeid):
    global _current
    _current = nodeid


def pytest_runtest_logreport(report):
    if report.failed:
        _outcomes[report.nodeid] = "failed"
    elif report.when == "call" and report.passed:
        _outcomes.setdefault(report.nodeid, "passed")


def pytest_sessionfinish():
    if SETTINGS:
        result = {"reached": sorted(_reached), "outcomes": _outcomes}
        Path(SETTINGS["result"]).write_text(json.dumps(result), encoding="utf-8")
