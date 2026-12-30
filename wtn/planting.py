"""Finds the places in one function where a mistake from the collection fits, and plants it.

Every rule is fixed. No language model takes part, so the outcome does not depend
on the model that may have written the code or its tests.
"""

from __future__ import annotations

import ast
import copy
import random
import tomllib
from dataclasses import dataclass
from pathlib import Path

COLLECTION = tomllib.loads(Path(__file__).with_name("mistakes.toml").read_text(encoding="utf-8"))
SCALES = {24, 60, 100, 180, 1000, 3600, 1e6, 1e-2, 1e-3, 1e-6}


@dataclass(frozen=True)
class Planted:
    """One planted mistake: which one, where, and the changed source of the whole module."""

    id: str
    line: int
    before: str
    after: str
    source: str

    @property
    def text(self) -> dict:
        return COLLECTION[self.id]


def _name(call: ast.Call) -> str:
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _renamed(call: ast.Call, name: str) -> ast.Call:
    new = copy.deepcopy(call)
    if isinstance(new.func, ast.Attribute):
        new.func.attr = name
    else:
        new.func = ast.Name(name)
    return new


def _number(node: ast.AST):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _number(node.operand)
        return None if inner is None else -inner
    return None


def _constant(value) -> ast.expr:
    return ast.parse(repr(value), mode="eval").body


def _calls(node: ast.Call):
    name, args = _name(node), node.args
    keywords = {k.arg: k for k in node.keywords}
    plain = {"nanmean": "mean", "nanmedian": "median", "nanstd": "std", "nanvar": "var", "nansum": "sum"}
    if name in plain and args:
        new = _renamed(node, plain[name])
        zeroed = _renamed(node, "nan_to_num")
        zeroed.args, zeroed.keywords = [copy.deepcopy(args[0])], []
        new.args[0] = zeroed
        yield "missing-as-zero", new
    if name in ("sqrt",) and len(args) == 1 and not node.keywords:
        yield "root-lost", args[0]
    if name in ("abs", "absolute", "fabs") and len(args) == 1:
        yield "sign-cancels", args[0]
    if name in ("deg2rad", "radians", "rad2deg", "degrees") and len(args) == 1:
        yield "degrees-as-radians", args[0]
    if name in ("mean", "median", "nanmedian", "nanmean") and (args or isinstance(node.func, ast.Attribute)):
        swap = {"mean": "median", "median": "mean", "nanmedian": "nanmean", "nanmean": "nanmedian"}
        # x.mean() on an array has no median method, so only module functions are swapped
        if args:
            yield "mean-or-median", _renamed(node, swap[name])
    if name in ("log", "log10") and len(args) == 1:
        yield "log-base", _renamed(node, "log10" if name == "log" else "log")
    if name in ("log1p", "expm1") and len(args) == 1:
        inner = ast.unparse(args[0])
        new = _renamed(node, "log" if name == "log1p" else "exp")
        new.args = [ast.parse(f"1 + ({inner})", mode="eval").body] if name == "log1p" else new.args
        yield "precision-lost", new if name == "log1p" else ast.BinOp(new, ast.Sub(), ast.Constant(1))
    if name in ("clip", "maximum", "minimum") and args:
        yield "limit-ignored", args[0]
    if name == "average" and "weights" in keywords and args:
        new = _renamed(node, "average")
        new.keywords = [k for k in new.keywords if k.arg != "weights"]
        yield "weights-ignored", new
    if name in ("default_rng", "RandomState") and args:
        new = copy.deepcopy(node)
        new.args = []
        yield "seed-ignored", new
    if name == "range" and args:
        new = copy.deepcopy(node)
        last = 0 if len(args) == 1 else 1
        new.args[last] = ast.BinOp(new.args[last], ast.Sub(), ast.Constant(1))
        yield "off-by-one", new
    if name == "arange" and args:
        yield "off-by-one", ast.BinOp(copy.deepcopy(node), ast.Add(), ast.Constant(1))
    if "axis" in keywords and _number(keywords["axis"].value) in (0, 1, -1):
        new = copy.deepcopy(node)
        old = _number(keywords["axis"].value)
        next(k for k in new.keywords if k.arg == "axis").value = _constant(1 if old == 0 else 0)
        yield "wrong-axis", new
    if "ddof" in keywords and _number(keywords["ddof"].value) in (0, 1):
        new = copy.deepcopy(node)
        old = _number(keywords["ddof"].value)
        next(k for k in new.keywords if k.arg == "ddof").value = _constant(1 - old)
        yield "sample-or-population", new


def _arithmetic(node: ast.BinOp):
    left, right = _number(node.left), _number(node.right)
    if isinstance(node.op, ast.Div) and isinstance(node.right, ast.BinOp):
        d = node.right
        # a whole number 1 only: "n - 1" counts things, "x - 1.0" usually does not
        if isinstance(d.op, ast.Sub) and isinstance(d.right, ast.Constant) and d.right.value == 1 and type(d.right.value) is int:
            yield "sample-or-population", ast.BinOp(node.left, ast.Div(), d.left)
    if isinstance(node.op, ast.Mult):
        for number, other in ((left, node.right), (right, node.left)):
            if number is not None and _number(other) is None:
                if number in (2, 0.5):
                    yield "factor-of-two", other
                elif number in SCALES:
                    yield "scale-factor-lost", other
    if isinstance(node.op, ast.Div) and right is not None and left is None:
        if right == 2:
            yield "factor-of-two", node.left
        elif right in SCALES:
            yield "scale-factor-lost", node.left
    if isinstance(node.op, ast.Pow) and right == 2:
        yield "square-as-double", ast.BinOp(node.left, ast.Mult(), ast.Constant(2))


def _slices(node: ast.Subscript):
    part = node.slice
    if isinstance(part, ast.Slice) and part.step is None:
        low, high = _number(part.lower) if part.lower else None, _number(part.upper) if part.upper else None
        new = copy.deepcopy(node)
        if low is not None and low > 0 and part.upper is None:
            new.slice.lower = _constant(low + 1)
            yield "off-by-one", new
        elif high is not None and high < 0 and part.lower is None:
            new.slice.upper = _constant(high - 1)
            yield "off-by-one", new


def _candidates(node: ast.AST):
    if isinstance(node, ast.Call):
        yield from _calls(node)
    elif isinstance(node, ast.BinOp):
        yield from _arithmetic(node)
    elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        yield from _slices(node)
    elif isinstance(node, ast.Constant) and node.value == 273.15:
        yield "kelvin-offset", ast.Constant(273.0)


def find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise LookupError(f"no function called {name!r}")


def _replace(source: str, node: ast.AST, text: str) -> str:
    """Replaces exactly one expression and leaves every other character of the file alone."""
    lines = source.encode("utf-8").splitlines(keepends=True)
    start = sum(map(len, lines[: node.lineno - 1])) + node.col_offset
    end = sum(map(len, lines[: node.end_lineno - 1])) + node.end_col_offset
    raw = source.encode("utf-8")
    return (raw[:start] + text.encode("utf-8") + raw[end:]).decode("utf-8")


def plant_all(source: str, function: str) -> list[Planted]:
    """Every mistake that fits into the body of one function, in the order of the code."""
    target = find_function(ast.parse(source), function)
    found, seen = [], set()
    for statement in target.body:
        for node in ast.walk(statement):
            for id_, new in _candidates(node):
                text = f"({ast.unparse(new)})"
                changed = _replace(source, node, text)
                if changed in seen or ast.dump(ast.parse(changed)) == ast.dump(ast.parse(source)):
                    continue
                seen.add(changed)
                before = ast.unparse(node)
                found.append(Planted(id_, node.lineno, before, ast.unparse(new), changed))
    return sorted(found, key=lambda p: (p.line, p.id, p.before))


def pick(planted: list[Planted], number: int, seed: str) -> list[Planted]:
    """A fixed random choice, as many different kinds as possible. The same seed gives the same choice."""
    rng = random.Random(seed)
    rest, chosen = planted[:], []
    rng.shuffle(rest)
    while rest and len(chosen) < number:
        used = {p.id for p in chosen}
        nxt = next((p for p in rest if p.id not in used), rest[0])
        chosen.append(nxt)
        rest.remove(nxt)
    return sorted(chosen, key=lambda p: (p.line, p.id, p.before))
