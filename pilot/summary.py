"""Prints the tables of the pilot from results.csv: python pilot/summary.py"""

import csv
import sys
from pathlib import Path

NAMES = {
    "own": "the package's own tests",
    "claude-opus-5-6": "written by Claude Opus 5.6",
    "claude-haiku-5-5": "written by Claude Haiku 5.5",
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results.csv")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    sets = [s for s in NAMES if any(r["tests"] == s for r in rows)]
    functions = list(dict.fromkeys(r["function"] for r in rows))

    print("| Tests | Tests that call the functions | Mistakes noticed | Missed, and an ordinary call gives a different result |")
    print("|---|---|---|---|")
    for s in sets:
        mine = [r for r in rows if r["tests"] == s]
        calling = sum(int(next(r for r in mine if r["function"] == f)["tests_calling_it"]) for f in functions)
        print(f"| {NAMES[s]} | {calling} | {sum(r['noticed'] == 'yes' for r in mine)} of {len(mine)} | {sum(r['noticed'] == 'no' and bool(r['effect_on_sample']) for r in mine)} |")

    print("\n| Function | " + " | ".join(NAMES[s] for s in sets) + " |")
    print("|---|" + "---|" * len(sets))
    for f in functions:
        cells = []
        for s in sets:
            mine = [r for r in rows if r["tests"] == s and r["function"] == f]
            cells.append(f"{sum(r['noticed'] == 'yes' for r in mine)} of {len(mine)}")
        print(f"| `{f}` | " + " | ".join(cells) + " |")

    print("\nMistakes that at least one set of tests did not notice:\n")
    print("| Function, line | Planted | Effect on the sample data | Not noticed by |")
    print("|---|---|---|---|")
    places = list(dict.fromkeys((r["function"], r["line"], r["mistake"], r["original"], r["planted"]) for r in rows))
    for p in places:
        same = [r for r in rows if (r["function"], r["line"], r["mistake"], r["original"], r["planted"]) == p]
        missed = [r for r in same if r["noticed"] == "no"]
        if missed:
            who = ", ".join(NAMES[r["tests"]].replace("written by ", "").replace("the package's own tests", "own tests") for r in missed)
            print(f"| `{p[0].split('.')[-1]}`, {p[1]} | `{p[3]}` → `{p[4]}` | {missed[0]['effect_on_sample'] or 'none'} | {who} |")


if __name__ == "__main__":
    main()
