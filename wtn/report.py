"""Writes the outcome in plain words, for the person who reviews the code."""

from __future__ import annotations

from .runner import Result


def as_text(result: Result) -> str:
    planted, missed = len(result.findings), [f for f in result.findings if not f.noticed]
    lines = [f"{result.function}(): {planted} mistakes planted, {result.noticed} noticed, {len(missed)} not noticed."]
    if not result.tests_reaching:
        lines.append("No passing test calls this function, so no mistake can be noticed.")
    else:
        lines.append(f"{result.tests_reaching} passing tests call this function.")
    visible = [f for f in missed if f.example or not result.had_sample]
    hidden = [f for f in missed if result.had_sample and not f.example]
    for i, f in enumerate(visible, 1):
        t = f.planted.text
        lines += ["", f"Not noticed ({i} of {len(visible)}), line {f.planted.line}: {t['title']}.",
                  f"  Planted:  {f.planted.before}  ->  {f.planted.after}"]
        if f.example:
            lines.append(f"  On your sample data: {f.example}.")
        lines += [f"  What a reader would see: {t['seen']}", f"  A check that would notice it: {t['check']}"]
    if hidden:
        lines += ["", "Your sample data do not show these cases. Look at them by hand:"]
        lines += [f"  line {f.planted.line}: {f.planted.text['title']}  ({f.planted.before}  ->  {f.planted.after})" for f in hidden]
    lines += ["", "This does not say that the code is correct. It says what the tests would miss."]
    return "\n".join(lines)
