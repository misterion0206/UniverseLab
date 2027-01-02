"""Strict reading of public result tables. Every refusal names the case and the column."""
from math import isfinite
import re

WHOLE = re.compile(r"0|[1-9][0-9]*")
COSTS = ("observe_cpu_s", "verify_cpu_s", "elapsed_s")


def refuse(line, column, reason):
    raise ValueError(f"{line['key']}: {column}: {reason}: {line[column]!r}")


def whole(line, column, low, high=None):
    text = line[column]
    if not isinstance(text, str) or not WHOLE.fullmatch(text):
        refuse(line, column, "not a whole number")
    if not low <= int(text) <= (int(text) if high is None else high):
        refuse(line, column, "out of range")
    return int(text)


def number(line, column, high=float("inf")):
    try:
        value = float(line[column])
    except (TypeError, ValueError):
        refuse(line, column, "not a number")
    if not isfinite(value) or not 0 <= value <= high:
        refuse(line, column, "out of range")
    return value


def finished(line, evidence):
    """Whether this case counts. An unfinished one must not carry any measurement."""
    done = line["status"] == "done"
    if not done and line["status"] != "missing":
        refuse(line, "status", "unknown status")
    for column in ("observe_attempts", "verify_attempts"):
        whole(line, column, 1 if done else 0)
    for column in COSTS:
        number(line, column)
    if done:
        whole(line, "peak_bytes", 1)
        if not re.fullmatch("[0-9a-f]{64}", line["stream_sha256"] or ""):
            refuse(line, "stream_sha256", "not a SHA-256")
    else:
        for column in evidence:
            if line[column] != "":
                refuse(line, column, "an unfinished case carries a measurement")
    return done
