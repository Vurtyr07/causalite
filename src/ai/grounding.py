"""Check that numbers in model-written text come from calculated results."""

import json
import re
from collections.abc import Iterable

_NUMBER = re.compile(r"(?<![A-Za-z_])-?\d[\d,]*\.?\d*")


def _walk_numbers(value: object) -> Iterable[float]:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        yield float(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _walk_numbers(key)
            yield from _walk_numbers(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_numbers(item)
    elif isinstance(value, str):
        for token in _NUMBER.findall(value):
            parsed = _parse(token)
            if parsed is not None:
                yield parsed


def _parse(token: str) -> float | None:
    cleaned = token.replace(",", "").rstrip(".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _decimals(token: str) -> int:
    cleaned = token.replace(",", "").rstrip(".")
    return len(cleaned.split(".")[1]) if "." in cleaned else 0


def allowed_numbers(context: str | dict) -> list[float]:
    parsed = json.loads(context) if isinstance(context, str) else context
    numbers = set(_walk_numbers(parsed))
    # Derived but trivially checkable values: magnitudes of negative changes.
    numbers |= {abs(number) for number in numbers}
    return sorted(numbers)


def ungrounded_numbers(text: str, context: str | dict) -> list[str]:
    """Return numbers written in ``text`` that match nothing in ``context``.

    A number is grounded when it equals a context value after rounding to the
    precision it was written with (so 4.2 matches 4.2317 and 4 matches 4.2317
    only if 4.2317 rounds to it). Percent signs are ignored.
    """
    allowed = allowed_numbers(context)
    bad = []
    for token in _NUMBER.findall(text):
        value = _parse(token)
        if value is None:
            continue
        places = _decimals(token)
        tolerance = 0.5 * 10 ** (-places) + 1e-9
        if not any(abs(abs(value) - candidate) <= tolerance for candidate in allowed):
            bad.append(token.rstrip("."))
    return bad
