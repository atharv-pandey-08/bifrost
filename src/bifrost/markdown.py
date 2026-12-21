"""Small helpers for the Markdown reports."""

from collections.abc import Sequence


def _cell(value: object) -> str:
    return f"{value:,}" if isinstance(value, int) else str(value)


def share(part: int, whole: int) -> str:
    """A count with its percentage, like 1,801 (1.5%)."""
    return f"{part:,} ({part / whole:.1%})" if whole else f"{part:,}"


def table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """A Markdown table with text in the first column and numbers in the others."""
    align = ["---"] + ["---:"] * (len(header) - 1)
    lines = [header, align, *rows]
    return "\n".join("| " + " | ".join(map(_cell, line)) + " |" for line in lines)
