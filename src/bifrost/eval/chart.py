"""Draw how often each model finds the hidden book, by how well-read that book is.

`make eval` writes the SVG from the same scores as the tables. It is put together by
hand because one small chart doesn't need a plotting library.
"""

from collections.abc import Sequence
from itertools import pairwise

import numpy as np

from bifrost.buckets import COLD_BELOW, EDGES, LABELS
from bifrost.eval.evaluate import TOP_K, slices
from bifrost.eval.metrics import recall
from bifrost.eval.report import Results

WIDTH, HEIGHT = 860, 430
# The edges of the plot. The space around it holds the titles and the labels.
LEFT, RIGHT, TOP, BOTTOM = 66, WIDTH - 64, 118, HEIGHT - 70
MARGIN = 26  # where the titles and the legend start

SURFACE, BAND, GRID = "#1a1410", "#241b15", "#3b3028"
INK, MUTED = "#e9dcc0", "#b5a78c"
FONT = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

# One fixed colour per model, so a new model never repaints the others. The set was
# checked against this background for contrast and for colour-blind readers.
COLOURS = {
    "Popularity": "#d0643a",
    "Item-kNN": "#4f8fd6",
    "Matrix factorization": "#bf9028",
    "Text": "#b56fc4",
    "Hybrid": "#35a383",
}


def _tag(name: str, text: str = "", **attributes: object) -> str:
    # Python names can't hold a dash, so font_size stands for font-size.
    pairs = [f'{key.replace("_", "-")}="{v}"' for key, v in attributes.items()]
    return f"<{name} {' '.join(pairs)}>{text}</{name}>"


def _text(x: float, y: float, words: str, **style: object) -> str:
    style = {"fill": MUTED, "font_size": 12} | style
    return _tag("text", words, x=round(x, 1), y=round(y, 1), **style)


def _x(group: float) -> float:
    return round(LEFT + group * (RIGHT - LEFT) / (len(LABELS) - 1), 1)


def _y(value: float, top: float) -> float:
    return round(BOTTOM - value / top * (BOTTOM - TOP), 1)


def _recall_by_group(results: Results) -> dict[str, np.ndarray]:
    masks = [slices(results.data)[label] for label in LABELS]
    return {
        e.model: np.array(
            [recall(e.ranks)[m].mean() if m.any() else np.nan for m in masks]
        )
        for e in results.evaluations
    }


def _titles() -> list[str]:
    title = f"How often the hidden book is in the top {TOP_K}"
    subtitle = "Discovery test: only books outside the series a reader has started"
    below = "Readers the hidden book has in the training data"
    middle = (LEFT + RIGHT) / 2
    return [
        _tag("rect", width=WIDTH, height=HEIGHT, rx=10, fill=SURFACE),
        _text(MARGIN, 36, title, fill=INK, font_size=19, font_weight=600),
        _text(MARGIN, 58, subtitle, font_size=13),
        _text(middle, HEIGHT - 18, below, font_size=13, text_anchor="middle"),
    ]


def _axes(top: float) -> list[str]:
    cold = _x(EDGES.index(COLD_BELOW) - 0.5)  # halfway to the first group that isn't
    size = {"width": round(cold - LEFT, 1), "height": BOTTOM - TOP}
    parts = [
        _tag("rect", x=LEFT, y=TOP, fill=BAND, **size),
        _text(LEFT + 10, TOP + 20, "cold books"),
    ]
    step = 0.05 if top <= 0.3 else 0.1
    for tick in np.arange(0, top + step / 2, step):
        y = _y(tick, top)
        parts.append(_tag("path", d=f"M{LEFT} {y}H{RIGHT}", stroke=GRID))
        parts.append(_text(LEFT - 10, y + 4, f"{tick:.0%}", text_anchor="end"))
    for group, label in enumerate(LABELS):
        parts.append(_text(_x(group), BOTTOM + 22, label, text_anchor="middle"))
    return parts


def _legend(models: Sequence[str]) -> list[str]:
    parts, x = [], MARGIN
    for model in models:
        line = {"stroke": COLOURS[model], "stroke_width": 2}
        parts.append(_tag("path", d=f"M{x} 85h20", **line))
        parts.append(_tag("circle", cx=x + 10, cy=85, r=4, fill=COLOURS[model]))
        parts.append(_text(x + 28, 89.5, model, fill=INK, font_size=13))
        x += 54 + 7.5 * len(model)  # a letter is about 7.5 units wide
    return parts


def _line(colour: str, values: np.ndarray, top: float) -> list[str]:
    # A group nobody is in has no value, so it gets no point.
    points = [(_x(i), _y(values[i], top)) for i in np.flatnonzero(~np.isnan(values))]
    path = "M" + "L".join(f"{x} {y}" for x, y in points)
    parts = [_tag("path", d=path, stroke=colour, stroke_width=2, fill="none")]
    ring = {"fill": colour, "stroke": SURFACE, "stroke_width": 2}
    return parts + [_tag("circle", cx=x, cy=y, r=5, **ring) for x, y in points]


def _end_values(lines: Sequence[np.ndarray], top: float) -> list[str]:
    last = sorted(v[-1] for v in lines if not np.isnan(v[-1]))
    heights = [_y(value, top) for value in last]
    # Overlapping numbers can't be read. The report's tables have them all anyway.
    if any(lower - upper < 15 for lower, upper in pairwise(heights)):
        return []
    return [
        _text(RIGHT + 12, y + 4.5, f"{value:.0%}", fill=INK, font_size=13)
        for value, y in zip(last, heights, strict=True)
    ]


def render_chart(results: Results) -> str:
    """Return the chart as an SVG document."""
    lines = _recall_by_group(results)
    # The next multiple of 10% above the highest point keeps the ticks round.
    top = (np.floor(np.nanmax(list(lines.values())) * 10) + 1) / 10
    parts = [*_titles(), *_axes(top), *_legend(list(lines))]
    for model, values in lines.items():
        parts += _line(COLOURS[model], values, top)
    parts += _end_values(list(lines.values()), top)
    return _tag(
        "svg",
        "\n" + "\n".join(parts) + "\n",
        xmlns="http://www.w3.org/2000/svg",
        viewBox=f"0 0 {WIDTH} {HEIGHT}",
        role="img",
        aria_label=f"How often each model puts the hidden book in its top {TOP_K}",
        font_family=FONT,
    )
