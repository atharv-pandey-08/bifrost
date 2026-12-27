"""Tests for bifrost.eval.chart: the drawing holds the right models and numbers."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy import sparse

from bifrost.dataset import Dataset
from bifrost.eval import run
from bifrost.eval.chart import COLOURS, render_chart
from bifrost.eval.evaluate import Evaluation
from bifrost.eval.report import Results

SVG = "{http://www.w3.org/2000/svg}"


def _results(**ranks: list[int]) -> Results:
    # Four readers. Two hidden books have 50 readers and two have 20,000.
    data = Dataset(
        work_ids=np.array(["a", "b"]),
        readers=np.array([20_000, 50]),
        train=sparse.csr_array((4, 2), dtype=np.float32),
        series=sparse.csr_array((2, 1), dtype=np.float32),
        users=np.arange(4),
        held_out=np.array([1, 1, 0, 0]),
        clean=np.ones(4, dtype=bool),
        skip_started=True,
    )
    names = {"knn": "Item-kNN", "popular": "Popularity"}
    found = [Evaluation(names[k], np.array(r), 0.5, 3.0) for k, r in ranks.items()]
    return Results(data, found)


def _words(svg: str) -> list[str]:
    return [node.text for node in ET.fromstring(svg).iter(f"{SVG}text")]


def test_every_model_has_a_line_a_name_and_an_end_value() -> None:
    # Item-kNN finds both popular books, and popularity finds one of the two.
    svg = render_chart(_results(knn=[0, 3, 1, 2], popular=[0, 0, 0, 9]))
    words = _words(svg)
    assert {"Item-kNN", "Popularity", "100%", "50%"} <= set(words)
    drawn = [p.get("stroke") for p in ET.fromstring(svg).iter(f"{SVG}path")]
    for model in ("Item-kNN", "Popularity"):
        assert drawn.count(COLOURS[model]) == 2  # one in the legend, one in the plot


def test_groups_without_readers_get_no_point() -> None:
    svg = render_chart(_results(knn=[0, 3, 1, 2]))
    points = [c for c in ET.fromstring(svg).iter(f"{SVG}circle") if c.get("r") == "5"]
    assert len(points) == 2  # only the 20–99 and 10,000+ groups have readers
    # Half of the first group is found and all of the second. A higher share is drawn
    # further up, which is a smaller y.
    assert float(points[0].get("cy")) > float(points[1].get("cy"))
    assert "nan" not in svg


def test_end_values_that_would_overlap_are_left_out() -> None:
    svg = render_chart(_results(knn=[0, 3, 1, 2], popular=[0, 0, 4, 9]))
    assert _words(svg).count("100%") == 1  # the axis label, not two stacked numbers


@pytest.mark.parametrize("model", run.MODELS)
def test_every_model_has_its_own_colour(model: type) -> None:
    assert model.name in COLOURS
    assert len(set(COLOURS.values())) == len(COLOURS)
