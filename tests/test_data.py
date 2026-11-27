import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.data.loader as loader_module
from src.causal.graph_builder import build_assumption_graph, graph_from_edges
from src.data.loader import available_sample_files, load_csv, load_sample_csv, load_table
from src.data.preprocessing import (
    clean_dataset,
    detect_identifier_columns,
    eligible_numeric_columns,
    numeric_categorical_columns,
)
from src.data.summary import column_statistics


def test_missing_value_cleaning():
    data = pd.DataFrame({"A": [1.0, None, 3.0], "B": ["x", None, "z"]})
    cleaned, report = clean_dataset(data)
    assert cleaned.isna().sum().sum() == 0
    assert report.shape[0] == 2


def test_cleaning_rejects_all_missing_numeric_columns_without_fabrication():
    with pytest.raises(ValueError, match="no observed values"):
        clean_dataset(pd.DataFrame({"score": [np.nan, np.nan]}))


def test_csv_loading_from_path():
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as file:
        pd.DataFrame({"A": [1, 2]}).to_csv(file.name, index=False)
        path = Path(file.name)
    try:
        assert load_csv(path).shape == (2, 1)
    finally:
        path.unlink()


def test_csv_loading_from_uploaded_file():
    source = io.BytesIO(b"score,label\n1.5,pass\n2.5,pass\n")
    source.name = "uploaded.csv"
    loaded = load_csv(source)
    assert loaded.shape == (2, 2)
    assert numeric_categorical_columns(loaded) == (["score"], ["label"])


def test_excel_upload_and_windows_encoded_csv():
    frame = pd.DataFrame({"Revenue": [1.0, 2.0], "Region": ["A", "B"]})
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False)
    buffer.seek(0)
    buffer.name = "sales.xlsx"
    pd.testing.assert_frame_equal(load_table(buffer), frame, check_dtype=False)

    latin = io.BytesIO("Café,Units\nA,1\nB,2\n".encode("latin-1"))
    latin.name = "export.csv"
    assert list(load_table(latin).columns) == ["Café", "Units"]


def test_loader_rejects_unsupported_files_and_duplicates():
    with pytest.raises(ValueError):
        load_csv("not-a-file.txt")
    source = io.BytesIO(b"a,a\n1,2\n")
    source.name = "dup.csv"
    with pytest.raises(ValueError, match="duplicate"):
        load_table(source)
    empty = io.BytesIO(b"a,b\n")
    empty.name = "empty.csv"
    with pytest.raises(ValueError):
        load_table(empty)


def test_sample_files_load_and_paths_are_confined():
    names = {path.name for path in available_sample_files()}
    assert {"synthetic_business.csv", "advertising.csv"} <= names
    assert not load_sample_csv("advertising.csv").empty
    with pytest.raises(ValueError, match="directly in data/sample"):
        load_sample_csv("../advertising.csv")
    with pytest.raises(ValueError, match="directly in data/sample"):
        load_sample_csv("sub/advertising.csv")


def test_missing_sample_reports_its_path(tmp_path, monkeypatch):
    monkeypatch.setattr(loader_module, "SAMPLE_DATA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="File not found"):
        load_sample_csv("advertising.csv")


def test_identifier_detection_preserves_measurement_variables():
    rows = 200
    data = pd.DataFrame(
        {
            "order_id": np.arange(1, rows + 1),
            "ad_spend": np.linspace(60.0, 100.0, rows),
            "discount": np.linspace(0.5, 8.0, rows),
            "prior_sales": np.random.default_rng(42).permutation(np.arange(rows)),
        }
    )
    identifiers = detect_identifier_columns(data)
    assert "order_id" in identifiers
    assert eligible_numeric_columns(data) == ["ad_spend", "discount", "prior_sales"]


def test_advertising_starter_graph_has_the_expected_assumed_edges():
    cleaned, _ = clean_dataset(load_sample_csv("advertising.csv"))
    graph = build_assumption_graph(eligible_numeric_columns(cleaned), "Sales")
    assert graph.has_edge("TV", "Sales") and graph.has_edge("Newspaper", "Sales")


def test_graph_from_edges_drops_cycles_unknowns_and_self_loops():
    graph, message = graph_from_edges(
        ["A", "B", "C"],
        [("A", "B"), ("B", "C"), ("C", "A"), ("A", "Z"), ("B", "B")],
    )
    assert set(graph.edges) == {("A", "B"), ("B", "C")}
    assert "cycle" in message and "A -> Z" in message


def test_column_statistics_ignore_non_finite_values():
    stats = column_statistics(pd.DataFrame({"x": [1.0, 3.0, np.nan]}), ["x"])
    assert stats == {"x": {"mean": 2.0, "min": 1.0, "max": 3.0}}
