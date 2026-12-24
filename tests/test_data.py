import io

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from wafer import eda  # noqa: E402
from wafer.data import clean_wm811k, load_secom, map_yield, parse_wafer_csv  # noqa: E402


def test_clean_wm811k_unwraps_labels_and_computes_yield(raw_wm811k):
    df = clean_wm811k(raw_wm811k)

    assert df["failure_type"].tolist()[:4] == ["Center", "Edge-Ring", "none", "Scratch"]
    assert (df.loc[4:, "failure_type"] == "unlabeled").all()
    assert df["is_labeled"].sum() == 4

    m = df.at[0, "wafer_map"]
    expected = 1 - (m == 2).sum() / (m > 0).sum()
    assert np.isclose(df.at[0, "die_yield"], expected)
    assert df["die_yield"].between(0, 1).all()
    assert (df["rows"] == df["wafer_map"].map(lambda a: a.shape[0])).all()


def test_wm811k_eda_helpers(raw_wm811k):
    df = clean_wm811k(raw_wm811k)
    summary = eda.label_summary(df)
    assert summary["count"].sum() == 4
    assert np.isclose(summary["share"].sum(), 1.0)

    by_type = eda.yield_by_failure_type(df).dropna(subset=["mean"])
    assert set(by_type.index) == {"Center", "Edge-Ring", "none", "Scratch"}

    eda.plot_wafer_grid(df, per_class=2)
    eda.plot_yield_by_type(df)


@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"], ids=["plain", "excel-utf8-bom"])
def test_parse_wafer_csv(bom):
    grid = parse_wafer_csv(io.BytesIO(bom + b"0,1,0\n1,2,1\n0,1,0\n"))
    assert grid.tolist() == [[0, 1, 0], [1, 2, 1], [0, 1, 0]]
    assert map_yield(grid) == pytest.approx(0.8)


@pytest.mark.parametrize("text", [b"0,1\n1,3\n", b"0,1,2\n", b"a,b\nc,d\n"])
def test_parse_wafer_csv_rejects_other_content(text):
    with pytest.raises(ValueError):
        parse_wafer_csv(io.BytesIO(text))


def test_map_yield_without_dies_is_none():
    assert map_yield(np.zeros((3, 3))) is None


def test_load_secom(secom_dir):
    X, meta = load_secom(secom_dir)
    assert X.shape == (40, 12)
    assert list(X.columns[:2]) == ["f000", "f001"]
    assert meta["fail"].sum() == 6
    assert pd.api.types.is_datetime64_any_dtype(meta["timestamp"])


def test_secom_eda_helpers(secom_dir):
    X, meta = load_secom(secom_dir)
    low = eda.low_information_features(X)
    assert "f003" in low["constant"]
    assert "f005" in low["mostly_missing"]

    pairs = eda.correlated_pairs(X, threshold=0.99)
    assert {"f006", "f007"} == set(pairs.iloc[0][["a", "b"]])

    prof = eda.missing_profile(X)
    assert prof.iloc[0] >= 1

    weekly = eda.fail_rate_over_time(meta)
    assert weekly["runs"].sum() == 40
