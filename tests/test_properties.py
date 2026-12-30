import polars as pl
import pytest

from bimpolars import PROPERTIES_DTYPE, prop, properties_series, unnest_properties
from bimpolars.properties import layout_4_properties, property_rows


def plain(series: pl.Series) -> list[dict[str, object]]:
    """Per row, every property as its one value."""
    return [
        {key: next(v for v in fields.values() if v is not None) for key, fields in row.items()}
        for row in series.to_list()
    ]


def frame(*rows: dict[str, object]) -> pl.DataFrame:
    ids = pl.Series("id", [str(index) for index in range(len(rows))], dtype=pl.String)
    last = pl.Series("last", range(len(rows)), dtype=pl.Int64)
    return pl.DataFrame([ids, properties_series(rows), last])


def test_a_row_holds_the_properties_it_has() -> None:
    series = properties_series(
        [
            {"name": "Wall", "Pset_A": {"flag": True, "count": 1, "ratio": 0.5, "none": None}},
            {},
            {"Qto": {"Area": 1.5}},
        ]
    )
    assert series.name == "properties"
    assert series.dtype == PROPERTIES_DTYPE
    assert series.to_list()[0]["Pset_A.flag"] == {"number": None, "boolean": True, "text": None}
    assert plain(series) == [
        {"name": "Wall", "Pset_A.flag": True, "Pset_A.count": 1.0, "Pset_A.ratio": 0.5},
        {},
        {"Qto.Area": 1.5},
    ]


def test_values_that_are_no_scalar_or_too_big_become_text() -> None:
    series = properties_series([{"P": {"list": [1, "a"], "deep": {"er": 2}, "big": 2**60}}])
    assert plain(series) == [{"P.list": '[1, "a"]', "P.deep.er": 2.0, "P.big": str(2**60)}]


def test_no_properties_have_the_same_dtype() -> None:
    assert properties_series([]).dtype == PROPERTIES_DTYPE
    assert properties_series([{}, {"Empty": {}}]).to_list() == [{}, {}]
    assert properties_series([{"a": 1}], name="psets").name == "psets"


def test_prop_reads_one_kind_of_value() -> None:
    bimdf = frame({"P": {"a": 1}}, {"P": {"a": "one"}}, {})
    read = bimdf.select(prop("P.a", "number"), text=prop("P.a", "text"), no=prop("P.b", "boolean"))
    assert read.to_dict(as_series=False) == {
        "P.a": [1.0, None, None],
        "text": [None, "one", None],
        "no": [None, None, None],
    }


def test_unnest_gives_every_property_a_column() -> None:
    bimdf = frame(
        {"P": {"n": 1, "b": True, "mixed": 2}},
        {"P": {"b": False, "mixed": "x", "s": "y"}},
        {"P": {"mixed": True}},
        {"P": {"mixed": 0.5}},
    )
    layer = unnest_properties(bimdf)
    assert dict(layer.schema) == {
        "id": pl.String,
        "P.n": pl.Float64,
        "P.b": pl.Boolean,
        "P.mixed": pl.String,
        "P.s": pl.String,
        "last": pl.Int64,
    }
    assert layer["P.n"].to_list() == [1.0, None, None, None]
    assert layer["P.b"].to_list() == [True, False, None, None]
    assert layer["P.mixed"].to_list() == ["2", "x", "true", "0.5"]
    assert unnest_properties(bimdf, ["P.s", "P.n"]).columns == ["id", "P.s", "P.n", "last"]
    # only the properties the rows have
    assert unnest_properties(bimdf.head(1)).columns == ["id", "P.n", "P.b", "P.mixed", "last"]
    assert unnest_properties(bimdf.head(0)).columns == ["id", "last"]


def test_unnest_refuses_what_it_cannot_do() -> None:
    bimdf = frame({"id": "mine"}, {"P": {"a": 1}})
    with pytest.raises(ValueError, match=r"no row has the property 'P\.b'"):
        unnest_properties(bimdf, ["P.a", "P.b"])
    with pytest.raises(ValueError, match="'id' has the name of another column"):
        unnest_properties(bimdf)
    with pytest.raises(ValueError, match="no properties column"):
        unnest_properties(bimdf.drop("properties"))


def test_null_maps_have_no_values() -> None:
    series = pl.Series("properties", [None, {"a": {"number": 1.0}}], dtype=PROPERTIES_DTYPE)
    assert property_rows(series)["row"].to_list() == [1]


def test_the_struct_of_layout_4_becomes_a_map() -> None:
    dtype = pl.Struct(
        {
            "A": pl.Struct({"n": pl.Int64, "b": pl.Boolean, "l": pl.List(pl.Int64)}),
            "B": pl.Struct({"s": pl.String}),
        }
    )
    rows = [{"A": {"n": 1, "b": None, "l": [1, 2]}, "B": None}, None, {"A": None, "B": {"s": "x"}}]
    series = layout_4_properties(
        pl.Series("properties", rows, dtype=dtype),
        pl.DataFrame({"name": ["w", None, None], "elevation": [None, 3.0, None]}),
    )
    assert plain(series) == [
        {"name": "w", "A.n": 1.0, "A.l": "[1, 2]"},
        {"elevation": 3.0},
        {"B.s": "x"},
    ]
    empty = layout_4_properties(
        pl.Series("properties", [None, None], dtype=pl.Null), pl.DataFrame()
    )
    assert empty.dtype == PROPERTIES_DTYPE and plain(empty) == [{}, {}]
