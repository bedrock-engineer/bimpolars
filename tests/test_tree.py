import polars as pl
import pytest

from bimpolars import level_ids, properties_series

TREE = pl.DataFrame(
    {
        "id": ["flight", "stair", "storey", "building", "solid"],
        "parent_id": ["stair", "storey", "building", None, None],
    }
).with_columns(properties_series([{}, {"name": "Stair"}, {"elevation": 0.0}, {}, {}]))


def test_the_level_is_the_nearest_row_with_an_elevation() -> None:
    levels = level_ids(TREE)
    assert levels.name == "level_id"
    assert levels.to_list() == ["storey", "storey", "storey", None, None]


def test_the_columns_are_optional() -> None:
    own = level_ids(TREE.drop("parent_id"))
    assert own.to_list() == [None, None, "storey", None, None]
    assert level_ids(TREE.drop("properties")).to_list() == [None] * 5
    assert level_ids(TREE.head(0)).to_list() == []


def test_a_tree_that_is_none_is_refused() -> None:
    with pytest.raises(ValueError, match="1 parents have none, such as 'building'"):
        level_ids(TREE.filter(pl.col("id") != "building"))
    with pytest.raises(ValueError, match="unique id"):
        level_ids(pl.concat([TREE, TREE]))
    circle = pl.DataFrame({"id": ["a", "b"], "parent_id": ["b", "a"]})
    circle = circle.with_columns(properties_series([{}, {}]))
    with pytest.raises(ValueError, match="circle"):
        level_ids(circle)
