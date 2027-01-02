"""The Columns page of the docs site lists the columns and fields that the dtypes have."""

import re
from pathlib import Path

import polars as pl
import pytest

import bimpolars as bim
from bimpolars.frame import MODEL_COLUMNS
from bimpolars.lightbim import KIND_DTYPE, QA_DTYPE
from bimpolars.properties import PROPERTY_VALUE_DTYPE

PAGE = Path(__file__).parent.parent / "docs/src/content/docs/reference/columns.md"


def _tables(section: str) -> list[list[tuple[str, str]]]:
    """The field and type of every row, for each table with fields under a heading."""
    text = PAGE.read_text(encoding="utf-8").split(f"\n## {section}\n")[1].split("\n## ")[0]
    tables = re.findall(r"^\| Field .*\n\|[-|]+\n((?:\|.*\n)+)", text + "\n", flags=re.MULTILINE)
    return [re.findall(r"^\| `(\w+)` \| `(.+?)` \|", rows, flags=re.MULTILINE) for rows in tables]


def _name(dtype: pl.DataType) -> str:
    """A dtype as the page writes it."""
    if isinstance(dtype, pl.List):
        return f"List({_name(dtype.inner)})"
    if isinstance(dtype, pl.Array):
        return f"Array({_name(dtype.inner)}, {dtype.size})"
    return str(dtype.base_type())


def test_the_page_lists_every_column() -> None:
    headings = re.findall(r"^## (\w+)$", PAGE.read_text(encoding="utf-8"), flags=re.MULTILINE)
    assert headings == [*MODEL_COLUMNS, "footprint", "geog", *bim.LIGHTBIM_COLUMNS]


@pytest.mark.parametrize(
    ("column", "dtypes"),
    [
        ("properties", [PROPERTY_VALUE_DTYPE]),
        ("native_geom", [bim.NATIVE_SHAPE_DTYPE]),
        ("mesh", [bim.MESH_DTYPE, bim.PRIMITIVE_DTYPE, bim.MATERIAL_DTYPE]),
        ("lightbim_kind", [KIND_DTYPE]),
        ("lightbim_qa", [QA_DTYPE]),
    ],
)
def test_the_page_lists_the_fields_of_a_column(column: str, dtypes: list[pl.Struct]) -> None:
    expected = [[(field.name, _name(field.dtype)) for field in dtype.fields] for dtype in dtypes]
    assert _tables(column) == expected
