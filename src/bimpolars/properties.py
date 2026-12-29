"""The properties of the elements: one ``polars.Map`` column with what each element has.

Every reader has the same problem: each element carries named sets of properties (IFC
property and quantity sets, Speckle property groups), a model has thousands of different ones,
and an element has a few dozen of them. ``properties_series`` keeps them in one column, as a Map
that holds only the properties a row has. ``prop`` reads one property as an expression, and
``unnest_properties`` gives every property a column of its own, for a table of one kind of
element, such as the walls.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import polars as pl

ATTRIBUTES_PSET = "attributes"
"""The property set a reader fills with an entity's own attributes that name its kind: for
IFC, ``PredefinedType`` (the element's or its type's, ``ObjectType`` when USERDEFINED)."""

NAME_KEY = "name"
"""The key under which the readers keep an element's name."""

ELEVATION_KEY = "elevation"
"""The property with the level of a storey, as the source gives it, in its length unit.

``bimpolars.level_ids`` knows a storey or level by it."""

PROPERTIES_COLUMN = "properties"
"""The name of the properties column."""

PROPERTY_VALUE_DTYPE = pl.Struct({"number": pl.Float64, "boolean": pl.Boolean, "text": pl.String})
"""The value of one property: one of the three fields is filled, by the kind of the value.

A Map has one dtype for all its values, and properties are numbers, booleans and texts, so each
kind has its field. Integers are numbers too, and a list is the text of its JSON.
"""

PROPERTIES_DTYPE = pl.Map(pl.Categorical, PROPERTY_VALUE_DTYPE)
"""The ``properties`` column: the properties of a row by name.

The key is the property set and the property's name with a dot between them,
``BaseQuantities.NetVolume``, or the name alone for a property in no set, such as ``name``.
"""

type PropertyKind = Literal["number", "boolean", "text"]
"""The fields of ``PROPERTY_VALUE_DTYPE``."""


def properties_series(
    rows: Sequence[Mapping[str, Any]], name: str = PROPERTIES_COLUMN
) -> pl.Series:
    """Builds a ``properties`` column from the properties of every row.

    A nested mapping is a property set: its name and the names in it are joined with a dot, at any
    depth, so ``{"Pset_WallCommon": {"LoadBearing": True}}`` gives the key
    ``Pset_WallCommon.LoadBearing``. A bool goes in the value's field ``boolean``, an int or a
    float in ``number`` and a str in ``text``. A list becomes the text of its JSON, and so does
    anything else that is neither. An integer that a Float64 cannot hold exactly is kept as text.
    A property without a value (None) is left out.

    The column holds the properties the rows have and nothing for those they lack, so it costs
    memory for the values only, whatever the number of different properties. A row without
    properties has an empty Map.

    Args:
        rows (Sequence[Mapping[str, Any]]): Per row, its properties by name and its property sets
            by name, each a mapping of property name to value.
        name (str): The column name.

    Returns:
        pl.Series: A Series of ``len(rows)`` Maps, of the dtype ``PROPERTIES_DTYPE``.
    """
    positions: list[int] = []
    keys: list[str] = []
    numbers: list[float | None] = []
    booleans: list[bool | None] = []
    texts: list[str | None] = []
    for position, row in enumerate(rows):
        for key, value in _flat(row):
            number, boolean, text = _fields(value)
            positions.append(position)
            keys.append(key)
            numbers.append(number)
            booleans.append(boolean)
            texts.append(text)
    long = pl.DataFrame(
        [
            pl.Series("row", positions, dtype=pl.UInt32),
            pl.Series("key", keys, dtype=pl.Categorical),
            pl.Series("number", numbers, dtype=pl.Float64),
            pl.Series("boolean", booleans, dtype=pl.Boolean),
            pl.Series("text", texts, dtype=pl.String),
        ]
    )
    return _maps(long, len(rows)).alias(name)


def prop(name: str, kind: PropertyKind) -> pl.Expr:
    """The values of one property, as an expression on a BIM DataFrame.

    It is short for ``pl.col("properties").map.get(name).struct.field(kind)``, named after the
    property: ``bimdf.select("id", bim.prop("BaseQuantities.NetVolume", "number"))``.

    Args:
        name (str): The property's key, such as ``BaseQuantities.NetVolume`` or ``name``.
        kind (PropertyKind): Which kind of value to read: ``"number"``, ``"boolean"`` or
            ``"text"``.

    Returns:
        pl.Expr: A Float64, Boolean or String expression, null for a row that does not have the
        property and for one whose value is of another kind.
    """
    return pl.col(PROPERTIES_COLUMN).map.get(name).struct.field(kind).alias(name)


def unnest_properties(bimdf: pl.DataFrame, names: Iterable[str] | None = None) -> pl.DataFrame:
    """Gives every property a column of its own, in place of the ``properties`` column.

    The result is a plain table with a column per property, as a GIS layer is. That fits rows of
    one kind, so filter first: the walls of a model share their properties, and all its elements
    together can have tens of thousands of different ones. Give ``names`` to take only a few.

    A property whose values are all numbers becomes a Float64 column, all booleans a Boolean one,
    and any other a String one with the text of every value.

    Args:
        bimdf (pl.DataFrame): A BIM DataFrame, or any DataFrame with a ``properties`` column.
        names (Iterable[str] | None): The properties to take, in this order. By default every
            property the rows have, in the order in which the rows first give them.

    Returns:
        pl.DataFrame: The DataFrame with the new columns where ``properties`` was.

    Raises:
        ValueError: If the DataFrame has no ``properties`` column of ``PROPERTIES_DTYPE``.
        ValueError: If no row has one of the ``names``.
        ValueError: If a property has the name of another column.
    """
    if bimdf.schema.get(PROPERTIES_COLUMN) != PROPERTIES_DTYPE:
        raise ValueError("the frame has no properties column of bimpolars.PROPERTIES_DTYPE")
    long = property_rows(bimdf[PROPERTIES_COLUMN])
    kinds = long.group_by("key", maintain_order=True).agg(
        number=pl.col("number").is_not_null().all(),
        boolean=pl.col("boolean").is_not_null().all(),
    )
    found = {
        key: "number" if number else "boolean" if boolean else "text"
        for key, number, boolean in kinds.iter_rows()
    }
    taken = list(found) if names is None else list(dict.fromkeys(names))
    absent = [key for key in taken if key not in found]
    if absent:
        raise ValueError(f"no row has the property {absent[0]!r}")
    others = [column for column in bimdf.columns if column != PROPERTIES_COLUMN]
    taken_names = set(others)
    clash = [key for key in taken if key in taken_names]
    if clash:
        raise ValueError(f"the property {clash[0]!r} has the name of another column: rename that")
    columns = _columns(long, {key: found[key] for key in taken}, len(bimdf))
    index = bimdf.get_column_index(PROPERTIES_COLUMN)
    kept = bimdf.drop(PROPERTIES_COLUMN).get_columns()
    return pl.DataFrame([*kept[:index], *columns, *kept[index:]])


def property_rows(properties: pl.Series) -> pl.DataFrame:
    """The values of a ``properties`` column, one row per value.

    Args:
        properties (pl.Series): A Series of ``PROPERTIES_DTYPE``.

    Returns:
        pl.DataFrame: The columns ``row`` (the position in the Series, UInt32), ``key``
        (Categorical), ``number``, ``boolean`` and ``text``, in the order of the rows and of the
        properties in each.
    """
    entries = pl.DataFrame({"entry": properties.map.entries()}).with_row_index("row")
    return (
        entries.explode("entry")
        .filter(pl.col("entry").is_not_null())
        .select(
            pl.col("row").cast(pl.UInt32),
            pl.col("entry").struct.field("key"),
            *(
                pl.col("entry").struct.field("value").struct.field(field)
                for field in ("number", "boolean", "text")
            ),
        )
    )


def layout_4_properties(properties: pl.Series, own: pl.DataFrame) -> pl.Series:
    """Turns a ``properties`` column of Parquet layouts 1 to 4 into ``PROPERTIES_DTYPE``.

    Up to layout 4 the column was a Struct with a Struct per property set, or Null without any,
    and the name of an element and the elevation of a storey were columns.

    Args:
        properties (pl.Series): The Struct column, or a Null one.
        own (pl.DataFrame): The ``name`` and ``elevation`` columns, those of them the frame has.

    Returns:
        pl.Series: The Maps, with the columns of ``own`` under their names.
    """
    parts = [_long_values(column.name, column) for column in own if column.dtype != pl.Null]
    if isinstance(properties.dtype, pl.Struct):
        for pset in properties.struct.fields:
            values = properties.struct.field(pset)
            if not isinstance(values.dtype, pl.Struct):
                parts.append(_long_values(pset, values))
                continue
            parts.extend(
                _long_values(f"{pset}.{key}", values.struct.field(key))
                for key in values.struct.fields
            )
    long = pl.concat(parts) if parts else _EMPTY_LONG
    long = long.with_columns(pl.col("key").cast(pl.Categorical))
    return _maps(long.sort("row", maintain_order=True), len(properties)).alias(PROPERTIES_COLUMN)


_EMPTY_LONG = pl.DataFrame(
    schema={
        "row": pl.UInt32,
        "key": pl.String,
        "number": pl.Float64,
        "boolean": pl.Boolean,
        "text": pl.String,
    }
)


def _long_values(key: str, values: pl.Series) -> pl.DataFrame:
    """The values of one property over all rows as ``property_rows`` gives them, nulls left out."""
    present = pl.DataFrame({"value": values}).with_row_index("row").drop_nulls("value")
    column = present["value"]
    number = boolean = text = None
    if column.dtype == pl.Boolean:
        boolean = column
    elif column.dtype.is_numeric():
        number = column.cast(pl.Float64)
    elif isinstance(column.dtype, pl.List):
        text = pl.Series([json.dumps(value) for value in column.to_list()], dtype=pl.String)
    else:
        text = column.cast(pl.String)
    fields = {"number": number, "boolean": boolean, "text": text}
    return pl.DataFrame(
        [
            present["row"].cast(pl.UInt32),
            pl.repeat(key, len(present), dtype=pl.String, eager=True).alias("key"),
            *(
                pl.repeat(None, len(present), dtype=_EMPTY_LONG.schema[field], eager=True).alias(
                    field
                )
                if series is None
                else series.alias(field)
                for field, series in fields.items()
            ),
        ]
    )


def _maps(long: pl.DataFrame, rows: int) -> pl.Series:
    """The Maps of ``rows`` rows from their values, sorted by row; empty for a row without any."""
    grouped = long.group_by("row", maintain_order=True).agg(
        entry=pl.struct("key", value=pl.struct("number", "boolean", "text"))
    )
    entry = pl.List(pl.Struct({"key": pl.Categorical, "value": PROPERTY_VALUE_DTYPE}))
    return (
        pl.DataFrame({"row": pl.arange(0, rows, dtype=pl.UInt32, eager=True)})
        .join(grouped, on="row", how="left", maintain_order="left")
        .select(pl.col("entry").fill_null(pl.lit([], dtype=entry)).list.to_map())
        .to_series()
    )


def _columns(long: pl.DataFrame, kinds: Mapping[str, str], rows: int) -> list[pl.Series]:
    """One column of ``rows`` values per property of ``kinds``, from the values of ``long``."""
    text = pl.coalesce(
        "text",
        pl.col("boolean").cast(pl.String),
        # a whole number without the .0 that the Float64 adds
        pl.when(pl.col("number") == pl.col("number").round())
        .then(pl.col("number").cast(pl.Int64, strict=False).cast(pl.String))
        .otherwise(pl.col("number").cast(pl.String)),
        pl.col("number").cast(pl.String),
    )
    wanted = long.with_columns(pl.col("key").cast(pl.String)).filter(
        pl.col("key").is_in(list(kinds))
    )
    parts = wanted.with_columns(text=text).partition_by("key", as_dict=True)
    columns = []
    for key, kind in kinds.items():
        part = parts[(key,)]
        lookup = np.full(rows, -1, dtype=np.int64)
        lookup[part["row"].to_numpy()] = np.arange(len(part))
        gather = pl.Series(lookup).replace(-1, None).cast(pl.UInt32)
        columns.append(part[kind].gather(gather).alias(key))
    return columns


def _flat(values: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """The properties of a row with their dotted keys, those without a value left out."""
    for key, value in values.items():
        if isinstance(value, Mapping):
            yield from _flat(value, f"{prefix}{key}.")
        elif value is not None:
            yield f"{prefix}{key}", value


def _fields(value: object) -> tuple[float | None, bool | None, str | None]:
    """A value as the ``number``, ``boolean`` and ``text`` of ``PROPERTY_VALUE_DTYPE``."""
    if isinstance(value, bool):
        return None, value, None
    if isinstance(value, str):
        return None, None, value
    if isinstance(value, float):
        return value, None, None
    if isinstance(value, int):
        if abs(value) <= 2**53:
            return float(value), None, None
        return None, None, str(value)
    if isinstance(value, list | tuple):
        return None, None, json.dumps(value, default=str)
    return None, None, str(value)
