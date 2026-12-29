"""The tree of a model: what each element is part of, in the ``parent_id`` column.

``parent_id`` is optional and holds the ``id`` of the row an element is directly part of: a stair
flight points to its stair, the stair to its storey, the storey to its building. A row without a
parent has a null. ``level_ids`` walks up that tree to the storey.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from bimpolars.properties import ELEVATION_KEY, PROPERTIES_COLUMN, PROPERTIES_DTYPE, prop

PARENT_COLUMN = "parent_id"
"""The name of the column with the ``id`` of the row an element is directly part of."""


def level_ids(bimdf: pl.DataFrame) -> pl.Series:
    """The storey or level of every row: the nearest row up the tree with an elevation.

    The walk starts at the row itself, so a storey is its own level, and goes up ``parent_id``. It
    gives ``bimdf.with_columns(bim.level_ids(bimdf))`` the level of a stair flight, whose parent
    is the stair. A row with the property ``elevation`` is a level.

    Args:
        bimdf (pl.DataFrame): A BIM DataFrame. Without a ``parent_id`` column only the levels
            themselves have one, and without a ``properties`` column no row has.

    Returns:
        pl.Series: The ``id`` of the level of every row, named ``level_id``, null for a row with
        none.

    Raises:
        ValueError: If ``id`` is missing or not unique.
        ValueError: If a row's ``parent_id`` has no row in the frame.
        ValueError: If the parents go round in a circle.
    """
    name = "level_id"
    if "id" not in bimdf.columns or bimdf["id"].n_unique() != len(bimdf):
        raise ValueError("the levels need a unique id per row")
    if bimdf.schema.get(PROPERTIES_COLUMN) != PROPERTIES_DTYPE:
        return pl.Series(name, [None] * len(bimdf), dtype=pl.String)
    ids = bimdf["id"]
    levels = bimdf.select(prop(ELEVATION_KEY, "number").is_not_null()).to_series().to_numpy()
    at = np.arange(len(bimdf))
    parents = parent_rows(bimdf)
    # every pass moves the rows that are not at a level yet one parent up
    for _ in range(len(bimdf) + 1):
        moving = (at >= 0) & ~levels[at]
        if not moving.any():
            break
        at[moving] = parents[at[moving]]
    else:
        raise ValueError("the parents in parent_id go round in a circle")
    return ids.gather(pl.Series(at).replace(-1, None).cast(pl.UInt32)).alias(name)


def parent_rows(bimdf: pl.DataFrame) -> np.ndarray:
    """The position of the parent of every row, -1 for a row without one.

    Args:
        bimdf (pl.DataFrame): A DataFrame with a unique ``id`` and perhaps a ``parent_id``.

    Returns:
        np.ndarray: One int64 per row.

    Raises:
        ValueError: If a row's ``parent_id`` has no row in the frame.
    """
    if PARENT_COLUMN not in bimdf.columns:
        return np.full(len(bimdf), -1, dtype=np.int64)
    positions = bimdf.select(pl.col("id").cast(pl.String)).with_row_index("parent_row")
    found = bimdf.select(pl.col(PARENT_COLUMN).cast(pl.String)).join(
        positions, left_on=PARENT_COLUMN, right_on="id", how="left", maintain_order="left"
    )
    lost = found.filter(pl.col(PARENT_COLUMN).is_not_null() & pl.col("parent_row").is_null())
    if not lost.is_empty():
        parents = lost[PARENT_COLUMN].unique(maintain_order=True)
        raise ValueError(
            f"the row of every parent is needed, but {len(parents)} parents have none, such as "
            f"{parents[0]!r}: keep the rows that others are part of (the storeys, a stair) when "
            "filtering the elements"
        )
    rows: np.ndarray = found["parent_row"].cast(pl.Int64).fill_null(-1).to_numpy()
    return rows
