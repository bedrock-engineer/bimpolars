"""Meshes from other tools: every field of the geomesh spec, and fields it does not have yet.

https://bedrock-engineer.github.io/geomesh/spec/
"""

import json
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest

import bimpolars as bim
from bimpolars import MESH_DTYPE, Mesh
from bimpolars.mesh import mesh_arrays
from tests.synthetic import box, model

RD_NAP = "EPSG:7415"

IMAGE = pl.Struct({"bytes": pl.Binary, "id": pl.String})


def floats(width: int) -> pl.Array:
    return pl.Array(pl.Float32, width)


def texture(**also: Any) -> pl.Struct:
    texts = dict.fromkeys(["wrap_s", "wrap_t", "mag_filter", "min_filter"], pl.String())
    return pl.Struct({"image": IMAGE, "texcoord": pl.Int32, **texts, **also})


MATERIAL = pl.Struct(
    {
        "base_color_texture": texture(),
        "name": pl.String,
        "base_color": floats(4),
        "metallic": pl.Float32,
        "roughness": pl.Float32,
        "double_sided": pl.Boolean,
        "emissive": floats(3),
        "alpha_mode": pl.String,
        "alpha_cutoff": pl.Float32,
        "metallic_roughness_texture": texture(),
        "normal_texture": texture(scale=pl.Float32),
        "occlusion_texture": texture(strength=pl.Float32),
        "emissive_texture": texture(),
    }
)
FULL = pl.Struct(
    {
        "from_a_later_version": pl.String,
        "primitives": pl.List(
            pl.Struct(
                {
                    "indices": pl.List(pl.UInt32),
                    "texcoord_0": pl.List(floats(2)),
                    "positions": pl.List(floats(3)),
                    "normals": pl.List(floats(3)),
                    "material": MATERIAL,
                    "tangents": pl.List(floats(4)),
                    "texcoord_1": pl.List(floats(2)),
                    "colors": pl.List(floats(4)),
                }
            )
        ),
        "matrix": pl.Array(pl.Float64, 16),
    }
)
"""Every field of the spec and one it does not have, in another order than ``MESH_DTYPE``."""

TRIANGLE = {
    "matrix": [1.0, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 93000, 436000, 5, 1],
    "from_a_later_version": "kept",
    "primitives": [
        {
            "positions": [[0, 0, 0], [10, 0, 0], [0, 0, -10]],
            "normals": [[0, 1, 0]] * 3,
            "tangents": [[1, 0, 0, 1]] * 3,
            "texcoord_0": [[0, 1], [1, 1], [0, 0]],
            "colors": [[1, 1, 1, 1], [1, 0, 0, 1], [0, 0, 1, 1]],
            "indices": [0, 1, 2],
            "material": {
                "name": "brick",
                "alpha_mode": "opaque",
                "base_color_texture": {"image": {"id": "brick.png"}, "wrap_s": "repeat"},
                "normal_texture": {"image": {"bytes": b"\x89PNG"}, "scale": 0.5},
            },
        },
        {"positions": [[0, 0, 0], [10, 0, 0], [0, 5, 0]], "indices": [0, 1, 2]},
    ],
}


def dtype(storage: pl.DataType, **metadata: Any) -> pl.DataType:
    """A geomesh dtype as another tool writes it."""
    crs = json.loads(json.dumps(bim.crs.resolve_crs(RD_NAP)[1]))
    text = json.dumps({"crs": crs, **metadata})
    result: pl.DataType = Mesh.ext_from_params("geomesh.mesh", storage, text)
    return result


@pytest.fixture
def textured() -> pl.DataFrame:
    storage = pl.Series("mesh", [TRIANGLE, None], dtype=FULL)
    mesh = storage.ext.to(dtype(FULL, images="images.parquet"))
    return pl.DataFrame([pl.Series("id", ["a", "b"]), mesh])


def fields(bimdf: pl.DataFrame) -> list[Any]:
    """Every value of the ``mesh`` column but the matrix."""
    storage = bimdf["mesh"].ext.storage()
    rest = [field for field in storage.struct.fields if field != "matrix"]
    return storage.struct.unnest().select(sorted(rest)).to_dicts()


def metadata(bimdf: pl.DataFrame) -> dict[str, Any]:
    mesh: Any = bimdf.schema["mesh"]
    parsed: dict[str, Any] = json.loads(mesh.ext_metadata())
    return parsed


def test_a_file_with_every_field_reads_and_keeps_them(
    textured: pl.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "textured.parquet"
    textured.write_parquet(path)
    bimdf = bim.read_parquet(path)
    assert bim.bim_crs(bimdf).to_epsg() == 7415
    assert fields(bimdf) == fields(textured)
    assert metadata(bimdf)["images"] == "images.parquet"
    bim.write_parquet(bimdf, path)
    assert bim.read_parquet(path).equals(bimdf)
    assert bim.read_parquet(path).schema == bimdf.schema
    entry = json.loads(pl.read_parquet_metadata(path)["bimpolars"])
    assert entry["columns"]["mesh"]["images"] == "images.parquet"


@pytest.mark.parametrize("crs", ["EPSG:7415", "EPSG:28992+5709", "EPSG:4978"])
@pytest.mark.filterwarnings("ignore:the best transformation")
def test_to_crs_moves_only_the_matrix(textured: pl.DataFrame, crs: str) -> None:
    moved = bim.to_crs(textured, crs)
    assert fields(moved) == fields(textured)
    assert metadata(moved)["images"] == "images.parquet"
    back = mesh_arrays(bim.to_crs(moved, RD_NAP)["mesh"]).vertices
    assert back == pytest.approx(mesh_arrays(textured["mesh"]).vertices, abs=1e-3)


@pytest.mark.filterwarnings("ignore:the best transformation")
def test_every_function_takes_a_textured_mesh(textured: pl.DataFrame) -> None:
    typed = textured.with_columns(pl.lit("IfcSlab").cast(pl.Categorical).alias("class"))
    outlined = bim.with_geog(bim.with_footprint(typed))
    areas = [s and s.area for s in bim.geometry.geometries(outlined["footprint"])]
    assert areas == [pytest.approx(50), None]
    assert bim.with_lightbim(typed)["lightbim"].null_count() == 1
    for normals in (True, False):
        glb = bim.element_meshes_glb(typed, normals=normals)
        gltf = json.loads(glb[20 : 20 + int.from_bytes(glb[12:16], "little")])
        # the materials without a base_color are white, as in glTF
        colours = [m["pbrMetallicRoughness"]["baseColorFactor"] for m in gltf["materials"]]
        assert colours == [[1.0, 1.0, 1.0, 1.0]] * 2


def test_concat_fills_the_fields_that_one_model_lacks(textured: pl.DataFrame) -> None:
    plain = model([{"id": "slab", "class": "IfcSlab", "mesh": box(0, 0, 0, 1, 1, 1)}])
    plain = bim.set_crs(plain, RD_NAP).select("id", "mesh")
    both = bim.concat([plain, textured])
    assert metadata(both)["images"] == "images.parquet"
    assert fields(both[1:]) == fields(textured)
    slab = both["mesh"].ext.storage().struct.field("primitives")[0]
    assert slab.struct.field("texcoord_0").to_list() == [None]
    assert slab.struct.field("material").struct.field("normal_texture").to_list() == [None]
    assert bim.concat([textured, plain])[2:].equals(both[:1])
    assert bim.set_crs(both[:1], RD_NAP).equals(both[:1])
    # the ids in the meshes of one column can point to only one table
    other = textured["mesh"].ext.storage().ext.to(dtype(FULL, images="other.parquet"))
    with pytest.raises(ValueError, match=r"different images, 'images.parquet' and 'other.parquet'"):
        bim.concat([textured, textured.with_columns(other)])


def test_a_file_that_duckdb_wrote_gets_its_crs_back(textured: pl.DataFrame, tmp_path: Path) -> None:
    """DuckDB writes an Array as a List and drops the extension type."""
    source, copy = tmp_path / "textured.parquet", tmp_path / "duckdb.parquet"
    textured.write_parquet(source)
    duckdb.sql(f"COPY (FROM '{source}') TO '{copy}'")
    with pytest.raises(ValueError, match=r"polars.read_parquet.*set_crs"):
        bim.read_parquet(copy)
    plain = pl.read_parquet(copy)
    assert isinstance(plain.schema["mesh"], pl.Struct)
    bimdf = bim.set_crs(plain, RD_NAP)
    assert mesh_arrays(bimdf["mesh"]).vertices.tolist() == (
        mesh_arrays(textured["mesh"]).vertices.tolist()
    )
    assert fields(bimdf) == fields(textured)


@pytest.mark.parametrize("text", [None, "", "{}"])
def test_a_geomesh_without_a_crs_can_get_one(textured: pl.DataFrame, text: str | None) -> None:
    unknown = (
        textured["mesh"].ext.storage().ext.to(Mesh.ext_from_params("geomesh.mesh", FULL, text))
    )
    frame = textured.with_columns(unknown)
    with pytest.raises(ValueError, match="mesh column names no CRS"):
        bim.bim_crs(frame)
    assert bim.bim_crs(bim.set_crs(frame, RD_NAP)).to_epsg() == 7415


def test_a_mesh_without_vertices_has_no_bounds(textured: pl.DataFrame) -> None:
    empty = {**TRIANGLE, "primitives": []}
    blank = {**TRIANGLE, "primitives": [{"positions": [], "indices": []}]}
    mesh = pl.Series("mesh", [empty, TRIANGLE, blank, None], dtype=FULL).ext.to(dtype(FULL))
    frame = pl.DataFrame([pl.Series("id", ["a", "b", "c", "d"]), mesh])
    frame = frame.with_columns(pl.lit("IfcSlab").cast(pl.Categorical).alias("class"))
    for crs in ("EPSG:28992+5709", "EPSG:4978"):
        moved = bim.to_crs(frame, crs)
        assert fields(moved) == fields(frame)
    outlined = bim.with_footprint(frame)
    assert outlined["footprint"].is_null().to_list() == [True, False, True, True]
    assert bim.with_lightbim(frame)["lightbim"].is_null().to_list() == [True, False, True, True]
    assert bim.element_meshes_glb(frame)
    assert bim.element_meshes_glb(frame[:1])


def test_what_is_no_geomesh_is_refused(textured: pl.DataFrame) -> None:
    storage = textured["mesh"].ext.storage()
    parts = storage.struct.unnest()
    no_matrix = parts.select(mesh=pl.struct("primitives"))
    with pytest.raises(TypeError, match="mesh column has no matrix"):
        bim.set_crs(no_matrix, RD_NAP)
    text = parts.select(mesh=pl.struct("primitives", matrix=pl.lit("identity")))
    with pytest.raises(TypeError, match=r"mesh.matrix must be Array.*not String"):
        bim.set_crs(text, RD_NAP)
    with pytest.raises(TypeError, match="mesh must be Struct"):
        bim.set_crs(textured.with_columns(mesh=pl.lit(1)), RD_NAP)


def test_a_mesh_with_only_the_required_fields_keeps_its_dtype() -> None:
    plain = model([{"id": "slab", "class": "IfcSlab", "mesh": box(0, 0, 0, 1, 1, 1)}])
    assert plain.schema["mesh"].ext_storage() == MESH_DTYPE  # type: ignore[attr-defined]
    assert bim.to_crs(bim.set_crs(plain, RD_NAP), "EPSG:4978").schema["mesh"] == Mesh(
        crs=bim.frame.crs_text(bim.crs.resolve_crs("EPSG:4978")[1])
    )
