"""Writes the API page of the docs site from the docstrings, before every build of the site.

Griffe reads the source without importing it, so this needs neither bimpolars nor ifcopenshell.
"""

import re
import sys
from collections.abc import Iterator
from pathlib import Path

import griffe

ROOT = Path(__file__).parent.parent
PAGE = ROOT / "docs/src/content/docs/reference/api.md"
SOURCE = "https://github.com/bedrock-engineer/bimpolars/blob/main/src"
CODE_WIDTH = 76
LONGEST_VALUE = 20
"""A constant with more lines of source than this has only the link to its source."""

GROUPS = {
    "Read a model": [
        "read_ifc",
        "read_speckle",
        "version_objects",
        "speckle.bundle_objects",
        "speckle.bundle_model",
        "speckle.bundle_folder",
    ],
    "Read and write Parquet": [
        "write_parquet",
        "read_parquet",
        "geoparquet.write_geoparquet",
        "geoparquet.GEOMETRY_COLUMNS",
    ],
    "CRSs and georeferencing": [
        "bim_crs",
        "set_crs",
        "to_crs",
        "georeferenced_bim_crs",
        "engineering_crs",
        "with_geog",
        "affine_transformation",
        "linearized_site_to_ecef",
        "CRSLike",
        "LinearUnit",
        "crs.LINEAR_UNITS",
        "crs.CRS84H",
    ],
    "Combine models": ["concat"],
    "Element properties": [
        "prop",
        "unnest_properties",
        "properties_series",
        "PROPERTIES_DTYPE",
    ],
    "Footprints": [
        "with_footprint",
        "plan_outline",
        "geometry.geometries",
        "FOOTPRINT_DTYPE",
    ],
    "Structural analysis": [
        "with_lightbim",
        "LIGHTBIM_COLUMNS",
        "lightbim.MEMBERS",
        "lightbim.ROLES",
        "lightbim.CLASSES",
    ],
    "Write glTF": ["element_meshes_glb", "triangles_glb"],
    "Meshes and native geometry": [
        "mesh.mesh_arrays",
        "mesh.MeshArrays",
        "Mesh",
        "MESH_DTYPE",
        "PRIMITIVE_DTYPE",
        "MATERIAL_DTYPE",
        "BBOX_DTYPE",
        "NATIVE_GEOM_DTYPE",
        "NATIVE_SHAPE_DTYPE",
    ],
    "Example models": [
        "data.fetch",
        "data.fetch_bundle",
        "data.bucket_key",
        "data.data_dir",
        "data.SIXTY5_STRUCTURAL",
        "data.SIXTY5_PREFAB_FACADE",
        "data.SIXTY5_ARCHITECTURAL",
        "data.RVT_ADVANCED_SAMPLE_ARCH",
        "data.RVT_SPECKLE_V3_OBJECTS",
        "data.RVT_SPECKLE_ARCH",
        "data.RVT_SPECKLE_STR",
        "data.RVT_SPECKLE_MEP",
        "data.RVT_SPECKLE_IFC",
        "data.SpeckleVersion",
    ],
}
"""The headings of the page, each with its names as they are written after ``bimpolars.``."""

HEADER = """\
---
title: API reference
description: Every public function, type and constant of bimpolars, with its arguments and errors.
editUrl: false
---

Everything here is on the package itself, or on one of its modules: `import bimpolars as bim`, then
`bim.read_ifc(...)` or `bim.data.fetch(...)`. This page is made from the docstrings, so your editor
and marimo show the same text. [Columns](columns.md) lists the columns that these functions
read and add, and the [glossary](glossary.md) explains the terms.
"""

SECTION_TITLES = {
    "parameters": "Arguments",
    "attributes": "Attributes",
    "returns": "Returns",
    "raises": "Raises",
}


def main() -> None:
    """Writes the page, or stops when a public name has no place on it."""
    package = griffe.load(
        "bimpolars",
        search_paths=[ROOT / "src"],
        docstring_parser="google",
        # "Returns:" is one value that starts with its type, as docstrings.md has it
        docstring_options={"returns_named_value": False, "returns_multiple_items": False},
    )
    names = [name for group in GROUPS.values() for name in group]
    modules = {name.split(".")[0] for name in names if "." in name}
    if missing := sorted({str(name) for name in package.exports or ()} - {*names, *modules}):
        sys.exit(f"{Path(__file__).name}: put {', '.join(missing)} in a group of GROUPS")

    objects = {name: resolve(package, name) for name in names}
    anchors = {}
    for name, obj in objects.items():
        anchor = f"#{obj.name.lower()}"
        for spelling in (name, f"bimpolars.{name}", obj.name, obj.canonical_path):
            anchors[spelling] = anchor

    lines = [HEADER]
    for title, group in GROUPS.items():
        lines.append(f"## {title}\n")
        for name in group:
            lines.extend(entry(name, objects[name], anchors))
    PAGE.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def resolve(package: griffe.Object, name: str) -> griffe.Object:
    """The object behind a public name, which is often defined in another module."""
    found = package[name]
    obj = found.final_target if found.is_alias else found
    if obj.docstring is None:
        sys.exit(f"{Path(__file__).name}: {name} has no docstring")
    return obj


def entry(name: str, obj: griffe.Object, anchors: dict[str, str]) -> Iterator[str]:
    """The heading, signature or value, and docstring of one public name."""
    others = {spelling: anchor for spelling, anchor in anchors.items() if spelling != obj.name}
    yield f"### {obj.name}\n"
    if code := signature(name, obj):
        yield f"```python\n{code}\n```\n"
    for section in obj.docstring.parsed:
        kind = section.kind.value
        if kind == "text":
            yield prose(section.value, others) + "\n"
            continue
        yield f"**{SECTION_TITLES[kind]}**\n"
        for item in section.value:
            yield item_line(kind, item, others)
        yield ""
    path = obj.relative_package_filepath.as_posix()
    yield f"[Source code]({SOURCE}/{path}#L{obj.lineno})\n"


def signature(name: str, obj: griffe.Object) -> str:
    """How to call a function or class, or the value of a constant that is short enough."""
    if obj.is_attribute:
        source = obj.source
        private = re.search(r"\b_[a-zA-Z]", source)
        return "" if private or source.count("\n") >= LONGEST_VALUE else source
    if obj.is_class and not obj.parameters:  # a NamedTuple: its fields are its arguments
        arguments = [m.name for m in obj.members.values() if m.is_attribute]
    else:
        arguments = list(argument_list(obj.parameters))
    line = f"bim.{name}({', '.join(arguments)})"
    if len(line) <= CODE_WIDTH:
        return line
    return f"bim.{name}(\n" + "".join(f"    {argument},\n" for argument in arguments) + ")"


def argument_list(parameters: griffe.Parameters) -> Iterator[str]:
    """The parameters as Python writes them, without their types."""
    starred = False
    for parameter in parameters:
        if parameter.name == "self":
            continue
        if parameter.kind is griffe.ParameterKind.keyword_only and not starred:
            starred = True
            yield "*"
        prefix = "**" if parameter.kind is griffe.ParameterKind.var_keyword else ""
        default = "" if parameter.default is None or prefix else f"={parameter.default}"
        yield f"{prefix}{parameter.name}{default}"


def item_line(kind: str, item: griffe.DocstringElement, anchors: dict[str, str]) -> str:
    """One argument, attribute, return value or error as a list item."""
    description = prose(item.description, anchors).replace("\n", "\n  ")
    if kind in {"returns", "raises"}:
        return f"- `{item.annotation}`: {description}"
    return f"- **`{item.name}`** (`{item.annotation}`): {description}"


def prose(text: str, anchors: dict[str, str]) -> str:
    """The text of a docstring as Markdown, with a link on every name that is on the page."""

    def code(match: re.Match[str]) -> str:
        name = match.group(1)
        return f"[`{name}`]({anchors[name]})" if name in anchors else f"`{name}`"

    return re.sub(r"``(.+?)``", code, text, flags=re.DOTALL)


if __name__ == "__main__":
    main()
