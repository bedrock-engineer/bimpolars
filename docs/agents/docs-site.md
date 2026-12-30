# The docs site

`docs/` is a Starlight site, published at https://bedrock-engineer.github.io/bimpolars/. The pages
are in `docs/src/content/docs/`; this folder, `docs/agents/`, isn't part of the site.

```sh
cd docs
pnpm install
pnpm dev     # http://localhost:4321/bimpolars/
pnpm build   # also fails on a broken internal link
```

`pnpm dev` and `pnpm build` first run `scripts/api_page.py`, which needs uv.

## The reference pages

- **API** (`reference/api.md`, not in git) is made from the docstrings by `scripts/api_page.py`. To
  change its text, change the docstring ([docstrings.md](docstrings.md)). `GROUPS` in the script
  decides what is on the page and in which order, and the script stops when a name of
  `bimpolars.__all__` isn't in it. A name in double backticks becomes a link when it's on the page.
- **Columns** (`reference/columns.md`) is written by hand. `tests/test_columns_page.py` compares its
  tables with the dtypes.
- **Glossary** (`reference/glossary.md`): each `###` heading is a term, and the first paragraph under
  it is the text that a reader sees when they hover over a link to that term, so it has to make sense
  on its own. A term has one meaning on all pages. Link a term where a page first uses it:
  `[BIM CRS](reference/glossary.md#bim-crs)`.

## Writing a page

- Link to another page as a file, `[Columns](reference/columns.md)`: that works on GitHub, and
  `src/plugins/links.mjs` turns it into the site's URL.
- A new page needs `title` and `description` in its front matter, no `#` heading, and a line in the
  sidebar in `astro.config.mjs`.
- Open with what the thing is, then a short example that runs, with the output it prints. Run the
  example before you commit it, and `uv run ruff format`, which formats the Python on the pages too.
  A page shows about 76 characters of code per line. When a rule matters, show the error you get
  for breaking it.
- Say "you", be blunt about what doesn't work yet, and leave out hype. Write bimpolars in lowercase,
  Polars and GeoPolars with a capital. Write "BIM DataFrame" where the page explains its rules, and
  "DataFrame" elsewhere. The variable is `bimdf`.
- The home page says that bimpolars isn't affiliated with Polars and credits Polars for the bear.
  Keep both.
- `docs/assets/` holds the logo and the diagram, each in a light and a dark version. The README uses
  them too.

## The demo

The home page shows [kijkdoos' page with Sixty5](https://bedrock-engineer.github.io/kijkdoos/) in a frame
(`.demo` in `bimpolars.css`). It's built and published by the kijkdoos repository, which reads the
model with bimpolars, so a change to the demo belongs there.
