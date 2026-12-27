# The docs site

`docs/` is a Starlight site, published at https://bedrock-engineer.github.io/bimpolars/. The pages
are in `docs/src/content/docs/`; this folder, `docs/agents/`, isn't part of the site.

```sh
cd docs
pnpm install
pnpm dev     # http://localhost:4321/bimpolars/
pnpm build   # also fails on a broken internal link
```

## Writing a page

- Link to another page as a file, `[Functions](reference/functions.md)`: that works on GitHub, and
  `remarkFileLinks` in `astro.config.mjs` turns it into the site's URL.
- A new page needs `title` and `description` in its front matter, no `#` heading, and a line in the
  sidebar in `astro.config.mjs`.
- Open with what the thing is, then a short example that runs, with the output it prints. Run the
  example before you commit it, and `uv run ruff format`, which formats the Python on the pages too.
  A page shows about 76 characters of code per line. When a rule matters, show the error you get
  for breaking it.
- Say "you", be blunt about what doesn't work yet, and leave out hype. Write bimpolars in lowercase,
  Polars and GeoPolars with a capital.
- The home page says that bimpolars isn't affiliated with Polars and credits Polars for the bear.
  Keep both.
- `docs/assets/` holds the logo and the diagram, each in a light and a dark version. The README uses
  them too.

## The demo

`demo/` is specklestuff's demo page (its `site/`), built by `.github/workflows/pages.yml` from
specklestuff's main with that repository's lock of bimpolars. It's the same page as specklestuff's
own Pages, under bimpolars' header (`SITE=bimpolars` picks specklestuff's
`site/intro/bimpolars.html`).

The home page is the demo: it shows `demo/` in a frame (`.demo` in `bimpolars.css`), where the demo
leaves out its own header. `pnpm dev` and `pnpm build` don't make `demo/`, so the frame shows a 404
locally until you copy a build of specklestuff's `site/dist` to `docs/public/demo/` (ignored by
git) for `pnpm dev`, or to `docs/dist/demo/` after `pnpm build`.
