// @ts-check
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { unified } from "@astrojs/markdown-remark";
import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";
import starlightLinksValidator from "starlight-links-validator";
import { remarkLinks } from "./src/plugins/links.mjs";

const BASE = "/bimpolars";
const pages = fileURLToPath(new URL("./src/content/docs/", import.meta.url));

// Defines <popup-link>, the card with a glossary term's definition.
const popupLink = readFileSync(new URL("./src/components/popup-link.js", import.meta.url), "utf8");

export default defineConfig({
  // GitHub Pages, deployed by .github/workflows/pages.yml
  site: "https://bedrock-engineer.github.io",
  base: BASE,
  markdown: { processor: unified({ remarkPlugins: [[remarkLinks, { base: BASE, pages, glossary: `${pages}reference/glossary.md` }]] }) },
  integrations: [
    starlight({
      title: "bimpolars",
      description: "BIM data in geospatial DataFrames, on Polars and GeoPolars.",
      logo: {
        light: "./assets/bimpolars-columns-logo-light.svg",
        dark: "./assets/bimpolars-columns-logo-dark.svg",
        replacesTitle: true,
      },
      favicon: "/favicon.svg",
      head: [{ tag: "script", content: popupLink }],
      customCss: [
        "@fontsource/figtree/400.css",
        "@fontsource/figtree/600.css",
        "@fontsource/figtree/700.css",
        "@fontsource/source-code-pro/400.css",
        "@fontsource/source-code-pro/600.css",
        "./src/styles/bimpolars.css",
      ],
      plugins: [starlightLinksValidator()],
      social: [{ icon: "github", label: "GitHub", href: "https://github.com/bedrock-engineer/bimpolars" }],
      editLink: { baseUrl: "https://github.com/bedrock-engineer/bimpolars/edit/main/docs/" },
      sidebar: [
        { label: "Getting started", slug: "getting-started" },
        { label: "The BIM DataFrame", slug: "bim-dataframe" },
        { label: "Meshes and CRSs", slug: "meshes" },
        {
          label: "Guides",
          items: [
            "guides/ifc",
            "guides/georeferencing",
            "guides/geoparquet",
            "guides/lightbim",
            "guides/gltf",
            "guides/speckle",
          ],
        },
        {
          label: "Reference",
          items: [{ label: "API", slug: "reference/api" }, "reference/columns", "reference/glossary"],
        },
      ],
    }),
  ],
});
