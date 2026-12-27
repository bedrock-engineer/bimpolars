// @ts-check
import path from "node:path";
import { fileURLToPath } from "node:url";
import { unified } from "@astrojs/markdown-remark";
import starlight from "@astrojs/starlight";
import { defineConfig } from "astro/config";
import starlightLinksValidator from "starlight-links-validator";
import { visit } from "unist-util-visit";

const BASE = "/bimpolars";
const pages = fileURLToPath(new URL("./src/content/docs/", import.meta.url));

// Pages link to each other as files ([Functions](reference/functions.md)), which works on GitHub
// and in an editor. This turns those links into the site's URLs.
const remarkFileLinks = () => (tree, file) =>
  visit(tree, "link", (node) => {
    const [target, anchor] = node.url.split("#");
    if (/^[a-z]+:/.test(target) || !target.endsWith(".md")) return;
    const page = path.relative(pages, path.resolve(path.dirname(file.path), target));
    const slug = page.replaceAll(path.sep, "/").replace(/(^|\/)index\.md$|\.md$/, "$1");
    node.url = `${BASE}/${slug}${slug && !slug.endsWith("/") ? "/" : ""}${anchor ? `#${anchor}` : ""}`;
  });

export default defineConfig({
  // GitHub Pages, deployed by .github/workflows/pages.yml with the demo under /demo/
  site: "https://bedrock-engineer.github.io",
  base: BASE,
  markdown: { processor: unified({ remarkPlugins: [remarkFileLinks] }) },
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
      customCss: [
        "@fontsource/figtree/400.css",
        "@fontsource/figtree/600.css",
        "@fontsource/figtree/700.css",
        "@fontsource/source-code-pro/400.css",
        "@fontsource/source-code-pro/600.css",
        "./src/styles/bimpolars.css",
      ],
      plugins: [starlightLinksValidator({ exclude: ["/bimpolars/demo/"] })],
      social: [{ icon: "github", label: "GitHub", href: "https://github.com/bedrock-engineer/bimpolars" }],
      editLink: { baseUrl: "https://github.com/bedrock-engineer/bimpolars/edit/main/docs/" },
      sidebar: [
        { label: "Getting started", slug: "getting-started" },
        { label: "The BimDataFrame", slug: "bim-dataframe" },
        {
          label: "Guides",
          items: [
            "guides/georeferencing",
            "guides/geoparquet",
            "guides/lightbim",
            "guides/gltf",
            "guides/speckle",
          ],
        },
        { label: "Reference", items: ["reference/functions"] },
        { label: "Demo", link: "/demo/" },
      ],
    }),
  ],
});
