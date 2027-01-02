import { readFileSync } from "node:fs";
import path from "node:path";
import GithubSlugger from "github-slugger";
import { fromMarkdown } from "mdast-util-from-markdown";
import { toString } from "mdast-util-to-string";
import { visit } from "unist-util-visit";

// The glossary's terms by anchor: each ### heading, with the first paragraph under it.
function readGlossary(file) {
  const slugger = new GithubSlugger();
  const { children } = fromMarkdown(readFileSync(file, "utf8").replace(/^---\n.*?\n---\n/s, ""));
  const terms = new Map();
  children.forEach((node, index) => {
    if (node.type !== "heading") return;
    const term = toString(node);
    const anchor = slugger.slug(term);
    if (node.depth === 3) {
      terms.set(anchor, { term, definition: toString(children[index + 1]).replaceAll("\n", " ") });
    }
  });
  return terms;
}

// Pages link to each other as files ([Columns](reference/columns.md)), which works on GitHub and in
// an editor. This turns those links into the site's URLs, and wraps a link to a term of the glossary
// in a <popup-link> (src/components/popup-link.js), which shows the definition.
export function remarkLinks({ base, pages, glossary }) {
  return (tree, file) => {
    const terms = readGlossary(glossary);
    visit(tree, "link", (node, index, parent) => {
      const [target, anchor] = node.url.split("#");
      if (/^[a-z]+:/.test(target) || !target.endsWith(".md")) return;
      const linked = path.resolve(path.dirname(file.path), target);
      const page = path.relative(pages, linked).replaceAll(path.sep, "/");
      const slug = page.replace(/(^|\/)index\.md$|\.md$/, "$1");
      node.url = `${base}/${slug}${slug && !slug.endsWith("/") ? "/" : ""}${anchor ? `#${anchor}` : ""}`;

      const entry = linked === path.resolve(glossary) && terms.get(anchor);
      if (!entry) return;
      const { term, definition } = entry;
      parent.children[index] = {
        type: "popupLink",
        data: { hName: "popup-link", hProperties: { dataTerm: term, dataDefinition: definition } },
        children: [node],
      };
      return index + 1; // past the link that now sits inside
    });
  };
}
