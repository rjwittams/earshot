// Assemble the deployable static site in site/: the page, its assets and the built JS (npm run build first),
// plus the Hugging Face Space's README (its config: static SDK, cross-origin isolation headers, linked models).
// Model files are not included: outside development the page loads them from Hugging Face.
import { cpSync, rmSync, mkdirSync, existsSync } from "node:fs";

if (!existsSync("app/js/main.js")) throw new Error("app/js/main.js is missing: run npm run build first");
rmSync("site", { recursive: true, force: true });
mkdirSync("site");
cpSync("app/index.html", "site/index.html");
cpSync("app/assets", "site/assets", { recursive: true });
cpSync("app/js", "site/js", { recursive: true });
cpSync("app/vendor", "site/vendor", { recursive: true });
cpSync("space/README.md", "site/README.md");
console.log("site/ is ready");
