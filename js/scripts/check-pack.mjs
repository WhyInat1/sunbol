// Release check for the npm package. Fails (exit 1) while any release
// placeholder is left, or when the built package is missing a file.
import { existsSync, readFileSync } from "node:fs";

const root = new URL("../", import.meta.url);
const problems = [];
const pkg = JSON.parse(readFileSync(new URL("package.json", root), "utf8"));

const PLACEHOLDER = /TODO[-(]maintainer|TODO\(maintainer\)/;
function walk(value, path) {
  if (typeof value === "string") {
    if (PLACEHOLDER.test(value)) problems.push(`package.json ${path} is still a placeholder: ${value}`);
  } else if (value && typeof value === "object") {
    for (const [k, v] of Object.entries(value)) walk(v, path ? `${path}.${k}` : k);
  }
}
walk(pkg, "");

for (const f of ["dist/index.js", "dist/index.d.ts", "README.md", "LICENSE", "NOTICE"]) {
  if (!existsSync(new URL(f, root))) problems.push(`missing ${f} (run npm run build; npm run prepack copies LICENSE and NOTICE from the repo root)`);
}
if (existsSync(new URL("README.md", root))) {
  const readme = readFileSync(new URL("README.md", root), "utf8");
  if (PLACEHOLDER.test(readme)) problems.push("README.md still has a TODO(maintainer) placeholder");
}
if (!/^\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?$/.test(pkg.version)) problems.push(`bad version ${pkg.version}`);

if (problems.length) {
  console.error("check-pack: not ready to publish:");
  for (const p of problems) console.error("  - " + p);
  process.exit(1);
}
console.log(`check-pack: ${pkg.name}@${pkg.version} is ready`);
