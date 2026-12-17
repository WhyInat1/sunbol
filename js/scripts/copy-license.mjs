// The npm package ships the repository's MIT LICENSE and its NOTICE (credits).
import { copyFileSync, existsSync } from "node:fs";
for (const name of ["LICENSE", "NOTICE"]) {
  const src = new URL(`../../${name}`, import.meta.url);
  if (existsSync(src)) copyFileSync(src, new URL(`../${name}`, import.meta.url));
}
