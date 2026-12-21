import { build } from "esbuild";
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
const check = process.argv.includes("--check");
const result = await build({
  entryPoints: ["src/app.tsx"],
  bundle: true,
  write: false,
  outfile: "app.js",
  target: "es2022",
  minify: true,
  legalComments: "inline",
  jsx: "automatic",
  define: { "process.env.NODE_ENV": '"production"' },
});
for (const { contents, path: file } of result.outputFiles) {
  if (check) {
    if (!Buffer.from(contents).equals(await readFile(file)))
      throw new Error("Stale " + path.basename(file) + ". Run npm run build.");
  } else await writeFile(file, contents);
}
