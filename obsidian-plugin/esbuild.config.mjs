import esbuild from "esbuild";
import { readFileSync } from "fs";

const manifest = JSON.parse(readFileSync("manifest.json", "utf8"));
const isWatch = process.argv.includes("--watch");

const ctx = await esbuild.context({
  entryPoints: ["src/main.ts"],
  bundle: true,
  external: ["obsidian"],
  format: "cjs",
  target: "es2020",
  outfile: "main.js",
  logLevel: "info",
  sourcemap: isWatch ? "inline" : false,
  define: {
    "process.env.PLUGIN_VERSION": JSON.stringify(manifest.version),
  },
});

if (isWatch) {
  await ctx.watch();
} else {
  await ctx.rebuild();
  await ctx.dispose();
}
