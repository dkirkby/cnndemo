import { copyFileSync, mkdirSync } from "node:fs";
import { defineConfig, type Plugin } from "vite";

// Threads in onnxruntime-web need cross-origin isolation; the local server
// sends these headers. GitHub Pages cannot, so there the page runs on one thread.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

// PLAN 7: onnxruntime-web is vendored into the build with its licence.
const ortLicence: Plugin = {
  name: "ort-licence",
  apply: "build",
  writeBundle(opts) {
    const dir = `${opts.dir}/licences`;
    mkdirSync(dir, { recursive: true });
    copyFileSync("licences/onnxruntime-web.txt", `${dir}/onnxruntime-web.txt`);
  },
};

export default defineConfig({
  base: "./",                // relative, so the build runs from any path: Pages or a folder
  publicDir: "../published", // the model, the class lists, the bundled images, golden.json
  server: { headers: isolation },
  preview: { headers: isolation },
  build: { target: "es2022", chunkSizeWarningLimit: 1024 },
  plugins: [ortLicence],
});
