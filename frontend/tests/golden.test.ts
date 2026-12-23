// PLAN 5.5, the third of the three checks: the golden probes through
// onnxruntime-web's WebAssembly build, in Node, from the bundled PNGs.
import { readFileSync, writeFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-web";
import { checkGolden, crop, everySecond, rotate90, sha256, type Golden, type Pixels } from "../src/core";
import { decodePNG } from "../src/png";

const PUB = new URL("../../published/", import.meta.url);
const golden: Golden = JSON.parse(readFileSync(new URL("golden.json", PUB), "utf8"));
const samples: { samples: { name: string; file: string }[] } = JSON.parse(
  readFileSync(new URL("samples.json", PUB), "utf8"));

async function loadSamples(): Promise<Map<string, Pixels>> {
  const m = new Map<string, Pixels>();
  for (const s of samples.samples) m.set(s.name, await decodePNG(readFileSync(new URL(s.file, PUB))));
  return m;
}

describe("pixel operations", () => {
  const p: Pixels = { data: Uint8Array.from({ length: 3 * 2 * 3 }, (_, i) => i), h: 2, w: 3 };
  it("four quarter turns are the identity; one swaps the sides", () => {
    const r = rotate90(p);
    expect([r.h, r.w]).toEqual([3, 2]);
    expect(rotate90(rotate90(rotate90(r))).data).toEqual(p.data);
  });
  it("a quarter turn is clockwise", () => {
    // first channel [[0 1 2] [3 4 5]] -> [[3 0] [4 1] [5 2]]
    expect(Array.from(rotate90(p).data.subarray(0, 6))).toEqual([3, 0, 4, 1, 5, 2]);
  });
  it("crop and everySecond slice as numpy does", () => {
    expect(Array.from(crop(p, 0, 2, 1, 3).data.subarray(0, 4))).toEqual([1, 2, 4, 5]);
    expect(Array.from(everySecond(p).data.subarray(0, 2))).toEqual([0, 2]);
  });
});

describe("golden probes", () => {
  it("every bundled PNG decodes to its probe's pixels", async () => {
    const m = await loadSamples();
    for (const g of golden.probes.filter((g) => g.recipe === "whole"))
      expect(await sha256(m.get(g.name)!.data), g.name).toBe(g.pixel_sha256);
  });

  it("onnxruntime-web matches PyTorch on all of them", async () => {
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create(
      readFileSync(new URL("model.onnx", PUB)), { executionProviders: ["wasm"] });
    const m = await loadSamples();
    const report = await checkGolden(golden, (c) => m.get(c)!, async (p) => {
      const out = await session.run({ pixels: new ort.Tensor("uint8", p.data, [1, 3, p.h, p.w]) });
      return { landuse: out.landuse.data as Float32Array, imagenet: out.imagenet.data as Float32Array };
    });
    console.log(`golden: ${report.passed}/${report.total} probes, max |difference| ${report.maxDiff.toExponential(2)}`);
    expect(report.failures).toEqual([]);
    expect(report.total).toBe(23);

    // `npm run record` writes the Stage 3 record that notes/stage3.md quotes.
    if (process.env.STAGE3_RECORD) {
      const x = m.get("airplane")!, ms: number[] = [];
      for (let i = 0; i < 12; i++) {
        const t0 = performance.now();
        await session.run({ pixels: new ort.Tensor("uint8", x.data, [1, 3, x.h, x.w]) });
        ms.push(performance.now() - t0);
      }
      const sorted = [...ms.slice(2)].sort((a, b) => a - b);
      const pkg = JSON.parse(readFileSync(new URL("../node_modules/onnxruntime-web/package.json", import.meta.url), "utf8"));
      writeFileSync(new URL("../../notes/stage3.json", import.meta.url), JSON.stringify({
        about: "Stage 3: the golden probes through onnxruntime-web's WebAssembly build in Node, "
          + "one thread, from the bundled PNGs (frontend/tests/golden.test.ts, npm run record).",
        "onnxruntime-web": pkg.version, node: process.versions.node, platform: `${process.platform} ${process.arch}`,
        probes: report.total, passed: report.passed, tolerance: golden.tolerance,
        max_abs_logit_difference: Number(report.maxDiff.toPrecision(3)),
        ms_per_256_image: { median_of_10: Number(sorted[5].toFixed(1)), runs: ms.map((t) => Number(t.toFixed(1))) },
      }, null, 1) + "\n");
    }
  }, 120_000);
});
