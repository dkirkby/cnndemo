// Pure functions shared by the page and the Node tests: no DOM, no onnxruntime import.

/** uint8 RGB pixels, channel-first: data[c*h*w + y*w + x], the model's (1, 3, H, W). */
export interface Pixels {
  data: Uint8Array;
  h: number;
  w: number;
}

export interface Logits {
  landuse: Float32Array;
  imagenet: Float32Array;
}

export type Run = (p: Pixels) => Promise<Logits>;

export function fromRGBA(rgba: ArrayLike<number>, w: number, h: number): Pixels {
  const n = w * h;
  const data = new Uint8Array(3 * n);
  for (let i = 0; i < n; i++) {
    data[i] = rgba[4 * i];
    data[n + i] = rgba[4 * i + 1];
    data[2 * n + i] = rgba[4 * i + 2];
  }
  return { data, h, w };
}

export function toRGBA(p: Pixels): Uint8ClampedArray {
  const n = p.w * p.h;
  const out = new Uint8ClampedArray(4 * n);
  for (let i = 0; i < n; i++) {
    out[4 * i] = p.data[i];
    out[4 * i + 1] = p.data[n + i];
    out[4 * i + 2] = p.data[2 * n + i];
    out[4 * i + 3] = 255;
  }
  return out;
}

/** A quarter turn clockwise: exact, no resampling. */
export function rotate90(p: Pixels): Pixels {
  const { h, w } = p;
  const data = new Uint8Array(p.data.length);
  for (let c = 0; c < 3; c++) {
    const src = c * h * w;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        // (y, x) -> (x, h - 1 - y) in the rotated image, which is w high and h wide
        data[src + x * h + (h - 1 - y)] = p.data[src + y * w + x];
  }
  return { data, h: w, w: h };
}

/** Rows r0:r1, columns c0:c1, as numpy slices them. */
export function crop(p: Pixels, r0: number, r1: number, c0: number, c1: number): Pixels {
  const h = r1 - r0, w = c1 - c0;
  const data = new Uint8Array(3 * h * w);
  for (let c = 0; c < 3; c++)
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        data[c * h * w + y * w + x] = p.data[c * p.h * p.w + (y + r0) * p.w + (x + c0)];
  return { data, h, w };
}

/** Every second row and column, from 0: numpy's [::2, ::2]. */
export function everySecond(p: Pixels): Pixels {
  const h = Math.ceil(p.h / 2), w = Math.ceil(p.w / 2);
  const data = new Uint8Array(3 * h * w);
  for (let c = 0; c < 3; c++)
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        data[c * h * w + y * w + x] = p.data[c * p.h * p.w + 2 * y * p.w + 2 * x];
  return { data, h, w };
}

export function softmax(z: ArrayLike<number>): Float64Array {
  let m = -Infinity;
  for (let i = 0; i < z.length; i++) m = Math.max(m, z[i]);
  const e = new Float64Array(z.length);
  let s = 0;
  for (let i = 0; i < z.length; i++) s += e[i] = Math.exp(z[i] - m);
  for (let i = 0; i < z.length; i++) e[i] /= s;
  return e;
}

export function argmax(z: ArrayLike<number>): number {
  let k = 0;
  for (let i = 1; i < z.length; i++) if (z[i] > z[k]) k = i;
  return k;
}

export function topk(p: ArrayLike<number>, k: number): { index: number; p: number }[] {
  return Array.from(p, (v, index) => ({ index, p: v }))
    .sort((a, b) => b.p - a.p)
    .slice(0, k);
}

export async function sha256(bytes: Uint8Array): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", bytes as Uint8Array<ArrayBuffer>);
  return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, "0")).join("");
}

// --------------------------------------------------------------------------
// Golden probes (PLAN 5.5): the same check as `cnndemo verify`, in JavaScript
// --------------------------------------------------------------------------

export interface Probe {
  name: string;
  source: string;
  recipe: string;
  shape: number[];
  pixel_sha256: string;
  landuse: number[];
  imagenet: number[];
}

export interface Golden {
  tolerance: number;
  probes: Probe[];
}

/** Rebuild a probe's input from the bundled images, by its recipe. */
export function probePixels(probe: Probe, sample: (cls: string) => Pixels): Pixels {
  const base = sample(probe.source.split("/")[0]);
  switch (probe.recipe) {
    case "whole":
      return base;
    case "rows 0:256, columns 0:200":
      return crop(base, 0, 256, 0, 200);
    case "every second row and column, from 0":
      return everySecond(base);
    default:
      throw new Error(`golden.json: unknown recipe "${probe.recipe}"`);
  }
}

export interface GoldenReport {
  passed: number;
  total: number;
  maxDiff: number;
  failures: string[];
}

export async function checkGolden(
  golden: Golden,
  sample: (cls: string) => Pixels,
  run: Run,
): Promise<GoldenReport> {
  const failures: string[] = [];
  let maxDiff = 0;
  for (const g of golden.probes) {
    const x = probePixels(g, sample);
    if ((await sha256(x.data)) !== g.pixel_sha256) {
      failures.push(`${g.name}: input pixels differ from golden.json's`);
      continue;
    }
    const out = await run(x);
    let d = 0;
    for (let i = 0; i < g.landuse.length; i++) d = Math.max(d, Math.abs(out.landuse[i] - g.landuse[i]));
    for (let i = 0; i < g.imagenet.length; i++) d = Math.max(d, Math.abs(out.imagenet[i] - g.imagenet[i]));
    maxDiff = Math.max(maxDiff, d);
    if (d > golden.tolerance) failures.push(`${g.name}: max |difference| ${d.toExponential(2)} > ${golden.tolerance}`);
    if (argmax(out.landuse) !== argmax(g.landuse) || argmax(out.imagenet) !== argmax(g.imagenet))
      failures.push(`${g.name}: top-1 differs`);
  }
  const bad = new Set(failures.map((f) => f.split(":")[0]));
  return { passed: golden.probes.length - bad.size, total: golden.probes.length, maxDiff, failures };
}

/** Display names for UC Merced's class directories. */
export function pretty(cls: string): string {
  const names: Record<string, string> = {
    baseballdiamond: "baseball diamond", denseresidential: "dense residential",
    golfcourse: "golf course", mediumresidential: "medium residential",
    mobilehomepark: "mobile home park", parkinglot: "parking lot",
    sparseresidential: "sparse residential", storagetanks: "storage tanks",
    tenniscourt: "tennis court",
  };
  return names[cls] ?? cls;
}
