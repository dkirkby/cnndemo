// WebAssembly only. WebGPU was tried (22 December 2026, Chrome, onnxruntime-web
// 1.31.1) and fails on the graph's first operation after the uint8 input
// ("no GPU data for input"); see notes/stage3.md.
import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import mjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.mjs?url";
import {
  argmax, checkGolden, fromRGBA, pretty, rotate90, softmax, toRGBA, topk,
  type Golden, type Logits, type Pixels,
} from "./core";
import { decodePNG } from "./png";

// The WebAssembly files come from this build, never a CDN (PLAN 4).
ort.env.wasm.wasmPaths = { wasm: wasmUrl, mjs: mjsUrl };
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

interface Sample { name: string; file: string; source: string; original_top5: [string, number][] }

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $("status"), canvas = $<HTMLCanvasElement>("canvas");
const rotateBtn = $<HTMLButtonElement>("rotate"), selftestBtn = $<HTMLButtonElement>("selftest");

let landuseClasses: string[] = [], imagenetClasses: string[] = [];
let samples: Sample[] = [];
const decoded = new Map<string, Pixels>();
let modelBytes: Uint8Array | null = null;
let session: ort.InferenceSession | null = null;
let current: { pixels: Pixels; sample: Sample | null; turns: number; label: string } | null = null;
let lastMs = 0;
let modelName = "the published model";
let hasImagenet = true;
let resizeNote = "resized to 224 × 224 inside the model";

const json = async <T>(path: string): Promise<T> => (await fetch(path)).json() as Promise<T>;
const pct = (p: number) => (p < 0.0005 ? "<0.1" : (100 * p).toFixed(1)) + "%";

function setStatus(text: string, error = false) {
  status.textContent = text;
  status.classList.toggle("error", error);
}

function describeBackend(): string {
  const n = ort.env.wasm.numThreads ?? 1;
  return `${modelName} · WebAssembly, ${n} thread${n === 1 ? "" : "s"}`;
}

async function fetchModel(): Promise<Uint8Array> {
  const res = await fetch("model.onnx");
  if (!res.ok || !res.body) throw new Error(`model.onnx: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 46_800_000;
  const reader = res.body.getReader(), parts: Uint8Array[] = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    setStatus(`Loading the model: ${(got / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB…`);
  }
  const bytes = new Uint8Array(got);
  parts.reduce((o, p) => (bytes.set(p, o), o + p.length), 0);
  return bytes;
}

async function makeSession(): Promise<void> {
  setStatus("Starting WebAssembly…");
  session = await ort.InferenceSession.create(modelBytes!, {
    executionProviders: ["wasm"], graphOptimizationLevel: "all",
  });
}

async function run(p: Pixels): Promise<Logits> {
  const t0 = performance.now();
  const out = await session!.run({ pixels: new ort.Tensor("uint8", p.data, [1, 3, p.h, p.w]) });
  lastMs = performance.now() - t0;
  return {
    landuse: out.landuse.data as Float32Array,
    imagenet: (out.imagenet?.data as Float32Array | undefined) ?? new Float32Array(0),
  };
}

/** A student's model, exported by the notebook's section 8 (Stage 4): same interface. */
async function ownModel(file: File) {
  const out = $("selftest-result");
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const next = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    if (!next.inputNames.includes("pixels") || !next.outputNames.includes("landuse"))
      throw new Error(`expected input "pixels" and output "landuse"; it has ${next.inputNames} -> ${next.outputNames}`);
    const probe = await next.run({ pixels: new ort.Tensor("uint8", new Uint8Array(3 * 64 * 64), [1, 3, 64, 64]) });
    if (probe.landuse.dims.at(-1) !== landuseClasses.length)
      throw new Error(`its land-use output has ${probe.landuse.dims.at(-1)} classes, not ${landuseClasses.length}`);
    await session?.release();
    session = next;
    hasImagenet = next.outputNames.includes("imagenet");
    modelName = `your model (${file.name})`;
    resizeNote = "resized inside the model to the size it was trained at";
    $("model-name").textContent = "Reload the page to return to the published model.";
    selftestBtn.disabled = true;
    selftestBtn.title = "The golden probes are the published model's: they do not apply to yours.";
    out.className = "";
    out.textContent = "";
    if (current) await classify();
    else setStatus(`Ready: ${describeBackend()}. Pick an image.`);
  } catch (e) {
    setStatus(`Could not use ${file.name} as a model: ${e}. Still on ${describeBackend()}.`, true);
  }
}

// ------------------------------------------------------------------ display

function draw(p: Pixels) {
  canvas.width = p.w;
  canvas.height = p.h;
  canvas.getContext("2d")!.putImageData(new ImageData(toRGBA(p) as Uint8ClampedArray<ArrayBuffer>, p.w, p.h), 0, 0);
}

function bars(el: HTMLElement, rows: { label: string; p: number }[], best: number) {
  el.replaceChildren(...rows.flatMap((r, i) => {
    const name = document.createElement("span");
    name.textContent = r.label;
    if (i === best) name.className = "best";
    const wrap = document.createElement("span");
    wrap.className = "bar-wrap";
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.style.width = `${(100 * r.p).toFixed(1)}%`;
    wrap.append(bar);
    const v = document.createElement("span");
    v.className = "pct";
    v.textContent = pct(r.p);
    return [name, wrap, v];
  }));
}

async function classify() {
  if (!current || !session) return;
  const { pixels, sample, turns } = current;
  draw(pixels);
  const out = await run(pixels);
  const land = softmax(out.landuse), inet = softmax(out.imagenet);
  const k = argmax(land);
  $("landuse-top").innerHTML = "";
  const strong = document.createElement("strong");
  strong.textContent = pretty(landuseClasses[k]);
  $("landuse-top").append(strong, ` ${pct(land[k])}`);
  bars($("landuse"), landuseClasses.map((c, i) => ({ label: pretty(c), p: land[i] })), k);
  if (hasImagenet) bars($("imagenet"), topk(inet, 5).map((t) => ({ label: imagenetClasses[t.index], p: t.p })), 0);
  else $("imagenet").textContent = "This model has no ImageNet output.";

  const orig = $("original");
  if (sample) {
    const said = sample.original_top5.slice(0, 3).map(([n, p]) => `${n} ${pct(p)}`).join(", ");
    orig.textContent = `Before fine-tuning, the original ResNet-18 said: ${said}`
      + (turns % 4 ? " (for the image unrotated)." : ".");
  } else {
    orig.textContent = "";
  }
  const turned = turns % 4 ? `, turned ${90 * (turns % 4)}°` : "";
  $("caption").textContent = `${current.label}${turned}`;
  setStatus(`${describeBackend()} · ${lastMs.toFixed(0)} ms for this image · ${pixels.w} × ${pixels.h} pixels in, ${resizeNote}`);
}

function show(pixels: Pixels, sample: Sample | null, label: string) {
  current = { pixels, sample, turns: 0, label };
  for (const b of $("strip").querySelectorAll("button"))
    b.setAttribute("aria-pressed", String(b.dataset.name === sample?.name));
  rotateBtn.disabled = false;
  void classify();
}

// ------------------------------------------------------------------ inputs

async function sampleClicked(s: Sample) {
  show(decoded.get(s.name)!, s, `UC Merced test image: ${pretty(s.name)} (${s.source.split("/")[1]})`);
}

/** A photo: centre square, scaled to at most 256 × 256 in a canvas (PLAN Stage 3). */
async function fileChosen(file: File) {
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const side = Math.min(bmp.width, bmp.height), size = Math.min(side, 256);
    const c = new OffscreenCanvas(size, size), ctx = c.getContext("2d")!;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bmp, (bmp.width - side) / 2, (bmp.height - side) / 2, side, side, 0, 0, size, size);
    show(fromRGBA(ctx.getImageData(0, 0, size, size).data, size, size), null, `Your image: ${file.name}`);
  } catch (e) {
    setStatus(`Could not read ${file.name} as an image: ${e}`, true);
  }
}

function wireInputs() {
  const strip = $("strip");
  for (const s of samples) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.name = s.name;
    b.title = pretty(s.name);
    b.setAttribute("aria-pressed", "false");
    const img = document.createElement("img");
    img.id = `thumb-${s.name}`;
    img.alt = pretty(s.name);
    b.append(img);
    b.addEventListener("click", () => void sampleClicked(s));
    strip.append(b);
  }
  const file = $<HTMLInputElement>("file"), drop = $("drop");
  file.addEventListener("change", () => file.files?.[0] && void fileChosen(file.files[0]));
  for (const t of ["dragenter", "dragover"])
    document.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); });
  for (const t of ["dragleave", "drop"])
    document.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); });
  document.addEventListener("drop", (e) => {
    const f = (e as DragEvent).dataTransfer?.files?.[0];
    if (f) void fileChosen(f);
  });
  rotateBtn.addEventListener("click", () => {
    if (!current) return;
    current.pixels = rotate90(current.pixels);
    current.turns += 1;
    void classify();
  });
  selftestBtn.addEventListener("click", () => void selfTest());
  const modelFile = $<HTMLInputElement>("model-file");
  modelFile.addEventListener("change", () => modelFile.files?.[0] && void ownModel(modelFile.files[0]));
}

/** The golden probes, through this browser's backend: the page checks itself. */
async function selfTest() {
  const out = $("selftest-result");
  selftestBtn.disabled = true;
  out.className = "";
  out.textContent = "Running the 23 golden probes…";
  try {
    const golden = await json<Golden>("golden.json");
    const t0 = performance.now();
    const r = await checkGolden(golden, (c) => decoded.get(c)!, run);
    const ms = (performance.now() - t0) / r.total;
    out.className = r.failures.length ? "bad" : "ok";
    out.textContent = r.failures.length
      ? `${r.passed} of ${r.total} probes agree with PyTorch. ${r.failures.join("; ")}`
      : `All ${r.total} probes agree with PyTorch on ${describeBackend()}: largest logit difference `
        + `${r.maxDiff.toExponential(1)} (tolerance ${golden.tolerance}), same top-1; ${ms.toFixed(0)} ms each.`;
  } catch (e) {
    out.className = "bad";
    out.textContent = `Self-test failed to run: ${e}`;
  } finally {
    selftestBtn.disabled = false;
  }
}

// ------------------------------------------------------------------ start

async function fetchBytes(path: string, tries = 3): Promise<Uint8Array> {
  for (let i = 1; ; i++) {
    try {
      const res = await fetch(path);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return new Uint8Array(await res.arrayBuffer());
    } catch (e) {
      if (i >= tries) throw new Error(`${path}: ${e}`);
      await new Promise((r) => setTimeout(r, 300 * i));
    }
  }
}

/** Each bundled PNG is fetched once: decoded exactly for the model, and shown as its thumbnail. */
async function loadSamples() {
  const queue = [...samples];
  const worker = async () => {
    for (let s; (s = queue.shift()); ) {
      const bytes = await fetchBytes(s.file);
      decoded.set(s.name, await decodePNG(bytes));
      $<HTMLImageElement>(`thumb-${s.name}`).src =
        URL.createObjectURL(new Blob([bytes as Uint8Array<ArrayBuffer>], { type: "image/png" }));
    }
  };
  await Promise.all(Array.from({ length: 4 }, worker));
}

async function main() {
  try {
    const sj = await json<{ credit: string; samples: Sample[] }>("samples.json");
    samples = sj.samples;
    $("credit").textContent = `Images: ${sj.credit}`;
    [landuseClasses, imagenetClasses] = await Promise.all([
      json<string[]>("landuse_classes.json"), json<string[]>("imagenet_classes.json")]);
    wireInputs();
    await loadSamples();
    modelBytes = await fetchModel();
    await makeSession();
    selftestBtn.disabled = false;
    setStatus(`Ready: ${describeBackend()}. Pick an image.`);
    await sampleClicked(samples[1]);
  } catch (e) {
    setStatus(`Could not start: ${e}`, true);
    console.error(e);
  }
}

void main();
