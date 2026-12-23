# Stage 3 — the browser demo

22 December 2026, on the instructor's laptop (Apple M1 Max, macOS 15.3,
Chrome), with onnxruntime-web 1.31.1, Vite 8.4.5, TypeScript 7.1.2 and vitest
5.1.2. The Node measurements are in [`stage3.json`](stage3.json), written by
`npm run record` in `frontend/`.

**Summary.** `frontend/` is the page: one HTML file, TypeScript, and
onnxruntime-web's WebAssembly build, all served from the same origin as the
model. The golden-probe test passes in Node: 23 of 23 probes, largest logit
difference 3.51 × 10⁻⁵ against a tolerance of 10⁻⁴, the same as Python's
onnxruntime. The page runs the same check in the browser, from a button, and
it passed in Chrome with 4 threads (local server) and with 1 thread (a plain
static server under a subpath, as GitHub Pages serves it). The instructor then
checked it by hand in Chrome and Safari, and with the network off (§4).
**Left for Stage 5:** Pages itself, which needs the model committed.

## 1. What was built

| | |
| --- | --- |
| `uv run cnndemo samples` | `published/samples/<class>.png`: the 21 UC Merced test images that are golden.json's whole-image probes, losslessly converted; each is checked to decode to its probe's pixel SHA-256. `published/samples.json`: their sources, the credit line, and **the unmodified ResNet-18's ImageNet top 5** for each (PLAN 5.6), the page's fixed caption. `verify` checks the PNGs again, and the manifest now lists `samples/`. |
| `frontend/src/core.ts` | pixels as (3, H, W) uint8; exact quarter turns, crops and the half-size slice; softmax; the golden-probe check, the same as `cnndemo verify`'s |
| `frontend/src/png.ts` | a 90-line PNG decoder (8-bit RGB or RGBA) on the platform's `DecompressionStream`. The bundled images are decoded by it, not by a canvas, because a canvas may change pixels (colour management, or the anti-fingerprinting noise some browsers add), and the probes need them exact. Student uploads do go through a canvas: they have no golden values. |
| `frontend/src/main.ts` | the page (PLAN Stage 3): two strips of inputs (the 21 samples; the student's own image, centre-cropped and scaled to at most 256 × 256), the 21 land-use probabilities, the ImageNet head's top 5, the original model's caption for bundled images, a rotate button, a status line with the backend and the time per image, and the self-test |
| `frontend/tests/golden.test.ts` | `npm test`: pixel operations, every PNG against its probe's SHA-256, then all 23 probes through onnxruntime-web in Node |
| `.github/workflows/pages.yml` | builds, runs the tests, and publishes `frontend/dist` to Pages, on a `v*` tag or by hand; it stops early, with a message, until `published/model.onnx` is committed |

**Everyday photos: none yet.** The instructor chose to build without them
(22 December 2026); the page works with the samples and uploads. PLAN 9's open
item stands: each photo is approved before it is downloaded.

## 2. Measurements

| | |
| --- | --- |
| Node, WebAssembly, 1 thread | 23/23 probes, max difference **3.51 × 10⁻⁵**; **101.5 ms** per 256 × 256 image (median of 10) |
| Chrome, local `vite preview` (cross-origin isolated, 4 threads) | 23/23, max difference 3.5 × 10⁻⁵; 30–75 ms per image when Chrome was not under automation's debugger (observed in the status line, not recorded by a script) |
| Chrome, static server under `/cnndemo/` (not isolated, 1 thread, as on Pages) | 23/23, max difference 3.5 × 10⁻⁵; about 120 ms per image (observed) |
| download | `model.onnx` 46.8 MB, `ort-wasm-simd-threaded.wasm` 14.8 MB (3.9 MB gzipped), the page's script 85 kB; the 21 PNGs 2.4 MB |

The browser timings are observations, not a record: they swung between 30
and 450 ms while Claude in Chrome's debugger was attached, which slows
WebAssembly. Read the status line by hand on the lecture laptop.

**Rotation (E-E) works as it should on the one image tried:** storage tanks
stays storage tanks at all four quarter turns.

## 3. Where this changed the plan

- **WebGPU is dropped.** In Chrome with onnxruntime-web 1.31.1, the WebGPU
  session was created but failed on its first run, in the graph's Div right
  after the uint8 input's Cast ("no GPU data for input"). Making it work
  would mean a float32 input, which changes the Stage 2 interface. The page
  therefore uses the WebAssembly-only build, `onnxruntime-web/wasm`, which
  also halves the runtime's download (14.8 MB rather than the WebGPU build's
  29.5 MB). The status line reports WebAssembly and its thread count.
- **Threads need cross-origin isolation**, which GitHub Pages cannot provide
  (it sets no COOP/COEP headers). So Pages runs on 1 thread, about 120 ms per
  image; `npm run preview`, which sends the headers, runs on up to 4.
- **"Offline after the first load"** holds without a service worker: once the
  page has loaded, everything it does is local, and every request it makes
  is to its own origin (checked: one host in the resource list). Reloading
  the page with the network unplugged needs the local server, which is the
  lecture hall's route anyway.
- **onnxruntime-web ships no LICENSE file.** Its package.json says MIT and
  its bundle's header names Microsoft; `frontend/licences/onnxruntime-web.txt`
  carries the MIT text, and the build copies it to `licences/`.

## 4. Still to do for the exit

- ~~Chrome, by hand~~: **done by the instructor**, 22 December 2026, with
  `npm run preview`: "everything looks good in chrome".

- ~~Safari, by hand~~: **checks pass**, instructor, 22 December 2026.
- ~~`npm run preview` with the network off~~: **passes**, instructor,
  22 December 2026.
- Pages, online: needs the model committed (Stage 5), and Pages set to
  "GitHub Actions" in the repo's settings. **This is the one exit item left,
  and it moves to Stage 5.**
