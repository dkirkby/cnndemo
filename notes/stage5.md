# Stage 5 — publish

23 December 2026.

## 1. Done

| | |
| --- | --- |
| the model | `published/model.onnx`, 46,798,488 bytes, no longer ignored by git. `cnndemo export` now writes its SHA-256 to `metrics.json` (`published.onnx_sha256`), and `verify` checks it. Re-exported before committing: byte-identical to the Stage 2 file (same hash in the manifest). |
| `published/CREDITS.md` | UC Merced (Yang & Newsam 2010; USGS National Map, public domain; the Hugging Face copy's CC0), ResNet-18 (He et al. 2016; torchvision, BSD-3) with the ImageNet note (PLAN §7), ImageNet (Russakovsky et al. 2015), onnxruntime-web (MIT). No everyday photos to credit. It is in `published/`, so the manifest lists it and the page serves it (a footer link). |
| README | the demo's address; the ImageNet-derived model stated plainly, with the command that regenerates it |

## 2. Still open

- **UC Merced's homepage**, `weegee.vision.ucmerced.edu`, timed out again
  on 23 December, so its own terms and citation request are still unread.
  `CREDITS.md` says so. The 21 bundled images rest on the USGS's
  public-domain statement and the mirror's CC0.
- **The release tag, and Pages online**: pending the instructor's go-ahead
  (see the session); recorded here once done.
