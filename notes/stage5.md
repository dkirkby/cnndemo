# Stage 5 — publish

23 December 2026.

## 1. Done

| | |
| --- | --- |
| the model | `published/model.onnx`, 46,798,488 bytes, no longer ignored by git. `cnndemo export` now writes its SHA-256 to `metrics.json` (`published.onnx_sha256`), and `verify` checks it. Re-exported before committing: byte-identical to the Stage 2 file (same hash in the manifest). |
| `published/CREDITS.md` | UC Merced (Yang & Newsam 2010; USGS National Map, public domain; the Hugging Face copy's CC0), ResNet-18 (He et al. 2016; torchvision, BSD-3) with the ImageNet note (PLAN §7), ImageNet (Russakovsky et al. 2015), onnxruntime-web (MIT). No everyday photos to credit. It is in `published/`, so the manifest lists it and the page serves it (a footer link). |
| README | the demo's address; the ImageNet-derived model stated plainly, with the command that regenerates it |

| the release | tag `v1.0.0` on `ea42bdd`, pushed with the instructor's approval |
| GitHub Pages | source set to "GitHub Actions" (instructor's approval). Deployed by the workflow run by hand on `main` (the same commit as the tag): the build's golden test passed on the Linux runner, 23/23, max difference 3.51 × 10⁻⁵. |
| the live page | https://dkirkby.github.io/cnndemo/ checked in Chrome on 23 December: loads, 1 thread (Pages sets no isolation headers), the self-test passes 23/23 at 3.5 × 10⁻⁵, every request is to its own host, `CREDITS.md` is served |

## 2. Still open

- **UC Merced's homepage**, `weegee.vision.ucmerced.edu`, timed out again
  on 23 December, so its own terms and citation request are still unread.
  `CREDITS.md` says so. The 21 bundled images rest on the USGS's
  public-domain statement and the mirror's CC0.
- **Deploying from a tag needs one more setting.** GitHub's default rule
  on the `github-pages` environment lets only the default branch deploy, so
  the `v1.0.0` run built and tested but its deploy was rejected. Until the
  environment allows `v*` tags (repo Settings, Environments, github-pages,
  deployment branches and tags), release by running the workflow on `main`
  by hand, as below.
