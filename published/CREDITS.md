# Credits

What this repository and its demo page contain that it did not create, and
on what terms. The code is MIT-licensed (`LICENSE`).

## UC Merced Land Use

The 21 test images in `samples/`, and the data every model here was trained
and tested on.

- Yi Yang and Shawn Newsam, *Bag-of-visual-words and spatial extensions for
  land-use classification*, ACM SIGSPATIAL International Conference on
  Advances in Geographic Information Systems (ACM GIS), 2010.
- The imagery is from the **USGS National Map**: "Map services and data
  available from U.S. Geological Survey, National Geospatial Program." The
  USGS describes its National Map data as free and in the public domain.
- Fetched from torchgeo's copy on Hugging Face
  (`huggingface.co/datasets/torchgeo/ucmerced`), whose card marks it CC0-1.0
  and says it is redistributed without modification. The dataset's own
  homepage, `weegee.vision.ucmerced.edu`, did not answer on 21, 22 or
  23 December 2026, so its own statement of terms and its citation request
  have not been read at the source (`notes/stage0.md` §1).

## ResNet-18 and its ImageNet weights

`model.onnx` (SHA-256 `4fa4bac493276c83e85ec21539fde46791e4e08e7af6bfff3c206ccaa7ad9b3f`) is torchvision's
ResNet-18, fine-tuned here, and it keeps torchvision's original 1000-class
ImageNet layer unchanged; `imagenet_classes.json` is torchvision's list of
those classes.

- Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun, *Deep residual
  learning for image recognition*, CVPR 2016.
- torchvision (BSD-3-Clause), `ResNet18_Weights.IMAGENET1K_V1`.
- **The weights were trained on ImageNet**, whose terms allow its use for
  non-commercial research and education. torchvision leaves it to the user
  to decide what that means for weights trained on it. This model is
  derived from them, and is published **for education**, as a course case
  study. `uv run cnndemo all` regenerates it from torchvision's weights
  (README).
- ImageNet: Olga Russakovsky et al., *ImageNet Large Scale Visual
  Recognition Challenge*, IJCV 2015.

## The demo page

- **onnxruntime-web** 1.31.1 (MIT, Microsoft), built into the page;
  its licence is in `licences/onnxruntime-web.txt` of the build.
- **Everyday photos: none.** The page bundles no photographs other than the
  UC Merced images above.
