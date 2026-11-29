# PCB inspection pipeline (reference mode)

Small, pure, type-hinted functions — each one independently unit-testable on
numpy arrays, with every tunable number read from `config.yaml`. Run end to
end via `app.core.pipeline.inspect()`, or from the command line with
`scripts/inspect_one.py`.

## Pipeline steps and the syllabus topic each one demonstrates

| Step | Module | Syllabus topic |
|------|--------|-----------------|
| Load image | `io.py` | Image decoding, colour-space representation (BGR uint8) |
| Copper segmentation | `copper_map.py` | **Colour-space transform** (BGR→LAB, isolating the a\* channel where copper reads redder than the board), **Gaussian smoothing**, **Otsu thresholding** (automatic bimodal histogram split), **morphological opening** (erosion then dilation to remove speckle noise) |
| Product matching | `products.py` | **SIFT** keypoint detection and descriptors, **FLANN** approximate nearest-neighbour matching, **Lowe's ratio test** (rejecting ambiguous matches), **RANSAC homography estimation** (robust fitting under outliers) |
| Alignment | `align.py` | **Perspective warping** (`cv2.warpPerspective` under a homography), **affine motion estimation** (`cv2.findTransformECC`, translation-only, for sub-tile registration refinement) |
| Tiling | `tiling.py` | Spatial partitioning of a large image into overlapping windows (needed because SIFT/ECC and morphology are evaluated locally, and because Otsu/registration residue is non-uniform across a 2000px+ board) |
| Tile comparison | `compare.py` | **Boolean set operations** on binary masks (`ref & ~test`, `test & ~ref`), **morphological gradient** (edge-band exclusion), **morphological opening**, **connected-component labelling and region properties** (`skimage.measure.label`/`regionprops`) |
| Merge | `merge.py` | **IoU** (intersection-over-union) and bounding-box adjacency, used to de-duplicate one physical defect that straddles two overlapping tiles |
| Classification | `classify.py` | **Connected-component counting** (`cv2.connectedComponents`, 8-connectivity) and **contour hierarchy analysis** (`cv2.findContours` with `RETR_CCOMP`, parent/child relationships identify holes) to tell `open`/`short` (component count changes) apart from `pin_hole`/`mousebite`/`spur`/`spurious_copper` (hole presence and adjacency to existing copper) |
| Rendering | `render.py` | Image compositing and annotation (bounding boxes, colour-coded overlays, cropping) |
| Orchestration | `pipeline.py` | Ties every step together, measuring per-stage timings and building the shared `InspectionResult` |

## Key design notes

- **Copper map case detection** (`copper_map.to_copper_map`): decided by
  cross-channel pixel variance, not file extension — a real colour photo has
  substantial per-pixel variance across B/G/R, while a grayscale image
  (loaded as 3 identical channels) has none. This lets the same function
  handle both uploaded photos and `reference.png`/DeepPCB-style masks.
- **ECC performance**: `cv2.findTransformECC` is run on a quarter-scale copy
  of each tile (translation estimates scale linearly), which keeps the whole
  pipeline comfortably under the ~10s budget on a 2118×1661 board without
  changing the estimated motion model (`MOTION_TRANSLATION`, as specified).
- **Edge tolerance**: a thin band around every reference copper edge
  (`compare.edge_tolerance_px`) is excluded before diffing, so
  anti-aliasing/registration noise along true copper boundaries isn't
  reported as a defect.
- **Classification touch tests**: "touching background" (missing-copper
  case) vs "touching copper" (extra-copper case) are computed on a dilated
  copy of the defect region so a region that lost a couple of edge pixels to
  the edge-tolerance band above still reads as adjacent to the feature it's
  actually touching.
