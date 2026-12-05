# Text-removal detector benchmarking

Detection is independent of restoration. Existing commands default to PaddleOCR on the original image. Paddle now also retains detection-only polygons where recognition failed.

Start with detection only on a representative batch:

```bash
sl run text-remove ~/watermarks/ detection_benchmark \
  --output-dir ~/watermark_results/ -- \
  --detectors paddle florence qwen3vl-8b \
  --preprocess original clahe --detect-target timestamps \
  --compare-detectors --dry-run
```

Open report.html in the returned directory. Each image has detection_all.png (cyan Paddle, orange Florence, magenta Qwen), detection_selected.png, mask.png, and optional per-detector overlays and masks. The banner counts raw candidate polygons (including duplicates from multiple views) and spatially grouped regions separately. Small colored markers show multiple backends contributing overlapping boxes. The report links full-size images, shows per-detector counts, time and mask coverage, and includes an expandable source-coordinate candidate table. detection-comparison.csv and metadata.json preserve results and provenance. Counts are not measured precision/recall.

Options:

- `--detectors paddle florence qwen3vl-8b`: select any subset. Florence uses the official native Transformers conversion of Microsoft Florence-2-large-ft with OCR_WITH_REGION; Qwen3-VL-8B uses BF16 and normalized 0–1000 boxes.
- `--preprocess original clahe`: apply local contrast enhancement only to temporary detection views.
- `--detection-scale full tiled`: add overlapping 1024-pixel source tiles (20% overlap). Tiling applies to every selected detector, so first compare full views, then try tiled OCR for fine timestamps.
- `--detect-target timestamps|overlays|all-text`: only controls the Qwen semantic prompt. Paddle and Florence remain general text detectors.
- `--fusion union`: high-recall union of polygons; may include scene text. This is the default.
- `--fusion semantic-guided`: requires Qwen. Keep OCR polygons overlapping Qwen regions and fall back to the Qwen box when the spatial coverage heuristic is insufficient. Qwen misses can exclude real overlays. Review before editing.
- `--include-regex` and `--exclude-regex`: strict filters on recognized text; include-regex can exclude unreadable candidates.
- `--compare-detectors`: individual overlay and mask outputs, without changing fusion.
- `--dry-run`: skip all restoration models.
- `--ocr-device cuda`: optional Paddle GPU execution; default CPU.

For actual repair use the same controls with `--editors klein` instead of `--dry-run`. Keep output directories separate from inputs. Models load sequentially across the batch; detection backends are released before the editors run. They do not need to coexist in VRAM.

Preparation cache keys cover source image bytes, configuration, and detector implementation. Changed preparation invalidates existing editor outputs for that image. All detections map back to the EXIF-normalized source; enhancement is never applied to restored pixels. A requested detector failure is explicit and prevents editing the affected image.

CPU-only regression tests on an existing Podcrumbs environment:

```bash
python apps/text-removal/test_detectors.py
```

The detector backends use the existing Transformers dependencies; live GPU compatibility and quality require validation. Qwen/Florence scores are unavailable and are stored as null, not fabricated confidence. Stroke-level CRAFT/Surya and direct Qwen-Image-2.1 editing are future experiments.


## Paddle-only sensitivity and angled text

Defaults are unchanged: `text_det_thresh: 0.20`, `text_det_box_thresh: 0.35`, `text_det_unclip_ratio: 1.5`, `text_det_limit_side_len: 2560`. The governed CLI now exposes optional overrides `--det-thresh`, `--det-box-thresh`, `--det-unclip-ratio`, `--det-limit-side-len`, and `--clahe-clip-limit`.

```bash
sl run text-remove ~/watermarks/ paddle_angled --output-dir ~/watermark_results/ -- \
  --detectors paddle --preprocess original clahe --rotations 0 -45 45 \
  --det-thresh 0.15 --det-box-thresh 0.25 --compare-detectors --dry-run
```

`--rotations` defaults to 0 and accepts 0, ±15, ±30, ±45, ±60, ±90 and 180 degrees. Positive angles are counterclockwise. Rotations apply only to Paddle and to each selected full/tile/preprocessing view. Expanded rotation canvases preserve the original corners. Inverse affine transforms restore polygon coordinates before any repair mask is built. Mostly-padding detections are rejected; source images are never rotated for editing. Raw pass geometry remains in view coordinates, with the inverse transform and tile offset in `detection_passes`. Per-view counts/timings and candidate provenance appear in the HTML report. Raw candidate counts include repeated detections; grouped region counts merge nearby candidates.

The PP-OCRv6 3.x pipeline exposes four-point rotated detection quadrilaterals through dt_polys/rec_polys. We do not pass the legacy 2.x det_box_type='poly' parameter. For straight diagonal text, quadrilaterals are appropriate; true arbitrary-vertex contours would require a separately validated detector integration.
