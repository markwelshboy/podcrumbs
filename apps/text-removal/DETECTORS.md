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
