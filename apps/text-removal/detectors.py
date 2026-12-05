"""Pluggable detection, multi-scale views, fusion and full-image review."""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = {"paddle": "#50e3ff", "florence": "#ffb347", "qwen3vl-8b": "#ed80ff"}
NAMES = {"paddle": "PaddleOCR", "florence": "Florence-2", "qwen3vl-8b": "Qwen3-VL"}


@dataclass
class Detection:
    polygon: list[list[int]]
    text: str
    score: float | None = None
    detector: str = "paddle"
    view: str = "original"
    kind: str = "text"

    @property
    def bbox(self):
        a = np.asarray(self.polygon)
        return tuple(int(x) for x in (a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()))


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersection(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    overlap = intersection(a, b)
    return overlap / max(1, area(a) + area(b) - overlap)


def normalize_polygon(poly, size, offset=(0, 0)):
    a = np.asarray(poly, dtype=float).copy()
    if a.ndim != 2 or a.shape[0] < 3 or a.shape[1] != 2 or not np.isfinite(a).all():
        return None
    w, h = size
    a[:, 0] = np.clip(a[:, 0], 0, w - 1)
    a[:, 1] = np.clip(a[:, 1], 0, h - 1)
    a = np.rint(a).astype(int)
    if cv2.contourArea(a.astype(np.int32)) < 1:
        return None
    return (a + np.asarray(offset)).tolist()


def bbox_polygon(box, size, normalized=False):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("Expected bbox_2d with four coordinates")
    x1, y1, x2, y2 = map(float, box)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid bounding box")
    if normalized:
        if not all(0 <= v <= 1000 for v in (x1, y1, x2, y2)):
            raise ValueError("Qwen bounding box outside normalized 0..1000 range")
        w, h = size
        x1, x2 = x1 * w / 1000, x2 * w / 1000
        y1, y2 = y1 * h / 1000, y2 * h / 1000
    return normalize_polygon([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], size)


def parse_qwen(raw, size):
    raw = raw.strip()
    fence = chr(96) * 3
    if raw.startswith(fence) and raw.endswith(fence):
        raw = raw[len(fence):-len(fence)].strip()
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("Qwen detector must return a JSON array")
    out = []
    for obj in data:
        if not isinstance(obj, dict):
            raise ValueError("Qwen detection is not an object")
        poly = bbox_polygon(obj.get("bbox_2d"), size, normalized=True)
        if poly is None:
            raise ValueError("Degenerate Qwen bounding box")
        out.append(Detection(poly, str(obj.get("text") or ""), detector="qwen3vl-8b",
                             kind=str(obj.get("type") or "overlay")))
    return out


def clahe(image, cfg):
    lab = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2LAB)
    op = cv2.createCLAHE(clipLimit=float(cfg.get("clip_limit", 2.0)),
                         tileGridSize=tuple(cfg.get("tile_grid_size", [8, 8])))
    lab[:, :, 0] = op.apply(lab[:, :, 0])
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def tile_starts(length, tile, stride):
    if length <= tile:
        return [0]
    return sorted(set(range(0, length - tile + 1, stride)) | {length - tile})


def views(image, cfg):
    spatial = cfg.get("scales", ["full"])
    tile = int(cfg.get("tile_size", 1024))
    overlap = float(cfg.get("tile_overlap", .2))
    if tile < 64 or not 0 <= overlap < 1:
        raise ValueError("Invalid tile size/overlap")
    stride = max(1, round(tile * (1 - overlap)))
    for mode in cfg.get("preprocess", ["original"]):
        if mode not in ("original", "clahe"):
            raise ValueError(f"Unknown detection view {mode}")
        im = image if mode == "original" else clahe(image, cfg.get("clahe", {}))
        if "full" in spatial:
            yield mode + "/full", im, (0, 0)
        if "tiled" in spatial:
            for y in tile_starts(im.height, tile, stride):
                for x in tile_starts(im.width, tile, stride):
                    if "full" in spatial and im.width <= tile and im.height <= tile:
                        continue
                    yield f"{mode}/tile-{x}-{y}", im.crop((x, y, min(x+tile, im.width), min(y+tile, im.height))), (x, y)


def rotate_view(image, angle):
    """Rotate without cropping; return exact inverse affine in view coordinates."""
    w, h = image.size
    m = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1.0)
    corners = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype=np.float64)
    transformed = cv2.transform(corners[None,:,:], m)[0]
    low = transformed.min(axis=0)
    high = transformed.max(axis=0)
    m[:,2] -= low
    nw, nh = np.ceil(high-low-1e-9).astype(int)+1
    rotated = cv2.warpAffine(np.asarray(image), m, (int(nw),int(nh)),
                            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(127,127,127))
    return Image.fromarray(rotated), cv2.invertAffineTransform(m)


def clip_polygon(poly, size):
    """Clip source-coordinate polygon to the actual tile, not synthetic padding."""
    points = np.asarray(poly, dtype=float).tolist()
    w,h = size
    for axis, bound, sign in ((0,0,1),(0,w-1,-1),(1,0,1),(1,h-1,-1)):
        if not points:
            return []
        output = []
        previous = points[-1]
        inside = sign*(previous[axis]-bound) >= 0
        for current in points:
            current_inside = sign*(current[axis]-bound) >= 0
            if current_inside != inside:
                t = (bound-previous[axis])/(current[axis]-previous[axis])
                crossing = [previous[i]+t*(current[i]-previous[i]) for i in (0,1)]
                crossing[axis] = bound
                output.append(crossing)
            if current_inside:
                output.append(current)
            previous, inside = current, current_inside
        points = output
    return points


def map_rotated_polygon(poly, inverse, tile_size, offset):
    points = np.asarray(poly, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2 or not np.isfinite(points).all():
        return None
    points = cv2.transform(points[None,:,:], inverse)[0]
    clipped = clip_polygon(points, tile_size)
    if len(clipped) < 3:
        return None
    original_area = cv2.contourArea(points.astype(np.float32))
    clipped_area = cv2.contourArea(np.asarray(clipped, dtype=np.float32))
    # Discard candidates predominantly in the synthetic rotation padding.
    if original_area <= 0 or clipped_area / original_area < .5:
        return None
    return normalize_polygon(clipped, tile_size, offset)


def detector_views(image, cfg, name):
    angles = list(dict.fromkeys(float(x) for x in cfg.get("rotations", [0]))) if name == "paddle" else [0]
    if not angles or not all(math.isfinite(a) and -180 <= a <= 180 for a in angles):
        raise ValueError("Invalid detector rotation angles")
    for view, tile, offset in views(image, cfg):
        for angle in angles:
            if angle == 0:
                yield view, tile, offset, tile.size, None
            else:
                rotated, inverse = rotate_view(tile, angle)
                yield f"{view}/rot{angle:+g}", rotated, offset, tile.size, inverse


class FlorenceDetector:
    def __init__(self, cfg):
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        self.torch = torch
        self.device = cfg.get("device", "cuda")
        self.dtype = torch.float32 if self.device == "cpu" else torch.float16
        # Official Transformers-converted Microsoft checkpoint avoids legacy
        # remote-code and KV-cache compatibility issues.
        model = cfg.get("model", "florence-community/Florence-2-large-ft")
        revision = cfg.get("revision")
        self.processor = AutoProcessor.from_pretrained(model, revision=revision)
        self.model = Florence2ForConditionalGeneration.from_pretrained(
            model, revision=revision, torch_dtype=self.dtype,
            attn_implementation="eager").to(self.device).eval()
        self.max_tokens = int(cfg.get("max_new_tokens", 1024))

    def detect(self, image):
        task = "<OCR_WITH_REGION>"
        inputs = self.processor(text=task, images=image, return_tensors="pt")
        inputs = {k: v.to(device=self.device, dtype=self.dtype) if v.is_floating_point()
                  else v.to(self.device) for k, v in inputs.items()}
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=self.max_tokens, num_beams=3, do_sample=False)
        raw = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        result = self.processor.post_process_generation(raw, task=task, image_size=image.size)[task]
        boxes, labels = result["quad_boxes"], result["labels"]
        if len(boxes) != len(labels):
            raise ValueError("Florence returned mismatched boxes and text")
        out = []
        for box, label in zip(boxes, labels):
            poly = normalize_polygon(np.asarray(box).reshape(-1, 2), image.size)
            if poly:
                out.append(Detection(poly, str(label), detector="florence"))
        return out, {"response": raw}


class QwenDetector:
    def __init__(self, cfg, target):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        self.device = cfg.get("device", "cuda")
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        model = cfg.get("model", "Qwen/Qwen3-VL-8B-Instruct")
        self.processor = AutoProcessor.from_pretrained(
            model, min_pixels=256*32*32, max_pixels=int(cfg.get("max_pixels", 2048*1024)))
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model, torch_dtype=dtype, attn_implementation="sdpa").to(self.device).eval()
        self.max_tokens = int(cfg.get("max_new_tokens", 2048))
        targets = {
            "timestamps": "artificial date/time stamps, digital camera timestamps, and overlaid dates or times",
            "overlays": "artificial text overlays, timestamps, captions and watermark lettering",
            "all-text": "all visible text, including text in the photographed scene",
        }
        self.prompt = (
            f"Locate every instance of {targets[target]} in this image. "
            "Inspect the corners and edges carefully for small, faint, partially transparent or unreadable text. "
            + ("Do not include natural scene text on clothing, objects, packaging or signs. " if target != "all-text" else "")
            + 'Return ONLY a JSON array of objects with keys "bbox_2d", "text", "type". '
            "Each bbox_2d must be a tight [x1,y1,x2,y2] with coordinates normalized to 0..1000 relative to this image. "
            "Use an empty text string if unreadable; do not invent text. Return [] only if no matching region is visible."
        )

    def detect(self, image):
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                     {"type": "text", "text": self.prompt}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=self.max_tokens, do_sample=False)
        raw = self.processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        try:
            return parse_qwen(raw, image.size), {"response": raw}
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid Qwen detection response: {raw[:1500]}") from exc


def detector_names(cfg):
    return list(dict.fromkeys(cfg.get("selected", ["paddle"])))


def detect_batch(paths, cfg, ocr_cfg, paddle_class, loader, log):
    """Backend-major execution. Release each model before loading the next."""
    results = {path: {"detections": [], "passes": [], "errors": []} for path in paths}
    for name in detector_names(cfg):
        if not paths:
            break
        model = None
        try:
            log(f"Loading detector: {name}")
            if name == "paddle":
                model = paddle_class(ocr_cfg)
            elif name == "florence":
                model = FlorenceDetector(cfg.get(name, {}))
            elif name == "qwen3vl-8b":
                model = QwenDetector(cfg.get(name, {}), cfg.get("target", "overlays"))
            else:
                raise ValueError(f"Unknown detector: {name}")
            for path in paths:
                try:
                    im = loader(path)
                    for view, image, offset, tile_size, inverse in detector_views(im, cfg, name):
                        start = time.perf_counter()
                        dets, raw = model.detect(image)
                        mapped = []
                        for d in dets:
                            poly = (normalize_polygon(d.polygon, tile_size, offset) if inverse is None
                                    else map_rotated_polygon(d.polygon, inverse, tile_size, offset))
                            if poly:
                                mapped.append(replace(d, polygon=poly, detector=name, view=view))
                        results[path]["detections"].extend(mapped)
                        results[path]["passes"].append({"detector": name, "view": view,
                            "count": len(mapped), "seconds": round(time.perf_counter()-start, 3), "raw": raw,
                            "tile_offset": list(offset), "tile_size": list(tile_size),
                            "view_to_tile_affine": inverse.tolist() if inverse is not None else [[1,0,0],[0,1,0]]})
                    log(f"{name}: {Path(path).name} — {sum(d.detector == name for d in results[path]['detections'])} candidates")
                except Exception as exc:
                    results[path]["errors"].append(f"{name}: {type(exc).__name__}: {exc}")
                    log(f"DETECTOR FAILED {name} {Path(path).name}: {exc}")
        except Exception as exc:
            log(f"DETECTOR LOAD FAILED {name}: {exc}")
            for path in paths:
                results[path]["errors"].append(f"{name}: {type(exc).__name__}: {exc}")
        finally:
            del model
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
    return results


def fuse(detections, mode):
    """Union or semantic gate with a broad-box fallback for incomplete coverage."""
    if mode == "union":
        return list(detections)
    if mode != "semantic-guided":
        raise ValueError(f"Unknown fusion mode: {mode}")
    semantic = [d for d in detections if d.detector == "qwen3vl-8b"]
    spatial = [d for d in detections if d.detector != "qwen3vl-8b"]
    chosen = []
    for s in semantic:
        matched = [d for d in spatial if intersection(d.bbox, s.bbox) / max(1, area(d.bbox)) >= .5]
        if matched:
            x1, y1, x2, y2 = s.bbox
            xmin, ymin = min(d.bbox[0] for d in matched), min(d.bbox[1] for d in matched)
            xmax, ymax = max(d.bbox[2] for d in matched), max(d.bbox[3] for d in matched)
            cw = max(0, min(xmax, x2)-max(xmin, x1))/max(1, x2-x1)
            ch = max(0, min(ymax, y2)-max(ymin, y1))/max(1, y2-y1)
            chosen.extend(d for d in matched if d not in chosen)
            if cw >= .85 and ch >= .75:
                continue
        chosen.append(s)
    return chosen


def review_overlay(image, detections, names, region_count, title):
    """Full-image overlay with a separate legend strip; never obscure corners."""
    w, h = image.size
    font_size = max(12, min(70, round(w/65)))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default(size=font_size)
    step = font_size + 10
    margin = max(6, font_size//2)
    banner = (len(names)+2)*step+2*margin
    out = Image.new("RGB", (w, h+banner), "#111820")
    out.paste(image, (0, banner))
    draw = ImageDraw.Draw(out)
    draw.text((margin, margin), title, font=font, fill="white")
    draw.text((margin, margin+step), f"{len(detections)} candidates / {region_count} groups", font=font, fill="white")
    for i, name in enumerate(names, 2):
        count = sum(d.detector == name for d in detections)
        enhanced = sum(d.detector == name and d.view.startswith("clahe") for d in detections)
        rotated = sum(d.detector == name and "/rot" in d.view for d in detections)
        suffix = f", {rotated} rotated" if rotated else ""
        draw.text((margin, margin+i*step), f"{NAMES.get(name,name)}: {count} ({enhanced} CLAHE{suffix})",
                  font=font, fill=COLORS.get(name, "white"))
    width = max(2, round(w/550))
    for d in detections:
        color = COLORS.get(d.detector, "white")
        x1, y1, x2, y2 = d.bbox
        box = (x1, y1+banner, x2, y2+banner)
        draw.rectangle(box, outline=color, width=width)
        pts = [(x, y+banner) for x, y in d.polygon]
        draw.line(pts+[pts[0]], fill=color, width=max(1,width//2))
        # Mark each contributing detector in a fixed slot so exact overlapping
        # boxes do not hide the fact that multiple detectors agreed.
        slot = list(COLORS).index(d.detector) if d.detector in COLORS else 0
        size = max(6, width*3)
        sx = max(0, min(w-3*size, x1)) + slot*size
        sy = max(banner, y1+banner-size)
        draw.rectangle((sx, sy, sx+size-1, sy+size-1), fill=color)
    return out
