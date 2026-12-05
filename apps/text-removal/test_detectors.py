"""CPU-only geometry, fusion and review regressions (no model downloads)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import cv2
import numpy as np

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))

from detectors import Detection, bbox_polygon, clahe, detect_batch, fuse, parse_qwen, review_overlay, views, rotate_view, map_rotated_polygon, detector_views
from remove_text import PaddleTextDetector, metadata_to_detections, prepare_image, write_report


def rect(box, name="paddle", text=""):
    x1, y1, x2, y2 = box
    return Detection([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], text, detector=name)


class FakeOCR:
    def predict(self, image):
        return [{"dt_polys": [[[10,10],[30,10],[30,20],[10,20]],
                              [[60,60],[90,60],[90,75],[60,75]]],
                 "rec_polys": [[[10,10],[30,10],[30,20],[10,20]]],
                 "rec_texts": ["12:30"], "rec_scores": [.95]}]


class GeometryTests(unittest.TestCase):
    def test_paddle_unrecognized_region_is_retained(self):
        detector = PaddleTextDetector({})
        detector._ocr = FakeOCR()
        detections, raw = detector.detect(Image.new("RGB",(100,100)))
        self.assertEqual(len(detections), 2)
        self.assertEqual(detections[0].text, "12:30")
        self.assertEqual(detections[1].bbox, (60,60,90,75))
        self.assertEqual(detections[1].kind, "unrecognized")
        self.assertEqual(len(raw[0]["dt_polys"]), 2)

    def test_qwen_coordinate_mapping_and_invalid_output(self):
        d = parse_qwen('[{"bbox_2d":[100,200,900,800],"text":"12:30","type":"timestamp"}]', (200,100))[0]
        self.assertEqual(d.bbox, (20,20,180,80))
        self.assertEqual(d.detector, "qwen3vl-8b")
        self.assertIsNone(d.score)
        self.assertEqual(parse_qwen("[]", (200,100)), [])
        with self.assertRaises(ValueError):
            parse_qwen('not JSON', (200,100))
        with self.assertRaises(ValueError):
            bbox_polygon([0,0,1100,200], (200,100), normalized=True)

    def test_tiled_views_cover_edges_and_clahe_does_not_mutate_input(self):
        image = Image.new("RGB", (1500,1100), (80,90,100))
        original = image.tobytes()
        enhanced = clahe(image,{})
        self.assertEqual(enhanced.size,image.size)
        self.assertEqual(original,image.tobytes())
        tiles = list(views(image, {"preprocess":["original","clahe"],"scales":["tiled"],"tile_size":1024}))
        self.assertTrue(any(offset == (476,76) for _,_,offset in tiles))
        self.assertTrue(all(tile.width <= 1024 and tile.height <= 1024 for _,tile,_ in tiles))
        self.assertTrue(any(name.startswith("clahe") for name,_,_ in tiles))

    def test_rotated_polygons_round_trip_and_padding(self):
        image = Image.new("RGB", (160, 100))
        polygon = np.array([[15, 20], [125, 25], [124, 39], [14, 34]], dtype=np.float64)
        for angle in (-45, 45, -90, 90, 180):
            rotated, inverse = rotate_view(image, angle)
            forward = cv2.invertAffineTransform(inverse)
            points = cv2.transform(polygon[None,:,:], forward)[0]
            self.assertTrue((points >= -1e-6).all())
            self.assertTrue((points[:,0] <= rotated.width-1+1e-6).all())
            self.assertTrue((points[:,1] <= rotated.height-1+1e-6).all())
            mapped = map_rotated_polygon(points, inverse, image.size, (30,40))
            self.assertEqual(mapped, (polygon.astype(int)+[30,40]).tolist())
        rotated, inverse = rotate_view(image, 45)
        padding = cv2.transform(np.array([[[-30.,-30.],[-15.,-30.],[-15.,-15.],[-30.,-15.]]]), cv2.invertAffineTransform(inverse))[0]
        self.assertIsNone(map_rotated_polygon(padding, inverse, image.size, (0,0)))

    def test_rotation_views_are_paddle_only_and_optional(self):
        image = Image.new("RGB", (160,100))
        cfg = {"rotations":[0,-45,45],"preprocess":["original","clahe"]}
        paddle = list(detector_views(image,cfg,"paddle"))
        self.assertEqual(len(paddle),6)
        self.assertEqual([v[0] for v in paddle[:3]], ["original/full","original/full/rot-45","original/full/rot+45"])
        self.assertEqual(len(list(detector_views(image,cfg,"florence"))),2)
        self.assertIsNone(list(detector_views(image,{},"paddle"))[0][-1])

    def test_fusion_retains_semantic_fallback(self):
        semantic = rect((50,50,150,75),"qwen3vl-8b")
        scene = rect((5,5,20,20))
        fragment = rect((50,50,65,75))
        precise = rect((50,51,149,74))
        self.assertEqual(fuse([scene,semantic,fragment],"union"),[scene,semantic,fragment])
        self.assertEqual(fuse([scene,semantic,fragment],"semantic-guided"),[fragment,semantic])
        self.assertEqual(fuse([scene,semantic,precise],"semantic-guided"),[precise])
        self.assertEqual(fuse([scene],"semantic-guided"),[])

    def test_review_keeps_entire_image_and_separate_header(self):
        image = Image.new("RGB",(800,500),"white")
        overlay = review_overlay(image,[rect((50,50,100,75))],["paddle"],1,"Review")
        self.assertEqual(overlay.width,image.width)
        self.assertGreater(overlay.height,image.height)
        self.assertEqual(image.getpixel((50,50)),(255,255,255))

    def test_mock_batch_tile_offsets(self):
        class Detector:
            def __init__(self, cfg):
                pass
            def detect(self, image):
                return [rect((10,10,20,20))], []
        path = Path("test.png")
        results = detect_batch([path],{"selected":["paddle"],"scales":["tiled"],"tile_size":100},
                               {},Detector,lambda p: Image.new("RGB",(180,100)),lambda s: None)
        self.assertEqual([d.bbox for d in results[path]["detections"]],[(10,10,20,20),(90,10,100,20)])
        self.assertFalse(results[path]["errors"])

    def test_preparation_reports_and_cache_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "sample.png"
            output = root / "out"
            output.mkdir()
            Image.new("RGB",(500,400),"white").save(src)
            cfg = {"detection":{"selected":["paddle","qwen3vl-8b"],"fusion":"union","compare":True},
                   "regions":{"mask_dilate_px":0},"output":{},"editors":{"klein":{}}}
            result = {"detections":[rect((100,100,130,120)),rect((300,300,350,320),"qwen3vl-8b")],
                      "passes":[],"errors":[]}
            item = prepare_image(src,root,output,cfg,result,False,"first")
            meta = json.loads((output/"sample"/"metadata.json").read_text())
            self.assertEqual(meta["all_detection_count"],2)
            self.assertEqual(len(metadata_to_detections(meta)),2)
            self.assertIsNone(metadata_to_detections(meta)[1].score)
            self.assertTrue((output/"sample"/"detection_all.png").is_file())
            self.assertTrue((output/"sample"/"detector_qwen3vl-8b_mask.png").is_file())
            self.assertEqual(prepare_image(src,root,output,cfg,None,False,"first")["status"],"prepared (cached)")
            final = output/"sample"/"final_klein.png"
            Image.new("RGB",(500,400)).save(final)
            item = prepare_image(src,root,output,cfg,result,False,"second")
            self.assertFalse(final.exists())
            write_report(output,[item],[],{})
            self.assertIn("All candidates", (output/"report.html").read_text())
            self.assertTrue((output/"detection-comparison.csv").is_file())


if __name__ == "__main__":
    unittest.main()
