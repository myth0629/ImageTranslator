from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import models


class TestModels(unittest.TestCase):
    def test_merge_overlaps(self):
        merged = models._merge_overlaps([[0, 0, 100, 100], [20, 20, 120, 120], [300, 300, 350, 350]])
        self.assertEqual(len(merged), 2)
        self.assertIn([0, 0, 120, 120], merged)
        self.assertIn([300, 300, 350, 350], merged)

    def test_encode_decode_mask_round_trip(self):
        mask = np.zeros((32, 48), dtype=np.uint8)
        mask[8:20, 10:30] = 255
        encoded = models.encode_mask(mask)
        self.assertIsInstance(encoded, str)
        decoded = models.decode_mask(encoded)
        self.assertTrue(np.array_equal(mask, decoded))
        self.assertIsNone(models.encode_mask(None))
        self.assertIsNone(models.decode_mask(None))

    def test_locks_exist(self):
        self.assertIn("detector", models._run_locks)
        self.assertIn("lama", models._run_locks)
        self.assertIsNotNone(models._download_lock)

    def test_download_cleans_up_part_on_incomplete_and_cancel(self):
        with tempfile.TemporaryDirectory() as td:
            fake_dst = Path(td) / "test.onnx"
            part = fake_dst.with_suffix(fake_dst.suffix + ".part")

            class FakeResp:
                headers = {"Content-Length": "2000000"}

                def __init__(self, chunks):
                    self.chunks = iter(chunks)

                def read(self, n):
                    return next(self.chunks, b"")

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    pass

            with mock.patch.object(models, "model_path", return_value=fake_dst):
                with mock.patch("urllib.request.urlopen", return_value=FakeResp([b"x" * 1000])):
                    with self.assertRaises(RuntimeError):
                        models.download("detector")
                self.assertFalse(fake_dst.exists())
                self.assertFalse(part.exists())

                stop = threading.Event()
                stop.set()
                with mock.patch("urllib.request.urlopen", return_value=FakeResp([b"x" * 1024])):
                    with self.assertRaises(InterruptedError):
                        models.download("detector", stop_event=stop)
                self.assertFalse(fake_dst.exists())
                self.assertFalse(part.exists())

    def test_lama_inpaint_upscale_cubic_and_no_overlap_overwrite(self):
        calls = []
        orig_resize = cv2.resize

        def spy_resize(src, dsize, *a, **kw):
            if src.ndim == 3:
                calls.append((src.shape[:2], dsize, kw.get("interpolation")))
            return orig_resize(src, dsize, *a, **kw)

        class FakeIn:
            def __init__(self, name, shape):
                self.name, self.shape = name, shape

        class FakeLamaSess:
            def __init__(self):
                self.n = 0

            def get_inputs(self):
                return [FakeIn("img", (1, 3, 512, 512)), FakeIn("msk", (1, 1, 512, 512))]

            def run(self, _, feed):
                self.n += 1
                color = np.array([255, 0, 0] if self.n == 1 else [0, 255, 0], dtype=np.float32)
                return [np.broadcast_to(color[:, None, None], (1, 3, 512, 512)).copy()]

        img = np.zeros((300, 300, 3), dtype=np.uint8)
        mask = np.zeros((300, 300), dtype=np.uint8)
        mask[40:60, 40:60] = 255
        mask[40:60, 140:160] = 255

        with mock.patch.object(models, "_session", return_value=FakeLamaSess()), mock.patch.object(
            cv2, "resize", side_effect=spy_resize
        ):
            out = models.lama_inpaint(img, mask)

        self.assertEqual(tuple(out[50, 50]), (0, 0, 255))
        self.assertEqual(tuple(out[50, 150]), (0, 255, 0))
        in_upscales = [interp for sh, ds, interp in calls if ds == (512, 512) and sh[0] < 512 and sh[1] < 512]
        self.assertTrue(in_upscales)
        self.assertTrue(all(i == cv2.INTER_CUBIC for i in in_upscales))


if __name__ == "__main__":
    unittest.main()
