from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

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

    def test_old_lama_used_until_new_one_downloaded(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(models, "model_dir", return_value=Path(td)), \
                mock.patch.object(models, "onnx_ok", return_value=True):
            old, new = Path(td) / "lama_fp32.onnx", Path(td) / models.MODELS["lama"]["file"]
            self.assertFalse(models.is_available("lama"))
            self.assertFalse(models.is_outdated("lama"))
            old.write_bytes(b"old")
            self.assertTrue(models.is_available("lama"))
            self.assertTrue(models.is_outdated("lama"))
            self.assertEqual(models.installed_path("lama"), old)

            resp = mock.MagicMock()
            resp.__enter__.return_value = resp
            resp.headers = {}
            with mock.patch("urllib.request.urlopen", return_value=resp):
                resp.read.side_effect = [b"x" * 10, b""]  # 실패하면 예전 모델은 그대로
                with self.assertRaises(RuntimeError):
                    models.download("lama")
                self.assertTrue(old.is_file())
                resp.read.side_effect = [b"x" * 1_000_001, b""]
                models.download("lama")
            self.assertEqual([p.name for p in Path(td).iterdir()], [new.name])
            self.assertFalse(models.is_outdated("lama"))

    def test_only_old_lama_skips_directml_and_threads_limited(self):
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as td, mock.patch.object(models, "model_dir", return_value=Path(td)), \
                mock.patch.object(models, "available_gpu_providers", return_value=["DmlExecutionProvider"]), \
                mock.patch.object(models, "_sessions", {}), mock.patch.object(ort, "InferenceSession") as sess:
            (Path(td) / "lama_fp32.onnx").write_bytes(b"x")
            models._session("lama")
            models._sessions.clear()
            models.model_path("lama").write_bytes(b"x")
            models._session("lama")
            old, new = sess.call_args_list
            self.assertEqual(old.kwargs["providers"], ["CPUExecutionProvider"])
            self.assertEqual(new.kwargs["providers"][0], "DmlExecutionProvider")
            self.assertLessEqual(new.args[1].intra_op_num_threads, 4)

    def test_directml_models_never_run_at_the_same_time(self):
        import time

        running, peak = [], []

        class Sess:
            def get_providers(self):
                return ["DmlExecutionProvider", "CPUExecutionProvider"]

            def run(self, *_):
                running.append(1)
                peak.append(len(running))
                time.sleep(0.02)
                running.pop()

        with mock.patch.object(models, "_session", return_value=Sess()):
            ts = [threading.Thread(target=models._run_with_fallback, args=(k, {})) for k in ("detector", "bubble_detector") * 3]
            [t.start() for t in ts]
            [t.join() for t in ts]
        self.assertEqual(peak, [1] * 6)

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
        # Feathered transition pixel right outside mask edge is softly blended (>0 and <255)
        self.assertGreater(int(out[50, 39, 2]), 0)
        self.assertLess(int(out[50, 39, 2]), 255)
        in_upscales = [interp for sh, ds, interp in calls if ds == (512, 512) and sh[0] < 512 and sh[1] < 512]
        self.assertTrue(in_upscales)
        self.assertTrue(all(i == cv2.INTER_CUBIC for i in in_upscales))

    def test_whole_bubble_boxes_reported_separately(self):
        labels = np.array([[0, 1, 0, 2]])
        boxes = np.array([[[10, 10, 90, 90], [30, 30, 70, 70], [0, 0, 5, 5], [100, 100, 150, 140]]], np.float32)
        scores = np.array([[0.9, 0.8, 0.1, 0.7]], np.float32)
        sess = mock.Mock()
        sess.get_inputs.return_value = [mock.Mock()]
        whole: list = []
        with mock.patch.object(models, "_session", return_value=sess), mock.patch.object(
            models, "_run_with_fallback", return_value=(labels, boxes, scores)
        ):
            got = models.detect_bubbles(Image.new("RGB", (200, 200)), bubbles_out=whole)
        self.assertEqual(whole, [(10, 10, 90, 90)])  # 신뢰도 낮은 것은 제외, 글자 박스는 그대로
        self.assertEqual([b[4] for b in got], ["bubble", "narration"])

    def test_resize_mask_keeps_thin_strokes_when_shrinking(self):
        for x in range(100, 112):  # 위치에 따라 최근접 축소로는 사라지던 1px 세로획
            m = np.zeros((1500, 1500), np.uint8)
            m[50:-50, x] = 1
            out = models._resize_mask(m, 512)
            self.assertEqual(out.shape, (512, 512))
            self.assertTrue(out[20:-20].any(axis=1).all(), x)
            self.assertLessEqual(int(out.sum(axis=1).max()), 2)
        # 한 변만 512보다 큰 경우(좁은 페이지)
        m = np.zeros((1500, 300), np.uint8)
        m[701, :] = 1
        self.assertTrue(models._resize_mask(m, 512).any(axis=0).all())
        # 확대할 때는 값이 0/1 그대로
        m = np.zeros((100, 100), np.uint8)
        m[40:60, 40:60] = 1
        self.assertEqual(set(np.unique(models._resize_mask(m, 512))), {0, 1})

    def test_device_controls_and_gpu_fallback(self):
        orig_mode = models.get_device_mode()
        try:
            models.set_device("cpu")
            self.assertEqual(models.get_device_mode(), "cpu")
            self.assertIn("CPU", models.active_device_label())

            models._sessions["detector"] = object()
            models.set_device("auto")
            self.assertNotIn("detector", models._sessions)

            with mock.patch.object(models, "available_gpu_providers", return_value=["DmlExecutionProvider"]):
                self.assertEqual(models.active_device_label(), "GPU (DirectML)")

            class FailingGpuSess:
                def get_providers(self):
                    return ["DmlExecutionProvider", "CPUExecutionProvider"]

                def run(self, _, feed):
                    raise RuntimeError("DML boom")

            class OkCpuSess:
                def get_providers(self):
                    return ["CPUExecutionProvider"]

                def run(self, _, feed):
                    return ["ok"]

            def fake_session(key, force_cpu=False):
                return OkCpuSess() if force_cpu else FailingGpuSess()

            with mock.patch.object(models, "_session", side_effect=fake_session):
                self.assertEqual(models._run_with_fallback("detector", {}), ["ok"])
        finally:
            models.set_device(orig_mode)


if __name__ == "__main__":
    unittest.main()
