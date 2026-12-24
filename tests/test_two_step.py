"""1차 스캔(박스만 찾기) → 박스 수정 → 박스 기준 번역 흐름 테스트"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import core
import models


class TestDetectLayout(unittest.TestCase):
    def test_bubble_boxes_first_then_uncovered_ctd_boxes_as_sfx(self):
        img = Image.new("RGB", (200, 200), "white")
        bubbles = [(10, 10, 60, 80, "bubble")]
        ctd = ([(12, 12, 58, 78), (120, 120, 180, 190)], np.zeros((200, 200), np.uint8))
        with mock.patch.object(models, "is_available", return_value=True), mock.patch.object(
            models, "detect_bubbles", return_value=bubbles
        ), mock.patch.object(models, "detect_text", return_value=ctd):
            boxes, mask = models.detect_layout(img)
        self.assertEqual(boxes, [(10, 10, 60, 80, "bubble"), (120, 120, 180, 190, "sfx")])
        self.assertIsNotNone(mask)

    def test_ctd_only_when_bubble_model_missing(self):
        img = Image.new("RGB", (100, 100), "white")
        ctd = ([(5, 5, 30, 30)], np.zeros((100, 100), np.uint8))
        with mock.patch.object(models, "is_available", side_effect=lambda k: k == "detector"), mock.patch.object(
            models, "detect_text", return_value=ctd
        ):
            boxes, _ = models.detect_layout(img)
        self.assertEqual(boxes, [(5, 5, 30, 30, "bubble")])

    def test_local_detector_needs_both_models(self):
        with mock.patch.object(models, "is_available", side_effect=lambda k: k == "detector"):
            self.assertFalse(models.local_detector_ready())
            self.assertEqual(models.missing_local_detector(), ["bubble_detector"])


class TestDetectAndTranslateRegions(unittest.TestCase):
    def test_detect_regions_returns_empty_translations(self):
        img = Image.new("RGB", (300, 200), "white")
        layout = ([(10, 10, 50, 60, "bubble"), (200, 10, 250, 60, "narration")], None)
        with mock.patch.object(models, "detect_layout", return_value=layout), mock.patch.object(
            core, "_local_mask_available", return_value=False
        ):
            regions, mask = core.detect_regions(img, rtl=True, log=lambda m: None)
        self.assertIsNone(mask)
        self.assertEqual(len(regions), 2)
        self.assertTrue(all(r.translation == "" for r in regions))
        self.assertEqual((regions[0].x1, regions[0].kind), (200, "narration"))  # 오른쪽→왼쪽 순서

    def test_translate_regions_keeps_user_boxes_and_drops_untranslated(self):
        img = Image.new("RGB", (300, 200), "white")
        regs = [
            core.Region(10, 10, 50, 60, "", "", "bubble"),
            core.Region(200, 10, 250, 60, "", "", "bubble"),
            core.Region(100, 120, 150, 180, "", "", "sfx"),
        ]

        def fake(part, boxes, *a, **k):
            out = []
            for b in boxes:
                if b[0] == 100:
                    continue  # Gemini가 건너뛴 박스 (효과음 끔)
                out.append(core.Region(*b, "原文", f"번역{b[0]}", "bubble"))
            return out, [("ルフィ", "루피")]

        names: list = []
        with mock.patch.object(core, "translate_boxes_with_page", side_effect=fake) as tb:
            got, skipped = core.translate_regions(img, regs, "k", names_out=names, log=lambda m: None)
        tb.assert_called_once()
        self.assertEqual(skipped, 1)
        self.assertEqual([(r.x1, r.y1, r.x2, r.y2) for r in got], [(10, 10, 50, 60), (200, 10, 250, 60)])
        self.assertEqual([r.translation for r in got], ["번역10", "번역200"])
        self.assertEqual(names, [("ルフィ", "루피")])

    def test_bubble_box_attached_shifted_and_kept(self):
        img = Image.new("RGB", (200, 1200), "white")

        def layout(part, bubbles_out=None):
            bubbles_out += [(20, 100, 120, 220), (0, 50, 190, 400)]  # 작은 쪽(꼭 맞는 말풍선)을 골라야 함
            return [(40, 130, 100, 190, "bubble"), (150, 500, 190, 560, "narration")], None

        with mock.patch.object(core, "split_tall_image", return_value=[(0, 600), (600, 1200)]), mock.patch.object(
            models, "detect_layout", side_effect=layout
        ), mock.patch.object(core, "_local_mask_available", return_value=False):
            regs, _ = core.detect_regions(img, log=lambda m: None)
        got = {(r.y1, r.kind): r.bubble for r in regs}
        self.assertEqual(got[(130, "bubble")], [20, 100, 120, 220])
        self.assertEqual(got[(730, "bubble")], [20, 700, 120, 820])
        self.assertIsNone(got[(500, "narration")])

        src = core.Region(10, 10, 50, 60, "", "", "sfx", bubble=[0, 0, 70, 70], angle=15.0, vertical=True)
        with mock.patch.object(
            core, "translate_boxes_with_page", return_value=([core.Region(10, 10, 50, 60, "o", "t", "sfx")], [])
        ):
            out, _ = core.translate_regions(Image.new("RGB", (100, 100)), [src], "k", include_sfx=True, log=lambda m: None)
        self.assertEqual((out[0].bubble, out[0].angle, out[0].vertical), ([0, 0, 70, 70], 15.0, True))

    def test_translate_regions_passes_service_tier_and_usage(self):
        img = Image.new("RGB", (100, 100), "white")
        regs = [core.Region(10, 10, 50, 50, "", "", "bubble")]
        usage: dict = {}
        with mock.patch.object(
            core, "translate_boxes_with_page", return_value=([core.Region(10, 10, 50, 50, "o", "t", "bubble")], [])
        ) as tb:
            core.translate_regions(img, regs, "k", log=lambda m: None, service_tier="flex", usage_out=usage)
        self.assertEqual(tb.call_args.kwargs["service_tier"], "flex")
        self.assertIs(tb.call_args.kwargs["usage_out"], usage)

    def test_translate_regions_tall_image_assigns_each_box_once(self):
        img = Image.new("RGB", (200, 1200), "white")  # 세로로 긴 웹툰 → 조각으로 나뉨
        regs = [core.Region(10, 50, 60, 120, "", "", "bubble"), core.Region(10, 1000, 60, 1080, "", "", "bubble")]
        seen: list = []

        def fake(part, boxes, *a, **k):
            seen.append(list(boxes))
            return [core.Region(*b, "o", "t", "bubble") for b in boxes], []

        with mock.patch.object(core, "split_tall_image", return_value=[(0, 600), (500, 1200)]), mock.patch.object(
            core, "translate_boxes_with_page", side_effect=fake
        ):
            got, skipped = core.translate_regions(img, regs, "k", log=lambda m: None)
        self.assertEqual(skipped, 0)
        self.assertEqual(sum(len(b) for b in seen), 2)
        self.assertEqual([(r.y1, r.y2) for r in got], [(50, 120), (1000, 1080)])

    def test_translate_regions_falls_back_to_crops_when_blocked(self):
        img = Image.new("RGB", (100, 100), "white")
        regs = [core.Region(10, 10, 50, 50, "", "", "bubble")]
        with mock.patch.object(core, "translate_boxes_with_page", side_effect=core.ContentBlocked("x")), mock.patch.object(
            core, "translate_crops", return_value=([core.Region(10, 10, 50, 50, "o", "t", "bubble")], [])
        ) as tc:
            got, _ = core.translate_regions(img, regs, "k", log=lambda m: None)
        tc.assert_called_once()
        self.assertEqual(got[0].translation, "t")


class TestGUIScanFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.qtapp = QApplication.instance() or QApplication([])

    def setUp(self):
        from PySide6.QtCore import QSettings

        import gui

        self.gui = gui
        self.tmp = tempfile.TemporaryDirectory()
        self.td = Path(self.tmp.name)
        self.win = gui.MainWindow()
        self.win._upd_timer.stop()
        self.win.settings = QSettings(str(self.td / "s.ini"), QSettings.Format.IniFormat)
        p = self.td / "p.png"
        Image.new("RGB", (120, 90), "white").save(p)
        self.win.add_paths([str(p)])

    def tearDown(self):
        self.win.dirty = False
        self.gui.Page.clear_image_cache()
        self.win.close()
        self.tmp.cleanup()

    def test_scanned_page_is_not_output_and_survives_save(self):
        win = self.win
        win._task, win._done_count, win._fail_count, win._skipped_boxes = "scan", 0, 0, 0
        regs = [core.Region(5, 5, 40, 40, "", "", "bubble")]
        win.on_page_done(0, None, regs, {"scanned": True, "mask": None})
        page = win.pages[0]
        self.assertEqual(page.status, self.gui.Page.SCANNED)
        self.assertFalse(page.has_output)  # 번역 전이라 내보내기 대상 아님
        win._update_buttons()  # 작업 종료(on_worker_finished) 시점과 동일
        self.assertTrue(win.act_box_tr.isEnabled())

        proj = self.td / "t.mtproj"
        win.project_path = str(proj)
        self.assertTrue(win.save_project())
        win.dirty = False
        win.open_project(str(proj))
        self.assertEqual(win.pages[0].status, self.gui.Page.SCANNED)
        self.assertEqual(len(win.pages[0].regions), 1)

    def test_local_setting_kept_when_only_old_detector_installed(self):
        self.win.settings.setValue("detector", "local")
        with mock.patch.object(models, "is_available", side_effect=lambda k: k == "detector"):
            self.win._load_settings()
        self.assertEqual(self.win.cb_detector.currentData(), "local")

    def test_box_translate_without_boxes_shows_hint(self):
        with mock.patch.object(self.gui.QMessageBox, "information") as info:
            self.win.start_box_translate(all_pages=False)
        info.assert_called_once()
        self.assertIsNone(self.win.worker)

    def test_scan_asks_download_when_models_missing(self):
        with mock.patch.object(models, "local_detector_ready", return_value=False), mock.patch.object(
            models, "missing_local_detector", return_value=["bubble_detector"]
        ), mock.patch.object(self.gui.QMessageBox, "information"), mock.patch.object(
            self.win, "download_models"
        ) as dl:
            self.win.start_scan(all_pages=False)
        dl.assert_called_once_with(["bubble_detector"])


if __name__ == "__main__":
    unittest.main()
