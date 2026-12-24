from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image
from google.genai import _transformers as genai_t

import core


class TestCoreUtilities(unittest.TestCase):
    def test_natural_key_orders_numerically(self):
        names = ["page10.png", "page2.png", "page1.png", "page1.jpg"]
        self.assertEqual(sorted(names, key=core.natural_key), ["page1.jpg", "page1.png", "page2.png", "page10.png"])

    def test_unique_stem_case_insensitive(self):
        used: set[str] = set()
        got = [core.unique_stem(n, used) for n in ["a.png", "A.jpg", "a.webp", "b.png"]]
        self.assertEqual(got, ["a", "A_2", "a_3", "b"])

    def test_parse_and_merge_glossary(self):
        user = "ルフィ = 루피\n반말 사용\n"
        auto = {"ルフィ": "루피(자동)", "ゾロ": "조로"}
        self.assertEqual(core.parse_glossary(user), {"ルフィ": "루피"})
        merged = core.merge_glossary(user, auto)
        self.assertIn("ルフィ = 루피", merged)
        self.assertNotIn("루피(자동)", merged)
        self.assertIn("ゾロ = 조로", merged)

    def test_box_marker_labels_do_not_cover_text(self):
        page = Image.new("RGB", (1000, 1400), "white")
        cases = {
            "페이지 맨 위": [(100, 2, 200, 120)],
            "위쪽에 이웃": [(100, 200, 300, 290), (100, 300, 300, 400)],
            "왼쪽 위 모서리": [(0, 0, 80, 100)],
            "오른쪽 아래 모서리": [(900, 1300, 1000, 1400)],
        }
        for name, boxes in cases.items():
            out = np.asarray(core._draw_box_markers(page, boxes))
            for x1, y1, x2, y2 in boxes:
                # 페이지 끝에 붙은 박스는 테두리(2px)가 안쪽에 걸리므로 그만큼 빼고 본다
                self.assertTrue((out[y1 + 3 : y2 - 3, x1 + 3 : x2 - 3] == 255).all(), name)
            # 테두리만이 아니라 라벨(빨간 바탕의 흰 글씨)도 실제로 그려졌는지
            red = ((out[..., 0] > 200) & (out[..., 1] < 60)).astype(np.uint8)
            solid = cv2.erode(red, np.ones((3, 3), np.uint8))
            self.assertTrue(solid.any(), name)

    def test_label_positions_do_not_overlap_each_other(self):
        first = core._label_pos((100, 100, 200, 200), 20, 20, 1000, 1000, [(100, 100, 200, 200)])
        self.assertEqual(first, (100, 80))
        taken = [(100, 100, 200, 200), (100, 80, 120, 100)]
        self.assertEqual(core._label_pos((100, 100, 200, 200), 20, 20, 1000, 1000, taken), (180, 80))

    def test_detector_mask_dilation_scales_with_resolution(self):
        self.assertEqual(core._mask_dilate_iters(700, 1000), 2)
        self.assertEqual(core._mask_dilate_iters(1400, 2000), 2)
        self.assertEqual(core._mask_dilate_iters(2800, 4000), 3)
        self.assertEqual(core._mask_dilate_iters(3500, 5000), 4)
        self.assertEqual(core._mask_dilate_iters(2800, 2000), 2)  # 펼침면
        self.assertEqual(core._mask_dilate_iters(800, 20000), 2)  # 웹툰

        def erased_width(W, H):
            img = np.full((H, W, 3), 255, np.uint8)
            img[::2] = 90  # 단색이 아닌 배경 → 감지 마스크만 인페인팅
            tm = np.zeros((H, W), np.uint8)
            tm[300:400, 300:310] = 255
            seen = {}
            with mock.patch.object(core, "_inpaint_telea_local", side_effect=lambda i, m, r: seen.setdefault("m", m) is None or i):
                core.clean_text(img, [core.Region(250, 250, 450, 450, "", "", "bubble")], tm)
            return int((seen["m"][350] > 0).sum())

        self.assertEqual(erased_width(1400, 2000), 10 + 2 * 2)
        self.assertEqual(erased_width(2800, 4000), 10 + 2 * 3)

    def _open_bubble(self):
        g = np.full((500, 600), 255, np.uint8)
        cv2.ellipse(g, (300, 250), (150, 130), 0, 60, 360, 0, 4)  # 오른쪽 아래가 끊긴 말풍선
        return g, core.Region(245, 180, 355, 320, "o", "지금 도대체 어디로 가려는 거야?", "bubble")

    def test_open_bubble_uses_detected_box_as_boundary(self):
        g, r = self._open_bubble()
        self.assertIsNone(core._bubble_lobe(g, r))
        box = [148, 118, 452, 382]
        lobe, ox, oy, _ = core._bubble_lobe(g, r, bound=box)
        ys, xs = np.nonzero(lobe)
        self.assertGreaterEqual(ox + xs.min(), box[0])
        self.assertLessEqual(ox + xs.max(), box[2])
        self.assertGreater(xs.max() - xs.min(), r.w * 1.8)
        self.assertEqual(int(lobe[125 - oy, 160 - ox]), 0)  # 박스 모서리(말풍선 밖)는 제외

        def ink_width(bubble):
            r.bubble, r.glyph_size = bubble, 40
            out = np.asarray(core.typeset(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), [r], core.find_korean_font()).convert("L"))
            cols = np.nonzero((out != g).any(axis=0))[0]
            return int(cols.max() - cols.min())

        self.assertGreater(ink_width(box), ink_width(None) * 1.3)
        self.assertEqual(ink_width([0, 0, 200, 200]), ink_width(None))  # 글자 박스를 옮겨 어긋난 말풍선은 무시

    @staticmethod
    def _bar(angle, w=200, h=40):
        m = np.zeros((400, 400), np.uint8)
        pts = cv2.boxPoints(((200, 200), (w, h), angle)).astype(np.int32)
        return cv2.fillPoly(m, [pts], 255)

    def test_text_angle(self):
        for a in (-35, -12, 12, 35, 45):
            self.assertAlmostEqual(core._text_angle(self._bar(a)), a, delta=1.5)
            if abs(a) < 35.5:  # 세로로 놓인 글은 수직선 기준
                self.assertAlmostEqual(core._text_angle(self._bar(a, 40, 200)), a, delta=1.5)
        self.assertEqual(core._text_angle(self._bar(0)), 0)
        self.assertEqual(core._text_angle(self._bar(0, 40, 200)), 0)
        self.assertEqual(core._text_angle(self._bar(20, 60, 55)), 0)  # 정사각형에 가까우면 알 수 없음
        self.assertEqual(core._text_angle(np.zeros((50, 50), np.uint8)), 0)

    def test_unrotated_size(self):
        import math

        for a in (0, 10, -30, 60, 90):
            c, s = abs(math.cos(math.radians(a))), abs(math.sin(math.radians(a)))
            w, h = core._unrotated_size(200 * c + 50 * s, 200 * s + 50 * c, a)
            self.assertAlmostEqual(w, 200, delta=1)
            self.assertAlmostEqual(h, 50, delta=1)
        w, h = core._unrotated_size(200, 100, 45)  # 풀 수 없는 각도여도 박스 안에 들어가야 함
        self.assertLessEqual((w + h) * math.sqrt(0.5), 100.1)

    def _sfx_page(self, angle, w=200, h=40):
        m = self._bar(angle, w, h)
        img = np.full((400, 400), 200, np.uint8)
        img[::3] = 150
        img[m > 0] = 10
        ys, xs = np.nonzero(m)
        r = core.Region(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, "o", "두두두두", "sfx")
        return Image.fromarray(img).convert("RGB"), m, r

    def test_sfx_rotated_from_mask_and_manual_angle_reuses_cleaning(self):
        img, m, r = self._sfx_page(20)
        cache: dict = {}
        first = core.render(img, [r], None, m, cache=cache)
        self.assertAlmostEqual(r.auto_angle, 20, delta=1.5)
        ink = (np.abs(np.asarray(first.convert("L")).astype(int) - cv2.cvtColor(cache["clean"], cv2.COLOR_BGR2GRAY)) > 60)
        self.assertAlmostEqual(core._text_angle(ink.astype(np.uint8)), 20, delta=4)

        r.auto_angle = 0.0
        with mock.patch.object(core, "clean_text") as clean:
            again = core.render(img, [r], None, m, cache=cache)
            r.angle = 0.0
            flat = core.render(img, [r], None, m, cache=cache)
        clean.assert_not_called()
        self.assertTrue(np.array_equal(np.asarray(first), np.asarray(again)))
        self.assertFalse(np.array_equal(np.asarray(first), np.asarray(flat)))

        r.angle, r.kind = None, "bubble"  # 대사는 자동으로 돌리지 않음
        core.render(img, [r], None, m)
        self.assertEqual(core.text_tilt(r), 0)

    def test_vertical_writing_rules(self):
        def shape(kind, vertical=None, w=44, h=260):
            r = core.Region(200 - w // 2, 200 - h // 2, 200 + w // 2, 200 + h // 2, "o", "고오오오", kind, vertical=vertical)
            r.glyph_size = 40
            bg = np.full((400, 400, 3), 255, np.uint8)
            out = np.asarray(core.typeset(bg, [r], core.find_korean_font()).convert("L"))
            ys, xs = np.nonzero(out < 128)
            return (ys.max() - ys.min()) / (xs.max() - xs.min())

        self.assertGreater(shape("sfx"), 2)
        self.assertGreater(shape("sign"), 2)
        self.assertLess(shape("sfx", vertical=False), 1)
        self.assertLess(shape("sfx", w=150, h=260), 1)  # 2.5배가 안 되면 가로
        with mock.patch.object(core, "_draw_tilted", wraps=core._draw_tilted) as spy:
            shape("narration")  # 대사·나레이션은 직접 골랐을 때만
            shape("bubble")
        spy.assert_not_called()
        self.assertGreater(shape("narration", vertical=True), 2)

    def test_old_region_dict_without_new_fields_loads(self):
        r = core.Region.from_dict(dict(x1=1, y1=2, x2=3, y2=4, original="a", translation="b"))
        self.assertEqual((r.bubble, r.angle, r.vertical, r.auto_angle), (None, None, None, 0.0))

    def test_build_context_skips_sfx_and_limits_lines(self):
        regs = [core.Region(0, 0, 10, 10, f"src{i}", f"ko{i}", "bubble") for i in range(20)]
        regs.append(core.Region(0, 0, 10, 10, "ドカン", "쾅", "sfx"))
        ctx = core.build_context(regs, max_lines=5)
        lines = ctx.splitlines()
        self.assertEqual(len(lines), 5)
        self.assertEqual(lines[-1], "src19 → ko19")
        self.assertNotIn("ドカン", ctx)

    def test_flag_suspicious(self):
        big = core.Region(0, 0, 900, 900, "", "")
        small = core.Region(10, 10, 100, 80, "", "")
        core.flag_suspicious([big, small], 1000, 1000)
        self.assertEqual(big.warn, "box_too_big")
        self.assertEqual(small.warn, "")

    def test_reading_order_rtl_and_ltr(self):
        boxes = [(10, 10, 50, 40), (150, 10, 190, 40)]
        self.assertEqual(core._reading_order(boxes, 200, rtl=True)[0], (150, 10, 190, 40))
        self.assertEqual(core._reading_order(boxes, 200, rtl=False)[0], (10, 10, 50, 40))


class TestWebtoonAndSplitting(unittest.TestCase):
    def test_split_tall_image_blank_zero_overlap(self):
        blank_tall = Image.new("RGB", (200, 1000), "white")
        spans = core.split_tall_image(blank_tall, max_ratio=2.0)
        self.assertGreaterEqual(len(spans), 2)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], 1000)
        for (y0, y1), (z0, z1) in zip(spans, spans[1:]):
            self.assertLess(y0, y1)
            self.assertEqual(z0, y1)

    def test_split_tall_image_busy_adds_overlap(self):
        rng = np.random.RandomState(0)
        busy = Image.fromarray(rng.randint(0, 255, (1000, 200, 3), dtype=np.uint8))
        spans = core.split_tall_image(busy, max_ratio=2.0)
        self.assertGreaterEqual(len(spans), 2)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], 1000)
        self.assertTrue(any(z0 < y1 for (y0, y1), (z0, z1) in zip(spans, spans[1:])))

    def test_merge_slice_regions_deduplicates_overlap(self):
        existing = [core.Region(10, 480, 100, 510, "a", "가", "bubble")]
        incoming = [
            core.Region(10, 480, 100, 530, "a", "가_전체", "bubble"),
            core.Region(10, 550, 100, 600, "b", "나", "bubble"),
        ]
        core._merge_slice_regions(existing, incoming, prev_ye=512, cur_ys=470)
        self.assertEqual(len(existing), 2)
        self.assertEqual(existing[0].translation, "가_전체")
        self.assertEqual(existing[1].translation, "나")

    def test_translate_image_propagates_names_between_slices(self):
        tall = Image.new("RGB", (200, 1000), "white")
        seen = []

        def fake_det(part, api_key=None, model=None, glossary="", include_sfx=False, context="", log=None, stop_event=None, rtl=True, thinking_level=None, service_tier=None, usage_out=None):
            seen.append((glossary, rtl))
            if len(seen) == 1:
                return [core.Region(10, 10, 60, 40, "ルフィ", "루피", "bubble")], [("ルフィ", "루피")]
            return [], []

        with mock.patch.object(core, "detect_and_translate", side_effect=fake_det):
            out, regs = core.translate_image(tall, api_key="k", local_mask=False, rtl=False, log=lambda *_: None)
        self.assertEqual(out.size, tall.size)
        self.assertEqual(len(regs), 1)
        self.assertGreaterEqual(len(seen), 2)
        self.assertIn("ルフィ = 루피", seen[1][0])
        self.assertTrue(all(rtl is False for _, rtl in seen))


class TestCleanAndTypeset(unittest.TestCase):
    def setUp(self):
        self.font_path = core.find_korean_font()

    def test_clean_text_white_and_pastel_and_noisy_and_mismatched_mask(self):
        # White box
        white = np.full((100, 160, 3), 255, dtype=np.uint8)
        cv2.putText(white, "A", (50, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 4)
        rw = core.Region(30, 20, 110, 80, "A", "가", "bubble")
        core.clean_text(white, [rw], text_mask=np.zeros((5, 5), dtype=np.uint8))
        self.assertEqual(rw.warn, "")

        # Pastel narration box
        pastel = np.full((120, 200, 3), (240, 210, 170), dtype=np.uint8)
        cv2.putText(pastel, "HI", (55, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 4)
        rp = core.Region(35, 30, 130, 90, "HI", "안녕", "narration")
        cleaned_p = core.clean_text(pastel, [rp])
        self.assertEqual(rp.warn, "")
        self.assertLess(np.abs(cleaned_p[60, 75].astype(int) - np.array([240, 210, 170])).max(), 10)

        # Noisy artwork flagged art_text
        noisy = np.random.RandomState(0).randint(60, 190, (120, 200, 3), dtype=np.uint8)
        rn = core.Region(20, 20, 100, 60, "a", "b", "bubble")
        core.clean_text(noisy, [rn])
        self.assertEqual(rn.warn, "art_text")

    def test_typeset_skips_warn_and_empty(self):
        base = np.full((120, 200, 3), 255, dtype=np.uint8)
        regs = [
            core.Region(10, 10, 100, 50, "a", "번역1", "bubble", warn="art_text"),
            core.Region(10, 60, 100, 100, "b", "번역2", "sfx", warn="erase_too_wide"),
            core.Region(110, 10, 190, 50, "c", "번역3", "bubble", warn="box_too_big"),
            core.Region(110, 60, 190, 100, "d", "", "bubble"),
        ]
        out = np.asarray(core.typeset(base, regs, self.font_path))
        self.assertTrue(np.array_equal(out, base[:, :, ::-1]))

    def test_typeset_skips_bubble_area_when_lobe_succeeds(self):
        oval = np.full((240, 320, 3), 255, dtype=np.uint8)
        cv2.ellipse(oval, (160, 120), (110, 70), 0, 0, 360, (0, 0, 0), 4)
        reg = core.Region(100, 80, 220, 160, "test", "안녕하세요", "bubble", glyph_size=28)
        with mock.patch.object(core, "_bubble_area", side_effect=AssertionError("should not call _bubble_area")):
            img = core.typeset(oval, [reg], self.font_path)
        self.assertEqual(img.size, (320, 240))

    def test_bubble_lobe_solid_white_no_overflow(self):
        solid = np.full((200, 200), 255, dtype=np.uint8)
        reg = core.Region(40, 40, 120, 100, "a", "b", "bubble")
        self.assertIsNone(core._bubble_lobe(solid, reg))

    def test_wrap_and_fit_with_stroke_margin(self):
        f = core._font(self.font_path, 16)
        lines = core._wrap("가나다 라마바 사아자", f, 80, allow_break=True)
        self.assertTrue(lines and len(lines) >= 2)
        s_thin, _ = core._fit("가나다라마바사", self.font_path, 120, 40, 30, stroke_fn=lambda s: 0)
        s_thick, l_thick = core._fit("가나다라마바사", self.font_path, 120, 40, 30, stroke_fn=lambda s: max(4, s // 4))
        self.assertLessEqual(s_thick, s_thin)
        ft = core._font(self.font_path, s_thick)
        sw = max(4, s_thick // 4)
        self.assertLessEqual(max(ft.getlength(l) for l in l_thick) + 2 * sw, 120 * 1.04)

    def test_render_cache_restores_warn(self):
        cache = {}
        noisy = np.random.RandomState(0).randint(60, 190, (120, 200, 3), dtype=np.uint8)
        pil_noisy = Image.fromarray(noisy)
        r1 = core.Region(20, 20, 100, 60, "a", "b", "bubble")
        core.render(pil_noisy, [r1], font_path=self.font_path, cache=cache)
        self.assertEqual(r1.warn, "art_text")
        r2 = core.Region(20, 20, 100, 60, "a", "수정", "bubble")
        core.render(pil_noisy, [r2], font_path=self.font_path, cache=cache)
        self.assertEqual(r2.warn, "art_text")

    def test_region_mask_and_bubble_area_oob_safe(self):
        gray = np.full((100, 100), 255, dtype=np.uint8)
        m, *_ = core._region_text_mask(gray, core.Region(150, 150, 200, 200, "", ""))
        self.assertEqual(m.size, 0)
        self.assertEqual(core._bubble_area(gray, core.Region(150, 150, 200, 200, "", "", "bubble")), (150, 150, 200, 200))


class TestGeminiSchemaAndRetries(unittest.TestCase):
    def test_literal_schema_enums(self):
        for cls in (core._GeminiRegion, core._BoxResult, core._CropResult):
            s = genai_t.t_schema(None, cls)
            self.assertEqual(s.properties["kind"].enum, ["bubble", "narration", "sfx", "sign"])

    def test_sleep_interruptible(self):
        ev = threading.Event()
        ev.set()
        t0 = time.monotonic()
        with self.assertRaises(InterruptedError):
            core._sleep_interruptible(60, ev)
        self.assertLess(time.monotonic() - t0, 1.0)

    def test_call_gemini_max_tokens_and_429_cap(self):
        class TruncModels:
            def __init__(self):
                self.calls = 0

            def generate_content(self, **kw):
                self.calls += 1

                class Cand:
                    finish_reason = "MAX_TOKENS"

                class R:
                    prompt_feedback = None
                    candidates = [Cand()]
                    parsed = None
                    text = '{"items": ['

                return R()

        tc = type("C", (), {"models": TruncModels()})()
        with self.assertRaises(core.OutputTruncated):
            core._call_gemini(tc, "m", ["x"], core._PageResult)
        self.assertEqual(tc.models.calls, 1)

        class RateModels:
            def __init__(self):
                self.calls = 0

            def generate_content(self, **kw):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: . s")
                if self.calls == 2:
                    raise RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: 999s")

                class R:
                    prompt_feedback = None
                    candidates = []
                    parsed = {"ok": True}
                    text = ""

                return R()

        waits = []
        logs = []
        rc = type("C", (), {"models": RateModels()})()
        with mock.patch.object(core, "_sleep_interruptible", side_effect=lambda s, e=None: waits.append(s)):
            out = core._call_gemini(rc, "m", ["x"], dict, log=logs.append)
        self.assertEqual(out, {"ok": True})
        self.assertEqual(len(waits), 2)
        self.assertLess(waits[0], 10)
        self.assertLessEqual(waits[1], 92.5)
        self.assertTrue(any("429" in m for m in logs))

    def test_duplicate_ids_and_kind_preserved(self):
        img = Image.new("RGB", (200, 200), "white")
        boxes = [(10, 10, 60, 60), (80, 10, 130, 60)]
        crop_res = core._CropPage(
            items=[
                core._CropResult(id=1, original="a", translation="첫번째", kind="narration"),
                core._CropResult(id=1, original="a2", translation="중복", kind="bubble"),
                core._CropResult(id=2, original="b", translation="두번째", kind="sign"),
            ]
        )
        with mock.patch.object(core, "_client", return_value=object()), mock.patch.object(core, "_call_gemini", return_value=crop_res):
            regs, _ = core.translate_crops(img, boxes, api_key="k", rtl=False)
        self.assertEqual([(r.translation, r.kind) for r in regs], [("첫번째", "narration"), ("두번째", "sign")])

        box_res = core._BoxPage(
            items=[
                core._BoxResult(id=1, original="a", translation="하나", kind="narration"),
                core._BoxResult(id=1, original="a2", translation="중복", kind="bubble"),
                core._BoxResult(id=2, original="b", translation="둘", kind="sfx"),
            ]
        )
        with mock.patch.object(core, "_client", return_value=object()), mock.patch.object(core, "_call_gemini", return_value=box_res):
            no_sfx, _ = core.translate_boxes_with_page(img, boxes, api_key="k", include_sfx=False, rtl=False)
            with_sfx, _ = core.translate_boxes_with_page(img, boxes, api_key="k", include_sfx=True, rtl=False)
        self.assertEqual([(r.translation, r.kind) for r in no_sfx], [("하나", "narration")])
        self.assertEqual([(r.translation, r.kind) for r in with_sfx], [("하나", "narration"), ("둘", "sfx")])

    def test_gemini_helium_listed_and_thinking_level_fallback(self):
        from google.genai import types

        self.assertIn("gemini-helium", core.MODEL_CHOICES)
        self.assertIsNone(core._thinking_config("auto"))
        self.assertEqual(core._thinking_config("low").thinking_level, types.ThinkingLevel.LOW)
        self.assertEqual(core._thinking_config("minimal").thinking_level, types.ThinkingLevel.MINIMAL)

        seen_cfgs = []

        class ThinkingModels:
            def __init__(self):
                self.calls = 0

            def generate_content(self, **kw):
                self.calls += 1
                seen_cfgs.append(kw["config"])
                if self.calls == 1:
                    raise RuntimeError("400 INVALID_ARGUMENT: thinking_level is not supported by this model")

                class R:
                    prompt_feedback = None
                    candidates = []
                    parsed = {"ok": True}
                    text = ""

                return R()

        logs = []
        client = type("C", (), {"models": ThinkingModels()})()
        out = core._call_gemini(client, "legacy-model", ["x"], dict, log=logs.append, thinking_level="low")
        self.assertEqual(out, {"ok": True})
        self.assertEqual(len(seen_cfgs), 2)
        self.assertEqual(seen_cfgs[0].thinking_config.thinking_level, types.ThinkingLevel.LOW)
        self.assertIsNone(seen_cfgs[1].thinking_config)
        self.assertTrue(any("thinking_level" in m for m in logs))

    def test_service_tier_flex_fallback_and_usage_tracking(self):
        from google.genai import types

        self.assertIsNone(core._service_tier_value("standard"))
        flex = getattr(types.ServiceTier, "FLEX", None) or types.ServiceTier.SERVICE_TIER_FLEX
        self.assertEqual(core._service_tier_value("flex"), flex)

        seen_cfgs = []

        class FlexModels:
            def __init__(self):
                self.calls = 0

            def generate_content(self, **kw):
                self.calls += 1
                seen_cfgs.append(kw["config"])
                if self.calls == 1:
                    raise RuntimeError("400 INVALID_ARGUMENT: service_tier flex not supported")
                if self.calls == 2:
                    raise RuntimeError("503 UNAVAILABLE: overloaded")

                class Meta:
                    prompt_token_count = 2000
                    candidates_token_count = 500
                    thoughts_token_count = 300
                    cached_content_token_count = 0
                    service_tier = "standard"

                class R:
                    prompt_feedback = None
                    candidates = []
                    parsed = {"ok": True}
                    text = ""
                    usage_metadata = Meta()

                return R()

        usage = {}
        logs = []
        client = type("C", (), {"models": FlexModels()})()
        with mock.patch.object(core, "_sleep_interruptible"):
            out = core._call_gemini(
                client, "gemini-helium", ["x"], dict, log=logs.append, service_tier="flex", usage_out=usage
            )
        self.assertEqual(out, {"ok": True})
        self.assertEqual(seen_cfgs[0].service_tier, flex)
        self.assertIsNone(seen_cfgs[1].service_tier)
        self.assertEqual(usage["prompt"], 2000)
        self.assertEqual(usage["output"], 500)
        self.assertEqual(usage["thought"], 300)
        self.assertEqual(usage["calls"], 1)
        self.assertNotIn("cost_usd", usage)
        self.assertIn("입력 2,000", core.format_usage(usage))
        self.assertTrue(any("standard" in m for m in logs))  # 미지원 → 표준 폴백 안내

    def test_flex_warns_when_sdk_lacks_service_tier(self):
        logs = []

        class M:
            def generate_content(self, **kw):
                return type("R", (), {"prompt_feedback": None, "candidates": [], "parsed": {"ok": 1}, "text": ""})()

        client = type("C", (), {"models": M()})()
        with mock.patch.object(core, "_service_tier_value", return_value=None):
            core._call_gemini(client, "m", ["x"], dict, log=logs.append, service_tier="flex")
        self.assertTrue(any("1.69" in m for m in logs))


class TestProTypesetAndCleaning(unittest.TestCase):
    def setUp(self):
        self.font_path = core.find_korean_font()

    def test_dp_balanced_wrap_avoids_orphan_and_handles_var_widths(self):
        f = core._font(self.font_path, 16)
        # Choose a width where greedy would cram first line leaving a tiny word on line 2
        text = "가나다라 마바사아 자"
        w1 = f.getlength("가나다라 마바사아") + 2
        lines = core._wrap(text, f, w1, allow_break=False)
        self.assertEqual(len(lines), 2)
        self.assertNotEqual(lines[-1], "자", f"expected balanced wrap without 1-char orphan, got {lines}")

        vlines = core._wrap_var("하나 둘 셋\n넷 다섯", f, [200.0, 200.0, 200.0], allow_break=True)
        self.assertEqual(vlines, ["하나 둘 셋", "넷 다섯"])

    def test_wrap_var_breaks_long_word_to_each_line_width(self):
        # 타원 말풍선: 위/아래 줄이 좁아도 띄어쓰기 없는 긴 외침을 줄마다 폭에 맞춰 끊어야 함
        f = core._font(self.font_path, 16)
        ch = f.getlength("아")
        word = "으" + "아" * 10 + "악"  # 12글자
        widths = [ch * 3 + 1, ch * 6 + 1, ch * 3 + 1]
        lines = core._wrap_var(word, f, widths, allow_break=True)
        self.assertIsNotNone(lines)
        self.assertEqual("".join(lines), word)
        for line, w in zip(lines, widths):
            self.assertLessEqual(f.getlength(line), w * 1.04)
        # 줄 머리 금지 문자는 앞 글자에 붙어 줄 맨 앞에 오지 않음
        lines2 = core._wrap_var("아" * 8 + "!?", f, [ch * 4 + 1, ch * 6 + 1], allow_break=True)
        self.assertIsNotNone(lines2)
        self.assertTrue(all(l[0] not in core._NO_LINE_START for l in lines2))

    def test_wrap_var_breaks_first_word_wider_than_narrow_line(self):
        # 첫 어절("안녕하세요", 5자)이 첫 줄(3자)보단 길고 둘째 줄(6자)보단 짧은 경우에도 재시도로 성공
        f = core._font(self.font_path, 16)
        ch = f.getlength("가")
        widths = [ch * 3 + 1, ch * 6 + 1, ch * 6 + 1]
        lines = core._wrap_var("안녕하세요 정말 반갑습니다", f, widths, allow_break=True)
        self.assertIsNotNone(lines)
        self.assertEqual("".join(l.replace(" ", "") for l in lines), "안녕하세요정말반갑습니다")
        for line, w in zip(lines, widths):
            self.assertLessEqual(f.getlength(line), w * 1.04)

    def test_fit_with_scale_compresses_narrow_box(self):
        text = "안녕하세요 반갑습니다"
        sz_n, _, sc_n = core._fit_with_scale(text, self.font_path, 110, 80, 32)
        self.assertIn(sc_n, (0.88, 1.0))
        # Ensure styled/compressed drawing works for both bubble and sfx
        canvas = Image.new("RGB", (240, 140), "white")
        f = core._font(self.font_path, max(12, sz_n))
        core._draw_styled_text(canvas, 120, 50, "테스트", f, (220, 30, 30), (255, 255, 255), 2, "bubble", scale_x=0.88)
        core._draw_styled_text(canvas, 120, 100, "콰광!", f, (255, 60, 0), (255, 255, 255), 3, "sfx", scale_x=0.88)
        self.assertEqual(canvas.size, (240, 140))

    def test_source_text_color_extraction_and_cache_restore(self):
        # Chromatic red text on white bubble -> extracted RGB
        red_bgr = np.full((120, 200, 3), 255, dtype=np.uint8)
        cv2.putText(red_bgr, "GO", (50, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 20, 220), 6)
        r_red = core.Region(35, 20, 150, 95, "GO", "가자", "bubble")
        core.clean_text(red_bgr, [r_red])
        self.assertIsNotNone(r_red.text_color)
        self.assertGreater(r_red.text_color[0], 150)
        self.assertLess(r_red.text_color[2], 80)

        # Render cache restores text_color
        cache = {}
        pil_red = Image.fromarray(cv2.cvtColor(red_bgr, cv2.COLOR_BGR2RGB))
        r1 = core.Region(35, 20, 150, 95, "GO", "가자", "bubble")
        core.render(pil_red, [r1], font_path=self.font_path, cache=cache)
        r2 = core.Region(35, 20, 150, 95, "GO", "출발", "bubble")
        core.render(pil_red, [r2], font_path=self.font_path, cache=cache)
        self.assertEqual(r2.text_color, r1.text_color)

        # Normal black text -> None
        blk_bgr = np.full((120, 200, 3), 255, dtype=np.uint8)
        cv2.putText(blk_bgr, "GO", (50, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (10, 10, 10), 6)
        r_blk = core.Region(35, 20, 150, 95, "GO", "가자", "bubble")
        core.clean_text(blk_bgr, [r_blk])
        self.assertIsNone(r_blk.text_color)

    def test_resolve_kind_font(self):
        fm = {"narration": self.font_path, "sfx": "C:/does/not/exist.ttf"}
        self.assertEqual(core.resolve_kind_font("narration", "default.ttf", fm), self.font_path)
        self.assertEqual(core.resolve_kind_font("sfx", "default.ttf", fm), "default.ttf")
        self.assertEqual(core.resolve_kind_font("bubble", "default.ttf", fm), "default.ttf")

    def test_gradient_bubble_restored_cleanly(self):
        H, W = 120, 200
        ys = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        grad = np.zeros((H, W, 3), dtype=np.uint8)
        # Smooth vertical BGR gradient from (200, 220, 255) to (220, 120, 180)
        grad[..., 0] = (200 + 20 * ys).astype(np.uint8)
        grad[..., 1] = (220 - 100 * ys).astype(np.uint8)
        grad[..., 2] = (255 - 75 * ys).astype(np.uint8)
        expected_mid = grad[60, 100].copy()
        cv2.putText(grad, "HI", (60, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 4)
        reg = core.Region(40, 25, 145, 95, "HI", "안녕", "bubble")
        cleaned = core.clean_text(grad, [reg])
        self.assertEqual(reg.warn, "")
        self.assertLess(np.abs(cleaned[60, 100].astype(int) - expected_mid.astype(int)).max(), 12)

    @staticmethod
    def _narrow_bubble_page():
        """어두운 그림 위의 좁고 긴 말풍선. 글자 박스 모서리가 말풍선 밖으로 나간다."""
        img = np.zeros((420, 300, 3), np.uint8)
        img[:] = np.linspace(10, 110, 420, dtype=np.uint8)[:, None, None]
        img[:, 150:] = 15
        cv2.ellipse(img, (150, 210), (52, 150), 0, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.ellipse(img, (150, 210), (52, 150), 0, 0, 360, (0, 0, 0), 2, cv2.LINE_AA)
        blank = img.copy()
        for cx in (135, 168):
            for y in range(110, 310, 26):
                cv2.rectangle(img, (cx - 9, y), (cx + 9, y + 18), (0, 0, 0), 2)
                cv2.line(img, (cx - 9, y + 9), (cx + 9, y + 9), (0, 0, 0), 2)
        text = (np.abs(img.astype(int) - blank).max(axis=2) > 0).astype(np.uint8) * 255
        return img, blank, text

    def test_erase_keeps_art_outside_narrow_bubble(self):
        img, blank, text = self._narrow_bubble_page()
        for tm in (None, text):
            for box in ((102, 88, 198, 332), (114, 92, 186, 328), (118, 104, 182, 316)):
                with self.subTest(mask=tm is not None, box=box):
                    reg = core.Region(*box, "a", "번역", "bubble")
                    cleaned = core.clean_text(img, [reg], tm)
                    self.assertEqual(reg.warn, "")
                    self.assertLess(np.abs(cleaned.astype(int) - blank).max(), 12)
                    self.assertLess(reg.glyph_size, 30)

    def test_erase_still_removes_glyph_clipped_by_box(self):
        img = np.full((200, 200, 3), 255, np.uint8)
        for y in (50, 80, 110):
            cv2.rectangle(img, (90, y), (110, y + 20), (0, 0, 0), 3)
        reg = core.Region(80, 40, 120, 121, "a", "번역", "bubble")  # 마지막 글자가 crop 밖으로 잘림
        cleaned = core.clean_text(img, [reg])
        self.assertEqual(int(cleaned[:126].min()), 255)

    def test_joined_bubble_text_borrows_free_space_without_overlap(self):
        # 붙은 말풍선 두 개: 왼쪽 아래 대사는 절반으로 나눈 폭에 막혀 작아진다
        img = np.full((620, 430, 3), 255, np.uint8)
        parts = (((230, 160), (90, 170)), ((150, 330), (80, 150)))
        for grow, color in ((3, (0, 0, 0)), (0, (255, 255, 255))):
            for center, (ax, ay) in parts:
                cv2.ellipse(img, center, (ax + grow, ay + grow), 0, 0, 360, color, -1)
        regs = [
            core.Region(215, 60, 285, 280, "a", "에이스케의 이상적인 신붓감은,", "bubble", glyph_size=26),
            core.Region(105, 240, 175, 430, "b", "어떤 사람일까?", "bubble", glyph_size=26),
        ]

        def draw(rs, borrow):
            calls = []
            with mock.patch.object(core, "_draw_styled_text", side_effect=lambda *a: calls.append((a[3], a[4].size))):
                if borrow:
                    core.typeset(img, rs, self.font_path)
                else:
                    with mock.patch.object(core, "_borrow_space"):
                        core.typeset(img, rs, self.font_path)
            return dict(calls)

        self.assertGreater(draw(regs, True)["사람일까?"], draw(regs, False)["사람일까?"])

        # 두 대사를 따로 그린 픽셀이 서로 겹치지 않고 말풍선 밖으로도 나가지 않는다
        real, inks = core._draw_styled_text, []
        for keep in (("에이스케의", "이상적인", "신붓감은,"), ("어떤", "사람일까?")):
            only = lambda *a, k=keep: real(*a) if a[3] in k else None
            with mock.patch.object(core, "_draw_styled_text", side_effect=only):
                out = np.asarray(core.typeset(img, regs, self.font_path))
            inks.append((out != img[:, :, ::-1]).any(axis=2))
        self.assertTrue(inks[0].any() and inks[1].any())
        self.assertFalse((inks[0] & inks[1]).any())
        self.assertTrue((img[inks[0] | inks[1]] == 255).all())

    def test_page_level_font_size_normalization(self):
        seen_max_sizes = []
        orig_fit = core._fit_with_scale
        orig_shape = core._fit_shape_with_scale

        def spy_fit(text, font_path, bw, bh, max_size, *a, **kw):
            seen_max_sizes.append((text, max_size))
            return orig_fit(text, font_path, bw, bh, max_size, *a, **kw)

        def spy_shape(text, font_path, inner, max_size, *a, **kw):
            seen_max_sizes.append((text, max_size))
            return orig_shape(text, font_path, inner, max_size, *a, **kw)

        base = np.full((300, 800, 3), 255, dtype=np.uint8)
        regs = [
            core.Region(20, 20, 180, 120, "a", "응", "bubble", glyph_size=20),
            core.Region(220, 20, 420, 120, "b", "보통 대사입니다", "bubble", glyph_size=20),
            core.Region(460, 20, 760, 180, "c", "우와아아악!", "bubble", glyph_size=40),
        ]
        with mock.patch.object(core, "_fit_with_scale", side_effect=spy_fit), mock.patch.object(
            core, "_fit_shape_with_scale", side_effect=spy_shape
        ):
            core.typeset(base, regs, self.font_path)
        by_txt = dict(seen_max_sizes)
        self.assertLessEqual(by_txt["응"], 23)
        self.assertGreater(by_txt["우와아아악!"], by_txt["응"])

    def test_bubble_lobe_cache_avoids_recompute_on_text_edit(self):
        oval = np.full((240, 320, 3), 255, dtype=np.uint8)
        cv2.ellipse(oval, (160, 120), (110, 70), 0, 0, 360, (0, 0, 0), 4)
        pil_oval = Image.fromarray(cv2.cvtColor(oval, cv2.COLOR_BGR2RGB))
        cache = {}
        r1 = core.Region(100, 80, 220, 160, "test", "안녕", "bubble")
        r2 = core.Region(100, 80, 220, 160, "test", "수정된 대사", "bubble")
        with mock.patch.object(core, "_bubble_lobe", wraps=core._bubble_lobe) as spy_lobe:
            core.render(pil_oval, [r1], font_path=self.font_path, cache=cache)
            core.render(pil_oval, [r2], font_path=self.font_path, cache=cache)
        self.assertEqual(spy_lobe.call_count, 1)

    def test_leaked_bubble_in_bordered_panel_stays_inside_box(self):
        img = np.full((320, 420, 3), 255, dtype=np.uint8)
        # 검은 컷 테두리
        cv2.rectangle(img, (20, 20), (400, 300), (0, 0, 0), 4)
        # 왼쪽 캐릭터 영역
        cv2.rectangle(img, (60, 140), (140, 290), (40, 40, 40), -1)
        # 오른쪽 눈사람(이중) 말풍선 + 아래쪽 열린 꼬리
        cv2.ellipse(img, (295, 100), (65, 60), 0, 0, 360, (0, 0, 0), 3)
        cv2.ellipse(img, (280, 200), (70, 75), 0, 0, 360, (0, 0, 0), 3)
        cv2.ellipse(img, (295, 100), (62, 57), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(img, (280, 200), (67, 72), 0, 0, 360, (255, 255, 255), -1)
        # 꼬리 부분을 흰색으로 열어 컷 내부 흰 배경과 연결
        cv2.rectangle(img, (255, 260), (305, 285), (255, 255, 255), -1)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        reg = core.Region(230, 50, 345, 260, "orig", "어디가 괜찮다는 거예요?\n자, 어서 가져와요.", "bubble", glyph_size=20)
        self.assertEqual(core._bubble_area(gray, reg), (230, 50, 345, 260))
        lobe = core._bubble_lobe(gray, reg)
        if lobe is not None:
            lm, ox, oy, _ = lobe
            _, lx = np.nonzero(lm)
            self.assertGreater(ox + int(lx.min()), 205)

        out = np.asarray(core.typeset(img, [reg], self.font_path))
        orig_rgb = img[:, :, ::-1]
        self.assertTrue(np.array_equal(out[:, :220], orig_rgb[:, :220]))

        # 왼쪽 테두리가 아예 트여 흰 컷 배경과 합쳐진 경우 _bubble_lobe 도 None 으로 포기해야 함
        open_img = np.full((320, 420), 255, dtype=np.uint8)
        cv2.rectangle(open_img, (20, 20), (400, 300), 0, 4)
        cv2.ellipse(open_img, (295, 100), (65, 60), 0, 0, 360, 0, 3)
        cv2.ellipse(open_img, (280, 200), (70, 75), 0, 0, 360, 0, 3)
        cv2.rectangle(open_img, (205, 60), (265, 260), 255, -1)
        self.assertIsNone(core._bubble_lobe(open_img, reg))
        self.assertEqual(core._bubble_area(open_img, reg), (230, 50, 345, 260))

    def test_closed_snowman_bubble_does_not_spill_outside_box(self):
        img = np.full((320, 420, 3), 255, dtype=np.uint8)
        cv2.rectangle(img, (20, 20), (400, 300), (0, 0, 0), 4)
        # 닫힌 대각선 이중(눈사람) 말풍선
        cv2.ellipse(img, (300, 95), (58, 55), 0, 0, 360, (0, 0, 0), 3)
        cv2.ellipse(img, (265, 205), (68, 70), 0, 0, 360, (0, 0, 0), 3)
        cv2.ellipse(img, (300, 95), (55, 52), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(img, (265, 205), (65, 67), 0, 0, 360, (255, 255, 255), -1)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        reg = core.Region(215, 50, 345, 255, "orig", "어디가 괜찮다는 거예요?\n자, 어서 가져와요.", "bubble", glyph_size=20)
        ax1, ay1, ax2, ay2 = core._bubble_area(gray, reg)
        self.assertGreaterEqual(ax1, reg.x1 - 5)
        self.assertLessEqual(ax2, reg.x2 + 5)

        out = np.asarray(core.typeset(img, [reg], self.font_path))
        orig_rgb = img[:, :, ::-1]
        self.assertTrue(np.array_equal(out[:, : reg.x1 - 4], orig_rgb[:, : reg.x1 - 4]))
        self.assertTrue(np.array_equal(out[:, reg.x2 + 4 :], orig_rgb[:, reg.x2 + 4 :]))

    def test_thin_diagonal_border_blocked_by_4_connectivity(self):
        img = np.full((240, 320), 255, dtype=np.uint8)
        # 1px 대각선 다이아몬드 테두리 (8연결이면 새어 나감, 4연결이면 차단됨)
        pts = np.array([[160, 40], [240, 120], [160, 200], [80, 120]], dtype=np.int32)
        cv2.polylines(img, [pts], True, 0, 1)
        reg = core.Region(130, 85, 190, 155, "orig", "테스트", "bubble", glyph_size=20)
        lobe = core._bubble_lobe(img, reg)
        self.assertIsNotNone(lobe)
        lmask, ox, oy, _ = lobe
        # 다이아몬드 바깥 꼭짓점 근처(예: (x=20, y=20))로 새지 않아야 함
        lx_min, lx_max = ox + int(np.nonzero(lmask)[1].min()), ox + int(np.nonzero(lmask)[1].max())
        ly_min, ly_max = oy + int(np.nonzero(lmask)[0].min()), oy + int(np.nonzero(lmask)[0].max())
        self.assertGreater(lx_min, 75)
        self.assertLess(lx_max, 245)
        self.assertGreater(ly_min, 35)
        self.assertLess(ly_max, 205)

    def test_normal_oval_bubble_still_expands_cleanly(self):
        oval = np.full((300, 400), 255, dtype=np.uint8)
        cv2.ellipse(oval, (200, 150), (70, 80), 0, 0, 360, 0, 4)
        reg = core.Region(185, 95, 215, 205, "orig", "안녕하세요 반가워요", "bubble", glyph_size=20)
        lobe = core._bubble_lobe(oval, reg)
        self.assertIsNotNone(lobe)
        lmask, ox, oy, _ = lobe
        ys, xs = np.nonzero(lmask)
        lx_min, lx_max = ox + int(xs.min()), ox + int(xs.max())
        self.assertGreater(lx_max - lx_min, reg.w + 40)
        self.assertGreater(lx_min, 128)
        self.assertLess(lx_max, 272)


if __name__ == "__main__":
    unittest.main()


class TestCropMediaResolution(unittest.TestCase):
    def test_crops_sent_at_low_resolution_page_at_default(self):
        from google.genai import types

        crop = core._jpeg_part(Image.new("RGB", (40, 40), "white"), core.CROP_MEDIA_RESOLUTION)
        page = core._jpeg_part(Image.new("RGB", (40, 40), "white"))
        self.assertEqual(crop.media_resolution.level, types.PartMediaResolutionLevel.MEDIA_RESOLUTION_LOW)
        self.assertIsNone(page.media_resolution)
        self.assertEqual(crop.inline_data.mime_type, "image/jpeg")

    def test_translate_crops_uses_low_resolution(self):
        from google.genai import types

        seen = {}

        def fake_call(client, model, contents, *a, **k):
            seen["parts"] = [c for c in contents if not isinstance(c, str)]
            return core._CropPage(items=[])

        img = Image.new("RGB", (200, 200), "white")
        with mock.patch.object(core, "_client"), mock.patch.object(core, "_call_gemini", side_effect=fake_call):
            core.translate_crops(img, [(10, 10, 60, 60), (100, 100, 150, 150)], "k")
        self.assertEqual(len(seen["parts"]), 2)
        self.assertTrue(
            all(p.media_resolution.level == types.PartMediaResolutionLevel.MEDIA_RESOLUTION_LOW for p in seen["parts"])
        )

    def test_falls_back_when_model_rejects_media_resolution(self):
        sent = []

        class M:
            def generate_content(self, **kw):
                sent.append(kw["contents"])
                if len(sent) == 1:
                    raise RuntimeError("400 INVALID_ARGUMENT: media_resolution is not supported for this model")
                return type("R", (), {"prompt_feedback": None, "candidates": [], "parsed": {"ok": 1}, "text": ""})()

        logs = []
        part = core._jpeg_part(Image.new("RGB", (20, 20), "white"), "low")
        client = type("C", (), {"models": M()})()
        out = core._call_gemini(client, "m", ["[1]", part, "prompt"], dict, log=logs.append)
        self.assertEqual(out, {"ok": 1})
        self.assertIsNotNone(sent[0][1].media_resolution)
        self.assertIsNone(sent[1][1].media_resolution)
        self.assertTrue(any("해상도" in m for m in logs))


class TestServiceTierEnumNames(unittest.TestCase):
    def test_supports_old_and_new_enum_member_names(self):
        import enum

        Old = enum.Enum("ServiceTier", {"SERVICE_TIER_FLEX": "flex", "SERVICE_TIER_STANDARD": "standard"})
        New = enum.Enum("ServiceTier", {"FLEX": "flex", "STANDARD": "standard"})
        Bare = enum.Enum("ServiceTier", {"STANDARD": "standard"})
        from google.genai import types

        for cls, want in ((Old, "SERVICE_TIER_FLEX"), (New, "FLEX")):
            with mock.patch.object(types, "ServiceTier", cls):
                self.assertEqual(core._service_tier_value("flex"), cls[want])
        with mock.patch.object(types, "ServiceTier", Bare):
            self.assertIsNone(core._service_tier_value("flex"))  # 경고 후 표준으로 요청


class TestLayoutFastPaths(unittest.TestCase):
    def test_span_with_runs_matches_direct_scan(self):
        import numpy as np
        import cv2

        rng = np.random.default_rng(0)
        for _ in range(20):
            inner = np.zeros((rng.integers(60, 200), rng.integers(60, 200)), np.uint8)
            h, w = inner.shape
            cv2.ellipse(inner, (w // 2, h // 2), (w // 3, h // 3), float(rng.integers(0, 180)), 0, 360, 1, -1)
            runs = core._down_runs(inner)
            for _ in range(30):
                top, lh, cx = float(rng.uniform(-5, h)), int(rng.integers(4, 40)), float(rng.uniform(0, w))
                self.assertEqual(core._span(inner, top, lh, cx, runs), core._span(inner, top, lh, cx))

    def test_bubble_lobe_still_found(self):
        import numpy as np
        import cv2

        gray = np.full((400, 400), 255, np.uint8)
        cv2.ellipse(gray, (200, 200), (150, 110), 0, 0, 360, 0, 4)
        res = core._bubble_lobe(gray, core.Region(130, 150, 270, 250, "a", "b", "bubble"))
        self.assertIsNotNone(res)
        lobe, wx, wy, _ = res
        ys, xs = np.nonzero(lobe)
        # 테두리 안쪽을 거의 다 채우되 바깥으로 새지 않음
        self.assertGreater(xs.max() - xs.min(), 260)
        self.assertLess(xs.max() - xs.min(), 300)
        self.assertGreater(ys.max() - ys.min(), 180)
        self.assertLess(ys.max() - ys.min(), 220)


class TestWorkName(unittest.TestCase):
    def test_parse_work_name(self):
        cases = {
            "(C99) [サークル (山田太郎)] 夏の終わり (オリジナル) [Korean] [Digital]": ("山田太郎", "夏の終わり"),
            "[Author Name] Some Title Vol.2 [English]": ("Author Name", "Some Title Vol.2"),
            "작가 - 제목입니다": ("작가", "제목입니다"),
            "夏の終わり": ("", "夏の終わり"),
        }
        for name, want in cases.items():
            self.assertEqual(core.parse_work_name(name), want, name)

    def test_zip_member_name_restores_legacy_encoding(self):
        import zipfile

        for enc, name in (("cp932", "第1話/ページ01.jpg"), ("cp949", "1화/표지.jpg"), ("utf-8", "표지.jpg"), ("ascii", "001.jpg")):
            info = zipfile.ZipInfo(name.encode(enc).decode("cp437"))
            self.assertEqual(core.zip_member_name(info), name)
        info = zipfile.ZipInfo("표지.jpg")
        info.flag_bits = 0x800
        self.assertEqual(core.zip_member_name(info), "표지.jpg")

    def test_guess_source_and_safe_name(self):
        self.assertEqual(core.guess_work_source(["C:/x/Downloads/[作者] 本/001.jpg"]), "[作者] 本")
        self.assertEqual(core.guess_work_source(["C:/x/Downloads/MyTitle_01.jpg"]), "MyTitle")
        self.assertEqual(core.format_work_name("a", 'b:c?'), "[a] b c")
        self.assertEqual(core.format_work_name("", "제목"), "제목")

    def test_translate_title_skips_korean_and_falls_back(self):
        with mock.patch.object(core, "_call_gemini") as call:
            self.assertEqual(core.translate_title("한국어 제목", "k"), "한국어 제목")
            call.assert_not_called()
        with mock.patch.object(core, "_client"), mock.patch.object(core, "_call_gemini", side_effect=RuntimeError("x")):
            self.assertEqual(core.translate_title("Title", "k"), "Title")
        with mock.patch.object(core, "_client"), mock.patch.object(
            core, "_call_gemini", return_value=core._TitleResult(title="「제목」")
        ):
            self.assertEqual(core.translate_title("Title", "k"), "제목")


class TestEraseCache(unittest.TestCase):
    def test_render_rebuilds_clean_from_patches_identically(self):
        import numpy as np
        from PIL import Image, ImageDraw

        im = Image.new("RGB", (600, 900), "white")
        d = ImageDraw.Draw(im)
        d.ellipse([100, 100, 500, 400], outline="black", width=4)
        d.text((260, 240), "TEXT", fill="black")
        for y in range(500, 900, 6):
            d.line([(0, y), (600, y + 40)], fill=(90, 90, 90), width=2)  # 그림 배경 위 글자 → inpaint
        d.text((250, 700), "SFX!!", fill="black")
        regs = [core.Region(220, 220, 380, 280, "TEXT", "텍스트", "bubble"), core.Region(230, 680, 330, 730, "SFX", "쾅", "sfx")]
        R = lambda: [core.Region.from_dict(r.to_dict()) for r in regs]
        cache = {}
        a = np.asarray(core.render(im, R(), None, None, False, cache))
        self.assertIn("patches", cache)
        light = {k: v for k, v in cache.items() if k != "clean"}
        with mock.patch.object(core, "clean_text", side_effect=AssertionError("다시 지우면 안 됨")):
            b = np.asarray(core.render(im, R(), None, None, False, light))
        self.assertTrue(np.array_equal(a, b))

    def test_local_inpaint_matches_full(self):
        import numpy as np
        import cv2

        rng = np.random.default_rng(1)
        img = rng.integers(0, 255, (700, 500, 3), dtype=np.uint8)
        mask = np.zeros((700, 500), np.uint8)
        mask[100:130, 50:120] = 1
        mask[600:640, 400:470] = 1
        mask[300, 250] = 1  # 한 점짜리도 빠지면 안 됨
        full = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
        self.assertTrue(np.array_equal(core._inpaint_telea_local(img, mask, 5), full))
