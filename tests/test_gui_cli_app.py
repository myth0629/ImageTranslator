from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, QRectF, QSettings, Qt
from PySide6.QtWidgets import QApplication

import core
import gui


def _load_app_with_stub():
    if "gradio" in sys.modules and hasattr(sys.modules["gradio"], "Blocks"):
        import app as web_app

        return web_app

    class _Dummy:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def click(self, *a, **kw):
            pass

        def launch(self, *a, **kw):
            pass

    gr = types.SimpleNamespace(
        Blocks=_Dummy,
        Markdown=_Dummy,
        State=_Dummy,
        Row=_Dummy,
        Column=_Dummy,
        File=_Dummy,
        Textbox=_Dummy,
        Dropdown=_Dummy,
        Checkbox=_Dummy,
        Button=_Dummy,
        Gallery=_Dummy,
        Dataframe=_Dummy,
        Progress=_Dummy,
        Error=RuntimeError,
    )
    sys.modules["gradio"] = gr
    import app as web_app

    return web_app


class TestGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qtapp = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.td = Path(self.tmp.name)
        ini_path = self.td / "settings.ini"
        self.test_settings = QSettings(str(ini_path), QSettings.Format.IniFormat)
        self.win = gui.MainWindow()
        self.win._upd_timer.stop()
        self.win.settings = self.test_settings

    def tearDown(self):
        self.win.dirty = False
        gui.Page.clear_image_cache()
        self.win.close()
        self.tmp.cleanup()

    def _make_img(self, name: str, size=(100, 80), color="white") -> Path:
        p = self.td / name
        Image.new("RGB", size, color).save(p)
        return p

    def _use_local(self):
        self.win.cb_engine.setCurrentIndex(self.win.cb_engine.findData("local"))

    def test_detail_panel_direction_and_angle(self):
        win = self.win
        win.add_paths([str(self._make_img("a.png"))])
        page = win.page()
        page.regions = [core.Region(10, 10, 60, 30, "ド", "두", "sfx", auto_angle=12.4)]
        win.fill_table(select=0)
        self.assertTrue(win.chk_detail_angle.isChecked())
        self.assertEqual(win.sp_detail_angle.value(), 12)
        self.assertEqual(page.undo_stack, [])  # 값을 표시하는 것만으로는 바뀌지 않음

        win.sp_detail_angle.setValue(20)
        win.sp_detail_angle.setValue(25)
        self.assertEqual(page.regions[0].angle, 25.0)
        self.assertFalse(win.chk_detail_angle.isChecked())
        self.assertEqual(len(page.undo_stack), 1)  # 연속 조절은 한 번에 되돌리기

        win.chk_detail_angle.setChecked(True)
        self.assertIsNone(page.regions[0].angle)
        self.assertEqual(win.sp_detail_angle.value(), 12)

        win.cb_detail_dir.setCurrentIndex(2)
        win.cb_detail_dir.activated.emit(2)
        self.assertIs(page.regions[0].vertical, True)
        win.undo()
        self.assertIsNone(page.regions[0].vertical)

    def test_engine_choice_reaches_worker(self):
        self.win.add_paths([str(self._make_img("a.png"))])
        self.win.ed_key.setText("k")
        self.win.sp_workers.setValue(3)
        with mock.patch.object(self.win, "_run_worker") as run, mock.patch.object(gui.local_llm, "is_ready", return_value=True):
            self.win._start_translate_task([0], "translate")
            api = run.call_args.args[1]
            self._use_local()
            self.win.ed_key.setText("")
            self.win._start_translate_task([0], "translate")
            local = run.call_args.args[1]
        self.assertEqual((api["api_key"], api["workers"]), ("k", 3))
        self.assertFalse(gui.local_llm.is_local(api["model"]))
        self.assertEqual((local["model"], local["workers"]), (gui.local_llm.LOCAL_MODEL, 1))
        self.assertFalse(self.win.form_api.isRowVisible(self.win.cb_model))
        self.assertIn("로컬", self.win.lbl_status_model.text())

    def test_local_engine_reverts_when_not_installed(self):
        with mock.patch.object(gui.local_llm, "is_ready", return_value=False), \
                mock.patch.object(gui.local_llm, "unsupported_reason", return_value="GPU 없음"), \
                mock.patch.object(gui.QMessageBox, "warning"):
            self._use_local()
            self.win.on_engine_changed()
        self.assertEqual(self.win.cb_engine.currentData(), "api")

    def test_dpapi_round_trip(self):
        secret = "AIzaSy-test-secret-12345"
        enc = gui._protect_secret(secret)
        if sys.platform == "win32":
            self.assertTrue(enc.startswith(gui._DPAPI_PREFIX))
            self.assertNotIn(secret, enc)
        self.assertEqual(gui._unprotect_secret(enc), secret)
        # Legacy plaintext stays readable
        self.assertEqual(gui._unprotect_secret("legacy-plain-key"), "legacy-plain-key")

    def test_page_lazy_loading_and_lru_eviction(self):
        paths = [self._make_img(f"p{i}.png", (40, 40)) for i in range(4)]
        pages = [gui.Page(str(p)) for p in paths]
        for p in pages:
            self.assertIsNone(p._image)
            self.assertEqual(p.size, (40, 40))
        with mock.patch.object(gui.Page, "MAX_CACHED_PAGES", 2):
            pages[0]._pinned = True
            _ = pages[0].image
            _ = pages[1].image
            _ = pages[2].image
            self.assertIsNotNone(pages[0]._image)  # pinned -> kept
            self.assertIsNone(pages[1]._image)     # evicted
            self.assertIsNotNone(pages[2]._image)

    def test_clamp_rect_and_box_item_resize(self):
        page = gui.Page(str(self._make_img("img.png", (100, 80))))
        self.assertEqual(self.win._clamp_rect(page, QRectF(99, 79, 20, 20)), (96, 76, 100, 80))
        self.assertEqual(self.win._clamp_rect(page, QRectF(-10, -5, 3, 2)), (0, 0, 4, 4))

        bi = gui.BoxItem(self.win.view, 0, QRectF(10, 10, 40, 40), empty=False)
        self.win.view.scene().addItem(bi)

        class FakeEvt:
            def __init__(self, pos):
                self._p = pos

            def pos(self):
                return self._p

            def accept(self):
                pass

        bi._resize_edges = (True, True, False, False)
        bi.mouseMoveEvent(FakeEvt(QPointF(200, 200)))
        self.assertGreaterEqual(bi.rect().width(), 6)
        self.assertGreaterEqual(bi.rect().height(), 6)
        self.assertEqual(bi._label.pos(), bi.rect().topLeft())

    def test_shortcuts_are_widget_scoped(self):
        self.assertGreater(len(self.win._shortcuts), 0)
        self.assertTrue(all(sc.context() == Qt.ShortcutContext.WidgetShortcut for sc in self.win._shortcuts))

    def test_undo_redo_regions(self):
        p = self._make_img("u.png")
        self.win.add_paths([str(p)])
        page = self.win.page()
        self.win.on_box_drawn(QRectF(10, 10, 40, 30))
        self.assertEqual(len(page.regions), 1)
        self.win.table.selectRow(0)
        self.win.delete_region()
        self.assertEqual(len(page.regions), 0)
        self.win.undo()
        self.assertEqual(len(page.regions), 1)
        self.win.redo()
        self.assertEqual(len(page.regions), 0)

    def test_move_and_remove_page(self):
        p1 = self._make_img("p1.png")
        p2 = self._make_img("p2.png")
        self.win.add_paths([str(p1), str(p2)])
        self.assertEqual([pg.name for pg in self.win.pages], ["p1.png", "p2.png"])
        self.win.move_page(0, 1)
        self.assertEqual([pg.name for pg in self.win.pages], ["p2.png", "p1.png"])
        self.win.remove_page(0)
        self.assertEqual([pg.name for pg in self.win.pages], ["p1.png"])

    def test_atomic_save_and_open_with_corrupt_image_and_settings(self):
        good = self._make_img("good.png")
        bad = self.td / "bad.png"
        bad.write_bytes(b"not a real image")
        self.win.add_paths([str(good)])
        self.win.cb_dir.setCurrentIndex(self.win.cb_dir.findData("ltr"))
        self.win.chk_sfx.setChecked(True)
        proj = self.td / "test.mtproj"
        self.win.project_path = str(proj)
        self.assertTrue(self.win.save_project())
        self.assertTrue(proj.is_file())
        self.assertEqual(list(self.td.glob("*.tmp")), [])

        # Inject corrupt page entry into saved project and open
        import json

        data = json.loads(proj.read_text(encoding="utf-8"))
        data["pages"].append({"path": "bad.png", "abs_path": str(bad), "status": "대기", "error": "", "regions": []})
        proj.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        self.win.dirty = False
        with mock.patch("gui.QMessageBox.warning") as warn_mock:
            self.win.open_project(str(proj))
        self.assertEqual(len(self.win.pages), 1)
        self.assertEqual(self.win.pages[0].name, "good.png")
        self.assertEqual(self.win.cb_dir.currentData(), "ltr")
        self.assertTrue(self.win.chk_sfx.isChecked())
        warn_mock.assert_called_once()

    def test_font_edit_and_box_edit_skip_render(self):
        p1 = self._make_img("f1.png")
        p2 = self._make_img("f2.png")
        self.win.add_paths([str(p1), str(p2)])
        page = self.win.pages[0]
        other = self.win.pages[1]
        page.regions = [core.Region(10, 10, 40, 30, "a", "b", "bubble")]
        page.status = gui.Page.DONE
        old_res = Image.new("RGB", (100, 80), "white")
        page.result = old_res
        other.result = Image.new("RGB", (100, 80), "white")
        self.win._on_font_edited()
        self.assertIsNone(other.result)  # inactive page cleared lazily
        for _ in range(4):
            self.qtapp.processEvents()
            if self.win.render_worker is not None and self.win.render_worker.isRunning():
                self.win.render_worker.wait(5000)
                self.qtapp.processEvents()
            if page.result is not None:
                break
        self.assertIsNotNone(page.result)
        self.assertIsNot(page.result, old_res)  # active page re-rendered asynchronously
        self.win.act_edit.setChecked(True)
        with mock.patch.object(self.win, "_ensure_result", side_effect=AssertionError("should skip render in edit mode")):
            with mock.patch.object(gui, "render", side_effect=AssertionError("should skip render in edit mode")):
                self.win.rerender_current()
                if self.win.render_worker is not None and self.win.render_worker.isRunning():
                    self.win.render_worker.wait(5000)
                self.qtapp.processEvents()

    def test_async_thumbnails_and_mask_b64_cache_and_export_worker(self):
        import models

        p = self._make_img("async.png", (64, 48))
        self.win.add_paths([str(p)])
        pg = self.win.pages[0]
        # Page.__init__ reads only header; thumbnail is produced in background
        if self.win.thumb_worker is not None and self.win.thumb_worker.isRunning():
            self.win.thumb_worker.wait(5000)
        self.qtapp.processEvents()
        self.assertIsNotNone(pg.thumb)

        # mask base64 cache avoids re-encoding unchanged mask
        pg.text_mask = np.zeros((48, 64), np.uint8)
        with mock.patch.object(models, "encode_mask", wraps=models.encode_mask) as spy_enc:
            first = pg.encoded_mask()
            second = pg.encoded_mask()
            self.assertEqual(first, second)
            self.assertEqual(spy_enc.call_count, 1)
            pg.text_mask = np.ones((48, 64), np.uint8)
            pg.encoded_mask()
            self.assertEqual(spy_enc.call_count, 2)

        # export_results runs asynchronously via ExportWorker
        pg.regions = [core.Region(5, 5, 30, 25, "hi", "안녕", "bubble")]
        pg.status = gui.Page.DONE
        out_dir = self.td / "exp_out"
        out_dir.mkdir()
        self.win.export_meta = {"source": gui.guess_work_source([pg.path]), "author": "작가", "title": "제목"}

        def accept(dlg):
            dlg.ed_dir.setText(str(out_dir))
            return gui.QDialog.DialogCode.Accepted

        with mock.patch.object(gui.ExportDialog, "exec", accept), mock.patch("gui.translate_title") as tr:
            self.win.export_results()
        tr.assert_not_called()  # 프로젝트에 저장된 제목이 있으면 다시 번역하지 않음
        self.assertIsNotNone(self.win.export_worker)
        self.assertTrue(self.win.export_worker.wait(5000))
        self.qtapp.processEvents()
        self.assertTrue((out_dir / "[작가] 제목" / "async.png").is_file())
        self.assertTrue((out_dir / "[작가] 제목" / "async.json").is_file())

        # zip 선택
        def accept_zip(dlg):
            dlg.ed_dir.setText(str(out_dir))
            dlg.rb_zip.setChecked(True)
            dlg.chk_json.setChecked(False)
            return gui.QDialog.DialogCode.Accepted

        with mock.patch.object(gui.ExportDialog, "exec", accept_zip):
            self.win.export_results()
        self.assertTrue(self.win.export_worker.wait(5000))
        self.qtapp.processEvents()
        import zipfile

        with zipfile.ZipFile(out_dir / "[작가] 제목.zip") as zf:
            self.assertEqual(zf.namelist(), ["async.png"])
        self.assertFalse((out_dir / "[작가] 제목.zip.part").exists())

    def _export(self, out_dir, title, setup=lambda dlg: None):
        self.win.export_meta = {
            "source": gui.guess_work_source([pg.path for pg in self.win.pages]), "author": "", "title": title,
        }

        def accept(dlg):
            dlg.ed_dir.setText(str(out_dir))
            setup(dlg)
            return gui.QDialog.DialogCode.Accepted

        self.win.export_worker = None
        with mock.patch.object(gui.ExportDialog, "exec", accept):
            self.win.export_results()
        if self.win.export_worker is not None:
            self.assertTrue(self.win.export_worker.wait(5000))
            self.qtapp.processEvents()

    def test_export_image_format(self):
        src = self.td / "src_fmt"
        src.mkdir()
        img = Image.new("RGB", (64, 48), "white")
        img.save(src / "a.jpg", "JPEG")
        img.save(src / "b.webp", "WEBP")
        img.save(src / "c.png", "PNG")
        img.save(src / "d.jpg", "PNG")  # 확장자와 실제 형식이 다른 파일
        self.win.add_paths([str(src)])
        for pg in self.win.pages:
            pg.regions = [core.Region(5, 5, 30, 25, "hi", "안녕", "bubble")]
            pg.status = gui.Page.DONE

        def pick(fmt, as_zip=False):
            def setup(dlg):
                (dlg.rb_zip if as_zip else dlg.rb_folder).setChecked(True)
                dlg.cb_image_format.setCurrentIndex(dlg.cb_image_format.findData(fmt))
                self.assertEqual(dlg.rb_zip.isChecked(), as_zip)
                dlg.chk_json.setChecked(False)
            return setup

        def formats(d):
            out = {}
            for f in d.iterdir():
                with Image.open(f) as im:
                    out[f.name] = im.format
            return out

        self._export(self.td, "same", pick("source"))
        self.assertEqual(formats(self.td / "same"), {"a.jpg": "JPEG", "b.webp": "WEBP", "c.png": "PNG", "d.png": "PNG"})
        self._export(self.td, "lossless", pick("png"))
        self.assertEqual(set(formats(self.td / "lossless").values()), {"PNG"})
        self.assertEqual(self.win.settings.value("export_format"), "png")
        self._export(self.td, "zipped", pick("source", True))
        with zipfile.ZipFile(self.td / "zipped.zip") as zf:
            self.assertEqual(zf.namelist(), ["a.jpg", "b.webp", "c.png", "d.png"])

        # 저장 폴더가 원본 폴더면 덮어쓰지 않고 중단
        before = (src / "a.jpg").read_bytes()
        with mock.patch("gui.QMessageBox.warning") as warn:
            self._export(self.td, "src_fmt", pick("source"))
        warn.assert_called_once()
        self.assertIsNone(self.win.export_worker)
        self.assertEqual((src / "a.jpg").read_bytes(), before)

    def _pages(self, n):
        d = self.td / "pages"
        d.mkdir()
        for i in range(n):
            Image.new("RGB", (64, 48), (250, 250, 240 + i)).save(d / f"{i + 1}.jpg", "JPEG", quality=60)
        self.win.add_paths([str(d)])
        return self.win.pages

    def _select(self, *rows):
        self.win._go_row(rows[0])
        for r in rows:
            self.win.page_list.item(r).setSelected(True)

    def _zip(self, name, members, compress=zipfile.ZIP_DEFLATED):
        import io

        path = self.td / name
        with zipfile.ZipFile(path, "w", compress) as zf:
            for i, m in enumerate(members):
                buf = io.BytesIO()
                Image.new("RGB", (64, 48), (250, 240, i)).save(buf, "JPEG" if m.endswith("jpg") else "PNG")
                zf.writestr(m, buf.getvalue() if m.endswith(("jpg", "png")) else b"text")
        return path

    def test_add_zip_reads_pages_in_order_without_extracting(self):
        z1 = self._zip("[山田] 本 1.zip", ["v/vol.10/1.jpg", "v/vol.2/10.jpg", "v/vol.2/2.png", "v/info.txt", "__MACOSX/v/._1.jpg", "../out.jpg"])
        z2 = self._zip("[山田] 本 2.cbz", ["1.jpg", "2.jpg"], zipfile.ZIP_STORED)
        before = {f.name for f in self.td.iterdir()}
        self.win.add_paths([str(z2), str(z1)])
        got = [(Path(p.path).suffix, p.member) for p in self.win.pages]
        self.assertEqual(got, [(".zip", m) for m in ("../out.jpg", "v/vol.2/2.png", "v/vol.2/10.jpg", "v/vol.10/1.jpg")] + [(".cbz", "1.jpg"), (".cbz", "2.jpg")])
        self.win.add_paths([str(z1)])  # 같은 ZIP을 다시 넣어도 중복되지 않음
        self.assertEqual(len(self.win.pages), 6)
        self.assertEqual(self.win.pages[1].image.size, (64, 48))
        self.assertEqual({f.name for f in self.td.iterdir()} - {"settings.ini"}, before - {"settings.ini"})
        self.assertEqual(self.win._work_info()[:2], ("山田", "本 1"))

    def test_bad_zip_is_reported_and_others_still_added(self):
        bad = self.td / "bad.zip"
        bad.write_bytes(b"not a zip")
        empty = self._zip("empty.zip", ["readme.txt"])
        locked = self._zip("locked.zip", ["1.jpg"])
        data = bytearray(locked.read_bytes())
        data[6] |= 1
        data[data.index(b"PK\x01\x02") + 8] |= 1
        locked.write_bytes(data)
        ok = self._make_img("ok.png")
        with mock.patch("gui.QMessageBox.warning") as warn:
            self.win.add_paths([str(p) for p in (bad, empty, locked, ok)])
        self.assertEqual([p.name for p in self.win.pages], ["ok.png"])
        msg = warn.call_args.args[2]
        for word in ("손상", "이미지가 없습니다", "암호"):
            self.assertIn(word, msg)

    def test_zip_pages_project_and_export(self):
        z = self._zip("[작가] 제목.zip", ["a/1.jpg", "b/1.jpg"])
        before = z.read_bytes()
        self.win.add_paths([str(z)])
        self.win.project_path = str(self.td / "t.mtproj")
        self.win.set_excluded([1], True)
        self.assertTrue(self.win.save_project())
        self.win.open_project(self.win.project_path)
        pages = self.win.pages
        self.assertEqual([p.member for p in pages], ["a/1.jpg", "b/1.jpg"])
        pages[0].regions = [core.Region(5, 5, 30, 25, "hi", "안녕", "bubble")]
        pages[0].status = gui.Page.DONE
        # ZIP 옆에 같은 이름의 폴더로 내보내기
        self._export(self.td, "제목", lambda dlg: dlg.ed_author.setText("작가"))
        out = self.td / "[작가] 제목"
        self.assertEqual({f.name for f in out.iterdir()}, {"1.jpg", "1.json", "1_2.jpg"})
        with zipfile.ZipFile(z) as zf:
            self.assertEqual((out / "1_2.jpg").read_bytes(), zf.read("b/1.jpg"))

        # 원본 ZIP 자리에 ZIP으로 내보내면 중단
        def same_zip(dlg):
            dlg.ed_author.setText("작가")
            dlg.rb_zip.setChecked(True)

        with mock.patch("gui.QMessageBox.warning") as warn:
            self._export(self.td, "제목", same_zip)
        warn.assert_called_once()
        self.assertIsNone(self.win.export_worker)
        self.assertEqual(z.read_bytes(), before)

    def test_excluded_pages_skip_batch_but_run_when_picked(self):
        pages = self._pages(4)
        win = self.win
        win.set_excluded([0, 2], True)
        self.assertTrue(win.dirty)
        self.assertIn("제외", win.page_list.item(0).text())
        self.assertEqual(win.lbl_page_summary.text(), "0 / 2 완료")
        yes = gui.QMessageBox.StandardButton.Yes
        no = gui.QMessageBox.StandardButton.No
        with mock.patch.object(win, "_start_translate_task") as tr, mock.patch.object(win, "_run_worker") as run, \
                mock.patch("gui.models.local_detector_ready", return_value=True), \
                mock.patch("gui.QMessageBox.question", return_value=yes) as ask, \
                mock.patch("gui.QMessageBox.information") as info:
            win.start_translate(all_pages=True)
            self.assertEqual(tr.call_args.args[0], [1, 3])
            win.start_scan(all_pages=True)
            self.assertEqual(run.call_args.args[0], [1, 3])
            # 나머지가 모두 끝난 뒤(전체 다시 실행)에도 제외한 페이지는 들어가지 않음
            for p in pages:
                p.regions = [core.Region(5, 5, 30, 25, "hi", "안녕", "bubble")]
                p.status = gui.Page.DONE
            win.start_translate(all_pages=True)
            self.assertEqual(tr.call_args.args[0], [1, 3])
            win.start_scan(all_pages=True)
            self.assertEqual(run.call_args.args[0], [1, 3])
            win.start_box_translate(all_pages=True)
            self.assertEqual(tr.call_args.args, ([1, 3], "boxes"))
            # 직접 고르면 제외 상태여도 실행하고, 완료된 페이지는 덮어쓰기 전에 확인
            ask.reset_mock()
            win.start_translate(all_pages=False, rows=[0, 1])
            self.assertEqual(tr.call_args.args[0], [0, 1])
            ask.assert_called_once()
            win._go_row(2)
            win.start_translate(all_pages=False)
            self.assertEqual(tr.call_args.args[0], [2])
            tr.reset_mock()
            ask.return_value = no
            win.start_translate(all_pages=False, rows=[0, 1])
            tr.assert_not_called()
            # 모두 제외하면 안내만
            win.set_excluded(range(4), True)
            info.assert_not_called()
            win.start_translate(all_pages=True)
            win.start_box_translate(all_pages=True)
            tr.assert_not_called()
            self.assertEqual(info.call_count, 2)
            win.export_results()
            self.assertEqual(info.call_count, 3)
        self.assertFalse(win.act_export.isEnabled())

    def test_excluded_state_saved_in_project(self):
        self._pages(2)
        self.win.set_excluded([1], True)
        self.win.project_path = str(self.td / "t.mtproj")
        self.assertTrue(self.win.save_project())
        self.win.open_project(self.win.project_path)
        self.assertEqual([p.excluded for p in self.win.pages], [False, True])
        self.assertIn("제외", self.win.page_list.item(1).text())

    def test_excluded_pages_exported_as_original_file(self):
        pages = self._pages(3)
        for p in pages[:2]:
            p.regions = [core.Region(5, 5, 30, 25, "hi", "안녕", "bubble")]
            p.status = gui.Page.DONE
        self.win.set_excluded([1, 2], True)  # 2쪽은 번역까지 끝난 페이지
        orig = [Path(p.path).read_bytes() for p in pages]

        def png(as_zip):
            def setup(dlg):
                (dlg.rb_zip if as_zip else dlg.rb_folder).setChecked(True)
                dlg.cb_image_format.setCurrentIndex(dlg.cb_image_format.findData("png"))
                dlg.chk_json.setChecked(True)
            return setup

        self._export(self.td, "out", png(False))
        out = self.td / "out"
        self.assertEqual({f.name for f in out.iterdir()}, {"1.png", "1.json", "2.jpg", "3.jpg"})
        self.assertEqual([(out / f"{i}.jpg").read_bytes() for i in (2, 3)], orig[1:])
        self._export(self.td, "out", png(True))
        with zipfile.ZipFile(self.td / "out.zip") as zf:
            self.assertEqual(zf.namelist(), ["1.png", "1.json", "2.jpg", "3.jpg"])
            self.assertEqual(zf.read("2.jpg"), orig[1])

    def test_page_multi_select_menu_and_remove(self):
        pages = self._pages(5)
        win = self.win
        self._select(0, 1, 3)
        self.assertEqual(win._selected_rows(), [0, 1, 3])
        labels = [a.text() for a in win._page_menu(1).actions()]
        self.assertIn("선택한 3장만 번역", labels)
        self.assertIn("선택한 3장 작업에서 제외", labels)
        self.assertNotIn("선택한 3장 제외 해제", labels)
        self.assertIn("이 페이지 번역", [a.text() for a in win._page_menu(4).actions()])  # 선택 밖을 우클릭
        next(a for a in win._page_menu(1).actions() if a.text() == "선택한 3장 작업에서 제외").trigger()
        self.assertEqual([p.excluded for p in pages], [True, True, False, True, False])
        # 필터로 숨겨진 선택은 대상이 아님
        self._select(2, 3)
        win._set_page_filter("wait")
        self.assertEqual(win._selected_rows(), [2])
        win._set_page_filter("all")
        # 페이지를 옮기면 그 페이지만 선택
        win.step_page(1)
        self.assertEqual(win._selected_rows(), [win.current])
        keep = [pages[1], pages[4]]
        self._select(0, 2, 3)
        with mock.patch("gui.QMessageBox.question", return_value=gui.QMessageBox.StandardButton.Yes):
            win.remove_pages(win._selected_rows())
        self.assertEqual(win.pages, keep)
        self.assertEqual(win.page_list.count(), 2)
        self.assertEqual(win._selected_rows(), [win.current])

    def test_export_dialog_translates_foreign_title(self):
        d = self.td / "[山田] 夏の終わり [Digital]"
        d.mkdir()
        Image.new("RGB", (40, 40), "white").save(d / "001.png")
        self.win.add_paths([str(d)])
        author, title, src, need = self.win._work_info()
        self.assertEqual((author, title, src, need), ("山田", "夏の終わり", "夏の終わり", True))
        with mock.patch("gui.translate_title", return_value="여름의 끝") as tr:
            dlg = gui.ExportDialog(self.win, str(self.td), author, title, src, need, False, True, None, "m")
            self.assertTrue(dlg.title_worker.wait(3000))
            self.qtapp.processEvents()
        tr.assert_called_once()
        self.assertEqual(dlg.ed_title.text(), "여름의 끝")
        self.assertEqual(dlg.target(), self.td / "[山田] 여름의 끝")
        dlg.rb_zip.setChecked(True)
        self.assertEqual(dlg.target(), self.td / "[山田] 여름의 끝.zip")
        dlg.reject()

    def test_released_page_keeps_erase_patches(self):
        page = gui.Page.__new__(gui.Page)
        page._image, page.result = object(), object()
        page.cache = {"key": 1, "clean": object(), "patches": [], "lobes": {}}
        page.release_memory()
        self.assertEqual(set(page.cache), {"key", "patches", "lobes"})
        page.cache = {"key": 1, "clean": object()}  # 예전 형식 캐시는 통째로 비움
        page.release_memory()
        self.assertEqual(page.cache, {})

    def test_update_menu_and_title_version(self):
        import updater
        from version import APP_VERSION

        self.assertIn(f"v{APP_VERSION}", self.win.windowTitle())
        self.assertTrue(hasattr(self.win, "act_update"))
        self.assertTrue(hasattr(self.win, "act_auto_update"))
        info_same = updater.UpdateInfo(current_version=APP_VERSION, latest_version=APP_VERSION, available=False)
        with mock.patch("gui.QMessageBox.information") as info_mock:
            self.win._on_update_checked(info_same, manual=True)
        info_mock.assert_called_once()
        # Silent background check does not pop up dialogs when already up-to-date
        with mock.patch("gui.QMessageBox.information") as info_mock:
            self.win._on_update_checked(info_same, manual=False)
        info_mock.assert_not_called()

    def test_device_and_per_kind_font_settings_persist(self):
        import models

        orig_dev = models.get_device_mode()
        try:
            self.win.ed_font_narration.setText("C:/fonts/narr.ttf")
            self.win.ed_font_sfx.setText("C:/fonts/sfx.ttf")
            self.win.cb_device.setCurrentIndex(self.win.cb_device.findData("cpu"))
            self.win.on_device_changed()
            self.assertEqual(models.get_device_mode(), "cpu")
            self.assertEqual(
                self.win._font_map(),
                {"narration": "C:/fonts/narr.ttf", "sfx": "C:/fonts/sfx.ttf"},
            )
            self.win._save_settings()
            self.win.ed_font_narration.clear()
            self.win.ed_font_sfx.clear()
            self.win.cb_device.setCurrentIndex(self.win.cb_device.findData("auto"))
            self.win._load_settings()
            self.assertEqual(self.win.ed_font_narration.text(), "C:/fonts/narr.ttf")
            self.assertEqual(self.win.ed_font_sfx.text(), "C:/fonts/sfx.ttf")
            self.assertEqual(self.win.cb_device.currentData(), "cpu")

            # Verify .mtproj round-trip preserves font_map fields, thinking_level, and service_tier
            self.win.cb_thinking.setCurrentIndex(self.win.cb_thinking.findData("minimal"))
            self.win.cb_tier.setCurrentIndex(self.win.cb_tier.findData("flex"))
            self.win._save_settings()
            self.win.cb_thinking.setCurrentIndex(self.win.cb_thinking.findData("high"))
            self.win.cb_tier.setCurrentIndex(self.win.cb_tier.findData("standard"))
            self.win._load_settings()
            self.assertEqual(self.win.cb_thinking.currentData(), "minimal")
            self.assertEqual(self.win.cb_tier.currentData(), "flex")
            proj = self.td / "fonts.mtproj"
            self.win.project_path = str(proj)
            self.assertTrue(self.win.save_project())
            self.win.ed_font_narration.clear()
            self.win.ed_font_sfx.clear()
            self.win.cb_thinking.setCurrentIndex(self.win.cb_thinking.findData("high"))
            self.win.cb_tier.setCurrentIndex(self.win.cb_tier.findData("standard"))
            self.win.open_project(str(proj))
            self.assertEqual(self.win.ed_font_narration.text(), "C:/fonts/narr.ttf")
            self.assertEqual(self.win.ed_font_sfx.text(), "C:/fonts/sfx.ttf")
            self.assertEqual(self.win.cb_thinking.currentData(), "minimal")
            self.assertEqual(self.win.cb_tier.currentData(), "flex")
        finally:
            models.set_device(orig_dev)

    def test_fit_height_width_page_zoom_and_persistence(self):
        p = self._make_img("tall.png", (800, 1600))
        self.win.resize(1280, 800)
        self.win.show()
        self.win.add_paths([str(p)])
        self.qtapp.processEvents()
        self.win.view.set_image(self.win.pages[0].image, keep_view=False)
        self.qtapp.processEvents()

        vw = max(16, self.win.view.viewport().width() - gui.ImageView.FIT_PADDING)
        vh = max(16, self.win.view.viewport().height() - gui.ImageView.FIT_PADDING)

        # Fit height (세로 맞춤)
        self.win.view.fit_height()
        self.assertEqual(self.win.view.fit_mode, "height")
        self.assertTrue(self.win.btn_fit_height.isChecked())
        self.assertFalse(self.win.btn_fit_width.isChecked())
        self.assertAlmostEqual(self.win.view.current_zoom(), vh / 1600.0, delta=0.02)

        # Fit width (폭 맞춤)
        self.win.view.fit_width()
        self.assertEqual(self.win.view.fit_mode, "width")
        self.assertTrue(self.win.btn_fit_width.isChecked())
        self.assertFalse(self.win.btn_fit_height.isChecked())
        self.assertAlmostEqual(self.win.view.current_zoom(), vw / 800.0, delta=0.02)

        # Fit page (화면 맞춤)
        self.win.view.fit_page()
        self.assertEqual(self.win.view.fit_mode, "page")
        self.assertTrue(self.win.btn_fit_page.isChecked())
        self.assertAlmostEqual(self.win.view.current_zoom(), min(vw / 800.0, vh / 1600.0), delta=0.02)

        # Free zoom & 100% reset
        self.win.view.zoom_reset()
        self.assertEqual(self.win.view.fit_mode, "free")
        self.assertAlmostEqual(self.win.view.current_zoom(), 1.0, delta=0.005)
        self.assertEqual(self.win.btn_zoom_pct.text(), "100%")
        self.assertFalse(self.win.btn_fit_height.isChecked())
        self.win.view.zoom_by(1.5)
        self.assertAlmostEqual(self.win.view.current_zoom(), 1.5, delta=0.01)

        # Persistence across settings reload
        self.win.view.fit_height()
        self.win._save_settings()
        self.win.view.fit_width()
        self.win._load_settings()
        self.assertEqual(self.win.view._last_fit_mode, "height")
        self.assertTrue(self.win.btn_fit_height.isChecked())

    def test_tall_webtoon_auto_fits_width_but_keeps_preference(self):
        tall = Image.new("RGB", (800, 6000), "white")
        normal = Image.new("RGB", (800, 1200), "white")
        self.win.resize(1280, 800)
        self.win.show()
        self.qtapp.processEvents()
        view = self.win.view
        view.fit_height()
        self.assertEqual(view._last_fit_mode, "height")
        view.set_image(tall, keep_view=False)
        self.qtapp.processEvents()
        vw = max(16, view.viewport().width() - gui.ImageView.FIT_PADDING)
        self.assertEqual(view.fit_mode, "width")  # 6% 로 줄이지 않고 폭 맞춤
        self.assertAlmostEqual(view.current_zoom(), vw / 800.0, delta=0.02)
        self.assertEqual(view._last_fit_mode, "height")  # 사용자가 고른 모드는 그대로
        self.win.resize(1100, 800)  # 창 크기를 바꿔도 자동 폭 맞춤 유지
        self.qtapp.processEvents()
        self.assertEqual(view.fit_mode, "width")
        vw = max(16, view.viewport().width() - gui.ImageView.FIT_PADDING)
        self.assertAlmostEqual(view.current_zoom(), vw / 800.0, delta=0.02)
        view.set_image(normal, keep_view=False)  # 일반 페이지는 다시 세로 맞춤
        self.assertEqual(view.fit_mode, "height")
        view.set_image(tall, keep_view=True)
        view.fit_height()  # 직접 고르면 긴 이미지도 세로 맞춤 허용
        self.assertEqual(view.fit_mode, "height")

    def test_split_compare_theme_detail_editor_and_filters(self):
        # Empty state initially
        self.assertEqual(self.win.canvas_stack.currentIndex(), 0)
        p1 = self._make_img("c1.png", (200, 300))
        p2 = self._make_img("c2.png", (200, 300))
        self.win.add_paths([str(p1), str(p2)])
        self.assertEqual(self.win.canvas_stack.currentIndex(), 1)

        pg = self.win.pages[0]
        pg.regions = [
            core.Region(10, 10, 80, 60, "orig1", "번역1", "bubble"),
            core.Region(10, 80, 80, 130, "orig2", "번역2", "narration", warn="tiny_font"),
        ]
        pg.status = gui.Page.DONE
        pg.result = Image.new("RGB", (200, 300), "white")
        self.win._update_list_item(0)
        self.win._update_buttons()
        self.win.fill_table(select=0)

        # Split compare overlay active on translated page, hidden in edit mode
        self.win.btn_split.setChecked(True)
        self.win.refresh_view(keep_view=True)
        self.assertTrue(self.win.view.compare_mode)
        self.assertTrue(self.win.view.compare_item.isVisible())
        self.win.act_edit.setChecked(True)
        self.win.toggle_edit_mode()
        self.assertFalse(self.win.view.compare_item.isVisible())
        self.win.act_edit.setChecked(False)
        self.win.toggle_edit_mode()

        # Detail editor syncs to region + table and pushes undo
        self.win.table.selectRow(0)
        self.assertEqual(self.win.ed_detail_trans.toPlainText(), "번역1")
        self.win.ed_detail_trans.setPlainText("수정된 번역")
        self.assertEqual(pg.regions[0].translation, "수정된 번역")
        self.assertEqual(self.win.table.item(0, 3).text(), "수정된 번역")
        self.win.table.setFocus()
        self.win.undo()
        self.assertEqual(pg.regions[0].translation, "번역1")

        # Table search & warning filter
        self.win.btn_table_warn_only.setChecked(True)
        self.assertTrue(self.win.table.isRowHidden(0))
        self.assertFalse(self.win.table.isRowHidden(1))
        self.win.btn_table_warn_only.setChecked(False)
        self.win.ed_table_search.setText("orig1")
        self.assertFalse(self.win.table.isRowHidden(0))
        self.assertTrue(self.win.table.isRowHidden(1))

        # Page status filter
        self.win._set_page_filter("done")
        self.assertFalse(self.win.page_list.item(0).isHidden())
        self.assertTrue(self.win.page_list.item(1).isHidden())
        self.win._set_page_filter("all")
        self.assertFalse(self.win.page_list.item(1).isHidden())

        # Theme toggle persists
        self.win.set_theme("light")
        self.assertEqual(self.win._theme, "light")
        self.win.toggle_theme()
        self.assertEqual(self.win._theme, "dark")

        # Reset returns to empty state
        self.win._reset_pages()
        self.assertEqual(self.win.canvas_stack.currentIndex(), 0)


class TestCLI(unittest.TestCase):
    def test_missing_input_exits_nonzero(self):
        r = subprocess.run(
            [sys.executable, "cli.py", "translate", "nonexistent_dir_xyz"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertNotEqual(r.returncode, 0)

    def test_help_lists_direction_and_skip_existing(self):
        r = subprocess.run(
            [sys.executable, "cli.py", "translate", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(r.returncode, 0)
        self.assertIn("--direction", r.stdout)
        self.assertIn("--skip-existing", r.stdout)
        self.assertIn("--font-narration", r.stdout)
        self.assertIn("--font-sfx", r.stdout)
        self.assertIn("--device", r.stdout)
        self.assertIn("--thinking-level", r.stdout)
        self.assertIn("--service-tier", r.stdout)

        rr = subprocess.run(
            [sys.executable, "cli.py", "render", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(rr.returncode, 0)
        self.assertIn("--font-narration", rr.stdout)
        self.assertIn("--font-sfx", rr.stdout)
        self.assertIn("--device", rr.stdout)

    def test_glossary_special_chars_and_skip_existing_and_apikey_abort(self):
        import cli

        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "src"
            out_dir = Path(td) / "out"
            src_dir.mkdir()
            out_dir.mkdir()
            for name in ("p1.png", "p2.png", "p3.png"):
                Image.new("RGB", (20, 20), "white").save(src_dir / name)

            # Pre-create result for p1 to verify --skip-existing
            Image.new("RGB", (20, 20), "white").save(out_dir / "p1.png")
            core.save_regions(
                out_dir / "p1.json",
                "p1.png",
                (20, 20),
                [core.Region(0, 0, 10, 10, "hi", "안녕", "bubble")],
            )

            args = types.SimpleNamespace(
                input=str(src_dir),
                output=str(out_dir),
                api_key="bad",
                model="m",
                glossary="a: b\nc*d?",
                sfx=False,
                mode="auto",
                font=None,
                font_narration=None,
                font_sfx=None,
                detector="gemini",
                lama=False,
                device="auto",
                thinking_level="low",
                service_tier="standard",
                direction="ltr",
                workers=1,
                skip_existing=True,
                debug=False,
            )
            calls = []

            def fake_ti(img, *a, **kw):
                calls.append(kw.get("context", ""))
                raise RuntimeError("API 키 오류: invalid")

            with mock.patch.object(cli, "translate_image", side_effect=fake_ti):
                with self.assertRaises(SystemExit) as cm:
                    cli.cmd_translate(args)
            self.assertEqual(cm.exception.code, 1)
            # p1 was skipped (context loaded for p2), p2 triggered fast-abort so p3 wasn't called
            self.assertEqual(len(calls), 1)
            self.assertIn("hi → 안녕", calls[0])


class TestWebApp(unittest.TestCase):
    def test_pack_unique_stems_and_temp_dir_cap(self):
        web_app = _load_app_with_stub()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.png"
            Image.new("RGB", (20, 20), "white").save(p)
            pages = [
                {
                    "path": str(p),
                    "name": "a.png",
                    "regions": [{"x1": 0, "y1": 0, "x2": 10, "y2": 10, "original": "x", "translation": "y", "kind": "bubble"}],
                    "mask": np.zeros((20, 20), np.uint8),
                },
                {"path": str(p), "name": "A.jpg", "regions": [], "mask": None},
            ]
            outs = [Image.new("RGB", (20, 20), "white"), Image.new("RGB", (20, 20), "white")]
            for _ in range(5):
                z = web_app._pack(pages, outs)
            with zipfile.ZipFile(z) as zf:
                self.assertEqual(sorted(zf.namelist()), ["A_2.json", "A_2.png", "a.json", "a.png"])
            self.assertEqual(len(web_app._temp_dirs), 3)
            web_app._cleanup_temp_dirs()

    def test_run_propagates_context_names_rtl_and_rerender_forwards_mask_lama_kind(self):
        web_app = _load_app_with_stub()
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "1.png"
            p2 = Path(td) / "2.png"
            Image.new("RGB", (20, 20), "white").save(p1)
            Image.new("RGB", (20, 20), "white").save(p2)
            seen = []

            def fake_ti(img, api_key, model, gl, sfx, **kw):
                seen.append((gl, kw.get("context"), kw.get("rtl")))
                if len(seen) == 1:
                    kw["names_out"].append(("ゾロ", "조로"))
                    kw["mask_out"].append(np.zeros((20, 20), np.uint8))
                    return img, [core.Region(0, 0, 10, 10, "src1", "번역1", "bubble")]
                return img, []

            with mock.patch.object(web_app, "translate_image", side_effect=fake_ti):
                _, _, _, pages = web_app.run(
                    [str(p2), str(p1)], "dummy", "m", "", False, direction="ltr", progress=lambda *a, **kw: None
                )
            self.assertEqual(seen[0][2], False)
            self.assertIn("ゾロ = 조로", seen[1][0])
            self.assertIn("src1 → 번역1", seen[1][1])

            rcalls = []

            def fake_render(img, regions, text_mask=None, use_lama=False):
                rcalls.append((regions[0].kind if regions else None, text_mask is not None, use_lama))
                return img

            with mock.patch.object(web_app, "render", side_effect=fake_render):
                web_app.rerender([[1, 1, "sfx", "src1", "쾅"], ["bad", "row", "bubble", "", ""]], pages, lama=True)
            self.assertEqual(rcalls[0], ("sfx", True, True))
            web_app._cleanup_temp_dirs()


if __name__ == "__main__":
    unittest.main()
