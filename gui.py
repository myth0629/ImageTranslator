"""
만화 자동 번역기 - 데스크톱 GUI (PySide6)

실행:  python gui.py
"""
from __future__ import annotations

import base64
import ctypes
import json
import os
import re
import sys
import tempfile
import threading
import time
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Callable

from PIL import Image
from PySide6.QtCore import QEvent, QPointF, QRectF, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGraphicsItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core import (
    DEFAULT_MODEL,
    MODEL_CHOICES,
    MODES,
    SERVICE_TIERS,
    THINKING_LEVELS,
    WARN_TEXT,
    Region,
    build_context,
    detect_regions,
    format_usage,
    merge_glossary,
    merge_usage,
    natural_key,
    parse_glossary,
    render,
    save_regions,
    translate_crops,
    translate_image,
    translate_regions,
    unique_stem,
)
import models
import updater
from version import APP_TITLE, APP_VERSION, GITHUB_REPO

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
PROJECT_EXT = ".mtproj"
KINDS = {"bubble": "말풍선", "narration": "나레이션", "sfx": "효과음", "sign": "간판/기타"}
KIND_BY_LABEL = {v: k for k, v in KINDS.items()}


def pil_to_qimage(img: Image.Image) -> QImage:
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = img.tobytes("raw", "RGB")
    return QImage(buf, img.width, img.height, img.width * 3, QImage.Format.Format_RGB888).copy()


def pil_to_qpixmap(img: Image.Image) -> QPixmap:
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = img.tobytes("raw", "RGB")
    qimg = QImage(buf, img.width, img.height, img.width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)


_DPAPI_PREFIX = "dpapi:"


def _dpapi_call(data: bytes, protect: bool) -> bytes:
    import ctypes.wintypes as wt

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wt.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    buf = ctypes.create_string_buffer(data, len(data))
    in_blob = DATA_BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    out_blob = DATA_BLOB()

    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    if protect:
        fn.argtypes = [
            ctypes.POINTER(DATA_BLOB),
            wt.LPCWSTR,
            ctypes.POINTER(DATA_BLOB),
            ctypes.c_void_p,
            ctypes.c_void_p,
            wt.DWORD,
            ctypes.POINTER(DATA_BLOB),
        ]
        fn.restype = wt.BOOL
        ok = fn(ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob))
    else:
        fn.argtypes = [
            ctypes.POINTER(DATA_BLOB),
            ctypes.POINTER(wt.LPWSTR),
            ctypes.POINTER(DATA_BLOB),
            ctypes.c_void_p,
            ctypes.c_void_p,
            wt.DWORD,
            ctypes.POINTER(DATA_BLOB),
        ]
        fn.restype = wt.BOOL
        ok = fn(ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob))

    if not ok:
        raise OSError("Windows DPAPI 호출 실패")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(out_blob.pbData, ctypes.c_void_p))


def _protect_secret(text: str) -> str:
    if not text or sys.platform != "win32":
        return text
    try:
        enc = _dpapi_call(text.encode("utf-8"), protect=True)
        return _DPAPI_PREFIX + base64.b64encode(enc).decode("ascii")
    except Exception:
        return text


def _unprotect_secret(blob: str) -> str:
    if not blob:
        return ""
    if not blob.startswith(_DPAPI_PREFIX):
        return blob
    if sys.platform != "win32":
        return ""
    try:
        raw = base64.b64decode(blob[len(_DPAPI_PREFIX) :])
        return _dpapi_call(raw, protect=False).decode("utf-8")
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# 페이지 데이터
# ---------------------------------------------------------------------------


class Page:
    WAIT, RUNNING, DONE, FAILED = "대기", "번역 중…", "완료", "실패"
    SCANNED = "박스 확인"  # 1차 스캔으로 박스만 잡힌 상태 (번역 전)
    MAX_CACHED_PAGES = 12
    MAX_UNDO = 50
    _image_lru: OrderedDict[int, "Page"] = OrderedDict()
    _lru_lock = threading.Lock()

    def __init__(self, path: str):
        self.path = path
        self.name = Path(path).name
        with Image.open(path) as im:
            self.size = im.size
        self.thumb: Image.Image | None = None
        self._image: Image.Image | None = None
        self._pinned = False
        self.regions: list[Region] = []
        self.result: Image.Image | None = None  # None 이면 필요할 때 다시 그림
        self.status = Page.WAIT
        self.error = ""
        self._text_mask = None  # 로컬 감지 모델의 글자 픽셀 마스크
        self._mask_b64: str | None = None  # 저장 속도 개선용 base64 캐시
        self.cache: dict = {}  # 지우기 결과 캐시 (번역문만 바뀌면 재사용)
        self.undo_stack: list[list[dict]] = []
        self.redo_stack: list[list[dict]] = []

    @property
    def text_mask(self):
        return self._text_mask

    @text_mask.setter
    def text_mask(self, val):
        self._text_mask = val
        self._mask_b64 = None

    def encoded_mask(self) -> str | None:
        if self._text_mask is None:
            return None
        if self._mask_b64 is None:
            self._mask_b64 = models.encode_mask(self._text_mask)
        return self._mask_b64

    def release_memory(self) -> None:
        self._image = None
        self.result = None
        self.cache = {}

    @classmethod
    def clear_image_cache(cls) -> None:
        with cls._lru_lock:
            for p in cls._image_lru.values():
                p._image = None
            cls._image_lru.clear()

    @property
    def image(self) -> Image.Image:
        with Page._lru_lock:
            img = self._image
        if img is None:
            with Image.open(self.path) as im:
                loaded = im.convert("RGB")
            with Page._lru_lock:
                if self._image is None:
                    self._image = loaded
                    self.size = loaded.size
                img = self._image
        with Page._lru_lock:
            key = id(self)
            Page._image_lru[key] = self
            Page._image_lru.move_to_end(key)
            if len(Page._image_lru) > Page.MAX_CACHED_PAGES:
                for k, cand in list(Page._image_lru.items()):
                    if len(Page._image_lru) <= Page.MAX_CACHED_PAGES:
                        break
                    if cand is self or cand.status == Page.RUNNING or cand._pinned:
                        continue
                    Page._image_lru.pop(k, None)
                    cand.release_memory()
        return img

    @property
    def has_output(self) -> bool:
        return self.status == Page.DONE or (bool(self.regions) and self.status != Page.SCANNED)


# ---------------------------------------------------------------------------
# 편집 가능한 박스
# ---------------------------------------------------------------------------


class BoxItem(QGraphicsRectItem):
    """드래그로 이동, 가장자리/모서리 드래그로 크기 조절"""

    HANDLE_PX = 7

    def __init__(self, view: "ImageView", index: int, rect: QRectF, empty: bool):
        super().__init__(rect)
        self.view, self.index = view, index
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self.setZValue(5)
        self._color = QColor(255, 150, 0) if empty else QColor(30, 140, 255)
        self._apply_style(False)
        label = QGraphicsSimpleTextItem(str(index + 1), self)
        f = QFont()
        f.setBold(True)
        f.setPointSize(11)
        label.setFont(f)
        label.setBrush(QBrush(QColor(255, 255, 255)))
        label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        label.setPos(rect.topLeft())
        bg = QGraphicsRectItem(label.boundingRect().adjusted(-3, -1, 3, 1), label)
        bg.setBrush(QBrush(self._color))
        bg.setPen(QPen(Qt.PenStyle.NoPen))
        bg.setFlag(QGraphicsItem.GraphicsItemFlag.ItemStacksBehindParent, True)
        self._label = label
        self._press_rect: QRectF | None = None
        self._resize_edges: tuple[bool, bool, bool, bool] | None = None

    def _apply_style(self, selected: bool):
        pen = QPen(QColor(255, 50, 50) if selected else self._color, 3 if selected else 2)
        pen.setCosmetic(True)
        self.setPen(pen)
        c = QColor(self._color)
        c.setAlpha(40)
        self.setBrush(QBrush(c))

    def _scale(self) -> float:
        return self.view.transform().m11() or 1.0

    def _edges(self, pos: QPointF):
        r = self.rect()
        t = self.HANDLE_PX / self._scale()
        left, right = abs(pos.x() - r.left()) < t, abs(pos.x() - r.right()) < t
        top, bottom = abs(pos.y() - r.top()) < t, abs(pos.y() - r.bottom()) < t
        return (left, top, right, bottom) if any((left, top, right, bottom)) else None

    def hoverMoveEvent(self, e):
        ed = self._edges(e.pos())
        if not ed:
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            l, t, r, b = ed
            if (l and t) or (r and b):
                self.setCursor(Qt.CursorShape.SizeFDiagCursor)
            elif (r and t) or (l and b):
                self.setCursor(Qt.CursorShape.SizeBDiagCursor)
            elif l or r:
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            else:
                self.setCursor(Qt.CursorShape.SizeVerCursor)
        super().hoverMoveEvent(e)

    def mousePressEvent(self, e):
        self._press_rect = self.mapRectToScene(self.rect())
        self._resize_edges = self._edges(e.pos()) if e.button() == Qt.MouseButton.LeftButton else None
        if self._resize_edges:
            self.scene().clearSelection()
            self.setSelected(True)
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._resize_edges:
            l, t, r, b = self._resize_edges
            rect = QRectF(self.rect())
            p = e.pos()
            if l:
                rect.setLeft(min(p.x(), rect.right() - 6))
            if r:
                rect.setRight(max(p.x(), rect.left() + 6))
            if t:
                rect.setTop(min(p.y(), rect.bottom() - 6))
            if b:
                rect.setBottom(max(p.y(), rect.top() + 6))
            self.setRect(rect)
            self._label.setPos(rect.topLeft())
            e.accept()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        self._resize_edges = None
        self._label.setPos(self.rect().topLeft())
        new_rect = self.mapRectToScene(self.rect())
        if self._press_rect is None or new_rect != self._press_rect:
            self.view.box_changed.emit(self.index, new_rect)
        self._press_rect = None

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self._apply_style(bool(value))
            if value:
                self.view.box_selected.emit(self.index)
        return super().itemChange(change, value)


# ---------------------------------------------------------------------------
# 이미지 뷰어
# ---------------------------------------------------------------------------


class ImageView(QGraphicsView):
    box_changed = Signal(int, QRectF)
    box_selected = Signal(int)
    box_drawn = Signal(QRectF)
    zoom_changed = Signal(float)

    def __init__(self):
        super().__init__()
        self.drop_hover = False
        self.setScene(QGraphicsScene(self))
        self.pix_item = QGraphicsPixmapItem()
        self.pix_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene().addItem(self.pix_item)
        self.hl = QGraphicsRectItem()
        pen = QPen(QColor(255, 60, 60), 4)
        pen.setCosmetic(True)
        self.hl.setPen(pen)
        self.hl.setZValue(10)
        self.hl.hide()
        self.scene().addItem(self.hl)
        self.boxes: list[BoxItem] = []
        self.edit_mode = False
        self._draw_start: QPointF | None = None
        self._rubber: QGraphicsRectItem | None = None
        self._pan_start = None
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor(45, 45, 48))
        self._has_image = False

    # --- 이미지 ---
    def set_qimage(self, qimg: QImage | None, keep_view: bool = False):
        if qimg is None or qimg.isNull():
            self.pix_item.setPixmap(QPixmap())
            self.hl.hide()
            self.clear_boxes()
            self._has_image = False
            return
        self.pix_item.setPixmap(QPixmap.fromImage(qimg))
        self.scene().setSceneRect(0, 0, qimg.width(), qimg.height())
        if not keep_view or not self._has_image:
            self.fit_width()
        self._has_image = True

    def set_image(self, img: Image.Image | None, keep_view: bool = False):
        if img is None:
            self.set_qimage(None, keep_view=keep_view)
            return
        self.pix_item.setPixmap(pil_to_qpixmap(img))
        self.scene().setSceneRect(0, 0, img.width, img.height)
        if not keep_view or not self._has_image:
            self.fit_width()
        self._has_image = True

    def fit_width(self):
        r = self.scene().sceneRect()
        if r.width() <= 0:
            return
        self.resetTransform()
        s = (self.viewport().width() - 4) / r.width()
        self.scale(s, s)
        self.centerOn(r.width() / 2, 0)
        self.zoom_changed.emit(self.transform().m11())

    def actual_size(self):
        if not self._has_image:
            return
        self.resetTransform()
        self.zoom_changed.emit(1.0)

    def set_drop_hover(self, on: bool):
        if self.drop_hover != on:
            self.drop_hover = on
            self.viewport().update()

    def drawForeground(self, painter: QPainter, rect: QRectF):
        super().drawForeground(painter, rect)
        if self._has_image and not self.drop_hover:
            return
        painter.save()
        painter.resetTransform()
        vp = QRectF(self.viewport().rect()).adjusted(24, 24, -24, -24)
        if self.drop_hover:
            painter.fillRect(vp, QColor(60, 140, 255, 40))
        pen = QPen(QColor(120, 170, 255) if self.drop_hover else QColor(110, 110, 118), 2, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(vp, 14, 14)
        if not self._has_image or self.drop_hover:
            f = QFont(self.font())
            f.setPointSize(f.pointSize() + 6)
            f.setBold(True)
            painter.setFont(f)
            painter.setPen(QColor(225, 225, 230))
            title = "여기에 놓으면 추가됩니다" if self.drop_hover else "이미지나 폴더를 여기에 끌어다 놓으세요"
            painter.drawText(vp.adjusted(0, -40, 0, -40), Qt.AlignmentFlag.AlignCenter, title)
            if not self.drop_hover:
                f.setPointSize(f.pointSize() - 6)
                f.setBold(False)
                painter.setFont(f)
                painter.setPen(QColor(160, 160, 168))
                painter.drawText(
                    vp.adjusted(0, 30, 0, 30),
                    Qt.AlignmentFlag.AlignCenter,
                    "Ctrl+I 이미지 추가 · Ctrl+O 프로젝트 열기\nPNG · JPG · WEBP · BMP, 프로젝트(.mtproj)",
                )
        painter.restore()

    def highlight(self, r: Region | None):
        if r is None or self.edit_mode:
            self.hl.hide()
            return
        self.hl.setRect(r.x1, r.y1, r.w, r.h)
        self.hl.show()
        self.ensureVisible(self.hl, 40, 40)

    # --- 편집 박스 ---
    def set_edit_mode(self, on: bool):
        self.edit_mode = on
        self.setDragMode(QGraphicsView.DragMode.NoDrag if on else QGraphicsView.DragMode.ScrollHandDrag)
        self.hl.hide()

    def clear_boxes(self):
        for b in self.boxes:
            self.scene().removeItem(b)
        self.boxes = []

    def show_boxes(self, regions: list[Region], selected: int = -1):
        self.clear_boxes()
        for i, r in enumerate(regions):
            b = BoxItem(self, i, QRectF(r.x1, r.y1, r.w, r.h), empty=not r.translation.strip())
            self.scene().addItem(b)
            self.boxes.append(b)
        self.select_box(selected)

    def select_box(self, idx: int):
        self.scene().blockSignals(True)
        for i, b in enumerate(self.boxes):
            b._apply_style(i == idx)
            b.setSelected(i == idx)
        self.scene().blockSignals(False)
        if 0 <= idx < len(self.boxes):
            self.ensureVisible(self.boxes[idx], 40, 40)

    # --- 마우스: 편집 모드에서 빈 곳 드래그 = 새 박스, 가운데 버튼 = 화면 이동 ---
    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.MiddleButton:
            self._pan_start = e.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self.edit_mode and e.button() == Qt.MouseButton.LeftButton:
            item = self.itemAt(e.position().toPoint())
            on_box = item is not None and (isinstance(item, BoxItem) or isinstance(item.parentItem(), BoxItem)
                                           or (item.parentItem() and isinstance(item.parentItem().parentItem(), BoxItem)))
            if not on_box:
                self.scene().clearSelection()
                self._draw_start = self.mapToScene(e.position().toPoint())
                self._rubber = QGraphicsRectItem()
                pen = QPen(QColor(0, 200, 120), 2, Qt.PenStyle.DashLine)
                pen.setCosmetic(True)
                self._rubber.setPen(pen)
                self._rubber.setZValue(20)
                self.scene().addItem(self._rubber)
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._pan_start is not None:
            d = e.position() - self._pan_start
            self._pan_start = e.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(d.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(d.y()))
            return
        if self._rubber is not None:
            p = self.mapToScene(e.position().toPoint())
            self._rubber.setRect(QRectF(self._draw_start, p).normalized())
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._pan_start is not None and e.button() == Qt.MouseButton.MiddleButton:
            self._pan_start = None
            self.unsetCursor()
            return
        if self._rubber is not None:
            rect = self._rubber.rect().intersected(self.scene().sceneRect())
            self.scene().removeItem(self._rubber)
            self._rubber = None
            if rect.width() >= 8 and rect.height() >= 8:
                self.box_drawn.emit(rect)
            return
        super().mouseReleaseEvent(e)

    def wheelEvent(self, e):
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
            z = self.transform().m11() * f
            if 0.05 <= z <= 8:
                self.scale(f, f)
                self.zoom_changed.emit(self.transform().m11())
        else:
            super().wheelEvent(e)


# ---------------------------------------------------------------------------
# 표 편집기
# ---------------------------------------------------------------------------


class MultilineDelegate(QStyledItemDelegate):
    """번역문: Enter = 확정, Shift+Enter = 줄바꿈"""

    def createEditor(self, parent, option, index):
        ed = QPlainTextEdit(parent)
        ed.installEventFilter(self)
        return ed

    def setEditorData(self, editor, index):
        editor.setPlainText(index.data(Qt.ItemDataRole.EditRole) or "")
        editor.selectAll()

    def setModelData(self, editor, model, index):
        model.setData(index, editor.toPlainText(), Qt.ItemDataRole.EditRole)

    def updateEditorGeometry(self, editor, option, index):
        r = option.rect
        r.setHeight(max(r.height(), 70))
        editor.setGeometry(r)

    def eventFilter(self, editor, event):
        if event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self.commitData.emit(editor)
                self.closeEditor.emit(editor)
                return True
        return super().eventFilter(editor, event)


class KindDelegate(QStyledItemDelegate):
    def createEditor(self, parent, option, index):
        cb = QComboBox(parent)
        cb.addItems(list(KINDS.values()))
        cb.activated.connect(lambda *_: (self.commitData.emit(cb), self.closeEditor.emit(cb)))
        return cb

    def setEditorData(self, editor, index):
        editor.setCurrentText(index.data() or "말풍선")
        editor.showPopup()

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentText())


# ---------------------------------------------------------------------------
# 백그라운드 작업
# ---------------------------------------------------------------------------


class TranslateWorker(QThread):
    """페이지 번역. opts["workers"]개 페이지를 동시에 처리 (페이지 순서대로 시작)"""

    page_started = Signal(int)
    page_done = Signal(int, object, object, object)  # index, result image, regions, extra(names, mask, cache)
    page_failed = Signal(int, str)
    log = Signal(str)

    def __init__(self, pages: list[Page], indices: list[int], opts: dict):
        super().__init__()
        self.pages, self.indices, self.opts = pages, indices, opts
        self.auto = dict(opts["auto_glossary"])
        self.fresh: dict[int, list[Region]] = {}  # 이번 작업에서 번역한 결과 (문맥용)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def _context_for(self, idx: int) -> str:
        """앞 페이지 대사. 동시 번역 중 바로 앞 페이지가 아직이면, 이미 끝난 가장 가까운 앞 페이지 사용"""
        if not self.opts["use_context"]:
            return ""
        with self._lock:
            for prev in range(idx - 1, max(-1, idx - 1 - max(2, self.opts.get("workers", 1) + 1)), -1):
                regs = self.fresh.get(prev)
                if regs is None and prev not in self.indices and self.pages[prev].status == Page.DONE:
                    regs = self.pages[prev].regions
                if regs:
                    return build_context(regs)
        return ""

    def _one(self, idx: int):
        if self._stop_event.is_set():
            return
        page = self.pages[idx]
        self.page_started.emit(idx)
        names: list = []
        masks: list = []
        cache: dict = {}
        usage: dict = {}
        try:
            task = self.opts.get("task", "translate")
            if task == "scan":
                regions, mask = detect_regions(
                    page.image,
                    rtl=self.opts.get("rtl", True),
                    log=lambda m, n=page.name: self.log.emit(f"{n}: {m.strip()}"),
                    stop_event=self._stop_event,
                )
                self.page_done.emit(idx, None, regions, {"mask": mask, "scanned": True})
                return
            with self._lock:
                glossary = merge_glossary(self.opts["glossary"], self.auto if self.opts["collect_names"] else {})
            if task == "boxes":
                src = [Region.from_dict(r.to_dict()) for r in page.regions]
                regions, skipped = translate_regions(
                    page.image,
                    src,
                    self.opts["api_key"],
                    self.opts["model"],
                    glossary,
                    self.opts["sfx"],
                    log=lambda m, n=page.name: self.log.emit(f"{n}: {m.strip()}"),
                    mode=self.opts["mode"],
                    context=self._context_for(idx),
                    names_out=names,
                    stop_event=self._stop_event,
                    rtl=self.opts.get("rtl", True),
                    thinking_level=self.opts.get("thinking_level"),
                    service_tier=self.opts.get("service_tier"),
                    usage_out=usage,
                )
                mask = page.text_mask
                out = render(
                    page.image,
                    regions,
                    self.opts["font"] or None,
                    mask,
                    self.opts["use_lama"],
                    cache,
                    font_map=self.opts.get("font_map"),
                )
                with self._lock:
                    self.fresh[idx] = regions
                    for k, v in names:
                        self.auto.setdefault(k, v)
                self.page_done.emit(idx, out, regions, {"names": names, "mask": mask, "cache": cache, "skipped": skipped, "usage": usage})
                return
            out, regions = translate_image(
                page.image,
                self.opts["api_key"],
                self.opts["model"],
                glossary,
                self.opts["sfx"],
                self.opts["font"] or None,
                log=lambda m, n=page.name: self.log.emit(f"{n}: {m.strip()}"),
                mode=self.opts["mode"],
                context=self._context_for(idx),
                names_out=names,
                detector=self.opts["detector"],
                use_lama=self.opts["use_lama"],
                mask_out=masks,
                render_cache=cache,
                stop_event=self._stop_event,
                rtl=self.opts.get("rtl", True),
                font_map=self.opts.get("font_map"),
                thinking_level=self.opts.get("thinking_level"),
                service_tier=self.opts.get("service_tier"),
                usage_out=usage,
            )
            with self._lock:
                self.fresh[idx] = regions
                for k, v in names:
                    self.auto.setdefault(k, v)
            self.page_done.emit(
                idx,
                out,
                regions,
                {"names": names, "mask": masks[0] if masks else None, "cache": cache, "usage": usage},
            )
        except InterruptedError:
            return
        except Exception as e:
            traceback.print_exc()
            self.page_failed.emit(idx, str(e))

    def run(self):
        from concurrent.futures import ThreadPoolExecutor

        n = max(1, int(self.opts.get("workers", 1)))
        if n == 1:
            for idx in self.indices:
                if self._stop_event.is_set():
                    break
                self._one(idx)
            return
        with ThreadPoolExecutor(max_workers=n) as ex:
            futures = [ex.submit(self._one, idx) for idx in self.indices]
            for f in futures:
                f.result()


class FuncWorker(QThread):
    """임의 함수를 백그라운드에서 실행"""

    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn())
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(str(e))


class DownloadWorker(QThread):
    progress = Signal(int, int)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, keys: list[str]):
        super().__init__()
        self.keys = keys
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):
        try:
            for k in self.keys:
                models.ensure(
                    k,
                    lambda got, total: self.progress.emit(got // (1 << 20), max(1, total // (1 << 20))),
                    stop_event=self._stop_event,
                )
            self.done.emit(", ".join(models.MODELS[k]["label"] for k in self.keys))
        except InterruptedError:
            return
        except Exception as e:
            self.failed.emit(str(e))


class UpdateCheckWorker(QThread):
    found = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            self.found.emit(updater.check_for_update())
        except Exception as e:
            self.failed.emit(str(e))


class UpdateDownloadWorker(QThread):
    progress = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, info: updater.UpdateInfo):
        super().__init__()
        self.info = info
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):
        try:
            path = updater.download_update(
                self.info,
                progress=lambda got, total: self.progress.emit(got, total),
                stop_event=self._stop_event,
            )
            self.done.emit(path)
        except InterruptedError:
            return
        except Exception as e:
            self.failed.emit(str(e))


class ThumbWorker(QThread):
    """목록 썸네일을 백그라운드에서 생성해 메인 스레드 멈춤을 방지한다."""

    thumb_ready = Signal(object, object)  # Page, QImage

    def __init__(self, queue: list[Page], lock: threading.Lock):
        super().__init__()
        self._queue = queue
        self._lock = lock
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):
        while not self._stop_event.is_set():
            with self._lock:
                if not self._queue:
                    break
                page = self._queue.pop(0)
            if page.thumb is not None:
                continue
            try:
                with Image.open(page.path) as im:
                    thumb = im.convert("RGB")
                thumb.thumbnail((112, 152))
                page.thumb = thumb
                if not self._stop_event.is_set():
                    self.thumb_ready.emit(page, pil_to_qimage(thumb))
            except Exception:
                continue


class RenderWorker(QThread):
    """원본 이미지 로딩 및 식자(LaMa 포함) 렌더링을 백그라운드에서 수행한다."""

    done = Signal(int, object, str, object, object, object, object, bool)
    failed = Signal(int, object, str)

    def __init__(
        self,
        gen: int,
        page: Page,
        do_render: bool,
        keep_view: bool,
        font_path: str | None,
        use_lama: bool,
        font_map: dict[str, str] | None,
    ):
        super().__init__()
        self.gen = gen
        self.page = page
        self.do_render = do_render
        self.keep_view = keep_view
        self.font_path = font_path
        self.use_lama = use_lama
        self.font_map = font_map
        # 메인 스레드에서 편집 중일 수 있으므로 Region/cache 스냅샷을 떠서 작업한다.
        self.snap_regions = [Region.from_dict(r.to_dict()) for r in page.regions]
        self.snap_mask = page.text_mask
        cache_copy = dict(page.cache)
        if "lobes" in cache_copy and isinstance(cache_copy["lobes"], dict):
            cache_copy["lobes"] = dict(cache_copy["lobes"])
        self.snap_cache = cache_copy

    def run(self):
        try:
            src = self.page.image
            if self.do_render and self.snap_regions:
                out = render(
                    src,
                    self.snap_regions,
                    self.font_path,
                    self.snap_mask,
                    self.use_lama,
                    self.snap_cache,
                    font_map=self.font_map,
                )
                meta = [(r.glyph_size, r.warn, r.text_color) for r in self.snap_regions]
                qimg = pil_to_qimage(out)
                self.done.emit(self.gen, self.page, "render", out, qimg, meta, self.snap_cache, self.keep_view)
            else:
                qimg = pil_to_qimage(src)
                self.done.emit(self.gen, self.page, "load", src, qimg, None, None, self.keep_view)
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(self.gen, self.page, str(e))


class ExportWorker(QThread):
    """내보내기(미렌더링 페이지 식자/LaMa + PNG/JSON 저장)를 백그라운드에서 수행한다."""

    progress = Signal(int, int)
    done = Signal(int, str)
    failed = Signal(str)

    def __init__(
        self,
        pages: list[Page],
        out_dir: Path,
        font_path: str | None,
        use_lama: bool,
        font_map: dict[str, str] | None,
        active_page: Page | None,
    ):
        super().__init__()
        self.pages = pages
        self.out_dir = out_dir
        self.font_path = font_path
        self.use_lama = use_lama
        self.font_map = font_map
        self.active_page = active_page
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):
        try:
            used_stems: set[str] = set()
            total = len(self.pages)
            saved = 0
            for i, p in enumerate(self.pages, 1):
                if self._stop_event.is_set():
                    break
                self.progress.emit(i, total)
                img = p.result
                if img is None and p.has_output:
                    img = render(
                        p.image,
                        p.regions,
                        self.font_path,
                        p.text_mask,
                        self.use_lama,
                        p.cache,
                        font_map=self.font_map,
                    )
                    p.result = img
                if img is None:
                    continue
                stem = unique_stem(p.name, used_stems)
                img.save(self.out_dir / f"{stem}.png")
                save_regions(self.out_dir / f"{stem}.json", p.name, p.size, p.regions)
                saved += 1
                if total > Page.MAX_CACHED_PAGES and p is not self.active_page:
                    p.release_memory()
            self.done.emit(saved, str(self.out_dir))
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(str(e))


# ---------------------------------------------------------------------------
# 메인 창
# ---------------------------------------------------------------------------


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1560, 940)
        self.setAcceptDrops(True)
        self.settings = QSettings("MangaKo", "MangaTranslator")
        self.pages: list[Page] = []
        self.current = -1
        self.worker: TranslateWorker | None = None
        self.box_worker: FuncWorker | None = None
        self.dl_worker: DownloadWorker | None = None
        self.upd_check_worker: UpdateCheckWorker | None = None
        self.upd_dl_worker: UpdateDownloadWorker | None = None
        self.render_worker: RenderWorker | None = None
        self.export_worker: ExportWorker | None = None
        self.thumb_worker: ThumbWorker | None = None
        self._render_gen = 0
        self._render_pending: tuple[Page, bool, bool] | None = None
        self._thumb_queue: list[Page] = []
        self._thumb_lock = threading.Lock()
        self.project_path: str | None = None
        self.dirty = False
        self._filling_table = False

        self._build_actions()
        self._build_body()
        self._build_statusbar()
        self._load_settings()
        self._update_title()
        self._update_buttons()

        self.rerender_timer = QTimer(self, singleShot=True, interval=250)
        self.rerender_timer.timeout.connect(self.rerender_current)

        self._upd_timer = QTimer(self, singleShot=True, interval=2500)
        self._upd_timer.timeout.connect(lambda: self.check_updates(manual=False))
        if self.act_auto_update.isChecked():
            self._upd_timer.start()

    # ===== UI 구성 ==========================================================
    def _act(self, text, slot, shortcut=None, checkable=False):
        a = QAction(text, self)
        a.triggered.connect(slot)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
            a.setToolTip(f"{text.rstrip('…')} ({QKeySequence(shortcut).toString(QKeySequence.SequenceFormat.NativeText)})")
        a.setCheckable(checkable)
        self.addAction(a)
        return a

    def _build_actions(self):
        m = self.menuBar().addMenu("파일")
        m.addAction(self._act("새 프로젝트", self.new_project, "Ctrl+N"))
        m.addAction(self._act("프로젝트 열기…", self.open_project, "Ctrl+O"))
        m.addAction(self._act("프로젝트 저장", self.save_project, "Ctrl+S"))
        m.addAction(self._act("다른 이름으로 저장…", lambda: self.save_project(save_as=True), "Ctrl+Shift+S"))
        m.addSeparator()
        self.act_add = self._act("이미지 추가", self.add_files, "Ctrl+I")
        self.act_folder = self._act("폴더 추가", self.add_folder)
        m.addAction(self.act_add)
        m.addAction(self.act_folder)
        m.addSeparator()
        self.act_export = self._act("결과 이미지 내보내기…", self.export_results, "Ctrl+E")
        m.addAction(self.act_export)

        edit_menu = self.menuBar().addMenu("편집")
        self.act_undo = self._act("실행 취소", self.undo)
        self.act_undo.setToolTip("실행 취소 (Ctrl+Z)")
        self.act_redo = self._act("다시 실행", self.redo)
        self.act_redo.setToolTip("다시 실행 (Ctrl+Y)")
        edit_menu.addAction(self.act_undo)
        edit_menu.addAction(self.act_redo)

        tools = self.menuBar().addMenu("도구")
        for key in models.MODELS:
            tools.addAction(self._act(
                f"{models.MODELS[key]['label']} 다운로드 ({models.MODELS[key]['size_mb']}MB)",
                lambda _=False, k=key: self.download_models([k], force=True),
            ))
        tools.addAction(self._act("모델 폴더 열기", lambda: __import__("webbrowser").open(models.model_dir().as_uri())))

        help_menu = self.menuBar().addMenu("도움말")
        self.act_update = self._act("업데이트 확인…", lambda: self.check_updates(manual=True))
        self.act_auto_update = self._act("시작 시 자동으로 업데이트 확인", lambda *_: self._save_settings(), checkable=True)
        self.act_auto_update.setChecked(True)
        help_menu.addAction(self.act_update)
        help_menu.addAction(self.act_auto_update)
        help_menu.addSeparator()
        help_menu.addAction(self._act(f"정보 (v{APP_VERSION})", self.show_about))

        tb = QToolBar("도구")
        tb.setObjectName("mainToolbar")
        tb.setMovable(False)
        tb.setIconSize(QSize(18, 18))
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(tb)
        self.toolbar = tb
        tb.addAction(self.act_add)
        tb.addAction(self.act_folder)
        self.act_clear = self._act("목록 비우기", self.clear_pages)
        tb.addAction(self.act_clear)
        tb.addSeparator()
        self.act_scan = self._act("박스 찾기", lambda: self.start_scan(all_pages=True), "Ctrl+D")
        self.act_scan.setToolTip(
            "1단계 · 박스 찾기 (Ctrl+D)\nPC의 감지 모델로 대사 위치만 찾습니다 (API 사용 안 함).\n"
            "박스가 없는 페이지 전체 대상 · ▾ 메뉴에서 현재 페이지만"
        )
        self.act_scan_one = self._act("현재 페이지만 박스 찾기", lambda: self.start_scan(all_pages=False))
        self.act_box_tr = self._act("박스 기준 번역", lambda: self.start_box_translate(all_pages=True), "Ctrl+Shift+F5")
        self.act_box_tr.setToolTip(
            "2단계 · 박스 기준 번역 (Ctrl+Shift+F5)\n박스 위치는 그대로 두고 Gemini로 번역만 받습니다.\n"
            "'박스 확인' 상태 페이지 전체 대상 · ▾ 메뉴에서 현재 페이지만"
        )
        self.act_box_tr_one = self._act("현재 페이지만 박스 기준 번역", lambda: self.start_box_translate(all_pages=False))
        tb.addAction(self.act_scan)
        tb.addAction(self.act_box_tr)
        for act, sub in ((self.act_scan, self.act_scan_one), (self.act_box_tr, self.act_box_tr_one)):
            w = tb.widgetForAction(act)
            if isinstance(w, QToolButton):
                menu = QMenu(w)
                menu.addAction(sub)
                w.setMenu(menu)
                w.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        tb.addSeparator()
        self.act_all = self._act("전체 번역", lambda: self.start_translate(all_pages=True), "F5")
        self.act_one = self._act("현재 페이지 번역", lambda: self.start_translate(all_pages=False), "Ctrl+T")
        self.act_stop = self._act("중지", self.stop_translate)
        for a in (self.act_all, self.act_one, self.act_stop):
            tb.addAction(a)
        tb.addSeparator()
        self.act_edit = self._act("박스 편집", self.toggle_edit_mode, checkable=True)
        self.act_edit.setToolTip(
            "박스 편집 모드 (B)\n· 빈 곳 드래그: 새 박스\n· 박스 드래그: 이동\n· 가장자리 드래그: 크기 조절\n· Delete: 삭제"
        )
        self.act_boxes = self._act("빈 박스 번역", self.translate_empty_boxes, "Ctrl+Shift+T")
        self.act_boxes.setToolTip("번역문이 비어 있는 박스(직접 그린 박스)만 Gemini로 번역")
        tb.addAction(self.act_edit)
        tb.addAction(self.act_boxes)
        tb.addSeparator()
        tb.addAction(self.act_export)

        sp = QStyle.StandardPixmap
        icons = {
            self.act_add: sp.SP_FileIcon,
            self.act_folder: sp.SP_DirOpenIcon,
            self.act_clear: sp.SP_DialogResetButton,
            self.act_all: sp.SP_MediaPlay,
            self.act_one: sp.SP_ArrowForward,
            self.act_stop: sp.SP_MediaStop,
            self.act_edit: sp.SP_FileDialogDetailedView,
            self.act_boxes: sp.SP_BrowserReload,
            self.act_export: sp.SP_DialogSaveButton,
            self.act_scan: sp.SP_FileDialogContentsView,
            self.act_box_tr: sp.SP_DialogApplyButton,
        }
        for a, ic in icons.items():
            a.setIcon(self.style().standardIcon(ic))
        btn = tb.widgetForAction(self.act_all)
        if isinstance(btn, QToolButton):
            btn.setObjectName("primaryAction")

    def _build_body(self):
        split = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.page_list = QListWidget()
        self.page_list.setIconSize(QSize(56, 76))
        self.page_list.setMinimumWidth(200)
        self.page_list.currentRowChanged.connect(self.select_page)
        self.page_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.page_list.customContextMenuRequested.connect(self._on_page_list_menu)
        ll.addWidget(self.page_list)
        page_btns = QHBoxLayout()
        self.btn_page_up = QPushButton("↑")
        self.btn_page_up.setToolTip("선택한 페이지를 위로 이동")
        self.btn_page_up.setFixedWidth(36)
        self.btn_page_up.clicked.connect(lambda: self.move_page(self.current, -1))
        self.btn_page_down = QPushButton("↓")
        self.btn_page_down.setToolTip("선택한 페이지를 아래로 이동")
        self.btn_page_down.setFixedWidth(36)
        self.btn_page_down.clicked.connect(lambda: self.move_page(self.current, 1))
        self.btn_page_del = QPushButton("제거")
        self.btn_page_del.setToolTip("선택한 페이지를 목록에서 제거")
        self.btn_page_del.clicked.connect(lambda: self.remove_page(self.current))
        page_btns.addWidget(self.btn_page_up)
        page_btns.addWidget(self.btn_page_down)
        page_btns.addStretch()
        page_btns.addWidget(self.btn_page_del)
        ll.addLayout(page_btns)
        split.addWidget(left)

        center = QWidget()
        cl = QVBoxLayout(center)
        cl.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.setContentsMargins(4, 4, 4, 2)
        self.btn_prev = QPushButton("◀")
        self.btn_prev.setToolTip("이전 페이지 (PgUp)")
        self.btn_prev.setFixedWidth(32)
        self.btn_prev.clicked.connect(lambda: self.goto_page(-1))
        self.lbl_page = QLabel("- / -")
        self.lbl_page.setMinimumWidth(56)
        self.lbl_page.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.btn_next = QPushButton("▶")
        self.btn_next.setToolTip("다음 페이지 (PgDn)")
        self.btn_next.setFixedWidth(32)
        self.btn_next.clicked.connect(lambda: self.goto_page(1))
        bar.addWidget(self.btn_prev)
        bar.addWidget(self.lbl_page)
        bar.addWidget(self.btn_next)
        bar.addSpacing(12)
        self.btn_orig = QPushButton("원본")
        self.btn_res = QPushButton("결과")
        self.btn_orig.setToolTip("원본 보기 (Space로 전환)")
        self.btn_res.setToolTip("번역 결과 보기 (Space로 전환)")
        for b in (self.btn_orig, self.btn_res):
            b.setCheckable(True)
            b.setMinimumWidth(64)
        self.btn_res.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.btn_orig)
        grp.addButton(self.btn_res)
        grp.buttonClicked.connect(lambda *_: self.refresh_view(keep_view=True))
        btn_fit = QPushButton("폭 맞춤")
        btn_fit.setToolTip("이미지를 창 폭에 맞춤")
        btn_fit.clicked.connect(lambda: self.view.fit_width())
        btn_100 = QPushButton("100%")
        btn_100.setToolTip("실제 크기")
        btn_100.clicked.connect(lambda: self.view.actual_size())
        self.lbl_zoom = QLabel("")
        self.lbl_zoom.setObjectName("mutedLabel")
        self.lbl_zoom.setMinimumWidth(44)
        bar.addWidget(self.btn_orig)
        bar.addWidget(self.btn_res)
        bar.addSpacing(12)
        bar.addWidget(btn_fit)
        bar.addWidget(btn_100)
        bar.addWidget(self.lbl_zoom)
        bar.addStretch()
        self.hint = QLabel()
        self.hint.setObjectName("mutedLabel")
        bar.addWidget(self.hint)
        cl.addLayout(bar)
        self.view = ImageView()
        self.view.setAcceptDrops(False)
        self.view.zoom_changed.connect(lambda z: self.lbl_zoom.setText(f"{z * 100:.0f}%"))
        self.view.box_changed.connect(self.on_box_changed)
        self.view.box_selected.connect(self.on_box_selected)
        self.view.box_drawn.connect(self.on_box_drawn)
        cl.addWidget(self.view)
        split.addWidget(center)

        self.right_tabs = QTabWidget()
        self.right_tabs.setDocumentMode(True)
        settings_box = QWidget()
        form = QFormLayout(settings_box)
        form.setContentsMargins(12, 12, 12, 12)
        form.setVerticalSpacing(8)
        adv_box = QWidget()
        adv = QFormLayout(adv_box)
        adv.setContentsMargins(12, 12, 12, 12)
        adv.setVerticalSpacing(8)
        gl_box = QWidget()
        gl = QVBoxLayout(gl_box)
        gl.setContentsMargins(12, 12, 12, 12)
        key_row = QHBoxLayout()
        self.ed_key = QLineEdit()
        self.ed_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_key.setPlaceholderText("비우면 GEMINI_API_KEY 환경변수")
        btn_eye = QPushButton("보기")
        btn_eye.setCheckable(True)
        btn_eye.setFixedWidth(48)
        btn_eye.toggled.connect(
            lambda on: self.ed_key.setEchoMode(QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password)
        )
        key_row.addWidget(self.ed_key)
        key_row.addWidget(btn_eye)
        form.addRow("API 키", key_row)
        self.chk_remember = QCheckBox("이 PC에 API 키 기억하기")
        self.chk_remember.setToolTip("Windows에서는 DPAPI로 현재 사용자 계정에 암호화해 저장합니다. 공용 PC에서는 GEMINI_API_KEY 환경변수를 권장합니다.")
        form.addRow("", self.chk_remember)
        self.cb_model = QComboBox()
        self.cb_model.setEditable(True)
        self.cb_model.addItems(MODEL_CHOICES)
        form.addRow("모델", self.cb_model)
        self.cb_thinking = QComboBox()
        for key, label in THINKING_LEVELS.items():
            self.cb_thinking.addItem(label, key)
        self.cb_thinking.setToolTip(
            "Gemini 사고(Thinking) 강도. 사고 토큰도 출력 비용에 합산됩니다.\n"
            "만화 번역은 '낮음' 또는 '최소'를 권장하며, 미지원 모델은 자동으로 기본값으로 재시도합니다."
        )
        form.addRow("사고 강도", self.cb_thinking)
        self.cb_tier = QComboBox()
        for key, label in SERVICE_TIERS.items():
            self.cb_tier.addItem(label, key)
        self.cb_tier.setToolTip(
            "API 서비스 티어.\n"
            "· 표준: 몇 초 내 응답\n"
            "· Flex: 표준 대비 50% 할인 (문맥·자동 용어집·차단 폴백 유지, 혼잡 시 수 분~15분 지연 가능)"
        )
        form.addRow("요금 티어", self.cb_tier)
        self.cb_mode = QComboBox()
        for key, label in MODES.items():
            self.cb_mode.addItem(label, key)
        self.cb_mode.setToolTip(
            "자동: 페이지를 통째로 보내 문맥까지 보고 번역, 안전 필터에 막히면 말풍선만 잘라서 재시도\n"
            "텍스트만: 그림은 보내지 않고 글자 부분만 잘라서 전송 (효과음은 번역 안 됨)"
        )
        adv.addRow("전송 방식", self.cb_mode)
        self.cb_dir = QComboBox()
        self.cb_dir.addItem("오른쪽 → 왼쪽 (일본 만화)", "rtl")
        self.cb_dir.addItem("왼쪽 → 오른쪽 (웹툰·영미·중국)", "ltr")
        form.addRow("읽기 방향", self.cb_dir)
        self.cb_detector = QComboBox()
        self.cb_detector.addItem("Gemini가 찾기 (설치 불필요)", "gemini")
        self.cb_detector.addItem(f"로컬 감지 모델 (더 정확 · {sum(models.MODELS[k]['size_mb'] for k in models.LOCAL_DETECTOR_KEYS)}MB)", "local")
        self.cb_detector.setToolTip(
            "로컬 감지 모델: 글자 위치와 글자 픽셀을 PC에서 정확히 찾고, Gemini는 번호 붙은 박스를 보고 번역만 함\n"
            "→ 박스 어긋남이 줄고 원문이 더 깔끔하게 지워짐. 텍스트만 모드에서도 그림 위 글자를 찾음"
        )
        self.cb_detector.activated.connect(self.on_detector_changed)
        adv.addRow("위치 찾기", self.cb_detector)
        self.chk_lama = QCheckBox(f"LaMa로 그림 위 글자 지우기 ({models.MODELS['lama']['size_mb']}MB)")
        self.chk_lama.setToolTip("효과음·그림 위 글자를 지운 자리를 AI로 자연스럽게 복원 (말풍선은 원래대로 배경색 채움)")
        self.chk_lama.toggled.connect(self.on_lama_toggled)
        adv.addRow("", self.chk_lama)
        self.cb_device = QComboBox()
        self.cb_device.addItem(f"자동 ({models.active_device_label()})", "auto")
        self.cb_device.addItem("CPU만 사용", "cpu")
        self.cb_device.setToolTip(
            "로컬 감지 모델과 LaMa에 사용할 가속 장치.\n"
            "DirectML(Windows GPU) 또는 CUDA가 설치되어 있으면 자동 가속하며, 오류 시 CPU로 자동 대체합니다."
        )
        self.cb_device.activated.connect(self.on_device_changed)
        adv.addRow("가속 장치", self.cb_device)
        self.sp_workers = QSpinBox()
        self.sp_workers.setRange(1, 6)
        self.sp_workers.setValue(2)
        self.sp_workers.setSuffix(" 페이지씩")
        self.sp_workers.setToolTip(
            "여러 페이지를 동시에 번역합니다. 무료 API는 분당 요청 수 제한이 있어 2~3이 적당 (초과 시 자동으로 기다렸다 재시도)\n"
            "동시에 돌리면 '앞 페이지 문맥'은 이미 끝난 가장 가까운 앞 페이지를 사용합니다"
        )
        adv.addRow("동시 번역", self.sp_workers)
        font_row = QHBoxLayout()
        self.ed_font = QLineEdit()
        self.ed_font.setPlaceholderText("자동 (fonts 폴더 → 맑은 고딕)")
        self.ed_font.editingFinished.connect(self._on_font_edited)
        btn_font = QPushButton("찾기")
        btn_font.setFixedWidth(48)
        btn_font.clicked.connect(lambda: self._pick_font_into(self.ed_font))
        font_row.addWidget(self.ed_font)
        font_row.addWidget(btn_font)
        adv.addRow("대사 폰트", font_row)

        fn_row = QHBoxLayout()
        self.ed_font_narration = QLineEdit()
        self.ed_font_narration.setPlaceholderText("비우면 대사 폰트 사용")
        self.ed_font_narration.editingFinished.connect(self._on_font_edited)
        btn_fn = QPushButton("찾기")
        btn_fn.setFixedWidth(48)
        btn_fn.clicked.connect(lambda: self._pick_font_into(self.ed_font_narration))
        fn_row.addWidget(self.ed_font_narration)
        fn_row.addWidget(btn_fn)
        adv.addRow("나레이션 폰트", fn_row)

        fs_row = QHBoxLayout()
        self.ed_font_sfx = QLineEdit()
        self.ed_font_sfx.setPlaceholderText("비우면 대사 폰트 사용")
        self.ed_font_sfx.editingFinished.connect(self._on_font_edited)
        btn_fs = QPushButton("찾기")
        btn_fs.setFixedWidth(48)
        btn_fs.clicked.connect(lambda: self._pick_font_into(self.ed_font_sfx))
        fs_row.addWidget(self.ed_font_sfx)
        fs_row.addWidget(btn_fs)
        adv.addRow("효과음 폰트", fs_row)
        self.chk_sfx = QCheckBox("효과음(그림 위 글자)도 번역")
        form.addRow("", self.chk_sfx)
        self.chk_context = QCheckBox("앞 페이지 대사를 문맥으로 함께 보내기")
        self.chk_context.setChecked(True)
        form.addRow("", self.chk_context)
        key_help = QLabel('<a href="https://aistudio.google.com/apikey">API 키 발급받기 (Google AI Studio)</a>')
        key_help.setOpenExternalLinks(True)
        form.addRow("", key_help)
        more = QLabel("전송 방식·로컬 감지 모델·폰트 등은 [고급] 탭에 있습니다.")
        more.setObjectName("mutedLabel")
        more.setWordWrap(True)
        form.addRow("", more)
        self.ed_glossary = QPlainTextEdit()
        self.ed_glossary.setPlaceholderText("직접 적는 용어집 (우선 적용)\n예) ルフィ = 루피\n주인공은 반말, 선생님은 존댓말")
        self.ed_glossary.setMinimumHeight(90)
        self.ed_glossary.textChanged.connect(self.mark_dirty)
        lbl_g = QLabel("직접 적는 용어집 · 말투 지시 (자동 수집보다 우선)")
        lbl_g.setObjectName("sectionLabel")
        gl.addWidget(lbl_g)
        gl.addWidget(self.ed_glossary, 1)
        gl.addSpacing(10)
        auto_box = QVBoxLayout()
        self.chk_names = QCheckBox("고유명사 자동 수집 → 다음 페이지에 적용")
        self.chk_names.setChecked(True)
        self.ed_auto = QPlainTextEdit()
        self.ed_auto.setPlaceholderText("번역하면서 등장인물·지명 등이 '원문 = 번역' 형태로 쌓입니다.\n틀린 건 고치거나 지우세요.")
        self.ed_auto.setMinimumHeight(90)
        self.ed_auto.textChanged.connect(self.mark_dirty)
        lbl_a = QLabel("자동 수집된 고유명사")
        lbl_a.setObjectName("sectionLabel")
        auto_box.addWidget(lbl_a)
        auto_box.addWidget(self.chk_names)
        auto_box.addWidget(self.ed_auto, 1)
        gl.addLayout(auto_box, 1)

        table_box = QWidget()
        tl = QVBoxLayout(table_box)
        tl.setContentsMargins(6, 8, 6, 6)
        tip = QLabel("더블클릭 수정 · Enter 확정 · Shift+Enter 줄바꿈 · 빨간 줄 = 확인 필요 · 주황 = 번역 비어 있음")
        tip.setObjectName("mutedLabel")
        tip.setWordWrap(True)
        tl.addWidget(tip)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["#", "종류", "원문", "번역"])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setWordWrap(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.table.setItemDelegateForColumn(1, KindDelegate(self.table))
        self.table.setItemDelegateForColumn(3, MultilineDelegate(self.table))
        self.table.itemChanged.connect(self.on_item_changed)
        self.table.itemSelectionChanged.connect(self.on_row_selected)
        tl.addWidget(self.table)
        row_btns = QHBoxLayout()
        self.btn_del = QPushButton("선택 항목 삭제 (Del)")
        self.btn_del.clicked.connect(self.delete_region)
        self.btn_rerender = QPushButton("다시 그리기")
        self.btn_rerender.clicked.connect(self.rerender_current)
        row_btns.addWidget(self.btn_del)
        row_btns.addStretch()
        row_btns.addWidget(self.btn_rerender)
        tl.addLayout(row_btns)

        self.right_tabs.addTab(table_box, "번역문")
        self.right_tabs.addTab(settings_box, "기본 설정")
        self.right_tabs.addTab(adv_box, "고급")
        self.right_tabs.addTab(gl_box, "용어집")
        self.right_tabs.setTabToolTip(1, "API 키 · 모델 · 읽기 방향")
        self.right_tabs.setTabToolTip(2, "전송 방식 · 위치 찾기 · LaMa · 가속 장치 · 동시 번역 · 폰트")
        self.right_tabs.setTabToolTip(3, "직접 적는 용어집 · 자동 수집 고유명사")
        split.addWidget(self.right_tabs)

        split.setSizes([220, 820, 520])
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)

        self._shortcuts: list[QShortcut] = []
        for w in (self.view, self.page_list, self.btn_orig, self.btn_res):
            sc = QShortcut(QKeySequence(Qt.Key.Key_Space), w, context=Qt.ShortcutContext.WidgetShortcut)
            sc.activated.connect(self.toggle_view)
            self._shortcuts.append(sc)
        for w in (self.view, self.page_list, self.table, self.btn_orig, self.btn_res):
            sc = QShortcut(QKeySequence(Qt.Key.Key_B), w, context=Qt.ShortcutContext.WidgetShortcut)
            sc.activated.connect(self.act_edit.trigger)
            self._shortcuts.append(sc)
        for key, step in ((Qt.Key.Key_PageUp, -1), (Qt.Key.Key_PageDown, 1)):
            sc = QShortcut(QKeySequence(key), self.view, context=Qt.ShortcutContext.WidgetShortcut)
            sc.activated.connect(lambda s=step: self.goto_page(s))
            self._shortcuts.append(sc)
        for w in (self.view, self.table):
            sc = QShortcut(QKeySequence(QKeySequence.StandardKey.Delete), w, context=Qt.ShortcutContext.WidgetShortcut)
            sc.activated.connect(self.delete_region)
            self._shortcuts.append(sc)
        redo_std = QKeySequence(QKeySequence.StandardKey.Redo)
        redo_alt = QKeySequence("Ctrl+Shift+Z")
        for w in (self.view, self.table, self.page_list):
            sc_u = QShortcut(QKeySequence(QKeySequence.StandardKey.Undo), w, context=Qt.ShortcutContext.WidgetShortcut)
            sc_u.activated.connect(self.undo)
            self._shortcuts.append(sc_u)
            sc_r = QShortcut(redo_std, w, context=Qt.ShortcutContext.WidgetShortcut)
            sc_r.activated.connect(self.redo)
            self._shortcuts.append(sc_r)
            if redo_alt != redo_std:
                sc_r2 = QShortcut(redo_alt, w, context=Qt.ShortcutContext.WidgetShortcut)
                sc_r2.activated.connect(self.redo)
                self._shortcuts.append(sc_r2)
        self._update_hint()

    def _build_statusbar(self):
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(260)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("이미지를 창에 끌어다 놓거나 [이미지 추가]를 누르세요.")

    def _update_hint(self):
        if self.act_edit.isChecked():
            self.hint.setText("빈 곳 드래그: 새 박스 · 박스 드래그: 이동 · 가장자리: 크기 · Del: 삭제 · 휠클릭 드래그: 이동")
        else:
            self.hint.setText("Space: 원본/결과 전환 · Ctrl+휠: 확대 · B: 박스 편집")

    # ===== 설정 =============================================================
    def _load_settings(self):
        s = self.settings
        self.cb_model.setCurrentText(s.value("model", DEFAULT_MODEL))
        self.cb_thinking.setCurrentIndex(max(0, self.cb_thinking.findData(s.value("thinking_level", "low"))))
        self.cb_tier.setCurrentIndex(max(0, self.cb_tier.findData(s.value("service_tier", "standard"))))
        self.cb_mode.setCurrentIndex(max(0, self.cb_mode.findData(s.value("mode", "auto"))))
        self.cb_dir.setCurrentIndex(max(0, self.cb_dir.findData(s.value("direction", "rtl"))))
        self.ed_glossary.setPlainText(s.value("glossary", ""))
        self.ed_font.setText(s.value("font", ""))
        self.ed_font_narration.setText(s.value("font_narration", ""))
        self.ed_font_sfx.setText(s.value("font_sfx", ""))
        dev = s.value("device", "auto")
        models.set_device(dev)
        self.cb_device.setCurrentIndex(max(0, self.cb_device.findData(dev)))
        self.chk_sfx.setChecked(s.value("sfx", False, type=bool))
        self.chk_context.setChecked(s.value("use_context", True, type=bool))
        self.chk_names.setChecked(s.value("collect_names", True, type=bool))
        det = s.value("detector", "gemini")
        if det == "local" and not models.any_local_detector():
            det = "gemini"
        self.cb_detector.setCurrentIndex(max(0, self.cb_detector.findData(det)))
        self.chk_lama.blockSignals(True)
        self.chk_lama.setChecked(s.value("use_lama", False, type=bool) and models.is_available("lama"))
        self.chk_lama.blockSignals(False)
        self.sp_workers.setValue(int(s.value("workers", 2)))
        remember = s.value("remember_key", False, type=bool)
        self.chk_remember.setChecked(remember)
        if remember:
            self.ed_key.setText(_unprotect_secret(s.value("api_key", "")))
        self.act_auto_update.setChecked(s.value("auto_check_updates", True, type=bool))
        self.dirty = False

    def _save_settings(self):
        s = self.settings
        s.setValue("model", self.cb_model.currentText())
        s.setValue("thinking_level", self.cb_thinking.currentData() or "auto")
        s.setValue("service_tier", self.cb_tier.currentData() or "standard")
        s.setValue("mode", self.cb_mode.currentData())
        s.setValue("direction", self.cb_dir.currentData())
        s.setValue("glossary", self.ed_glossary.toPlainText())
        s.setValue("font", self.ed_font.text())
        s.setValue("font_narration", self.ed_font_narration.text())
        s.setValue("font_sfx", self.ed_font_sfx.text())
        s.setValue("device", self.cb_device.currentData() or "auto")
        s.setValue("sfx", self.chk_sfx.isChecked())
        s.setValue("use_context", self.chk_context.isChecked())
        s.setValue("collect_names", self.chk_names.isChecked())
        s.setValue("detector", self.cb_detector.currentData())
        s.setValue("use_lama", self.chk_lama.isChecked())
        s.setValue("workers", self.sp_workers.value())
        s.setValue("remember_key", self.chk_remember.isChecked())
        s.setValue("auto_check_updates", self.act_auto_update.isChecked())
        if self.chk_remember.isChecked():
            s.setValue("api_key", _protect_secret(self.ed_key.text()))
        else:
            s.remove("api_key")

    # ===== 프로젝트 ==========================================================
    def mark_dirty(self, *_):
        if not self.dirty:
            self.dirty = True
            self._update_title()

    def _update_title(self):
        name = Path(self.project_path).stem if self.project_path else "새 프로젝트"
        self.setWindowTitle(f"{name}{' *' if self.dirty else ''} - {APP_TITLE} v{APP_VERSION}")

    def _confirm_discard(self) -> bool:
        if not self.dirty or not self.pages:
            return True
        r = QMessageBox.question(
            self,
            "저장하지 않은 변경",
            "프로젝트에 저장하지 않은 변경이 있습니다. 저장할까요?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
        )
        if r == QMessageBox.StandardButton.Save:
            return self.save_project()
        return r == QMessageBox.StandardButton.Discard

    def new_project(self):
        if self._busy() or not self._confirm_discard():
            return
        self._reset_pages()
        self.ed_auto.clear()
        self.project_path = None
        self.dirty = False
        self._update_title()

    def save_project(self, save_as: bool = False) -> bool:
        path = self.project_path
        if save_as or not path:
            start = path or str(Path(self.settings.value("last_dir", "")) / f"프로젝트{PROJECT_EXT}")
            path, _ = QFileDialog.getSaveFileName(self, "프로젝트 저장", start, f"번역 프로젝트 (*{PROJECT_EXT})")
            if not path:
                return False
            if not path.endswith(PROJECT_EXT):
                path += PROJECT_EXT
        base = Path(path).parent

        def rel(p: str) -> str:
            try:
                return os.path.relpath(p, base)
            except ValueError:  # 다른 드라이브
                return p

        data = {
            "version": 1,
            "glossary": self.ed_glossary.toPlainText(),
            "auto_glossary": self.ed_auto.toPlainText(),
            "settings": {
                "direction": self.cb_dir.currentData() or "rtl",
                "font": self.ed_font.text(),
                "font_narration": self.ed_font_narration.text(),
                "font_sfx": self.ed_font_sfx.text(),
                "sfx": self.chk_sfx.isChecked(),
                "mode": self.cb_mode.currentData() or "auto",
                "thinking_level": self.cb_thinking.currentData() or "auto",
                "service_tier": self.cb_tier.currentData() or "standard",
                "detector": self.cb_detector.currentData() or "gemini",
                "use_lama": self.chk_lama.isChecked(),
            },
            "pages": [
                {
                    "path": rel(p.path),
                    "abs_path": p.path,
                    "status": p.status if p.status in (Page.DONE, Page.FAILED, Page.SCANNED) else Page.WAIT,
                    "error": p.error,
                    "regions": [r.to_dict() for r in p.regions],
                    "text_mask": p.encoded_mask(),
                }
                for p in self.pages
            ],
        }
        payload = json.dumps(data, ensure_ascii=False, indent=1)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=str(base), suffix=".tmp", delete=False, mode="w", encoding="utf-8"
            ) as tf:
                tmp_path = tf.name
                tf.write(payload)
                tf.flush()
                os.fsync(tf.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        except Exception as e:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)
            QMessageBox.warning(self, "저장 실패", str(e))
            return False
        self.project_path = path
        self.dirty = False
        self._update_title()
        self.statusBar().showMessage(f"프로젝트 저장 → {path}", 4000)
        return True

    def open_project(self, path: str | None = None):
        if self._busy() or not self._confirm_discard():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "프로젝트 열기", self.settings.value("last_dir", ""), f"번역 프로젝트 (*{PROJECT_EXT})"
            )
            if not path:
                return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as e:
            QMessageBox.warning(self, "열기 실패", str(e))
            return
        self._reset_pages()
        base = Path(path).parent
        missing = []
        for pd in data.get("pages", []):
            cand = [base / pd.get("path", ""), Path(pd.get("abs_path", ""))]
            src = next((str(c.resolve()) for c in cand if c.is_file()), None)
            if not src:
                missing.append(pd.get("path"))
                continue
            try:
                page = Page(src)
            except Exception as e:
                missing.append(f"{pd.get('path')} ({e})")
                continue
            page.regions = [Region.from_dict(d) for d in pd.get("regions", [])]
            page.status = pd.get("status", Page.WAIT)
            page.error = pd.get("error", "")
            try:
                page.text_mask = models.decode_mask(pd.get("text_mask"))
            except Exception:
                page.text_mask = None
            self._append_page(page)
        self.ed_glossary.setPlainText(data.get("glossary", ""))
        self.ed_auto.setPlainText(data.get("auto_glossary", ""))
        ps = data.get("settings")
        if isinstance(ps, dict):
            if "direction" in ps:
                idx = self.cb_dir.findData(ps["direction"])
                if idx >= 0:
                    self.cb_dir.setCurrentIndex(idx)
            if "font" in ps:
                self.ed_font.setText(str(ps["font"]))
            if "font_narration" in ps:
                self.ed_font_narration.setText(str(ps["font_narration"]))
            if "font_sfx" in ps:
                self.ed_font_sfx.setText(str(ps["font_sfx"]))
            if "sfx" in ps:
                self.chk_sfx.setChecked(bool(ps["sfx"]))
            if "mode" in ps:
                idx = self.cb_mode.findData(ps["mode"])
                if idx >= 0:
                    self.cb_mode.setCurrentIndex(idx)
            if "thinking_level" in ps:
                idx = self.cb_thinking.findData(ps["thinking_level"])
                if idx >= 0:
                    self.cb_thinking.setCurrentIndex(idx)
            if "service_tier" in ps:
                idx = self.cb_tier.findData(ps["service_tier"])
                if idx >= 0:
                    self.cb_tier.setCurrentIndex(idx)
            if "detector" in ps:
                det = ps["detector"]
                if det == "local" and not models.any_local_detector():
                    det = "gemini"
                idx = self.cb_detector.findData(det)
                if idx >= 0:
                    self.cb_detector.setCurrentIndex(idx)
            if "use_lama" in ps:
                self.chk_lama.blockSignals(True)
                self.chk_lama.setChecked(bool(ps["use_lama"]) and models.is_available("lama"))
                self.chk_lama.blockSignals(False)
        self.project_path = path
        self.settings.setValue("last_dir", str(base))
        self.dirty = False
        self._update_title()
        if self.pages:
            self._enqueue_thumbs(self.pages)
            self.page_list.setCurrentRow(0)
        self._update_buttons()
        if missing:
            QMessageBox.warning(self, "이미지 없음", "찾을 수 없는 이미지가 있어 빠졌습니다:\n" + "\n".join(missing[:20]))

    def closeEvent(self, e):
        if not self._confirm_discard():
            e.ignore()
            return
        self._upd_timer.stop()
        self.rerender_timer.stop()
        self._render_pending = None
        for w in (self.worker, self.dl_worker, self.upd_dl_worker, self.export_worker, self.thumb_worker):
            if w and w.isRunning():
                w.stop()
        deadline = time.monotonic() + 5.0
        still_running = False
        for w in (
            self.worker,
            self.box_worker,
            self.dl_worker,
            self.upd_check_worker,
            self.upd_dl_worker,
            self.export_worker,
            self.render_worker,
            self.thumb_worker,
        ):
            if w and w.isRunning():
                rem_ms = max(0, int((deadline - time.monotonic()) * 1000))
                if not w.wait(rem_ms):
                    still_running = True
        if still_running:
            QMessageBox.information(self, "종료 대기", "백그라운드 작업이 마무리되는 중입니다. 잠시 후 다시 닫아 주세요.")
            e.ignore()
            return
        self._save_settings()
        super().closeEvent(e)

    # ===== 페이지 관리 =======================================================
    def _busy(self) -> bool:
        return any(
            w is not None and w.isRunning()
            for w in (self.worker, self.box_worker, self.dl_worker, self.upd_dl_worker, self.export_worker)
        )

    def _enqueue_thumbs(self, pages: list[Page]):
        todo = [p for p in pages if p.thumb is None]
        if not todo:
            return
        with self._thumb_lock:
            self._thumb_queue.extend(todo)
        if self.thumb_worker is None or not self.thumb_worker.isRunning():
            self.thumb_worker = ThumbWorker(self._thumb_queue, self._thumb_lock)
            self.thumb_worker.thumb_ready.connect(self._on_thumb_ready)
            self.thumb_worker.finished.connect(self._on_thumb_finished)
            self.thumb_worker.start()

    def _on_thumb_ready(self, page: Page, qimg: QImage):
        try:
            idx = self.pages.index(page)
        except ValueError:
            return
        item = self.page_list.item(idx)
        if item is not None and not qimg.isNull():
            item.setIcon(QIcon(QPixmap.fromImage(qimg)))

    def _on_thumb_finished(self):
        with self._thumb_lock:
            more = bool(self._thumb_queue)
        if more and (self.thumb_worker is None or not self.thumb_worker.isRunning()):
            self.thumb_worker = ThumbWorker(self._thumb_queue, self._thumb_lock)
            self.thumb_worker.thumb_ready.connect(self._on_thumb_ready)
            self.thumb_worker.finished.connect(self._on_thumb_finished)
            self.thumb_worker.start()

    def _append_page(self, page: Page):
        self.pages.append(page)
        item = QListWidgetItem()
        if page.thumb is not None:
            item.setIcon(QIcon(pil_to_qpixmap(page.thumb)))
        self.page_list.addItem(item)
        self._update_list_item(len(self.pages) - 1)

    def add_paths(self, paths: list[str]):
        if self._busy():
            self.statusBar().showMessage("작업 중에는 페이지를 추가할 수 없습니다.", 4000)
            return
        files: list[str] = []
        for p in paths:
            pp = Path(p)
            if pp.is_dir():
                files += [str(f) for f in pp.iterdir() if f.suffix.lower() in IMG_EXT]
            elif pp.suffix.lower() == PROJECT_EXT:
                self.open_project(str(pp))
                return
            elif pp.suffix.lower() in IMG_EXT:
                files.append(str(pp))
        existing = {str(Path(pg.path).resolve()) for pg in self.pages}
        added_pages: list[Page] = []
        for f in sorted(files, key=natural_key):
            rf = str(Path(f).resolve())
            if rf in existing:
                continue
            try:
                pg = Page(rf)
                self._append_page(pg)
            except Exception as e:
                self.statusBar().showMessage(f"열 수 없음: {Path(f).name} ({e})")
                continue
            existing.add(rf)
            added_pages.append(pg)
        if added_pages:
            self.mark_dirty()
            self.statusBar().showMessage(f"{len(added_pages)}장 추가 (총 {len(self.pages)}장)")
            self._enqueue_thumbs(added_pages)
            if self.current < 0:
                self.page_list.setCurrentRow(0)
        self._update_buttons()

    def add_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "만화 이미지 선택", self.settings.value("last_dir", ""), "이미지 (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if files:
            self.settings.setValue("last_dir", str(Path(files[0]).parent))
            self.add_paths(files)

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "폴더 선택", self.settings.value("last_dir", ""))
        if d:
            self.settings.setValue("last_dir", d)
            self.add_paths([d])

    def _reset_pages(self):
        self._render_gen += 1
        self._render_pending = None
        with self._thumb_lock:
            self._thumb_queue.clear()
        Page.clear_image_cache()
        self.pages.clear()
        self.page_list.clear()
        self.current = -1
        self.view.set_image(None)
        self.fill_table()
        self._update_buttons()

    def _on_page_list_menu(self, pos):
        item = self.page_list.itemAt(pos)
        if item is None:
            return
        row = self.page_list.row(item)
        menu = QMenu(self)
        busy = self._busy()
        act_up = menu.addAction("위로 이동")
        act_up.setEnabled(not busy and row > 0)
        act_down = menu.addAction("아래로 이동")
        act_down.setEnabled(not busy and row < len(self.pages) - 1)
        menu.addSeparator()
        act_tr = menu.addAction("이 페이지 번역")
        act_tr.setEnabled(not busy)
        act_rm = menu.addAction("이 페이지 제거")
        act_rm.setEnabled(not busy)
        chosen = menu.exec(self.page_list.mapToGlobal(pos))
        if chosen is act_up:
            self.move_page(row, -1)
        elif chosen is act_down:
            self.move_page(row, 1)
        elif chosen is act_tr:
            self.page_list.setCurrentRow(row)
            self.start_translate(all_pages=False)
        elif chosen is act_rm:
            self.remove_page(row)

    def move_page(self, row: int, delta: int):
        if self._busy() or not (0 <= row < len(self.pages)):
            return
        new_row = row + delta
        if not (0 <= new_row < len(self.pages)):
            return
        self.pages[row], self.pages[new_row] = self.pages[new_row], self.pages[row]
        self.page_list.blockSignals(True)
        item = self.page_list.takeItem(row)
        self.page_list.insertItem(new_row, item)
        self.page_list.setCurrentRow(new_row)
        self.page_list.blockSignals(False)
        for i in range(min(row, new_row), max(row, new_row) + 1):
            self._update_list_item(i)
        self.current = new_row
        self.mark_dirty()
        self._update_buttons()

    def remove_page(self, row: int):
        if self._busy() or not (0 <= row < len(self.pages)):
            return
        page = self.pages.pop(row)
        page._pinned = False
        page.release_memory()
        with Page._lru_lock:
            Page._image_lru.pop(id(page), None)
        self.page_list.blockSignals(True)
        self.page_list.takeItem(row)
        new_row = min(row, len(self.pages) - 1) if self.pages else -1
        if new_row >= 0:
            self.page_list.setCurrentRow(new_row)
        self.page_list.blockSignals(False)
        for i in range(len(self.pages)):
            self._update_list_item(i)
        self.select_page(new_row)
        self.mark_dirty()

    def clear_pages(self):
        if self._busy():
            return
        if self.pages and QMessageBox.question(self, "목록 비우기", "모든 페이지를 목록에서 뺄까요?") != QMessageBox.StandardButton.Yes:
            return
        self._reset_pages()
        self.mark_dirty()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.view.set_drop_hover(True)

    def dragLeaveEvent(self, e):
        self.view.set_drop_hover(False)

    def dropEvent(self, e):
        self.view.set_drop_hover(False)
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls()])

    def goto_page(self, step: int):
        row = self.current + step
        if 0 <= row < len(self.pages):
            self.page_list.setCurrentRow(row)

    def _update_list_item(self, idx: int):
        page = self.pages[idx]
        item = self.page_list.item(idx)
        mark = {Page.WAIT: "○", Page.RUNNING: "…", Page.DONE: "✓", Page.FAILED: "✗", Page.SCANNED: "□"}.get(page.status, "○")
        extra = f" · {len(page.regions)}개" if page.regions else ""
        n_warn = sum(1 for r in page.regions if r.warn)
        if n_warn:
            extra += f" · ⚠{n_warn}"
        item.setText(f"{idx + 1}. {page.name}\n{mark} {page.status}{extra}")
        item.setToolTip(page.error or page.path)
        color = {Page.DONE: QColor(40, 150, 70), Page.FAILED: QColor(200, 50, 50), Page.SCANNED: QColor(47, 111, 223)}.get(page.status)
        item.setForeground(color if color else self.palette().text().color())

    def select_page(self, row: int):
        prev = self.page()
        if prev is not None:
            prev._pinned = False
        self.current = row
        cur = self.page()
        if cur is not None:
            cur._pinned = True
        self.refresh_view()
        self.fill_table()
        self._update_buttons()

    def page(self) -> Page | None:
        return self.pages[self.current] if 0 <= self.current < len(self.pages) else None

    # ===== 미리보기 ==========================================================
    def _font_map(self) -> dict[str, str]:
        out: dict[str, str] = {}
        fn = self.ed_font_narration.text().strip()
        fs = self.ed_font_sfx.text().strip()
        if fn:
            out["narration"] = fn
        if fs:
            out["sfx"] = fs
        return out

    def _ensure_result(self, page: Page) -> Image.Image | None:
        if page.result is None and page.has_output:
            try:
                page.result = render(
                    page.image,
                    page.regions,
                    self.ed_font.text() or None,
                    page.text_mask,
                    self.chk_lama.isChecked(),
                    page.cache,
                    font_map=self._font_map() or None,
                )
            except Exception as e:
                self.statusBar().showMessage(f"그리기 실패: {e}")
        return page.result

    def _request_view_load(self, page: Page, do_render: bool, keep_view: bool):
        if do_render:
            self.rerender_timer.stop()
        self._render_gen += 1
        gen = self._render_gen
        if self.render_worker is not None and self.render_worker.isRunning():
            self._render_pending = (page, do_render, keep_view)
            return
        self._render_pending = None
        if do_render:
            self.statusBar().showMessage(f"그리는 중: {page.name}…")
        self.render_worker = RenderWorker(
            gen,
            page,
            do_render=do_render,
            keep_view=keep_view,
            font_path=self.ed_font.text() or None,
            use_lama=self.chk_lama.isChecked(),
            font_map=self._font_map() or None,
        )
        self.render_worker.done.connect(self._on_render_done)
        self.render_worker.failed.connect(self._on_render_failed)
        self.render_worker.finished.connect(self._on_render_finished)
        self.render_worker.start()

    def _on_render_done(self, gen: int, page: Page, mode: str, pil_img, qimg: QImage, meta, new_cache, keep_view: bool):
        if gen != self._render_gen or page not in self.pages:
            return
        if mode == "render":
            if meta is not None and len(meta) == len(page.regions):
                for r, (g, w, col) in zip(page.regions, meta):
                    r.glyph_size = g
                    r.warn = w
                    r.text_color = list(col) if col is not None else None
            if new_cache is not None:
                page.cache = new_cache
            page.result = pil_img
            self.statusBar().showMessage(f"그리기 완료: {page.name}", 2500)
        if page is not self.page():
            return
        if self.act_edit.isChecked():
            if mode == "load":
                self.view.set_qimage(qimg, keep_view=keep_view)
                self.view.show_boxes(page.regions, self._selected_row())
            return
        if self.btn_orig.isChecked() and mode == "render":
            return
        self._refresh_warn_marks()
        self.view.set_qimage(qimg, keep_view=keep_view)
        self.on_row_selected()

    def _on_render_failed(self, gen: int, page: Page, msg: str):
        if gen == self._render_gen:
            self.statusBar().showMessage(f"그리기 실패: {msg}")

    def _on_render_finished(self):
        pending = self._render_pending
        self._render_pending = None
        if pending is not None:
            pg, do_render, keep_view = pending
            if pg in self.pages and pg is self.page():
                self._request_view_load(pg, do_render=do_render, keep_view=keep_view)

    def refresh_view(self, keep_view: bool = False):
        page = self.page()
        if not page:
            self._render_gen += 1
            self._render_pending = None
            self.view.set_image(None)
            return
        if self.act_edit.isChecked() or page.status == Page.SCANNED:
            # 편집 중·1차 스캔 직후에는 원문 위치가 보이도록 원본 위에 박스 표시
            if page._image is not None:
                self.view.set_image(page._image, keep_view=keep_view)
                self.view.show_boxes(page.regions, self._selected_row())
            else:
                self.view.clear_boxes()
                if page.thumb is not None:
                    self.view.set_image(page.thumb, keep_view=False)
                self._request_view_load(page, do_render=False, keep_view=keep_view)
            return
        self.view.clear_boxes()
        if self.btn_res.isChecked() and page.has_output:
            if page.result is not None:
                self._refresh_warn_marks()
                self.view.set_image(page.result, keep_view=keep_view)
                self.on_row_selected()
            else:
                if page._image is not None:
                    self.view.set_image(page._image, keep_view=keep_view)
                elif page.thumb is not None:
                    self.view.set_image(page.thumb, keep_view=False)
                self._request_view_load(page, do_render=True, keep_view=keep_view)
            return
        if page._image is not None:
            self._refresh_warn_marks()
            self.view.set_image(page._image, keep_view=keep_view)
            self.on_row_selected()
        else:
            if page.thumb is not None:
                self.view.set_image(page.thumb, keep_view=False)
            self._request_view_load(page, do_render=False, keep_view=keep_view)

    def toggle_view(self):
        (self.btn_orig if self.btn_res.isChecked() else self.btn_res).setChecked(True)
        self.refresh_view(keep_view=True)

    def toggle_edit_mode(self):
        on = self.act_edit.isChecked()
        self.view.set_edit_mode(on)
        self.btn_orig.setEnabled(not on)
        self.btn_res.setEnabled(not on)
        self._update_hint()
        if not on:
            self.btn_res.setChecked(True)
        self.refresh_view(keep_view=True)

    # ===== 번역 표 ===========================================================
    def _selected_row(self) -> int:
        sm = self.table.selectionModel()
        rows = sm.selectedRows() if sm else []
        return rows[0].row() if rows else -1

    def fill_table(self, select: int = -1):
        self._filling_table = True
        self.table.setRowCount(0)
        page = self.page()
        if page:
            for i, r in enumerate(page.regions):
                self.table.insertRow(i)
                cells = [str(i + 1), KINDS.get(r.kind, r.kind), r.original, r.translation]
                for c, text in enumerate(cells):
                    it = QTableWidgetItem(text)
                    if c in (0, 2):
                        it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    if c == 3 and not text.strip():
                        it.setBackground(QColor(255, 230, 180))
                        it.setForeground(QColor(30, 30, 30))
                    self.table.setItem(i, c, it)
                self._mark_warn_row(i, r)
            self.table.resizeRowsToContents()
            if 0 <= select < len(page.regions):
                self.table.selectRow(select)
        self._filling_table = False
        n = len(page.regions) if page else 0
        self.right_tabs.setTabText(0, f"번역문 ({n})" if n else "번역문")

    def _mark_warn_row(self, row: int, r: Region):
        it = self.table.item(row, 0)
        if it is None:
            return
        was = self._filling_table
        self._filling_table = True
        if r.warn:
            it.setText(f"⚠ {row + 1}")
            it.setBackground(QColor(255, 170, 170))
            it.setForeground(QColor(30, 30, 30))
            tip = WARN_TEXT.get(r.warn, r.warn)
            for c in range(4):
                if self.table.item(row, c):
                    self.table.item(row, c).setToolTip(tip)
        else:
            it.setText(str(row + 1))
            it.setBackground(QColor(0, 0, 0, 0))
            it.setData(Qt.ItemDataRole.ForegroundRole, None)
            for c in range(4):
                if self.table.item(row, c):
                    self.table.item(row, c).setToolTip("")
        self._filling_table = was

    def _refresh_warn_marks(self):
        page = self.page()
        if page:
            for i, r in enumerate(page.regions[: self.table.rowCount()]):
                self._mark_warn_row(i, r)
            self._update_list_item(self.current)

    def _region_changed(self, page: Page):
        page.result = None
        self.mark_dirty()
        if page is self.page():
            self._update_list_item(self.current)
            self.rerender_timer.start()

    def _push_undo(self, page: Page):
        page.undo_stack.append([r.to_dict() for r in page.regions])
        if len(page.undo_stack) > Page.MAX_UNDO:
            del page.undo_stack[0]
        page.redo_stack.clear()

    def undo(self):
        page = self.page()
        if self._busy() or not page or not page.undo_stack:
            return
        if self.table.state() == QAbstractItemView.State.EditingState or isinstance(
            QApplication.focusWidget(), (QLineEdit, QPlainTextEdit)
        ):
            return
        page.redo_stack.append([r.to_dict() for r in page.regions])
        page.regions = [Region.from_dict(d) for d in page.undo_stack.pop()]
        page.result = None
        self.mark_dirty()
        self.fill_table()
        self.refresh_view(keep_view=True)
        self._update_list_item(self.current)
        self._update_buttons()

    def redo(self):
        page = self.page()
        if self._busy() or not page or not page.redo_stack:
            return
        if self.table.state() == QAbstractItemView.State.EditingState or isinstance(
            QApplication.focusWidget(), (QLineEdit, QPlainTextEdit)
        ):
            return
        page.undo_stack.append([r.to_dict() for r in page.regions])
        page.regions = [Region.from_dict(d) for d in page.redo_stack.pop()]
        page.result = None
        self.mark_dirty()
        self.fill_table()
        self.refresh_view(keep_view=True)
        self._update_list_item(self.current)
        self._update_buttons()

    def on_item_changed(self, item: QTableWidgetItem):
        page = self.page()
        if self._filling_table or not page or item.row() >= len(page.regions):
            return
        r = page.regions[item.row()]
        if item.column() == 3 and r.translation != item.text():
            self._push_undo(page)
            r.translation = item.text()
            self._filling_table = True
            if item.text().strip():
                item.setBackground(QColor(0, 0, 0, 0))
                item.setData(Qt.ItemDataRole.ForegroundRole, None)
            else:
                item.setBackground(QColor(255, 230, 180))
                item.setForeground(QColor(30, 30, 30))
            self._filling_table = False
            self.table.resizeRowToContents(item.row())
            self._region_changed(page)
            self._update_buttons()
        elif item.column() == 1:
            kind = KIND_BY_LABEL.get(item.text(), r.kind)
            if kind != r.kind:
                self._push_undo(page)
                r.kind = kind
                self._region_changed(page)
                self._update_buttons()

    def on_row_selected(self):
        page = self.page()
        row = self._selected_row()
        if self.act_edit.isChecked():
            self.view.select_box(row)
        elif page and 0 <= row < len(page.regions):
            self.view.highlight(page.regions[row])
        else:
            self.view.highlight(None)

    def delete_region(self):
        page = self.page()
        row = self._selected_row()
        if (
            not page
            or row < 0
            or row >= len(page.regions)
            or self.table.state() == QAbstractItemView.State.EditingState
            or isinstance(QApplication.focusWidget(), (QLineEdit, QPlainTextEdit))
        ):
            return
        self._push_undo(page)
        del page.regions[row]
        self.fill_table(select=min(row, len(page.regions) - 1))
        self._region_changed(page)
        self.refresh_view(keep_view=True)
        self._update_buttons()

    def rerender_current(self):
        page = self.page()
        if not page or not page.has_output:
            return
        if self.act_edit.isChecked():
            self.refresh_view(keep_view=True)
            return
        page.result = None
        self.btn_res.setChecked(True)
        self._request_view_load(page, do_render=True, keep_view=True)

    # ===== 박스 편집 =========================================================
    def _clamp_rect(self, page: Page, rect: QRectF) -> tuple[int, int, int, int]:
        W, H = page.size
        min_w, min_h = min(4, W), min(4, H)
        x1 = max(0, min(W - min_w, int(rect.left())))
        y1 = max(0, min(H - min_h, int(rect.top())))
        x2 = max(x1 + min_w, min(W, int(rect.right())))
        y2 = max(y1 + min_h, min(H, int(rect.bottom())))
        return x1, y1, x2, y2

    def on_box_changed(self, idx: int, rect: QRectF):
        page = self.page()
        if not page or idx >= len(page.regions):
            return
        r = page.regions[idx]
        new = self._clamp_rect(page, rect)
        if new != (r.x1, r.y1, r.x2, r.y2):
            self._push_undo(page)
            r.x1, r.y1, r.x2, r.y2 = new
            if r.warn == "box_too_big":
                r.warn = ""  # 사용자가 직접 맞췄으면 정상 처리
            page.result = None
            self.mark_dirty()
            self._mark_warn_row(idx, r)
            self._update_list_item(self.current)
            self._update_buttons()

    def on_box_selected(self, idx: int):
        if self._selected_row() != idx:
            self.table.blockSignals(True)
            self.table.selectRow(idx)
            self.table.blockSignals(False)
            item = self.table.item(idx, 0)
            if item:
                self.table.scrollToItem(item)

    def on_box_drawn(self, rect: QRectF):
        page = self.page()
        if not page:
            return
        self._push_undo(page)
        x1, y1, x2, y2 = self._clamp_rect(page, rect)
        page.regions.append(Region(x1, y1, x2, y2, "", "", "bubble"))
        idx = len(page.regions) - 1
        page.result = None
        self.mark_dirty()
        self.fill_table(select=idx)
        self.view.show_boxes(page.regions, idx)
        self._update_list_item(self.current)
        self._update_buttons()
        self.statusBar().showMessage(
            "새 박스 추가: 번역을 직접 입력하거나 [빈 박스 번역]을 누르세요. 비워두면 원문만 지웁니다.", 6000
        )

    def translate_empty_boxes(self):
        page = self.page()
        if not page or self._busy():
            return
        targets = [i for i, r in enumerate(page.regions) if not r.translation.strip()]
        if not targets:
            self.statusBar().showMessage("번역문이 비어 있는 박스가 없습니다.", 4000)
            return
        key = self._api_key()
        if not key:
            return
        boxes = [(page.regions[i].x1, page.regions[i].y1, page.regions[i].x2, page.regions[i].y2) for i in targets]
        others = [r for i, r in enumerate(page.regions) if i not in targets]
        ctx = build_context(others)
        glossary = merge_glossary(self.ed_glossary.toPlainText(), parse_glossary(self.ed_auto.toPlainText()))
        model = self.cb_model.currentText().strip() or DEFAULT_MODEL
        thinking_level = self.cb_thinking.currentData() or "auto"
        service_tier = self.cb_tier.currentData() or "standard"
        rtl = self.cb_dir.currentData() != "ltr"
        image = page.image

        def job():
            return translate_crops(
                image,
                boxes,
                key,
                model,
                glossary,
                context=ctx,
                rtl=rtl,
                thinking_level=thinking_level,
                service_tier=service_tier,
            )

        self.box_worker = FuncWorker(job)
        self.box_worker.done.connect(lambda res, p=page, t=targets, b=boxes: self._on_boxes_translated(p, t, b, res))
        self.box_worker.failed.connect(lambda m: (QMessageBox.warning(self, "번역 실패", m), self._update_buttons()))
        self.box_worker.finished.connect(self._update_buttons)
        self.statusBar().showMessage(f"박스 {len(targets)}개 번역 중…")
        self.box_worker.start()
        self._update_buttons()

    def _on_boxes_translated(self, page: Page, targets, boxes, res):
        regions, names = res
        by_box = {(r.x1, r.y1, r.x2, r.y2): r for r in regions}
        updates = [
            (i, by_box[b])
            for i, b in zip(targets, boxes)
            if b in by_box and i < len(page.regions) and not page.regions[i].translation.strip()
        ]
        n = 0
        if updates:
            self._push_undo(page)
            for i, got in updates:
                page.regions[i].original = got.original
                page.regions[i].translation = got.translation
                if got.kind in KINDS:
                    page.regions[i].kind = got.kind
                n += 1
        self._merge_names(names)
        page.result = None
        self.mark_dirty()
        if page is self.page():
            self.fill_table(select=self._selected_row())
            self.refresh_view(keep_view=True)
            self._update_list_item(self.current)
        self._update_buttons()
        self.statusBar().showMessage(f"박스 {n}/{len(targets)}개 번역 완료", 5000)

    # ===== 번역 실행 =========================================================
    def _api_key(self) -> str:
        key = self.ed_key.text().strip() or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        if not key:
            self.right_tabs.setCurrentIndex(1)
            QMessageBox.information(self, "API 키 필요", "[기본 설정] 탭에 Gemini API 키를 입력하세요.")
            self.ed_key.setFocus()
        return key

    def _merge_names(self, names):
        if not names or not self.chk_names.isChecked():
            return
        current = parse_glossary(self.ed_auto.toPlainText())
        user = parse_glossary(self.ed_glossary.toPlainText())
        new = [f"{k} = {v}" for k, v in names if k not in current and k not in user]
        if new:
            text = self.ed_auto.toPlainText().rstrip()
            self.ed_auto.setPlainText((text + "\n" if text else "") + "\n".join(dict.fromkeys(new)))

    def start_scan(self, all_pages: bool):
        """[1차 스캔] 로컬 감지 모델로 박스만 찾는다. 이후 박스를 고치고 [박스 기준 번역]"""
        if self._busy() or not self.pages:
            return
        if all_pages:
            indices = [i for i, p in enumerate(self.pages) if not p.regions] or list(range(len(self.pages)))
        else:
            indices = [self.current] if self.current >= 0 else []
        if not indices:
            return
        if any(self.pages[i].regions for i in indices) and QMessageBox.question(
            self, "박스 다시 찾기", "이미 박스/번역이 있는 페이지는 새로 찾은 박스로 바뀝니다 (실행 취소 가능). 계속할까요?"
        ) != QMessageBox.StandardButton.Yes:
            return
        if not models.local_detector_ready():
            if models.onnx_ok():
                QMessageBox.information(self, "감지 모델 필요", "박스 찾기는 PC에서 도는 감지 모델을 사용합니다. 먼저 모델을 받습니다.")
            self.download_models(models.missing_local_detector())
            return
        self._save_settings()
        opts = {"task": "scan", "rtl": self.cb_dir.currentData() != "ltr", "workers": 1, "auto_glossary": {}, "use_context": False}
        self._run_worker(indices, opts)

    def start_box_translate(self, all_pages: bool):
        """[박스 기준 번역] 지금 있는 박스 위치는 그대로 두고 번역만 받는다."""
        if self._busy():
            return
        if all_pages:
            indices = [i for i, p in enumerate(self.pages) if p.regions and p.status == Page.SCANNED]
            if not indices:
                indices = [i for i, p in enumerate(self.pages) if p.regions]
                if indices and QMessageBox.question(
                    self, "박스 기준 번역", "박스 확인 상태인 페이지가 없습니다. 박스가 있는 모든 페이지를 다시 번역할까요?"
                ) != QMessageBox.StandardButton.Yes:
                    return
        else:
            indices = [self.current] if self.page() and self.page().regions else []
        if not indices:
            QMessageBox.information(self, "박스 기준 번역", "번역할 박스가 없습니다. 먼저 [박스 찾기]를 하거나 박스 편집(B)으로 박스를 그리세요.")
            return
        self._start_translate_task(indices, "boxes")

    def start_translate(self, all_pages: bool):
        if self._busy():
            return
        if all_pages:
            indices = [i for i, p in enumerate(self.pages) if p.status != Page.DONE] or list(range(len(self.pages)))
        else:
            indices = [self.current] if self.current >= 0 else []
        if not indices:
            return
        manual = [i for i in indices if self.pages[i].regions and self.pages[i].status != Page.DONE]
        if not all_pages and self.page() and self.page().regions:
            manual = [self.current]
        if manual and QMessageBox.question(
            self, "다시 번역", "이미 박스/번역이 있는 페이지는 새 결과로 덮어씁니다. 계속할까요?"
        ) != QMessageBox.StandardButton.Yes:
            return
        self._start_translate_task(indices, "translate")

    def _start_translate_task(self, indices: list[int], task: str):
        key = self._api_key()
        if not key:
            return
        self._save_settings()
        opts = {
            "api_key": key,
            "model": self.cb_model.currentText().strip() or DEFAULT_MODEL,
            "thinking_level": self.cb_thinking.currentData() or "auto",
            "service_tier": self.cb_tier.currentData() or "standard",
            "glossary": self.ed_glossary.toPlainText(),
            "auto_glossary": parse_glossary(self.ed_auto.toPlainText()),
            "collect_names": self.chk_names.isChecked(),
            "use_context": self.chk_context.isChecked(),
            "sfx": self.chk_sfx.isChecked(),
            "font": self.ed_font.text().strip(),
            "font_map": self._font_map() or None,
            "mode": self.cb_mode.currentData() or "auto",
            "rtl": self.cb_dir.currentData() != "ltr",
            "detector": self.cb_detector.currentData() or "gemini",
            "use_lama": self.chk_lama.isChecked(),
            "workers": self.sp_workers.value(),
            "task": task,
        }
        if task == "translate" and opts["detector"] == "local" and not models.local_detector_ready():
            self.download_models(models.missing_local_detector())
            return
        self._run_worker(indices, opts)

    def _run_worker(self, indices: list[int], opts: dict):
        self._task = opts.get("task", "translate")
        self._skipped_boxes = 0
        self.worker = TranslateWorker(self.pages, indices, opts)
        self.worker.page_started.connect(self.on_page_started)
        self.worker.page_done.connect(self.on_page_done)
        self.worker.page_failed.connect(self.on_page_failed)
        self.worker.log.connect(lambda m: self.statusBar().showMessage(m))
        self.worker.finished.connect(self.on_worker_finished)
        self._done_count = 0
        self._fail_count = 0
        self._session_usage: dict = {}
        self.progress.setRange(0, len(indices))
        self.progress.setValue(0)
        self.progress.setFormat(f"%v / {len(indices)}")
        self.progress.show()
        self.worker.start()
        self._update_buttons()

    def stop_translate(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.statusBar().showMessage("지금 번역 중인 페이지까지만 처리하고 멈춥니다…")

    def on_page_started(self, idx: int):
        self.pages[idx].status = Page.RUNNING
        self._update_list_item(idx)
        verb = "박스 찾는 중" if getattr(self, "_task", "") == "scan" else "번역 중"
        self.statusBar().showMessage(f"{verb}: {self.pages[idx].name}")

    def on_page_done(self, idx: int, result, regions, extra):
        page = self.pages[idx]
        if page.regions:
            self._push_undo(page)
        scanned = bool(extra.get("scanned"))
        page.result, page.regions, page.error = result, regions, ""
        page.status = Page.SCANNED if scanned else Page.DONE
        self._skipped_boxes += int(extra.get("skipped") or 0)
        page.text_mask = extra.get("mask")
        page.cache = extra.get("cache") or {}
        self._merge_names(extra.get("names"))
        self._update_list_item(idx)
        self._done_count += 1
        if extra.get("usage"):
            merge_usage(self._session_usage, extra["usage"])
        self.progress.setValue(self._done_count + self._fail_count)
        self.mark_dirty()
        n_warn = sum(1 for r in regions if r.warn)
        if n_warn:
            self.statusBar().showMessage(f"{page.name}: ⚠ 확인이 필요한 항목 {n_warn}개 (표에서 빨간 줄에 마우스를 올리면 이유)", 8000)
        if idx == self.current:
            if not self.act_edit.isChecked():
                self.btn_res.setChecked(True)
            self.fill_table()
            self.refresh_view(keep_view=True)

    def on_page_failed(self, idx: int, msg: str):
        page = self.pages[idx]
        page.status, page.error = Page.FAILED, msg
        self._update_list_item(idx)
        self._fail_count += 1
        self.progress.setValue(self._done_count + self._fail_count)
        self.statusBar().showMessage(f"실패: {page.name} — {msg}")

    def on_worker_finished(self):
        for i, p in enumerate(self.pages):
            if p.status == Page.RUNNING:
                p.status = Page.WAIT
                self._update_list_item(i)
        self.progress.hide()
        task = getattr(self, "_task", "translate")
        if task == "scan":
            msg = (
                f"박스 찾기 완료: {self._done_count}장 → 대사 박스를 확인·수정(B)한 뒤 [박스 기준 번역]. "
                "효과음 번역이 꺼져 있으면 효과음 박스는 번역 때 자동으로 빠집니다"
            )
        else:
            msg = f"번역 완료: 성공 {self._done_count}장"
            if getattr(self, "_skipped_boxes", 0):
                msg += f" (번역할 글자가 없어 뺀 박스 {self._skipped_boxes}개)"
        if self._fail_count:
            msg += f", 실패 {self._fail_count}장 (목록에서 마우스를 올리면 오류 내용)"
        if getattr(self, "_session_usage", None) and self._session_usage.get("calls"):
            msg += f" · {format_usage(self._session_usage)}"
        self.statusBar().showMessage(msg)
        self._update_buttons()

    # ===== 로컬 모델 ========================================================
    def on_detector_changed(self, *_):
        if self.cb_detector.currentData() == "local" and not models.local_detector_ready():
            if not self.download_models(models.missing_local_detector()) and not models.any_local_detector():
                self.cb_detector.setCurrentIndex(self.cb_detector.findData("gemini"))

    def on_device_changed(self, *_):
        dev = self.cb_device.currentData() or "auto"
        models.set_device(dev)
        self.cb_device.setItemText(0, f"자동 ({models.active_device_label() if dev == 'auto' else 'GPU 우선'})")
        self.statusBar().showMessage(f"가속 장치 변경: {models.active_device_label()}", 4000)

    def on_lama_toggled(self, on: bool):
        if on and not models.is_available("lama"):
            if not self.download_models(["lama"]):
                self.chk_lama.blockSignals(True)
                self.chk_lama.setChecked(False)
                self.chk_lama.blockSignals(False)
                return
        for p in self.pages:
            p.result = None
        self.refresh_view(keep_view=True)

    def download_models(self, keys: list[str], force: bool = False) -> bool:
        """모델이 없으면 받을지 묻고 백그라운드로 다운로드. 시작했으면 True"""
        if not models.onnx_ok():
            QMessageBox.warning(self, "onnxruntime 필요", "명령 프롬프트에서 다음을 실행한 뒤 다시 시작하세요:\n\npip install onnxruntime")
            return False
        keys = [k for k in keys if force or not models.is_available(k)]
        if not keys or self._busy():
            return False
        names = "\n".join(f"· {models.MODELS[k]['label']} ({models.MODELS[k]['size_mb']}MB)" for k in keys)
        if QMessageBox.question(self, "모델 다운로드", f"다음 모델을 받습니다:\n{names}\n\n저장 위치: {models.model_dir()}") != QMessageBox.StandardButton.Yes:
            return False
        if force:
            for k in keys:
                models.model_path(k).unlink(missing_ok=True)
        self.dl_worker = DownloadWorker(keys)
        self.progress.setRange(0, 0)
        self.progress.setFormat("")
        self.progress.show()

        def on_progress(got, total):
            self.progress.setRange(0, total)
            self.progress.setValue(got)
            self.progress.setFormat(f"%v / {total} MB")

        self.dl_worker.progress.connect(on_progress)
        self.dl_worker.done.connect(lambda n: self.statusBar().showMessage(f"다운로드 완료: {n}", 6000))
        self.dl_worker.failed.connect(lambda m: QMessageBox.warning(self, "다운로드 실패", m))
        self.dl_worker.finished.connect(lambda: (self.progress.hide(), self._update_buttons(), self._after_download()))
        self.statusBar().showMessage("모델 다운로드 중…")
        self.dl_worker.start()
        self._update_buttons()
        return True

    def _after_download(self):
        if self.cb_detector.currentData() == "local" and not models.any_local_detector():
            self.cb_detector.setCurrentIndex(self.cb_detector.findData("gemini"))
        if self.chk_lama.isChecked() and not models.is_available("lama"):
            self.chk_lama.blockSignals(True)
            self.chk_lama.setChecked(False)
            self.chk_lama.blockSignals(False)
        for p in self.pages:
            p.result = None
            p.cache = {}
        self.refresh_view(keep_view=True)

    # ===== 내보내기 ==========================================================
    def export_results(self):
        if self._busy():
            return
        done = [p for p in self.pages if p.has_output]
        if not done:
            QMessageBox.information(self, "내보내기", "아직 번역된 페이지가 없습니다.")
            return
        d = QFileDialog.getExistingDirectory(self, "저장할 폴더", self.settings.value("out_dir", ""))
        if not d:
            return
        self.settings.setValue("out_dir", d)
        out = Path(d)
        self.export_worker = ExportWorker(
            done,
            out,
            self.ed_font.text() or None,
            self.chk_lama.isChecked(),
            self._font_map() or None,
            self.page(),
        )
        self.progress.setRange(0, len(done))
        self.progress.setValue(0)
        self.progress.setFormat("내보내기 %v / %m")
        self.progress.show()
        self.export_worker.progress.connect(lambda i, total: (self.progress.setRange(0, total), self.progress.setValue(i)))
        self.export_worker.done.connect(lambda n, out_dir: self.statusBar().showMessage(f"{n}장 내보냄 → {out_dir}", 6000))
        self.export_worker.failed.connect(lambda m: QMessageBox.warning(self, "내보내기 실패", m))
        self.export_worker.finished.connect(lambda: (self.progress.hide(), self._update_buttons()))
        self.statusBar().showMessage(f"{len(done)}장 내보내는 중…")
        self.export_worker.start()
        self._update_buttons()

    def _on_font_edited(self):
        for p in self.pages:
            p.result = None
        self.refresh_view(keep_view=True)

    def _pick_font_into(self, edit: QLineEdit):
        f, _ = QFileDialog.getOpenFileName(self, "한글 폰트 선택", "", "폰트 (*.ttf *.otf *.ttc)")
        if f:
            edit.setText(f)
            self._on_font_edited()

    def pick_font(self):
        self._pick_font_into(self.ed_font)

    # ===== 업데이트 / 정보 ====================================================
    def check_updates(self, manual: bool = True):
        if self.upd_check_worker and self.upd_check_worker.isRunning():
            return
        if self.upd_dl_worker and self.upd_dl_worker.isRunning():
            if manual:
                self.statusBar().showMessage("업데이트를 다운로드 중입니다…", 4000)
            return
        if manual:
            self.statusBar().showMessage("업데이트 확인 중…")
        self.act_update.setEnabled(False)
        self.upd_check_worker = UpdateCheckWorker()
        self.upd_check_worker.found.connect(lambda info, m=manual: self._on_update_checked(info, m))
        self.upd_check_worker.failed.connect(lambda msg, m=manual: self._on_update_failed(msg, m))
        self.upd_check_worker.finished.connect(lambda: self.act_update.setEnabled(True))
        self.upd_check_worker.start()

    def _on_update_failed(self, msg: str, manual: bool):
        if manual:
            QMessageBox.warning(self, "업데이트 확인 실패", msg)
            self.statusBar().showMessage("업데이트 확인 실패", 4000)

    def _on_update_checked(self, info: updater.UpdateInfo, manual: bool):
        if not info.available:
            if manual:
                QMessageBox.information(
                    self,
                    "업데이트 확인",
                    f"현재 최신 버전을 사용 중입니다. (v{info.current_version})",
                )
                self.statusBar().showMessage(f"최신 버전입니다 (v{info.current_version})", 4000)
            return
        notes = (info.notes or "").strip()
        if len(notes) > 600:
            notes = notes[:600].rstrip() + "\n…"
        text = f"새 버전이 있습니다: v{info.current_version} → v{info.latest_version}"
        if notes:
            text += f"\n\n변경 내용:\n{notes}"
        box = QMessageBox(self)
        box.setWindowTitle("업데이트 알림")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(text)
        btn_now = box.addButton("지금 업데이트", QMessageBox.ButtonRole.AcceptRole) if info.installer_url else None
        btn_open = box.addButton("릴리스 페이지 열기", QMessageBox.ButtonRole.ActionRole)
        box.addButton("나중에", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if btn_now is not None and clicked is btn_now:
            self._start_update_download(info)
        elif clicked is btn_open and info.release_url:
            __import__("webbrowser").open(info.release_url)

    def _start_update_download(self, info: updater.UpdateInfo):
        if self._busy():
            QMessageBox.information(self, "업데이트", "현재 작업이 끝난 뒤 업데이트를 진행해 주세요.")
            return
        self.upd_dl_worker = UpdateDownloadWorker(info)
        self.progress.setRange(0, max(1, info.installer_size // (1 << 20)) if info.installer_size else 0)
        self.progress.setValue(0)
        self.progress.setFormat("")
        self.progress.show()

        def on_prog(got: int, total: int):
            if total > 0:
                self.progress.setRange(0, max(1, total // (1 << 20)))
                self.progress.setValue(got // (1 << 20))
                self.progress.setFormat("업데이트 %v / %m MB")
            else:
                self.progress.setRange(0, 0)

        self.upd_dl_worker.progress.connect(on_prog)
        self.upd_dl_worker.done.connect(self._on_update_downloaded)
        self.upd_dl_worker.failed.connect(lambda m: QMessageBox.warning(self, "업데이트 실패", m))
        self.upd_dl_worker.finished.connect(lambda: (self.progress.hide(), self._update_buttons()))
        self.statusBar().showMessage(f"업데이트 다운로드 중 (v{info.latest_version})…")
        self.upd_dl_worker.start()
        self._update_buttons()

    def _on_update_downloaded(self, path: Path):
        if not self._confirm_discard():
            self.statusBar().showMessage(f"업데이트 파일 저장됨: {path}", 6000)
            return
        try:
            updater.launch_installer(path, silent=True)
        except Exception as e:
            QMessageBox.warning(self, "설치 실행 실패", f"설치 프로그램을 실행하지 못했습니다:\n{e}\n\n경로: {path}")
            return
        self.dirty = False
        QApplication.quit()

    def show_about(self):
        QMessageBox.information(
            self,
            f"{APP_TITLE} 정보",
            f"{APP_TITLE} v{APP_VERSION}\n\n저장소: https://github.com/{GITHUB_REPO}",
        )

    def _update_buttons(self):
        busy = self._busy()
        has = bool(self.pages)
        cur_page = self.page()
        self.act_add.setEnabled(not busy)
        self.act_folder.setEnabled(not busy)
        self.act_all.setEnabled(has and not busy)
        self.act_scan.setEnabled(has and not busy)
        self.act_scan_one.setEnabled(self.current >= 0 and not busy)
        self.act_box_tr.setEnabled(not busy and any(p.regions for p in self.pages))
        self.act_box_tr_one.setEnabled(not busy and bool(cur_page and cur_page.regions))
        self.act_one.setEnabled(self.current >= 0 and not busy)
        self.act_stop.setEnabled(bool(self.worker and self.worker.isRunning()))
        self.act_clear.setEnabled(has and not busy)
        self.act_edit.setEnabled(self.current >= 0 and not busy)
        self.act_boxes.setEnabled(self.current >= 0 and not busy)
        self.act_export.setEnabled(not busy and any(p.has_output for p in self.pages))
        self.act_undo.setEnabled(not busy and bool(cur_page and cur_page.undo_stack))
        self.act_redo.setEnabled(not busy and bool(cur_page and cur_page.redo_stack))
        self.btn_del.setEnabled(not busy and self.current >= 0)
        self.btn_rerender.setEnabled(not busy and bool(cur_page and cur_page.has_output))
        self.btn_page_up.setEnabled(not busy and self.current > 0)
        self.btn_page_down.setEnabled(not busy and 0 <= self.current < len(self.pages) - 1)
        self.btn_page_del.setEnabled(not busy and self.current >= 0)
        self.btn_prev.setEnabled(self.current > 0)
        self.btn_next.setEnabled(0 <= self.current < len(self.pages) - 1)
        self.lbl_page.setText(f"{self.current + 1} / {len(self.pages)}" if self.pages and self.current >= 0 else "- / -")
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
            if busy
            else QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed
        )


APP_QSS = """
QToolBar#mainToolbar { spacing: 4px; padding: 4px 6px; border: none; border-bottom: 1px solid palette(mid); }
QToolBar#mainToolbar QToolButton { padding: 4px 8px; border-radius: 6px; }
QToolBar#mainToolbar QToolButton:hover { background: rgba(47, 111, 223, 0.18); }
QToolBar#mainToolbar QToolButton:checked { background: rgba(47, 111, 223, 0.32); }
QToolBar#mainToolbar QToolButton#primaryAction { background: #2f6fdf; color: white; font-weight: bold; padding: 4px 12px; }
QToolBar#mainToolbar QToolButton#primaryAction:hover { background: #3d7cf0; }
QToolBar#mainToolbar QToolButton#primaryAction:disabled { background: rgba(47, 111, 223, 0.35); color: rgba(255, 255, 255, 0.6); }
QPushButton { padding: 4px 10px; border-radius: 5px; border: 1px solid palette(mid); background: palette(button); }
QPushButton:hover { border-color: #2f6fdf; }
QPushButton:disabled { color: palette(mid); }
QPushButton:checked { background: #2f6fdf; color: white; border-color: #2a63c8; }
QLabel#mutedLabel { color: palette(placeholder-text); }
QLabel#sectionLabel { font-weight: bold; padding-top: 2px; }
QTabWidget::pane { border: none; }
QTabBar::tab { padding: 6px 14px; }
QTabBar::tab:selected { font-weight: bold; }
QListWidget { border: none; }
QListWidget::item { padding: 4px; border-radius: 6px; }
QListWidget::item:selected { background: rgba(47, 111, 223, 0.35); color: palette(text); }
QTableWidget { border: 1px solid palette(mid); border-radius: 4px; alternate-background-color: rgba(127, 127, 127, 0.10); }
QHeaderView::section { padding: 4px 6px; border: none; border-bottom: 1px solid palette(mid); background: palette(button); color: palette(button-text); font-weight: bold; }
"""


def _install_crash_hook():
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
    log_path = base / "crash.log"

    def handle(exc_type, exc_value, exc_tb):
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(text + "\n" + ("=" * 60) + "\n")
        except Exception:
            pass
        app = QApplication.instance()
        if app is not None:
            QMessageBox.critical(
                None,
                "오류 발생",
                f"예기치 않은 오류가 발생했습니다.\n\n{exc_value}\n\n로그 저장 위치: {log_path}",
            )
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = handle


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(APP_QSS)
    _install_crash_hook()
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1 and sys.argv[1].endswith(PROJECT_EXT):
        w.open_project(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
