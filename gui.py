"""
만화 자동 번역기 - 데스크톱 GUI (PySide6)

실행:  python gui.py
"""
from __future__ import annotations

import base64
import ctypes
import html
import contextlib
import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
import sys
import tempfile
import threading
import time
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Callable

from PIL import Image
from PySide6.QtCore import QEvent, QItemSelectionModel, QPointF, QRectF, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QBrush,
    QColor,
    QFont,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QRadioButton,
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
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
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core import (
    DEFAULT_MODEL,
    IMAGE_EXT,
    MODEL_CHOICES,
    MODES,
    SERVICE_TIERS,
    THINKING_LEVELS,
    WARN_TEXT,
    Region,
    build_context,
    detect_regions,
    text_tilt,
    format_work_name,
    guess_work_source,
    has_hangul,
    parse_work_name,
    translate_title,
    format_usage,
    merge_glossary,
    merge_usage,
    natural_key,
    parse_glossary,
    render,
    translate_crops,
    translate_image,
    translate_regions,
    safe_filename,
    unique_stem,
    zip_images,
    zip_member_name,
)
import local_llm
import models
import ui_style
import updater
from version import APP_TITLE, APP_VERSION, GITHUB_REPO

IMG_EXT = IMAGE_EXT
ZIP_EXT = {".zip", ".cbz"}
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

    def __init__(self, path: str, member: str | None = None):
        self.path = path  # 이미지 파일, 또는 member가 있으면 그것이 들어 있는 ZIP
        self.member = member
        if member is None:
            self.name = Path(path).name
        else:
            with zipfile.ZipFile(path) as zf:
                inner = Path(zip_member_name(zf.getinfo(member)))
            self.name = safe_filename(inner.stem) + inner.suffix
        with self.open_source() as f, Image.open(f) as im:
            self.size = im.size
            self.src_format = im.format or ""  # 확장자가 아니라 실제 형식 (내보내기 때 사용)
        self.thumb: Image.Image | None = None
        self._image: Image.Image | None = None
        self._pinned = False
        self.excluded = False  # 전체 번역·박스 찾기에서 건너뛰고, 내보낼 때는 원본 그대로
        self.regions: list[Region] = []
        self.result: Image.Image | None = None  # None 이면 필요할 때 다시 그림
        self.status = Page.WAIT
        self.error = ""
        self._text_mask = None  # 로컬 감지 모델의 글자 픽셀 마스크
        self._mask_b64: str | None = None  # 저장 속도 개선용 base64 캐시
        self.cache: dict = {}  # 지우기 결과 캐시 (번역문만 바뀌면 재사용)
        self.undo_stack: list[list[dict]] = []
        self.redo_stack: list[list[dict]] = []

    @contextlib.contextmanager
    def open_source(self):
        """원본 이미지 파일을 읽기용으로 연다 (ZIP 안의 파일이면 압축을 풀지 않고 바로)"""
        if self.member is None:
            with open(self.path, "rb") as f:
                yield f
        else:
            with zipfile.ZipFile(self.path) as zf, zf.open(self.member) as f:
                yield f

    @property
    def source_label(self) -> str:
        return self.path if self.member is None else f"{self.path} › {self.name}"

    @property
    def work_path(self) -> str:
        """작품명을 뽑을 경로. ZIP은 같은 이름의 폴더에 들어 있는 것처럼 다룬다"""
        return self.path if self.member is None else str(Path(self.path).with_suffix("") / self.name)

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
        # 지운 결과 전체 이미지는 버리고, 바뀐 부분(patches)·lobe 등 작은 것만 남겨
        # 다시 볼 때 원문 지우기를 처음부터 하지 않게 한다
        if "patches" in self.cache:
            self.cache = {k: v for k, v in self.cache.items() if k != "clean"}
        else:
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
            with self.open_source() as f, Image.open(f) as im:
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
    """드래그로 이동, 가장자리/모서리 드래그로 크기 조절 (선택 시 8점 리사이즈 핸들 표시)"""

    HANDLE_PX = 8

    def __init__(self, view: "ImageView", index: int, rect: QRectF, empty: bool, warn: bool = False):
        super().__init__(rect)
        self.view, self.index = view, index
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self.setZValue(5)
        if warn:
            self._color = QColor("#F43F5E")
        elif empty:
            self._color = QColor("#F59E0B")
        else:
            self._color = QColor("#3B82F6")
        self._selected = False
        self._apply_style(False)
        label = QGraphicsSimpleTextItem(str(index + 1), self)
        f = QFont()
        f.setBold(True)
        f.setPointSize(10)
        label.setFont(f)
        label.setBrush(QBrush(QColor(255, 255, 255)))
        label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        label.setPos(rect.topLeft())
        bg = QGraphicsRectItem(label.boundingRect().adjusted(-5, -2, 5, 2), label)
        bg.setBrush(QBrush(self._color))
        bg.setPen(QPen(Qt.PenStyle.NoPen))
        bg.setFlag(QGraphicsItem.GraphicsItemFlag.ItemStacksBehindParent, True)
        self._label = label
        self._label_bg = bg
        self._press_rect: QRectF | None = None
        self._resize_edges: tuple[bool, bool, bool, bool] | None = None

    def _apply_style(self, selected: bool):
        self._selected = selected
        border = QColor("#EF4444") if selected else self._color
        pen = QPen(border, 2.5 if selected else 1.8)
        pen.setCosmetic(True)
        self.setPen(pen)
        c = QColor(border if selected else self._color)
        c.setAlpha(46 if selected else 32)
        self.setBrush(QBrush(c))
        if hasattr(self, "_label_bg"):
            self._label_bg.setBrush(QBrush(border))
        self.update()

    def paint(self, painter: QPainter, option, widget=None):
        painter.setPen(self.pen())
        painter.setBrush(self.brush())
        painter.drawRect(self.rect())
        if self._selected:
            scale = self._scale()
            hs = 4.0 / scale
            r = self.rect()
            cx, cy = r.center().x(), r.center().y()
            pts = (
                (r.left(), r.top()),
                (cx, r.top()),
                (r.right(), r.top()),
                (r.right(), cy),
                (r.right(), r.bottom()),
                (cx, r.bottom()),
                (r.left(), r.bottom()),
                (r.left(), cy),
            )
            hpen = QPen(QColor("#EF4444"), 1.5)
            hpen.setCosmetic(True)
            painter.setPen(hpen)
            painter.setBrush(QBrush(QColor("#FFFFFF")))
            for px, py in pts:
                painter.drawRect(QRectF(px - hs, py - hs, hs * 2, hs * 2))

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
# 원본/결과 분할 비교 오버레이
# ---------------------------------------------------------------------------


class SplitCompareItem(QGraphicsItem):
    """이미지 위에 원본(좌) / 결과(우) 분할 비교 와이프 오버레이를 그린다."""

    def __init__(self, view: "ImageView"):
        super().__init__()
        self.view = view
        self._orig_pixmap = QPixmap()
        self._bounds = QRectF()
        self._ratio = 0.5
        self.setZValue(8)
        self.hide()

    def set_data(self, orig_pixmap: QPixmap, bounds: QRectF):
        self.prepareGeometryChange()
        self._orig_pixmap = orig_pixmap
        self._bounds = QRectF(bounds)
        self.update()

    def set_ratio(self, ratio: float):
        self._ratio = max(0.02, min(0.98, ratio))
        self.update()

    def split_x(self) -> float:
        return self._bounds.left() + self._bounds.width() * self._ratio

    def boundingRect(self) -> QRectF:
        return self._bounds

    def paint(self, painter: QPainter, option, widget=None):
        if self._bounds.isEmpty() or self._orig_pixmap.isNull():
            return
        w, h = self._bounds.width(), self._bounds.height()
        sx = w * self._ratio

        # 좌측 원본 영역 클리핑 렌더링
        painter.save()
        painter.setClipRect(QRectF(0, 0, sx, h))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(self._bounds, self._orig_pixmap, QRectF(self._orig_pixmap.rect()))
        painter.restore()

        # 세로 분할선 + 중앙 그립 핸들 (화면 픽셀 기준 고정 크기)
        scale = max(0.05, self.view.transform().m11() or 1.0)
        line_pen = QPen(QColor("#3B82F6"), 2.0)
        line_pen.setCosmetic(True)
        painter.setPen(line_pen)
        painter.drawLine(QPointF(sx, 0), QPointF(sx, h))

        # 중앙 원형 드래그 핸들
        r_px = 14.0 / scale
        cy = h * 0.5
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QBrush(QColor("#3B82F6")))
        ring_pen = QPen(QColor("#FFFFFF"), 2.0)
        ring_pen.setCosmetic(True)
        painter.setPen(ring_pen)
        painter.drawEllipse(QPointF(sx, cy), r_px, r_px)

        # 핸들 안쪽 화살표 (◀ ▶)
        arr = 4.5 / scale
        gap = 2.5 / scale
        arrow_pen = QPen(QColor("#FFFFFF"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        arrow_pen.setCosmetic(True)
        painter.setPen(arrow_pen)
        lp = QPainterPath()
        lp.moveTo(sx - gap, cy - arr)
        lp.lineTo(sx - gap - arr, cy)
        lp.lineTo(sx - gap, cy + arr)
        painter.drawPath(lp)
        rp = QPainterPath()
        rp.moveTo(sx + gap, cy - arr)
        rp.lineTo(sx + gap + arr, cy)
        rp.lineTo(sx + gap, cy + arr)
        painter.drawPath(rp)


# ---------------------------------------------------------------------------
# 이미지 뷰어
# ---------------------------------------------------------------------------


class ImageView(QGraphicsView):
    box_changed = Signal(int, QRectF)
    box_selected = Signal(int)
    box_drawn = Signal(QRectF)
    zoom_changed = Signal(float)
    fit_mode_changed = Signal(str)

    MIN_ZOOM = 0.05
    MAX_ZOOM = 16.0
    FIT_PADDING = 24
    TALL_RATIO = 2.0  # 높이가 폭의 이 배수를 넘는 웹툰은 자동 맞춤 시 폭 맞춤

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self._frame_item = QGraphicsRectItem()
        self._frame_item.setZValue(-1)
        self._frame_item.hide()
        self.scene().addItem(self._frame_item)

        self.pix_item = QGraphicsPixmapItem()
        self.pix_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene().addItem(self.pix_item)

        self.compare_item = SplitCompareItem(self)
        self.scene().addItem(self.compare_item)
        self.compare_mode = False
        self._dragging_split = False

        self.hl = QGraphicsRectItem()
        pen = QPen(QColor("#EF4444"), 3.0)
        pen.setCosmetic(True)
        self.hl.setPen(pen)
        hl_fill = QColor("#EF4444")
        hl_fill.setAlpha(28)
        self.hl.setBrush(QBrush(hl_fill))
        self.hl.setZValue(10)
        self.hl.hide()
        self.scene().addItem(self.hl)

        self.boxes: list[BoxItem] = []
        self.edit_mode = False
        self._draw_start: QPointF | None = None
        self._rubber: QGraphicsRectItem | None = None
        self._pan_start = None
        self.fit_mode: str = "height"
        self._last_fit_mode: str = "height"
        self._auto_width = False
        self._refitting = False
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self.set_canvas_theme("dark")
        self._has_image = False

    def set_canvas_theme(self, theme: str = "dark"):
        t = ui_style.get_tokens(theme)
        self.setBackgroundBrush(QColor(t["bg_canvas"]))
        pen = QPen(QColor(t["border_strong"]), 1.0)
        pen.setCosmetic(True)
        self._frame_item.setPen(pen)
        self._frame_item.setBrush(QBrush(QColor(t["bg_panel"])))

    # --- 이미지 ---
    def _update_pixmap_common(self, pm: QPixmap, keep_view: bool, orig_pm: QPixmap | None = None):
        self.pix_item.setPixmap(pm)
        rect = QRectF(0, 0, pm.width(), pm.height())
        self.scene().setSceneRect(rect)
        self._frame_item.setRect(rect)
        self._frame_item.show()
        if orig_pm is not None and not orig_pm.isNull():
            self.compare_item.set_data(orig_pm, rect)
            self.compare_item.setVisible(self.compare_mode and not self.edit_mode)
        else:
            self.compare_item.hide()
        if not keep_view or not self._has_image:
            self.apply_fit()
        self._has_image = True

    def set_qimage(self, qimg: QImage | None, keep_view: bool = False, orig_qimg: QImage | None = None):
        if qimg is None or qimg.isNull():
            self.pix_item.setPixmap(QPixmap())
            self._frame_item.hide()
            self.compare_item.hide()
            self.hl.hide()
            self.clear_boxes()
            self._has_image = False
            self.zoom_changed.emit(1.0)
            return
        pm = QPixmap.fromImage(qimg)
        orig_pm = QPixmap.fromImage(orig_qimg) if (orig_qimg is not None and not orig_qimg.isNull()) else None
        self._update_pixmap_common(pm, keep_view=keep_view, orig_pm=orig_pm)

    def set_image(self, img: Image.Image | None, keep_view: bool = False, orig_img: Image.Image | None = None):
        if img is None:
            self.set_qimage(None, keep_view=keep_view)
            return
        pm = pil_to_qpixmap(img)
        orig_pm = pil_to_qpixmap(orig_img) if orig_img is not None else None
        self._update_pixmap_common(pm, keep_view=keep_view, orig_pm=orig_pm)

    def set_compare_mode(self, on: bool, orig_img: Image.Image | None = None):
        self.compare_mode = on
        if on and not self.edit_mode and orig_img is not None and self._has_image:
            self.compare_item.set_data(pil_to_qpixmap(orig_img), self.scene().sceneRect())
            self.compare_item.show()
        else:
            self.compare_item.hide()

    # --- 맞춤 & 줌 ---
    def current_zoom(self) -> float:
        return float(self.transform().m11() or 1.0)

    def _apply_scale(self, scale: float, mode: str, center_top: bool = False):
        self._auto_width = False
        r = self.scene().sceneRect()
        if r.width() <= 0 or r.height() <= 0:
            self.fit_mode = mode
            if mode in ("width", "height", "page"):
                self._last_fit_mode = mode
            self.fit_mode_changed.emit(mode)
            return
        s = max(self.MIN_ZOOM, min(self.MAX_ZOOM, scale))
        self._refitting = True
        try:
            self.resetTransform()
            self.scale(s, s)
            if center_top:
                self.centerOn(r.width() / 2, 0)
            else:
                self.centerOn(r.width() / 2, r.height() / 2)
        finally:
            self._refitting = False
        self.fit_mode = mode
        if mode in ("width", "height", "page"):
            self._last_fit_mode = mode
        self.zoom_changed.emit(self.current_zoom())
        self.fit_mode_changed.emit(mode)

    def fit_width(self):
        r = self.scene().sceneRect()
        if r.width() <= 0:
            self.fit_mode = "width"
            self._last_fit_mode = "width"
            self.fit_mode_changed.emit("width")
            return
        vw = max(16, self.viewport().width() - self.FIT_PADDING)
        self._apply_scale(vw / r.width(), "width", center_top=True)

    def fit_height(self):
        r = self.scene().sceneRect()
        if r.height() <= 0:
            self.fit_mode = "height"
            self._last_fit_mode = "height"
            self.fit_mode_changed.emit("height")
            return
        vh = max(16, self.viewport().height() - self.FIT_PADDING)
        self._apply_scale(vh / r.height(), "height", center_top=False)

    def fit_page(self):
        r = self.scene().sceneRect()
        if r.width() <= 0 or r.height() <= 0:
            self.fit_mode = "page"
            self._last_fit_mode = "page"
            self.fit_mode_changed.emit("page")
            return
        vw = max(16, self.viewport().width() - self.FIT_PADDING)
        vh = max(16, self.viewport().height() - self.FIT_PADDING)
        self._apply_scale(min(vw / r.width(), vh / r.height()), "page", center_top=False)

    def set_fit_mode(self, mode: str):
        if mode == "width":
            self.fit_width()
        elif mode == "page":
            self.fit_page()
        else:
            self.fit_height()

    def _is_tall(self) -> bool:
        r = self.scene().sceneRect()
        return r.width() > 0 and r.height() > r.width() * self.TALL_RATIO

    def apply_fit(self):
        """선택한 맞춤 모드 적용. 세로로 긴 웹툰은 세로/화면 맞춤이면 글자가 안 보일 만큼 작아지므로
        자동으로 폭 맞춤으로 보여 준다 (사용자가 고른 모드는 그대로 기억)."""
        pref = self._last_fit_mode
        if pref in ("height", "page") and self._is_tall():
            self.fit_width()
            self._last_fit_mode = pref
            self._auto_width = True
            return
        self.set_fit_mode(pref)

    def zoom_reset(self):
        self._apply_scale(1.0, "free", center_top=False)

    def actual_size(self):
        self.zoom_reset()

    def zoom_by(self, factor: float):
        if not self._has_image:
            return
        cur = self.current_zoom()
        target = max(self.MIN_ZOOM, min(self.MAX_ZOOM, cur * factor))
        if cur > 0:
            adj = target / cur
            self.scale(adj, adj)
        self.fit_mode = "free"
        self._auto_width = False
        self.zoom_changed.emit(self.current_zoom())
        self.fit_mode_changed.emit("free")

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if not self._refitting and self._has_image and self.fit_mode in ("width", "height", "page"):
            r = self.scene().sceneRect()
            if r.width() > 0 and r.height() > 0:
                vw = max(16, self.viewport().width() - self.FIT_PADDING)
                vh = max(16, self.viewport().height() - self.FIT_PADDING)
                if self.fit_mode == "width":
                    want = vw / r.width()
                elif self.fit_mode == "height":
                    want = vh / r.height()
                else:
                    want = min(vw / r.width(), vh / r.height())
                if abs(want - self.current_zoom()) > 0.008:
                    if getattr(self, "_auto_width", False):
                        self.apply_fit()
                    else:
                        self.set_fit_mode(self.fit_mode)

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
        if on:
            self.compare_item.hide()

    def clear_boxes(self):
        for b in self.boxes:
            self.scene().removeItem(b)
        self.boxes = []

    def show_boxes(self, regions: list[Region], selected: int = -1):
        self.clear_boxes()
        for i, r in enumerate(regions):
            b = BoxItem(
                self,
                i,
                QRectF(r.x1, r.y1, r.w, r.h),
                empty=not r.translation.strip(),
                warn=bool(r.warn),
            )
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

    # --- 마우스: 분할 비교 드래그 / 편집 모드 새 박스 / 가운데 버튼 이동 ---
    def _near_split_line(self, pos) -> bool:
        if not (self.compare_mode and self.compare_item.isVisible() and not self.edit_mode):
            return False
        scene_pt = self.mapToScene(pos.toPoint())
        tol = 16.0 / max(0.05, self.current_zoom())
        return abs(scene_pt.x() - self.compare_item.split_x()) <= tol

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.MiddleButton:
            self._pan_start = e.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if e.button() == Qt.MouseButton.LeftButton and self._near_split_line(e.position()):
            self._dragging_split = True
            self.setCursor(Qt.CursorShape.SplitHCursor)
            return
        if self.edit_mode and e.button() == Qt.MouseButton.LeftButton:
            item = self.itemAt(e.position().toPoint())
            on_box = item is not None and (
                isinstance(item, BoxItem)
                or isinstance(item.parentItem(), BoxItem)
                or (item.parentItem() and isinstance(item.parentItem().parentItem(), BoxItem))
            )
            if not on_box:
                self.scene().clearSelection()
                self._draw_start = self.mapToScene(e.position().toPoint())
                self._rubber = QGraphicsRectItem()
                pen = QPen(QColor("#22C55E"), 2, Qt.PenStyle.DashLine)
                pen.setCosmetic(True)
                self._rubber.setPen(pen)
                fill = QColor("#22C55E")
                fill.setAlpha(35)
                self._rubber.setBrush(QBrush(fill))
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
        if self._dragging_split:
            r = self.scene().sceneRect()
            if r.width() > 0:
                sx = self.mapToScene(e.position().toPoint()).x()
                self.compare_item.set_ratio(sx / r.width())
            return
        if self._rubber is not None:
            p = self.mapToScene(e.position().toPoint())
            self._rubber.setRect(QRectF(self._draw_start, p).normalized())
            return
        if not self.edit_mode and self.compare_mode and self.compare_item.isVisible():
            if self._near_split_line(e.position()):
                self.setCursor(Qt.CursorShape.SplitHCursor)
            else:
                self.unsetCursor()
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._pan_start is not None and e.button() == Qt.MouseButton.MiddleButton:
            self._pan_start = None
            self.unsetCursor()
            return
        if self._dragging_split and e.button() == Qt.MouseButton.LeftButton:
            self._dragging_split = False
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
            self.zoom_by(f)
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
                self.page_done.emit(
                    idx,
                    out,
                    regions,
                    {"names": names, "mask": mask, "cache": cache, "skipped": skipped, "usage": usage},
                )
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


class LocalLLMDownloadWorker(DownloadWorker):
    """로컬 번역 엔진(llama.cpp + Gemma 4) 설치"""

    def __init__(self):
        super().__init__([])

    def run(self):
        try:
            local_llm.install(
                lambda got, total: self.progress.emit(got // (1 << 20), max(1, total // (1 << 20))),
                stop_event=self._stop_event,
            )
            self.done.emit(f"로컬 번역 ({local_llm.LABEL})")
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
                with page.open_source() as f, Image.open(f) as im:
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
                meta = [(r.glyph_size, r.warn, r.text_color, r.auto_angle) for r in self.snap_regions]
                qimg = pil_to_qimage(out)
                self.done.emit(self.gen, self.page, "render", out, qimg, meta, self.snap_cache, self.keep_view)
            else:
                qimg = pil_to_qimage(src)
                self.done.emit(self.gen, self.page, "load", src, qimg, None, None, self.keep_view)
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(self.gen, self.page, str(e))


def encode_export(img: Image.Image, src_format: str, image_format: str = "source") -> tuple[bytes, str]:
    """내보낼 이미지를 인코딩해 (바이트, 확장자)를 돌려준다.

    image_format이 "source"면 원본과 같은 형식(JPG·WEBP, 그 외는 PNG), "png"면 항상 PNG.
    손실 압축된 원본을 PNG로 저장하면 용량이 몇 배로 커진다."""
    buf = io.BytesIO()
    if image_format == "source" and src_format in ("JPEG", "MPO"):
        # 색 글자 가장자리가 번지지 않게 색상 해상도는 줄이지 않는다 (4:4:4)
        img.convert("RGB").save(buf, "JPEG", quality=95, subsampling=0, optimize=True)
        return buf.getvalue(), ".jpg"
    if image_format == "source" and src_format == "WEBP":
        # method 0: 기본 4보다 약 3배 빠르고 화질은 비슷하며 파일은 10% 정도 큼
        img.convert("RGB").save(buf, "WEBP", quality=95, method=0)
        return buf.getvalue(), ".webp"
    # 압축 단계 3: 기본 6보다 저장이 약 40% 빠르고 파일은 5% 정도만 큼
    img.save(buf, "PNG", compress_level=3)
    return buf.getvalue(), ".png"


class ExportWorker(QThread):
    """내보내기를 백그라운드에서 수행한다.

    아직 그려지지 않은 페이지는 여러 장을 동시에 그리고(이미지 인코딩 포함), 순서대로
    폴더 또는 zip 한 파일에 저장한다. zip은 임시 파일에 쓴 뒤 다 끝나면 이름을 바꾼다."""

    progress = Signal(int, int)
    done = Signal(int, str)
    failed = Signal(str)

    def __init__(
        self,
        pages: list[Page],
        target: Path,
        font_path: str | None,
        use_lama: bool,
        font_map: dict[str, str] | None,
        active_page: Page | None,
        as_zip: bool = False,
        include_json: bool = True,
        workers: int | None = None,
        image_format: str = "source",
    ):
        super().__init__()
        self.pages = pages
        self.target = target  # 폴더 경로 또는 .zip 경로
        self.font_path = font_path
        self.use_lama = use_lama
        self.font_map = font_map
        self.active_page = active_page
        self.as_zip = as_zip
        self.include_json = include_json
        self.image_format = image_format  # "source"(원본과 같은 형식) 또는 "png"
        self.workers = workers or max(1, min(4, (os.cpu_count() or 2) // 2))
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def _prepare(self, p: Page) -> tuple[bytes, str, str] | None:
        """한 페이지를 (필요하면) 그리고 이미지 바이트, 확장자, JSON 텍스트를 만든다. 작업 스레드에서 실행"""
        if self._stop_event.is_set():
            return None
        if p.excluded:  # 다시 인코딩하지 않고 원본 파일 그대로
            with p.open_source() as f:
                return f.read(), Path(p.name).suffix, ""
        img = p.result
        if img is None and p.has_output:
            img = render(p.image, p.regions, self.font_path, p.text_mask, self.use_lama, p.cache, font_map=self.font_map)
            p.result = img
        if img is None:
            return None
        data, ext = encode_export(img, p.src_format, self.image_format)
        js = ""
        if self.include_json:
            js = json.dumps(
                {"image": p.name, "width": p.size[0], "height": p.size[1], "regions": [r.to_dict() for r in p.regions]},
                ensure_ascii=False,
                indent=2,
            )
        return data, ext, js

    def run(self):
        tmp_zip: Path | None = None
        try:
            used_stems: set[str] = set()
            total = len(self.pages)
            saved = 0
            zf = None
            if self.as_zip:
                self.target.parent.mkdir(parents=True, exist_ok=True)
                tmp_zip = self.target.with_name(self.target.name + ".part")
                zf = zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_STORED)  # 이미지는 이미 압축됨
            else:
                self.target.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                # 한꺼번에 다 그리면 메모리가 커지므로 workers*2 장씩만 앞서 나간다
                pending: list = []
                it = iter(enumerate(self.pages, 1))
                for _ in range(self.workers * 2):
                    nxt = next(it, None)
                    if nxt is None:
                        break
                    pending.append((nxt, pool.submit(self._prepare, nxt[1])))
                while pending:
                    (i, p), fut = pending.pop(0)
                    res = fut.result()
                    if self._stop_event.is_set():
                        break
                    nxt = next(it, None)
                    if nxt is not None:
                        pending.append((nxt, pool.submit(self._prepare, nxt[1])))
                    self.progress.emit(i, total)
                    if res is not None:
                        data, ext, js = res
                        stem = unique_stem(p.name, used_stems)
                        if zf is not None:
                            zf.writestr(f"{stem}{ext}", data)
                            if js:
                                zf.writestr(f"{stem}.json", js, compress_type=zipfile.ZIP_DEFLATED)
                        else:
                            (self.target / f"{stem}{ext}").write_bytes(data)
                            if js:
                                (self.target / f"{stem}.json").write_text(js, encoding="utf-8")
                        saved += 1
                    if total > Page.MAX_CACHED_PAGES and p is not self.active_page:
                        p.release_memory()
                if self._stop_event.is_set():
                    for _, fut in pending:
                        fut.cancel()
            if zf is not None:
                zf.close()
                if self._stop_event.is_set():
                    tmp_zip.unlink(missing_ok=True)
                else:
                    os.replace(tmp_zip, self.target)
                tmp_zip = None
            self.done.emit(saved, str(self.target))
        except Exception as e:
            traceback.print_exc()
            if tmp_zip is not None:
                try:
                    tmp_zip.unlink(missing_ok=True)
                except Exception:
                    pass
            self.failed.emit(str(e))


class TitleWorker(QThread):
    """작품 제목을 한국어로 번역 (내보내기 창에서 백그라운드로)"""

    done = Signal(str, str)  # (원래 제목, 번역 제목)

    def __init__(self, title: str, api_key: str | None, model: str):
        super().__init__()
        self.title, self.api_key, self.model = title, api_key, model

    def run(self):
        try:
            out = translate_title(self.title, self.api_key, self.model)
        except Exception:
            out = self.title
        self.done.emit(self.title, out)


class ExportDialog(QDialog):
    """내보내기 옵션: 저장 위치, 작가·제목(폴더/zip 이름), 폴더 또는 zip, 이미지 형식, JSON 포함"""

    def __init__(self, parent, out_dir: str, author: str, title: str, source_title: str, need_translate: bool,
                 as_zip: bool, include_json: bool, api_key: str | None, model: str,
                 image_format: str = "source"):
        super().__init__(parent)
        self.setWindowTitle("결과 내보내기")
        self.setMinimumWidth(520)
        self._title_edited = False
        self._source_title = source_title
        lay = QVBoxLayout(self)
        form = QFormLayout()
        dir_row = QHBoxLayout()
        self.ed_dir = QLineEdit(out_dir)
        btn_dir = QPushButton("찾아보기…")
        btn_dir.clicked.connect(self._pick_dir)
        dir_row.addWidget(self.ed_dir, 1)
        dir_row.addWidget(btn_dir)
        form.addRow("저장 위치", dir_row)
        self.ed_author = QLineEdit(author)
        self.ed_author.setPlaceholderText("비우면 제목만 사용")
        form.addRow("작가", self.ed_author)
        self.ed_title = QLineEdit(title)
        self.ed_title.textEdited.connect(lambda *_: setattr(self, "_title_edited", True))
        form.addRow("제목", self.ed_title)
        self.lbl_title_note = QLabel(f"원래 제목: {source_title}" if source_title and source_title != title else "")
        self.lbl_title_note.setProperty("muted", True)
        self.lbl_title_note.setWordWrap(True)
        form.addRow("", self.lbl_title_note)
        fmt_row = QHBoxLayout()
        self.rb_folder = QRadioButton("폴더")
        self.rb_zip = QRadioButton("ZIP 파일 하나로")
        (self.rb_zip if as_zip else self.rb_folder).setChecked(True)
        fmt_row.addWidget(self.rb_folder)
        fmt_row.addWidget(self.rb_zip)
        fmt_row.addStretch(1)
        form.addRow("저장 방식", fmt_row)
        self.cb_image_format = QComboBox()
        self.cb_image_format.addItem("원본과 같은 형식 (용량 작음)", "source")
        self.cb_image_format.addItem("PNG (무손실, 용량 큼)", "png")
        self.cb_image_format.setCurrentIndex(max(0, self.cb_image_format.findData(image_format)))
        self.cb_image_format.setToolTip("원본이 JPG면 JPG, WEBP면 WEBP로 저장합니다. 그 밖의 원본은 PNG로 저장합니다.")
        form.addRow("이미지 형식", self.cb_image_format)
        self.chk_json = QCheckBox("박스 정보(JSON)도 함께 저장")
        self.chk_json.setChecked(include_json)
        form.addRow("", self.chk_json)
        lay.addLayout(form)
        self.lbl_preview = QLabel()
        self.lbl_preview.setWordWrap(True)
        self.lbl_preview.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.lbl_preview)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("내보내기")
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        for w in (self.ed_dir, self.ed_author, self.ed_title):
            w.textChanged.connect(self._update_preview)
        self.rb_zip.toggled.connect(self._update_preview)
        self._update_preview()
        self.title_worker: TitleWorker | None = None
        if need_translate:
            self.lbl_title_note.setText(f"원래 제목: {source_title} · 한국어로 번역 중…")
            self.title_worker = TitleWorker(source_title, api_key, model)
            self.title_worker.done.connect(self._on_title)
            self.title_worker.start()

    def _on_title(self, src: str, out: str):
        if src != self._source_title:
            return
        if not self._title_edited and out:
            self.ed_title.setText(out)
        note = f"원래 제목: {src}" if out != src else f"원래 제목: {src} · 번역하지 못해 그대로 사용"
        self.lbl_title_note.setText(note)

    def _pick_dir(self):
        d = QFileDialog.getExistingDirectory(self, "저장할 폴더", self.ed_dir.text())
        if d:
            self.ed_dir.setText(d)

    def work_name(self) -> str:
        return format_work_name(self.ed_author.text(), self.ed_title.text())

    def target(self) -> Path:
        base = Path(self.ed_dir.text().strip())
        name = self.work_name()
        return base / (f"{name}.zip" if self.rb_zip.isChecked() else name)

    def _update_preview(self, *_):
        if not self.ed_dir.text().strip():
            self.lbl_preview.setText("저장 위치를 고르세요.")
            return
        t = self.target()
        kind = "ZIP 파일" if self.rb_zip.isChecked() else "폴더"
        self.lbl_preview.setText(f"만들어질 {kind}: <b>{html.escape(t.name)}</b>")
        self.lbl_preview.setToolTip(str(t))

    def _accept(self):
        d = self.ed_dir.text().strip()
        if not d or not Path(d).is_dir():
            QMessageBox.warning(self, "내보내기", "저장 위치 폴더가 없습니다.")
            return
        if not self.ed_title.text().strip():
            QMessageBox.warning(self, "내보내기", "제목을 입력하세요.")
            return
        t = self.target()
        if t.exists():
            what = "파일" if t.is_file() else "폴더"
            ans = QMessageBox.question(self, "내보내기", f"이미 같은 이름의 {what}이 있습니다. 덮어쓸까요?\n{t}")
            if ans != QMessageBox.StandardButton.Yes:
                return
        self.accept()

    def done(self, r):  # 창을 닫을 때 번역 스레드가 끝나길 잠깐 기다림
        if self.title_worker is not None and self.title_worker.isRunning():
            self.title_worker.done.disconnect()
            self.title_worker.wait(100)
        super().done(r)


# ---------------------------------------------------------------------------
# 메인 창
# ---------------------------------------------------------------------------


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1580, 960)
        self.setMinimumSize(1060, 680)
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
        self.prefetch_worker: RenderWorker | None = None  # 다음 페이지를 미리 그려 둠
        self.export_worker: ExportWorker | None = None
        self.thumb_worker: ThumbWorker | None = None
        self._render_gen = 0
        self._render_pending: tuple[Page, bool, bool] | None = None
        self._thumb_queue: list[Page] = []
        self._thumb_lock = threading.Lock()
        self.project_path: str | None = None
        self.export_meta: dict = {}  # 내보내기 폴더 이름(작가·번역된 제목). 프로젝트에 저장
        self.dirty = False
        self._filling_table = False
        self._updating_detail = False
        self._detail_undo_row = -1
        self._detail_angle_undo_row = -1
        self._page_filter = "all"
        self._lama_update_asked = False
        self._theme = "dark"
        self._tb_actions: list[tuple[QAction, str, str]] = []
        self._themed_buttons: list[tuple[QPushButton, str, str]] = []

        self._build_actions()
        self._build_body()
        self._build_statusbar()
        self._load_settings()
        self.apply_theme(self._theme)
        self._update_title()
        self._update_buttons()
        self._update_status_pills()

        self.rerender_timer = QTimer(self, singleShot=True, interval=250)
        self.prefetch_timer = QTimer(self, singleShot=True, interval=400)
        self.prefetch_timer.timeout.connect(self._start_prefetch)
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

    def _add_tb_button(
        self,
        tb: QToolBar,
        action: QAction,
        icon_name: str,
        variant: str = "default",
        icon_only: bool = False,
        label: str | None = None,
    ) -> QToolButton:
        if label is not None:
            action.setIconText(label)
        btn = QToolButton(tb)
        btn.setDefaultAction(action)
        btn.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonIconOnly if icon_only else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        btn.setIconSize(QSize(15, 15))
        if variant != "default":
            btn.setProperty("variant", variant)
        tb.addWidget(btn)
        self._tb_actions.append((action, icon_name, variant))
        return btn

    def _register_icon_btn(self, btn: QPushButton, icon_name: str, variant: str = "default"):
        btn.setIconSize(QSize(15, 15))
        if variant != "default":
            btn.setProperty("variant", variant)
        self._themed_buttons.append((btn, icon_name, variant))

    def _build_actions(self):
        # 파일 메뉴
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

        # 편집 메뉴
        edit_menu = self.menuBar().addMenu("편집")
        self.act_undo = self._act("실행 취소", self.undo)
        self.act_undo.setToolTip("실행 취소 (Ctrl+Z)")
        self.act_redo = self._act("다시 실행", self.redo)
        self.act_redo.setToolTip("다시 실행 (Ctrl+Y)")
        self.act_edit = self._act("박스 편집", self.toggle_edit_mode, checkable=True)
        self.act_edit.setToolTip(
            "박스 편집 모드 (B)\n· 빈 곳 드래그: 새 박스\n· 박스 드래그: 이동\n· 가장자리 드래그: 크기 조절\n· Delete: 삭제"
        )
        self.act_boxes = self._act("빈 박스 번역", self.translate_empty_boxes, "Ctrl+Shift+T")
        self.act_boxes.setToolTip("번역문이 비어 있는 박스(직접 그린 박스)만 Gemini로 번역")
        edit_menu.addAction(self.act_undo)
        edit_menu.addAction(self.act_redo)
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_edit)
        edit_menu.addAction(self.act_boxes)

        # 보기 메뉴
        view_menu = self.menuBar().addMenu("보기")
        self.act_fit_width = self._act("폭 맞춤", lambda: self.view.fit_width(), "Ctrl+2")
        self.act_fit_height = self._act("세로 맞춤", lambda: self.view.fit_height(), "Ctrl+3")
        self.act_fit_page = self._act("화면 맞춤", lambda: self.view.fit_page(), "Ctrl+0")
        self.act_zoom_100 = self._act("실제 크기 (100%)", lambda: self.view.zoom_reset(), "Ctrl+1")
        self.act_zoom_in = self._act("확대", lambda: self.view.zoom_by(1.2), "Ctrl+=")
        self.act_zoom_out = self._act("축소", lambda: self.view.zoom_by(1 / 1.2), "Ctrl+-")
        self.act_prev_page = self._act("이전 페이지", lambda: self.step_page(-1), "Alt+Left")
        self.act_next_page = self._act("다음 페이지", lambda: self.step_page(1), "Alt+Right")
        view_menu.addAction(self.act_fit_width)
        view_menu.addAction(self.act_fit_height)
        view_menu.addAction(self.act_fit_page)
        view_menu.addAction(self.act_zoom_100)
        view_menu.addSeparator()
        view_menu.addAction(self.act_zoom_in)
        view_menu.addAction(self.act_zoom_out)
        view_menu.addSeparator()
        view_menu.addAction(self.act_prev_page)
        view_menu.addAction(self.act_next_page)
        view_menu.addSeparator()
        self.act_toggle_left = self._act("페이지 패널 표시", self._toggle_left_pane, checkable=True)
        self.act_toggle_left.setChecked(True)
        self.act_toggle_right = self._act("인스펙터 패널 표시", self._toggle_right_pane, checkable=True)
        self.act_toggle_right.setChecked(True)
        view_menu.addAction(self.act_toggle_left)
        view_menu.addAction(self.act_toggle_right)
        view_menu.addSeparator()
        theme_menu = view_menu.addMenu("테마")
        theme_grp = QActionGroup(self)
        theme_grp.setExclusive(True)
        self.act_theme_dark = self._act("다크 스튜디오", lambda: self.set_theme("dark"), checkable=True)
        self.act_theme_light = self._act("라이트 스튜디오", lambda: self.set_theme("light"), checkable=True)
        theme_grp.addAction(self.act_theme_dark)
        theme_grp.addAction(self.act_theme_light)
        self.act_theme_dark.setChecked(True)
        theme_menu.addAction(self.act_theme_dark)
        theme_menu.addAction(self.act_theme_light)

        # 도구 메뉴
        tools = self.menuBar().addMenu("도구")
        for key in models.MODELS:
            tools.addAction(
                self._act(
                    f"{models.MODELS[key]['label']} 다운로드 ({models.MODELS[key]['size_mb']}MB)",
                    lambda _=False, k=key: self.download_models([k], force=True),
                )
            )
        tools.addAction(self._act("모델 폴더 열기", lambda: __import__("webbrowser").open(models.model_dir().as_uri())))

        # 도움말 메뉴
        help_menu = self.menuBar().addMenu("도움말")
        self.act_update = self._act("업데이트 확인…", lambda: self.check_updates(manual=True))
        self.act_auto_update = self._act("시작 시 자동으로 업데이트 확인", lambda *_: self._save_settings(), checkable=True)
        self.act_auto_update.setChecked(True)
        help_menu.addAction(self.act_update)
        help_menu.addAction(self.act_auto_update)
        help_menu.addSeparator()
        help_menu.addAction(self._act(f"정보 (v{APP_VERSION})", self.show_about))

        # 상단 스튜디오 커맨드 바
        tb = QToolBar("도구")
        tb.setObjectName("MainToolBar")
        tb.setMovable(False)
        tb.setFloatable(False)
        self.addToolBar(tb)
        self.toolbar = tb

        self._add_tb_button(tb, self.act_add, "image_add", label="이미지")
        self._add_tb_button(tb, self.act_folder, "folder", label="폴더")
        self.act_clear = self._act("목록 비우기", self.clear_pages)
        self._add_tb_button(tb, self.act_clear, "trash", variant="ghost", icon_only=True)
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
        btn_scan = self._add_tb_button(tb, self.act_scan, "scan_box", label="박스 찾기")
        btn_box_tr = self._add_tb_button(tb, self.act_box_tr, "check_box", label="박스 번역")
        for w_btn, sub in ((btn_scan, self.act_scan_one), (btn_box_tr, self.act_box_tr_one)):
            sub_menu = QMenu(w_btn)
            sub_menu.addAction(sub)
            w_btn.setMenu(sub_menu)
            w_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        tb.addSeparator()

        self.act_all = self._act("전체 번역", lambda: self.start_translate(all_pages=True), "F5")
        self.act_one = self._act("현재 페이지 번역", lambda: self.start_translate(all_pages=False), "Ctrl+T")
        self.act_stop = self._act("중지", self.stop_translate)
        self._add_tb_button(tb, self.act_all, "play", variant="primary", label="전체 번역")
        self._add_tb_button(tb, self.act_one, "page_translate", label="현재 페이지")
        self._add_tb_button(tb, self.act_stop, "stop", variant="danger", label="중지")
        tb.addSeparator()

        self._add_tb_button(tb, self.act_edit, "edit_box", label="박스 편집")
        self._add_tb_button(tb, self.act_boxes, "sparkles", label="빈 박스")
        self._add_tb_button(tb, self.act_undo, "undo", variant="icon", icon_only=True)
        self._add_tb_button(tb, self.act_redo, "redo", variant="icon", icon_only=True)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)

        self._add_tb_button(tb, self.act_export, "export", variant="success", label="내보내기")
        tb.addSeparator()

        self.btn_theme_toggle = QPushButton()
        self.btn_theme_toggle.setToolTip("다크 / 라이트 테마 전환")
        self.btn_theme_toggle.clicked.connect(self.toggle_theme)
        self._register_icon_btn(self.btn_theme_toggle, "sun", variant="icon")
        tb.addWidget(self.btn_theme_toggle)

        self._add_tb_button(tb, self.act_toggle_left, "sidebar_left", variant="icon", icon_only=True)
        self._add_tb_button(tb, self.act_toggle_right, "sidebar_right", variant="icon", icon_only=True)

    def _make_card(self, title: str, subtitle: str = "") -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("SettingCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)
        head = QLabel(title)
        head.setObjectName("SectionTitle")
        lay.addWidget(head)
        if subtitle:
            sub = QLabel(subtitle)
            sub.setObjectName("MutedLabel")
            sub.setWordWrap(True)
            lay.addWidget(sub)
        return card, lay

    def _build_body(self):
        self.main_split = QSplitter(Qt.Orientation.Horizontal)
        self.main_split.setChildrenCollapsible(False)

        # ===== 좌측: 페이지 네비게이터 =====
        self.left_pane = QWidget()
        self.left_pane.setObjectName("LeftPane")
        self.left_pane.setMinimumWidth(220)
        ll = QVBoxLayout(self.left_pane)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)

        left_header = QFrame()
        left_header.setObjectName("PaneHeader")
        lhl = QHBoxLayout(left_header)
        lhl.setContentsMargins(12, 9, 10, 9)
        lhl.setSpacing(6)
        lbl_pages_title = QLabel("페이지")
        lbl_pages_title.setObjectName("SectionTitle")
        self.lbl_page_summary = QLabel("0장")
        self.lbl_page_summary.setObjectName("BadgePill")
        self.lbl_page_warns = QLabel("")
        self.lbl_page_warns.setObjectName("WarnPill")
        self.lbl_page_warns.hide()
        lhl.addWidget(lbl_pages_title)
        lhl.addStretch()
        lhl.addWidget(self.lbl_page_warns)
        lhl.addWidget(self.lbl_page_summary)
        ll.addWidget(left_header)

        # 상태 필터 칩
        filter_bar = QWidget()
        fbl = QHBoxLayout(filter_bar)
        fbl.setContentsMargins(8, 7, 8, 4)
        fbl.setSpacing(4)
        self._filter_group = QButtonGroup(self)
        self._filter_group.setExclusive(True)
        for key, text in (("all", "전체"), ("wait", "대기"), ("done", "완료"), ("issue", "주의")):
            chip = QPushButton(text)
            chip.setCheckable(True)
            chip.setProperty("variant", "chip")
            chip.setProperty("filter_key", key)
            if key == "all":
                chip.setChecked(True)
            chip.clicked.connect(lambda _=False, k=key: self._set_page_filter(k))
            self._filter_group.addButton(chip)
            fbl.addWidget(chip)
        fbl.addStretch()
        ll.addWidget(filter_bar)

        self.page_list = QListWidget()
        self.page_list.setIconSize(QSize(54, 74))
        self.page_list.setMinimumWidth(200)
        self.page_list.setSpacing(2)
        self.page_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)  # Ctrl/Shift로 여러 장
        self.page_list.currentRowChanged.connect(self.select_page)
        self.page_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.page_list.customContextMenuRequested.connect(self._on_page_list_menu)
        ll.addWidget(self.page_list, 1)

        left_footer = QFrame()
        left_footer.setObjectName("PaneFooter")
        page_btns = QHBoxLayout(left_footer)
        page_btns.setContentsMargins(8, 7, 8, 7)
        page_btns.setSpacing(4)
        self.btn_page_up = QPushButton()
        self.btn_page_up.setToolTip("선택한 페이지를 위로 이동")
        self.btn_page_up.setFixedWidth(32)
        self._register_icon_btn(self.btn_page_up, "chevron_up", variant="icon")
        self.btn_page_up.clicked.connect(lambda: self.move_page(self.current, -1))
        self.btn_page_down = QPushButton()
        self.btn_page_down.setToolTip("선택한 페이지를 아래로 이동")
        self.btn_page_down.setFixedWidth(32)
        self._register_icon_btn(self.btn_page_down, "chevron_down", variant="icon")
        self.btn_page_down.clicked.connect(lambda: self.move_page(self.current, 1))
        self.btn_page_del = QPushButton("제거")
        self.btn_page_del.setToolTip("선택한 페이지를 목록에서 제거 (여러 장 선택 가능)")
        self._register_icon_btn(self.btn_page_del, "trash", variant="ghost")
        self.btn_page_del.clicked.connect(lambda: self.remove_pages(self._selected_rows()))
        page_btns.addWidget(self.btn_page_up)
        page_btns.addWidget(self.btn_page_down)
        page_btns.addStretch()
        page_btns.addWidget(self.btn_page_del)
        ll.addWidget(left_footer)
        self.main_split.addWidget(self.left_pane)

        # ===== 중앙: 스튜디오 캔버스 =====
        center = QWidget()
        center.setObjectName("CenterPane")
        cl = QVBoxLayout(center)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)

        canvas_bar = QFrame()
        canvas_bar.setObjectName("CanvasBar")
        bar = QHBoxLayout(canvas_bar)
        bar.setContentsMargins(10, 6, 10, 6)
        bar.setSpacing(8)

        # 원본 / 분할 / 결과 세그먼트 컨트롤
        view_seg = QFrame()
        view_seg.setObjectName("SegmentGroup")
        vsl = QHBoxLayout(view_seg)
        vsl.setContentsMargins(2, 2, 2, 2)
        vsl.setSpacing(2)
        self.btn_orig = QPushButton("원본")
        self.btn_split = QPushButton("분할")
        self.btn_split.setToolTip("원본(좌) / 결과(우) 분할 비교 — 중앙 선을 드래그해 비교")
        self.btn_res = QPushButton("결과")
        for b in (self.btn_orig, self.btn_split, self.btn_res):
            b.setCheckable(True)
            b.setMinimumWidth(52)
            vsl.addWidget(b)
        self.btn_res.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.btn_orig)
        grp.addButton(self.btn_split)
        grp.addButton(self.btn_res)
        grp.buttonClicked.connect(lambda *_: self.refresh_view(keep_view=True))
        bar.addWidget(view_seg)

        # 폭 맞춤 / 세로 맞춤 / 화면 맞춤 세그먼트 컨트롤
        fit_seg = QFrame()
        fit_seg.setObjectName("SegmentGroup")
        fsl = QHBoxLayout(fit_seg)
        fsl.setContentsMargins(2, 2, 2, 2)
        fsl.setSpacing(2)
        self.btn_fit_width = QPushButton("폭 맞춤")
        self.btn_fit_width.setToolTip("이미지 가로 폭에 맞추기 (Ctrl+2)")
        self.btn_fit_height = QPushButton("세로 맞춤")
        self.btn_fit_height.setToolTip("이미지 세로 높이에 맞추기 (Ctrl+3)")
        self.btn_fit_page = QPushButton("화면 맞춤")
        self.btn_fit_page.setToolTip("페이지 전체가 화면에 들어오게 맞추기 (Ctrl+0)")
        self._register_icon_btn(self.btn_fit_width, "fit_width")
        self._register_icon_btn(self.btn_fit_height, "fit_height")
        self._register_icon_btn(self.btn_fit_page, "fit_page")
        for b in (self.btn_fit_width, self.btn_fit_height, self.btn_fit_page):
            b.setCheckable(True)
            fsl.addWidget(b)
        self.btn_fit_width.clicked.connect(lambda: self.view.fit_width())
        self.btn_fit_height.clicked.connect(lambda: self.view.fit_height())
        self.btn_fit_page.clicked.connect(lambda: self.view.fit_page())
        bar.addWidget(fit_seg)

        # 확대/축소 스테퍼
        zoom_row = QHBoxLayout()
        zoom_row.setSpacing(2)
        self.btn_zoom_out = QPushButton()
        self.btn_zoom_out.setToolTip("축소 (Ctrl+-)")
        self._register_icon_btn(self.btn_zoom_out, "minus", variant="icon")
        self.btn_zoom_out.clicked.connect(lambda: self.view.zoom_by(1 / 1.2))
        self.btn_zoom_pct = QPushButton("100%")
        self.btn_zoom_pct.setToolTip("클릭하여 실제 크기(100%)로 복원 (Ctrl+1)")
        self.btn_zoom_pct.setProperty("variant", "ghost")
        self.btn_zoom_pct.setFixedWidth(56)
        self.btn_zoom_pct.clicked.connect(lambda: self.view.zoom_reset())
        self.btn_zoom_in = QPushButton()
        self.btn_zoom_in.setToolTip("확대 (Ctrl+=)")
        self._register_icon_btn(self.btn_zoom_in, "plus", variant="icon")
        self.btn_zoom_in.clicked.connect(lambda: self.view.zoom_by(1.2))
        zoom_row.addWidget(self.btn_zoom_out)
        zoom_row.addWidget(self.btn_zoom_pct)
        zoom_row.addWidget(self.btn_zoom_in)
        bar.addLayout(zoom_row)

        bar.addStretch()

        # 페이지 페이저 (◀ 1 / 12 ▶)
        pager_row = QHBoxLayout()
        pager_row.setSpacing(4)
        self.btn_prev_page = QPushButton()
        self.btn_prev_page.setToolTip("이전 페이지 (Alt+←)")
        self._register_icon_btn(self.btn_prev_page, "chevron_left", variant="icon")
        self.btn_prev_page.clicked.connect(lambda: self.step_page(-1))
        self.lbl_page_pos = QLabel("0 / 0")
        self.lbl_page_pos.setObjectName("BadgePill")
        self.lbl_page_pos.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_page_pos.setMinimumWidth(56)
        self.btn_next_page = QPushButton()
        self.btn_next_page.setToolTip("다음 페이지 (Alt+→)")
        self._register_icon_btn(self.btn_next_page, "chevron_right", variant="icon")
        self.btn_next_page.clicked.connect(lambda: self.step_page(1))
        pager_row.addWidget(self.btn_prev_page)
        pager_row.addWidget(self.lbl_page_pos)
        pager_row.addWidget(self.btn_next_page)
        bar.addLayout(pager_row)
        self.btn_prev = self.btn_prev_page
        self.btn_next = self.btn_next_page
        self.lbl_page = self.lbl_page_pos

        cl.addWidget(canvas_bar)

        # 박스 편집 모드 컨텍스트 배너
        self.edit_banner = QFrame()
        self.edit_banner.setObjectName("EditBanner")
        ebl = QHBoxLayout(self.edit_banner)
        ebl.setContentsMargins(12, 6, 10, 6)
        ebl.setSpacing(8)
        self.hint = QLabel()
        self.hint.setWordWrap(False)
        btn_finish_edit = QPushButton("편집 완료 (B)")
        btn_finish_edit.setProperty("variant", "primary")
        btn_finish_edit.clicked.connect(lambda: self.act_edit.trigger())
        ebl.addWidget(self.hint, 1)
        ebl.addWidget(btn_finish_edit)
        self.edit_banner.hide()
        cl.addWidget(self.edit_banner)

        # 캔버스 스택 (빈 상태 온보딩 드롭존 <-> 이미지 뷰어)
        self.canvas_stack = QStackedWidget()

        empty_wrap = QWidget()
        ewl = QVBoxLayout(empty_wrap)
        ewl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_card = QFrame()
        self.drop_card.setObjectName("DropCard")
        self.drop_card.setFixedWidth(440)
        dcl = QVBoxLayout(self.drop_card)
        dcl.setContentsMargins(32, 34, 32, 30)
        dcl.setSpacing(12)
        dcl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lbl_drop_icon = QLabel()
        self.lbl_drop_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        dcl.addWidget(self.lbl_drop_icon)

        drop_title = QLabel("만화 이미지·폴더·ZIP을 끌어다 놓으세요")
        drop_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_title.setStyleSheet("font-size: 16px; font-weight: 700;")
        dcl.addWidget(drop_title)

        drop_sub = QLabel("PNG · JPG · WEBP · BMP 이미지, 이미지가 든 ZIP(CBZ), .mtproj 프로젝트 파일을 지원합니다.")
        drop_sub.setObjectName("MutedLabel")
        drop_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_sub.setWordWrap(True)
        dcl.addWidget(drop_sub)

        dcl.addSpacing(6)
        drop_btns = QHBoxLayout()
        drop_btns.setSpacing(8)
        self.btn_empty_add = QPushButton("이미지 추가")
        self._register_icon_btn(self.btn_empty_add, "image_add", variant="primary")
        self.btn_empty_add.clicked.connect(self.add_files)
        self.btn_empty_folder = QPushButton("폴더 열기")
        self._register_icon_btn(self.btn_empty_folder, "folder")
        self.btn_empty_folder.clicked.connect(self.add_folder)
        self.btn_empty_proj = QPushButton("프로젝트 열기")
        self._register_icon_btn(self.btn_empty_proj, "open")
        self.btn_empty_proj.clicked.connect(lambda: self.open_project())
        drop_btns.addWidget(self.btn_empty_add)
        drop_btns.addWidget(self.btn_empty_folder)
        drop_btns.addWidget(self.btn_empty_proj)
        dcl.addLayout(drop_btns)

        dcl.addSpacing(8)
        tip_lbl = QLabel("Space 원본/결과 전환 · Ctrl+휠 확대/축소 · B 박스 편집")
        tip_lbl.setObjectName("MutedLabel")
        tip_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        dcl.addWidget(tip_lbl)

        ewl.addWidget(self.drop_card)
        self.canvas_stack.addWidget(empty_wrap)

        self.view = ImageView()
        self.view.box_changed.connect(self.on_box_changed)
        self.view.box_selected.connect(self.on_box_selected)
        self.view.box_drawn.connect(self.on_box_drawn)
        self.view.zoom_changed.connect(self._on_zoom_changed)
        self.view.fit_mode_changed.connect(self._on_fit_mode_changed)
        self.canvas_stack.addWidget(self.view)

        cl.addWidget(self.canvas_stack, 1)
        self.main_split.addWidget(center)

        # ===== 우측: 3-탭 스튜디오 인스펙터 =====
        self.right_pane = QWidget()
        self.right_pane.setObjectName("RightPane")
        self.right_pane.setMinimumWidth(340)
        rl = QVBoxLayout(self.right_pane)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        self.inspector_tabs = QTabWidget()
        self.inspector_tabs.setObjectName("InspectorTabs")
        self.inspector_tabs.setDocumentMode(True)
        self.right_tabs = self.inspector_tabs

        # --- 탭 0: 번역문 편집기 ---
        tab_trans = QWidget()
        tl = QVBoxLayout(tab_trans)
        tl.setContentsMargins(10, 10, 10, 10)
        tl.setSpacing(8)

        search_row = QHBoxLayout()
        search_row.setSpacing(6)
        self.ed_table_search = QLineEdit()
        self.ed_table_search.setPlaceholderText("원문·번역 검색…")
        self.ed_table_search.setClearButtonEnabled(True)
        self.ed_table_search.textChanged.connect(self._apply_table_filter)
        self.btn_table_warn_only = QPushButton("경고만")
        self.btn_table_warn_only.setCheckable(True)
        self.btn_table_warn_only.setProperty("variant", "chip")
        self._register_icon_btn(self.btn_table_warn_only, "warning", variant="warning")
        self.btn_table_warn_only.toggled.connect(self._apply_table_filter)
        self.lbl_region_count = QLabel("0개")
        self.lbl_region_count.setObjectName("BadgePill")
        search_row.addWidget(self.ed_table_search, 1)
        search_row.addWidget(self.btn_table_warn_only)
        search_row.addWidget(self.lbl_region_count)
        tl.addLayout(search_row)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["#", "종류", "원문", "번역"])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(True)
        self.table.setShowGrid(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.table.setItemDelegateForColumn(1, KindDelegate(self.table))
        self.table.setItemDelegateForColumn(3, MultilineDelegate(self.table))
        self.table.itemChanged.connect(self.on_item_changed)
        self.table.itemSelectionChanged.connect(self.on_row_selected)
        tl.addWidget(self.table, 1)

        # 선택 항목 상세 편집 카드
        self.detail_card = QFrame()
        self.detail_card.setObjectName("DetailCard")
        dlay = QVBoxLayout(self.detail_card)
        dlay.setContentsMargins(10, 9, 10, 10)
        dlay.setSpacing(6)

        dh = QHBoxLayout()
        dh.setSpacing(6)
        self.lbl_detail_idx = QLabel("선택된 항목 없음")
        self.lbl_detail_idx.setObjectName("SectionTitle")
        self.cb_detail_kind = QComboBox()
        self.cb_detail_kind.addItems(list(KINDS.values()))
        self.cb_detail_kind.setFixedWidth(104)
        self.cb_detail_kind.setEnabled(False)
        self.cb_detail_kind.activated.connect(self._on_detail_kind_changed)
        self.btn_copy_orig = QPushButton("원문 복사")
        self.btn_copy_orig.setEnabled(False)
        self._register_icon_btn(self.btn_copy_orig, "copy", variant="ghost")
        self.btn_copy_orig.clicked.connect(self._copy_selected_orig)
        dh.addWidget(self.lbl_detail_idx)
        dh.addStretch()
        dh.addWidget(self.cb_detail_kind)
        dh.addWidget(self.btn_copy_orig)
        dlay.addLayout(dh)

        self.lbl_detail_warn = QLabel()
        self.lbl_detail_warn.setObjectName("WarnPill")
        self.lbl_detail_warn.setWordWrap(True)
        self.lbl_detail_warn.hide()
        dlay.addWidget(self.lbl_detail_warn)

        self.lbl_detail_orig = QLabel("표에서 항목을 선택하면 여기서 편하게 번역문을 수정할 수 있습니다.")
        self.lbl_detail_orig.setObjectName("MutedLabel")
        self.lbl_detail_orig.setWordWrap(True)
        self.lbl_detail_orig.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        dlay.addWidget(self.lbl_detail_orig)

        # 글 방향·기울기 (자동이 틀렸을 때 직접 조절)
        self.cb_detail_dir = QComboBox()
        for label, val in (("방향 자동", None), ("가로쓰기", False), ("세로쓰기", True)):
            self.cb_detail_dir.addItem(label, val)
        self.cb_detail_dir.setToolTip("자동: 아주 길쭉한 효과음·간판은 세로로 쓰는 편이 더 클 때 세로로 씁니다.")
        self.cb_detail_dir.activated.connect(self._on_detail_dir_changed)
        self.chk_detail_angle = QCheckBox("기울기 자동")
        self.chk_detail_angle.setToolTip("효과음·간판을 원문 글자의 기울기에 맞춰 돌립니다 (텍스트 감지 모델 필요).")
        self.chk_detail_angle.toggled.connect(self._on_detail_angle_auto)
        self.sp_detail_angle = QSpinBox()
        self.sp_detail_angle.setRange(-90, 90)
        self.sp_detail_angle.setSuffix("°")
        self.sp_detail_angle.setKeyboardTracking(False)
        self.sp_detail_angle.setToolTip("시계 방향이 +. 값을 바꾸면 자동이 꺼집니다.")
        self.sp_detail_angle.valueChanged.connect(self._on_detail_angle_changed)
        drow = QHBoxLayout()
        drow.addWidget(self.cb_detail_dir)
        drow.addStretch(1)
        drow.addWidget(self.chk_detail_angle)
        drow.addWidget(self.sp_detail_angle)
        dlay.addLayout(drow)
        self._sync_detail_layout(None)

        self.ed_detail_trans = QPlainTextEdit()
        self.ed_detail_trans.setPlaceholderText("번역문 입력… (자동으로 이미지에 반영됩니다)")
        self.ed_detail_trans.setFixedHeight(68)
        self.ed_detail_trans.setEnabled(False)
        self.ed_detail_trans.textChanged.connect(self._on_detail_trans_changed)
        dlay.addWidget(self.ed_detail_trans)
        tl.addWidget(self.detail_card)

        row_btns = QHBoxLayout()
        row_btns.setSpacing(6)
        self.btn_del = QPushButton("삭제 (Del)")
        self._register_icon_btn(self.btn_del, "trash", variant="danger")
        self.btn_del.clicked.connect(self.delete_region)
        self.btn_rerender = QPushButton("다시 그리기")
        self._register_icon_btn(self.btn_rerender, "refresh")
        self.btn_rerender.clicked.connect(self.rerender_current)
        row_btns.addWidget(self.btn_del)
        row_btns.addStretch()
        row_btns.addWidget(self.btn_rerender)
        tl.addLayout(row_btns)
        self.inspector_tabs.addTab(tab_trans, "번역문")

        # --- 탭 1: 설정 (스크롤 가능, 카드 그룹화) ---
        tab_settings_scroll = QScrollArea()
        tab_settings_scroll.setWidgetResizable(True)
        tab_settings_scroll.setFrameShape(QFrame.Shape.NoFrame)
        tab_settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        settings_container = QWidget()
        settings_container.setMinimumWidth(0)
        sl = QVBoxLayout(settings_container)
        sl.setContentsMargins(10, 10, 10, 14)
        sl.setSpacing(10)

        def _fit_combo(cb: QComboBox):
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(8)
            cb.setMinimumWidth(80)
            cb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        # 카드 1: AI 모델 & API
        c_api, c_api_lay = self._make_card("AI 모델 & API")
        form_api = QFormLayout()
        form_api.setSpacing(8)
        form_api.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form_api.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cb_engine = QComboBox()
        self.cb_engine.addItem("Gemini API (빠름 · 품질 우선)", "api")
        self.cb_engine.addItem(f"로컬 ({local_llm.LABEL} · 무료)", "local")
        _fit_combo(self.cb_engine)
        self.cb_engine.setToolTip(
            "Gemini API: 인터넷으로 번역. API 키와 크레딧이 필요합니다\n"
            "로컬: API 비용 없이 이 PC에서 번역 (한 장씩, 페이지당 약 15~20초)\n"
            "→ NVIDIA VRAM 8GB 이상, 남은 RAM 약 14GB, 디스크 약 16GB 필요. 위치 찾기는 '로컬 감지 모델'을 권장"
        )
        self.cb_engine.activated.connect(self.on_engine_changed)
        self.cb_engine.currentIndexChanged.connect(lambda *_: self._sync_engine_ui())
        form_api.addRow("번역 엔진", self.cb_engine)

        key_row = QHBoxLayout()
        key_row.setSpacing(4)
        self.ed_key = QLineEdit()
        self.ed_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_key.setPlaceholderText("비우면 GEMINI_API_KEY 환경변수")
        self.btn_eye = QPushButton()
        self.btn_eye.setCheckable(True)
        self.btn_eye.setFixedWidth(34)
        self.btn_eye.setToolTip("API 키 표시 / 숨기기")
        self._register_icon_btn(self.btn_eye, "eye", variant="icon")
        self.btn_eye.toggled.connect(self._on_eye_toggled)
        key_row.addWidget(self.ed_key, 1)
        key_row.addWidget(self.btn_eye)
        form_api.addRow("API 키", key_row)

        self.chk_remember = QCheckBox("이 PC에 API 키 기억하기")
        self.chk_remember.setToolTip(
            "Windows에서는 DPAPI로 현재 사용자 계정에 암호화해 저장합니다. 공용 PC에서는 GEMINI_API_KEY 환경변수를 권장합니다."
        )
        form_api.addRow("", self.chk_remember)

        key_help = QLabel('<a href="https://aistudio.google.com/apikey">API 키 발급받기 (Google AI Studio)</a>')
        key_help.setOpenExternalLinks(True)
        form_api.addRow("", key_help)

        self.cb_model = QComboBox()
        self.cb_model.setEditable(True)
        self.cb_model.addItems(MODEL_CHOICES)
        _fit_combo(self.cb_model)
        self.cb_model.currentTextChanged.connect(lambda *_: self._update_status_pills())
        form_api.addRow("모델", self.cb_model)

        self.cb_thinking = QComboBox()
        for key, label in THINKING_LEVELS.items():
            self.cb_thinking.addItem(label, key)
        _fit_combo(self.cb_thinking)
        self.cb_thinking.setToolTip(
            "Gemini 사고(Thinking) 강도. 사고 토큰도 출력 비용에 합산됩니다.\n"
            "만화 번역은 '낮음' 또는 '최소'를 권장하며, 미지원 모델은 자동으로 기본값으로 재시도합니다."
        )
        form_api.addRow("사고 강도", self.cb_thinking)

        self.cb_tier = QComboBox()
        for key, label in SERVICE_TIERS.items():
            self.cb_tier.addItem(label, key)
        _fit_combo(self.cb_tier)
        self.cb_tier.setToolTip(
            "API 서비스 티어.\n"
            "· 표준: 몇 초 내 응답\n"
            "· Flex: 표준 대비 50% 할인 (문맥·자동 용어집·차단 폴백 유지, 혼잡 시 수 분~15분 지연 가능)"
        )
        self.cb_tier.currentIndexChanged.connect(lambda *_: self._update_status_pills())
        form_api.addRow("요금 티어", self.cb_tier)
        self.form_api = form_api
        c_api_lay.addLayout(form_api)
        sl.addWidget(c_api)

        # 카드 2: 번역 & 감지 엔진
        c_eng, c_eng_lay = self._make_card("번역 & 감지 엔진")
        form_eng = QFormLayout()
        form_eng.setSpacing(8)
        form_eng.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form_eng.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cb_mode = QComboBox()
        for key, label in MODES.items():
            self.cb_mode.addItem(label, key)
        _fit_combo(self.cb_mode)
        self.cb_mode.setToolTip(
            "자동: 페이지를 통째로 보내 문맥까지 보고 번역, 안전 필터에 막히면 말풍선만 잘라서 재시도\n"
            "텍스트만: 그림은 보내지 않고 글자 부분만 잘라서 전송 (효과음은 번역 안 됨)"
        )
        form_eng.addRow("전송 방식", self.cb_mode)

        self.cb_dir = QComboBox()
        self.cb_dir.addItem("오른쪽 → 왼쪽 (일본 만화)", "rtl")
        self.cb_dir.addItem("왼쪽 → 오른쪽 (웹툰·영미·중국)", "ltr")
        _fit_combo(self.cb_dir)
        form_eng.addRow("읽기 방향", self.cb_dir)

        self.cb_detector = QComboBox()
        self.cb_detector.addItem("Gemini가 찾기 (설치 불필요)", "gemini")
        self.cb_detector.addItem(
            f"로컬 감지 모델 (더 정확 · {sum(models.MODELS[k]['size_mb'] for k in models.LOCAL_DETECTOR_KEYS)}MB)",
            "local",
        )
        _fit_combo(self.cb_detector)
        self.cb_detector.setToolTip(
            "로컬 감지 모델: 글자 위치와 글자 픽셀을 PC에서 정확히 찾고, Gemini는 번호 붙은 박스를 보고 번역만 함\n"
            "→ 박스 어긋남이 줄고 원문이 더 깔끔하게 지워짐. 텍스트만 모드에서도 그림 위 글자를 찾음"
        )
        self.cb_detector.activated.connect(self.on_detector_changed)
        form_eng.addRow("위치 찾기", self.cb_detector)

        self.chk_lama = QCheckBox(f"LaMa로 그림 위 글자 지우기 ({models.MODELS['lama']['size_mb']}MB)")
        self.chk_lama.setToolTip("효과음·그림 위 글자를 지운 자리를 AI로 자연스럽게 복원 (말풍선은 원래대로 배경색 채움)")
        self.chk_lama.toggled.connect(self.on_lama_toggled)
        form_eng.addRow("", self.chk_lama)

        self.cb_device = QComboBox()
        self.cb_device.addItem(f"자동 ({models.active_device_label()})", "auto")
        self.cb_device.addItem("CPU만 사용", "cpu")
        _fit_combo(self.cb_device)
        self.cb_device.setToolTip(
            "로컬 감지 모델과 LaMa에 사용할 가속 장치.\n"
            "DirectML(Windows GPU) 또는 CUDA가 설치되어 있으면 자동 가속하며, 오류 시 CPU로 자동 대체합니다."
        )
        self.cb_device.activated.connect(self.on_device_changed)
        form_eng.addRow("가속 장치", self.cb_device)

        self.sp_workers = QSpinBox()
        self.sp_workers.setRange(1, 6)
        self.sp_workers.setValue(2)
        self.sp_workers.setSuffix(" 페이지씩")
        self.sp_workers.setToolTip(
            "여러 페이지를 동시에 번역합니다. 무료 API는 분당 요청 수 제한이 있어 2~3이 적당 (초과 시 자동으로 기다렸다 재시도)\n"
            "동시에 돌리면 '앞 페이지 문맥'은 이미 끝난 가장 가까운 앞 페이지를 사용합니다"
        )
        form_eng.addRow("동시 번역", self.sp_workers)

        self.chk_sfx = QCheckBox("효과음(그림 위 글자)도 번역")
        form_eng.addRow("", self.chk_sfx)

        self.chk_context = QCheckBox("앞 페이지 대사를 문맥으로 함께 보내기")
        self.chk_context.setChecked(True)
        form_eng.addRow("", self.chk_context)
        c_eng_lay.addLayout(form_eng)
        sl.addWidget(c_eng)

        # 카드 3: 식자 & 폰트
        c_font, c_font_lay = self._make_card("식자 & 폰트")
        form_font = QFormLayout()
        form_font.setSpacing(8)
        form_font.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form_font.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        font_row = QHBoxLayout()
        font_row.setSpacing(4)
        self.ed_font = QLineEdit()
        self.ed_font.setPlaceholderText("자동 (fonts 폴더 → 맑은 고딕)")
        self.ed_font.setClearButtonEnabled(True)
        self.ed_font.editingFinished.connect(self._on_font_edited)
        btn_font = QPushButton("찾기")
        btn_font.setFixedWidth(48)
        btn_font.clicked.connect(lambda: self._pick_font_into(self.ed_font))
        font_row.addWidget(self.ed_font, 1)
        font_row.addWidget(btn_font)
        form_font.addRow("대사 폰트", font_row)

        fn_row = QHBoxLayout()
        fn_row.setSpacing(4)
        self.ed_font_narration = QLineEdit()
        self.ed_font_narration.setPlaceholderText("비우면 대사 폰트 사용")
        self.ed_font_narration.setClearButtonEnabled(True)
        self.ed_font_narration.editingFinished.connect(self._on_font_edited)
        btn_fn = QPushButton("찾기")
        btn_fn.setFixedWidth(48)
        btn_fn.clicked.connect(lambda: self._pick_font_into(self.ed_font_narration))
        fn_row.addWidget(self.ed_font_narration, 1)
        fn_row.addWidget(btn_fn)
        form_font.addRow("나레이션 폰트", fn_row)

        fs_row = QHBoxLayout()
        fs_row.setSpacing(4)
        self.ed_font_sfx = QLineEdit()
        self.ed_font_sfx.setPlaceholderText("비우면 대사 폰트 사용")
        self.ed_font_sfx.setClearButtonEnabled(True)
        self.ed_font_sfx.editingFinished.connect(self._on_font_edited)
        btn_fs = QPushButton("찾기")
        btn_fs.setFixedWidth(48)
        btn_fs.clicked.connect(lambda: self._pick_font_into(self.ed_font_sfx))
        fs_row.addWidget(self.ed_font_sfx, 1)
        fs_row.addWidget(btn_fs)
        form_font.addRow("효과음 폰트", fs_row)
        c_font_lay.addLayout(form_font)
        sl.addWidget(c_font)

        sl.addStretch()
        tab_settings_scroll.setWidget(settings_container)
        self.inspector_tabs.addTab(tab_settings_scroll, "설정")

        # --- 탭 2: 용어집 ---
        tab_gloss = QWidget()
        gl = QVBoxLayout(tab_gloss)
        gl.setContentsMargins(10, 10, 10, 10)
        gl.setSpacing(10)

        c_ug, c_ug_lay = self._make_card(
            "수동 용어집 (우선 적용)",
            "등장인물·기술명·말투 지침을 적으면 모든 페이지 번역에 최우선 반영됩니다.",
        )
        self.ed_glossary = QPlainTextEdit()
        self.ed_glossary.setPlaceholderText("예)\nルフィ = 루피\n주인공은 반말, 선생님은 존댓말")
        self.ed_glossary.textChanged.connect(self.mark_dirty)
        c_ug_lay.addWidget(self.ed_glossary, 1)
        gl.addWidget(c_ug, 1)

        c_ag, c_ag_lay = self._make_card("자동 수집 고유명사")
        auto_top = QHBoxLayout()
        auto_top.setSpacing(6)
        self.chk_names = QCheckBox("고유명사 자동 수집 → 다음 페이지에 적용")
        self.chk_names.setChecked(True)
        auto_top.addWidget(self.chk_names, 1)
        c_ag_lay.addLayout(auto_top)

        self.ed_auto = QPlainTextEdit()
        self.ed_auto.setPlaceholderText("번역하면서 등장인물·지명 등이 '원문 = 번역' 형태로 쌓입니다.\n틀린 건 고치거나 지우세요.")
        self.ed_auto.textChanged.connect(self.mark_dirty)
        c_ag_lay.addWidget(self.ed_auto, 1)

        auto_btns = QHBoxLayout()
        btn_promote = QPushButton("수동 용어집으로 합치기")
        btn_promote.setProperty("variant", "ghost")
        btn_promote.clicked.connect(self._promote_auto_glossary)
        btn_clear_auto = QPushButton("자동 용어 비우기")
        btn_clear_auto.setProperty("variant", "ghost")
        btn_clear_auto.clicked.connect(lambda: self.ed_auto.clear())
        auto_btns.addWidget(btn_promote)
        auto_btns.addStretch()
        auto_btns.addWidget(btn_clear_auto)
        c_ag_lay.addLayout(auto_btns)
        gl.addWidget(c_ag, 1)

        self.inspector_tabs.addTab(tab_gloss, "용어집")

        rl.addWidget(self.inspector_tabs, 1)
        self.main_split.addWidget(self.right_pane)

        self.main_split.setSizes([240, 880, 440])
        self.main_split.setStretchFactor(1, 1)
        self.setCentralWidget(self.main_split)

        # 위젯 범위 단축키 (텍스트 입력 방해 방지)
        self._shortcuts: list[QShortcut] = []
        for w in (self.view, self.page_list, self.btn_orig, self.btn_split, self.btn_res):
            sc = QShortcut(QKeySequence(Qt.Key.Key_Space), w, context=Qt.ShortcutContext.WidgetShortcut)
            sc.activated.connect(self.toggle_view)
            self._shortcuts.append(sc)
        for w in (self.view, self.page_list, self.table, self.btn_orig, self.btn_split, self.btn_res):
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
        self.progress.setMaximumWidth(220)
        self.progress.hide()

        self.lbl_status_usage = QLabel("")
        self.lbl_status_usage.setObjectName("StatusPill")
        self.lbl_status_usage.hide()

        self.lbl_status_model = QLabel("")
        self.lbl_status_model.setObjectName("StatusPill")

        self.lbl_status_img = QLabel("이미지 없음")
        self.lbl_status_img.setObjectName("StatusPill")

        sb = self.statusBar()
        sb.addPermanentWidget(self.progress)
        sb.addPermanentWidget(self.lbl_status_usage)
        sb.addPermanentWidget(self.lbl_status_model)
        sb.addPermanentWidget(self.lbl_status_img)
        sb.showMessage("이미지나 ZIP을 창에 끌어다 놓거나 [이미지 추가]를 누르세요.")

    # ===== 테마 & 패널 토글 ==================================================
    def set_theme(self, theme: str):
        self._theme = "light" if theme == "light" else "dark"
        self.apply_theme(self._theme)
        self.settings.setValue("theme", self._theme)

    def toggle_theme(self):
        self.set_theme("light" if self._theme == "dark" else "dark")

    def apply_theme(self, theme: str):
        t = ui_style.get_tokens(theme)
        app = QApplication.instance()
        if app is not None:
            app.setPalette(ui_style.build_palette(theme))
            app.setStyleSheet(ui_style.build_stylesheet(theme))
        else:
            self.setPalette(ui_style.build_palette(theme))
            self.setStyleSheet(ui_style.build_stylesheet(theme))
        ui_style.apply_windows_titlebar_theme(self, dark=(theme == "dark"))
        self.view.set_canvas_theme(theme)

        self.act_theme_dark.setChecked(theme == "dark")
        self.act_theme_light.setChecked(theme == "light")

        # 툴바 액션 및 버튼 아이콘을 테마 색상에 맞춰 갱신
        for act, icon_name, variant in self._tb_actions:
            color = "#FFFFFF" if variant in ("primary", "success") else (t["danger"] if variant == "danger" else t["text"])
            act.setIcon(ui_style.make_icon(icon_name, color, 15))
        for btn, icon_name, variant in self._themed_buttons:
            actual_icon = ("sun" if theme == "dark" else "moon") if btn is self.btn_theme_toggle else icon_name
            if btn is self.btn_eye:
                actual_icon = "eye_off" if btn.isChecked() else "eye"
            if btn in (self.btn_fit_width, self.btn_fit_height, self.btn_fit_page):
                color = "#FFFFFF" if (btn.isChecked() and btn.isEnabled()) else (t["text_secondary"] if btn.isEnabled() else t["text_muted"])
            elif variant == "warning":
                color = t["warning"]
            else:
                color = "#FFFFFF" if variant in ("primary", "success") else (t["danger"] if variant == "danger" else t["text"])
            btn.setIcon(ui_style.make_icon(actual_icon, color, 15))

        self.lbl_drop_icon.setPixmap(ui_style.make_icon("upload_box", t["accent"], 44).pixmap(44, 44))
        for i in range(len(self.pages)):
            self._update_list_item(i)
        self._refresh_table_theme_colors()

    def _toggle_left_pane(self):
        self.left_pane.setVisible(self.act_toggle_left.isChecked())

    def _toggle_right_pane(self):
        self.right_pane.setVisible(self.act_toggle_right.isChecked())

    def _on_eye_toggled(self, on: bool):
        self.ed_key.setEchoMode(QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password)
        t = ui_style.get_tokens(self._theme)
        self.btn_eye.setIcon(ui_style.make_icon("eye_off" if on else "eye", t["text"], 15))

    def _on_zoom_changed(self, scale: float):
        pct = max(1, round(scale * 100))
        self.btn_zoom_pct.setText(f"{pct}%")
        self._update_status_pills()

    def _refresh_fit_icons(self):
        t = ui_style.get_tokens(self._theme)
        for btn, icon_name in (
            (self.btn_fit_width, "fit_width"),
            (self.btn_fit_height, "fit_height"),
            (self.btn_fit_page, "fit_page"),
        ):
            color = "#FFFFFF" if (btn.isChecked() and btn.isEnabled()) else (t["text_secondary"] if btn.isEnabled() else t["text_muted"])
            btn.setIcon(ui_style.make_icon(icon_name, color, 15))

    def _on_fit_mode_changed(self, mode: str):
        self.btn_fit_width.setChecked(mode == "width")
        self.btn_fit_height.setChecked(mode == "height")
        self.btn_fit_page.setChecked(mode == "page")
        self._refresh_fit_icons()

    def _update_status_pills(self):
        dev_label = models.active_device_label()
        if self._local_engine():
            self.lbl_status_model.setText(f"로컬 {local_llm.LABEL} · {dev_label}")
        else:
            model_name = self.cb_model.currentText().strip() or DEFAULT_MODEL
            tier_label = "Flex" if self.cb_tier.currentData() == "flex" else "표준"
            self.lbl_status_model.setText(f"{model_name} · {tier_label} · {dev_label}")

        page = self.page()
        if page is not None:
            w, h = page.size
            pct = max(1, round(self.view.current_zoom() * 100))
            self.lbl_status_img.setText(f"{w}×{h} px · {pct}%")
        else:
            self.lbl_status_img.setText("이미지 없음")

    def _update_page_summary(self):
        total = len(self.pages)
        active = [p for p in self.pages if not p.excluded]
        n_ex = total - len(active)
        done = sum(1 for p in active if p.status == Page.DONE)
        warns = sum(sum(1 for r in p.regions if r.warn) for p in active)
        fails = sum(1 for p in active if p.status == Page.FAILED)
        if total == 0:
            self.lbl_page_summary.setText("0장")
            self.lbl_page_pos.setText("0 / 0")
        else:
            self.lbl_page_summary.setText(f"{done} / {len(active)} 완료")
            self.lbl_page_summary.setToolTip(f"작업에서 제외한 {n_ex}장은 세지 않음" if n_ex else "")
            cur_num = self.current + 1 if 0 <= self.current < total else 0
            self.lbl_page_pos.setText(f"{cur_num} / {total}")
        issues = warns + fails
        if issues > 0:
            self.lbl_page_warns.setText(f"주의 {issues}")
            self.lbl_page_warns.show()
        else:
            self.lbl_page_warns.hide()
        self.canvas_stack.setCurrentIndex(1 if total > 0 else 0)

    def _set_page_filter(self, key: str):
        self._page_filter = key
        self._apply_page_filter()

    def _apply_page_filter(self):
        for i, p in enumerate(self.pages):
            item = self.page_list.item(i)
            if item is None:
                continue
            if self._page_filter == "all":
                show = True
            elif p.excluded:
                show = False
            elif self._page_filter == "wait":
                show = p.status in (Page.WAIT, Page.RUNNING, Page.SCANNED)
            elif self._page_filter == "done":
                show = p.status == Page.DONE
            else:  # issue
                show = p.status == Page.FAILED or any(r.warn for r in p.regions)
            item.setHidden(not show)

    def step_page(self, delta: int):
        if not self.pages:
            return
        idx = self.current + delta
        while 0 <= idx < len(self.pages):
            it = self.page_list.item(idx)
            if it is not None and not it.isHidden():
                self._go_row(idx)
                return
            idx += 1 if delta > 0 else -1

    def goto_page(self, step: int):
        self.step_page(step)

    def _promote_auto_glossary(self):
        auto_text = self.ed_auto.toPlainText().strip()
        if not auto_text:
            return
        user_map = parse_glossary(self.ed_glossary.toPlainText())
        auto_map = parse_glossary(auto_text)
        added = [f"{k} = {v}" for k, v in auto_map.items() if k not in user_map]
        if added:
            cur = self.ed_glossary.toPlainText().rstrip()
            self.ed_glossary.setPlainText((cur + "\n" if cur else "") + "\n".join(added))
            self.statusBar().showMessage(f"자동 용어 {len(added)}개를 수동 용어집에 합쳤습니다.", 4000)

    def _update_hint(self):
        if self.act_edit.isChecked():
            self.hint.setText("박스 편집 모드  ·  빈 곳 드래그: 새 박스  ·  박스 드래그: 이동  ·  모서리/가장자리: 크기 조절  ·  Del: 삭제  ·  휠클릭: 이동")
            self.edit_banner.show()
        else:
            self.hint.setText("Space: 원본/결과 전환 · Ctrl+휠: 확대 · B: 박스 편집")
            self.edit_banner.hide()

    # ===== 설정 =============================================================
    def _load_settings(self):
        s = self.settings
        theme = s.value("theme", "dark")
        self._theme = "light" if theme == "light" else "dark"
        fit_mode = s.value("view_fit_mode", "height")
        if fit_mode not in ("width", "height", "page"):
            fit_mode = "height"
        self.view._last_fit_mode = fit_mode
        self.view.fit_mode = fit_mode
        self._on_fit_mode_changed(fit_mode)

        engine = s.value("engine", "api")
        self.cb_engine.setCurrentIndex(1 if engine == "local" and local_llm.is_ready() else 0)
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
        s.setValue("theme", self._theme)
        s.setValue("view_fit_mode", self.view._last_fit_mode)
        s.setValue("engine", self.cb_engine.currentData())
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
        self.export_meta = {}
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
            "export": self.export_meta,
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
                    "member": p.member,
                    "status": p.status if p.status in (Page.DONE, Page.FAILED, Page.SCANNED) else Page.WAIT,
                    "error": p.error,
                    "excluded": p.excluded,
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
                page = Page(src, pd.get("member"))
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
            page.excluded = bool(pd.get("excluded", False))
            self._append_page(page)
        self.ed_glossary.setPlainText(data.get("glossary", ""))
        self.ed_auto.setPlainText(data.get("auto_glossary", ""))
        exp = data.get("export")
        self.export_meta = exp if isinstance(exp, dict) else {}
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
            self._go_row(0)
        self._update_buttons()
        if missing:
            QMessageBox.warning(self, "이미지 없음", "찾을 수 없는 이미지가 있어 빠졌습니다:\n" + "\n".join(missing[:20]))

    def closeEvent(self, e):
        if not self._confirm_discard():
            e.ignore()
            return
        self._upd_timer.stop()
        self.rerender_timer.stop()
        self.prefetch_timer.stop()
        self._render_pending = None
        for w in (self.worker, self.dl_worker, self.upd_dl_worker, self.export_worker, self.thumb_worker):
            if w and w.isRunning():
                w.stop()
        if self._busy():
            local_llm.stop()  # 로컬 번역 중이면 응답을 기다리지 않고 끊는다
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
            self.prefetch_worker,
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
        local_llm.stop()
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
        zips: list[str] = []
        for p in paths:
            pp = Path(p)
            if pp.is_dir():
                files += [str(f) for f in pp.iterdir() if f.suffix.lower() in IMG_EXT]
            elif pp.suffix.lower() == PROJECT_EXT:
                self.open_project(str(pp))
                return
            elif pp.suffix.lower() in IMG_EXT:
                files.append(str(pp))
            elif pp.suffix.lower() in ZIP_EXT:
                zips.append(str(pp))
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            added_pages, problems = self._add_sources(files, zips)
        finally:
            QApplication.restoreOverrideCursor()
        if added_pages:
            self.mark_dirty()
            self.statusBar().showMessage(f"{len(added_pages)}장 추가 (총 {len(self.pages)}장)")
            self._enqueue_thumbs(added_pages)
            if self.current < 0:
                self._go_row(0)
        self._update_buttons()
        if problems:
            more = f"\n…외 {len(problems) - 10}개" if len(problems) > 10 else ""
            QMessageBox.warning(self, "열 수 없는 파일", "\n".join(problems[:10]) + more)

    def _add_sources(self, files: list[str], zips: list[str]) -> tuple[list[Page], list[str]]:
        """이미지 파일과 ZIP 안의 이미지를 페이지로 추가. (추가한 페이지, 열지 못한 이유들)"""
        problems: list[str] = []
        sources: list[tuple[str, str | None]] = [(str(Path(f).resolve()), None) for f in sorted(files, key=natural_key)]
        for z in sorted(zips, key=natural_key):  # ZIP끼리 페이지가 섞이지 않게 하나씩 이어 붙인다
            try:
                members = zip_images(z)
                if not members:
                    raise ValueError("안에 이미지가 없습니다")
                sources += [(str(Path(z).resolve()), m) for m in members]
            except zipfile.BadZipFile:
                problems.append(f"{Path(z).name}: ZIP 파일이 손상되었습니다")
            except Exception as e:
                problems.append(f"{Path(z).name}: {e}")
        existing = {(str(Path(pg.path).resolve()), pg.member) for pg in self.pages}
        added: list[Page] = []
        for src in sources:
            if src in existing:
                continue
            try:
                pg = Page(*src)
            except Exception as e:
                problems.append(f"{Path(src[0]).name}{' › ' + src[1] if src[1] else ''}: {e}")
                continue
            self._append_page(pg)
            existing.add(src)
            added.append(pg)
        return added, problems

    def add_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "만화 이미지·ZIP 선택",
            self.settings.value("last_dir", ""),
            "이미지·ZIP (*.png *.jpg *.jpeg *.webp *.bmp *.zip *.cbz)",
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
        self._update_page_summary()
        self._update_status_pills()
        self._update_buttons()

    def _go_row(self, row: int):
        """그 페이지로 이동하고 그 페이지만 선택"""
        self.page_list.setCurrentRow(row, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    def _selected_rows(self) -> list[int]:
        """페이지 목록에서 고른 행 (필터로 숨겨진 것은 제외). 고른 것이 없으면 현재 페이지"""
        rows = [i for i in range(len(self.pages)) if self.page_list.item(i).isSelected() and not self.page_list.item(i).isHidden()]
        return rows or ([self.current] if self.page() is not None else [])

    def set_excluded(self, rows: list[int], excluded: bool):
        """전체 번역·박스 찾기 대상에서 빼거나 다시 넣는다"""
        rows = [i for i in rows if 0 <= i < len(self.pages) and self.pages[i].excluded != excluded]
        if self._busy() or not rows:
            return
        for i in rows:
            self.pages[i].excluded = excluded
            self._update_list_item(i)
        self.mark_dirty()
        self._update_buttons()
        self.statusBar().showMessage(f"{len(rows)}장 {'작업에서 제외' if excluded else '제외 해제'}", 4000)

    def _page_menu(self, row: int) -> QMenu:
        rows = self._selected_rows()
        if row not in rows:
            rows = [row]
        many = len(rows) > 1
        who = f"선택한 {len(rows)}장" if many else "이 페이지"
        only = "만" if many else ""
        busy = self._busy()
        menu = QMenu(self)
        menu.setToolTipsVisible(True)

        def add(text, fn, enabled=True, tip=""):
            act = menu.addAction(text)
            act.setEnabled(not busy and enabled)
            act.setToolTip(tip)
            act.triggered.connect(lambda *_: fn())

        add(f"{who}{only} 번역", lambda: self.start_translate(all_pages=False, rows=rows))
        add(f"{who}{only} 박스 찾기", lambda: self.start_scan(all_pages=False, rows=rows))
        menu.addSeparator()
        if any(not self.pages[i].excluded for i in rows):
            add(
                f"{who} 작업에서 제외",
                lambda: self.set_excluded(rows, True),
                tip="전체 번역·박스 찾기·박스 기준 번역에서 건너뜁니다. 내보낼 때는 원본 이미지가 그대로 들어갑니다.",
            )
        if any(self.pages[i].excluded for i in rows):
            add(f"{who} 제외 해제", lambda: self.set_excluded(rows, False))
        menu.addSeparator()
        add("위로 이동", lambda: self.move_page(row, -1), not many and row > 0)
        add("아래로 이동", lambda: self.move_page(row, 1), not many and row < len(self.pages) - 1)
        add(f"{who} 제거", lambda: self.remove_pages(rows))
        return menu

    def _on_page_list_menu(self, pos):
        item = self.page_list.itemAt(pos)
        if item is not None:
            self._page_menu(self.page_list.row(item)).exec(self.page_list.mapToGlobal(pos))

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
        self._go_row(new_row)
        self.page_list.blockSignals(False)
        for i in range(min(row, new_row), max(row, new_row) + 1):
            self._update_list_item(i)
        self.current = new_row
        self.mark_dirty()
        self._update_buttons()

    def remove_page(self, row: int):
        self.remove_pages([row])

    def remove_pages(self, rows: list[int]):
        rows = sorted({i for i in rows if 0 <= i < len(self.pages)}, reverse=True)
        if self._busy() or not rows:
            return
        if len(rows) > 1 and QMessageBox.question(
            self, "페이지 제거", f"선택한 {len(rows)}장을 목록에서 뺄까요? (원본 파일은 지워지지 않습니다)"
        ) != QMessageBox.StandardButton.Yes:
            return
        self.page_list.blockSignals(True)
        for row in rows:
            page = self.pages.pop(row)
            page._pinned = False
            page.release_memory()
            with Page._lru_lock:
                Page._image_lru.pop(id(page), None)
            self.page_list.takeItem(row)
        new_row = min(rows[-1], len(self.pages) - 1) if self.pages else -1
        if new_row >= 0:
            self._go_row(new_row)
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
            t = ui_style.get_tokens(self._theme)
            self.drop_card.setStyleSheet(
                f"QFrame#DropCard {{ background-color: {t['accent_soft']}; border: 2px dashed {t['accent']}; border-radius: 14px; }}"
            )

    def dragLeaveEvent(self, e):
        self.drop_card.setStyleSheet("")
        super().dragLeaveEvent(e)

    def dropEvent(self, e):
        self.drop_card.setStyleSheet("")
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls()])

    def _update_list_item(self, idx: int):
        page = self.pages[idx]
        item = self.page_list.item(idx)
        if item is None:
            return
        mark = {Page.WAIT: "○", Page.RUNNING: "◌", Page.DONE: "✓", Page.FAILED: "✗", Page.SCANNED: "□"}.get(page.status, "○")
        extra = f" · {len(page.regions)}개" if page.regions else ""
        n_warn = sum(1 for r in page.regions if r.warn)
        if n_warn:
            extra += f" · 주의 {n_warn}"
        excluded = page.excluded and page.status != Page.RUNNING
        state = "⊘ 제외" if excluded else f"{mark} {page.status}"
        item.setText(f"{idx + 1}. {page.name}\n{state}{extra}")
        tip = "작업에서 제외됨: 전체 번역·박스 찾기에서 건너뛰고, 내보낼 때는 원본 그대로 저장\n" if excluded else ""
        item.setToolTip(tip + (page.error or page.source_label))
        t = ui_style.get_tokens(self._theme)
        color_hex = {
            Page.DONE: t["success"],
            Page.FAILED: t["danger"],
            Page.RUNNING: t["accent"],
            Page.SCANNED: t["accent"],
        }.get(page.status, t["text"])
        if excluded:
            color_hex = t["text_muted"]
        item.setForeground(QColor(color_hex))
        self._apply_page_filter()
        self._update_page_summary()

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
        self._update_page_summary()
        self._update_status_pills()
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
                for r, (g, w, col, ang) in zip(page.regions, meta):
                    r.auto_angle = ang
                    r.glyph_size = g
                    r.warn = w
                    r.text_color = list(col) if col is not None else None
            if new_cache is not None:
                page.cache = new_cache
            page.result = pil_img
            self.statusBar().showMessage(f"그리기 완료: {page.name}", 2500)
        if page is not self.page():
            return
        if mode == "render" and 0 <= self._selected_row() < len(page.regions):  # 새로 잰 자동 기울기 표시
            self._sync_detail_layout(page.regions[self._selected_row()], not self._busy())
        if self.act_edit.isChecked():
            if mode == "load":
                self.view.set_compare_mode(False)
                self.view.set_qimage(qimg, keep_view=keep_view)
                self.view.show_boxes(page.regions, self._selected_row())
            return
        if self.btn_orig.isChecked() and mode == "render":
            return
        self._refresh_warn_marks()
        split_on = self.btn_split.isChecked() and page.has_output and mode == "render" and page._image is not None
        self.view.compare_mode = split_on
        orig_qimg = pil_to_qimage(page._image) if split_on else None
        self.view.set_qimage(qimg, keep_view=keep_view, orig_qimg=orig_qimg)
        self._update_status_pills()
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
                return
        self.prefetch_timer.start()

    def _prefetch_target(self) -> Page | None:
        """지금 페이지 바로 다음(없으면 이전) 페이지 중 결과가 있는데 아직 안 그려진 것"""
        if self.current < 0:
            return None
        for idx in (self.current + 1, self.current - 1):
            if 0 <= idx < len(self.pages):
                p = self.pages[idx]
                if p.has_output and p.result is None and p.regions and p.status != Page.RUNNING:
                    return p
        return None

    def _start_prefetch(self):
        if self._busy() or self.act_edit.isChecked():
            return
        if self.render_worker is not None and self.render_worker.isRunning():
            self.prefetch_timer.start()
            return
        if self.prefetch_worker is not None and self.prefetch_worker.isRunning():
            return
        page = self._prefetch_target()
        if page is None:
            return
        w = RenderWorker(
            -1,
            page,
            do_render=True,
            keep_view=True,
            font_path=self.ed_font.text() or None,
            use_lama=self.chk_lama.isChecked(),
            font_map=self._font_map() or None,
        )
        snap = [r.to_dict() for r in page.regions]
        w.done.connect(lambda _g, pg, mode, img, _q, meta, cache, _k, snap=snap: self._on_prefetch_done(pg, mode, img, meta, cache, snap))
        self.prefetch_worker = w
        w.start()

    def _on_prefetch_done(self, page: Page, mode: str, pil_img, meta, new_cache, snap: list):
        if mode != "render" or page not in self.pages or page.result is not None:
            return
        if [r.to_dict() for r in page.regions] != snap:  # 그리는 동안 박스·번역이 바뀜
            return
        if meta is not None and len(meta) == len(page.regions):
            for r, (g, w, col, ang) in zip(page.regions, meta):
                r.auto_angle = ang
                r.glyph_size = g
                r.warn = w
                r.text_color = list(col) if col is not None else None
        if new_cache is not None:
            page.cache = new_cache
        page.result = pil_img
        if page is self.page() and not self.act_edit.isChecked():
            self.refresh_view(keep_view=True)  # 기다리던 페이지면 바로 표시

    def refresh_view(self, keep_view: bool = False):
        page = self.page()
        if not page:
            self._render_gen += 1
            self._render_pending = None
            self.view.set_compare_mode(False)
            self.view.set_image(None)
            self._update_status_pills()
            return
        if self.act_edit.isChecked() or page.status == Page.SCANNED:
            # 편집 중·1차 스캔 직후에는 원문 위치가 보이도록 원본 위에 박스 표시
            self.view.set_compare_mode(False)
            if page._image is not None:
                self._render_gen += 1
                self._render_pending = None
                self.view.set_image(page._image, keep_view=keep_view)
                self.view.show_boxes(page.regions, self._selected_row())
            else:
                self.view.clear_boxes()
                if page.thumb is not None:
                    self.view.set_image(page.thumb, keep_view=False)
                self._request_view_load(page, do_render=False, keep_view=keep_view)
            self._update_status_pills()
            return
        self.view.clear_boxes()
        wants_result = (self.btn_res.isChecked() or self.btn_split.isChecked()) and page.has_output
        if wants_result:
            split_on = self.btn_split.isChecked()
            if page.result is not None:
                self._render_gen += 1
                self._render_pending = None
                self._refresh_warn_marks()
                orig_img = page.image if split_on else None
                self.view.compare_mode = split_on
                self.view.set_image(page.result, keep_view=keep_view, orig_img=orig_img)
                self._update_status_pills()
                self.on_row_selected()
                self.prefetch_timer.start()
            else:
                self.view.set_compare_mode(False)
                if page._image is not None:
                    self.view.set_image(page._image, keep_view=keep_view)
                elif page.thumb is not None:
                    self.view.set_image(page.thumb, keep_view=False)
                self._request_view_load(page, do_render=True, keep_view=keep_view)
            return
        self.view.set_compare_mode(False)
        if page._image is not None:
            self._render_gen += 1
            self._render_pending = None
            self._refresh_warn_marks()
            self.view.set_image(page._image, keep_view=keep_view)
            self._update_status_pills()
            self.on_row_selected()
        else:
            if page.thumb is not None:
                self.view.set_image(page.thumb, keep_view=False)
            self._request_view_load(page, do_render=False, keep_view=keep_view)

    def toggle_view(self):
        (self.btn_orig if not self.btn_orig.isChecked() else self.btn_res).setChecked(True)
        self.refresh_view(keep_view=True)

    def toggle_edit_mode(self):
        on = self.act_edit.isChecked()
        self.view.set_edit_mode(on)
        self.btn_orig.setEnabled(not on)
        self.btn_split.setEnabled(not on and bool(self.page() and self.page().has_output))
        self.btn_res.setEnabled(not on)
        self._update_hint()
        if not on:
            self.btn_res.setChecked(True)
        self.refresh_view(keep_view=True)

    # ===== 번역 표 ===========================================================
    def _empty_cell_bg(self) -> QColor:
        return QColor(ui_style.get_tokens(self._theme)["warning_soft"])

    def _warn_cell_bg(self) -> QColor:
        return QColor(ui_style.get_tokens(self._theme)["danger_soft"])

    def _refresh_table_theme_colors(self):
        page = self.page()
        if not page:
            return
        was = self._filling_table
        self._filling_table = True
        empty_bg = self._empty_cell_bg()
        for i, r in enumerate(page.regions[: self.table.rowCount()]):
            it_tr = self.table.item(i, 3)
            if it_tr is not None:
                it_tr.setBackground(QColor(0, 0, 0, 0) if r.translation.strip() else empty_bg)
            self._mark_warn_row(i, r)
        self._filling_table = was

    def _apply_table_filter(self, *_):
        page = self.page()
        q = self.ed_table_search.text().strip().lower()
        warn_only = self.btn_table_warn_only.isChecked()
        shown = 0
        total = len(page.regions) if page else 0
        for row in range(self.table.rowCount()):
            r = page.regions[row] if page and row < len(page.regions) else None
            hide = False
            if r is not None:
                if warn_only and not r.warn:
                    hide = True
                elif q and q not in r.original.lower() and q not in r.translation.lower() and q not in KINDS.get(r.kind, "").lower():
                    hide = True
            self.table.setRowHidden(row, hide)
            if not hide:
                shown += 1
        if total == 0:
            self.lbl_region_count.setText("0개")
        elif shown == total:
            self.lbl_region_count.setText(f"{total}개")
        else:
            self.lbl_region_count.setText(f"{shown}/{total}개")

    def _selected_row(self) -> int:
        sm = self.table.selectionModel()
        rows = sm.selectedRows() if sm else []
        return rows[0].row() if rows else -1

    def _sync_detail_panel(self):
        page = self.page()
        row = self._selected_row()
        self._updating_detail = True
        self._detail_undo_row = -1
        self._detail_angle_undo_row = -1
        try:
            if not page or not (0 <= row < len(page.regions)):
                self.lbl_detail_idx.setText("선택된 항목 없음")
                self.cb_detail_kind.setEnabled(False)
                self.btn_copy_orig.setEnabled(False)
                self.lbl_detail_warn.hide()
                self.lbl_detail_orig.setText("표에서 항목을 선택하면 여기서 편하게 번역문을 수정할 수 있습니다.")
                self.ed_detail_trans.setPlainText("")
                self.ed_detail_trans.setEnabled(False)
                self._sync_detail_layout(None)
                return
            r = page.regions[row]
            busy = self._busy()
            self.lbl_detail_idx.setText(f"#{row + 1} 항목")
            self.cb_detail_kind.setEnabled(not busy)
            self.cb_detail_kind.setCurrentText(KINDS.get(r.kind, "말풍선"))
            self.btn_copy_orig.setEnabled(bool(r.original))
            if r.warn:
                self.lbl_detail_warn.setText(f"주의: {WARN_TEXT.get(r.warn, r.warn)}")
                self.lbl_detail_warn.show()
            else:
                self.lbl_detail_warn.hide()
            self.lbl_detail_orig.setText(f"원문: {r.original}" if r.original else "원문: (비어 있음 — 직접 그린 박스)")
            if self.ed_detail_trans.toPlainText() != r.translation:
                self.ed_detail_trans.setPlainText(r.translation)
            self.ed_detail_trans.setEnabled(not busy)
            self._sync_detail_layout(r, not busy)
        finally:
            self._updating_detail = False

    def _sync_detail_layout(self, r: Region | None, enabled: bool = True):
        """방향·기울기 칸을 r의 값으로 맞춘다 (값을 바꾼 것으로 처리하지 않음)"""
        for w in (self.cb_detail_dir, self.chk_detail_angle, self.sp_detail_angle):
            w.setEnabled(r is not None and enabled)
            w.blockSignals(True)
        self.cb_detail_dir.setCurrentIndex({None: 0, False: 1, True: 2}[r.vertical if r else None])
        self.chk_detail_angle.setChecked(r is None or r.angle is None)
        self.sp_detail_angle.setValue(round(text_tilt(r)) if r else 0)
        for w in (self.cb_detail_dir, self.chk_detail_angle, self.sp_detail_angle):
            w.blockSignals(False)

    def _detail_region(self) -> tuple[Page, Region] | None:
        """상세 패널에서 고칠 수 있는 (페이지, 선택된 항목)"""
        page, row = self.page(), self._selected_row()
        if self._updating_detail or self._busy() or not page or not (0 <= row < len(page.regions)):
            return None
        return page, page.regions[row]

    def _on_detail_dir_changed(self, *_):
        got = self._detail_region()
        val = self.cb_detail_dir.currentData()
        if got and got[1].vertical is not val:
            self._push_undo(got[0])
            got[1].vertical = val
            self._region_changed(got[0])
            self._update_buttons()

    def _on_detail_angle_auto(self, on: bool):
        got = self._detail_region()
        if got and on != (got[1].angle is None):
            page, r = got
            self._push_undo(page)
            r.angle = None if on else float(self.sp_detail_angle.value())
            self._sync_detail_layout(r)
            self._region_changed(page)
            self._update_buttons()

    def _on_detail_angle_changed(self, value: int):
        got = self._detail_region()
        if not got or got[1].angle == float(value):
            return
        page, r = got
        if self._detail_angle_undo_row != self._selected_row():  # 화살표를 여러 번 눌러도 한 번에 되돌리기
            self._push_undo(page)
            self._detail_angle_undo_row = self._selected_row()
        r.angle = float(value)
        self._sync_detail_layout(r)
        self._region_changed(page)
        self._update_buttons()

    def _on_detail_kind_changed(self, *_):
        if self._updating_detail or self._busy():
            return
        page = self.page()
        row = self._selected_row()
        if not page or not (0 <= row < len(page.regions)):
            return
        label = self.cb_detail_kind.currentText()
        kind = KIND_BY_LABEL.get(label, page.regions[row].kind)
        if kind != page.regions[row].kind:
            self._push_undo(page)
            page.regions[row].kind = kind
            it = self.table.item(row, 1)
            if it is not None:
                self._filling_table = True
                it.setText(label)
                self._filling_table = False
            self._region_changed(page)
            self._update_buttons()

    def _on_detail_trans_changed(self):
        if self._updating_detail or self._busy():
            return
        page = self.page()
        row = self._selected_row()
        if not page or not (0 <= row < len(page.regions)):
            return
        text = self.ed_detail_trans.toPlainText()
        r = page.regions[row]
        if text == r.translation:
            return
        if self._detail_undo_row != row:
            self._push_undo(page)
            self._detail_undo_row = row
        r.translation = text
        it = self.table.item(row, 3)
        if it is not None:
            self._filling_table = True
            it.setText(text)
            it.setBackground(QColor(0, 0, 0, 0) if text.strip() else self._empty_cell_bg())
            self._filling_table = False
            self.table.resizeRowToContents(row)
        self._region_changed(page)
        self._update_buttons()

    def _copy_selected_orig(self):
        page = self.page()
        row = self._selected_row()
        if page and 0 <= row < len(page.regions) and page.regions[row].original:
            QApplication.clipboard().setText(page.regions[row].original)
            self.statusBar().showMessage("원문을 클립보드에 복사했습니다.", 2500)

    def fill_table(self, select: int = -1):
        self._filling_table = True
        self.table.setRowCount(0)
        page = self.page()
        empty_bg = self._empty_cell_bg()
        if page:
            for i, r in enumerate(page.regions):
                self.table.insertRow(i)
                cells = [str(i + 1), KINDS.get(r.kind, r.kind), r.original, r.translation]
                for c, text in enumerate(cells):
                    it = QTableWidgetItem(text)
                    if c in (0, 2):
                        it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    if c == 3 and not text.strip():
                        it.setBackground(empty_bg)
                    self.table.setItem(i, c, it)
                self._mark_warn_row(i, r)
            self.table.resizeRowsToContents()
            if 0 <= select < len(page.regions):
                self.table.selectRow(select)
        self._filling_table = False
        n = len(page.regions) if page else 0
        self.inspector_tabs.setTabText(0, f"번역문 ({n})" if n else "번역문")
        self._apply_table_filter()
        self._sync_detail_panel()

    def _mark_warn_row(self, row: int, r: Region):
        it = self.table.item(row, 0)
        if it is None:
            return
        was = self._filling_table
        self._filling_table = True
        t = ui_style.get_tokens(self._theme)
        if r.warn:
            it.setText(str(row + 1))
            it.setIcon(ui_style.make_icon("warning", t["danger"], 14))
            it.setBackground(self._warn_cell_bg())
            it.setForeground(QColor(t["danger"]))
            tip = WARN_TEXT.get(r.warn, r.warn)
            for c in range(4):
                if self.table.item(row, c):
                    self.table.item(row, c).setToolTip(tip)
        else:
            it.setText(str(row + 1))
            it.setIcon(QIcon())
            it.setBackground(QColor(0, 0, 0, 0))
            it.setForeground(QColor(t["text_secondary"]))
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
            self._sync_detail_panel()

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
            item.setBackground(QColor(0, 0, 0, 0) if item.text().strip() else self._empty_cell_bg())
            self._filling_table = False
            self.table.resizeRowToContents(item.row())
            self._sync_detail_panel()
            self._region_changed(page)
            self._update_buttons()
        elif item.column() == 1:
            kind = KIND_BY_LABEL.get(item.text(), r.kind)
            if kind != r.kind:
                self._push_undo(page)
                r.kind = kind
                self._sync_detail_panel()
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
        self._sync_detail_panel()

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
            self._sync_detail_panel()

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
        key, model = self._engine_args()
        if not model:
            return
        boxes = [(page.regions[i].x1, page.regions[i].y1, page.regions[i].x2, page.regions[i].y2) for i in targets]
        others = [r for i, r in enumerate(page.regions) if i not in targets]
        ctx = build_context(others)
        glossary = merge_glossary(self.ed_glossary.toPlainText(), parse_glossary(self.ed_auto.toPlainText()))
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
            self.inspector_tabs.setCurrentIndex(1)
            QMessageBox.information(self, "API 키 필요", "오른쪽 [설정] 탭에 Gemini API 키를 입력하세요.")
            self.ed_key.setFocus()
        return key

    def _local_engine(self) -> bool:
        return self.cb_engine.currentData() == "local"

    def _engine_args(self) -> tuple[str, str]:
        """(API 키, 모델). 아직 번역할 수 없으면 안내를 띄우고 모델을 빈 문자열로 돌려준다"""
        if self._local_engine():
            if local_llm.is_ready():
                return "", local_llm.LOCAL_MODEL
            self.download_local_llm()
            return "", ""
        key = self._api_key()
        return key, (self.cb_model.currentText().strip() or DEFAULT_MODEL) if key else ""

    def _sync_engine_ui(self):
        local = self._local_engine()
        for row in range(1, self.form_api.rowCount()):  # 첫 줄(번역 엔진) 아래는 모두 API 설정
            self.form_api.setRowVisible(row, not local)
        self.sp_workers.setEnabled(not local)  # 로컬은 항상 한 장씩
        self._update_status_pills()

    def on_engine_changed(self, *_):
        if self._local_engine() and not local_llm.is_ready() and not self.download_local_llm():
            self.cb_engine.setCurrentIndex(0)
        elif not self._local_engine() and not self._busy():
            local_llm.stop()

    def _merge_names(self, names):
        if not names or not self.chk_names.isChecked():
            return
        current = parse_glossary(self.ed_auto.toPlainText())
        user = parse_glossary(self.ed_glossary.toPlainText())
        new = [f"{k} = {v}" for k, v in names if k not in current and k not in user]
        if new:
            text = self.ed_auto.toPlainText().rstrip()
            self.ed_auto.setPlainText((text + "\n" if text else "") + "\n".join(dict.fromkeys(new)))

    def _batch_rows(self) -> list[int]:
        """'전체' 작업 대상: 제외하지 않은 페이지"""
        rows = [i for i, p in enumerate(self.pages) if not p.excluded]
        if self.pages and not rows:
            QMessageBox.information(self, "작업할 페이지 없음", "모든 페이지가 작업에서 제외되어 있습니다. 페이지 목록에서 우클릭해 제외를 해제하세요.")
        return rows

    def start_scan(self, all_pages: bool, rows: list[int] | None = None):
        """[1차 스캔] 로컬 감지 모델로 박스만 찾는다. 이후 박스를 고치고 [박스 기준 번역]"""
        if self._busy() or not self.pages:
            return
        if all_pages:
            batch = self._batch_rows()
            indices = [i for i in batch if not self.pages[i].regions] or batch
        else:
            indices = rows if rows is not None else [self.current] if self.current >= 0 else []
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
            batch = self._batch_rows()
            if not batch:
                return
            indices = [i for i in batch if self.pages[i].regions and self.pages[i].status == Page.SCANNED]
            if not indices:
                indices = [i for i in batch if self.pages[i].regions]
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

    def start_translate(self, all_pages: bool, rows: list[int] | None = None):
        """rows: 직접 고른 페이지 (제외 상태여도 실행). 없으면 전체 또는 현재 페이지"""
        if self._busy():
            return
        if all_pages:
            batch = self._batch_rows()
            indices = [i for i in batch if self.pages[i].status != Page.DONE] or batch
        else:
            indices = rows if rows is not None else [self.current] if self.current >= 0 else []
        if not indices:
            return
        manual = [i for i in indices if self.pages[i].regions and self.pages[i].status != Page.DONE]
        if not all_pages:  # 직접 고른 페이지는 완료된 것도 덮어쓰므로 확인
            manual = [i for i in indices if self.pages[i].regions]
        if manual and QMessageBox.question(
            self, "다시 번역", "이미 박스/번역이 있는 페이지는 새 결과로 덮어씁니다. 계속할까요?"
        ) != QMessageBox.StandardButton.Yes:
            return
        self._start_translate_task(indices, "translate")

    def _start_translate_task(self, indices: list[int], task: str):
        key, model = self._engine_args()
        if not model:
            return
        if self.chk_lama.isChecked() and models.is_outdated("lama") and not self._lama_update_asked:
            self._lama_update_asked = True  # 거절하면 이번 실행에서는 예전 모델을 계속 사용
            if self.download_models(["lama"]):
                return
        self._save_settings()
        opts = {
            "api_key": key,
            "model": model,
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
            "workers": 1 if self._local_engine() else self.sp_workers.value(),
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
            self.statusBar().showMessage(f"{page.name}: 확인이 필요한 항목 {n_warn}개 (표에서 빨간 줄에 마우스를 올리면 이유)", 8000)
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
            usage_str = format_usage(self._session_usage)
            msg += f" · {usage_str}"
            self.lbl_status_usage.setText(usage_str)
            self.lbl_status_usage.show()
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
        self._update_status_pills()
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
        keys = [k for k in keys if force or not models.is_available(k) or models.is_outdated(k)]
        if not keys or self._busy():
            return False
        names = "\n".join(f"· {models.MODELS[k]['label']} ({models.MODELS[k]['size_mb']}MB)" for k in keys)
        if QMessageBox.question(self, "모델 다운로드", f"다음 모델을 받습니다:\n{names}\n\n저장 위치: {models.model_dir()}") != QMessageBox.StandardButton.Yes:
            return False
        if force:
            for k in keys:
                models.model_path(k).unlink(missing_ok=True)
        self._run_download(DownloadWorker(keys))
        return True

    def download_local_llm(self) -> bool:
        """로컬 번역 엔진을 받을지 묻고 백그라운드로 설치. 시작했으면 True"""
        if self._busy():
            return False
        reason = local_llm.unsupported_reason()
        if reason:
            QMessageBox.warning(self, "로컬 번역 사용 불가", reason)
            return False
        size = local_llm.missing_bytes() / 1e9
        if QMessageBox.question(
            self,
            "로컬 번역 엔진 다운로드",
            f"다음을 받습니다 (약 {size:.1f}GB):\n· llama.cpp (실행 프로그램)\n· {local_llm.LABEL} (번역 모델, Apache 2.0)\n\n"
            f"저장 위치: {local_llm.root_dir()}\n\n"
            "번역할 때 RAM을 약 14GB 쓰므로 Unity 같은 큰 프로그램은 닫는 것이 좋습니다.",
        ) != QMessageBox.StandardButton.Yes:
            return False
        self._run_download(LocalLLMDownloadWorker())
        return True

    def _run_download(self, worker: DownloadWorker):
        self.dl_worker = worker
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

    def _after_download(self):
        if isinstance(self.dl_worker, LocalLLMDownloadWorker):
            if self._local_engine() and not local_llm.is_ready():
                self.cb_engine.setCurrentIndex(0)
            return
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
    def _work_info(self) -> tuple[str, str, str, bool]:
        """(작가, 제목, 원래 제목, 제목 번역 필요 여부). 프로젝트에 저장된 값이 있으면 그것을 쓴다"""
        meta = self.export_meta or {}
        source = guess_work_source([p.work_path for p in self.pages])
        author, src_title = parse_work_name(source)
        if meta.get("source") == source and meta.get("title"):
            return meta.get("author", author), meta["title"], src_title, False
        return author, src_title, src_title, bool(src_title) and not has_hangul(src_title)

    def export_results(self):
        if self._busy():
            return
        done = [p for p in self.pages if p.excluded or p.has_output]  # 제외한 페이지는 원본 그대로 넣는다
        if all(p.excluded for p in done):
            QMessageBox.information(self, "내보내기", "아직 번역된 페이지가 없습니다.")
            return
        author, title, src_title, need_tr = self._work_info()
        dlg = ExportDialog(
            self,
            self.settings.value("out_dir", ""),
            author,
            title,
            src_title,
            need_tr,
            as_zip=str(self.settings.value("export_zip", "false")).lower() == "true",
            include_json=str(self.settings.value("export_json", "true")).lower() == "true",
            api_key=self.ed_key.text().strip() or None,
            model=local_llm.LOCAL_MODEL if self._local_engine() else self.cb_model.currentText().strip() or DEFAULT_MODEL,
            image_format=str(self.settings.value("export_format", "source")),
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        target = dlg.target()
        if any(p.member is not None and Path(p.path).resolve() == target.resolve() for p in self.pages):
            QMessageBox.warning(self, "내보내기", f"원본 ZIP과 같은 파일이라 원본을 덮어쓰게 됩니다.\n저장 위치나 제목을 바꿔 주세요.\n{target}")
            return
        if not dlg.rb_zip.isChecked() and any(
            p.member is None and Path(p.path).resolve().parent == target.resolve() for p in self.pages
        ):
            # 같은 형식으로 저장하면 파일 이름까지 같아 원본을 덮어쓰게 된다
            QMessageBox.warning(
                self,
                "내보내기",
                f"원본 이미지가 들어 있는 폴더라서 원본을 덮어쓸 수 있습니다.\n저장 위치나 제목을 바꿔 주세요.\n{target}",
            )
            return
        self.settings.setValue("out_dir", dlg.ed_dir.text().strip())
        self.settings.setValue("export_zip", dlg.rb_zip.isChecked())
        self.settings.setValue("export_json", dlg.chk_json.isChecked())
        self.settings.setValue("export_format", dlg.cb_image_format.currentData())
        new_meta = {
            "source": guess_work_source([p.work_path for p in self.pages]),
            "author": dlg.ed_author.text().strip(),
            "title": dlg.ed_title.text().strip(),
        }
        if new_meta != self.export_meta:
            self.export_meta = new_meta
            self.mark_dirty()
        self.export_worker = ExportWorker(
            done,
            target,
            self.ed_font.text() or None,
            self.chk_lama.isChecked(),
            self._font_map() or None,
            self.page(),
            as_zip=dlg.rb_zip.isChecked(),
            include_json=dlg.chk_json.isChecked(),
            image_format=dlg.cb_image_format.currentData(),
        )
        self.progress.setRange(0, len(done))
        self.progress.setValue(0)
        self.progress.setFormat("내보내기 %v / %m")
        self.progress.show()
        self.export_worker.progress.connect(lambda i, total: (self.progress.setRange(0, total), self.progress.setValue(i)))
        self.export_worker.done.connect(lambda n, out: self.statusBar().showMessage(f"{n}장 내보냄 → {out}", 8000))
        self.export_worker.failed.connect(lambda m: QMessageBox.warning(self, "내보내기 실패", m))
        self.export_worker.finished.connect(lambda: (self.progress.hide(), self._update_buttons()))
        self.statusBar().showMessage(f"{len(done)}장 내보내는 중… → {target}")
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
        has_cur = cur_page is not None
        edit_on = self.act_edit.isChecked()
        self.act_add.setEnabled(not busy)
        self.act_folder.setEnabled(not busy)
        self.act_all.setEnabled(has and not busy)
        self.act_scan.setEnabled(has and not busy)
        self.act_scan_one.setEnabled(self.current >= 0 and not busy)
        self.act_box_tr.setEnabled(not busy and any(p.regions and not p.excluded for p in self.pages))
        self.act_box_tr_one.setEnabled(not busy and bool(cur_page and cur_page.regions))
        self.act_one.setEnabled(self.current >= 0 and not busy)
        self.act_stop.setEnabled(bool(self.worker and self.worker.isRunning()))
        self.act_clear.setEnabled(has and not busy)
        self.act_edit.setEnabled(self.current >= 0 and not busy)
        self.act_boxes.setEnabled(self.current >= 0 and not busy)
        self.act_export.setEnabled(not busy and any(p.has_output and not p.excluded for p in self.pages))
        self.act_undo.setEnabled(not busy and bool(cur_page and cur_page.undo_stack))
        self.act_redo.setEnabled(not busy and bool(cur_page and cur_page.redo_stack))
        self.btn_del.setEnabled(not busy and self.current >= 0)
        self.btn_rerender.setEnabled(not busy and bool(cur_page and cur_page.has_output))
        self.btn_page_up.setEnabled(not busy and self.current > 0)
        self.btn_page_down.setEnabled(not busy and 0 <= self.current < len(self.pages) - 1)
        self.btn_page_del.setEnabled(not busy and self.current >= 0)
        self.btn_prev_page.setEnabled(self.current > 0)
        self.btn_next_page.setEnabled(0 <= self.current < len(self.pages) - 1)
        self.btn_split.setEnabled(not edit_on and bool(cur_page and cur_page.has_output))
        for b in (self.btn_fit_width, self.btn_fit_height, self.btn_fit_page, self.btn_zoom_in, self.btn_zoom_out, self.btn_zoom_pct):
            b.setEnabled(has_cur)
        self._refresh_fit_icons()
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
            if busy
            else QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self._update_page_summary()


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
    _install_crash_hook()
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1 and sys.argv[1].endswith(PROJECT_EXT):
        w.open_project(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
