"""
상용 소프트웨어 수준의 PySide6 다크/라이트 스튜디오 테마, 팔레트 및 벡터 아이콘 시스템.
외부 리소스 파일 없이 100% 코드로 HiDPI 벡터 아이콘과 스타일시트를 생성하므로
PyInstaller 단일 배포 빌드에서도 추가 데이터 없이 동작합니다.
"""
from __future__ import annotations

import ctypes
import math
import sys

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontDatabase, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap

# ---------------------------------------------------------------------------
# 테마 팔레트 토큰
# ---------------------------------------------------------------------------

DARK_TOKENS: dict[str, str] = {
    "name": "dark",
    "bg_window": "#14161B",
    "bg_panel": "#1B1E25",
    "bg_surface": "#222630",
    "bg_elevated": "#2A2F3C",
    "bg_input": "#171920",
    "bg_canvas": "#0F1115",
    "bg_hover": "#2E3443",
    "bg_pressed": "#363D4E",
    "bg_selected": "#233554",
    "bg_row_alt": "#1E222B",
    "border": "#2B303C",
    "border_strong": "#3B4254",
    "border_focus": "#4C8BF5",
    "text": "#EAEEF5",
    "text_secondary": "#9CA6B8",
    "text_muted": "#6D778A",
    "text_on_accent": "#FFFFFF",
    "accent": "#3B82F6",
    "accent_hover": "#2563EB",
    "accent_pressed": "#1D4ED8",
    "accent_soft": "#1E2E4A",
    "success": "#22C55E",
    "success_hover": "#16A34A",
    "success_soft": "#163024",
    "warning": "#F59E0B",
    "warning_soft": "#332814",
    "danger": "#EF4444",
    "danger_hover": "#DC2626",
    "danger_soft": "#3B1B1E",
    "scrollbar": "#343B4B",
    "scrollbar_hover": "#4B556B",
}

LIGHT_TOKENS: dict[str, str] = {
    "name": "light",
    "bg_window": "#F3F5F8",
    "bg_panel": "#FFFFFF",
    "bg_surface": "#F8F9FB",
    "bg_elevated": "#EEF1F6",
    "bg_input": "#FFFFFF",
    "bg_canvas": "#DDE2EB",
    "bg_hover": "#E8ECF3",
    "bg_pressed": "#DCE2EC",
    "bg_selected": "#DBEAFE",
    "bg_row_alt": "#F9FAFC",
    "border": "#E2E6EE",
    "border_strong": "#CBD3E1",
    "border_focus": "#2563EB",
    "text": "#111827",
    "text_secondary": "#4B5563",
    "text_muted": "#7A8496",
    "text_on_accent": "#FFFFFF",
    "accent": "#2563EB",
    "accent_hover": "#1D4ED8",
    "accent_pressed": "#1E40AF",
    "accent_soft": "#DBEAFE",
    "success": "#16A34A",
    "success_hover": "#15803D",
    "success_soft": "#DCFCE7",
    "warning": "#D97706",
    "warning_soft": "#FEF3C7",
    "danger": "#DC2626",
    "danger_hover": "#B91C1C",
    "danger_soft": "#FEE2E2",
    "scrollbar": "#C7CFDD",
    "scrollbar_hover": "#A3B0C5",
}


def get_tokens(theme: str = "dark") -> dict[str, str]:
    return LIGHT_TOKENS if theme == "light" else DARK_TOKENS


# ---------------------------------------------------------------------------
# Windows 10/11 네이티브 다크 타이틀바
# ---------------------------------------------------------------------------


def apply_windows_titlebar_theme(widget, dark: bool) -> None:
    """Windows 10/11 창 제목 표시줄을 다크/라이트 테마에 맞춘다."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(widget.winId())
        if not hwnd:
            return
        val = ctypes.c_int(1 if dark else 0)
        dwmapi = ctypes.windll.dwmapi
        # DWMWA_USE_IMMERSIVE_DARK_MODE = 20 (Win11 / Win10 20H1+), fallback 19
        res = dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val))
        if res != 0:
            dwmapi.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(val), ctypes.sizeof(val))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# HiDPI 벡터 아이콘 생성기
# ---------------------------------------------------------------------------

_ICON_CACHE: dict[tuple[str, str, int], QIcon] = {}


def make_icon(name: str, color: str = "#EAEEF5", size: int = 18) -> QIcon:
    key = (name, color, size)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached

    dpr = 2
    px = size * dpr
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(dpr)

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    # 24x24 가상 좌표계로 정규화
    s = size / 24.0
    p.scale(s, s)

    def ln(x1, y1, x2, y2):
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

    def rc(x, y, w, h, r=0.0):
        if r > 0:
            p.drawRoundedRect(QRectF(x, y, w, h), r, r)
        else:
            p.drawRect(QRectF(x, y, w, h))

    def poly(pts, closed=False):
        path = QPainterPath()
        path.moveTo(pts[0][0], pts[0][1])
        for x, y in pts[1:]:
            path.lineTo(x, y)
        if closed:
            path.closeSubpath()
        p.drawPath(path)

    if name == "plus":
        ln(12, 5, 12, 19)
        ln(5, 12, 19, 12)
    elif name == "image_add":
        rc(3, 4, 15, 15, 2.5)
        p.drawEllipse(QPointF(8.0, 9.0), 1.5, 1.5)
        poly([(3.5, 16), (8, 12), (12, 15.5), (15, 13), (18, 16)])
        ln(19, 15, 19, 21)
        ln(16, 18, 22, 18)
    elif name == "folder":
        poly([(3, 7), (3, 18), (21, 18), (21, 9), (12, 9), (10, 6), (4, 6), (3, 7)], closed=True)
    elif name == "open":
        poly([(3, 7), (3, 18), (19, 18), (21, 11), (8, 11), (6, 18)])
        poly([(3, 7), (10, 7), (12, 9), (19, 9), (19, 11)])
    elif name == "save":
        poly([(4, 4), (17, 4), (20, 7), (20, 20), (4, 20)], closed=True)
        rc(8, 4, 7, 5, 0.5)
        rc(7, 13, 10, 7, 0.5)
    elif name == "trash":
        ln(4, 7, 20, 7)
        ln(9, 4, 15, 4)
        poly([(6, 7), (7, 20), (17, 20), (18, 7)])
        ln(10, 11, 10, 16)
        ln(14, 11, 14, 16)
    elif name == "play":
        p.setBrush(QBrush(QColor(color)))
        poly([(6.5, 4.5), (19.5, 12), (6.5, 19.5)], closed=True)
    elif name == "page_translate":
        rc(4, 3, 16, 18, 2.2)
        ln(8, 8, 16, 8)
        ln(12, 6.5, 12, 8)
        poly([(9, 8), (11, 12.5), (15, 15)])
        poly([(14.5, 8), (12, 12.5), (8.5, 15)])
    elif name == "stop":
        p.setBrush(QBrush(QColor(color)))
        rc(5.5, 5.5, 13, 13, 2.5)
    elif name == "edit_box":
        pen_dash = QPen(pen)
        pen_dash.setStyle(Qt.PenStyle.DashLine)
        p.setPen(pen_dash)
        rc(4, 4, 16, 16, 1.5)
        p.setPen(pen)
        p.setBrush(QBrush(QColor(color)))
        for cx, cy in ((4, 4), (20, 4), (4, 20), (20, 20)):
            rc(cx - 1.6, cy - 1.6, 3.2, 3.2, 0.5)
    elif name == "sparkles":
        poly([(12, 3), (13.8, 9.2), (20, 11), (13.8, 12.8), (12, 19), (10.2, 12.8), (4, 11), (10.2, 9.2)], closed=True)
        ln(18.5, 16.5, 18.5, 20.5)
        ln(16.5, 18.5, 20.5, 18.5)
    elif name == "export":
        ln(12, 4, 12, 15)
        poly([(8, 11), (12, 15), (16, 11)])
        poly([(4, 16), (4, 20), (20, 20), (20, 16)])
    elif name == "fit_width":
        ln(3, 5, 3, 19)
        ln(21, 5, 21, 19)
        ln(6.5, 12, 17.5, 12)
        poly([(9.5, 9), (6.5, 12), (9.5, 15)])
        poly([(14.5, 9), (17.5, 12), (14.5, 15)])
    elif name == "fit_height":
        ln(5, 3, 19, 3)
        ln(5, 21, 19, 21)
        ln(12, 6.5, 12, 17.5)
        poly([(9, 9.5), (12, 6.5), (15, 9.5)])
        poly([(9, 14.5), (12, 17.5), (15, 14.5)])
    elif name == "fit_page":
        poly([(4, 9), (4, 4), (9, 4)])
        poly([(15, 4), (20, 4), (20, 9)])
        poly([(20, 15), (20, 20), (15, 20)])
        poly([(9, 20), (4, 20), (4, 15)])
        rc(8.5, 8.5, 7, 7, 1.0)
    elif name == "zoom_in":
        p.drawEllipse(QPointF(10.5, 10.5), 6.5, 6.5)
        ln(15.5, 15.5, 20.5, 20.5)
        ln(10.5, 7.5, 10.5, 13.5)
        ln(7.5, 10.5, 13.5, 10.5)
    elif name == "zoom_out":
        p.drawEllipse(QPointF(10.5, 10.5), 6.5, 6.5)
        ln(15.5, 15.5, 20.5, 20.5)
        ln(7.5, 10.5, 13.5, 10.5)
    elif name == "minus":
        ln(5, 12, 19, 12)
    elif name == "chevron_left":
        poly([(15, 6), (9, 12), (15, 18)])
    elif name == "chevron_right":
        poly([(9, 6), (15, 12), (9, 18)])
    elif name == "chevron_up":
        poly([(6, 15), (12, 9), (18, 15)])
    elif name == "chevron_down":
        poly([(6, 9), (12, 15), (18, 9)])
    elif name == "split":
        rc(3, 5, 18, 14, 2.0)
        ln(12, 3, 12, 21)
        poly([(8.5, 10), (6.5, 12), (8.5, 14)])
        poly([(15.5, 10), (17.5, 12), (15.5, 14)])
    elif name == "sun":
        p.drawEllipse(QPointF(12, 12), 4.0, 4.0)
        for deg in range(0, 360, 45):
            rad = math.radians(deg)
            ln(12 + 6.8 * math.cos(rad), 12 + 6.8 * math.sin(rad), 12 + 9.2 * math.cos(rad), 12 + 9.2 * math.sin(rad))
    elif name == "moon":
        path = QPainterPath()
        path.moveTo(19.5, 14.5)
        path.cubicTo(17.5, 18.5, 12.5, 20.5, 8.5, 18.0)
        path.cubicTo(4.5, 15.5, 4.0, 10.0, 7.0, 6.5)
        path.cubicTo(8.5, 4.8, 10.8, 4.0, 13.0, 4.2)
        path.cubicTo(10.0, 7.2, 10.2, 12.0, 13.5, 14.2)
        path.cubicTo(15.4, 15.5, 17.6, 15.4, 19.5, 14.5)
        p.drawPath(path)
    elif name == "refresh":
        path = QPainterPath()
        path.arcMoveTo(QRectF(4.5, 4.5, 15, 15), 35)
        path.arcTo(QRectF(4.5, 4.5, 15, 15), 35, 290)
        p.drawPath(path)
        poly([(16.5, 5), (19.5, 8.5), (15.5, 9.5)])
    elif name == "undo":
        poly([(9, 7), (4, 11.5), (9, 16)])
        path = QPainterPath()
        path.moveTo(5, 11.5)
        path.lineTo(14.5, 11.5)
        path.cubicTo(19.5, 11.5, 19.5, 18.5, 14.5, 18.5)
        path.lineTo(11, 18.5)
        p.drawPath(path)
    elif name == "redo":
        poly([(15, 7), (20, 11.5), (15, 16)])
        path = QPainterPath()
        path.moveTo(19, 11.5)
        path.lineTo(9.5, 11.5)
        path.cubicTo(4.5, 11.5, 4.5, 18.5, 9.5, 18.5)
        path.lineTo(13, 18.5)
        p.drawPath(path)
    elif name == "search":
        p.drawEllipse(QPointF(10.5, 10.5), 6.0, 6.0)
        ln(15.2, 15.2, 20.0, 20.0)
    elif name == "eye":
        path = QPainterPath()
        path.moveTo(2.5, 12)
        path.cubicTo(6, 6, 18, 6, 21.5, 12)
        path.cubicTo(18, 18, 6, 18, 2.5, 12)
        p.drawPath(path)
        p.drawEllipse(QPointF(12, 12), 2.8, 2.8)
    elif name == "eye_off":
        path = QPainterPath()
        path.moveTo(2.5, 12)
        path.cubicTo(6, 6.5, 18, 6.5, 21.5, 12)
        path.cubicTo(18, 17.5, 6, 17.5, 2.5, 12)
        p.drawPath(path)
        ln(4, 4, 20, 20)
    elif name == "warning":
        poly([(12, 4), (21, 19.5), (3, 19.5)], closed=True)
        ln(12, 10, 12, 14)
        p.setBrush(QBrush(QColor(color)))
        p.drawEllipse(QPointF(12, 16.8), 0.9, 0.9)
    elif name == "copy":
        rc(9, 9, 11, 11, 1.8)
        poly([(6, 15), (4.5, 15), (4.5, 4.5), (15, 4.5), (15, 6)])
    elif name == "sidebar_left":
        rc(3, 4, 18, 16, 2.0)
        ln(9, 4, 9, 20)
    elif name == "sidebar_right":
        rc(3, 4, 18, 16, 2.0)
        ln(15, 4, 15, 20)
    elif name == "upload_box":
        rc(3, 5, 18, 14, 2.5)
        ln(12, 15, 12, 9)
        poly([(9, 11.5), (12, 8.5), (15, 11.5)])
    elif name == "scan_box":
        poly([(4, 9), (4, 4), (9, 4)])
        poly([(15, 4), (20, 4), (20, 9)])
        poly([(20, 15), (20, 20), (15, 20)])
        poly([(9, 20), (4, 20), (4, 15)])
        ln(7, 12, 17, 12)
    elif name == "check_box":
        rc(4, 4, 16, 16, 2.5)
        poly([(8, 12.2), (11, 15.2), (16.5, 9)])

    p.end()
    icon = QIcon(pm)
    _ICON_CACHE[key] = icon
    return icon


_RESOLVED_FONT_FAMILY: str | None = None


def resolve_ui_font_family() -> str:
    """시스템에 실제 설치된 최적의 한글 UI 폰트 패밀리를 반환한다."""
    global _RESOLVED_FONT_FAMILY
    if _RESOLVED_FONT_FAMILY is not None:
        return _RESOLVED_FONT_FAMILY
    try:
        available = set(QFontDatabase.families())
    except Exception:
        available = set()
    preferred = (
        "Pretendard",
        "Pretendard Variable",
        "Malgun Gothic",
        "맑은 고딕",
        "Noto Sans KR",
        "Apple SD Gothic Neo",
        "NanumGothic",
        "Segoe UI",
    )
    for fam in preferred:
        if fam in available:
            _RESOLVED_FONT_FAMILY = fam
            return fam
    _RESOLVED_FONT_FAMILY = QFont().defaultFamily() or "Malgun Gothic"
    return _RESOLVED_FONT_FAMILY


def build_palette(theme: str = "dark") -> QPalette:
    t = get_tokens(theme)
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(t["bg_window"]))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(t["text"]))
    pal.setColor(QPalette.ColorRole.Base, QColor(t["bg_input"]))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(t["bg_row_alt"]))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(t["bg_elevated"]))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(t["text"]))
    pal.setColor(QPalette.ColorRole.Text, QColor(t["text"]))
    pal.setColor(QPalette.ColorRole.Button, QColor(t["bg_surface"]))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(t["text"]))
    pal.setColor(QPalette.ColorRole.BrightText, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(t["accent"]))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(t["text_muted"]))
    return pal


def build_stylesheet(theme: str = "dark") -> str:
    t = get_tokens(theme)
    font_fam = resolve_ui_font_family()
    return f"""
/* ===== 기본 타이포그래피 & 창 ===== */
QWidget {{
    font-family: "{font_fam}";
    font-size: 12.5px;
    color: {t["text"]};
    selection-background-color: {t["accent"]};
    selection-color: {t["text_on_accent"]};
}}

QMainWindow {{
    background-color: {t["bg_window"]};
}}

QToolTip {{
    background-color: {t["bg_elevated"]};
    color: {t["text"]};
    border: 1px solid {t["border_strong"]};
    border-radius: 6px;
    padding: 6px 9px;
    font-size: 12px;
}}

/* ===== 메뉴바 ===== */
QMenuBar {{
    background-color: {t["bg_window"]};
    border-bottom: 1px solid {t["border"]};
    padding: 2px 6px;
    spacing: 2px;
}}

QMenuBar::item {{
    background: transparent;
    padding: 5px 10px;
    border-radius: 5px;
    color: {t["text_secondary"]};
}}

QMenuBar::item:selected {{
    background-color: {t["bg_hover"]};
    color: {t["text"]};
}}

QMenu {{
    background-color: {t["bg_panel"]};
    border: 1px solid {t["border_strong"]};
    border-radius: 8px;
    padding: 5px;
}}

QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: 5px;
    color: {t["text"]};
}}

QMenu::item:selected {{
    background-color: {t["accent"]};
    color: {t["text_on_accent"]};
}}

QMenu::item:disabled {{
    color: {t["text_muted"]};
}}

QMenu::separator {{
    height: 1px;
    background: {t["border"]};
    margin: 4px 8px;
}}

/* ===== 상단 스튜디오 툴바 ===== */
QToolBar#MainToolBar {{
    background-color: {t["bg_panel"]};
    border: none;
    border-bottom: 1px solid {t["border"]};
    padding: 5px 8px;
    spacing: 4px;
}}

QToolBar#MainToolBar QToolButton {{
    padding: 4px 8px;
}}

QToolBar#MainToolBar::separator {{
    width: 1px;
    background-color: {t["border"]};
    margin: 4px 4px;
}}

QToolButton[popupMode="1"] {{
    padding-right: 18px;
}}

QToolButton::menu-button {{
    border: none;
    border-left: 1px solid {t["border"]};
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
    width: 16px;
}}

QToolButton::menu-button:hover {{
    background-color: {t["bg_hover"]};
}}

/* ===== 버튼 변형 ===== */
QPushButton, QToolButton {{
    background-color: {t["bg_surface"]};
    color: {t["text"]};
    border: 1px solid {t["border"]};
    border-radius: 6px;
    padding: 4px 10px;
    font-weight: 500;
    min-height: 20px;
}}

QPushButton:hover, QToolButton:hover {{
    background-color: {t["bg_hover"]};
    border-color: {t["border_strong"]};
}}

QPushButton:pressed, QToolButton:pressed {{
    background-color: {t["bg_pressed"]};
}}

QPushButton:disabled, QToolButton:disabled {{
    color: {t["text_muted"]};
    background-color: {t["bg_panel"]};
    border-color: {t["border"]};
}}

QPushButton:checked, QToolButton:checked {{
    background-color: {t["accent_soft"]};
    border-color: {t["accent"]};
    color: {t["text"]};
}}

QPushButton[variant="primary"], QToolButton[variant="primary"] {{
    background-color: {t["accent"]};
    border: 1px solid {t["accent"]};
    color: {t["text_on_accent"]};
    font-weight: 600;
    padding: 5px 14px;
}}

QPushButton[variant="primary"]:hover, QToolButton[variant="primary"]:hover {{
    background-color: {t["accent_hover"]};
    border-color: {t["accent_hover"]};
}}

QPushButton[variant="primary"]:pressed, QToolButton[variant="primary"]:pressed {{
    background-color: {t["accent_pressed"]};
}}

QPushButton[variant="primary"]:disabled, QToolButton[variant="primary"]:disabled {{
    background-color: {t["bg_surface"]};
    border-color: {t["border"]};
    color: {t["text_muted"]};
}}

QPushButton[variant="success"], QToolButton[variant="success"] {{
    background-color: {t["success"]};
    border: 1px solid {t["success"]};
    color: #FFFFFF;
    font-weight: 600;
    padding: 5px 13px;
}}

QPushButton[variant="success"]:hover, QToolButton[variant="success"]:hover {{
    background-color: {t["success_hover"]};
    border-color: {t["success_hover"]};
}}

QPushButton[variant="success"]:disabled, QToolButton[variant="success"]:disabled {{
    background-color: {t["bg_surface"]};
    border-color: {t["border"]};
    color: {t["text_muted"]};
}}

QPushButton[variant="danger"], QToolButton[variant="danger"] {{
    background-color: {t["danger_soft"]};
    border: 1px solid {t["danger"]};
    color: {t["danger"]};
    font-weight: 600;
}}

QPushButton[variant="danger"]:hover, QToolButton[variant="danger"]:hover {{
    background-color: {t["danger"]};
    color: #FFFFFF;
}}

QPushButton[variant="danger"]:disabled, QToolButton[variant="danger"]:disabled {{
    background-color: {t["bg_panel"]};
    border-color: {t["border"]};
    color: {t["text_muted"]};
}}

QPushButton[variant="ghost"], QToolButton[variant="ghost"] {{
    background-color: transparent;
    border: 1px solid transparent;
    color: {t["text_secondary"]};
    padding: 4px 8px;
}}

QPushButton[variant="ghost"]:hover, QToolButton[variant="ghost"]:hover {{
    background-color: {t["bg_hover"]};
    color: {t["text"]};
}}

QPushButton[variant="ghost"]:checked, QToolButton[variant="ghost"]:checked {{
    background-color: {t["accent_soft"]};
    border-color: {t["accent"]};
    color: {t["text"]};
}}

QPushButton[variant="icon"], QToolButton[variant="icon"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px;
    min-width: 26px;
    min-height: 24px;
}}

QPushButton[variant="icon"]:hover, QToolButton[variant="icon"]:hover {{
    background-color: {t["bg_hover"]};
    border-color: {t["border"]};
}}

QPushButton[variant="icon"]:checked, QToolButton[variant="icon"]:checked {{
    background-color: {t["accent_soft"]};
    border-color: {t["accent"]};
}}

/* ===== 세그먼트 컨트롤 ===== */
QFrame#SegmentGroup {{
    background-color: {t["bg_input"]};
    border: 1px solid {t["border"]};
    border-radius: 7px;
    padding: 2px;
}}

QFrame#SegmentGroup QPushButton {{
    background-color: transparent;
    border: none;
    border-radius: 5px;
    padding: 4px 10px;
    color: {t["text_secondary"]};
    font-weight: 500;
    min-height: 18px;
}}

QFrame#SegmentGroup QPushButton:hover {{
    background-color: {t["bg_hover"]};
    color: {t["text"]};
}}

QFrame#SegmentGroup QPushButton:checked {{
    background-color: {t["accent"]};
    color: {t["text_on_accent"]};
    font-weight: 600;
}}

QFrame#SegmentGroup QPushButton:disabled {{
    color: {t["text_muted"]};
    background-color: transparent;
}}

/* ===== 필터 칩 ===== */
QPushButton[variant="chip"] {{
    background-color: transparent;
    border: 1px solid {t["border"]};
    border-radius: 11px;
    padding: 2px 9px;
    font-size: 11.5px;
    color: {t["text_secondary"]};
    min-height: 16px;
}}

QPushButton[variant="chip"]:hover {{
    background-color: {t["bg_hover"]};
    color: {t["text"]};
}}

QPushButton[variant="chip"]:checked {{
    background-color: {t["accent_soft"]};
    border-color: {t["accent"]};
    color: {t["text"]};
    font-weight: 600;
}}

/* ===== 패널 & 스플리터 ===== */
QWidget#LeftPane, QWidget#RightPane {{
    background-color: {t["bg_panel"]};
}}

QWidget#CenterPane {{
    background-color: {t["bg_canvas"]};
}}

QFrame#PaneHeader {{
    background-color: {t["bg_panel"]};
    border-bottom: 1px solid {t["border"]};
}}

QFrame#CanvasBar {{
    background-color: {t["bg_panel"]};
    border-bottom: 1px solid {t["border"]};
}}

QFrame#EditBanner {{
    background-color: {t["accent_soft"]};
    border-bottom: 1px solid {t["accent"]};
}}

QFrame#PaneFooter {{
    background-color: {t["bg_panel"]};
    border-top: 1px solid {t["border"]};
}}

QFrame#SettingCard {{
    background-color: {t["bg_surface"]};
    border: 1px solid {t["border"]};
    border-radius: 8px;
}}

QFrame#DetailCard {{
    background-color: {t["bg_surface"]};
    border: 1px solid {t["border"]};
    border-radius: 8px;
}}

QFrame#DropCard {{
    background-color: {t["bg_panel"]};
    border: 2px dashed {t["border_strong"]};
    border-radius: 14px;
}}

QLabel#SectionTitle {{
    font-size: 12.5px;
    font-weight: 700;
    color: {t["text"]};
}}

QLabel#MutedLabel {{
    color: {t["text_secondary"]};
    font-size: 11.5px;
}}

QLabel#BadgePill {{
    background-color: {t["bg_elevated"]};
    color: {t["text_secondary"]};
    border: 1px solid {t["border"]};
    border-radius: 10px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}}

QLabel#WarnPill {{
    background-color: {t["warning_soft"]};
    color: {t["warning"]};
    border: 1px solid {t["warning"]};
    border-radius: 10px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}}

QLabel#StatusPill {{
    background-color: {t["bg_surface"]};
    color: {t["text_secondary"]};
    border: 1px solid {t["border"]};
    border-radius: 5px;
    padding: 2px 8px;
    font-size: 11.5px;
}}

QSplitter::handle {{
    background-color: {t["border"]};
}}

QSplitter::handle:horizontal {{
    width: 1px;
}}

QSplitter::handle:vertical {{
    height: 1px;
}}

QSplitter::handle:hover {{
    background-color: {t["accent"]};
}}

/* ===== 탭 위젯 (우측 인스펙터) ===== */
QTabWidget#InspectorTabs::pane {{
    border: none;
    background-color: {t["bg_panel"]};
}}

QTabWidget#InspectorTabs > QTabBar {{
    background-color: {t["bg_panel"]};
    border-bottom: 1px solid {t["border"]};
}}

QTabWidget#InspectorTabs > QTabBar::tab {{
    background-color: transparent;
    color: {t["text_secondary"]};
    padding: 9px 16px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 600;
    font-size: 12.5px;
}}

QTabWidget#InspectorTabs > QTabBar::tab:hover {{
    color: {t["text"]};
    background-color: {t["bg_hover"]};
}}

QTabWidget#InspectorTabs > QTabBar::tab:selected {{
    color: {t["accent"]};
    border-bottom: 2px solid {t["accent"]};
}}

/* ===== 페이지 목록 ===== */
QListWidget {{
    background-color: {t["bg_panel"]};
    border: none;
    outline: none;
    padding: 6px;
}}

QListWidget::item {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 6px 8px;
    margin-bottom: 4px;
}}

QListWidget::item:hover {{
    background-color: {t["bg_surface"]};
    border-color: {t["border"]};
}}

QListWidget::item:selected {{
    background-color: {t["bg_selected"]};
    border: 1px solid {t["accent"]};
    color: {t["text"]};
}}

/* ===== 번역 표 ===== */
QTableWidget {{
    background-color: {t["bg_input"]};
    alternate-background-color: {t["bg_row_alt"]};
    border: 1px solid {t["border"]};
    border-radius: 8px;
    gridline-color: {t["border"]};
    outline: none;
}}

QTableWidget::item {{
    padding: 6px 7px;
}}

QTableWidget::item:selected {{
    background-color: {t["bg_selected"]};
    color: {t["text"]};
}}

QHeaderView::section {{
    background-color: {t["bg_surface"]};
    color: {t["text_secondary"]};
    border: none;
    border-bottom: 1px solid {t["border"]};
    border-right: 1px solid {t["border"]};
    padding: 6px 8px;
    font-weight: 600;
    font-size: 11.5px;
}}

QHeaderView::section:last {{
    border-right: none;
}}

/* ===== 입력 필드 ===== */
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox {{
    background-color: {t["bg_input"]};
    color: {t["text"]};
    border: 1px solid {t["border_strong"]};
    border-radius: 6px;
    padding: 5px 8px;
}}

QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus {{
    border-color: {t["border_focus"]};
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

QComboBox QAbstractItemView {{
    background-color: {t["bg_panel"]};
    color: {t["text"]};
    border: 1px solid {t["border_strong"]};
    border-radius: 6px;
    selection-background-color: {t["accent"]};
    selection-color: #FFFFFF;
    outline: none;
}}

QCheckBox {{
    spacing: 7px;
    color: {t["text"]};
}}

QCheckBox:disabled {{
    color: {t["text_muted"]};
}}

/* ===== 그래픽스 뷰 ===== */
QGraphicsView {{
    background-color: {t["bg_canvas"]};
    border: none;
}}

/* ===== 스크롤 영역 & 스크롤바 ===== */
QScrollArea {{
    background-color: transparent;
    border: none;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
}}

QScrollBar::handle:vertical {{
    background: {t["scrollbar"]};
    min-height: 28px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical:hover {{
    background: {t["scrollbar_hover"]};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 2px;
}}

QScrollBar::handle:horizontal {{
    background: {t["scrollbar"]};
    min-width: 28px;
    border-radius: 4px;
}}

QScrollBar::handle:horizontal:hover {{
    background: {t["scrollbar_hover"]};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
}}

/* ===== 상태바 & 진행률 ===== */
QStatusBar {{
    background-color: {t["bg_panel"]};
    border-top: 1px solid {t["border"]};
    color: {t["text_secondary"]};
    padding: 2px 8px;
}}

QStatusBar::item {{
    border: none;
}}

QProgressBar {{
    background-color: {t["bg_input"]};
    border: 1px solid {t["border"]};
    border-radius: 5px;
    text-align: center;
    color: {t["text"]};
    font-size: 11px;
    font-weight: 600;
    min-height: 16px;
    max-height: 18px;
}}

QProgressBar::chunk {{
    background-color: {t["accent"]};
    border-radius: 4px;
}}
"""
