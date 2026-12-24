"""
만화 자동 번역 + 식질 코어 모듈

파이프라인
  1) Gemini 비전 모델에 페이지 이미지를 보내 텍스트 위치(box_2d) + 원문 + 한국어 번역을 한 번에 받음
  2) 박스 안의 글자 픽셀만 골라 마스크를 만들고, 말풍선 배경색으로 채우거나 OpenCV 인페인팅으로 지움
  3) 지워진 말풍선 내부 영역을 찾아 그 안에 한국어를 자동 줄바꿈/크기 맞춤으로 그려 넣음
"""
from __future__ import annotations

import io
import json
import math
import os
import platform
import random
import re
import threading
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Literal, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

import local_llm

DEFAULT_MODEL = "gemini-3.7-flash"
MODEL_CHOICES = [
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-3.1-pro-preview",
]
THINKING_LEVELS = {
    "auto": "모델 기본값",
    "minimal": "최소 (가장 빠름·저렴)",
    "low": "낮음 (비용·속도 권장)",
    "medium": "보통",
    "high": "높음",
}
SERVICE_TIERS = {
    "standard": "표준 (빠름)",
    "flex": "Flex (50% 할인 · 지연 가능)",
}


def merge_usage(dst: dict, src: dict) -> None:
    """두 usage dict를 dst에 누적한다."""
    for k in ("prompt", "output", "thought", "cached", "calls"):
        dst[k] = int(dst.get(k, 0)) + int(src.get(k, 0))


def format_usage(usage: dict) -> str:
    """토큰 사용량 요약 문자열."""
    p = int(usage.get("prompt", 0))
    o = int(usage.get("output", 0))
    t = int(usage.get("thought", 0))
    c = int(usage.get("cached", 0))
    parts = [f"입력 {p:,}"]
    if c:
        parts.append(f"캐시 {c:,}")
    parts.append(f"출력 {o:,}")
    if t:
        parts.append(f"사고 {t:,}")
    return " · ".join(parts) + " 토큰"

# ---------------------------------------------------------------------------
# 데이터 구조
# ---------------------------------------------------------------------------


VALID_KINDS = ("bubble", "narration", "sfx", "sign")
KindType = Literal["bubble", "narration", "sfx", "sign"]


class _GeminiRegion(BaseModel):
    """Gemini 구조화 출력 스키마"""

    box_2d: list[int] = Field(
        description="[ymin, xmin, ymax, xmax] normalized to 0-1000, tightly around the text glyphs only"
    )
    original: str = Field(description="the source text exactly as written")
    translation: str = Field(description="natural Korean translation")
    kind: KindType = Field(description="one of: bubble, narration, sfx, sign")


@dataclass
class Region:
    x1: int
    y1: int
    x2: int
    y2: int
    original: str
    translation: str
    kind: str = "bubble"
    glyph_size: int = 0  # 원문 글자 크기 추정치(px). 식자 최대 크기 결정에 사용
    warn: str = ""  # "box_too_big"(감지 박스가 비정상적으로 큼) / "erase_too_wide"(그림을 지울 위험) → 원본 유지
    text_color: Optional[list[int]] = None  # 유채색 원문 글자색 [R, G, B] (흑백 대사는 None)
    bubble: Optional[list[int]] = None  # 감지 모델이 찾은 말풍선 전체 박스 [x1, y1, x2, y2]
    auto_angle: float = 0.0  # 원문 글자의 기울기 추정치(도, 시계 방향이 +). 효과음·간판만 잰다
    angle: Optional[float] = None  # 사용자가 정한 기울기 (None이면 auto_angle 사용)
    vertical: Optional[bool] = None  # 세로쓰기 여부 (None이면 자동)

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def h(self) -> int:
        return self.y2 - self.y1

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Region":
        keys = Region.__dataclass_fields__.keys()
        return Region(**{k: v for k, v in d.items() if k in keys})


# ---------------------------------------------------------------------------
# 1) Gemini: 텍스트 감지 + 번역
# ---------------------------------------------------------------------------

class _Name(BaseModel):
    original: str = Field(description="proper noun as written in the source (character, place, attack, organization)")
    korean: str = Field(description="the Korean rendering you used")


class _PageResult(BaseModel):
    items: list[_GeminiRegion]
    names: list[_Name] = Field(default_factory=list)


PROMPT = """You are a professional comic/manga translator and letterer working into Korean.

Find every piece of readable text in this comic page image:
speech bubbles, thought bubbles, narration boxes, and handwritten side text{sfx_clause}.
The source language may be Japanese, Chinese, English or anything else.
{order_clause}

Return "items", one per text item:
- box_2d: [ymin, xmin, ymax, xmax] normalized to 0-1000. Enclose ONLY the text glyphs tightly
  (not the whole bubble), but make sure no glyph is cut off.
- original: the text exactly as written (read vertical Japanese top-to-bottom, right-to-left).
- translation: natural, fluent Korean the way a good Korean scanlation team would write it.
  * Match each character's personality and speech level (반말/존댓말) consistently.
  * Read the whole page first so the dialogue flows naturally between panels.
  * Keep it concise so it fits in the same bubble. No translator notes, no brackets, no romanization.
  * Use natural Korean onomatopoeia for sound effects.
- kind: "bubble", "narration", "sfx", or "sign".

Also return "names": every proper noun on this page (character names, nicknames, places,
techniques, organizations) with the Korean rendering you used, so later pages stay consistent.

Rules:
- One bubble = one item. Do not split a bubble into separate lines.
- Each item must cover exactly ONE bubble or caption. NEVER merge text from different bubbles into one item,
  and never join lines with "/" — return separate items instead. The box must not cover artwork between bubbles.
- Skip text that is already Korean, page numbers, credits and watermarks.
- If there is no text, return empty lists.
{context_clause}{glossary_clause}"""


def _order_clause(rtl: bool) -> str:
    if rtl:
        return "Reading order is right-to-left (Japanese manga; read vertical text top-to-bottom, right-to-left)."
    return "Reading order is left-to-right, top-to-bottom (webtoon / Korean / Chinese / Western comics)."


def _glossary_clause(glossary: str) -> str:
    if not glossary or not glossary.strip():
        return ""
    return "\nTranslation glossary from the user (ALWAYS use these renderings):\n" + glossary.strip() + "\n"


def _context_clause(context: str) -> str:
    if not context or not context.strip():
        return ""
    return (
        "\nDialogue from the previous page, for continuity of tone and speech levels "
        "(do NOT translate it again):\n" + context.strip() + "\n"
    )


def _build_prompt(glossary: str, include_sfx: bool, context: str = "", rtl: bool = True) -> str:
    sfx = ", and sound effects (SFX) drawn in the art" if include_sfx else " (ignore sound effects drawn in the art)"
    return PROMPT.format(
        sfx_clause=sfx,
        order_clause=_order_clause(rtl),
        context_clause=_context_clause(context),
        glossary_clause=_glossary_clause(glossary),
    )


class ContentBlocked(RuntimeError):
    """Gemini 안전 필터에 걸려 응답이 차단됨"""


class OutputTruncated(RuntimeError):
    """응답이 최대 토큰 제한에 도달해 잘림"""


MODES = {
    "auto": "자동 (페이지 전송 → 차단되면 텍스트만)",
    "page": "페이지 전체 전송",
    "text": "텍스트만 전송 (말풍선만 잘라서)",
}


def _client(api_key: Optional[str], service_tier: Optional[str] = None, model: str = ""):
    if local_llm.is_local(model):
        return None  # 로컬 모델은 API를 쓰지 않는다
    from google import genai
    from google.genai import types

    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Gemini API 키가 없습니다. --api-key 옵션이나 GEMINI_API_KEY 환경변수를 설정하세요.")
    timeout_ms = 900_000 if (service_tier or "").strip().lower() == "flex" else 180_000
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))


def _safety_settings():
    """API에서 조절 가능한 안전 필터를 모두 가장 낮게. (아동 관련 등 일부 필터는 끌 수 없음)"""
    from google.genai import types

    cats = [
        types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
    ]
    return [types.SafetySetting(category=c, threshold=types.HarmBlockThreshold.BLOCK_NONE) for c in cats]


_BLOCK_FINISH = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "SPII"}


def _sleep_interruptible(seconds: float, stop_event: Optional[threading.Event] = None) -> None:
    if stop_event is not None:
        if stop_event.wait(seconds):
            raise InterruptedError("작업이 중지되었습니다.")
    else:
        time.sleep(seconds)


def _thinking_config(level: Optional[str]):
    """thinking_level 문자열을 google.genai.types.ThinkingConfig 로 변환. 'auto'/빈값이면 None."""
    norm = (level or "").strip().lower()
    if not norm or norm == "auto":
        return None
    from google.genai import types

    enum_cls = getattr(types, "ThinkingLevel", None)
    if enum_cls is None:
        return None
    mapping = {
        "minimal": enum_cls.MINIMAL,
        "low": enum_cls.LOW,
        "medium": enum_cls.MEDIUM,
        "high": enum_cls.HIGH,
        "xhigh": getattr(enum_cls, "XHIGH", enum_cls.HIGH),
    }
    val = mapping.get(norm)
    if val is None:
        return None
    return types.ThinkingConfig(thinking_level=val)


def _service_tier_value(tier: Optional[str]):
    """service_tier 문자열을 google.genai.types.ServiceTier 로 변환. 'standard'/빈값이면 None."""
    norm = (tier or "").strip().lower()
    if not norm or norm == "standard":
        return None
    from google.genai import types

    enum_cls = getattr(types, "ServiceTier", None)
    if enum_cls is None:
        return None
    if norm not in ("flex", "priority"):
        return None
    # SDK 1.69는 SERVICE_TIER_FLEX, 1.71 이상은 FLEX
    up = norm.upper()
    return getattr(enum_cls, up, None) or getattr(enum_cls, f"SERVICE_TIER_{up}", None)


def _record_usage(resp, usage_out: Optional[dict]) -> None:
    """응답의 usage_metadata(토큰 수)를 usage_out에 누적한다."""
    meta = getattr(resp, "usage_metadata", None)
    if meta is None or usage_out is None:
        return
    entry = {
        "prompt": int(getattr(meta, "prompt_token_count", 0) or 0),
        "output": int(getattr(meta, "candidates_token_count", 0) or 0),
        "thought": int(getattr(meta, "thoughts_token_count", 0) or 0),
        "cached": int(getattr(meta, "cached_content_token_count", 0) or 0),
        "calls": 1,
    }
    merge_usage(usage_out, entry)


def _call_gemini(
    client,
    model: str,
    contents: list,
    schema,
    retries: int = 3,
    log: Optional[Callable[[str], None]] = None,
    stop_event: Optional[threading.Event] = None,
    thinking_level: Optional[str] = None,
    service_tier: Optional[str] = None,
    usage_out: Optional[dict] = None,
):
    """구조화 출력 호출 + 차단 감지 + 재시도. 차단이면 ContentBlocked (재시도 안 함)."""
    if local_llm.is_local(model):
        try:
            return local_llm.generate(contents, schema, log=log, stop_event=stop_event, usage_out=usage_out)
        except local_llm.LocalTruncated as e:
            raise OutputTruncated(str(e)) from e
    from google.genai import types

    use_safety = True
    use_thinking = _thinking_config(thinking_level) is not None
    use_tier = _service_tier_value(service_tier) is not None
    if not use_tier and (service_tier or "").strip().lower() not in ("", "standard") and log:
        log(f"설치된 google-genai가 service_tier='{service_tier}'를 지원하지 않아 표준 요금으로 요청합니다 (1.69 이상 필요).")
    use_media_res = any(getattr(c, "media_resolution", None) is not None for c in contents)
    last_err: Exception | None = None
    attempt = rate_waits = 0
    while attempt < retries:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("작업이 중지되었습니다.")
        try:
            cfg = dict(response_mime_type="application/json", response_schema=schema)
            if use_safety:
                cfg["safety_settings"] = _safety_settings()
            if use_thinking:
                tc = _thinking_config(thinking_level)
                if tc is not None:
                    cfg["thinking_config"] = tc
            if use_tier:
                st = _service_tier_value(service_tier)
                if st is not None:
                    cfg["service_tier"] = st
            resp = client.models.generate_content(
                model=model, contents=contents, config=types.GenerateContentConfig(**cfg)
            )
            _record_usage(resp, usage_out)
            pf = getattr(resp, "prompt_feedback", None)
            if pf is not None and getattr(pf, "block_reason", None):
                raise ContentBlocked(f"입력 차단 ({pf.block_reason})")
            cand = (resp.candidates or [None])[0]
            fr = str(getattr(cand, "finish_reason", "") or "").split(".")[-1]
            if fr in _BLOCK_FINISH:
                raise ContentBlocked(f"응답 차단 ({fr})")
            if fr == "MAX_TOKENS":
                if resp.parsed is not None:
                    if log:
                        log("응답이 최대 토큰 제한(MAX_TOKENS)에 도달했습니다. 일부 대사가 누락될 수 있습니다.")
                    return resp.parsed
                raise OutputTruncated(
                    "응답이 최대 토큰 제한(MAX_TOKENS)으로 잘렸습니다. 이미지가 너무 길거나 대사가 많습니다."
                )
            if resp.parsed is not None:
                return resp.parsed
            if not resp.text:
                raise ContentBlocked("응답이 비어 있음 (필터에 걸렸을 가능성)")
            return schema(**json.loads(resp.text)) if isinstance(schema, type) else json.loads(resp.text)
        except (ContentBlocked, InterruptedError, OutputTruncated):
            raise
        except Exception as e:
            msg = str(e).lower()
            if use_media_res and "media_resolution" in msg.replace(" ", "_") and (
                "400" in msg or "invalid" in msg or "not supported" in msg or "unsupported" in msg
            ):
                use_media_res = False  # 이미지별 해상도 지정을 거부하는 모델이면 기본 해상도로 다시
                contents = _without_media_resolution(contents)
                if log:
                    log(f"모델({model})이 이미지별 해상도 지정을 지원하지 않아 기본 해상도로 재시도합니다.")
                continue
            if use_safety and "safety" in msg and ("400" in msg or "invalid" in msg):
                use_safety = False  # 이 모델이 안전 설정을 거부하면 설정 없이 다시
                continue
            if use_thinking and "thinking" in msg and ("400" in msg or "invalid" in msg or "not supported" in msg or "unsupported" in msg):
                use_thinking = False  # 이 모델이 thinking_level 설정을 지원하지 않으면 기본값으로 다시
                if log:
                    log(f"모델({model})이 thinking_level='{thinking_level}'을 지원하지 않아 기본값으로 재시도합니다.")
                continue
            if use_tier and ("service_tier" in msg or "servicetier" in msg or "flex" in msg) and ("400" in msg or "invalid" in msg or "not supported" in msg or "unsupported" in msg):
                use_tier = False
                if log:
                    log(f"모델({model})이 service_tier='{service_tier}'를 지원하지 않아 표준(standard)으로 재시도합니다.")
                continue
            if "api key not valid" in msg or "api_key_invalid" in msg or "permission_denied" in msg:
                raise RuntimeError(f"API 키 오류: {e}")
            last_err = e
            if (
                "429" in msg
                or "resource_exhausted" in msg
                or ("rate" in msg and "limit" in msg)
                or "503" in msg
                or "unavailable" in msg
                or "overloaded" in msg
            ):
                # 속도 제한 / Flex 혼잡: 서버가 알려준 대기 시간(없으면 점점 길게)만큼 쉬고 다시. 최대 6번
                rate_waits += 1
                if rate_waits > 6:
                    break
                m = re.search(r"retry(?:delay)?[^0-9]{0,20}(\d+(?:\.\d+)?)\s*s", msg)
                wait = min(90.0, float(m.group(1))) if m else min(60.0, 5.0 * 2 ** (rate_waits - 1))
                if log:
                    label = "요청 제한(429)" if ("429" in msg or "resource_exhausted" in msg or "rate" in msg) else "서버 혼잡(503)"
                    log(f"{label} — {wait:.0f}초 후 재시도 ({rate_waits}/6)…")
                _sleep_interruptible(wait + random.uniform(0.5, 2.0), stop_event)
                continue
            attempt += 1
            if attempt < retries:
                _sleep_interruptible(2 * attempt + random.uniform(0, 1), stop_event)
    raise RuntimeError(f"Gemini 호출 실패: {last_err}")


# 말풍선만 잘라 보내는 작은 이미지의 해상도. Gemini 3 이상은 이미지 1장마다 정해진 토큰을 매기므로
# (기본 약 1,120 · low 약 280) 여러 장을 보내는 잘라 보내기는 low로 입력 토큰을 약 1/4로 줄인다.
CROP_MEDIA_RESOLUTION = "low"


def _jpeg_part(img: Image.Image, media_resolution: Optional[str] = None):
    from google.genai import types

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=95)
    blob = types.Blob(data=buf.getvalue(), mime_type="image/jpeg")
    level = getattr(types, "PartMediaResolutionLevel", None)
    if media_resolution and level is not None and hasattr(types, "PartMediaResolution"):
        lv = getattr(level, f"MEDIA_RESOLUTION_{media_resolution.upper()}", None)
        if lv is not None:
            return types.Part(inline_data=blob, media_resolution=types.PartMediaResolution(level=lv))
    return types.Part(inline_data=blob)


def _without_media_resolution(contents: list) -> list:
    """이미지별 해상도 지정을 지원하지 않는 모델용: 지정을 뺀 사본"""
    out = []
    for c in contents:
        if getattr(c, "media_resolution", None) is not None and hasattr(c, "model_copy"):
            c = c.model_copy(update={"media_resolution": None})
        out.append(c)
    return out


def _names(raw) -> list[tuple[str, str]]:
    out = []
    for n in raw or []:
        n = n if isinstance(n, _Name) else _Name(**n)
        if n.original.strip() and n.korean.strip():
            out.append((n.original.strip(), n.korean.strip()))
    return out


def detect_and_translate(
    image: Image.Image,
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    glossary: str = "",
    include_sfx: bool = False,
    retries: int = 3,
    context: str = "",
    log: Optional[Callable[[str], None]] = None,
    stop_event: Optional[threading.Event] = None,
    rtl: bool = True,
    thinking_level: Optional[str] = None,
    service_tier: Optional[str] = None,
    usage_out: Optional[dict] = None,
) -> tuple[list[Region], list[tuple[str, str]]]:
    """[페이지 모드] 이미지를 통째로 보내 (Region 목록, 고유명사 목록)을 돌려준다."""
    client = _client(api_key, service_tier=service_tier, model=model)
    W, H = image.size
    res = _call_gemini(
        client,
        model,
        [_jpeg_part(image), _build_prompt(glossary, include_sfx, context, rtl=rtl)],
        _PageResult,
        retries,
        log=log,
        stop_event=stop_event,
        thinking_level=thinking_level,
        service_tier=service_tier,
        usage_out=usage_out,
    )
    res = res if isinstance(res, _PageResult) else _PageResult(**res)
    regions: list[Region] = []
    for it in res.items:
        if len(it.box_2d) != 4 or not it.translation.strip():
            continue
        ymin, xmin, ymax, xmax = it.box_2d
        x1, x2 = sorted((int(xmin / 1000 * W), int(xmax / 1000 * W)))
        y1, y2 = sorted((int(ymin / 1000 * H), int(ymax / 1000 * H)))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        kind = it.kind.strip().lower()
        if kind == "sfx" and not include_sfx:
            continue
        regions.append(Region(x1, y1, x2, y2, it.original, it.translation.strip(), kind))
    return regions, _names(res.names)


# ---------------------------------------------------------------------------
# 1-B) 텍스트만 모드: 로컬에서 말풍선 찾기 → 말풍선만 잘라서 Gemini로
# ---------------------------------------------------------------------------


def detect_bubbles_local(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """OpenCV로 흰 말풍선/나레이션 상자를 찾아 그 안의 글자 영역 박스를 돌려준다.

    원리: 밝은 영역(말풍선 내부) 중 크기가 적당하고, 안쪽에 작은 어두운 덩어리(글자)가
    여러 개 '구멍'으로 박혀 있는 것을 말풍선으로 본다. 그림 위 효과음은 못 찾는다.
    """
    gray = np.asarray(image.convert("L"))
    H, W = gray.shape
    bright = (gray > 200).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=4)
    page_area = H * W
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 0.0015 * page_area or area > 0.12 * page_area or w < 30 or h < 30:
            continue
        if x == 0 or y == 0 or x + w >= W or y + h >= H:  # 페이지 여백 등
            continue
        comp = (labels[y : y + h, x : x + w] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(comp)
        cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
        if filled.sum() / (w * h) < 0.45:  # 말풍선은 대체로 통통한 모양
            continue
        holes = (filled & (1 - comp)).astype(np.uint8)
        ratio = holes.sum() / max(1, filled.sum())
        if not (0.01 < ratio < 0.45):
            continue
        hn, _, hst, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
        if hn - 1 < 2:
            continue
        sizes = np.maximum(hst[1:, 2], hst[1:, 3])
        if np.median(sizes) > 0.35 * min(w, h):  # 구멍이 크면 글자가 아니라 그림
            continue
        ys, xs = np.nonzero(holes)
        boxes.append((x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1))
    return boxes


def _reading_order(boxes, H: int, rtl: bool = True):
    """대략적인 읽는 순서: 위→아래 띠로 묶고, 띠 안에서 오른쪽→왼쪽(일본 만화) 정렬"""
    band = max(1, H // 10)
    return sorted(boxes, key=lambda b: ((b[1] + b[3]) // 2 // band, -b[2] if rtl else b[0]))


class _CropResult(BaseModel):
    id: int
    original: str
    translation: str
    kind: KindType = Field(default="bubble", description="one of: bubble, narration, sfx, sign")


class _CropPage(BaseModel):
    items: list[_CropResult]
    names: list[_Name] = Field(default_factory=list)


CROP_PROMPT = """You are a professional comic/manga translator working into Korean.
The images above are text crops cut out of ONE comic page, numbered in approximate reading order.
{order_clause}
Return "items", one per numbered crop with the same id:
- original: transcribe the text exactly (read vertical Japanese top-to-bottom, right-to-left).
- translation: natural, fluent Korean like a good Korean scanlation team would write.
  Treat all crops as one continuous conversation so the dialogue flows, keep speech levels (반말/존댓말)
  consistent, keep it concise enough to fit the same bubble, no notes, brackets or "/" separators.
- kind: "bubble", "narration", "sfx", or "sign".
- If a crop contains no readable text, or the text is already Korean, return an empty translation.
Also return "names": proper nouns in these crops with the Korean rendering you used.
{context_clause}{glossary_clause}"""


def translate_crops(
    image: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    glossary: str = "",
    retries: int = 3,
    context: str = "",
    log: Optional[Callable[[str], None]] = None,
    stop_event: Optional[threading.Event] = None,
    rtl: bool = True,
    thinking_level: Optional[str] = None,
    service_tier: Optional[str] = None,
    usage_out: Optional[dict] = None,
) -> tuple[list[Region], list[tuple[str, str]]]:
    """[텍스트만 모드] 글자 부분만 잘라서 번호와 함께 보낸다. 그림은 전송되지 않는다.
    GUI에서 직접 그린 새 박스를 번역할 때도 사용."""
    if not boxes:
        return [], []
    client = _client(api_key, service_tier=service_tier, model=model)
    W, H = image.size
    contents: list = []
    for i, (x1, y1, x2, y2) in enumerate(boxes, 1):
        p = 8
        crop = image.crop((max(0, x1 - p), max(0, y1 - p), min(W, x2 + p), min(H, y2 + p)))
        if crop.height < 96 and crop.width < 96:  # 작은 글자는 키워서 인식률 향상
            crop = crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS)
        contents += [f"[{i}]", _jpeg_part(crop, CROP_MEDIA_RESOLUTION)]
    contents.append(
        CROP_PROMPT.format(
            order_clause=_order_clause(rtl),
            context_clause=_context_clause(context),
            glossary_clause=_glossary_clause(glossary),
        )
    )

    res = _call_gemini(
        client,
        model,
        contents,
        _CropPage,
        retries,
        log=log,
        stop_event=stop_event,
        thinking_level=thinking_level,
        service_tier=service_tier,
        usage_out=usage_out,
    )
    res = res if isinstance(res, _CropPage) else _CropPage(**res)
    regions = []
    seen_ids: set[int] = set()
    for it in res.items:
        if it.id in seen_ids:
            continue
        if 1 <= it.id <= len(boxes) and it.translation.strip():
            seen_ids.add(it.id)
            x1, y1, x2, y2 = boxes[it.id - 1]
            raw_kind = str(it.kind or "bubble").strip().lower()
            kind = raw_kind if raw_kind in VALID_KINDS else "bubble"
            regions.append(Region(x1, y1, x2, y2, it.original, it.translation.strip(), kind))
    return regions, _names(res.names)


def translate_text_only(
    image,
    api_key=None,
    model=DEFAULT_MODEL,
    glossary="",
    context="",
    log: Optional[Callable[[str], None]] = None,
    stop_event: Optional[threading.Event] = None,
    rtl: bool = True,
    thinking_level: Optional[str] = None,
    service_tier: Optional[str] = None,
    usage_out: Optional[dict] = None,
):
    boxes = _reading_order(detect_bubbles_local(image), image.height, rtl=rtl)
    return translate_crops(
        image,
        boxes,
        api_key,
        model,
        glossary,
        context=context,
        log=log,
        stop_event=stop_event,
        rtl=rtl,
        thinking_level=thinking_level,
        service_tier=service_tier,
        usage_out=usage_out,
    )


# ---------------------------------------------------------------------------
# 1-C) 로컬 감지 + 페이지 문맥 번역: 위치는 로컬 모델, 번역은 Gemini가 페이지를 보고
# ---------------------------------------------------------------------------


class _BoxResult(BaseModel):
    id: int
    original: str
    translation: str
    kind: KindType = Field(description="one of: bubble, narration, sfx, sign")


class _BoxPage(BaseModel):
    items: list[_BoxResult]
    names: list[_Name] = Field(default_factory=list)


BOX_PROMPT = """You are a professional comic/manga translator and letterer working into Korean.

A text detector has marked the text on this comic page with numbered red boxes.
{order_clause}
Their positions, as [ymin, xmin, ymax, xmax] normalized to 0-1000, are:
{box_list}

Return "items", one per box id:
- original: the text inside that box exactly as written (vertical Japanese: top-to-bottom, right-to-left).
- translation: natural, fluent Korean like a good Korean scanlation team would write.
  Use the artwork to understand who is speaking, their mood, and the reading order between panels.
  Keep speech levels (반말/존댓말) consistent per character, keep it concise enough to fit the same bubble,
  no notes or brackets. Use natural Korean onomatopoeia for sound effects.
- kind: "bubble", "narration", "sfx", or "sign".
- Translate each box separately; never use "/" to join text from other boxes.
- If a box contains no real text (false detection), or the text is already Korean, page numbers,
  credits or watermarks, return an empty translation.{sfx_clause}

Also return "names": proper nouns on this page with the Korean rendering you used.
{context_clause}{glossary_clause}"""


def _label_pos(box, tw: int, th: int, W: int, H: int, avoid) -> tuple[int, int]:
    """번호 라벨(tw x th)의 왼쪽 위 좌표. 박스 둘레 후보 중 avoid(글자 박스·다른 라벨)를 가장 덜 덮는 곳"""
    x1, y1, x2, y2 = box
    best, best_cost = (0, 0), None
    for lx, ly in (
        (x1, y1 - th), (x2 - tw, y1 - th),  # 위
        (x1, y2), (x2 - tw, y2),  # 아래
        (x1 - tw, y1), (x2, y1), (x1 - tw, y2 - th), (x2, y2 - th),  # 왼쪽·오른쪽
    ):  # fmt: skip
        lx, ly = max(0, min(lx, W - tw)), max(0, min(ly, H - th))
        cost = sum(
            max(0, min(lx + tw, a[2]) - max(lx, a[0])) * max(0, min(ly + th, a[3]) - max(ly, a[1])) for a in avoid
        )
        if best_cost is None or cost < best_cost:
            best, best_cost = (lx, ly), cost
        if cost == 0:
            break
    return best


def _draw_box_markers(image: Image.Image, boxes) -> Image.Image:
    """박스 바깥쪽에 번호 달린 빨간 테두리를 그린 사본 (글자를 가리지 않게 여백을 둠)"""
    from PIL import ImageDraw

    im = image.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    W, H = im.size
    lw = max(2, W // 500)
    fs = max(14, W // 60)
    try:
        f = ImageFont.truetype(find_korean_font(), fs)
    except Exception:
        f = ImageFont.load_default()
    p = lw + 3
    for x1, y1, x2, y2 in boxes:
        d.rectangle((max(0, x1 - p), max(0, y1 - p), min(W - 1, x2 + p), min(H - 1, y2 + p)), outline=(255, 0, 0), width=lw)
    # 라벨은 테두리를 모두 그린 뒤에 올린다 (이웃 박스의 테두리가 번호를 가리지 않게)
    avoid = [tuple(b) for b in boxes]
    for i, (x1, y1, x2, y2) in enumerate(boxes, 1):
        label = str(i)
        tw, th = int(f.getlength(label)) + 6, fs + 4
        lx, ly = _label_pos((x1 - p, y1 - p, x2 + p, y2 + p), tw + 1, th + 1, W, H, avoid)
        avoid.append((lx, ly, lx + tw + 1, ly + th + 1))
        d.rectangle((lx, ly, lx + tw, ly + th), fill=(255, 0, 0))
        d.text((lx + 3, ly + 1), label, fill=(255, 255, 255), font=f)
    return im


def translate_boxes_with_page(
    image: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    glossary: str = "",
    include_sfx: bool = False,
    retries: int = 3,
    context: str = "",
    log: Optional[Callable[[str], None]] = None,
    stop_event: Optional[threading.Event] = None,
    rtl: bool = True,
    thinking_level: Optional[str] = None,
    service_tier: Optional[str] = None,
    usage_out: Optional[dict] = None,
) -> tuple[list[Region], list[tuple[str, str]]]:
    """로컬 감지 박스에 번호를 그려 페이지째 보내고, 번호별 번역을 받는다."""
    if not boxes:
        return [], []
    client = _client(api_key, service_tier=service_tier, model=model)
    W, H = image.size
    box_list = "\n".join(
        f"{i}: [{int(y1 / H * 1000)}, {int(x1 / W * 1000)}, {int(y2 / H * 1000)}, {int(x2 / W * 1000)}]"
        for i, (x1, y1, x2, y2) in enumerate(boxes, 1)
    )
    sfx = "" if include_sfx else '\n- For sound effects drawn in the art (kind "sfx"), return an empty translation.'
    prompt = BOX_PROMPT.format(
        order_clause=_order_clause(rtl),
        box_list=box_list,
        sfx_clause=sfx,
        context_clause=_context_clause(context),
        glossary_clause=_glossary_clause(glossary),
    )
    res = _call_gemini(
        client,
        model,
        [_jpeg_part(_draw_box_markers(image, boxes)), prompt],
        _BoxPage,
        retries,
        log=log,
        stop_event=stop_event,
        thinking_level=thinking_level,
        service_tier=service_tier,
        usage_out=usage_out,
    )
    res = res if isinstance(res, _BoxPage) else _BoxPage(**res)
    regions = []
    seen_ids: set[int] = set()
    for it in res.items:
        if it.id in seen_ids:
            continue
        raw_kind = str(it.kind or "bubble").strip().lower()
        kind = raw_kind if raw_kind in VALID_KINDS else "bubble"
        if 1 <= it.id <= len(boxes) and it.translation.strip() and (include_sfx or kind != "sfx"):
            seen_ids.add(it.id)
            x1, y1, x2, y2 = boxes[it.id - 1]
            regions.append(Region(x1, y1, x2, y2, it.original, it.translation.strip(), kind))
    return regions, _names(res.names)


# ---------------------------------------------------------------------------
# 용어집 / 문맥 도우미
# ---------------------------------------------------------------------------


def parse_glossary(text: str) -> dict[str, str]:
    """'원문 = 번역' 줄들을 dict로. 형식이 다른 줄(설명문)은 무시."""
    out = {}
    for line in (text or "").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out


def merge_glossary(user_text: str, auto: dict[str, str]) -> str:
    """사용자 용어집 + 자동 수집 용어. 사용자가 적은 항목이 우선."""
    user = parse_glossary(user_text)
    extra = [f"{k} = {v}" for k, v in auto.items() if k not in user]
    parts = [user_text.strip()] if user_text and user_text.strip() else []
    if extra:
        parts.append("\n".join(extra))
    return "\n".join(parts)


def build_context(regions: list[Region], max_lines: int = 15) -> str:
    """앞 페이지 대사를 '원문 → 번역' 줄로"""
    lines = [
        f"{r.original.replace(chr(10), ' ')} → {r.translation.replace(chr(10), ' ')}"
        for r in regions
        if r.kind != "sfx" and r.translation.strip()
    ]
    return "\n".join(lines[-max_lines:])


# ---------------------------------------------------------------------------
# 웹툰(세로로 긴 이미지) 분할
# ---------------------------------------------------------------------------


def split_tall_image(img: Image.Image, max_ratio: float = 2.0) -> list[tuple[int, int]]:
    """세로로 긴 이미지를 빈 여백(가로줄이 균일한 구간)에서 잘라 [(y_start, y_end), ...] 반환."""
    W, H = img.size
    chunk = int(W * max_ratio)
    if H <= chunk * 1.25:
        return [(0, H)]

    gray = np.asarray(img.convert("L"), dtype=np.float32)
    row_std = gray.std(axis=1)
    win = 15  # 최소 15줄 이상 연속으로 비어 있는 곳을 선호
    padded = np.pad(row_std, (win // 2, win // 2), mode="edge")
    blank_score = np.lib.stride_tricks.sliding_window_view(padded, win).max(axis=1)

    cuts: list[tuple[int, bool]] = []
    pos = 0
    while H - pos > chunk * 1.25:
        target = pos + chunk
        lo = pos + int(chunk * 0.6)
        hi = min(H - 1, pos + int(chunk * 1.3))
        idx = np.arange(lo, hi)
        cost = blank_score[lo:hi] + 8.0 * np.abs(idx - target) / chunk
        cut = int(lo + np.argmin(cost))
        cuts.append((cut, bool(blank_score[cut] > 5.0)))
        pos = cut

    ov = min(int(W * 0.12), int(chunk * 0.15))
    half = ov // 2
    spans: list[tuple[int, int]] = []
    prev_start = 0
    for cut, needs_overlap in cuts:
        ye = min(H, cut + half) if needs_overlap else cut
        if ye > prev_start:
            spans.append((prev_start, ye))
        prev_start = max(0, cut - half) if needs_overlap else cut
    if H > prev_start:
        spans.append((prev_start, H))
    return spans or [(0, H)]


def _holds(outer, r: Region) -> bool:
    """말풍선 박스 outer가 글자 박스 r을 거의 다 품고 있는지"""
    ix = min(r.x2, outer[2]) - max(r.x1, outer[0])
    iy = min(r.y2, outer[3]) - max(r.y1, outer[1])
    return ix > 0 and iy > 0 and ix * iy >= 0.85 * max(1, r.w * r.h)


def _attach_bubbles(regions: list[Region], bubbles: list) -> None:
    """글자 박스마다 그것을 품은 가장 작은 말풍선 박스를 연결한다."""
    for r in regions:
        fits = [b for b in bubbles if _holds(b, r)]
        r.bubble = list(min(fits, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))) if fits else None


def _shift_y(regions: list[Region], dy: int) -> None:
    """웹툰 조각 안의 좌표를 원본 이미지 좌표로 옮긴다."""
    for r in regions:
        r.y1 += dy
        r.y2 += dy
        if r.bubble is not None:
            r.bubble = [r.bubble[0], r.bubble[1] + dy, r.bubble[2], r.bubble[3] + dy]


def _merge_slice_regions(existing: list[Region], incoming: list[Region], prev_ye: int, cur_ys: int) -> None:
    """겹치는 웹툰 분할 구간에서 중복 감지된 박스를 병합한다."""
    if cur_ys >= prev_ye:
        existing.extend(incoming)
        return
    for r in incoming:
        match_idx = -1
        for idx, e in enumerate(existing):
            if e.y2 <= cur_ys:
                continue
            ix = min(r.x2, e.x2) - max(r.x1, e.x1)
            iy = min(r.y2, e.y2) - max(r.y1, e.y1)
            if ix > 0 and iy > 0 and ix * iy > 0.4 * max(1, min(r.w * r.h, e.w * e.h)):
                match_idx = idx
                break
        if match_idx < 0:
            existing.append(r)
        else:
            e = existing[match_idx]
            prev_clipped = e.y2 >= prev_ye - 4 and r.y1 > cur_ys + 4
            if prev_clipped or r.w * r.h > e.w * e.h:
                existing[match_idx] = r


# ---------------------------------------------------------------------------
# 2) 원문 지우기
# ---------------------------------------------------------------------------


def _region_text_mask(
    gray: np.ndarray, r: Region, thr: int = 60
) -> tuple[np.ndarray, tuple, float, int, np.ndarray]:
    """박스 주변 crop에서 글자 픽셀만 골라낸 마스크를 만든다.

    반환: (crop 크기 마스크, crop 좌표, 배경 밝기, 글자 크기 추정, 바깥 그림 마스크)
    말풍선 테두리처럼 crop 가장자리에 닿는 큰 덩어리는 글자가 아니라고 보고 제외한다.
    바깥 그림 마스크: 그렇게 제외한 덩어리(말풍선 테두리, 모서리에 걸린 말풍선 밖 그림)
    """
    H, W = gray.shape
    pad = max(6, int(0.06 * min(r.w, r.h)))
    x1, y1 = max(0, min(W, r.x1 - pad)), max(0, min(H, r.y1 - pad))
    x2, y2 = max(0, min(W, r.x2 + pad)), max(0, min(H, r.y2 + pad))
    if x2 <= x1 or y2 <= y1:
        empty = np.zeros((0, 0), np.uint8)
        return empty, (x1, y1, x2, y2), 255.0, 0, empty
    crop = gray[y1:y2, x1:x2]
    h, w = crop.shape

    # 배경 밝기 = crop에서 가장 흔한 밝기 (말풍선 흰색이 대부분이므로)
    hist = np.bincount((crop // 8).ravel(), minlength=32)
    bg = float(hist.argmax() * 8 + 4)

    diff = (np.abs(crop.astype(np.int16) - bg) > thr).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(diff, connectivity=8)
    if n <= 1:
        return np.zeros_like(diff), (x1, y1, x2, y2), bg, 0, np.zeros_like(diff)

    xs, ys, cws, chs, areas = stats[1:, 0], stats[1:, 1], stats[1:, 2], stats[1:, 3], stats[1:, 4]
    sizes = np.maximum(cws, chs)
    touches = (xs == 0) | (ys == 0) | (xs + cws >= w) | (ys + chs >= h)

    # 스크린톤/망점 배경: 아주 작은 점이 잔뜩 있으면 큰 덩어리(글자)만 글자로 인정
    textured = int((areas <= 16).sum()) > 40
    noise = (sizes < max(6, 0.15 * min(r.w, r.h))) if textured else np.zeros_like(touches)

    interior = sizes[~touches & ~noise & (areas > 3)]
    # 글자 크기 추정: 박스가 빡빡하면 글자도 가장자리에 닿으므로, 긴 선(말풍선 테두리)만 빼고 모두 사용
    # 세로쓰기에서 위아래 글자가 붙어 한 덩어리가 되면 길쭉해지므로, 길쭉한 덩어리는 짧은 변을 글자 크기로 봄
    elong = np.maximum(cws, chs) > 1.4 * np.maximum(1, np.minimum(cws, chs))
    gsz = np.where(elong, np.minimum(cws, chs), sizes)
    is_cand = ~noise & (areas > 3) & (sizes < 0.7 * max(w, h))

    def estimate(sel: np.ndarray) -> int:
        vals = gsz[sel] if sel.any() else interior
        return int(np.percentile(vals, 90)) if len(vals) else 0

    glyph = estimate(is_cand)

    # 가장자리에 닿더라도 글자 크기 정도의 작은 덩어리는 (박스가 글자를 살짝 자른 경우) 유지
    limit = glyph * 2.5 if glyph else 0
    outside = touches & (sizes > limit)
    # crop 안에서는 작아 보여도 밖으로 크게 이어지면 말풍선 모서리에 걸린 바깥 그림/테두리다.
    # (글자로 보고 지우면 말풍선 밖에 흰 사각형 모서리가 생김) → 더 넓은 창에서 실제 크기를 잰다
    unsure = np.nonzero(touches & ~outside & ~noise)[0]
    if len(unsure):
        mg = int(limit) + 8
        ox1, oy1, ox2, oy2 = max(0, x1 - mg), max(0, y1 - mg), min(W, x2 + mg), min(H, y2 + mg)
        wide = (np.abs(gray[oy1:oy2, ox1:ox2].astype(np.int16) - bg) > thr).astype(np.uint8)
        _, wlab, wst, _ = cv2.connectedComponentsWithStats(wide, connectivity=8)
        wlab = wlab[y1 - oy1 : y2 - oy1, x1 - ox1 : x2 - ox1]
        for i in unsure:
            bx, by, bw, bh = xs[i], ys[i], cws[i], chs[i]
            sub = labels[by : by + bh, bx : bx + bw] == i + 1
            k = int(wlab[by : by + bh, bx : bx + bw][sub][0])
            outside[i] = max(wst[k, cv2.CC_STAT_WIDTH], wst[k, cv2.CC_STAT_HEIGHT]) > limit
        if (is_cand & ~outside).any():
            glyph = estimate(is_cand & ~outside)
    mask = np.concatenate([[False], ~(outside | noise)])[labels].astype(np.uint8) * 255
    art = np.concatenate([[False], outside & ~noise])[labels].astype(np.uint8) * 255

    # 안티앨리어싱 테두리까지 지우도록 팽창. 효과음은 흰 외곽선까지 덮도록 더 크게
    it = 2 + (glyph // 15 if r.kind in ("sfx", "sign") or textured else 0)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=it)
    mask[art > 0] = 0  # 팽창이 말풍선 테두리를 갉아먹지 않게
    return mask, (x1, y1, x2, y2), bg, glyph, art


WARN_TEXT = {
    "box_too_big": "감지 박스가 비정상적으로 커서 원문을 지우지 않았어요. 박스 편집(B)으로 크기를 맞춰 주세요.",
    "erase_too_wide": "지울 범위가 그림까지 넓게 잡혀서 건너뛰었어요. 박스를 글자에 맞게 줄여 주세요.",
    "art_text": "그림 위 글자로 보여서 원문을 지우지 않았어요. 로컬 감지 모델을 받으면 글자만 정확히 지워요 (또는 종류를 '효과음'으로 바꾸면 지움).",
}


def flag_suspicious(regions: list[Region], W: int, H: int) -> None:
    """글자 박스로 보기엔 너무 큰 박스(여러 말풍선을 합쳐 잡은 경우 등)에 경고 표시"""
    for r in regions:
        if r.w * r.h > 0.12 * W * H or r.h > 0.55 * H or r.w > 0.75 * W:
            r.warn = "box_too_big"


def _extract_text_color(
    orig_bgr: np.ndarray, mask: np.ndarray, bg_bgr: Optional[np.ndarray]
) -> Optional[list[int]]:
    """원문 글자 마스크 내부에서 유채색 글자 대표색(RGB)을 추출한다. 무채색(흑백)이면 None."""
    if not mask.any() or orig_bgr.size == 0:
        return None
    core = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    if not core.any():
        core = mask
    fg = orig_bgr[core > 0]
    if fg.size == 0:
        return None
    if bg_bgr is not None:
        dist = np.abs(fg.astype(np.int16) - bg_bgr.astype(np.int16)).sum(axis=1)
        fg_far = fg[dist >= 35]
        if len(fg_far) >= 4:
            fg = fg_far
    med = np.median(fg, axis=0)
    r, g, b = int(round(float(med[2]))), int(round(float(med[1]))), int(round(float(med[0])))
    if max(r, g, b) - min(r, g, b) < 35:
        return None
    return [r, g, b]


def _fit_gradient_fill(crop: np.ndarray, mask: np.ndarray, bg_mask: np.ndarray) -> Optional[np.ndarray]:
    """배경이 매끄러운 선형 그라데이션(말풍선/나레이션)이면 평면 근사로 글자 픽셀 값을 반환한다.

    bg_mask: 배경 표본으로 쓸 픽셀 (글자와 말풍선 밖 그림 제외)"""
    if int(bg_mask.sum()) < max(24, int(0.25 * mask.size)):
        return None
    h, w = mask.shape
    ys, xs = np.nonzero(bg_mask)
    X = np.column_stack([xs / max(1, w), ys / max(1, h), np.ones(len(xs), dtype=np.float32)]).astype(np.float32)
    y_vals = crop[bg_mask].astype(np.float32)
    try:
        coeffs, *_ = np.linalg.lstsq(X, y_vals, rcond=None)
    except np.linalg.LinAlgError:
        return None
    err = np.abs(y_vals - X @ coeffs)
    if float(np.percentile(err, 90)) >= 10.0 or float(err.std(axis=0).max()) >= 8.0:
        return None
    mys, mxs = np.nonzero(mask > 0)
    Xm = np.column_stack([mxs / max(1, w), mys / max(1, h), np.ones(len(mxs), dtype=np.float32)]).astype(np.float32)
    return np.clip(Xm @ coeffs, 0, 255).astype(np.uint8)


def _text_angle(mask: np.ndarray) -> float:
    """글자 마스크의 주축 기울기(도, 시계 방향이 +). 가로로 놓인 글은 수평선, 세로로 놓인 글은 수직선 기준.

    정사각형에 가까운 글자는 방향을 알 수 없고, 틀리게 돌리면 더 어색하므로 확실할 때만 0이 아닌 값을 준다."""
    pts = cv2.findNonZero((mask > 0).astype(np.uint8))
    if pts is None or len(pts) < 60:
        return 0.0
    (_, (w, h), a) = cv2.minAreaRect(pts)
    if min(w, h) < 4 or max(w, h) < 1.5 * min(w, h):
        return 0.0
    if w < h:
        a += 90
    a = (a + 90) % 180 - 90  # 긴 변과 수평선 사이 각도
    if abs(a) > 55:  # 수직에 가까우면 세로로 놓인 글. 45도 근처는 가로글로 본다 (반대로 돌아가는 것 방지)
        a -= math.copysign(90, a)
    _, _, bw, bh = cv2.boundingRect(pts)
    # 똑바로 선 사각형보다 확실히 꼭 맞을 때만 기울어진 것으로 본다 (삐져나온 획 때문에 생기는 가짜 기울기 방지)
    if abs(a) < 4 or w * h > 0.88 * bw * bh:
        return 0.0
    return round(float(a), 1)


def _mask_dilate_iters(W: int, H: int) -> int:
    """감지 모델 글자 마스크의 팽창 횟수. 해상도가 높을수록 글자 테두리의 번짐도 넓어서 더 키운다.
    2보다 줄이면 저해상도에서도 글자 테두리가 남는다. 펼침면(두 쪽)은 짧은 변 기준이라 과하게 커지지 않음"""
    return max(2, min(5, round(min(W, H) / 900)))


def clean_text(
    img_bgr: np.ndarray,
    regions: list[Region],
    text_mask: Optional[np.ndarray] = None,
    use_lama: bool = False,
) -> np.ndarray:
    """모든 영역의 원문을 지운 이미지를 반환. 각 Region의 glyph_size/text_color도 채운다.

    text_mask: 로컬 감지 모델이 만든 글자 픽셀 마스크(있으면 더 정확하게 지움)
    use_lama : 그림 위 글자를 LaMa로 복원 (모델 없으면 OpenCV로 대체)
    """
    out = img_bgr.copy()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    inpaint_mask = np.zeros(gray.shape, np.uint8)

    H, W = gray.shape
    tm_iters = _mask_dilate_iters(W, H)
    for r in regions:
        m, (x1, y1, x2, y2), bg, glyph, art = _region_text_mask(gray, r)
        r.glyph_size = glyph
        r.auto_angle = 0.0
        if r.warn in ("erase_too_wide", "art_text"):
            r.warn = ""  # 매번 다시 판단
        if r.warn == "box_too_big":
            continue  # 박스가 이상하면 그림을 지우지 않고 원본 유지
        tm = None
        if text_mask is not None and text_mask.shape == gray.shape:
            # 감지 모델 마스크는 박스(+약간 여유) 안쪽만 사용
            tm = np.zeros_like(m)
            p = 4
            bx1, by1 = max(x1, r.x1 - p) - x1, max(y1, r.y1 - p) - y1
            bx2, by2 = min(x2, r.x2 + p) - x1, min(y2, r.y2 + p) - y1
            if by2 > by1 and bx2 > bx1:
                tm[by1:by2, bx1:bx2] = text_mask[y1 + by1 : y1 + by2, x1 + bx1 : x1 + bx2]
            if tm.any():
                if r.kind in ("sfx", "sign"):
                    r.auto_angle = _text_angle(tm)
                tm = cv2.dilate(tm, np.ones((3, 3), np.uint8), iterations=tm_iters)
                m = cv2.bitwise_or(m, tm)
        if not m.any():
            r.text_color = None
            continue
        crop = out[y1:y2, x1:x2]
        # 배경 표본에서 말풍선 테두리·바깥 그림은 뺀다. 남는 배경이 적으면(그림 위 글자) 빼지 않음
        bg_px = m == 0
        if art.any():
            inside = bg_px & (cv2.dilate(art, np.ones((3, 3), np.uint8), iterations=2) == 0)
            if int(inside.sum()) >= 0.35 * m.size:
                bg_px = inside
        non_text = crop[bg_px]
        nt_gray = gray[y1:y2, x1:x2][bg_px]
        bg_med = np.median(non_text, axis=0) if len(non_text) > 0 else None
        r.text_color = _extract_text_color(crop, m, bg_med)
        # 말풍선/나레이션 배경 = 균일한 단색(흰/검은 말풍선, 컬러/파스텔 나레이션 박스 포함)
        if len(non_text) > 0:
            max_std = float(non_text.std(axis=0).max())
            med_gray = float(np.median(nt_gray))
            flat = max_std < 14 and (med_gray > 205 or med_gray < 40)
            if not flat and len(non_text) >= 0.25 * m.size and max_std < 8:
                spread = float((np.percentile(non_text, 90, axis=0) - np.percentile(non_text, 10, axis=0)).max())
                flat = spread < 15
        else:
            flat = False
        if flat:
            # 말풍선처럼 배경이 균일하면 배경색으로 바로 채움 (가장 깔끔)
            color = bg_med.astype(np.uint8)
            crop[m > 0] = color
            continue
        if r.kind in ("bubble", "narration"):
            grad_vals = _fit_gradient_fill(crop, m, bg_px)
            if grad_vals is not None:
                crop[m > 0] = grad_vals
                continue

        # 그림 위 글자(효과음 등): 그림을 글자로 착각해 넓게 지우는 사고 방지
        if tm is not None:
            m = tm  # 감지 모델이 글자라고 한 픽셀만 지움
            if not m.any():
                continue
        elif r.kind in ("bubble", "narration"):
            # 대사인데 배경이 그림 → 감지 모델 없이 글자만 골라내기 어려움. 그림 훼손 대신 원본 유지
            r.warn = "art_text"
            continue
        else:
            n_px = int((m > 0).sum())
            limit = 0.55  # 효과음은 굵은 글자+외곽선이라 비율이 큼
            if n_px > limit * m.size or n_px > 0.03 * H * W:
                r.warn = "erase_too_wide"
                continue
        inpaint_mask[y1:y2, x1:x2] |= m

    if inpaint_mask.any():
        done = False
        if use_lama:
            try:
                import models

                if models.is_available("lama"):
                    out = models.lama_inpaint(out, inpaint_mask)
                    done = True
            except Exception as e:
                print(f"LaMa 실패, OpenCV로 대체: {e}")
        if not done:
            out = _inpaint_telea_local(out, inpaint_mask, 5)
    return out


def _mask_patches(mask: np.ndarray, margin: int) -> list[tuple[int, int, int, int]]:
    """마스크의 덩어리들을 margin만큼 넓힌 사각형 목록 (x1, y1, x2, y2). 가까운 덩어리는 하나로 묶인다."""
    H, W = mask.shape
    # 8배 축소(최대값)해서 덩어리를 찾는다. 평균 축소는 작은 점을 0으로 뭉개 버려서 안 됨
    hs, ws = (H + 7) // 8, (W + 7) // 8
    padded = np.zeros((hs * 8, ws * 8), np.uint8)
    padded[:H, :W] = mask > 0
    small = padded.reshape(hs, 8, ws, 8).max(axis=(1, 3))
    pad = max(1, (2 * margin + 7) // 8)
    grown = cv2.dilate(small, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    boxes = []
    for x, y, w, h, _a in stats[1:n]:
        boxes.append((max(0, x * 8 - margin), max(0, y * 8 - margin), min(W, (x + w) * 8 + margin), min(H, (y + h) * 8 + margin)))
    return boxes


def _inpaint_telea_local(img: np.ndarray, mask: np.ndarray, radius: int) -> np.ndarray:
    """cv2.inpaint는 이미지 전체를 훑어서 큰 페이지(웹툰)에서 느리다.
    지울 곳 주변만 잘라서 돌린다. 결과는 반경 밖 픽셀을 쓰지 않으므로 전체 처리와 같다."""
    H, W = mask.shape
    boxes = _mask_patches(mask, 4 * radius + 8)
    if not boxes or sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes) > 0.6 * H * W:
        return cv2.inpaint(img, mask, radius, cv2.INPAINT_TELEA)
    out = img.copy()
    for x1, y1, x2, y2 in boxes:
        out[y1:y2, x1:x2] = cv2.inpaint(img[y1:y2, x1:x2], mask[y1:y2, x1:x2], radius, cv2.INPAINT_TELEA)
    return out


# ---------------------------------------------------------------------------
# 3) 한글 식자
# ---------------------------------------------------------------------------


def find_korean_font(user_font: Optional[str] = None) -> str:
    """사용할 한글 폰트 경로. 우선순위: 직접 지정 > MANGA_FONT 환경변수 > ./fonts 폴더 > OS 기본 폰트"""
    cands: list[str] = []
    if user_font:
        cands.append(user_font)
    if os.environ.get("MANGA_FONT"):
        cands.append(os.environ["MANGA_FONT"])
    import sys

    font_dirs = [Path(__file__).parent / "fonts"]
    if getattr(sys, "frozen", False):  # exe로 실행 중이면 exe 옆 fonts 폴더도 확인
        font_dirs.insert(0, Path(sys.executable).parent / "fonts")
    for font_dir in font_dirs:
        if font_dir.is_dir():
            cands += sorted(str(p) for p in font_dir.iterdir() if p.suffix.lower() in (".ttf", ".otf", ".ttc"))
    sysname = platform.system()
    if sysname == "Windows":
        cands += [r"C:\Windows\Fonts\malgunbd.ttf", r"C:\Windows\Fonts\malgun.ttf"]
    elif sysname == "Darwin":
        cands += ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/Library/Fonts/AppleGothic.ttf"]
    cands += [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ]
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("한글 폰트를 찾지 못했습니다. fonts 폴더에 .ttf/.otf 파일을 넣거나 --font 로 지정하세요.")


def resolve_kind_font(kind: str, default_font: str, font_map: Optional[dict[str, str]] = None) -> str:
    """종류(bubble/narration/sfx/sign)에 맞는 폰트 경로를 반환. 미지정이거나 없으면 기본 폰트 사용."""
    if font_map:
        p = (font_map.get(kind) or "").strip()
        if p and os.path.exists(p):
            return p
    return default_font


_font_local = threading.local()  # 폰트 객체는 스레드마다 따로 (동시 번역 시 안전)


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    cache = getattr(_font_local, "cache", None)
    if cache is None:
        cache = _font_local.cache = {}
    key = (path, size)
    if key not in cache:
        cache[key] = ImageFont.truetype(path, size)
    return cache[key]


_NO_LINE_START = set("?!.,…~)」』】―-—♡♥")


def _measurer(font: ImageFont.FreeTypeFont) -> Callable[[str], float]:
    """같은 폰트로 같은 문자열 폭을 여러 번 재지 않도록 메모이즈한 getlength."""
    memo: dict[str, float] = {}

    def measure(s: str) -> float:
        w = memo.get(s)
        if w is None:
            w = memo[s] = font.getlength(s)
        return w

    return measure


def _tokenize_para(
    para: str,
    measure: Callable[[str], float],
    max_w: float,
    allow_break: bool,
    char_split: bool = False,
) -> Optional[list[tuple[str, bool]]]:
    """문단을 (토큰 문자열, 앞 공백 여부) 목록으로 분해.

    max_w 보다 긴 어절은 allow_break 일 때만 쪼갠다.
    char_split=True 이면 글자 단위로 쪼개(줄 머리 금지 문자는 앞 글자에 붙임) 줄마다 폭이 다른
    배치에서 DP가 각 줄 폭에 맞춰 끊을 위치를 고르게 한다."""
    tokens: list[tuple[str, bool]] = []
    for word in para.split():
        if measure(word) <= max_w:
            tokens.append((word, True))
        elif not allow_break:
            return None
        elif char_split:
            first = True
            for ch in word:
                if not first and ch in _NO_LINE_START:
                    prev, sp = tokens[-1]
                    tokens[-1] = (prev + ch, sp)
                else:
                    tokens.append((ch, first))
                    first = False
        else:
            cur = ""
            first = True
            for ch in word:
                if measure(cur + ch) <= max_w or not cur or ch in _NO_LINE_START:
                    cur += ch
                else:
                    tokens.append((cur, first))
                    first = False
                    cur = ch
            if cur:
                tokens.append((cur, first))
    return tokens


def _segments(
    tokens: list[tuple[str, bool]],
    measure: Callable[[str], float],
    limit: float,
    must_new: Optional[list[bool]] = None,
) -> list[list[tuple[int, str, float]]]:
    """각 시작 토큰 i 에 대해 (끝 j, 줄 문자열, 폭) 후보를 폭이 limit 을 넘는 첫 후보까지 만든다.
    문자열은 이어 붙여 만들고 폭은 한 번만 잰다 (DP가 줄마다 다시 재지 않도록)."""
    M = len(tokens)
    out: list[list[tuple[int, str, float]]] = []
    for i in range(M):
        segs: list[tuple[int, str, float]] = []
        s = tokens[i][0]
        for j in range(i + 1, M + 1):
            if j > i + 1:
                if must_new is not None and must_new[j - 1]:
                    break
                tok, sp = tokens[j - 1]
                s = s + (" " if sp else "") + tok
            w = measure(s)
            segs.append((j, s, w))
            if w > limit:
                break
        out.append(segs)
    return out


def _wrap(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_w: float,
    allow_break: bool = True,
    measure: Optional[Callable[[str], float]] = None,
) -> Optional[list[str]]:
    """균형(DP) 줄바꿈: 최소 줄 수를 유지하면서 줄 길이 편차와 1~2글자 고아 줄을 최소화.
    번역문의 \\n 은 그대로 존중. allow_break=False 이면 어절이 안 들어갈 때 None 반환."""
    measure = measure or _measurer(font)
    lines: list[str] = []
    denom = max(1.0, float(max_w))
    for para in text.split("\n"):
        tokens = _tokenize_para(para, measure, max_w, allow_break)
        if tokens is None:
            return None
        if not tokens:
            continue
        M = len(tokens)
        segs = _segments(tokens, measure, max_w)
        dp: list[tuple[int, float] | None] = [None] * (M + 1)
        nxt = [0] * (M + 1)
        line_of: list[str] = [""] * (M + 1)
        dp[M] = (0, 0.0)
        for i in range(M - 1, -1, -1):
            best_key = None
            best_j = i + 1
            best_s = tokens[i][0]
            for j, s, w in segs[i]:
                if w > max_w:
                    if j == i + 1 and allow_break:
                        slack = 0.0
                    else:
                        break
                else:
                    slack = max(0.0, (max_w - w) / denom)
                sub = dp[j]
                if sub is None:
                    continue
                orphan = 0.25 if (j == M and i > 0 and len(s) <= 2) else 0.0
                cand = (sub[0] + 1, sub[1] + slack * slack + orphan)
                if best_key is None or cand < best_key:
                    best_key = cand
                    best_j = j
                    best_s = s
            dp[i] = best_key
            nxt[i] = best_j
            line_of[i] = best_s
        if dp[0] is None:
            return None
        idx = 0
        while idx < M:
            lines.append(line_of[idx])
            idx = nxt[idx]
    return lines or [""]


def _stroke_width(size: int, bg: float, kind: str) -> int:
    return max(2, size // 7) if kind in ("sfx", "sign") or bg < 200 else max(1, size // 12)


def _fit(
    text: str,
    font_path: str,
    box_w: float,
    box_h: float,
    max_size: int,
    min_size: int = 10,
    stroke_fn: Optional[Callable[[int], int]] = None,
):
    """박스에 들어가는 가장 큰 글자 크기와 줄 목록을 이진 탐색으로 찾는다.
    먼저 어절을 쪼개지 않는 배치를 찾고, 없을 때만 글자 단위 줄바꿈을 허용한다."""
    best = None
    for allow_break in (False, True):
        lo, hi = min_size, max(min_size, max_size)
        while lo <= hi:
            size = (lo + hi) // 2
            f = _font(font_path, size)
            sw = stroke_fn(size) if stroke_fn else 0
            eff_w = max(1.0, box_w - 2 * sw)
            lh = max(int(size * 1.18), size + 2 * sw)
            lines = _wrap(text, f, eff_w, allow_break)
            ok = False
            if lines is not None:
                total_h = lh * len(lines)
                ok = total_h <= box_h and max(f.getlength(l) for l in lines) + 2 * sw <= box_w * 1.04
            if ok:
                best = (size, lines)
                lo = size + 1
            else:
                hi = size - 1
        if best:
            break
    if best is None and min_size > 6:
        lo, hi = 6, min_size - 1
        while lo <= hi:
            size = (lo + hi) // 2
            f = _font(font_path, size)
            sw = stroke_fn(size) if stroke_fn else 0
            eff_w = max(1.0, box_w - 2 * sw)
            lh = max(int(size * 1.18), size + 2 * sw)
            lines = _wrap(text, f, eff_w, True)
            ok = False
            if lines is not None:
                total_h = lh * len(lines)
                ok = total_h <= box_h and max(f.getlength(l) for l in lines) + 2 * sw <= box_w * 1.04
            if ok:
                best = (size, lines)
                lo = size + 1
            else:
                hi = size - 1
    if best is None:  # 최소 크기로도 안 들어가면 비상 축소 크기로 그림
        fallback = min(min_size, 6)
        f = _font(font_path, fallback)
        sw = stroke_fn(fallback) if stroke_fn else 0
        best = (fallback, _wrap(text, f, max(1.0, box_w - 2 * sw), True))
    return best


def _fit_with_scale(
    text: str,
    font_path: str,
    box_w: float,
    box_h: float,
    max_size: int,
    min_size: int = 10,
    stroke_fn: Optional[Callable[[int], int]] = None,
) -> tuple[int, list[str], float]:
    """일반 폭(1.0)으로 배치 후, 글자가 작아지면 미세 장평 압축(0.88)을 시도한다."""
    size, lines = _fit(text, font_path, box_w, box_h, max_size, min_size, stroke_fn)
    if size < int(0.82 * max_size):
        c_size, c_lines = _fit(text, font_path, box_w / 0.88, box_h, max_size, min_size, stroke_fn)
        if c_size >= size + 2:
            return c_size, c_lines, 0.88
    return size, lines, 1.0


def _bubble_area(clean_gray: np.ndarray, r: Region, others: Optional[list] = None) -> tuple[int, int, int, int]:
    """지워진 말풍선의 내부를 플러드필로 찾아 글을 넣을 사각형을 넓힌다.

    일본어 세로쓰기 박스는 가늘고 길어서 한국어 가로쓰기에 비좁기 때문.
    """
    H, W = clean_gray.shape
    cx = min(max(0, (r.x1 + r.x2) // 2), W - 1)
    cy = min(max(0, (r.y1 + r.y2) // 2), H - 1)
    seed_val = int(clean_gray[cy, cx])
    if r.kind not in ("bubble", "narration") or seed_val < 150:
        return r.x1, r.y1, r.x2, r.y2

    m = int(max(r.w, r.h)) + 20
    wx1, wy1, wx2, wy2 = max(0, r.x1 - m), max(0, r.y1 - m), min(W, r.x2 + m), min(H, r.y2 + m)
    win = clean_gray[wy1:wy2, wx1:wx2]
    scx, scy = cx - wx1, cy - wy1
    if not (0 <= scx < win.shape[1] and 0 <= scy < win.shape[0]):
        return r.x1, r.y1, r.x2, r.y2

    h, w = win.shape
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    cv2.floodFill(win.copy(), ff_mask, (scx, scy), 0, loDiff=15, upDiff=15, flags=flags)
    filled = ff_mask[1:-1, 1:-1] > 0
    if not filled.any() or filled[0].any() or filled[-1].any() or filled[:, 0].any() or filled[:, -1].any():
        return r.x1, r.y1, r.x2, r.y2

    ys, xs = np.nonzero(filled)
    bx1, bx2 = int(xs.min()) + wx1, int(xs.max()) + wx1
    by1, by2 = int(ys.min()) + wy1, int(ys.max()) + wy1
    # 말풍선이 열려 있어 이미지 끝까지 새어 나간 경우 → 원래 박스 사용
    if bx1 <= 0 or by1 <= 0 or bx2 >= W - 1 or by2 >= H - 1:
        return r.x1, r.y1, r.x2, r.y2

    bw_, bh_ = bx2 - bx1 + 1, by2 - by1 + 1
    area = bw_ * bh_
    fill_px = int(len(xs))
    box_px = max(1, r.w * r.h)
    if fill_px / max(1, area) < 0.50 or area > max(4.5 * box_px, 1.15 * max(r.w, r.h) ** 2):
        return r.x1, r.y1, r.x2, r.y2

    # 타원 말풍선의 내접 사각형 ≈ 각 변에서 약 15% 안쪽
    shrink = 0.15 if r.kind == "bubble" else 0.06
    sx, sy = int((bx2 - bx1) * shrink), int((by2 - by1) * shrink)
    ax1, ay1, ax2, ay2 = bx1 + sx, by1 + sy, bx2 - sx, by2 - sy
    if ax2 <= ax1 or ay2 <= ay1:
        return r.x1, r.y1, r.x2, r.y2

    if filled[ay1 - wy1 : ay2 - wy1, ax1 - wx1 : ax2 - wx1].mean() < 0.85:
        return r.x1, r.y1, r.x2, r.y2

    cx_pad = min(r.w * 0.25, max(8.0, (r.h - r.w) * 0.15))
    cy_pad = min(r.h * 0.25, max(8.0, (r.w - r.h) * 0.15))
    acx, acy = (ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0
    if not (r.x1 - cx_pad <= acx <= r.x2 + cx_pad and r.y1 - cy_pad <= acy <= r.y2 + cy_pad):
        return r.x1, r.y1, r.x2, r.y2

    max_ex = max(int(r.w * 0.6), int(r.h * 0.75))
    max_ey = max(int(r.h * 0.6), int(r.w * 0.6))
    if r.x1 - ax1 > max_ex or ax2 - r.x2 > max_ex or r.y1 - ay1 > max_ey or ay2 - r.y2 > max_ey:
        return r.x1, r.y1, r.x2, r.y2

    ux1, uy1, ux2, uy2 = min(ax1, r.x1), min(ay1, r.y1), max(ax2, r.x2), max(ay2, r.y2)
    u_slice = filled[max(0, uy1 - wy1) : min(h, uy2 - wy1), max(0, ux1 - wx1) : min(w, ux2 - wx1)]
    if u_slice.size == 0 or u_slice.mean() < 0.80:
        return r.x1, r.y1, r.x2, r.y2

    if others:
        for ox1, oy1, ox2, oy2 in others:
            if min(ux2, ox2) > max(ux1, ox1) and min(uy2, oy2) > max(uy1, oy1):
                return r.x1, r.y1, r.x2, r.y2
    return ux1, uy1, ux2, uy2


# ---- 말풍선 모양에 맞춘 식자 -------------------------------------------------


def _bubble_lobe(
    clean_gray: np.ndarray,
    r: Region,
    others: Optional[list] = None,
    borrow: float = 0.0,
    avoid: Optional[list] = None,
    bound: Optional[list] = None,
):
    """글이 들어갈 말풍선 내부를 '모양 그대로' 마스크로 구한다.

    - 플러드필로 말풍선 내부를 찾고
    - 거리 변환 + 열림 연산으로 좁은 목(붙은 말풍선의 연결부, 테두리 틈으로 새어 나간 배경)을 끊어
      원래 글이 있던 덩어리(lobe)만 남긴다.
    borrow/avoid: 다른 대사와 나눠 쓰는 말풍선에서 경계를 상대 쪽으로 borrow만큼 넘어가되,
      avoid(이미 놓인 글 사각형)는 비운다. 나눠 쓰는 말풍선이 아니면 None
    bound: 말풍선 전체 박스. 테두리가 끊겨 채우기가 새는 말풍선에서, 박스에 내접하는 타원 밖을 잘라 낸다
    반환: (lobe 마스크 uint8, 창 x오프셋, 창 y오프셋, 내부 반지름 dmax) 또는 None
    """
    if r.kind not in ("bubble", "narration"):
        return None
    H, W = clean_gray.shape
    m = int(max(r.w, r.h) * 1.2) + 20
    wx1, wy1, wx2, wy2 = max(0, r.x1 - m), max(0, r.y1 - m), min(W, r.x2 + m), min(H, r.y2 + m)
    if bound is not None:  # 창이 말풍선보다 작으면 창 끝에 닿아 버려지므로 말풍선까지 넓힌다
        wx1, wy1 = max(0, min(wx1, bound[0] - 2)), max(0, min(wy1, bound[1] - 2))
        wx2, wy2 = min(W, max(wx2, bound[2] + 2)), min(H, max(wy2, bound[3] + 2))
    win = clean_gray[wy1:wy2, wx1:wx2]
    bx1, by1, bx2, by2 = r.x1 - wx1, r.y1 - wy1, r.x2 - wx1, r.y2 - wy1
    box = win[by1:by2, bx1:bx2]
    if box.size == 0:
        return None

    # 시드: 박스 안에서 배경색(가장 흔한 밝기)과 같은 픽셀 중 중심에 가장 가까운 것
    bg = float(np.median(box))
    ys, xs = np.nonzero(np.abs(box.astype(np.int16) - bg) < 20)
    if len(xs) == 0:
        return None
    c_y, c_x = (by2 - by1) / 2, (bx2 - bx1) / 2
    i = int(np.argmin((ys - c_y) ** 2 + (xs - c_x) ** 2))
    seed = (int(bx1 + xs[i]), int(by1 + ys[i]))

    h, w = win.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    cv2.floodFill(win.copy(), ff, seed, 0, loDiff=15, upDiff=15, flags=flags)
    mask = (ff[1:-1, 1:-1] > 0).astype(np.uint8)
    if bound is not None:
        allowed = np.zeros((h, w), np.uint8)
        # 테두리 두께만큼 안쪽으로. 원문이 있던 자리는 타원 밖이어도 말풍선 안이 확실하므로 남긴다
        inset = max(3, int(0.03 * min(bound[2] - bound[0], bound[3] - bound[1])))
        axes = ((bound[2] - bound[0]) // 2 - inset, (bound[3] - bound[1]) // 2 - inset)
        if min(axes) < 4:
            return None
        center = ((bound[0] + bound[2]) // 2 - wx1, (bound[1] + bound[3]) // 2 - wy1)
        cv2.ellipse(allowed, center, axes, 0, 0, 360, 1, -1)
        allowed[max(0, by1) : by2, max(0, bx1) : bx2] = 1
        mask &= allowed
    # 안쪽에 남은 작은 점(덜 지워진 글자 조각 등)만 메우기. 테두리 선은 건드리지 않음
    hn, hlab, hst, _ = cv2.connectedComponentsWithStats(1 - mask, connectivity=4)
    small = np.zeros(hn, bool)
    for j in range(1, hn):
        x, y, ww, hh, a = hst[j]
        if a < 0.01 * mask.sum() + 30 and x > 0 and y > 0 and x + ww < w and y + hh < h:
            small[j] = True
    mask[small[hlab]] = 1

    # 같은 말풍선(이어진 흰 영역) 안에 다른 대사가 있으면 공간을 나눠 가짐 (가까운 쪽 차지)
    shared = False
    if others:
        own = np.ones((h, w), np.uint8)
        own[by1:by2, bx1:bx2] = 0
        oth = np.ones((h, w), np.uint8)
        for ox1, oy1, ox2, oy2 in others:
            cx_, cy_ = (ox1 + ox2) // 2 - wx1, (oy1 + oy2) // 2 - wy1
            if 0 <= cx_ < w and 0 <= cy_ < h and mask[cy_, cx_]:
                oth[max(0, oy1 - wy1) : max(0, oy2 - wy1), max(0, ox1 - wx1) : max(0, ox2 - wx1)] = 0
                shared = True
        if shared:
            d_own = cv2.distanceTransform(own, cv2.DIST_L2, 3)
            d_oth = cv2.distanceTransform(oth, cv2.DIST_L2, 3)
            mask &= (d_own <= d_oth + borrow).astype(np.uint8)
    if borrow > 0 and not shared:
        return None
    for ax1, ay1, ax2, ay2 in avoid or ():
        mask[max(0, ay1 - wy1) : max(0, ay2 - wy1), max(0, ax1 - wx1) : max(0, ax2 - wx1)] = 0

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dmax = float(dist[by1:by2, bx1:bx2].max())
    if not (mask == 0).any() or not np.isfinite(dmax) or dmax < 4 or dmax > max(h, w):
        return None
    T = 0.45 * dmax
    n, lab = cv2.connectedComponents((dist > T).astype(np.uint8))
    counts = np.bincount(lab[by1:by2, bx1:bx2].ravel(), minlength=n)
    counts[0] = 0
    k = int(np.argmax(counts))
    if counts[k] == 0:
        return None
    rad = int(T) + 2
    # 반지름 rad 원판으로 팽창. 큰 타원 커널 dilate는 O(픽셀×커널)이라 느려서
    # 거리 변환(O(픽셀))으로 같은 결과를 낸다 (경계 픽셀 0.2% 정도만 다름)
    core_px = (lab == k).astype(np.uint8)
    dist_core = cv2.distanceTransform(1 - core_px, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    lobe = (dist_core < rad + 0.3).astype(np.uint8) & mask

    # 창 가장자리까지 퍼졌다 = 말풍선이 아니라 열린 배경 → 안전하게 포기
    if lobe[0].any() or lobe[-1].any() or lobe[:, 0].any() or lobe[:, -1].any():
        return None
    ly, lx = np.nonzero(lobe)
    if len(lx) == 0:
        return None
    lx1, lx2, ly1, ly2 = int(lx.min()), int(lx.max()), int(ly.min()), int(ly.max())
    lw, lh_ = lx2 - lx1 + 1, ly2 - ly1 + 1
    lobe_px = int(len(lx))
    box_px = max(1, r.w * r.h)
    if lobe_px / max(1, lw * lh_) < 0.48:
        return None
    if lobe_px > max(5.0 * box_px, 1.2 * max(r.w, r.h) ** 2):
        return None
    cx_pad = min(r.w * 0.25, max(8.0, (r.h - r.w) * 0.15))
    cy_pad = min(r.h * 0.25, max(8.0, (r.w - r.h) * 0.15))
    lcx, lcy = float(lx.mean()), float(ly.mean())
    if not (bx1 - cx_pad <= lcx <= bx2 + cx_pad and by1 - cy_pad <= lcy <= by2 + cy_pad):
        return None
    max_ex = max(int(r.w * 0.6), int(r.h * 0.75))
    max_ey = max(int(r.h * 0.6), int(r.w * 0.6))
    if bx1 - lx1 > max_ex or lx2 - bx2 > max_ex or by1 - ly1 > max_ey or ly2 - by2 > max_ey:
        return None
    if lobe[by1:by2, bx1:bx2].mean() < 0.5:  # 글 박스와 안 맞으면 포기
        return None
    return lobe, wx1, wy1, dmax


def _lobe_bound(r: Region) -> Optional[list]:
    """r에 쓸 수 있는 말풍선 박스. 사용자가 글자 박스를 옮겨 말풍선에서 벗어났으면 쓰지 않는다."""
    return r.bubble if r.bubble is not None and len(r.bubble) == 4 and _holds(r.bubble, r) else None


def _down_runs(inner: np.ndarray) -> np.ndarray:
    """각 칸에서 아래로 연속해서 차 있는 칸 수. _span이 줄마다 lh행을 다시 훑지 않게 미리 계산"""
    h = inner.shape[0]
    runs = np.zeros(inner.shape, np.int32)
    filled = inner.astype(bool)
    if h:
        runs[h - 1] = filled[h - 1]
        for y in range(h - 2, -1, -1):
            runs[y] = (runs[y + 1] + 1) * filled[y]
    return runs


def _span(inner: np.ndarray, top: float, lh: int, cx: float, runs: Optional[np.ndarray] = None):
    """inner 마스크에서 [top, top+lh) 줄 높이 전체가 비어 있는 가로 구간 (중심x, 폭)"""
    y0, y1 = int(np.floor(top)), int(np.ceil(top + lh))
    if y0 < 0 or y1 > inner.shape[0] or y1 <= y0:
        return None
    cols = runs[y0] >= (y1 - y0) if runs is not None else inner[y0:y1].all(axis=0)
    if not cols.any():
        return None
    d = np.diff(np.concatenate([[0], cols.astype(np.int8), [0]]))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    for s0, e0 in zip(starts, ends):
        if s0 <= cx < e0:
            return (s0 + e0) / 2, int(e0 - s0)
    j = int(np.argmax(ends - starts))
    return (starts[j] + ends[j]) / 2, int(ends[j] - starts[j])


def _wrap_var_once(
    text: str,
    measure: Callable[[str], float],
    widths: list[float],
    allow_break: bool,
    split_limit: float,
) -> Optional[list[str]]:
    max_any = max(widths)
    tokens: list[tuple[str, bool]] = []
    must_new: list[bool] = []
    for p_idx, para in enumerate(text.split("\n")):
        ptoks = _tokenize_para(para, measure, split_limit, allow_break, char_split=True)
        if ptoks is None:
            return None
        for t_idx, tok in enumerate(ptoks):
            tokens.append(tok)
            must_new.append(p_idx > 0 and t_idx == 0)
    if not tokens:
        return [""]

    M = len(tokens)
    L = len(widths)
    # 줄 후보(시작 i → 끝 j)의 문자열/폭은 줄 번호와 무관하므로 한 번만 계산해 모든 줄에서 재사용
    segs = _segments(tokens, measure, max_any * 1.04, must_new)
    dp: dict[tuple[int, int], tuple[int, float]] = {}
    nxt: dict[tuple[int, int], tuple[int, str]] = {}
    for li in range(L + 1):
        dp[(li, M)] = (0, 0.0)

    for li in range(L - 1, -1, -1):
        w_lim = widths[li]
        if w_lim <= 0:
            continue
        denom = max(1.0, float(w_lim))
        hard = w_lim * 1.04
        for i in range(M - 1, -1, -1):
            best_key = None
            best = None
            for j, s, w in segs[i]:
                if w > hard:
                    break
                sub = dp.get((li + 1, j))
                if sub is None:
                    continue
                slack = max(0.0, (w_lim - w) / denom)
                orphan = 0.25 if (j == M and i > 0 and len(s) <= 2) else 0.0
                cand = (sub[0] + 1, sub[1] + slack * slack + orphan)
                if best_key is None or cand < best_key:
                    best_key = cand
                    best = (j, s)
            if best_key is not None:
                dp[(li, i)] = best_key
                nxt[(li, i)] = best

    if (0, 0) not in dp:
        return None
    lines: list[str] = []
    li, i = 0, 0
    while i < M and li < L:
        j, s = nxt[(li, i)]
        lines.append(s)
        i = j
        li += 1
    if i < M:
        return None
    return lines


def _wrap_var(
    text: str,
    font,
    widths: list[float],
    allow_break: bool,
    measure: Optional[Callable[[str], float]] = None,
) -> Optional[list[str]]:
    """줄마다 폭이 다른 균형(DP) 줄바꿈 (타원이면 가운데 줄이 길고 균형 있게 배치).

    가장 넓은 줄에도 안 들어가는 긴 어절은 글자 단위로 쪼개, 좁은 줄(타원 위/아래)에서도
    각 줄 폭에 맞춰 끊을 수 있게 한다. 실패 시 가장 좁은 줄 기준으로 1회 재시도한다."""
    if not widths:
        return None
    max_any = max(widths)
    if max_any <= 0:
        return None
    measure = measure or _measurer(font)
    res = _wrap_var_once(text, measure, widths, allow_break, split_limit=max_any)
    if res is None and allow_break:
        min_pos = min((w for w in widths if w > 0), default=0.0)
        if 0 < min_pos < max_any:
            res = _wrap_var_once(text, measure, widths, allow_break, split_limit=min_pos)
    return res


def _layout_shape(
    text, font, inner, cx, cy, lh, allow_break, stroke_w: int = 0, scale_x: float = 1.0, runs=None
):
    if runs is None:
        runs = _down_runs(inner)
    max_n = max(1, inner.shape[0] // lh)
    measure = _measurer(font)  # 줄 수(n)를 바꿔 가며 시도해도 같은 문자열 폭은 한 번만 잰다
    for n in range(1, max_n + 1):
        top = cy - n * lh / 2
        spans = [_span(inner, top + i * lh, lh, cx, runs) for i in range(n)]
        if any(sp is None for sp in spans):
            continue
        eff_widths = [max(1.0, (sp[1] - 2 * stroke_w) / scale_x) for sp in spans]
        lines = _wrap_var(text, font, eff_widths, allow_break, measure=measure)
        if lines is None:
            continue
        if len(lines) < n:  # 줄이 덜 필요하면 다시 가운데 정렬
            m = len(lines)
            top2 = cy - m * lh / 2
            sp2 = [_span(inner, top2 + i * lh, lh, cx, runs) for i in range(m)]
            if all(
                sp is not None and (measure(l) + 2 * stroke_w) * scale_x <= sp[1] * 1.04
                for sp, l in zip(sp2, lines)
            ):
                top, spans = top2, sp2
        return [(l, spans[i][0], top + i * lh + lh / 2) for i, l in enumerate(lines)]
    return None


def _fit_shape(
    text: str,
    font_path: str,
    inner: np.ndarray,
    max_size: int,
    min_size: int = 10,
    stroke_fn: Optional[Callable[[int], int]] = None,
    scale_x: float = 1.0,
):
    ys, xs = np.nonzero(inner)
    if len(xs) == 0:
        return None
    cx, cy = float(xs.mean()), float(ys.mean())
    runs = _down_runs(inner)
    for allow_break in (False, True):
        best = None
        lo, hi = min_size, max(min_size, max_size)
        while lo <= hi:
            size = (lo + hi) // 2
            f = _font(font_path, size)
            sw = stroke_fn(size) if stroke_fn else 0
            lh = max(int(size * 1.18), size + 2 * sw)
            placed = _layout_shape(text, f, inner, cx, cy, lh, allow_break, stroke_w=sw, scale_x=scale_x, runs=runs)
            if placed:
                best = (size, placed)
                lo = size + 1
            else:
                hi = size - 1
        if best:
            return best
    return None


def _fit_shape_with_scale(
    text: str,
    font_path: str,
    inner: np.ndarray,
    max_size: int,
    min_size: int = 10,
    stroke_fn: Optional[Callable[[int], int]] = None,
):
    normal = _fit_shape(text, font_path, inner, max_size, min_size, stroke_fn, scale_x=1.0)
    if normal is None or normal[0] < int(0.82 * max_size):
        comp = _fit_shape(text, font_path, inner, max_size, min_size, stroke_fn, scale_x=0.88)
        if comp is not None and (normal is None or comp[0] >= normal[0] + 2):
            return comp[0], comp[1], 0.88
    if normal is None:
        return None
    return normal[0], normal[1], 1.0


def _draw_styled_text(
    pil: Image.Image,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    stroke: tuple[int, int, int],
    stroke_w: int,
    kind: str,
    scale_x: float = 1.0,
    angle: float = 0.0,
) -> None:
    """텍스트 그리기. 효과음/간판은 이중 외곽선 + 드롭 섀도우, scale_x < 1.0은 장평 압축 적용.
    angle: (cx, cy)를 중심으로 시계 방향으로 돌리는 각도"""
    if not text:
        return
    is_styled = kind in ("sfx", "sign")
    if not is_styled and scale_x >= 0.999 and not angle:
        ImageDraw.Draw(pil).text(
            (cx, cy), text, font=font, fill=fill, anchor="mm", stroke_width=stroke_w, stroke_fill=stroke
        )
        return

    outer_w = stroke_w + max(1, font.size // 14) if is_styled else stroke_w
    sh_off = max(2, font.size // 12) if is_styled else 0
    bbox = font.getbbox(text, anchor="mm", stroke_width=outer_w)
    pad = outer_w + sh_off + 4
    pw = max(1, int(bbox[2] - bbox[0]) + 2 * pad)
    ph = max(1, int(bbox[3] - bbox[1]) + 2 * pad)
    patch = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch)
    pcx, pcy = pw / 2 - (bbox[0] + bbox[2]) / 2, ph / 2 - (bbox[1] + bbox[3]) / 2
    if angle:  # 돌려도 줄이 맞도록 글자의 기준점을 조각 한가운데에 둔다
        pw = int(2 * max(abs(bbox[0]), abs(bbox[2]))) + 2 * pad
        ph = int(2 * max(abs(bbox[1]), abs(bbox[3]))) + 2 * pad
        patch = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        pd = ImageDraw.Draw(patch)
        pcx, pcy = pw / 2, ph / 2

    if is_styled:
        outer_col = (0, 0, 0, 255) if sum(stroke[:3]) > 380 else (255, 255, 255, 255)
        pd.text(
            (pcx + sh_off, pcy + sh_off),
            text,
            font=font,
            fill=(0, 0, 0, 120),
            anchor="mm",
            stroke_width=outer_w,
            stroke_fill=(0, 0, 0, 120),
        )
        pd.text(
            (pcx, pcy),
            text,
            font=font,
            fill=outer_col,
            anchor="mm",
            stroke_width=outer_w,
            stroke_fill=outer_col,
        )

    pd.text(
        (pcx, pcy),
        text,
        font=font,
        fill=(fill[0], fill[1], fill[2], 255),
        anchor="mm",
        stroke_width=stroke_w,
        stroke_fill=(stroke[0], stroke[1], stroke[2], 255),
    )

    if scale_x < 0.999:
        new_w = max(1, int(round(patch.width * scale_x)))
        patch = patch.resize((new_w, patch.height), Image.Resampling.LANCZOS)
    if angle:
        patch = patch.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True)

    px = int(round(cx - patch.width / 2))
    py = int(round(cy - patch.height / 2))
    pil.paste(patch, (px, py), patch)


# ---- 회전·세로쓰기 -----------------------------------------------------------

# 세로로 쓸 때 90도 눕혀야 하는 기호
_VERT_ROTATE = set("~～-‐―—–ー…‥()[]〈〉《》「」『』【】<>=:|")


def text_tilt(r: Region) -> float:
    """r을 그릴 기울기(도). 사용자가 정한 값이 먼저이고, 자동은 효과음·간판만."""
    if r.angle is not None:
        return float(r.angle)
    return r.auto_angle if r.kind in ("sfx", "sign") else 0.0


def _unrotated_size(w: float, h: float, angle: float) -> tuple[float, float]:
    """angle만큼 돌렸을 때 w x h 박스에 꼭 맞는 사각형의 원래 크기"""
    t = math.radians(abs(angle) % 180)
    c, s = abs(math.cos(t)), abs(math.sin(t))
    det = c * c - s * s
    if abs(det) > 0.3:
        uw, uh = (w * c - h * s) / det, (h * c - w * s) / det
        if min(uw, uh) > 0:  # 글자는 사각형 모서리를 다 채우지 않아 짧은 변이 실제보다 작게 나온다
            floor = 0.16 * max(uw, uh)
            return max(uw, floor), max(uh, floor)
    # 45도 근처이거나 박스 비율과 각도가 맞지 않으면(사용자가 직접 돌린 경우) 원래 비율대로 줄여서 넣는다
    if s > c:
        w0, h0 = h, w
    else:
        w0, h0 = w, h
    k = min(w / (w0 * c + h0 * s), h / (w0 * s + h0 * c))
    return w0 * k, h0 * k


def _fit_vertical(
    text: str, font_path: str, box_w: float, box_h: float, max_size: int, stroke_fn: Callable[[int], int]
) -> Optional[tuple[int, list[str]]]:
    """세로쓰기로 들어가는 가장 큰 글자 크기와 세로줄 목록(오른쪽 줄부터). 안 들어가면 None"""
    paras = [p.split() for p in text.split("\n") if p.strip()]
    lo, hi, best = 8, max(8, int(max_size)), None
    while lo <= hi:
        size = (lo + hi) // 2
        step, col_w = _vert_pitch(size, stroke_fn(size))
        room = int((box_h - 2 * stroke_fn(size)) // step)
        cols: list[str] = []
        ok = room >= 1
        for words in paras if ok else []:
            cur = ""
            for word in words:
                if len(word) > room:  # 어절이 한 줄보다 길면 이 크기는 포기
                    ok = False
                    break
                if cur and len(cur) + 1 + len(word) > room:
                    cols.append(cur)
                    cur = word
                else:
                    cur = f"{cur} {word}" if cur else word
            if not ok:
                break
            cols.append(cur)
        if ok and cols and len(cols) * col_w <= box_w * 1.04:
            best = (size, cols)
            lo = size + 1
        else:
            hi = size - 1
    return best


def _vert_pitch(size: int, stroke_w: int) -> tuple[float, float]:
    """세로쓰기의 (글자 간격, 줄 간격)"""
    return size * 1.02 + stroke_w, size * 1.05 + 2 * stroke_w


def _draw_tilted(
    pil: Image.Image, r: Region, box: tuple, font_path: str, cap: int, bg: float, angle: float, vertical: Optional[bool]
) -> None:
    """box 안에 글을 기울이거나 세로로 쓴다. vertical: True/False, None이면 더 크게 들어가는 쪽"""
    x1, y1, x2, y2 = box
    bw, bh = _unrotated_size(max(8, x2 - x1 - 4), max(8, y2 - y1 - 4), angle)
    stroke_fn = lambda s: _stroke_width(s, bg, r.kind)
    cap = max(12, int(cap))
    vert = _fit_vertical(r.translation, font_path, bw, bh, cap, stroke_fn) if vertical is not False else None
    size, lines, scale_x = _fit_with_scale(r.translation, font_path, bw, bh, max_size=cap, stroke_fn=stroke_fn)
    use_vert = vert is not None and (vertical is True or vert[0] > size)
    cells: list[tuple[str, float, float, float]] = []  # (글자, 중심에서의 x, y, 글자만 따로 돌릴 각도)
    if use_vert:
        size, cols = vert
        scale_x = 1.0
        step, col_w = _vert_pitch(size, stroke_fn(size))
        for i, col in enumerate(cols):
            dx = ((len(cols) - 1) / 2 - i) * col_w
            for j, ch in enumerate(col):
                if ch == " ":
                    continue
                dy = (j - (len(col) - 1) / 2) * step
                corner = 0.3 * size if ch in ".,、。" else 0.0  # 마침표·쉼표는 칸의 오른쪽 위로
                cells.append((ch, dx + corner, dy - 2 * corner, 90.0 if ch in _VERT_ROTATE else 0.0))
    else:
        line_h = max(int(size * 1.18), size + 2 * stroke_fn(size))
        cells = [(line, 0.0, (i - (len(lines) - 1) / 2) * line_h, 0.0) for i, line in enumerate(lines)]
    font = _font(font_path, size)
    fill, stroke = _pick_colors(r, bg)
    t = math.radians(angle)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    for s, dx, dy, own in cells:
        px, py = cx + dx * math.cos(t) - dy * math.sin(t), cy + dx * math.sin(t) + dy * math.cos(t)
        _draw_styled_text(pil, px, py, s, font, fill, stroke, stroke_fn(size), r.kind, scale_x, angle + own)


def _pick_colors(r: Region, bg: float) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """원문 유채색이 있으면 유지하고 대비되는 테두리색 선택, 아니면 배경 밝기 기준 흑/백."""
    if r.text_color and len(r.text_color) == 3:
        rc, gc, bc = (max(0, min(255, int(c))) for c in r.text_color)
        if max(rc, gc, bc) - min(rc, gc, bc) >= 35:
            lum = 0.299 * rc + 0.587 * gc + 0.114 * bc
            stroke = (255, 255, 255) if lum < 140 else (0, 0, 0)
            return (rc, gc, bc), stroke
    return ((255, 255, 255), (0, 0, 0)) if bg < 110 else ((0, 0, 0), (255, 255, 255))


def _text_rects(placed: list, ox: int, oy: int, font, stroke_w: int, scale_x: float, gap: int) -> list:
    """배치된 줄들이 차지하는 사각형 (gap만큼 여유)"""
    out = []
    for line, lx, ly in placed:
        a, b, c, d = font.getbbox(line, anchor="mm", stroke_width=stroke_w)
        out.append(
            (
                int(ox + lx + a * scale_x) - gap,
                int(oy + ly + b) - gap,
                int(np.ceil(ox + lx + c * scale_x)) + gap,
                int(np.ceil(oy + ly + d)) + gap,
            )
        )
    return out


def _borrow_space(
    clean_gray: np.ndarray, regions: list[Region], shapes: dict[int, dict], boxed: dict[int, tuple], lobe_cache: Optional[dict]
) -> None:
    """붙은 말풍선을 나눠 쓰느라 글자가 작아진 대사를, 옆 대사가 쓰지 않는 공간까지 써서 키운다. shapes를 고친다.

    boxed: 모양 인식에 실패해 사각형 안에 글을 넣은 영역 {번호: 사각형}"""
    order = sorted((i for i, s in shapes.items() if s["size"] < s["cap"]), key=lambda i: shapes[i]["size"] / shapes[i]["cap"])
    for idx in order:
        r, s = regions[idx], shapes[idx]
        reach = int(max(r.w, r.h) * 1.2) + 20  # _bubble_lobe가 보는 창 크기
        near = [
            i
            for i, o in enumerate(regions)
            if i != idx and o.x1 < r.x2 + reach and o.x2 > r.x1 - reach and o.y1 < r.y2 + reach and o.y2 > r.y1 - reach
        ]
        if not near:
            continue
        gap = max(3, int(0.35 * s["cap"]))
        avoid: list = []
        for i in near:
            o = shapes.get(i)
            if o is not None:
                avoid += _text_rects(o["placed"], o["ox"], o["oy"], o["font"], o["stroke_w"], o["scale_x"], gap)
            else:
                bx1, by1, bx2, by2 = boxed.get(i, (regions[i].x1, regions[i].y1, regions[i].x2, regions[i].y2))
                avoid.append((bx1 - 2, by1 - 2, bx2 + 2, by2 + 2))
        others = [(o.x1, o.y1, o.x2, o.y2) for i, o in enumerate(regions) if i != idx]
        spot = tuple(avoid)
        if lobe_cache is not None:
            for old in [k for k in lobe_cache if isinstance(k, tuple) and k[0] == idx and k[1] != spot]:
                del lobe_cache[old]  # 번역을 고칠 때마다 쌓이지 않게 최근 배치 것만 둔다
        bg = s["bg"]
        # 많이 빌리면 글이 원래 자리에서 너무 벗어나 거부될 수 있으므로 점점 덜 빌려 본다
        for ratio in (2.0, 1.2, 0.6):
            borrow = ratio * s["cap"]
            key = (idx, spot, borrow)
            if lobe_cache is not None and key in lobe_cache:
                relaxed = lobe_cache[key]
            else:
                relaxed = None
                lobe = _bubble_lobe(clean_gray, r, others, borrow=borrow, avoid=avoid, bound=s["bound"])
                if lobe is not None:
                    lmask, ox, oy, dmax = lobe
                    margin = max(2, int(0.08 * dmax))
                    relaxed = (cv2.erode(lmask, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)), ox, oy)
                if lobe_cache is not None:
                    lobe_cache[key] = relaxed
            if relaxed is None:
                continue
            inner, ox, oy = relaxed
            shaped = _fit_shape_with_scale(
                r.translation,
                s["font_path"],
                inner,
                max_size=s["cap"],
                stroke_fn=lambda z, b=bg, k=r.kind: _stroke_width(z, b, k),
            )
            if shaped and shaped[0] > s["size"]:
                size, placed, scale_x = shaped
                s.update(size=size, placed=placed, scale_x=scale_x, ox=ox, oy=oy)
                s.update(font=_font(s["font_path"], size), stroke_w=_stroke_width(size, bg, r.kind))
            if s["size"] >= s["cap"]:
                break


def typeset(
    clean_bgr: np.ndarray,
    regions: list[Region],
    font_path: str,
    font_map: Optional[dict[str, str]] = None,
    lobe_cache: Optional[dict] = None,
) -> Image.Image:
    clean_gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    pil = Image.fromarray(cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB))
    W = pil.width

    dlg_sizes = [
        r.glyph_size
        for r in regions
        if not r.warn and r.kind in ("bubble", "narration") and r.glyph_size > 0
    ]
    page_base = float(np.median(dlg_sizes)) if len(dlg_sizes) >= 2 else 0.0

    shapes: dict[int, dict] = {}  # 말풍선 모양에 맞춰 놓은 글. 서로 공간을 조정한 뒤 마지막에 그린다
    boxed: dict[int, tuple] = {}
    for idx, r in enumerate(regions):
        if r.warn:
            continue  # 원문을 지우지 않은 경고 항목(box_too_big/art_text/erase_too_wide)은 원본 그대로 유지
        if not r.translation.strip():
            continue  # 번역문이 비어 있으면 원문만 지우고 아무것도 쓰지 않음

        r_font = resolve_kind_font(r.kind, font_path, font_map)
        mult = 1.25 if r.kind == "bubble" else 1.0
        if r.kind in ("bubble", "narration") and page_base > 0:
            if r.glyph_size == 0:
                base_cap = page_base * mult
            elif r.glyph_size <= 1.3 * page_base:
                base_cap = min(max(r.glyph_size, page_base * 0.85), page_base * 1.15) * mult
            else:
                base_cap = r.glyph_size * mult
            if len(r.translation.strip()) <= 4 and r.glyph_size <= 1.3 * page_base:
                base_cap = min(base_cap, page_base * 1.15)
        else:
            base_cap = r.glyph_size * mult if r.glyph_size else W / 22
        cap = int(min(base_cap, W / 14))

        others = [(o.x1, o.y1, o.x2, o.y2) for o in regions if o is not r]
        tilt = text_tilt(r)
        vertical = r.vertical
        if vertical is None:  # 자동 세로쓰기는 아주 길쭉한 효과음·간판만 (일본어 대사는 대부분 세로로 길다)
            uw, uh = _unrotated_size(r.w, r.h, tilt)
            vertical = None if r.kind in ("sfx", "sign") and uh > 2.5 * uw else False
        turned = bool(tilt) or vertical is not False
        # 1순위: 말풍선 실제 모양에 맞춰 줄마다 폭을 다르게 배치 (lobe 캐시 활용)
        if turned:
            cached_lobe = None  # 기울이거나 세로로 쓰는 글은 사각형 안에 배치
        elif lobe_cache is not None and idx in lobe_cache:
            cached_lobe = lobe_cache[idx]
        else:
            bound = None
            lobe = _bubble_lobe(clean_gray, r, others)
            if lobe is None and _lobe_bound(r) is not None:  # 테두리가 끊긴 말풍선: 감지된 박스 안에서 다시 시도
                bound = _lobe_bound(r)
                lobe = _bubble_lobe(clean_gray, r, others, bound=bound)
            if lobe is not None:
                lmask, ox, oy, dmax = lobe
                margin = max(2, int(0.12 * dmax))
                inner = cv2.erode(lmask, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
                region = clean_gray[oy : oy + lmask.shape[0], ox : ox + lmask.shape[1]][lmask > 0]
                bg = float(np.median(region)) if region.size else 255
                cached_lobe = (inner, ox, oy, bg, bound)
            else:
                cached_lobe = None
            if lobe_cache is not None:
                lobe_cache[idx] = cached_lobe

        if cached_lobe is not None:
            inner, ox, oy, bg, bound = cached_lobe
            stroke_fn = lambda s, b=bg, k=r.kind: _stroke_width(s, b, k)
            shaped = _fit_shape_with_scale(
                r.translation, r_font, inner, max_size=max(cap, 12), stroke_fn=stroke_fn
            )
            if shaped:
                size, placed, scale_x = shaped
                shapes[idx] = dict(
                    size=size, placed=placed, scale_x=scale_x, ox=ox, oy=oy, bg=bg, cap=max(cap, 12), bound=bound,
                    font_path=r_font, font=_font(r_font, size), stroke_w=_stroke_width(size, bg, r.kind),
                )  # fmt: skip
                continue

        # 2순위(그림 위 글자·모양 인식 실패): 사각형 안에 배치
        x1, y1, x2, y2 = _bubble_area(clean_gray, r, others)
        if r.kind == "sfx":  # 효과음은 원문보다 살짝 넓게 써도 자연스러움
            ex, ey = int(r.w * 0.15), int(r.h * 0.15)
            x1, y1 = max(0, x1 - ex), max(0, y1 - ey)
            x2, y2 = min(W, x2 + ex), min(clean_gray.shape[0], y2 + ey)
        boxed[idx] = (x1, y1, x2, y2)
        pad = 2
        bw, bh = max(8, x2 - x1 - 2 * pad), max(8, y2 - y1 - 2 * pad)
        if r.kind == "sfx":
            cap = int(min(bh, W / 8))
        else:
            cap = int(min(cap, bh))

        # 배경 밝기 및 원문 색 기반 글씨/테두리 색
        bg = float(np.median(clean_gray[y1:y2, x1:x2])) if (y2 > y1 and x2 > x1) else 255
        if turned:
            _draw_tilted(pil, r, (x1, y1, x2, y2), r_font, cap, bg, tilt, vertical)
            continue
        stroke_fn = lambda s, b=bg, k=r.kind: _stroke_width(s, b, k)
        size, lines, scale_x = _fit_with_scale(
            r.translation, r_font, bw, bh, max_size=max(cap, 12), stroke_fn=stroke_fn
        )
        f = _font(r_font, size)
        fill, stroke = _pick_colors(r, bg)
        stroke_w = _stroke_width(size, bg, r.kind)

        line_h = max(int(size * 1.18), size + 2 * stroke_w)
        total_h = line_h * len(lines)
        cy = y1 + pad + (bh - total_h) / 2
        cx = (x1 + x2) / 2
        for i, line in enumerate(lines):
            _draw_styled_text(
                pil, cx, cy + i * line_h + line_h / 2, line, f, fill, stroke, stroke_w, r.kind, scale_x
            )

    _borrow_space(clean_gray, regions, shapes, boxed, lobe_cache)
    for idx, s in shapes.items():
        r = regions[idx]
        fill, stroke = _pick_colors(r, s["bg"])
        for line, lx, ly in s["placed"]:
            _draw_styled_text(
                pil, s["ox"] + lx, s["oy"] + ly, line, s["font"], fill, stroke, s["stroke_w"], r.kind, s["scale_x"]
            )
    return pil


# ---------------------------------------------------------------------------
# 전체 파이프라인
# ---------------------------------------------------------------------------


def _diff_patches(orig: np.ndarray, cleaned: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """지운 이미지에서 원본과 달라진 부분만 잘라 둔다 (페이지 메모리를 비워도 지우기를 다시 하지 않게)"""
    diff = np.any(orig != cleaned, axis=2).astype(np.uint8)
    if not diff.any():
        return []
    return [(x1, y1, cleaned[y1:y2, x1:x2].copy()) for x1, y1, x2, y2 in _mask_patches(diff, 2)]


def render(
    image: Image.Image,
    regions: list[Region],
    font_path: Optional[str] = None,
    text_mask: Optional[np.ndarray] = None,
    use_lama: bool = False,
    cache: Optional[dict] = None,
    font_map: Optional[dict[str, str]] = None,
) -> Image.Image:
    """원본 이미지 + Region 목록 → 번역 완료 이미지. (번역만 고쳐서 다시 그릴 때도 이것만 호출)

    cache: 같은 dict를 계속 넘기면, 박스 위치/종류가 그대로일 때 지우기 단계와 lobe 계산을 건너뛴다
           (번역문만 고칠 때 LaMa와 floodFill을 다시 돌리지 않음)"""
    font_path = find_korean_font(font_path)
    key = (
        tuple((r.x1, r.y1, r.x2, r.y2, r.kind, r.warn == "box_too_big", tuple(r.bubble or ())) for r in regions),
        bool(use_lama),
        text_mask.shape if text_mask is not None else None,
    )
    if cache is not None and cache.get("key") == key and ("clean" in cache or "patches" in cache):
        cleaned = cache.get("clean")
        if cleaned is None:  # 메모리 절약으로 전체 이미지를 버린 경우: 원본 + 바뀐 부분만 붙여 복원
            cleaned = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR).copy()
            for x1, y1, patch in cache["patches"]:
                cleaned[y1 : y1 + patch.shape[0], x1 : x1 + patch.shape[1]] = patch
            cache["clean"] = cleaned
        colors = cache.get("colors", [r.text_color for r in regions])
        for r, g, w, col in zip(regions, cache["glyphs"], cache.get("warns", [r.warn for r in regions]), colors):
            r.glyph_size = g
            r.warn = w
            r.text_color = list(col) if col is not None else None
        for r, a in zip(regions, cache.get("angles", [r.auto_angle for r in regions])):
            r.auto_angle = a
        lobe_cache = cache.setdefault("lobes", {})
    else:
        bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        cleaned = clean_text(bgr, regions, text_mask, use_lama)
        lobe_cache = {}
        if cache is not None:
            cache.clear()
            cache.update(
                key=key,
                clean=cleaned,
                patches=_diff_patches(bgr, cleaned),
                glyphs=[r.glyph_size for r in regions],
                warns=[r.warn for r in regions],
                colors=[list(r.text_color) if r.text_color is not None else None for r in regions],
                angles=[r.auto_angle for r in regions],
                lobes=lobe_cache,
            )
    return typeset(cleaned, regions, font_path, font_map=font_map, lobe_cache=lobe_cache)


def translate_image(
    image: Image.Image,
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    glossary: str = "",
    include_sfx: bool = False,
    font_path: Optional[str] = None,
    log: Callable[[str], None] = print,
    mode: str = "auto",
    context: str = "",
    names_out: Optional[list] = None,
    detector: str = "gemini",
    use_lama: bool = False,
    mask_out: Optional[list] = None,
    render_cache: Optional[dict] = None,
    local_mask: bool = True,
    stop_event: Optional[threading.Event] = None,
    rtl: bool = True,
    font_map: Optional[dict[str, str]] = None,
    thinking_level: Optional[str] = None,
    service_tier: Optional[str] = None,
    usage_out: Optional[dict] = None,
) -> tuple[Image.Image, list[Region]]:
    """mode: "auto" = 페이지 전송, 차단되면 텍스트만 / "page" = 페이지만 / "text" = 텍스트만
    detector: "gemini" = Gemini가 위치까지 찾음 / "local" = 로컬 감지 모델로 위치를 찾고 Gemini는 번역만
    context: 앞 페이지 대사(build_context 결과). names_out: 수집된 (원문, 번역) 고유명사가 추가됨
    mask_out: detector="local"이면 글자 픽셀 마스크가 추가됨 (다시 그릴 때 재사용)"""
    image = image.convert("RGB")
    spans = split_tall_image(image)
    regions: list[Region] = []
    slice_auto: dict[str, str] = {}
    prev_ye = 0
    use_mask = detector == "local" and _local_mask_available()
    if detector == "gemini" and local_mask:
        try:
            import models

            use_mask = models.is_available("detector")  # 받아둔 감지 모델이 있으면 지우기에만 활용
        except Exception:
            use_mask = False
    full_mask = np.zeros((image.height, image.width), np.uint8) if use_mask else None
    for i, (ys, ye) in enumerate(spans):
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("작업이 중지되었습니다.")
        if len(spans) > 1:
            log(f"  조각 {i + 1}/{len(spans)} 번역 중…")
        part = image.crop((0, ys, image.width, ye))
        # 웹툰 조각끼리도 문맥과 고유명사 이어주기
        ctx = context if i == 0 else build_context(regions)
        slice_glossary = merge_glossary(glossary, slice_auto)
        bubbles: list = []  # 이 조각의 말풍선 전체 박스

        if detector == "local":
            import models

            log("  로컬 모델로 글자 위치 찾는 중…")
            layout, m = models.detect_layout(part, bubbles_out=bubbles)
            if full_mask is not None and m is not None:
                full_mask[ys:ye] = np.maximum(full_mask[ys:ye], m)
            boxes = [b[:4] for b in _reading_order(layout, part.height, rtl=rtl)]
            page_fn = lambda: translate_boxes_with_page(
                part,
                boxes,
                api_key,
                model,
                slice_glossary,
                include_sfx,
                context=ctx,
                log=log,
                stop_event=stop_event,
                rtl=rtl,
                thinking_level=thinking_level,
                service_tier=service_tier,
                usage_out=usage_out,
            )
            text_fn = lambda: translate_crops(
                part,
                boxes,
                api_key,
                model,
                slice_glossary,
                context=ctx,
                log=log,
                stop_event=stop_event,
                rtl=rtl,
                thinking_level=thinking_level,
                service_tier=service_tier,
                usage_out=usage_out,
            )
        else:
            if full_mask is not None:
                import models

                log("  로컬 모델로 글자 픽셀 찾는 중(지우기용)…")
                full_mask[ys:ye] = np.maximum(full_mask[ys:ye], models.detect_text(part)[1])
                if models.is_available("bubble_detector"):
                    try:
                        models.detect_bubbles(part, bubbles_out=bubbles)
                    except Exception as e:  # 식자 공간 보조용이라 실패해도 번역은 계속
                        log(f"  말풍선 감지 실패(무시): {e}")
            page_fn = lambda: detect_and_translate(
                part,
                api_key,
                model,
                slice_glossary,
                include_sfx,
                context=ctx,
                log=log,
                stop_event=stop_event,
                rtl=rtl,
                thinking_level=thinking_level,
                service_tier=service_tier,
                usage_out=usage_out,
            )
            text_fn = lambda: translate_text_only(
                part,
                api_key,
                model,
                slice_glossary,
                ctx,
                log=log,
                stop_event=stop_event,
                rtl=rtl,
                thinking_level=thinking_level,
                service_tier=service_tier,
                usage_out=usage_out,
            )

        if mode == "text":
            found, names = text_fn()
        else:
            try:
                found, names = page_fn()
            except ContentBlocked as e:
                if mode == "page":
                    raise RuntimeError(f"안전 필터에 막혔습니다: {e}. '텍스트만' 모드로 다시 시도해 보세요.")
                log(f"  페이지가 차단됨({e}) → 글자 부분만 잘라서 다시 시도")
                try:
                    found, names = text_fn()
                except ContentBlocked as e2:
                    raise RuntimeError(f"텍스트만 보내도 차단됨: {e2}")
        for k, v in names:
            slice_auto.setdefault(k, v)
        if names_out is not None:
            names_out.extend(names)
        flag_suspicious(found, part.width, part.height)  # 조각 기준으로 판단
        _attach_bubbles(found, bubbles)
        _shift_y(found, ys)
        if i == 0:
            regions.extend(found)
        else:
            _merge_slice_regions(regions, found, prev_ye, ys)
        prev_ye = ye
    log(f"  텍스트 {len(regions)}개 감지")
    if mask_out is not None and full_mask is not None:
        mask_out.append(full_mask)
    return render(image, regions, font_path, full_mask, use_lama, render_cache, font_map=font_map), regions


def _local_mask_available() -> bool:
    try:
        import models

        return models.is_available("detector")
    except Exception:
        return False


def detect_regions(
    image: Image.Image,
    rtl: bool = True,
    log: Callable[[str], None] = print,
    stop_event: Optional[threading.Event] = None,
) -> tuple[list[Region], Optional[np.ndarray]]:
    """[1차 스캔] 로컬 감지 모델로 글자 박스만 찾는다 (Gemini 호출 없음).
    반환: (번역이 비어 있는 Region 목록, 글자 픽셀 마스크 또는 None)"""
    import models

    image = image.convert("RGB")
    spans = split_tall_image(image)
    regions: list[Region] = []
    full_mask = np.zeros((image.height, image.width), np.uint8) if _local_mask_available() else None
    prev_ye = 0
    for i, (ys, ye) in enumerate(spans):
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("작업이 중지되었습니다.")
        if len(spans) > 1:
            log(f"  조각 {i + 1}/{len(spans)} 감지 중…")
        part = image.crop((0, ys, image.width, ye))
        bubbles: list = []
        layout, m = models.detect_layout(part, bubbles_out=bubbles)
        if full_mask is not None and m is not None:
            full_mask[ys:ye] = np.maximum(full_mask[ys:ye], m)
        found = [Region(x1, y1, x2, y2, "", "", kind) for x1, y1, x2, y2, kind in _reading_order(layout, part.height, rtl)]
        _attach_bubbles(found, bubbles)
        _shift_y(found, ys)
        if i == 0:
            regions.extend(found)
        else:
            _merge_slice_regions(regions, found, prev_ye, ys)
        prev_ye = ye
    log(f"  박스 {len(regions)}개 감지")
    return regions, full_mask


def translate_regions(
    image: Image.Image,
    regions: list[Region],
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    glossary: str = "",
    include_sfx: bool = False,
    log: Callable[[str], None] = print,
    mode: str = "auto",
    context: str = "",
    names_out: Optional[list] = None,
    stop_event: Optional[threading.Event] = None,
    rtl: bool = True,
    thinking_level: Optional[str] = None,
    service_tier: Optional[str] = None,
    usage_out: Optional[dict] = None,
) -> tuple[list[Region], int]:
    """[박스 기준 번역] 이미 정해진 박스(1차 스캔 + 사용자 수정)는 그대로 두고 번역만 받는다.
    박스마다 번호를 그려 페이지째 보내고, 차단되면 박스 부분만 잘라 보낸다.
    반환: (번역된 Region 목록 — 박스 위치는 입력 그대로, 번역할 글자가 없어 뺀 박스 수)"""
    image = image.convert("RGB")
    spans = split_tall_image(image)
    # 박스는 중심이 들어가는 조각 하나에만 배정 (조각이 겹쳐도 중복 번역 없음)
    owner: dict[int, int] = {}
    for idx, r in enumerate(regions):
        cy = (r.y1 + r.y2) / 2
        owner[idx] = next((k for k, (ys, ye) in enumerate(spans) if ys <= cy < ye), len(spans) - 1)
    results: dict[int, Region] = {}
    auto: dict[str, str] = {}
    for k, (ys, ye) in enumerate(spans):
        idxs = [i for i in range(len(regions)) if owner[i] == k]
        if not idxs:
            continue
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("작업이 중지되었습니다.")
        if len(spans) > 1:
            log(f"  조각 {k + 1}/{len(spans)} 번역 중…")
        top = max(0, min(regions[i].y1 for i in idxs) - 8) if len(spans) > 1 else 0
        top = min(top, ys)
        bot = max(ye, max(regions[i].y2 for i in idxs) + 8) if len(spans) > 1 else image.height
        bot = min(bot, image.height)
        part = image.crop((0, top, image.width, bot))
        band = max(1, part.height // 10)
        order = sorted(
            idxs,
            key=lambda i: ((regions[i].y1 + regions[i].y2) // 2 // band, -regions[i].x2 if rtl else regions[i].x1),
        )
        boxes = [(regions[i].x1, regions[i].y1 - top, regions[i].x2, regions[i].y2 - top) for i in order]
        done_ctx = [results[i] for i in sorted(results)]
        ctx = context if not done_ctx else build_context(done_ctx)
        gl = merge_glossary(glossary, auto)
        kw = dict(
            context=ctx,
            log=log,
            stop_event=stop_event,
            rtl=rtl,
            thinking_level=thinking_level,
            service_tier=service_tier,
            usage_out=usage_out,
        )
        if mode == "text":
            found, names = translate_crops(part, boxes, api_key, model, gl, **kw)
        else:
            try:
                found, names = translate_boxes_with_page(part, boxes, api_key, model, gl, include_sfx, **kw)
            except ContentBlocked as e:
                if mode == "page":
                    raise RuntimeError(f"안전 필터에 막혔습니다: {e}. '텍스트만' 모드로 다시 시도해 보세요.")
                log(f"  페이지가 차단됨({e}) → 박스 부분만 잘라서 다시 시도")
                try:
                    found, names = translate_crops(part, boxes, api_key, model, gl, **kw)
                except ContentBlocked as e2:
                    raise RuntimeError(f"텍스트만 보내도 차단됨: {e2}")
        for a, b in names:
            auto.setdefault(a, b)
        if names_out is not None:
            names_out.extend(names)
        by_box = {(f.x1, f.y1, f.x2, f.y2): f for f in found}
        for i, bx in zip(order, boxes):
            f = by_box.get(bx)
            if f is None or (f.kind == "sfx" and not include_sfx):
                continue
            src = regions[i]
            results[i] = Region(
                src.x1, src.y1, src.x2, src.y2, f.original, f.translation, f.kind,
                bubble=src.bubble, angle=src.angle, vertical=src.vertical,
            )  # fmt: skip
    out = [results[i] for i in range(len(regions)) if i in results]
    skipped = len(regions) - len(out)
    log(f"  박스 {len(out)}개 번역" + (f", 번역할 글자가 없어 {skipped}개 제외" if skipped else ""))
    return out, skipped


def draw_debug(image: Image.Image, regions: list[Region]) -> Image.Image:
    """감지된 박스를 표시한 확인용 이미지"""
    dbg = image.convert("RGB").copy()
    d = ImageDraw.Draw(dbg)
    for i, r in enumerate(regions):
        d.rectangle((r.x1, r.y1, r.x2, r.y2), outline=(255, 0, 0), width=3)
        d.text((r.x1 + 3, r.y1 + 2), str(i + 1), fill=(255, 0, 0))
    return dbg


def natural_key(p: str | Path):
    """파일명을 숫자 순서(page1, page2, page10)로 정렬하기 위한 키."""
    pp = Path(p)
    return [(0, int(t), "") if t.isdigit() else (1, 0, t.lower()) for t in re.split(r"(\d+)", pp.stem)] + [
        (-1, 0, pp.suffix.lower())
    ]


# ---------------------------------------------------------------------------
# ZIP 안의 이미지 (압축을 풀지 않고 바로 읽는다)
# ---------------------------------------------------------------------------

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def zip_member_name(info: zipfile.ZipInfo) -> str:
    """ZIP 안 파일의 표시용 이름. UTF-8 표시가 없는 옛 ZIP은 일본어·한국어 이름이 깨지므로 되살린다"""
    if info.flag_bits & 0x800:
        return info.filename
    try:
        raw = info.filename.encode("cp437")
    except UnicodeEncodeError:
        return info.filename
    found = {}
    for enc in ("utf-8", "cp932", "cp949"):
        try:
            found[enc] = raw.decode(enc)
        except UnicodeDecodeError:
            pass
    if "utf-8" in found:
        return found["utf-8"]
    if re.search(r"[\u3041-\u30fe]", found.get("cp932", "")):  # 전각 가나가 나오면 일본어
        return found["cp932"]
    return found.get("cp949") or found.get("cp932") or info.filename


def zip_images(path: str | Path) -> list[str]:
    """ZIP 안의 이미지 파일들(하위 폴더 포함)을 폴더별·숫자 순서로 돌려준다."""
    with zipfile.ZipFile(path) as zf:
        found = []
        for info in zf.infolist():
            parts = PurePosixPath(zip_member_name(info).replace("\\", "/")).parts
            if info.is_dir() or not parts or "__MACOSX" in parts or parts[-1].startswith("."):
                continue
            if PurePosixPath(parts[-1]).suffix.lower() in IMAGE_EXT:
                if info.flag_bits & 0x1:
                    raise ValueError("암호가 걸린 ZIP입니다")
                # natural_key는 확장자를 떼므로, 폴더 이름("vol.10")이 잘리지 않게 가짜 확장자를 붙인다
                key = [natural_key(d + ".d") for d in parts[:-1]] + [natural_key(parts[-1])]
                found.append((key, info.filename))
    return [name for _, name in sorted(found)]


# ---------------------------------------------------------------------------
# 내보내기 이름: 원본 파일/폴더 이름에서 작가·제목 추출
# ---------------------------------------------------------------------------

_GENERIC_DIRS = {
    "desktop", "downloads", "download", "documents", "pictures", "images", "image", "img", "imgs",
    "temp", "tmp", "새 폴더", "바탕 화면", "다운로드", "문서", "사진", "new folder",
}
_TRAIL_TAG = re.compile(r"\s*(\[[^\]]*\]|\([^)]*\)|【[^】]*】|\{[^}]*\})\s*$")
_LEAD_EVENT = re.compile(r"^\s*\((?:C\d+|COMIC[^)]*|[^)]*\d{4}[^)]*)\)\s*", re.I)
_PAGE_SUFFIX = re.compile(r"[\s_\-.#]*(?:p|page|pg|ch|ep|화|권|_)?\s*\d+\s*$", re.I)


def has_hangul(text: str) -> bool:
    return any("\uac00" <= ch <= "\ud7a3" for ch in text)


def parse_work_name(name: str) -> tuple[str, str]:
    """'[작가] 제목 (원작) [언어]' 같은 이름에서 (작가, 제목)을 뽑는다. 작가가 없으면 ''.

    - '(C99) [서클 (작가)] 제목' → 괄호 안 작가 이름 사용
    - '작가 - 제목' 형태도 인식
    """
    s = re.sub(r"\s+", " ", name.replace("_", " ")).strip()
    s = _LEAD_EVENT.sub("", s)
    author = ""
    m = re.match(r"^\s*[\[【]([^\]】]+)[\]】]\s*(.*)$", s)
    if m:
        author, s = m.group(1).strip(), m.group(2)
        inner = re.search(r"\(([^)]+)\)\s*$", author)
        if inner:
            author = inner.group(1).strip()
    prev = None
    while prev != s:  # 뒤에 붙은 [언어] (원작) {스캔} 태그 제거
        prev = s
        s = _TRAIL_TAG.sub("", s)
    title = s.strip(" -_.")
    if not author:
        m = re.match(r"^(.{1,40}?)\s+-\s+(.+)$", title)
        if m:
            author, title = m.group(1).strip(), m.group(2).strip()
    if not title:
        title, author = author, ""
    return author, title


def guess_work_source(paths: list[str]) -> str:
    """페이지들의 원본 이름 중 작품명으로 쓸 것. 공통 폴더 이름이 일반 폴더면 첫 파일 이름을 쓴다."""
    if not paths:
        return ""
    first = Path(paths[0])
    folder = first.parent.name
    if folder and folder.lower() not in _GENERIC_DIRS and not re.fullmatch(r"[\d\s_\-.]+", folder):
        return folder
    stem = _PAGE_SUFFIX.sub("", first.stem).strip(" -_.")
    return stem or folder or first.stem


def safe_filename(name: str, max_len: int = 120) -> str:
    """윈도우에서 쓸 수 없는 문자를 바꾸고 길이를 줄인다"""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if name.upper() in {"CON", "PRN", "AUX", "NUL"} or re.fullmatch(r"(?i)(COM|LPT)\d", name):
        name = f"_{name}"
    return name[:max_len].rstrip(" .") or "번역 결과"


def format_work_name(author: str, title: str) -> str:
    author, title = author.strip(), title.strip()
    return safe_filename(f"[{author}] {title}" if author else title)


class _TitleResult(BaseModel):
    title: str = Field(description="한국어로 옮긴 작품 제목")


def translate_title(title: str, api_key: Optional[str], model: str = "", log: Optional[Callable[[str], None]] = None) -> str:
    """작품 제목을 한국어로. 이미 한글이 있거나 실패하면 원래 제목 그대로."""
    if not title.strip() or has_hangul(title):
        return title
    client = _client(api_key, model=model)
    prompt = (
        "다음은 만화/웹툰 작품 제목입니다. 한국 정식 발매·통용 제목이 있으면 그것을, 없으면 자연스러운 한국어로 옮기세요. "
        "고유명사는 한국어 표기로. 설명 없이 제목만.\n\n제목: " + title
    )
    try:
        res = _call_gemini(client, model or DEFAULT_MODEL, [prompt], _TitleResult, retries=2, log=log, thinking_level="low")
        out = (res.title or "").strip().strip("\"'「」『』")
        return out or title
    except Exception as e:
        if log:
            log(f"제목 번역 실패, 원래 제목 사용: {e}")
        return title


def unique_stem(name: str, used: set[str]) -> str:
    """출력 파일명 충돌을 피하는 고유 stem을 반환하고 used에 대소문자 무시로 기록한다."""
    stem = Path(name).stem
    cand = stem
    n = 2
    while cand.lower() in used:
        cand = f"{stem}_{n}"
        n += 1
    used.add(cand.lower())
    return cand


def save_regions(path: str | Path, image_name: str, size: tuple[int, int], regions: list[Region]) -> None:
    data = {"image": image_name, "width": size[0], "height": size[1], "regions": [r.to_dict() for r in regions]}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_regions(path: str | Path) -> list[Region]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Region.from_dict(d) for d in data["regions"]]
