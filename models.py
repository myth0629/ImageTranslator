"""
선택 기능용 로컬 AI 모델 (ONNX, CPU로 동작)

- 텍스트 감지: comic-text-detector  → 글자 위치 박스 + 글자 픽셀 마스크
- 인페인팅  : LaMa                    → 그림 위 글자를 지운 자리를 자연스럽게 복원

모델 파일은 처음 쓸 때 models 폴더로 자동 다운로드된다.
"""
from __future__ import annotations

import os
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image

MODELS = {
    "detector": {
        "file": "comictextdetector.pt.onnx",
        "url": "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx",
        "size_mb": 95,
        "label": "텍스트 감지 모델 (comic-text-detector)",
    },
    "lama": {
        "file": "lama_fp32.onnx",
        "url": "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        "size_mb": 208,
        "label": "LaMa 인페인팅 모델",
    },
}


def model_dir() -> Path:
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
    d = base / "models"
    d.mkdir(exist_ok=True)
    return d


def model_path(key: str) -> Path:
    return model_dir() / MODELS[key]["file"]


def onnx_ok() -> bool:
    try:
        import onnxruntime  # noqa: F401

        return True
    except Exception:
        return False


def is_available(key: str) -> bool:
    return onnx_ok() and model_path(key).is_file()


def download(
    key: str,
    progress: Optional[Callable[[int, int], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Path:
    """모델 다운로드. progress(받은 바이트, 전체 바이트)"""
    info = MODELS[key]
    dst = model_path(key)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(info["url"], headers={"User-Agent": "MangaTranslator"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            while True:
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError("다운로드가 취소되었습니다.")
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if progress:
                    progress(got, total)
        if total > 0 and got != total:
            raise RuntimeError(f"다운로드가 완전하지 않습니다 ({got}/{total} bytes). 다시 시도하세요.")
        if tmp.stat().st_size < 1_000_000:
            raise RuntimeError("다운로드한 파일이 너무 작습니다. 네트워크 상태를 확인하세요.")
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def ensure(
    key: str,
    progress: Optional[Callable[[int, int], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Path:
    """없으면 받아서 경로 반환"""
    if not onnx_ok():
        raise RuntimeError("onnxruntime 이 설치되어 있지 않습니다: pip install onnxruntime")
    with _download_lock:
        p = model_path(key)
        return p if p.is_file() else download(key, progress, stop_event)


def encode_mask(mask: Optional[np.ndarray]) -> Optional[str]:
    """마스크를 프로젝트 파일에 넣을 수 있게 PNG+base64 문자열로"""
    if mask is None:
        return None
    import base64

    ok, buf = cv2.imencode(".png", mask)
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def decode_mask(data: Optional[str]) -> Optional[np.ndarray]:
    if not data:
        return None
    import base64

    arr = np.frombuffer(base64.b64decode(data), np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)


_sessions: dict[str, object] = {}
_session_lock = threading.Lock()
_run_locks: dict[str, threading.Lock] = {k: threading.Lock() for k in MODELS}
_download_lock = threading.Lock()


def _session(key: str):
    with _session_lock:
        return _session_unlocked(key)


def _session_unlocked(key: str):
    if key not in _sessions:
        if not onnx_ok():
            raise RuntimeError("onnxruntime 이 설치되어 있지 않습니다: pip install onnxruntime")
        if not model_path(key).is_file():
            raise RuntimeError(f"{MODELS[key]['label']} 파일이 없습니다. 먼저 다운로드하세요.")
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (os.cpu_count() or 2))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in ort.get_available_providers()]
        _sessions[key] = ort.InferenceSession(
            str(model_path(key)), so, providers=providers + ["CPUExecutionProvider"]
        )
    return _sessions[key]


# ---------------------------------------------------------------------------
# 텍스트 감지
# ---------------------------------------------------------------------------


def _nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou < thr]
    return keep


def _merge_overlaps(boxes: list[list[int]]) -> list[list[int]]:
    """많이 겹치는 박스(한 말풍선이 둘로 잡힌 경우)를 합친다."""
    changed = True
    while changed:
        changed = False
        out: list[list[int]] = []
        for b in boxes:
            for o in out:
                ix = min(b[2], o[2]) - max(b[0], o[0])
                iy = min(b[3], o[3]) - max(b[1], o[1])
                if ix > 0 and iy > 0 and ix * iy > 0.3 * min((b[2] - b[0]) * (b[3] - b[1]), (o[2] - o[0]) * (o[3] - o[1])):
                    o[:] = [min(b[0], o[0]), min(b[1], o[1]), max(b[2], o[2]), max(b[3], o[3])]
                    changed = True
                    break
            else:
                out.append(list(b))
        boxes = out
    return boxes


def _boxes_from_mask(mask: np.ndarray, existing: list[list[int]]) -> list[list[int]]:
    """블록 감지가 놓친 글자(가로 나레이션, 효과음 등)를 픽셀 마스크에서 보충"""
    H, W = mask.shape
    k = max(5, W // 80)
    merged = cv2.dilate(mask, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats((merged > 0).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, _ = (int(v) for v in stats[i])
        inner = mask[y : y + h, x : x + w] > 0
        if inner.sum() < max(80, H * W * 0.00015) or w < 8 or h < 8:
            continue
        ys, xs = np.nonzero(inner)
        box = [x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1]
        area = (box[2] - box[0]) * (box[3] - box[1])
        covered = 0
        for e in existing:
            ix = min(box[2], e[2]) - max(box[0], e[0])
            iy = min(box[3], e[3]) - max(box[1], e[1])
            if ix > 0 and iy > 0:
                covered += ix * iy
        if covered < 0.5 * area:
            out.append(box)
    # 효과음처럼 글자가 띄엄띄엄 있는 경우: 가까운 것끼리 합치기
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, c = out[i], out[j]
                gap_x = max(a[0], c[0]) - min(a[2], c[2])
                gap_y = max(a[1], c[1]) - min(a[3], c[3])
                size = 0.8 * min(a[2] - a[0], a[3] - a[1], c[2] - c[0], c[3] - c[1])
                if gap_x < size and gap_y < size:
                    out[i] = [min(a[0], c[0]), min(a[1], c[1]), max(a[2], c[2]), max(a[3], c[3])]
                    del out[j]
                    changed = True
                    break
            if changed:
                break
    return out


def _postprocess(blk, seg, r, nw, nh, W, H, conf, mask_thr):
    mask = (seg[0, 0, :nh, :nw] > mask_thr).astype(np.uint8) * 255
    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    # 흩어진 작은 점(스크린톤 오검출) 제거
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    b = blk[0]
    scores = b[:, 4] * b[:, 5:].max(axis=1)
    sel = scores > conf
    b, scores = b[sel], scores[sel]
    boxes: list[list[int]] = []
    if len(b):
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        for i in _nms(xyxy, scores, 0.35):
            x1, y1, x2, y2 = (xyxy[i] / r).tolist()
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(W, int(x2)), min(H, int(y2))
            if x2 - x1 >= 6 and y2 - y1 >= 6:
                boxes.append([x1, y1, x2, y2])
    boxes += _boxes_from_mask(mask, boxes)
    boxes = _merge_overlaps(boxes)
    return [tuple(bx) for bx in boxes], mask


def detect_text(image: Image.Image, conf: float = 0.3, mask_thr: float = 0.3):
    """반환: (글자 블록 박스 목록 [(x1,y1,x2,y2)], 글자 픽셀 마스크 uint8 HxW 0/255)"""
    sess = _session("detector")
    rgb = np.asarray(image.convert("RGB"))
    H, W = rgb.shape[:2]
    S = 1024
    r = min(S / H, S / W)
    nw, nh = max(1, int(round(W * r))), max(1, int(round(H * r)))
    im = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    im = cv2.copyMakeBorder(im, 0, S - nh, 0, S - nw, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    x = np.ascontiguousarray(im.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
    with _run_locks["detector"]:
        blk, seg, _det = sess.run(None, {sess.get_inputs()[0].name: x})
    return _postprocess(blk, seg, r, nw, nh, W, H, conf, mask_thr)


# ---------------------------------------------------------------------------
# LaMa 인페인팅
# ---------------------------------------------------------------------------


def lama_inpaint(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """mask(>0)인 부분을 LaMa로 복원. 마스크 덩어리별로 주변을 잘라 512x512로 처리해서 붙인다."""
    sess = _session("lama")
    ins = sess.get_inputs()
    img_in = next((i for i in ins if len(i.shape) == 4 and i.shape[1] == 3), ins[0])
    msk_in = next((i for i in ins if i is not img_in), ins[-1])
    S = img_in.shape[2] if isinstance(img_in.shape[2], int) else 512

    out = img_bgr.copy()
    H, W = mask.shape
    remaining = (mask > 0).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(remaining, connectivity=8)
    # 가까운 덩어리는 한 번에 처리되도록 박스 단위로 묶기
    rects = _merge_overlaps(
        [[int(x) - 24, int(y) - 24, int(x + w) + 24, int(y + h) + 24] for x, y, w, h, a in stats[1:] if a > 0]
    )
    for x1, y1, x2, y2 in rects:
        bw, bh = x2 - x1, y2 - y1
        side = int(max(bw, bh) * 1.4) + 32  # 주변 문맥 포함한 정사각형
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cx1, cy1 = max(0, cx - side // 2), max(0, cy - side // 2)
        cx2, cy2 = min(W, cx1 + side), min(H, cy1 + side)
        cx1, cy1 = max(0, cx2 - side), max(0, cy2 - side)
        crop = out[cy1:cy2, cx1:cx2]
        cm = remaining[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape[:2]
        rx1, ry1 = max(0, x1) - cx1, max(0, y1) - cy1
        rx2, ry2 = min(W, x2) - cx1, min(H, y2) - cy1
        apply = np.zeros_like(cm)
        apply[max(0, ry1) : min(ch, ry2), max(0, rx1) : min(cw, rx2)] = cm[
            max(0, ry1) : min(ch, ry2), max(0, rx1) : min(cw, rx2)
        ]
        if not apply.any():
            continue
        interp = cv2.INTER_AREA if (cw > S or ch > S) else cv2.INTER_CUBIC
        im = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (S, S), interpolation=interp)
        mm = cv2.resize(cm, (S, S), interpolation=cv2.INTER_NEAREST)
        x_img = im.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        x_msk = mm[None, None].astype(np.float32)
        with _run_locks["lama"]:
            res = sess.run(None, {img_in.name: x_img, msk_in.name: x_msk})[0][0]
        if res.max() <= 1.5:  # 0~1 출력인 모델 대응
            res = res * 255.0
        res = np.clip(res.transpose(1, 2, 0), 0, 255).astype(np.uint8)
        res = cv2.cvtColor(cv2.resize(res, (cw, ch), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR)
        crop[apply > 0] = res[apply > 0]
        remaining[cy1:cy2, cx1:cx2][apply > 0] = 0
    return out
