"""
선택 기능용 로컬 AI 모델 (ONNX, CPU로 동작)

- 말풍선 감지: comic-text-and-bubble-detector (RT-DETR-v2) → 대사 위치 박스 (주력)
- 텍스트 감지: comic-text-detector  → 글자 픽셀 마스크 + 그림 위 글자(효과음) 보충 박스
- 인페인팅  : 만화용 LaMa (AnimeMangaInpainting) → 그림 위 글자를 지운 자리를 자연스럽게 복원

모델 파일은 처음 쓸 때 models 폴더로 자동 다운로드된다.
"""
from __future__ import annotations

import contextlib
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
    "bubble_detector": {
        "file": "comic_bubble_detector_int8.onnx",
        "url": "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/main/detector_int8.onnx",
        "size_mb": 44,
        "label": "말풍선 감지 모델 (comic-text-and-bubble-detector)",
    },
    "detector": {
        "file": "comictextdetector.pt.onnx",
        "url": "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx",
        "size_mb": 95,
        "label": "텍스트 감지 모델 (comic-text-detector)",
    },
    "lama": {
        # dreMaz/AnimeMangaInpainting(만화·애니 30만 장으로 추가 학습한 LaMa)을
        # DirectML에서도 돌아가게 변환한 것 (tools/convert_lama.py)
        "file": "lama-manga-dml.onnx",
        "url": "https://github.com/myth0629/ImageTranslator/releases/download/models-1/lama-manga-dml.onnx",
        "size_mb": 210,
        "label": "만화용 LaMa 인페인팅 모델",
        "old_file": "lama_fp32.onnx",  # v0.10.0까지 쓰던 범용 LaMa. 새 모델을 받기 전까지 계속 사용
    },
}


def model_dir() -> Path:
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
    d = base / "models"
    d.mkdir(exist_ok=True)
    return d


def model_path(key: str) -> Path:
    return model_dir() / MODELS[key]["file"]


def installed_path(key: str) -> Path:
    """실제로 쓸 모델 파일. 새 파일이 아직 없으면 예전 버전 파일을 쓴다"""
    p = model_path(key)
    old = MODELS[key].get("old_file")
    if old and not p.is_file() and p.with_name(old).is_file():
        return p.with_name(old)
    return p


def is_outdated(key: str) -> bool:
    """예전 버전 모델만 받아져 있는지"""
    return installed_path(key) != model_path(key)


def onnx_ok() -> bool:
    try:
        import onnxruntime  # noqa: F401

        return True
    except Exception:
        return False


def is_available(key: str) -> bool:
    return onnx_ok() and installed_path(key).is_file()


# '로컬 감지 모델' 선택 시 필요한 모델들
LOCAL_DETECTOR_KEYS = ["bubble_detector", "detector"]


def local_detector_ready() -> bool:
    return all(is_available(k) for k in LOCAL_DETECTOR_KEYS)


def any_local_detector() -> bool:
    """감지 모델 중 하나라도 있으면 '로컬 감지' 설정을 유지 (없는 쪽은 번역 시작 때 받기를 권함)"""
    return any(is_available(k) for k in LOCAL_DETECTOR_KEYS)


def missing_local_detector() -> list[str]:
    return [k for k in LOCAL_DETECTOR_KEYS if not is_available(k)]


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
        with _session_lock:
            _sessions.pop(key, None)  # 예전 모델로 만든 세션이 남지 않게
        if info.get("old_file"):
            try:
                dst.with_name(info["old_file"]).unlink(missing_ok=True)
            except OSError:
                pass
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
        p = installed_path(key)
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
# DirectML은 서로 다른 모델이라도 동시에 실행하면 프로세스가 죽는다 → GPU 작업은 한 번에 하나만
_dml_lock = threading.Lock()
_download_lock = threading.Lock()
_device_mode: str = "auto"  # "auto" | "gpu" | "cpu"


def get_device_mode() -> str:
    return _device_mode


def set_device(mode: str) -> None:
    """로컬 AI 가속 장치 모드 변경 ('auto', 'gpu', 'cpu'). 바뀌면 세션을 재초기화한다."""
    global _device_mode
    norm = (mode or "auto").strip().lower()
    if norm not in ("auto", "gpu", "cpu"):
        norm = "auto"
    with _session_lock:
        if _device_mode != norm:
            _device_mode = norm
            _sessions.clear()


def available_gpu_providers() -> list[str]:
    if not onnx_ok():
        return []
    try:
        import onnxruntime as ort

        avail = ort.get_available_providers()
    except Exception:
        return []
    return [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider") if p in avail]


def active_device_label() -> str:
    if _device_mode == "cpu":
        return "CPU (수동 설정)"
    gpu = available_gpu_providers()
    if "CUDAExecutionProvider" in gpu:
        return "GPU (CUDA)"
    if "DmlExecutionProvider" in gpu:
        return "GPU (DirectML)"
    if "CoreMLExecutionProvider" in gpu:
        return "GPU (CoreML)"
    return "CPU (GPU 가속 미설치)"


def _session(key: str, force_cpu: bool = False):
    with _session_lock:
        return _session_unlocked(key, force_cpu=force_cpu)


def _session_options(ort):
    """CPU를 덜 쓰는 실행 옵션. 스레드를 4개보다 늘려도 거의 빨라지지 않고 CPU만 더 쓰며,
    스핀(할 일이 없어도 스레드가 계속 도는 것)을 끄면 속도는 거의 같고 낭비가 크게 준다"""
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3  # 오류만 출력 (모델을 읽을 때 나오는 무해한 경고 숨김)
    return so


def _session_unlocked(key: str, force_cpu: bool = False):
    if force_cpu:
        _sessions.pop(key, None)
    if key not in _sessions:
        if not onnx_ok():
            raise RuntimeError("onnxruntime 이 설치되어 있지 않습니다: pip install onnxruntime")
        path = installed_path(key)
        if not path.is_file():
            raise RuntimeError(f"{MODELS[key]['label']} 파일이 없습니다. 먼저 다운로드하세요.")
        import onnxruntime as ort

        so = _session_options(ort)
        if force_cpu or _device_mode == "cpu":
            providers = ["CPUExecutionProvider"]
        else:
            gpu = available_gpu_providers()
            if is_outdated(key):  # 예전 LaMa는 DirectML에서 늘 실패하므로 처음부터 CPU로 실행
                gpu = [p for p in gpu if p != "DmlExecutionProvider"]
            providers = gpu + ["CPUExecutionProvider"]
        if "DmlExecutionProvider" in providers:
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            with _dml_lock if "DmlExecutionProvider" in providers else contextlib.nullcontext():
                _sessions[key] = ort.InferenceSession(str(path), so, providers=providers)
        except Exception as e:
            if providers == ["CPUExecutionProvider"]:
                raise
            print(f"{MODELS[key]['label']} GPU 초기화 실패, CPU로 대체: {e}")
            _sessions[key] = ort.InferenceSession(str(path), _session_options(ort), providers=["CPUExecutionProvider"])
    return _sessions[key]


def _providers(sess) -> list[str]:
    return list(sess.get_providers()) if hasattr(sess, "get_providers") else []


def _run_with_fallback(key: str, feed: dict):
    """GPU 추론 실패 시 CPU 세션으로 재초기화 후 1회 재시도한다."""
    sess = _session(key)
    try:
        with _dml_lock if "DmlExecutionProvider" in _providers(sess) else _run_locks[key]:
            return sess.run(None, feed)
    except Exception as e:
        active = _providers(sess)
        using_gpu = any(p != "CPUExecutionProvider" for p in active)
        if not using_gpu:
            raise
        print(f"{MODELS[key]['label']} GPU 추론 실패, CPU로 재시도: {e}")
        cpu_sess = _session(key, force_cpu=True)
        with _run_locks[key]:
            return cpu_sess.run(None, feed)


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
    blk, seg, _det = _run_with_fallback("detector", {sess.get_inputs()[0].name: x})
    return _postprocess(blk, seg, r, nw, nh, W, H, conf, mask_thr)


# 말풍선 감지 모델 클래스 → 대략적인 종류 (최종 종류는 번역 때 Gemini가 다시 판단)
BUBBLE_LABEL_KIND = {1: "bubble", 2: "narration"}


def detect_bubbles(
    image: Image.Image, conf: float = 0.4, bubbles_out: Optional[list] = None
) -> list[tuple[int, int, int, int, str]]:
    """RT-DETR 말풍선 감지 모델로 글자 박스를 찾는다.
    반환: [(x1, y1, x2, y2, kind)] — 말풍선 안 글자는 "bubble", 말풍선 밖 글자는 "narration".
    bubbles_out: 글자가 아니라 말풍선 전체를 감싸는 박스 (x1, y1, x2, y2)가 추가됨
    """
    sess = _session("bubble_detector")
    rgb = image.convert("RGB")
    W, H = rgb.size
    x = np.asarray(rgb.resize((640, 640), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255.0
    x = np.ascontiguousarray(x)
    ins = sess.get_inputs()
    feed = {ins[0].name: x}
    if len(ins) > 1:
        feed[ins[1].name] = np.array([[W, H]], np.int64)
    labels, boxes, scores = _run_with_fallback("bubble_detector", feed)
    labels, boxes, scores = labels[0], boxes[0], scores[0]
    if bubbles_out is not None:
        whole = (scores >= conf) & (labels == 0)
        b0, s0 = boxes[whole].astype(np.float32), scores[whole]
        for i in _nms(b0, s0, 0.7) if len(b0) else []:
            x1, y1, x2, y2 = (int(round(v)) for v in b0[i].tolist())
            bubbles_out.append((max(0, x1), max(0, y1), min(W, x2), min(H, y2)))
    sel = (scores >= conf) & np.isin(labels, list(BUBBLE_LABEL_KIND))
    labels, boxes, scores = labels[sel], boxes[sel], scores[sel]
    out: list[tuple[int, int, int, int, str]] = []
    if len(boxes):
        for i in _nms(boxes.astype(np.float32), scores, 0.5):
            x1, y1, x2, y2 = boxes[i].tolist()
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(W, int(round(x2))), min(H, int(round(y2)))
            if x2 - x1 >= 6 and y2 - y1 >= 6:
                out.append((x1, y1, x2, y2, BUBBLE_LABEL_KIND[int(labels[i])]))
    return out


def _coverage(box, others) -> float:
    area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    covered = 0
    for o in others:
        ix = min(box[2], o[2]) - max(box[0], o[0])
        iy = min(box[3], o[3]) - max(box[1], o[1])
        if ix > 0 and iy > 0:
            covered += ix * iy
    return covered / area


def detect_layout(
    image: Image.Image, bubbles_out: Optional[list] = None
) -> tuple[list[tuple[int, int, int, int, str]], Optional[np.ndarray]]:
    """로컬 감지: 말풍선 감지 모델 박스(주력) + comic-text-detector가 찾은 나머지 글자(효과음 등) + 글자 마스크.
    둘 중 받아둔 모델만 사용한다. 반환: ([(x1, y1, x2, y2, kind)], 글자 마스크 또는 None)
    bubbles_out: 말풍선 전체 박스 (x1, y1, x2, y2)가 추가됨"""
    boxes: list[tuple[int, int, int, int, str]] = []
    mask: Optional[np.ndarray] = None
    if is_available("bubble_detector"):
        boxes = detect_bubbles(image, bubbles_out=bubbles_out)
    if is_available("detector"):
        ctd_boxes, mask = detect_text(image)
        if not boxes:
            return [(*b, "bubble") for b in ctd_boxes], mask
        main = [b[:4] for b in boxes]
        for b in ctd_boxes:
            if _coverage(b, main) < 0.3:  # 말풍선 감지가 놓친 그림 위 글자
                boxes.append((*b, "sfx"))
    elif not boxes and not is_available("bubble_detector"):
        raise RuntimeError("로컬 감지 모델이 없습니다. 먼저 다운로드하세요.")
    return boxes, mask


# ---------------------------------------------------------------------------
# LaMa 인페인팅
# ---------------------------------------------------------------------------


def _resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """0/1 마스크를 size x size로. 줄일 때 얇은 획이 사라지지 않게, 조금이라도 걸친 픽셀은 모두 1로 둔다."""
    h, w = mask.shape
    if h > size or w > size:
        # uint8로 줄이면 작은 값이 0으로 반올림되므로 float로 계산
        small = cv2.resize(mask.astype(np.float32), (min(w, size), min(h, size)), interpolation=cv2.INTER_AREA)
        mask = (small > 0).astype(np.uint8)
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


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
        mm = _resize_mask(cm, S)
        x_img = im.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        x_msk = mm[None, None].astype(np.float32)
        res = _run_with_fallback("lama", {img_in.name: x_img, msk_in.name: x_msk})[0][0]
        if res.max() <= 1.5:  # 0~1 출력인 모델 대응
            res = res * 255.0
        res = np.clip(res.transpose(1, 2, 0), 0, 255).astype(np.uint8)
        res = cv2.cvtColor(cv2.resize(res, (cw, ch), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR)
        alpha = cv2.GaussianBlur(apply.astype(np.float32), (5, 5), 0)
        alpha = np.maximum(alpha, apply.astype(np.float32))
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]
        blended = res.astype(np.float32) * alpha + crop.astype(np.float32) * (1.0 - alpha)
        crop[:] = np.clip(blended, 0, 255).astype(np.uint8)
        remaining[cy1:cy2, cx1:cx2][apply > 0] = 0
    return out
