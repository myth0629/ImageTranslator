"""
API 없이 PC에서 번역하는 로컬 엔진 (Gemma 4 26B A4B + llama.cpp)

- 실행 파일과 모델(약 16GB)은 처음 쓸 때 사용자 폴더의 LocalLLM 아래에 받는다. (앱을 업데이트·삭제해도 남음)
- 첫 번역 때 llama-server를 이 PC 안에서만 접속되게 띄우고, 한동안 쓰지 않거나 앱을 닫으면 종료한다.
- NVIDIA 그래픽카드(VRAM 8GB 이상)와 남은 RAM 약 14GB를 기준으로 맞췄다.
"""
from __future__ import annotations

import atexit
import base64
import ctypes
import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

LOCAL_MODEL = "local:gemma-4-26b"
LABEL = "Gemma 4 26B"
_LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13599/"
_HF = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/resolve/7b92b5b28818151e8669af2e45e88d6086f490dd/"
# 저장 경로: (주소, 크기, SHA-256)
ZIPS = {
    "zips/llama.zip": (
        _LLAMA + "llama-b13599-bin-win-cuda-13.5-x64.zip",
        239839125,
        "bfb45d9eb3f487c87f8624439f8055495cc51e1728cac28d44cbef8729efc64e",
    ),
    "zips/cudart.zip": (
        _LLAMA + "cudart-llama-bin-win-cuda-13.5-x64.zip",
        426314199,
        "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    ),
}
MODEL_FILE = "gemma4/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
MMPROJ_FILE = "gemma4/mmproj-F16.gguf"
GGUFS = {
    MODEL_FILE: (
        _HF + "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
        14249047104,
        "a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891",
    ),
    MMPROJ_FILE: (
        _HF + "mmproj-F16.gguf",
        1193058784,
        "d00f211a7d4f7fb19bd9b75d8e9342eccffb5920b08fd9562167560fdfcc5dd1",
    ),
}
MIN_FREE_RAM_GB = 11
IDLE_SECONDS = 300
START_TIMEOUT = 240
REQUEST_TIMEOUT = 600


class LocalTruncated(RuntimeError):
    """응답이 최대 길이에서 잘림"""


def is_local(model: Optional[str]) -> bool:
    return (model or "").startswith("local:")


# ---------------------------------------------------------------------------
# 설치
# ---------------------------------------------------------------------------
def root_dir() -> Path:
    return Path(os.environ.get("IMAGETRANSLATOR_LLM_DIR") or Path.home() / "LocalLLM")


def _server_exe() -> Path:
    return root_dir() / "llama.cpp" / "llama-server.exe"


def _has(rel: str, size: int) -> bool:
    try:
        return (root_dir() / rel).stat().st_size == size
    except OSError:
        return False


def _runtime_ready() -> bool:
    d = root_dir() / "llama.cpp"
    return _server_exe().is_file() and any(d.glob("cublas64*.dll"))


def is_ready() -> bool:
    return _runtime_ready() and all(_has(rel, info[1]) for rel, info in GGUFS.items())


def _missing() -> dict:
    need = {} if _runtime_ready() else dict(ZIPS)
    need.update(GGUFS)
    return {rel: info for rel, info in need.items() if not _has(rel, info[1])}


def missing_bytes() -> int:
    return sum(info[1] for info in _missing().values())


def _nvidia_smi(query: str) -> Optional[int]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def unsupported_reason() -> str:
    """이 PC에서 쓸 수 없으면 이유, 쓸 수 있으면 빈 문자열"""
    if sys.platform != "win32":
        return "로컬 번역은 Windows에서만 지원합니다."
    total = _nvidia_smi("memory.total")
    if total is None:
        return "로컬 번역에는 NVIDIA 그래픽카드(VRAM 8GB 이상)가 필요합니다."
    if total < 7500:
        return f"로컬 번역에는 VRAM 8GB 이상이 필요합니다. (현재 {total / 1024:.0f}GB)"
    return ""


def install(
    progress: Optional[Callable[[int, int], None]] = None, stop_event: Optional[threading.Event] = None
) -> None:
    """없는 파일만 받는다. 중단해도 다음에 이어받는다."""
    root = root_dir()
    root.mkdir(parents=True, exist_ok=True)
    todo = _missing()
    total = sum(info[1] for info in todo.values())
    parts = sum((root / (rel + ".part")).stat().st_size for rel in todo if (root / (rel + ".part")).is_file())
    if shutil.disk_usage(root).free < total - parts + (2 << 30):
        raise RuntimeError(f"디스크 공간이 부족합니다. {root}에 약 {(total - parts) / 1e9 + 2:.0f}GB가 필요합니다.")
    done = 0
    for rel, (url, size, sha) in todo.items():
        base = done
        _fetch(url, root / rel, size, sha, lambda got: progress and progress(base + got, total), stop_event)
        done += size
    if not _runtime_ready():
        for rel in ZIPS:
            with zipfile.ZipFile(root / rel) as z:
                z.extractall(root / "llama.cpp")
    if not is_ready():
        raise RuntimeError("로컬 번역 파일을 설치하지 못했습니다. 다시 시도하세요.")


def _fetch(url, dst: Path, size: int, sha: str, progress, stop_event) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    errors = 0
    while True:
        got = tmp.stat().st_size if tmp.is_file() else 0
        if got > size:
            tmp.unlink()
            got = 0
        if got == size:
            break
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MangaTranslator", "Range": f"bytes={got}-"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if got and r.status != 206:  # 이어받기를 지원하지 않으면 처음부터
                    got = 0
                with open(tmp, "ab" if got else "wb") as f:
                    while chunk := r.read(1 << 20):
                        if stop_event is not None and stop_event.is_set():
                            raise InterruptedError("다운로드가 취소되었습니다.")
                        f.write(chunk)
                        got += len(chunk)
                        errors = 0
                        progress(got)
            if got < size:
                raise OSError("연결이 끊겼습니다.")
        except InterruptedError:
            raise
        except OSError as e:
            errors += 1
            if errors >= 5:
                raise RuntimeError(f"다운로드 실패: {e}. 다시 시도하면 이어받습니다.") from e
            if stop_event is not None and stop_event.wait(3):
                raise InterruptedError("다운로드가 취소되었습니다.") from e
    h = hashlib.sha256()
    with open(tmp, "rb") as f:
        while chunk := f.read(1 << 22):
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("다운로드가 취소되었습니다.")
            h.update(chunk)
    if h.hexdigest() != sha:
        tmp.unlink()
        raise RuntimeError(f"받은 파일이 손상되었습니다 ({dst.name}). 다시 시도하세요.")
    tmp.replace(dst)


# ---------------------------------------------------------------------------
# 서버
# ---------------------------------------------------------------------------
def _free_ram_gb() -> float:
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "ax")
        ]

    st = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.avail / (1 << 30)


def _kill_with_parent(proc: subprocess.Popen):
    """앱이 비정상 종료돼도 서버가 메모리를 잡고 남지 않게 묶는다. 돌려준 핸들이 닫히면 서버도 종료된다."""
    from ctypes import wintypes

    class Limits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD), ("MinWs", ctypes.c_size_t), ("MaxWs", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD), ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
            ("Io", ctypes.c_uint64 * 6), ("Mem", ctypes.c_size_t * 4),
        ]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k.CreateJobObjectW(None, None)
    info = Limits(LimitFlags=0x2000)  # KILL_ON_JOB_CLOSE
    k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    k.AssignProcessToJobObject(job, int(proc._handle))
    return job


class _Server:
    def __init__(self):
        self.lock = threading.Lock()  # 한 번에 한 요청만
        self.proc: Optional[subprocess.Popen] = None
        self.job = None
        self.port = 0
        self.key = ""
        self.timer: Optional[threading.Timer] = None

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, log=None, stop_event=None) -> None:
        """self.lock을 잡은 상태에서 호출"""
        if self.running():
            return
        if not is_ready():
            raise RuntimeError("로컬 번역 모델이 없습니다. [설정] 탭에서 번역 엔진을 '로컬'로 골라 먼저 받으세요.")
        free = _free_ram_gb()
        if free < MIN_FREE_RAM_GB:
            raise RuntimeError(
                f"로컬 번역에 쓸 RAM이 부족합니다 (남은 RAM {free:.1f}GB, {MIN_FREE_RAM_GB}GB 이상 필요). "
                "Unity·브라우저 같은 큰 프로그램을 닫고 다시 시도하세요."
            )
        if log:
            log(f"로컬 모델({LABEL}) 불러오는 중… 처음에는 시간이 걸립니다")
        # VRAM: 모델 약 3.6GB + 감지·LaMa 몫 1.5GB를 뺀 나머지를 전문가 캐시로 쓴다
        vram = _nvidia_smi("memory.free") or 0
        cache = max(0, min(2000, vram - 5100))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.key = secrets.token_hex(16)
        root = root_dir()
        cmd = [
            str(_server_exe()), "-m", str(root / MODEL_FILE), "--mmproj", str(root / MMPROJ_FILE),
            "--host", "127.0.0.1", "--port", str(self.port), "-c", "16384", "-np", "1",
            "-ngl", "99", "-cmoe", "-t", str(max(2, (os.cpu_count() or 4) // 2)), "--reasoning", "off",
        ]  # fmt: skip
        if cache >= 500:
            cmd += ["--moe-cache-mib", str(cache)]
        with open(root / "server.log", "wb") as lf:
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                env={**os.environ, "LLAMA_API_KEY": self.key},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )  # fmt: skip
        if sys.platform == "win32":
            self.job = _kill_with_parent(self.proc)
        deadline = time.monotonic() + START_TIMEOUT
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                self.kill()
                raise InterruptedError("작업이 중지되었습니다.")
            if not self.running():
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2):
                    return
            except OSError:
                time.sleep(0.5)
        self.kill()
        raise RuntimeError(f"로컬 모델을 실행하지 못했습니다. 자세한 내용: {root / 'server.log'}")

    def kill(self) -> None:
        proc, job = self.proc, self.job
        self.proc = self.job = None
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                pass
        if job:
            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(job))

    def post(self, body: dict) -> dict:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
            return json.load(r)

    def idle_later(self) -> None:
        if self.timer is not None:
            self.timer.cancel()
        self.timer = threading.Timer(IDLE_SECONDS, self._idle_stop)
        self.timer.daemon = True
        self.timer.start()

    def _idle_stop(self) -> None:
        if self.timer is threading.current_thread() and self.lock.acquire(blocking=False):
            try:
                self.kill()
            finally:
                self.lock.release()


_server = _Server()


def stop() -> None:
    """서버를 바로 종료해 메모리를 돌려준다. (처리 중인 요청도 끊는다)"""
    if _server.timer is not None:
        _server.timer.cancel()
    _server.kill()


atexit.register(stop)


# ---------------------------------------------------------------------------
# 번역 요청
# ---------------------------------------------------------------------------
def _content(contents: list) -> list[dict]:
    out = []
    for c in contents:
        blob = getattr(c, "inline_data", None)
        if blob is not None:
            url = f"data:{blob.mime_type};base64,{base64.b64encode(blob.data).decode()}"
            out.append({"type": "image_url", "image_url": {"url": url}})
        else:
            out.append({"type": "text", "text": str(c)})
    return out


def generate(contents: list, schema, log=None, stop_event=None, usage_out: Optional[dict] = None):
    """이미지·글(contents)을 보내고 schema(pydantic) 객체를 돌려받는다."""
    body = {
        "messages": [{"role": "user", "content": _content(contents)}],
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "max_tokens": 6000,
        "response_format": {"type": "json_schema", "json_schema": {"name": "result", "schema": schema.model_json_schema()}},
    }
    with _server.lock:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("작업이 중지되었습니다.")
        try:
            _server.start(log, stop_event)
            res = _server.post(body)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"로컬 모델 오류: {e.read().decode('utf-8', 'replace')[:300]}") from e
        except OSError as e:
            if isinstance(e, InterruptedError):
                raise
            _server.kill()  # 다음 요청 때 새로 띄운다
            raise RuntimeError(f"로컬 모델이 응답하지 않습니다: {e}") from e
        finally:
            _server.idle_later()
    if usage_out is not None:
        u = res.get("usage") or {}
        for k, v in (("prompt", u.get("prompt_tokens")), ("output", u.get("completion_tokens")), ("calls", 1)):
            usage_out[k] = int(usage_out.get(k, 0)) + int(v or 0)
    choice = res["choices"][0]
    if choice.get("finish_reason") == "length":
        raise LocalTruncated("로컬 모델의 응답이 최대 길이에서 잘렸습니다. 대사가 많으면 이미지를 나눠서 번역해 보세요.")
    data = json.loads(choice["message"]["content"])
    return schema(**data)
