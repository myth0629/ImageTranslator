"""GitHub Releases 기반 인앱 자동 업데이트 모듈 (표준 라이브러리 전용)."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from version import APP_NAME, APP_VERSION, GITHUB_REPO

_ALLOWED_HOSTS = {
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
}


@dataclass
class UpdateInfo:
    current_version: str
    latest_version: str
    available: bool
    release_url: str = ""
    notes: str = ""
    installer_url: str = ""
    installer_name: str = ""
    installer_size: int = 0
    portable_url: str = ""
    portable_name: str = ""
    sha256_url: str = ""


def parse_version(v: str) -> tuple[int, ...]:
    """'v1.2.3-beta' -> (1, 2, 3). 파싱 불가하면 (0,)."""
    s = (v or "").strip().lstrip("vV")
    m = re.match(r"(\d+(?:\.\d+)*)", s)
    if not m:
        return (0,)
    return tuple(int(part) for part in m.group(1).split("."))


def is_newer(latest: str, current: str) -> bool:
    lt = parse_version(latest)
    ct = parse_version(current)
    n = max(len(lt), len(ct))
    return lt + (0,) * (n - len(lt)) > ct + (0,) * (n - len(ct))


def _validate_download_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url or "")
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in _ALLOWED_HOSTS:
        raise RuntimeError(f"허용되지 않은 업데이트 다운로드 URL입니다: {url}")


def _parse_sha256sums(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (text or "").lstrip("\ufeff").splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if m:
            out[Path(m.group(2).strip()).name.lower()] = m.group(1).lower()
    return out


def check_for_update(
    current_version: str = APP_VERSION,
    repo: str = GITHUB_REPO,
    timeout: int = 15,
) -> UpdateInfo:
    """GitHub Releases 최신 버전을 조회해 UpdateInfo를 반환한다."""
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    req = urllib.request.Request(
        api_url,
        headers={
            "User-Agent": f"{APP_NAME}/{current_version}",
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return UpdateInfo(
                current_version=current_version,
                latest_version=current_version,
                available=False,
                release_url=f"https://github.com/{repo}/releases",
            )
        raise RuntimeError(f"업데이트 확인 실패 (HTTP {e.code}): {e.reason}")

    latest_tag = str(data.get("tag_name") or "").strip()
    latest_version = latest_tag.lstrip("vV") or current_version
    release_url = str(data.get("html_url") or f"https://github.com/{repo}/releases")
    notes = str(data.get("body") or "")

    installer_url = installer_name = ""
    installer_size = 0
    fallback_exe: tuple[str, str, int] | None = None
    portable_url = portable_name = ""
    sha256_url = ""

    for asset in data.get("assets") or []:
        name = str(asset.get("name") or "")
        url = str(asset.get("browser_download_url") or "")
        size = int(asset.get("size") or 0)
        low = name.lower()
        if not url:
            continue
        if "sha256" in low:
            sha256_url = url
        elif low.endswith(".exe"):
            if "setup" in low:
                installer_url, installer_name, installer_size = url, name, size
            elif fallback_exe is None:
                fallback_exe = (url, name, size)
        elif low.endswith(".zip") and not portable_url:
            portable_url, portable_name = url, name

    if not installer_url and fallback_exe is not None:
        installer_url, installer_name, installer_size = fallback_exe

    return UpdateInfo(
        current_version=current_version,
        latest_version=latest_version,
        available=is_newer(latest_version, current_version),
        release_url=release_url,
        notes=notes,
        installer_url=installer_url,
        installer_name=installer_name,
        installer_size=installer_size,
        portable_url=portable_url,
        portable_name=portable_name,
        sha256_url=sha256_url,
    )


def _fetch_expected_sha256(sha256_url: str, filename: str, timeout: int = 15) -> Optional[str]:
    _validate_download_url(sha256_url)
    req = urllib.request.Request(sha256_url, headers={"User-Agent": f"{APP_NAME}/{APP_VERSION}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read().decode("utf-8", errors="replace")
    sums = _parse_sha256sums(text)
    return sums.get(Path(filename).name.lower())


def download_update(
    info: UpdateInfo,
    progress: Optional[Callable[[int, int], None]] = None,
    stop_event: Optional[threading.Event] = None,
    dest_dir: Optional[Path] = None,
) -> Path:
    """설치 파일(.exe)을 다운로드하고 SHA-256 검증(제공 시) 후 경로를 반환한다."""
    if not info.installer_url or not info.installer_name:
        raise RuntimeError("설치 파일(.exe) 다운로드 URL이 없습니다.")
    _validate_download_url(info.installer_url)

    out_dir = Path(dest_dir) if dest_dir is not None else Path(tempfile.gettempdir()) / f"{APP_NAME}_update"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(info.installer_name).name
    dst = out_dir / safe_name
    tmp = dst.with_suffix(dst.suffix + ".part")

    req = urllib.request.Request(info.installer_url, headers={"User-Agent": f"{APP_NAME}/{info.current_version}"})
    hasher = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or info.installer_size or 0)
            got = 0
            while True:
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError("업데이트 다운로드가 취소되었습니다.")
                chunk = r.read(1 << 19)
                if not chunk:
                    break
                f.write(chunk)
                hasher.update(chunk)
                got += len(chunk)
                if progress:
                    progress(got, total)
        if total > 0 and got != total:
            raise RuntimeError(f"다운로드가 완전하지 않습니다 ({got}/{total} bytes). 다시 시도하세요.")

        if info.sha256_url:
            expected = _fetch_expected_sha256(info.sha256_url, safe_name)
            if expected and hasher.hexdigest().lower() != expected:
                raise RuntimeError("다운로드 파일 무결성(SHA-256) 검증에 실패했습니다.")

        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def launch_installer(installer_path: Path, silent: bool = True) -> subprocess.Popen:
    """설치 프로그램을 분리 프로세스로 실행한다."""
    cmd = [str(installer_path)]
    if silent:
        cmd += ["/SILENT", "/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"]
    if getattr(sys, "frozen", False):
        cmd.append(f"/DIR={Path(sys.executable).parent}")
    return subprocess.Popen(cmd)
