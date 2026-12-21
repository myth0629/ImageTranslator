from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import updater


class TestUpdater(unittest.TestCase):
    def test_parse_version_and_is_newer(self):
        self.assertEqual(updater.parse_version("v1.2.3-beta"), (1, 2, 3))
        self.assertEqual(updater.parse_version("0.10.0"), (0, 10, 0))
        self.assertEqual(updater.parse_version("invalid"), (0,))
        self.assertTrue(updater.is_newer("v1.0.1", "1.0.0"))
        self.assertTrue(updater.is_newer("1.2", "1.1.9"))
        self.assertFalse(updater.is_newer("1.0.0", "1.0.0"))
        self.assertFalse(updater.is_newer("v0.9.9", "1.0.0"))
        self.assertFalse(updater.is_newer("1.0", "1.0.0"))

    def test_check_for_update_parses_assets_and_404(self):
        payload = {
            "tag_name": "v0.2.0",
            "html_url": "https://github.com/myth0629/ImageTranslator/releases/tag/v0.2.0",
            "body": "새 기능 추가",
            "assets": [
                {
                    "name": "ImageTranslator-v0.2.0-win64-portable.zip",
                    "browser_download_url": "https://github.com/myth0629/ImageTranslator/releases/download/v0.2.0/portable.zip",
                    "size": 100,
                },
                {
                    "name": "ImageTranslator-Setup-v0.2.0.exe",
                    "browser_download_url": "https://github.com/myth0629/ImageTranslator/releases/download/v0.2.0/setup.exe",
                    "size": 200,
                },
                {
                    "name": "SHA256SUMS.txt",
                    "browser_download_url": "https://github.com/myth0629/ImageTranslator/releases/download/v0.2.0/SHA256SUMS.txt",
                    "size": 50,
                },
            ],
        }

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def read(self):
                return json.dumps(payload).encode("utf-8")

        with mock.patch("urllib.request.urlopen", return_value=FakeResp()):
            info = updater.check_for_update(current_version="0.1.0")
        self.assertTrue(info.available)
        self.assertEqual(info.latest_version, "0.2.0")
        self.assertEqual(info.installer_name, "ImageTranslator-Setup-v0.2.0.exe")
        self.assertEqual(info.installer_size, 200)
        self.assertEqual(info.portable_name, "ImageTranslator-v0.2.0-win64-portable.zip")
        self.assertTrue(info.sha256_url.endswith("SHA256SUMS.txt"))

        with mock.patch("urllib.request.urlopen", return_value=FakeResp()):
            up_to_date = updater.check_for_update(current_version="0.2.0")
        self.assertFalse(up_to_date.available)

        err404 = urllib.error.HTTPError("https://api.github.com/x", 404, "Not Found", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=err404):
            none_yet = updater.check_for_update(current_version="0.1.0")
        self.assertFalse(none_yet.available)
        self.assertEqual(none_yet.latest_version, "0.1.0")

    def test_download_url_validation(self):
        with self.assertRaises(RuntimeError):
            updater._validate_download_url("http://github.com/a/b.exe")
        with self.assertRaises(RuntimeError):
            updater._validate_download_url("https://evil.example.com/setup.exe")
        updater._validate_download_url("https://objects.githubusercontent.com/some/path")

    def test_download_update_sha256_valid_mismatch_and_cancel(self):
        body = b"installer-bytes-12345" * 10
        good_hash = hashlib.sha256(body).hexdigest()
        sums_text = f"\ufeff{good_hash}  ImageTranslator-Setup-v0.2.0.exe\n"

        def make_resp(data: bytes, content_len: int | None = None):
            class FakeResp:
                def __init__(self):
                    self._bio = io.BytesIO(data)
                    self.headers = {"Content-Length": str(len(data) if content_len is None else content_len)}

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    pass

                def read(self, n=-1):
                    return self._bio.read(n)

            return FakeResp()

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            info = updater.UpdateInfo(
                current_version="0.1.0",
                latest_version="0.2.0",
                available=True,
                installer_url="https://github.com/myth0629/ImageTranslator/releases/download/v0.2.0/ImageTranslator-Setup-v0.2.0.exe",
                installer_name="ImageTranslator-Setup-v0.2.0.exe",
                installer_size=len(body),
                sha256_url="https://github.com/myth0629/ImageTranslator/releases/download/v0.2.0/SHA256SUMS.txt",
            )
            seen_prog = []

            def fake_open(req, timeout=60):
                return make_resp(sums_text.encode("utf-8")) if "SHA256SUMS" in req.full_url else make_resp(body)

            with mock.patch("urllib.request.urlopen", side_effect=fake_open):
                out = updater.download_update(info, progress=lambda g, t: seen_prog.append((g, t)), dest_dir=dest)
            self.assertTrue(out.is_file())
            self.assertEqual(out.read_bytes(), body)
            self.assertTrue(seen_prog and seen_prog[-1] == (len(body), len(body)))

            # SHA-256 mismatch cleans up .part
            out.unlink()
            bad_sums = f"{'0' * 64}  ImageTranslator-Setup-v0.2.0.exe\n"
            with mock.patch(
                "urllib.request.urlopen",
                side_effect=lambda req, timeout=60: make_resp(bad_sums.encode("utf-8")) if "SHA256SUMS" in req.full_url else make_resp(body),
            ):
                with self.assertRaises(RuntimeError):
                    updater.download_update(info, dest_dir=dest)
            self.assertFalse(out.exists())
            self.assertFalse(out.with_suffix(out.suffix + ".part").exists())

            # Cancelled download cleans up .part
            stop = threading.Event()
            stop.set()
            with mock.patch("urllib.request.urlopen", side_effect=lambda req, timeout=60: make_resp(body)):
                with self.assertRaises(InterruptedError):
                    updater.download_update(info, stop_event=stop, dest_dir=dest)
            self.assertFalse(out.exists())
            self.assertFalse(out.with_suffix(out.suffix + ".part").exists())

    def test_launch_installer_flags(self):
        with mock.patch("subprocess.Popen") as popen:
            with mock.patch.object(sys, "frozen", False, create=True):
                updater.launch_installer(Path("C:/tmp/Setup.exe"), silent=True)
            args = popen.call_args[0][0]
            self.assertEqual(args, [str(Path("C:/tmp/Setup.exe")), "/SILENT", "/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"])

        with mock.patch("subprocess.Popen") as popen:
            with mock.patch.object(sys, "frozen", True, create=True), mock.patch.object(
                sys, "executable", r"C:\Users\me\Apps\ImageTranslator\ImageTranslator.exe"
            ):
                updater.launch_installer(Path("C:/tmp/Setup.exe"), silent=True)
            args = popen.call_args[0][0]
            self.assertIn(r"/DIR=C:\Users\me\Apps\ImageTranslator", args)


if __name__ == "__main__":
    unittest.main()
