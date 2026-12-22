import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

import core
import local_llm


def _reply(data, finish="stop"):
    return {
        "choices": [{"finish_reason": finish, "message": {"content": json.dumps(data)}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


class TestGenerate(unittest.TestCase):
    def setUp(self):
        self.post = mock.Mock()
        for name, new in (("start", mock.Mock()), ("post", self.post), ("idle_later", mock.Mock())):
            p = mock.patch.object(local_llm._server, name, new)
            p.start()
            self.addCleanup(p.stop)
        self.img = Image.new("RGB", (200, 200), "white")
        self.item = {"id": 1, "original": "はい", "translation": "네", "kind": "bubble"}

    def test_translates_boxes_without_api_key(self):
        self.post.return_value = _reply({"items": [self.item], "names": []})
        usage = {}
        with mock.patch.dict("os.environ", {}, clear=True):
            regions, _ = core.translate_boxes_with_page(
                self.img, [(10, 10, 60, 60)], None, local_llm.LOCAL_MODEL, usage_out=usage
            )
        self.assertEqual([r.translation for r in regions], ["네"])
        self.assertEqual(usage, {"prompt": 10, "output": 5, "calls": 1})
        body = self.post.call_args.args[0]
        self.assertTrue(body["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertNotIn("refused", body["response_format"]["json_schema"]["schema"]["properties"])

    def test_truncated_reply(self):
        self.post.return_value = _reply({}, finish="length")
        with self.assertRaises(core.OutputTruncated):
            core.translate_boxes_with_page(self.img, [(10, 10, 60, 60)], None, local_llm.LOCAL_MODEL)

    def test_low_ram_does_not_launch(self):
        server = local_llm._Server()
        with mock.patch.object(local_llm, "is_ready", return_value=True), \
                mock.patch.object(local_llm, "_free_ram_gb", return_value=3.0), \
                mock.patch.object(local_llm.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "RAM"):
                server.start()
            popen.assert_not_called()


class TestDownload(unittest.TestCase):
    def test_resume_and_hash_check(self):
        data = bytes(range(256)) * 20
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "sub" / "m.gguf"
            dst.parent.mkdir()
            part = dst.with_name("m.gguf.part")
            part.write_bytes(data[:1000])

            def urlopen(req, timeout=0):
                start = int(req.get_header("Range")[6:-1])
                r = mock.MagicMock(status=206)
                r.__enter__.return_value = r
                r.read = io.BytesIO(data[start:]).read
                return r

            sha = hashlib.sha256(data).hexdigest()
            with mock.patch("urllib.request.urlopen", side_effect=urlopen) as op:
                local_llm._fetch("http://x", dst, len(data), sha, lambda got: None, None)
                self.assertEqual(op.call_args.args[0].get_header("Range"), "bytes=1000-")
                self.assertEqual(dst.read_bytes(), data)
                with self.assertRaisesRegex(RuntimeError, "손상"):
                    local_llm._fetch("http://x", dst.with_name("n"), len(data), "0" * 64, lambda got: None, None)
                self.assertFalse(dst.with_name("n").exists())
                stop = threading.Event()
                stop.set()
                with self.assertRaises(InterruptedError):
                    local_llm._fetch("http://x", dst.with_name("o"), len(data), sha, lambda got: None, stop)


if __name__ == "__main__":
    unittest.main()
