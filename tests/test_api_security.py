"""Security and input-validation tests for the SignBridge API.

These run without model weights: every request here is rejected by validation
before any model is loaded.
"""

import importlib
import io
import unittest
import unittest.mock

from fastapi import HTTPException
from fastapi.testclient import TestClient

# `signbridge.web` re-exports the FastAPI instance as `app`, so load the module explicitly.
web_app = importlib.import_module("signbridge.web.app")
app = web_app.app

ALLOWED_ORIGIN = "https://signbridge-ebon.vercel.app"
FOREIGN_ORIGIN = "https://evil.example.com"


class TestCorsPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def _preflight(self, origin: str):
        return self.client.options(
            "/api/nlp/smooth",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )

    def test_allowed_origin_is_echoed(self) -> None:
        resp = self._preflight(ALLOWED_ORIGIN)
        self.assertEqual(resp.headers.get("access-control-allow-origin"), ALLOWED_ORIGIN)

    def test_foreign_origin_is_rejected(self) -> None:
        resp = self._preflight(FOREIGN_ORIGIN)
        self.assertNotEqual(resp.headers.get("access-control-allow-origin"), FOREIGN_ORIGIN)
        self.assertNotEqual(resp.headers.get("access-control-allow-origin"), "*")

    def test_credentials_are_not_allowed(self) -> None:
        resp = self._preflight(ALLOWED_ORIGIN)
        self.assertNotEqual(resp.headers.get("access-control-allow-credentials"), "true")

    def test_origins_can_be_overridden_by_env(self) -> None:
        with unittest.mock.patch.dict("os.environ", {"SIGNBRIDGE_CORS_ORIGINS": "https://a.test, https://b.test"}):
            self.assertEqual(web_app._cors_origins(), ["https://a.test", "https://b.test"])


class TestRequestLimits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_sequence_with_too_many_frames_is_rejected(self) -> None:
        frame = [[0.0, 0.0, 0.0]] * 42
        payload = {"sequence": [frame] * (web_app.MAX_SEQUENCE_FRAMES + 1)}
        resp = self.client.post("/api/predict/sequence", json=payload)
        self.assertEqual(resp.status_code, 422)

    def test_top_k_out_of_range_is_rejected(self) -> None:
        frame = [[0.0, 0.0, 0.0]] * 42
        resp = self.client.post("/api/predict/sequence", json={"sequence": [frame] * 4, "top_k": 500})
        self.assertEqual(resp.status_code, 422)

    def test_unknown_vocabulary_is_rejected(self) -> None:
        frame = [[0.0, 0.0, 0.0]] * 42
        resp = self.client.post("/api/predict/sequence", json={"sequence": [frame] * 4, "vocabulary": "../../etc"})
        self.assertEqual(resp.status_code, 422)

    def test_too_many_glosses_are_rejected(self) -> None:
        resp = self.client.post("/api/nlp/smooth", json={"glosses": ["HELLO"] * 65})
        self.assertEqual(resp.status_code, 422)

    def test_empty_gloss_list_returns_empty_translation(self) -> None:
        resp = self.client.post("/api/nlp/smooth", json={"glosses": []})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["english"], "")

    def test_tts_text_too_long_is_rejected(self) -> None:
        resp = self.client.post("/api/tts/speak", json={"text": "a" * 1001})
        self.assertEqual(resp.status_code, 422)

    def test_tts_empty_text_is_rejected(self) -> None:
        resp = self.client.post("/api/tts/speak", json={"text": ""})
        self.assertEqual(resp.status_code, 422)

    def test_tts_malformed_voice_is_rejected(self) -> None:
        resp = self.client.post("/api/tts/speak", json={"text": "hello", "voice": "../../secret"})
        self.assertEqual(resp.status_code, 422)

    def test_personalization_rejects_unsafe_user_id(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            web_app._safe_user_id("../admin")
        self.assertEqual(ctx.exception.status_code, 400)


class TestVideoUpload(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def _upload(self, name: str, data: bytes, **form):
        return self.client.post(
            "/api/predict/video",
            files={"file": (name, io.BytesIO(data), "application/octet-stream")},
            data=form,
        )

    def test_unsupported_extension_is_rejected(self) -> None:
        resp = self._upload("payload.exe", b"MZ")
        self.assertEqual(resp.status_code, 400)

    def test_top_k_out_of_range_is_rejected(self) -> None:
        resp = self._upload("clip.mp4", b"0", top_k="999")
        self.assertEqual(resp.status_code, 422)

    def test_oversized_upload_is_rejected(self) -> None:
        with unittest.mock.patch.object(web_app, "MAX_UPLOAD_BYTES", 1024):
            resp = self._upload("../../escape.mp4", b"0" * 4096)
        self.assertEqual(resp.status_code, 413)


class TestErrorResponses(unittest.TestCase):
    def test_internal_error_hides_exception_details(self) -> None:
        secret = "db password is hunter2 at /srv/secret/path.py line 42"
        with self.assertLogs(web_app.logger, level="ERROR"):
            err = web_app._internal_error("Sequence prediction", RuntimeError(secret))
        self.assertEqual(err.status_code, 500)
        self.assertNotIn("hunter2", err.detail)
        self.assertNotIn("/srv/secret", err.detail)
        self.assertIn("Sequence prediction failed", err.detail)


if __name__ == "__main__":
    unittest.main()
