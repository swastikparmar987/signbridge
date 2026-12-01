"""API endpoint tests with an in-memory fake predictor and fake LLM services.

They exercise the real FastAPI routing, validation, vocabulary restriction and translation
fallback logic without model weights or network access, so they run in CI and fresh clones.
"""

import importlib
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

web_app = importlib.import_module("signbridge.web.app")
runtime = importlib.import_module("signbridge.web.runtime")

CLASSES = ["HELLO", "WATER", "WANT1", "WANT2", "HELP", "DOCTOR", "APPLE", "ZEBRA", "THANKYOU", "YES"]
# Fixed probability ranking returned by the fake model (sums to 1.0)
RANKING = {
    "ZEBRA": 0.40,
    "WANT1": 0.20,
    "WANT2": 0.15,
    "HELLO": 0.10,
    "WATER": 0.05,
    "HELP": 0.04,
    "DOCTOR": 0.03,
    "APPLE": 0.01,
    "THANKYOU": 0.01,
    "YES": 0.01,
}


class FakePredictor:
    device = "onnx-cpu"
    class_names = CLASSES

    def __init__(self):
        self.calls: list[dict[str, Any]] = []

    def predict_sequence(self, sequence, is_normalized=False, top_k=5):
        self.calls.append({"shape": np.asarray(sequence).shape, "top_k": top_k})
        ranked = sorted(RANKING.items(), key=lambda kv: -kv[1])[:top_k]
        top = [{"gloss": g, "confidence": round(p * 100, 2)} for g, p in ranked]
        return {
            "predicted_gloss": top[0]["gloss"],
            "confidence": top[0]["confidence"],
            "top_k": top,
            "is_no_sign": False,
        }


class FakeLLM:
    def __init__(self, english: str = "", available: bool = False):
        self.english, self.available = english, available
        self.model_name, self.api_key, self.device = "fake-llm", "", "cpu"

    def is_available(self):
        return self.available

    def translate_glosses(self, glosses, hypotheses=None, non_manual=None):
        if self.english:
            return {"english": self.english, "latency_ms": 12.5, "status": "success", "engine": "Fake LLM"}
        return {"english": "", "latency_ms": 0.0, "status": "error", "error": "unavailable"}


@pytest.fixture
def fake():
    return FakePredictor()


@pytest.fixture
def client(monkeypatch, fake):
    monkeypatch.setattr(runtime, "get_predictor", lambda *a, **k: fake)
    monkeypatch.setattr(runtime, "groq_service", FakeLLM())
    monkeypatch.setattr(runtime, "qwen_service", FakeLLM())
    return TestClient(web_app.app)


def frames(n=32, two_hands=False):
    seq = np.zeros((n, 42, 3), dtype=np.float32)
    for t in range(n):
        seq[t, :21] = 0.5 + 0.001 * t
        if two_hands:
            seq[t, 21:] = 0.3
    return seq.tolist()


# ---------------------------------------------------------------- service info


def test_health_reports_model_and_engine(client):
    data = client.get("/api/health").json()
    assert data["status"] == "healthy"
    assert data["engine"] == "onnxruntime"
    assert data["num_classes"] == len(CLASSES)


def test_classes_lists_every_gloss(client):
    data = client.get("/api/classes").json()
    assert data["count"] == len(CLASSES)
    assert data["classes"] == CLASSES


def test_vocabulary_search_and_limit(client):
    data = client.get("/api/vocabulary", params={"q": "wa", "limit": 1}).json()
    assert data["returned"] == 1
    assert data["total_matches"] == 3  # WATER, WANT1, WANT2
    assert all("WA" in item["gloss"] for item in data["items"])


def test_vocabulary_limit_is_validated(client):
    assert client.get("/api/vocabulary", params={"limit": 0}).status_code == 422


def test_conversation_vocabulary_is_a_subset(client):
    data = client.get("/api/vocabulary/conversation").json()
    assert set(data["glosses"]) <= set(CLASSES)
    assert "HELLO" in data["glosses"]
    assert "ZEBRA" not in data["glosses"]


def test_demo_vocabulary_is_a_subset_of_conversation_or_classes(client):
    data = client.get("/api/vocabulary/demo").json()
    assert data["count"] == len(data["glosses"])
    assert set(data["glosses"]) <= set(CLASSES)


def test_pipeline_status_reports_services(client):
    data = client.get("/api/pipeline/status").json()
    assert set(data) >= {"groq", "qwen", "tts"}
    assert data["groq"]["available"] is False


# ---------------------------------------------------------------- prediction


def test_predict_full_vocabulary_returns_top_k(client, fake):
    resp = client.post("/api/predict/sequence", json={"sequence": frames(), "top_k": 3})
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_gloss"] == "ZEBRA"
    assert [c["gloss"] for c in data["top_k"]] == ["ZEBRA", "WANT1", "WANT2"]
    assert fake.calls[-1] == {"shape": (32, 42, 3), "top_k": 3}


def test_predict_accepts_flat_126_layout(client, fake):
    flat = np.asarray(frames()).reshape(32, 126).tolist()
    assert client.post("/api/predict/sequence", json={"sequence": flat}).status_code == 200
    assert fake.calls[-1]["shape"] == (32, 42, 3)


def test_conversation_mode_drops_out_of_vocabulary_signs_and_merges_variants(client):
    data = client.post(
        "/api/predict/sequence", json={"sequence": frames(), "top_k": 3, "vocabulary": "conversation"}
    ).json()
    glosses = [c["gloss"] for c in data["top_k"]]
    assert "ZEBRA" not in glosses, "a non-everyday sign must not win in conversation mode"
    assert data["vocabulary"] == "conversation"
    # WANT1 + WANT2 are one English word: merged into a single candidate that now ranks first
    assert glosses[0] == "WANT1"
    assert sum(g.startswith("WANT") for g in glosses) == 1


def test_predict_rejects_wrong_landmark_count(client):
    bad = np.zeros((32, 40, 3)).tolist()
    assert client.post("/api/predict/sequence", json={"sequence": bad}).status_code in (400, 422)


def test_predict_rejects_unknown_vocabulary(client):
    resp = client.post("/api/predict/sequence", json={"sequence": frames(), "vocabulary": "everything"})
    assert resp.status_code == 422


def test_predict_failure_returns_generic_error(client, monkeypatch, fake):
    def boom(*a, **k):
        raise RuntimeError("secret internal path /srv/models/x.onnx")

    monkeypatch.setattr(fake, "predict_sequence", boom)
    resp = client.post("/api/predict/sequence", json={"sequence": frames()})
    assert resp.status_code == 500
    assert "/srv/models" not in resp.text


# ---------------------------------------------------------------- translation


def test_translation_uses_llm_when_available(client, monkeypatch):
    monkeypatch.setattr(runtime, "groq_service", FakeLLM("Hello, how are you?", available=True))
    data = client.post("/api/nlp/smooth", json={"glosses": ["HELLO", "HOW", "YOU"]}).json()
    assert data["english"] == "Hello, how are you?"
    assert data["status"] == "success"
    assert data["llm_available"] is True


def test_translation_falls_back_to_grammar_rules_without_llm(client):
    data = client.post("/api/nlp/smooth", json={"glosses": ["IX-1P", "FINISH", "EAT"]}).json()
    assert data["status"] == "fallback"
    assert data["engine"] == "Fast Local ASL-Grammar NLP"
    assert "finished" in data["english"].lower()


def test_translation_strips_variant_numbers(client):
    data = client.post("/api/nlp/smooth", json={"glosses": ["WANT1", "WATER"]}).json()
    assert data["glosses"] == ["WANT", "WATER"]


def test_translation_of_blank_glosses_is_empty(client):
    data = client.post("/api/nlp/smooth", json={"glosses": ["  "]}).json()
    assert data["english"] == ""


# ---------------------------------------------------------------- learning & sessions


def test_demonstration_for_unknown_sign_is_404(client):
    assert client.get("/api/demonstration/NOT_A_SIGN").status_code == 404


def test_dictionary_for_unknown_sign_is_404(client):
    assert client.get("/api/dictionary/sign/NOT_A_SIGN").status_code == 404


def test_teach_me_returns_a_known_sign(client):
    data = client.get("/api/teach-me").json()
    assert data["gloss"] in CLASSES


def test_video_route_never_escapes_the_video_folder(client):
    assert client.get("/api/video/..%2F..%2Fetc%2Fpasswd").status_code == 404


def test_continuous_reset_accepts_a_session(client):
    resp = client.post("/api/continuous/reset", json={"session_id": "pytest_session"})
    assert resp.status_code == 200


def test_personalization_rejects_unsafe_user_id(client):
    assert client.get("/api/personalization/profile", params={"user_id": "../etc"}).status_code == 400


def test_diagnostic_prediction_returns_filter_analysis(client):
    resp = client.post(
        "/api/diagnostic/predict",
        json={"sequence": frames(), "mode": "sign_now", "window_number": 1},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "filter_analysis" in data["diagnostics"]
