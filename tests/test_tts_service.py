"""Tests for the speech service fallback path (no Kokoro model, no network)."""

import io
from unittest import mock

from signbridge.tts.service import KokoroTTSService


def make_service(tmp_path):
    service = KokoroTTSService(model_dir=tmp_path / "no-model", output_dir=tmp_path / "audio")
    service.kokoro = None  # force the cloud fallback regardless of the local install
    return service


def fake_response(payload=b"ID3fake-mp3"):
    resp = mock.MagicMock()
    resp.__enter__.return_value = io.BytesIO(payload)
    return resp


def test_empty_text_is_rejected(tmp_path):
    result = make_service(tmp_path).speak("   ")
    assert result["success"] is False


def test_fallback_writes_audio_and_caches_it(tmp_path):
    service = make_service(tmp_path)
    with mock.patch("urllib.request.urlopen", return_value=fake_response()) as urlopen:
        first = service.speak("Hello, how are you?")
        second = service.speak("Hello, how are you?")
    assert first["success"] is True
    assert first["audio_url"].startswith("/static/audio/speech_")
    assert (tmp_path / "audio" / first["audio_url"].rsplit("/", 1)[1]).read_bytes() == b"ID3fake-mp3"
    assert second["cached"] is True
    assert urlopen.call_count == 1, "the same sentence must be served from cache"


def test_fallback_network_failure_is_reported(tmp_path):
    service = make_service(tmp_path)
    with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
        result = service.speak("Hello")
    assert result["success"] is False
    assert result["audio_url"] is None


def test_status_reports_unavailable_engine(tmp_path):
    status = make_service(tmp_path).get_status()
    assert status["available"] is False
    assert status["status"] == "Unavailable"
