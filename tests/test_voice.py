"""Gnani voice: used only with a key and a supported language; any failure falls back to the browser voice."""

import requests

from argos import voice


class Resp:
    def __init__(self, status=200, content=b"RIFFwav"):
        self.status_code, self.content = status, content


def _key(monkeypatch, value="fake-gnani-key"):
    monkeypatch.setattr(voice, "_load_dotenv", lambda: None)
    monkeypatch.setenv("GNANI_API_KEY", value)


def test_no_key_means_browser_voice(monkeypatch):
    _key(monkeypatch, "")
    assert not voice.available("hi-IN") and voice.synthesize("namaste", "hi-IN") is None


def test_supported_language_with_key_returns_audio(monkeypatch):
    _key(monkeypatch)
    sent = {}

    def post(url, json, headers, timeout):
        sent.update(url=url, json=json, headers=headers)
        return Resp()

    monkeypatch.setattr(requests, "post", post)
    assert voice.available("ta-IN") and voice.synthesize("vanakkam", "ta-IN") == b"RIFFwav"
    assert sent["url"] == voice.GNANI_TTS_URL and sent["json"]["language"] == "ta-IN"
    assert sent["headers"]["X-API-Key-ID"] == "fake-gnani-key"
    assert sent["json"]["audio_config"]["container"] == "wav"


def test_headerless_audio_is_rejected(monkeypatch):
    _key(monkeypatch)
    monkeypatch.setattr(requests, "post", lambda *a, **k: Resp(content=b"\x00\x01raw-pcm"))
    assert voice.synthesize("hello", "en-IN") is None


def test_unsupported_language_and_errors_fall_back(monkeypatch):
    _key(monkeypatch)
    assert voice.synthesize("bonjour", "fr-FR") is None
    monkeypatch.setattr(requests, "post", lambda *a, **k: Resp(status=429))
    assert voice.synthesize("hello", "en-IN") is None

    def boom(*a, **k):
        raise requests.ConnectionError

    monkeypatch.setattr(requests, "post", boom)
    assert voice.synthesize("hello", "en-IN") is None


def test_long_text_is_capped(monkeypatch):
    _key(monkeypatch)
    assert len(voice._payload("x" * 5000, "en-IN")["text"]) == voice.MAX_CHARS
