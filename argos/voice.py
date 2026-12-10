"""Natural Indian-language voice for the read-aloud button, via Gnani's Vachana Timbre text-to-speech.

Used only when GNANI_API_KEY is set (in .env locally, in Secret Manager on Cloud Run). Without a key, for an
unsupported language, or on any error, callers fall back to the browser's own speech engine, so the button
always works. The text sent is the app's own summary (never user input), capped in length.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from argos.llm import _load_dotenv

log = logging.getLogger(__name__)

GNANI_TTS_URL = "https://api.vachana.ai/api/v1/tts/inference"  # fixed endpoint, never user-supplied
MODEL = "timbre-v3.0"
VOICE = "Shivani"  # Timbre voices speak every supported Indian language
LANGUAGES = {"en-IN", "hi-IN", "ta-IN", "te-IN"}  # the app's four explanation languages
MAX_CHARS = 900
TIMEOUT_S = 20
HTTP_OK = 200
SAMPLE_RATE = 24000
WAV_MAGIC = b"RIFF"  # without audio_config the API returns headerless PCM that browsers cannot play
USER_AGENT = "argos-research-desk/0.4"


def gnani_key() -> str:
    """The configured Gnani key, or an empty string."""
    _load_dotenv()
    return os.environ.get("GNANI_API_KEY", "").strip()


def available(lang: str) -> bool:
    """True when a key is configured and the language has a Gnani voice."""
    return lang in LANGUAGES and bool(gnani_key())


def _payload(text: str, lang: str) -> dict[str, Any]:
    """Request body for one synthesis call."""
    return {
        "text": text[:MAX_CHARS],
        "voice": VOICE,
        "model": MODEL,
        "language": lang,
        "audio_config": {"sample_rate": SAMPLE_RATE, "container": "wav"},
    }


def synthesize(text: str, lang: str) -> bytes | None:
    """WAV audio of `text` in an Indian voice, or None when Gnani can't be used (the caller falls back)."""
    key = gnani_key()
    if not key or lang not in LANGUAGES or not text.strip():
        return None
    import requests

    try:
        r = requests.post(
            GNANI_TTS_URL,
            json=_payload(text, lang),
            headers={"X-API-Key-ID": key, "User-Agent": USER_AGENT, "Content-Type": "application/json"},
            timeout=TIMEOUT_S,
        )
    except requests.RequestException as exc:
        log.warning("Gnani TTS unavailable (%s); using the browser voice", type(exc).__name__)
        return None
    if r.status_code != HTTP_OK or not r.content.startswith(WAV_MAGIC):
        log.warning("Gnani TTS returned HTTP %s; using the browser voice", r.status_code)
        return None
    return r.content
