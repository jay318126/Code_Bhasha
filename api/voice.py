"""[DAY5-VOICE] NEW FILE - speech to text (Whisper) and text to speech (gTTS)."""
import io
import os

import requests

from api import pipeline as P
from api.prompts.templates import LOCALES, build_speech_messages

_local_model = None


def _lang(spoken: str) -> str:                                       # [DAY5-VOICE] "ta-IN" -> "ta"
    return LOCALES.get(spoken, "en-IN").split("-")[0]


def speech_to_text(audio: bytes, spoken: str) -> str:                # [DAY5-VOICE]
    global _local_model
    if os.getenv("STT_BACKEND", "groq") == "local":                  # offline: pip install faster-whisper
        from faster_whisper import WhisperModel
        _local_model = _local_model or WhisperModel("small", device="cpu", compute_type="int8")
        segments, _ = _local_model.transcribe(io.BytesIO(audio), language=_lang(spoken))
        return " ".join(s.text.strip() for s in segments)
    r = requests.post(f"{P.GROQ_URL}/audio/transcriptions", timeout=60,
                      headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY', '')}"},
                      files={"file": ("question.wav", audio)},
                      data={"model": os.getenv("STT_MODEL", "whisper-large-v3-turbo"), "language": _lang(spoken)})
    if r.status_code >= 400:
        raise RuntimeError(f"Speech to text failed ({r.status_code}): {r.text[:200]}")
    return r.json()["text"].strip()


def text_to_speech(text: str, spoken: str) -> bytes:                 # [DAY5-VOICE] spoken script -> mp3
    from gtts import gTTS
    script = P.complete(build_speech_messages(text[:4000], spoken))
    out = io.BytesIO()
    gTTS(text=script, lang=_lang(spoken)).write_to_fp(out)           # online service
    return out.getvalue()
