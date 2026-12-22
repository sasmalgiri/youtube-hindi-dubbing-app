"""Hosted cloud-only stack (owner decision 2026-12-10).

Paid hosted dubs use exactly one provider per step, chosen here, with no GPU:

    transcription  Groq Whisper large-v3
    translation    OpenAI  (VOICEDUB_HOSTED_MT=openai, default)  or Groq LLM (=groq)
    voice          Sarvam Bulbul (VOICEDUB_HOSTED_TTS=sarvam, default) or Google Chirp 3 HD (=google)

"Cloud-only" means a provider failure fails the job (the customer's time is
returned) instead of quietly switching to another engine or to this PC's GPU.
The local profile is untouched: the desktop app keeps every engine.

Settings (backend/.env):
    VOICEDUB_HOSTED_MT        openai | groq
    VOICEDUB_HOSTED_TTS       sarvam | google
    OPENAI_TRANSLATE_MODEL    default gpt-4.1-mini
    SARVAM_TTS_MODEL          default bulbul:v3 (check the exact id in the Sarvam dashboard before changing)
    SARVAM_SPEAKER            default shubh
    VOICEDUB_MAX_PIPELINES    dubs that run at the same time (default 1)
"""
from __future__ import annotations

import os
from typing import Dict, Optional

MT_CHOICES = ("openai", "groq")
TTS_CHOICES = ("sarvam", "google")


def _env(k: str, default: str) -> str:
    return (os.environ.get(k) or "").strip() or default


def mt() -> str:
    v = _env("VOICEDUB_HOSTED_MT", "openai").lower()
    return v if v in MT_CHOICES else "openai"


def tts() -> str:
    v = _env("VOICEDUB_HOSTED_TTS", "sarvam").lower()
    return v if v in TTS_CHOICES else "sarvam"


def openai_model() -> str:
    return _env("OPENAI_TRANSLATE_MODEL", "gpt-4.1-mini")


def sarvam_model() -> str:
    return _env("SARVAM_TTS_MODEL", "bulbul:v3")


# Hosted "a voice per speaker": distinct Sarvam bulbul:v3 voices per gender,
# most-distinct first. The first of each list is the signed-off main voice.
SARVAM_POOL = {
    "male": ("shubh", "aditya", "rahul", "amit", "varun", "kabir"),
    "female": ("ishita", "priya", "neha", "kavya", "shreya", "simran"),
}


def sarvam_speaker() -> str:
    return _env("SARVAM_SPEAKER", "shubh")


def max_pipelines() -> int:
    try:
        return max(1, int(_env("VOICEDUB_MAX_PIPELINES", "1")))
    except ValueError:
        return 1


def voice_id(lang) -> Optional[str]:
    """The exact hosted voice for a catalog language: what a reviewer signs off."""
    if lang is None:
        return None
    if tts() == "sarvam":
        return f"sarvam:{sarvam_model()}:{sarvam_speaker()}" if lang.sarvam else None
    return lang.chirp_voice()


def request_fields() -> Dict:
    """JobCreateRequest fields for a hosted paid dub."""
    return {
        "asr_model": "groq-whisper",
        "translation_engine": mt(),
        "use_edge_tts": False,
        "use_sarvam_bulbul": tts() == "sarvam",
        "use_google_tts": tts() == "google",
        "multi_speaker": False,
        "mix_original": False,
        "use_whisperx": False,
        "tts_word_match_verify": False,
        "enable_tts_verify_retry": False,   # ~70% false flags on Hindi: would pay to re-voice good lines
        "whisper_gpu_fallback": False,
        "cloud_only": True,
        "hindi_style": "standard",          # neutral, faithful spoken Hindi (the recap style stays on the desktop app)
    }


def required_keys() -> Dict[str, str]:
    """Env key -> what it is for, for the configured stack."""
    keys = {"GROQ_API_KEY": "Groq Whisper transcription"}
    keys["OPENAI_API_KEY" if mt() == "openai" else "GROQ_API_KEY"] = (
        "OpenAI translation" if mt() == "openai" else "Groq transcription and translation")
    if tts() == "sarvam":
        keys["SARVAM_API_KEY"] = "Sarvam Bulbul voices"
    else:
        keys["GOOGLE_TTS_API_KEY"] = "Google Chirp 3 HD voices"
    return keys
