"""
YouTube Hindi Dubbing API
=========================
FastAPI server with SSE progress, YouTube URL input, and translation support.
"""
from __future__ import annotations

import os
# Fix Windows console encoding for Hindi/Devanagari text
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from pathlib import Path as _Path
# Load .env file for GEMINI_API_KEY etc.
_env_file = _Path(__file__).resolve().parent / ".env"
if _env_file.exists():
    for _line in _env_file.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

# Load torch (and its bundled cuDNN 9) BEFORE anything in this process can
# import faster-whisper/CTranslate2. If CTranslate2 runs on the GPU first, the
# next cuDNN-heavy torch op (Demucs) dies with "Could not load symbol
# cudnnGetLibConfig" (exit 127) -- reproduced 2026-10-01; torch-first fixes it.
try:
    import torch  # noqa: F401
except Exception:
    pass

import asyncio
import json
import math
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError, validator
from sse_starlette.sse import EventSourceResponse

from pipeline import Pipeline, PipelineConfig, list_voices, DEFAULT_VOICES
from metrics import get_metrics
from jobstore import JobStore

# ── Crash Reporter (active under any launch path) ───────────────────────────
# Generates a crash report for every backend run. Captures:
#   1. C-level crashes (segfault, SIGABRT) via faulthandler
#   2. Uncaught main-thread exceptions via sys.excepthook
#   3. Uncaught worker-thread exceptions via threading.excepthook
#   4. Per-job pipeline failures via _crash_dump_job() called from _run_job
#   5. Clean / dirty exit marker via atexit
#
# Each backend launch gets its own file: backend/logs/crashes/run_<TS>_pid<PID>.log
# Active even when launched via `python -m uvicorn app:app` — unlike the file
# logger inside __main__ which only attaches under `python app.py`.
import atexit as _atexit
import faulthandler as _faulthandler
import datetime as _crash_dt
import traceback as _crash_tb

_CRASH_DIR = _Path(__file__).resolve().parent / "logs" / "crashes"
try:
    _CRASH_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    pass

_RUN_ID  = _crash_dt.datetime.now().strftime("%Y%m%d_%H%M%S")
_RUN_PID = os.getpid()
_CRASH_LOG = _CRASH_DIR / f"run_{_RUN_ID}_pid{_RUN_PID}.log"
_FAULT_LOG = _CRASH_DIR / f"run_{_RUN_ID}_pid{_RUN_PID}.faulthandler"

# Track whether we exited cleanly so atexit can label the marker
_clean_exit = {"value": False}

def _crash_write(label: str, body: str) -> None:
    """Append a labeled section to this run's crash log. Never raises."""
    try:
        with open(_CRASH_LOG, "a", encoding="utf-8") as f:
            f.write(f"\n========= {label} @ {_crash_dt.datetime.now().isoformat()} =========\n")
            f.write(body)
            if not body.endswith("\n"):
                f.write("\n")
    except Exception:
        pass  # crash reporter must never crash

def _crash_dump_job(job, exc: BaseException) -> None:
    """Called from _run_job's except block. Dumps full job context + traceback."""
    try:
        body  = f"Job ID:        {getattr(job, 'id', '?')}\n"
        body += f"Source URL:    {getattr(job, 'source_url', '?')}\n"
        body += f"Current step:  {getattr(job, 'current_step', '?')}\n"
        body += f"Step progress: {getattr(job, 'step_progress', '?')}\n"
        body += f"Last message:  {getattr(job, 'message', '?')}\n"
        body += f"Target lang:   {getattr(job, 'target_language', '?')}\n"
        body += f"Step times:    {getattr(job, 'step_times', {})}\n"
        req = getattr(job, "original_req", None)
        if req is not None:
            try:
                body += f"\nRequest:\n{req.dict() if hasattr(req,'dict') else req}\n"
            except Exception:
                body += f"\nRequest: <unserializable>\n"
        body += f"\nException type: {type(exc).__name__}\n"
        body += f"Exception args: {exc.args}\n"
        body += "\nTraceback:\n"
        body += "".join(_crash_tb.format_exception(type(exc), exc, exc.__traceback__))
        _crash_write(f"JOB CRASH {getattr(job, 'id', '?')}", body)
    except Exception:
        pass

# ── 1. Faulthandler — C-level crash (segfault, SIGABRT) traceback dumps ──
try:
    _fh_file = open(_FAULT_LOG, "a", encoding="utf-8", buffering=1)
    _faulthandler.enable(file=_fh_file, all_threads=True)
except Exception as _e:
    print(f"[CRASH-REPORTER] faulthandler enable failed: {_e}", flush=True)

# ── 2. Uncaught main-thread exceptions ──
def _main_excepthook(exc_type, exc_value, exc_tb):
    body = "".join(_crash_tb.format_exception(exc_type, exc_value, exc_tb))
    _crash_write("MAIN-THREAD UNCAUGHT", body)
    print(f"[CRASH-REPORTER] Wrote main-thread crash -> {_CRASH_LOG}", flush=True)
    sys.__excepthook__(exc_type, exc_value, exc_tb)

sys.excepthook = _main_excepthook

# ── 3. Uncaught worker-thread exceptions (Python 3.8+) ──
def _thread_excepthook(args):
    body = "".join(_crash_tb.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
    body += f"\nThread: {args.thread.name if args.thread else '<unknown>'}\n"
    _crash_write("WORKER-THREAD UNCAUGHT", body)
    print(f"[CRASH-REPORTER] Wrote thread crash -> {_CRASH_LOG}", flush=True)

try:
    threading.excepthook = _thread_excepthook
except AttributeError:
    pass  # Python <3.8

# ── 4. Process exit marker (clean vs dirty) ──
def _atexit_marker():
    label = "PROCESS EXIT (clean)" if _clean_exit["value"] else "PROCESS EXIT (dirty / no clean shutdown)"
    _crash_write(label, f"PID {_RUN_PID}")

_atexit.register(_atexit_marker)

# ── 5. Initial run marker ──
_crash_write("RUN START",
    f"PID:        {_RUN_PID}\n"
    f"Python:     {sys.version.splitlines()[0]}\n"
    f"Platform:   {sys.platform}\n"
    f"CWD:        {os.getcwd()}\n"
    f"Argv:       {sys.argv}\n"
    f"Fault log:  {_FAULT_LOG}\n"
)

print(f"[CRASH-REPORTER] Active. Run log: {_CRASH_LOG}", flush=True)

# ── Hinglish AI Training Hook ────────────────────────────────────────────────
HINGLISH_TRAINER_URL = os.environ.get("HINGLISH_TRAINER_URL", "http://localhost:8100")


def _send_training_data(source_srt_path: Path, translated_srt_path: Path, source_lang: str = "en"):
    """Send SRT pair to hinglish-ai-model trainer (fire-and-forget)."""
    import features as _feat
    if not _feat.trainer_allowed():      # S03/L04: never in hosted, and off when switched off locally
        return
    def _send():
        try:
            import urllib.request
            import urllib.error
            boundary = "----HinglishTrainerBoundary"
            parts = []
            for field_name, filepath in [("source_srt", source_srt_path), ("translated_srt", translated_srt_path)]:
                content = filepath.read_bytes()
                parts.append(
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{field_name}"; filename="{filepath.name}"\r\n'
                    f"Content-Type: application/octet-stream\r\n\r\n"
                )
                parts.append(content)
                parts.append(b"\r\n")
            # Add source_language field
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="source_language"\r\n\r\n'
                f"{source_lang}\r\n"
                f"--{boundary}--\r\n"
            )
            body = b""
            for p in parts:
                body += p.encode("utf-8") if isinstance(p, str) else p

            req = urllib.request.Request(
                f"{HINGLISH_TRAINER_URL}/api/upload-translated-srt",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            resp = urllib.request.urlopen(req, timeout=10)
            result = json.loads(resp.read())
            print(f"[TRAINING] Sent {result.get('extracted', 0)} pairs to trainer "
                  f"({result.get('total', '?')} total)", flush=True)
        except Exception as e:
            # Silently fail — trainer might not be running
            print(f"[TRAINING] Could not send to trainer: {e}", flush=True)

    threading.Thread(target=_send, daemon=True).start()


# ── Types ────────────────────────────────────────────────────────────────────

JobState = Literal["queued", "running", "done", "error", "waiting_for_srt", "review_transcription", "review_translation"]


@dataclass
class Job:
    id: str
    owner_id: Optional[str] = None      # W1: account that owns this job (None = unassigned legacy/local)
    billing: Optional[Dict[str, Any]] = None   # W4: ledger reservation {account, reserve_key, seconds, split, quote_id, closed}
    state: JobState = "queued"
    current_step: str = ""
    step_progress: float = 0.0
    overall_progress: float = 0.0
    message: str = "Queued"
    error: Optional[str] = None
    result_path: Optional[Path] = None
    source_url: str = ""
    video_title: str = ""
    target_language: str = "hi"
    segments: List[Dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    events: List[Dict] = field(default_factory=list)
    original_req: Optional[Any] = None  # Store original request for resume
    saved_folder: Optional[str] = None  # Path to titled output folder
    saved_video: Optional[str] = None   # Path to saved video file
    files_deleted_at: Optional[float] = None   # hosted retention: when the dub's files were removed
    description: Optional[str] = None   # YouTube description
    qa_score: Optional[float] = None    # Transcription QA score (0-1)
    # Multi-speaker outcome: [{speaker, gender, voice, seconds, part?}] and a
    # sticky warning when it was requested but fell back to one voice.
    speakers: List[Dict] = field(default_factory=list)
    speaker_warning: Optional[str] = None
    # Word/sentence budget — populated from pipeline._tts_budget after a
    # successful run() so the UI can show "X words across Y sentences"
    total_words: int = 0
    total_sentences: int = 0
    avg_words_per_sent: float = 0.0
    max_seg_words: int = 0
    max_sent_words: int = 0
    step_times: Dict[str, float] = field(default_factory=dict)  # step -> elapsed seconds
    _step_start: float = 0.0  # internal: when current step started
    chain_languages: List[str] = field(default_factory=list)  # Remaining languages in chain
    chain_parent_id: Optional[str] = None  # Parent job ID in chain
    cancel_event: threading.Event = field(default_factory=threading.Event)
    pause_event: threading.Event = field(default_factory=threading.Event)
    pipeline_ref: Optional[Any] = None  # Reference to Pipeline for step-by-step state
    worker_thread: Optional[Any] = None  # threading.Thread running this job — used by cancel
    # Honest result status for the hindi_dialogue profile:
    # completed | completed_with_warnings | draft_incomplete | failed | cancelled
    result_status: Optional[str] = None
    status_reasons: List[str] = field(default_factory=list)
    report_path: Optional[str] = None    # report.md of a hindi_dialogue job
    # Where the finished job's SRT now lives (the saved folder): the job's
    # work folder is deleted after saving, so the old path 404s.
    subtitles_path: Optional[str] = None
    # hindi_dialogue review: the "before_voice" packet while the job waits for
    # the user (state review_translation), None otherwise.
    dialogue_review: Optional[Dict] = None
    # Every edit applied to this dialogue job so far (review + re-voices):
    # {"turn_edits", "voice_overrides", "speaker_merges"}. Each re-voice
    # applies all of them again on top of the job's own checkpoint.
    dialogue_edits: Dict[str, Any] = field(default_factory=dict)
    # Output options a re-voice was given explicitly (keep_original_audio,
    # english_subtitles, burn_subtitles, container): they win over the
    # module matrix params, and later re-voices keep them.
    dialogue_output: Dict[str, Any] = field(default_factory=dict)
    # While a re-voice is queued or running: the job as it was before it
    # (result, saved copy, edits, ...). A re-voice that does not finish
    # (failed, cancelled, server restart) puts it back.
    dialogue_revoice_prev: Optional[Dict] = None


class JobCreateRequest(BaseModel):
    url: str
    source_language: str = "en"   # English source by default — pipeline is English→Hindi
    target_language: str = "hi"
    voice: str = "hi-IN-SwaraNeural"
    asr_model: str = "groq-whisper"
    translation_engine: str = "groq"   # Google free translate is IP-blocked (429) here
    tts_rate: str = "+0%"
    mix_original: bool = False
    original_volume: float = 0.10
    use_cosyvoice: bool = False
    use_chatterbox: bool = False
    use_fish_speech: bool = False
    use_indic_parler: bool = False
    use_sarvam_bulbul: bool = False
    use_elevenlabs: bool = False
    use_google_tts: bool = False
    use_coqui_xtts: bool = False
    use_edge_tts: bool = True
    multi_speaker: bool = False
    transcribe_only: bool = False
    audio_priority: bool = True
    audio_untouchable: bool = False  # TTS output is NEVER modified — no trim, no norm, no speed change
    video_slow_to_match: bool = True  # Slow video uniformly to match longer dubbed audio
    post_tts_level: str = "minimal"    # "minimal" | "full" | "none"
    audio_quality_mode: str = "fast"  # "fast" (ffmpeg) | "quality" (librosa)
    enable_sentence_gap: bool = False  # OFF: no artificial gaps, continuous audio
    enable_duration_fit: bool = False  # OFF: assembly split-the-diff handles timing
    audio_bitrate: str = "192k"
    encode_preset: str = "fast"
    # Download mode: "remux" (current default — instant container swap, may fail on
    # exotic codecs) OR "encode" (old behavior — re-encodes via ffmpeg merge,
    # slower but always works regardless of source codec compatibility)
    download_mode: str = "remux"  # "remux" | "encode"
    split_duration: int = 30
    dub_duration: int = 0
    fast_assemble: bool = False
    dub_chain: List[str] = []
    enable_manual_review: bool = False
    cloud_only: bool = False           # hosted paid dubs: one provider per step, no GPU, a provider failure fails the job (cloud_stack.py)
    hindi_style: str = "recap"         # "recap" (desktop recap narration) | "standard" (neutral spoken Hindi; hosted)
    use_whisperx: bool = True          # WhisperX forced alignment for tighter word timestamps (on by default; whisperx installed)
    whisper_gpu_fallback: bool = True  # local Whisper GPU fallback when WhisperX is 'not proper'
    whisper_fallback_model: str = "large-v3"   # fallback model: large-v3 | medium
    # ── Visual transforms (Content-ID / duplicate evasion) — classic mode ──
    visual_transforms: bool = True
    vx_hflip: bool = False              # horizontal mirror (flips on-screen text — opt-in)
    vx_hue: float = 4.0                 # hue shift degrees (imperceptible)
    vx_zoom: float = 1.04               # zoom + crop back (1.0 = off)
    simplify_english: bool = False     # OFF: translation 35% word cap handles it
    enable_tts_verify_retry: bool = False  # OFF: 70% false-positive rate on Hindi turns 5s cleanup into 2h bottleneck
    # Inline TTS truncation guard: catches Edge-TTS WebSocket drops that
    # silently save partial audio. Range 0.0-1.0:
    #   0.00 = OFF, 0.30 = default (catastrophic only), 0.70 = aggressive
    tts_truncation_threshold: float = 0.30
    # Keep noun subjects of every sentence in the source language. Pronoun
    # subjects (he, she, it, they, ...) are still translated normally.
    # Requires spaCy + en_core_web_sm. Off by default.
    keep_subject_english: bool = False
    # Post-TTS exact word-count verification: transcribe each WAV with
    # Whisper and re-run TTS for any segment outside the tolerance.
    # ON by default — exact per-segment word match with retry on mismatch.
    # Model: "auto" picks turbo on GPU, tiny on CPU.
    tts_word_match_verify: bool = True
    tts_word_match_tolerance: float = 0.15
    tts_word_match_model: str = "auto"  # "auto" | "tiny" | "turbo"
    tts_word_match_max_segments: int = 1000  # auto-off above N; 0 = no cap
    # Wav2Lip lip-sync post-process. Requires backend/wav2lip/ + checkpoint + GPU.
    use_wav2lip: bool = False
    # Long-segment trace watchdog: records full lifecycle of every long
    # segment to a JSON report. Cheap, on by default.
    long_segment_trace: bool = True
    long_segment_threshold_words: int = 15
    # No time pressure on TTS: TTS gets every word, post-processing handles slots.
    tts_no_time_pressure: bool = True
    # Tempo Match (per-segment): dubbed speech is fitted into each original
    # time slot; video is never slowed; output length == source length.
    tempo_match: bool = False
    tempo_max_speedup: float = 1.5
    tempo_gap_borrow_ms: int = 500
    # Dynamic worker scaling — adapts to Edge-TTS rate limits between batches.
    tts_dynamic_workers: bool = True
    tts_dynamic_min: int = 10
    tts_dynamic_max: int = 120
    tts_dynamic_start: int = 30
    # Auto TTS rate mode: match source video duration automatically.
    # "auto" (default) = compute tts_rate from word count + source duration.
    # "manual"         = use the Speech Rate slider value as-is.
    tts_rate_mode: str = "auto"
    tts_rate_ceiling: str = "+25%"
    tts_rate_target_wpm: int = 130
    purge_on_new_url: bool = False     # When True: delete prior job's work_dir + caches when a different URL is submitted
    step_by_step: bool = False         # Pause after transcription & translation for review
    use_new_pipeline: bool = False     # Use new modular pipeline (experimental)
    pipeline_mode: str = "classic"     # "classic" | "hybrid" | "new" | "oneflow" | "srtdub" | "hindi_dialogue"
    # ── Hindi dialogue profile (pipeline_mode="hindi_dialogue") ──
    # Speaker diarization always runs in this profile; multi_speaker is implied.
    dialogue_tts_providers: str = "edge"            # priority list; paid providers only if listed
    dialogue_translation_engines: str = "gemini,groq,cerebras"
    dialogue_num_speakers: int = 0                  # 0 = detect automatically
    dialogue_background: str = "auto"               # "auto" | "demucs" | "none"
    dialogue_verify: str = "auto"                   # Hindi re-ASR content check: "auto" | "on" | "off"
    # Module matrix (dubbing/dialogue/modules.py). When a preset or module JSON
    # is given, the resolver decides every stage and the fields above are ignored.
    dialogue_preset: str = ""                       # e.g. "free-online", "free-local"
    dialogue_modules_json: str = ""                 # {"<stage>": [choices], "params": {...}}
    # Applied on top of the module matrix when set away from their defaults.
    dialogue_review: bool = False                   # pause after translation to review lines + voices
    dialogue_voice_overrides_json: str = ""         # {"<speaker_id>": {"provider","voice","pitch"} | {"category"}}
    dialogue_keep_original_audio: bool = False      # original audio as a second, non-default track
    dialogue_english_subtitles: bool = True         # English subtitle track/file next to the Hindi one
    dialogue_burn_subtitles: bool = False           # burn the Hindi subtitles into the picture
    dialogue_container: str = "mp4"                 # "mp4" | "mkv"
    # ── SRT Direct mode options ──
    sd_srt_content: str = ""            # Full SRT content (cues verbatim) — required for srtdub mode
    sd_max_stretch: float = 20.0        # 1.0–20.0× max video slowdown; freeze-pads if still short
    sd_audio_speed: float = 1.25        # Post-TTS atempo multiplier (1.0 = unchanged, 1.25 = 25% faster)
    sd_vx_hflip: bool = True            # Horizontal mirror (Content-ID evasion)
    sd_vx_hue: float = 5.0              # Hue shift in degrees (-30..+30)
    sd_vx_zoom: float = 1.05            # Zoom then crop back (1.0 = off, 1.05 = 5% zoom)
    srt_needs_translation: bool = False  # True = English SRT needs translation before TTS
    srt_speaker_genders: Optional[Dict[str, str]] = None   # story jobs: cast gender per [SPEAKER_xx] label
    transcript_srt_content: str = ""     # Paste/upload English SRT to skip transcription → go straight to translation
    preset_name: str = ""                 # Name of preset used (for display only)
    # ── AV Sync Modules ──
    av_sync_mode: str = "original"       # "original" | "capped" | "audio_first"
    max_audio_speedup: float = 1.30      # cap for "capped" mode
    min_video_speed: float = 0.70        # floor before flagging
    slot_verify: str = "off"             # "off" | "dry_run" | "auto_fix"
    # ── Global Stretch ──
    use_global_stretch: bool = False     # uniform video slowdown
    global_stretch_speedup: float = 1.25 # TTS speedup for global stretch
    # ── Segmenter ──
    segmenter: str = "dp"                # "dp" | "sentence"
    segmenter_buffer_pct: float = 0.20   # Hindi expansion buffer
    max_sentences_per_cue: int = 2       # max sentences per segment
    # TTS chunk size: split translated text into N-word chunks before TTS.
    # 0 = off (use full segments as-is, best prosody).
    # 4/8/12 = chunk size (smaller = no truncation but choppier sound).
    tts_chunk_words: int = 0
    # Gap mode between segments in assembly:
    #   "none"   — 0s, pure back-to-back (shortest output)
    #   "micro"  — 0.2s breathing room (proven default)
    #   "full"   — keep original silence durations (legacy)
    gap_mode: str = "micro"

    @validator("target_language", "source_language")
    def validate_language(cls, v):
        import re
        if not re.match(r"^[a-zA-Z]{2,5}(-[a-zA-Z]{2,5})?$|^auto$", v):
            raise ValueError(f"Invalid language code: {v}")
        return v

    @validator("dialogue_container")
    def validate_dialogue_container(cls, v):
        v = (v or "").strip().lower()
        return v if v in ("mp4", "mkv") else "mp4"

    @validator("dialogue_voice_overrides_json")
    def validate_dialogue_voice_overrides(cls, v):
        if (v or "").strip():
            _parse_voice_overrides_json(v)   # raises ValueError with the reason
        return v or ""


# ── Step weights for overall progress ────────────────────────────────────────

STEP_ORDER = ["download", "extract", "transcribe", "translate", "synthesize", "assemble"]
STEP_WEIGHTS = {
    "download": 0.15,
    "extract": 0.05,
    "transcribe": 0.25,
    "translate": 0.15,
    "synthesize": 0.30,
    "assemble": 0.10,
}
# Hindi Dialogue jobs spend their time differently: voice/music separation
# (inside "extract") runs ~1.2x the video length before anything else, while
# cloud ASR + diarization take seconds. With the classic weights the bar sat
# at 15-20% for most of the job and then raced.
DIALOGUE_STEP_WEIGHTS = {
    "download": 0.05,
    "extract": 0.35,
    "transcribe": 0.10,
    "translate": 0.10,
    "synthesize": 0.30,
    "assemble": 0.10,
}

# ── Storage ──────────────────────────────────────────────────────────────────

JOBS: Dict[str, Job] = {}
MAX_JOBS = 200
# Only run one pipeline at a time to avoid resource contention
import cloud_stack as _cloud_stack
_pipeline_semaphore = threading.Semaphore(_cloud_stack.max_pipelines())   # VOICEDUB_MAX_PIPELINES (default 1)
BASE_DIR = Path(__file__).resolve().parent
# Job history (jobs.db) and the saved/completed link lists. Overridable so
# the test suite never writes its throwaway jobs into the real history.
STATE_DIR = Path(os.environ.get("VOICEDUB_STATE_DIR") or BASE_DIR)
STATE_DIR.mkdir(parents=True, exist_ok=True)
# Use a short temp path on Windows to avoid 260-char path limit (WinError 206)
if os.name == "nt":
    _short_root = Path(os.environ.get("VOICEDUB_WORK", "C:/tmp/vd"))
    try:
        _short_root.mkdir(parents=True, exist_ok=True)
        WORK_ROOT = _short_root
    except (PermissionError, OSError):
        print(f"[WARN] Cannot create {_short_root}, falling back to local work dir", flush=True)
        WORK_ROOT = BASE_DIR / "work"
else:
    WORK_ROOT = BASE_DIR / "work"
OUTPUTS = WORK_ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)

# Final saved dubbed videos go here, organized by title
# Use D: drive folder if available (user's preferred location), else fallback to local
# VOICEDUB_SAVED_DIR: test runs save elsewhere instead of into the real library.
_preferred_save = Path(os.environ.get("VOICEDUB_SAVED_DIR") or "D:/Shirshendu sasmal/youtube dubbed")
SAVED_DIR = _preferred_save if _preferred_save.exists() or os.environ.get("VOICEDUB_SAVED_DIR")     else BASE_DIR / "dubbed_outputs"
SAVED_DIR.mkdir(parents=True, exist_ok=True)

# ── Job persistence: SQLite ─────────────────────────────────────────────────
# Single local SQLite store. Simple, fast, no network dependency. The previous
# Supabase secondary writer was removed because it added no value for a
# single-machine workflow and the supabase package's websockets dependency
# was broken on this Python install.
# The jobs are loaded at the end of this module (_load_jobs): rebuilding a
# stored request runs its validators, which use helpers defined further down.
_store = JobStore(STATE_DIR / "jobs.db")

# ── Accounts (W1) ────────────────────────────────────────────────────────────
import accounts as _accounts_mod


def _auth_mailer():
    """SMTP when configured. Local profile without SMTP: the code is printed in
    the backend log (desktop testing). Hosted without SMTP: email sign-in off."""
    if _accounts_mod.smtp_configured():
        return _accounts_mod.send_code_email
    import features as _f
    if _f.profile() == "local":
        return lambda to, code: print(f"[AUTH] local sign-in code for {to}: {code}", flush=True)
    return None


_accounts = _accounts_mod.AccountStore(STATE_DIR / "accounts.db", mailer=_auth_mailer())


def _settle_loaded_jobs(jobs: Dict[str, "Job"], store) -> None:
    """Fix up jobs loaded from the store."""
    for j in jobs.values():
        # The store cannot serialise threading.Event: loaded jobs need a fresh one.
        if not isinstance(j.pause_event, threading.Event):
            j.pause_event = threading.Event()
        if j.dialogue_revoice_prev is not None:
            # A re-voice was queued or running when the server stopped: the job
            # goes back to what it was (outputs and checkpoint too).
            _recover_revoice_files(j)
            with _dialogue_lock:
                _restore_revoice(j, "interrupted", "the server restarted during the re-voice")
                j.dialogue_revoice_prev = None
            store.save(j)
            continue
        if j.dialogue_review is not None:
            # Paused for the dialogue review when the server stopped: its worker
            # is gone (the store already marked it error). The checkpoint is kept,
            # and GET .../dialogue/review still serves the packet (work/review.json).
            j.dialogue_review = None
            j.error = j.error or "Server restarted while the job waited for review"
            j.message = ("Server restarted while the job waited for review — "
                         "re-voice it to continue from its checkpoint")
            store.save(j)

# ── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(title="YouTube Hindi Dubbing API")

import features as _features   # module on/off matrix (docs/release/TRACKER.md X01, A06)

# CORS (S03): VOICEDUB_CORS_ORIGINS="https://a.example,https://b.example".
# Local keeps "*" (desktop app + Colab tunnel); hosted never falls back to a
# wildcard, even when the variable is set but empty.
_cors_env = [o.strip() for o in (os.environ.get("VOICEDUB_CORS_ORIGINS") or "").split(",") if o.strip() and o.strip() != "*"]
_cors_origins = _cors_env if (_cors_env or _features.profile() == "hosted") else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve output files for video playback
OUTPUTS.mkdir(parents=True, exist_ok=True)
app.mount("/static/jobs", StaticFiles(directory=str(OUTPUTS)), name="job-files")


import ratelimit as _ratelimit
_limiter = _ratelimit.Limiter()


@app.middleware("http")
async def _rate_limit_gate(request: Request, call_next):
    """Hosted only: per-client request limits (ratelimit.RULES). Webhooks are
    exempt; the payment provider retries and is verified by signature."""
    path = request.url.path
    if _features.profile() == "hosted" and not path.startswith("/api/webhooks/"):
        wait = _limiter.check(_ratelimit.client_of(request), path, request.method)
        if wait:
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=429, headers={"Retry-After": str(wait)},
                                content={"detail": f"Too many requests. Try again in {wait} s."})
    return await call_next(request)


@app.middleware("http")
async def _module_route_gate(request: Request, call_next):
    """A switched-off module's routes answer 403 locally (with the switch
    name) and 404 in hosted, before any handler runs."""
    refusal = _features.route_refusal(request.method, request.url.path)
    if refusal:
        from fastapi.responses import JSONResponse
        status, detail = refusal
        return JSONResponse(status_code=status, content={"detail": detail})
    return await call_next(request)


def _features_admin(request: Request) -> None:
    """Local: the desktop owner may switch modules. Hosted: only with the
    admin token (no token configured = nobody can switch)."""
    if _features.profile() == "local":
        return
    want = (os.environ.get("VOICEDUB_ADMIN_TOKEN") or "").strip()
    got = (request.headers.get("x-admin-token") or "").strip()
    import hmac
    if not want or not hmac.compare_digest(want, got):
        raise HTTPException(status_code=403, detail="Admin token required")
    allowed = [e.strip().lower() for e in (os.environ.get("VOICEDUB_ADMIN_EMAILS") or "").split(",") if e.strip()]
    if allowed:
        sess = _session_of(request)
        if sess is None or sess.user.email.lower() not in allowed:
            raise HTTPException(status_code=403, detail="Sign in with the owner account to open the dashboard")


@app.get("/api/features")
def get_features():
    """The module matrix with each switch's effective state for this profile."""
    return _features.describe()


class FeatureSwitch(BaseModel):
    on: bool


@app.patch("/api/features/{module_id}")
def patch_feature(module_id: str, body: FeatureSwitch, request: Request):
    _features_admin(request)
    try:
        state = _features.set_state(module_id, body.on)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown module {module_id}")
    except PermissionError as e:
        raise HTTPException(status_code=409, detail=str(e))
    print(f"[FEATURES] {_features.profile()}: {module_id} -> {'on' if state else 'off'}", flush=True)
    return {"id": module_id, "on": state}


@app.post("/api/features/reset")
def reset_features(request: Request):
    _features_admin(request)
    _features.reset()
    return _features.describe()


def _session_of(request: Request):
    """The signed-in session for this request, or None."""
    return _accounts.session(request.cookies.get(_accounts_mod.SESSION_COOKIE))


def _owner_of(request: Request) -> Optional[str]:
    sess = _session_of(request)
    return sess.user.id if sess else None


_JOB_PATH = re.compile(r"^/(?:api/jobs|static/jobs)/([A-Za-z0-9_-]+)(?:/|$)")
_JOB_CREATE_PATHS = {"upload", "story", "with-srt"}


def _job_visible(job, user_id: Optional[str]) -> bool:
    """Hosted: owner only. Local: unassigned jobs belong to this PC's owner;
    an assigned job is hidden from a different signed-in account."""
    owner = getattr(job, "owner_id", None)
    if _features.profile() == "hosted":
        return user_id is not None and owner == user_id
    return owner is None or user_id is None or owner == user_id


_UNBILLED_CREATE_PATHS = frozenset({"/api/jobs/upload", "/api/jobs/with-srt"})
MAX_REVOICES = int(os.environ.get("VOICEDUB_MAX_REVOICES", "5"))


@app.middleware("http")
async def _ownership_gate(request: Request, call_next):
    """W1 / T04: every per-job route and file is checked here, before any
    handler runs. A job you cannot see answers 404 (never 403), so job ids
    cannot be probed."""
    from fastapi.responses import JSONResponse
    path = request.url.path
    hosted = _features.profile() == "hosted"
    if hosted and (path == "/api/jobs" or path.startswith("/api/jobs/") or path.startswith("/static/jobs/")):
        if _owner_of(request) is None:
            return JSONResponse(status_code=401, content={"detail": "Sign in first"})
    if hosted and path in _UNBILLED_CREATE_PATHS:
        # legacy create routes start a dub with no quote or payment: hosted uses drafts -> quotes -> submit
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    m = _JOB_PATH.match(path)
    if m and m.group(1) not in _JOB_CREATE_PATHS:
        job = JOBS.get(m.group(1))
        if hosted and job is None:
            return JSONResponse(status_code=404, content={"detail": "Job not found"})
        if job is not None and not _job_visible(job, _owner_of(request)):
            return JSONResponse(status_code=404, content={"detail": "Job not found"})
    return await call_next(request)


def _set_session_cookie(response, token: str) -> None:
    response.set_cookie(_accounts_mod.SESSION_COOKIE, token, max_age=_accounts_mod.SESSION_TTL, httponly=True,
                        samesite="lax", secure=_features.profile() == "hosted", path="/")


def _auth_error(e: "_accounts_mod.AuthError"):
    raise HTTPException(status_code=e.status, detail=str(e))


class EmailStart(BaseModel):
    email: str
    consent: bool = False


class EmailVerify(BaseModel):
    email: str
    code: str


class GoogleCredential(BaseModel):
    credential: str
    consent: bool = False


# DPDP Act 2023 s.6: consent must be a clear affirmative act on an itemised notice.
# Bump when the privacy notice changes in substance; the version agreed to is recorded.
PRIVACY_NOTICE_VERSION = "2026-12-23"


def _require_consent(consent: bool) -> None:
    if _features.profile() == "hosted" and not consent:
        raise HTTPException(status_code=400, detail="Please read the privacy notice and tick the box to agree before signing in.")


@app.get("/api/auth/config")
def auth_config():
    """What the sign-in page can offer on this server."""
    return {
        "profile": _features.profile(),
        "required": _features.profile() == "hosted",
        "google_client_id": (os.environ.get("GOOGLE_OAUTH_CLIENT_ID") or "").strip() or None,
        "email": _accounts._mailer is not None,
        "email_is_local_log": _accounts._mailer is not None and not _accounts_mod.smtp_configured(),
    }


@app.post("/api/auth/email/start")
def auth_email_start(body: EmailStart):
    _require_consent(body.consent)
    try:
        _accounts.start_email(body.email)
    except _accounts_mod.AuthError as e:
        _auth_error(e)
    return {"sent": True}


@app.post("/api/auth/email/verify")
def auth_email_verify(body: EmailVerify, request: Request):
    from fastapi.responses import JSONResponse
    try:
        token = _accounts.verify_email(body.email, body.code, request.headers.get("user-agent", ""))
    except _accounts_mod.AuthError as e:
        _auth_error(e)
    sess = _accounts.session(token)
    if _features.profile() == "hosted":      # the code was only sent after the box was ticked
        _accounts.record_consent(sess.user.id, PRIVACY_NOTICE_VERSION, "email")
    resp = JSONResponse({"user": {"id": sess.user.id, "email": sess.user.email, "name": sess.user.name}})
    _set_session_cookie(resp, token)
    return resp


class ReviewerLogin(BaseModel):
    email: str
    password: str
    consent: bool = False


@app.get("/api/auth/reviewer")
def auth_reviewer_enabled():
    return {"enabled": bool(_accounts_mod.reviewer_email())}


@app.post("/api/auth/reviewer")
def auth_reviewer(body: ReviewerLogin, request: Request):
    from fastapi.responses import JSONResponse
    _require_consent(body.consent)
    try:
        token = _accounts.verify_reviewer(body.email, body.password, request.headers.get("user-agent", ""))
    except _accounts_mod.AuthError as e:
        _auth_error(e)
    sess = _accounts.session(token)
    if _features.profile() == "hosted":
        _accounts.record_consent(sess.user.id, PRIVACY_NOTICE_VERSION, "reviewer")
    resp = JSONResponse({"user": {"id": sess.user.id, "email": sess.user.email, "name": sess.user.name}})
    _set_session_cookie(resp, token)
    return resp


@app.post("/api/auth/google")
def auth_google(body: GoogleCredential, request: Request):
    from fastapi.responses import JSONResponse
    _require_consent(body.consent)
    try:
        token = _accounts.verify_google(body.credential, (os.environ.get("GOOGLE_OAUTH_CLIENT_ID") or "").strip(),
                                        request.headers.get("user-agent", ""))
    except _accounts_mod.AuthError as e:
        _auth_error(e)
    sess = _accounts.session(token)
    if _features.profile() == "hosted":
        _accounts.record_consent(sess.user.id, PRIVACY_NOTICE_VERSION, "google")
    resp = JSONResponse({"user": {"id": sess.user.id, "email": sess.user.email, "name": sess.user.name}})
    _set_session_cookie(resp, token)
    return resp


@app.get("/api/auth/me")
def auth_me(request: Request):
    sess = _session_of(request)
    if sess is None:
        return {"user": None}
    _ensure_trial(sess.user.id)
    return {"user": {"id": sess.user.id, "email": sess.user.email, "name": sess.user.name},
            "session": {"id": sess.id, "method": sess.method}}


@app.post("/api/auth/logout")
def auth_logout(request: Request):
    from fastapi.responses import JSONResponse
    _accounts.revoke_token(request.cookies.get(_accounts_mod.SESSION_COOKIE))
    resp = JSONResponse({"signed_out": True})
    resp.delete_cookie(_accounts_mod.SESSION_COOKIE, path="/")
    return resp


@app.get("/api/auth/sessions")
def auth_sessions(request: Request):
    sess = _session_of(request)
    if sess is None:
        raise HTTPException(status_code=401, detail="Sign in first")
    return {"current": sess.id, "sessions": _accounts.sessions(sess.user.id)}


@app.post("/api/auth/sessions/revoke-all")
def auth_revoke_all(request: Request):
    """Sign out everywhere (P09 session revocation), this device included."""
    from fastapi.responses import JSONResponse
    sess = _session_of(request)
    if sess is None:
        raise HTTPException(status_code=401, detail="Sign in first")
    n = _accounts.revoke(sess.user.id)
    resp = JSONResponse({"revoked": n})
    resp.delete_cookie(_accounts_mod.SESSION_COOKIE, path="/")
    return resp


@app.delete("/api/auth/sessions/{session_id}")
def auth_revoke_one(session_id: str, request: Request):
    sess = _session_of(request)
    if sess is None:
        raise HTTPException(status_code=401, detail="Sign in first")
    if _accounts.revoke(sess.user.id, session_id) != 1:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"revoked": 1}


# ── Prepaid-time checkout (W5: M03, M05, M07) ───────────────────────────────
from billing import payments as _payments


def _payments_store() -> "_payments.PaymentStore":
    st = getattr(_payments_store, "_store", None)
    if st is None:
        st = _payments.PaymentStore(STATE_DIR / "payments.db", _ledger,
                                    on_paid=lambda o: _send_billing_doc(o, "invoice"),
                                    on_refunded=lambda o: _send_billing_doc(o, "credit"))
        _payments_store._store = st
    return st


def _send_billing_doc(order_row: Dict[str, Any], kind: str) -> None:
    """Email the GST Tax Invoice (on payment) or Credit Note (on refund) as a PDF, in the background.
    The buyer's email is verified (sign-in by code or Google). Never blocks or undoes the payment."""
    if not _accounts_mod.smtp_configured():
        return
    def run():
        try:
            import tempfile
            from email.message import EmailMessage
            import email.utils, smtplib
            from billing import gst
            from ops.records import html_to_pdf
            user = _accounts.get_user(order_row["owner_id"])
            if user is None:
                return
            o = _payments.PaymentStore._public(order_row)
            if kind == "invoice":
                html_doc = _payments.receipt_html(o, user.email)
                number, title = o["receipt_no"], ("Tax Invoice" if o["country"] == "IN" else "Receipt")
                body = (f"Thank you for your purchase. Your {title.lower()} {number} is attached.\n\n"
                        f"{o['display']['time']} of dubbing time has been added to your account.\n"
                        f"You can also view it any time on your Account page.\n")
            else:
                html_doc = gst.credit_note_html(o, user.email)
                number, title = o["credit_note_no"], "Credit Note"
                body = (f"Your refund has been processed. Credit note {number} (against invoice {o['receipt_no']}) is attached.\n"
                        f"The money goes back to your original payment method, usually within 5 to 7 working days.\n")
            safe = (number or "doc").replace("/", "-")
            with tempfile.TemporaryDirectory() as tmp:
                pdf = Path(tmp) / f"{safe}.pdf"
                ok = html_to_pdf(html_doc, pdf, Path(tmp))
                msg = EmailMessage()
                msg["Subject"] = f"VideoDub {title} {number}"
                msg["From"] = os.environ["SMTP_FROM"]
                msg["To"] = user.email
                msg["Date"] = email.utils.formatdate(localtime=True)
                dom = email.utils.parseaddr(msg["From"])[1].rpartition("@")[2] or None
                msg["Message-ID"] = email.utils.make_msgid(domain=dom)
                msg.set_content(body + "\nVideoDub\n")
                if ok:
                    msg.add_attachment(pdf.read_bytes(), maintype="application", subtype="pdf", filename=f"{safe}.pdf")
                else:
                    msg.add_attachment(html_doc.encode("utf-8"), maintype="text", subtype="html", filename=f"{safe}.html")
                port = int(os.environ.get("SMTP_PORT") or 587)
                with smtplib.SMTP(os.environ["SMTP_HOST"], port, timeout=30) as s:
                    if port != 25:
                        s.starttls()
                    if os.environ.get("SMTP_USER"):
                        s.login(os.environ["SMTP_USER"], os.environ.get("SMTP_PASS", ""))
                    s.send_message(msg)
            print(f"[billing] emailed {title} {number} to account {user.id}", flush=True)
        except Exception as e:
            print(f"[billing] could not email {kind} for {order_row.get('id')}: {e}", flush=True)
    threading.Thread(target=run, daemon=True, name=f"mail-{kind}").start()


def _pay_error(e: "_payments.PaymentError"):
    raise HTTPException(status_code=e.status, detail=str(e))


def _signed_in(request: Request):
    sess = _session_of(request)
    if sess is None:
        raise HTTPException(status_code=401, detail="Sign in first")
    return sess


@app.get("/api/languages")
def get_languages():
    """Target languages: what each one uses and whether it can be bought here."""
    import languages as _languages
    return {"flagship": _languages.FLAGSHIP, "languages": _languages.describe(_features.profile() == "hosted")}


def _buyer_pricing(request: Request) -> Dict[str, Any]:
    """Currency (None = not on sale there) and tax rule for this buyer's billing country."""
    from billing import catalog as _cat, tax as _tax
    cc = _buyer_country(request)
    return {"currency": _cat.sale_currency(cc), "tax_rule": _tax.rule(cc)}


def _buyer_country(request: Request, override: Optional[str] = None) -> str:
    """Explicit ?country= (catalog preview), else the account's billing country, else IN."""
    if override and re.fullmatch(r"[A-Za-z]{2}", override):
        return override.upper()
    sess = _session_of(request)
    if sess is not None:
        cc = _accounts.billing_country(sess.user.id)
        if cc:
            return cc
    return "IN"


@app.get("/api/places")
def get_places():
    """Public: launch places (VOICEDUB_MAX_ACCOUNTS). Counts only, never who."""
    cap = _accounts_mod.max_accounts()
    taken = _accounts.account_count()
    return {"free_minutes": free_trial_seconds() // 60 if _features.profile() == "hosted" else 0,
            "max": cap, "taken": min(taken, cap) if cap else taken,
            "left": max(0, cap - taken) if cap else None}


@app.get("/api/catalog")
def get_catalog(request: Request, country: Optional[str] = None):
    """Packs priced for the buyer's country (currency + tax rule). Seconds are
    the same everywhere; a country whose currency is not enabled is shown as
    not on sale yet instead of being guessed into another currency."""
    from billing import catalog, tax
    cc = _buyer_country(request, country)
    cur = catalog.sale_currency(cc)
    rule = tax.rule(cc)
    packs = []
    for p in catalog.PACKS.values():
        if not catalog.on_sale(p.id):
            continue
        item = {"id": p.id, "credit_type": p.credit_type, "seconds": p.seconds}
        if cur:
            price = catalog.pack_price(p.id, cur)
            item.update(price_minor=price, display={
                "price": catalog.fmt_money(price, cur), "time": catalog.fmt_seconds(p.seconds),
                "tax": catalog.fmt_money(tax.tax_minor(price, rule), cur), "tax_label": rule["label"]})
        packs.append(item)
    return {"price_version": catalog.price_version(cur) if cur else None, "currency": cur, "country": cc,
            "on_sale": cur is not None, "tax": {"label": rule["label"], "note": rule["note"]},
            "currencies": catalog.enabled_currencies(),
            "checkout": {"configured": _payments.configured(), "test_mode": _payments.test_mode(),
                         "simulated": _payments.simulated(), "script_url": _payments.checkout_script_url()},
            "packs": packs}


class CountryBody(BaseModel):
    country: str


@app.get("/api/account/billing-country")
def get_billing_country(request: Request):
    sess = _signed_in(request)
    return {"country": _accounts.billing_country(sess.user.id)}


@app.put("/api/account/billing-country")
def put_billing_country(body: CountryBody, request: Request):
    sess = _signed_in(request)
    try:
        cc = _accounts.set_billing_country(sess.user.id, body.country)
    except _accounts_mod.AuthError as e:
        raise HTTPException(status_code=400, detail=str(e))
    from billing import catalog
    return {"country": cc, "currency": catalog.sale_currency(cc), "on_sale": catalog.sale_currency(cc) is not None}


class CheckoutRequest(BaseModel):
    pack_id: str
    state_code: Optional[str] = None     # India: place of supply for the GST invoice
    gstin: Optional[str] = None          # optional: business buyers claiming input tax credit
    buyer_name: Optional[str] = None     # required with a GSTIN (legal name)


@app.post("/api/checkout")
def start_checkout(body: CheckoutRequest, request: Request):
    sess = _signed_in(request)
    import languages as _languages
    if _features.profile() == "hosted" and not any(_languages.sellable(c) for c in _languages.LANGUAGES):
        # pilot (preview languages only): nothing is for sale until a language is signed off
        raise HTTPException(status_code=403, detail="Prepaid time is not on sale yet: no language has passed review.")
    try:
        out = _payments_store().create(sess.user.id, body.pack_id, _buyer_country(request),
                                       state_code=body.state_code, buyer_gstin=body.gstin, buyer_name=body.buyer_name)
    except _payments.PaymentError as e:
        _pay_error(e)
    out["prefill"] = {"email": sess.user.email, "name": sess.user.name or ""}
    return out


class VerifyRequest(BaseModel):
    razorpay_order_id: str
    razorpay_payment_id: str
    razorpay_signature: str


@app.post("/api/checkout/verify")
def verify_checkout(body: VerifyRequest, request: Request):
    sess = _signed_in(request)
    try:
        return _payments_store().verify(sess.user.id, body.razorpay_order_id, body.razorpay_payment_id,
                                        body.razorpay_signature)
    except _payments.PaymentError as e:
        _pay_error(e)


@app.post("/api/webhooks/razorpay")
async def razorpay_webhook(request: Request):
    raw = await request.body()
    try:
        outcome = _payments_store().webhook(raw, request.headers.get("x-razorpay-signature", ""),
                                            request.headers.get("x-razorpay-event-id", ""))
    except _payments.PaymentError as e:
        _pay_error(e)
    print(f"[PAYMENTS] webhook: {outcome}", flush=True)
    return {"ok": True, "outcome": outcome}


@app.get("/api/account/orders")
def account_orders(request: Request):
    return _payments_store().orders(_signed_in(request).user.id)


@app.get("/api/account/my-data")
def account_my_data(request: Request):
    """DPDP Act s.11: a summary of the personal data we hold about the signed-in person, as a download."""
    from fastapi.responses import JSONResponse
    sess = _signed_in(request)
    uid = sess.user.id
    led = _ledger()
    try:
        ledger_rows = [{"kind": e.kind, "credit_type": e.credit_type, "seconds": e.seconds, "note": e.note,
                        "at": getattr(e, "created_at", None)} for e in led.entries(uid)]
    finally:
        led.close()
    jobs = [{"id": j.id, "state": j.state, "title": j.video_title, "language": j.target_language,
             "created_at": j.created_at, "files_deleted_at": getattr(j, "files_deleted_at", None)}
            for j in JOBS.values() if getattr(j, "owner_id", None) == uid]
    data = {
        "exported_at": int(time.time()),
        "account": {"id": uid, "email": sess.user.email, "name": sess.user.name, "created_at": sess.user.created_at,
                    "billing_country": _accounts.billing_country(uid)},
        "consents": _accounts.consents(uid),
        "sessions": _accounts.sessions(uid),
        "orders": _payments_store().orders(uid),
        "prepaid_time_ledger": ledger_rows,
        "jobs": jobs,
        "processors": ["Groq (speech-to-text)", "OpenAI (translation)", "Sarvam AI (voice)", "Razorpay (payments)",
                       "Bluehost (email)", "Cloudflare (network)"],
    }
    return JSONResponse(data, headers={"Content-Disposition": 'attachment; filename="videodub-my-data.json"'})


@app.get("/api/account/receipts/{order_id}")
def account_receipt(order_id: str, request: Request):
    from fastapi.responses import HTMLResponse
    sess = _signed_in(request)
    try:
        o = _payments_store().order(order_id, sess.user.id)
    except _payments.PaymentError as e:
        _pay_error(e)
    if not o["receipt_no"]:
        raise HTTPException(status_code=404, detail="No receipt for this order")
    return HTMLResponse(_payments.receipt_html(o, sess.user.email))


@app.get("/api/account/credit-notes/{order_id}")
def account_credit_note(order_id: str, request: Request):
    from fastapi.responses import HTMLResponse
    from billing import gst
    sess = _signed_in(request)
    try:
        o = _payments_store().order(order_id, sess.user.id)
    except _payments.PaymentError as e:
        _pay_error(e)
    if not o.get("credit_note_no"):
        raise HTTPException(status_code=404, detail="No credit note for this order")
    return HTMLResponse(gst.credit_note_html(o, sess.user.email))


@app.get("/api/gst/states")
def gst_states():
    from billing import gst
    return {"states": [{"code": k, "name": v} for k, v in sorted(gst.STATES.items(), key=lambda kv: kv[1])],
            "seller_state": gst.seller_state()}


@app.get("/api/account/balance")
def account_balance(request: Request):
    """Prepaid time per credit type (W4). Seconds are integers; money is not mixed in."""
    sess = _session_of(request)
    if sess is None:
        raise HTTPException(status_code=401, detail="Sign in first")
    from billing.ledger import Ledger
    led = Ledger(STATE_DIR / "ledger.db")
    try:
        b = led.balances(sess.user.id)
    finally:
        led.close()
    return {t: {"spendable_seconds": v.spendable, "reserved_seconds": v.reserved, "consumed_seconds": v.consumed,
                "debt_seconds": v.debt} for t, v in b.items()}


# ── Narration style (P04) ──────────────────────────────────────────────────
class NarrationDraftBody(BaseModel):
    srt: str                                  # English SRT of the source (transcript or supplied)
    engine: str = "groq"
    scene_gap_s: float = 2.5
    max_scene_s: float = 40.0


class NarrationPassage(BaseModel):
    id: str
    start: float
    end: float
    hi: str
    cue_ids: List[str] = []
    selected: bool = True


class NarrationApproveBody(BaseModel):
    passages: List[NarrationPassage]


def _narration_client(engine: str):
    from dubbing.dialogue.translation import OpenAICompatClient
    if engine not in OpenAICompatClient.ENDPOINTS:
        raise HTTPException(status_code=400, detail=f"Unknown engine {engine}")
    c = OpenAICompatClient(engine)
    if not c.available:
        raise HTTPException(status_code=503, detail=f"{engine} is not configured on this server")
    return c


@app.post("/api/narration/draft")
def narration_draft(body: NarrationDraftBody):
    """Scenes from the English SRT and a Hindi narration passage for each (editable preview)."""
    from dubbing import narration as N
    if len(body.srt) > 400_000:
        raise HTTPException(status_code=413, detail="The SRT is too large")
    cues = N.parse_srt_text(body.srt)
    if not cues:
        raise HTTPException(status_code=400, detail="The SRT has no readable cues")
    scenes = N.scenes_from_cues(cues, gap_s=max(0.5, min(10.0, body.scene_gap_s)),
                                max_s=max(10.0, min(120.0, body.max_scene_s)))
    client = _narration_client(body.engine)
    try:
        passages = N.draft(scenes, client)
    except N.NarrationError as e:
        raise HTTPException(status_code=502, detail=f"Narration draft failed: {e}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Narration draft failed ({type(e).__name__}: {str(e)[:160]})")
    return {"cues": cues, "scenes": passages, "engine": body.engine}


@app.post("/api/narration/approve")
def narration_approve(body: NarrationApproveBody):
    """The reviewer's passages (chosen scenes only) as the exact Hindi SRT to voice."""
    from dubbing import narration as N
    try:
        return N.approve([p.model_dump() if hasattr(p, "model_dump") else p.dict() for p in body.passages])
    except N.NarrationError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ── Account deletion (L04, P09) ─────────────────────────────────────────────
KEPT_ON_DELETION = [
    "Payment orders, receipts and the prepaid-time ledger (financial records the law requires us to keep)",
    "Your rights confirmations for uploads (what you declared, with the date)",
    "An entry in the deletion log with counts only (no email, no content)",
]


def _deletion_plan(uid: str) -> Dict[str, Any]:
    mine = [j for j in list(JOBS.values()) if getattr(j, "owner_id", None) == uid]
    active = [j.id for j in mine if j.state in ("running", "review_transcription", "review_translation")
              or (j.state == "queued" and not getattr(j, "billing", None))]
    led = _ledger()
    try:
        bal = {t: v.spendable for t, v in led.balances(uid).items()}
    finally:
        led.close()
    return {"jobs": len(mine), "active_jobs": active,
            "queued_funded": [j.id for j in mine if j.state == "queued" and getattr(j, "billing", None)],
            **_submissions().owner_counts(uid),
            "unused_seconds": bal, "kept": KEPT_ON_DELETION}


def _erase_job_files(job) -> None:
    for attr in ("saved_video", "subtitles_path"):
        f = getattr(job, attr, None)
        if f:
            try:
                Path(f).unlink(missing_ok=True)
            except OSError:
                pass
    folder = getattr(job, "saved_folder", None)
    try:
        if folder and Path(folder).resolve() != SAVED_DIR.resolve() and Path(folder).is_dir() and not any(Path(folder).iterdir()):
            Path(folder).rmdir()
    except OSError:
        pass
    shutil.rmtree(OUTPUTS / job.id, ignore_errors=True)


# ── Hosted retention: everything is deleted 24 hours after it is made ────────
def retention_hours() -> float:
    """VOICEDUB_RETENTION_HOURS (hosted): finished dubs and uploads are deleted this long after (default 24)."""
    try:
        return max(1.0, float(os.environ.get("VOICEDUB_RETENTION_HOURS", "24") or 24))
    except ValueError:
        return 24.0


def min_free_gb() -> float:
    try:
        return float(os.environ.get("VOICEDUB_MIN_FREE_GB", "100") or 0)
    except ValueError:
        return 100.0


def _job_finished_at(job) -> float:
    """When the job's files were last written (its finish time); created_at if none exist."""
    t = 0.0
    for f in (getattr(job, "saved_video", None), getattr(job, "subtitles_path", None)):
        try:
            if f:
                t = max(t, Path(f).stat().st_mtime)
        except OSError:
            pass
    d = OUTPUTS / job.id
    try:
        if d.exists():
            t = max(t, d.stat().st_mtime)
    except OSError:
        pass
    return t or float(job.created_at or 0)


def run_retention(now: Optional[float] = None) -> Dict[str, int]:
    """Delete finished/failed jobs' files and uploads older than the retention window.
    Running, queued and in-review jobs are never touched. Job records stay (history, receipts)."""
    if _features.profile() != "hosted":
        return {"jobs": 0, "uploads": 0}
    now = now or time.time()
    cutoff = now - retention_hours() * 3600
    jobs = 0
    for job in list(JOBS.values()):
        if job.state not in ("done", "error") or getattr(job, "files_deleted_at", None):
            continue
        if not getattr(job, "owner_id", None):     # only customers' hosted jobs; never this PC's own (desktop) dubs
            continue
        if _job_finished_at(job) > cutoff:
            continue
        _erase_job_files(job)
        job.files_deleted_at = now
        job.saved_video = None
        job.subtitles_path = None
        job.result_path = None
        _store.save(job)
        jobs += 1
    uploads = 0
    try:
        active = {f"{j.source_url} {getattr(j, 'original_req', '')}" for j in JOBS.values() if j.state not in ("done", "error")}
        uploads = _submissions().purge_older_than(cutoff, in_use=active)
    except Exception as e:
        print(f"[retention] upload purge failed: {e}", flush=True)
    if jobs or uploads:
        print(f"[retention] removed files of {jobs} job(s) and {uploads} upload(s) older than {retention_hours():g} h", flush=True)
    return {"jobs": jobs, "uploads": uploads}


def _retention_loop(stop: threading.Event) -> None:
    while not stop.wait(30):              # first pass soon after startup, then hourly
        try:
            run_retention()
        except Exception as e:
            print(f"[retention] pass failed: {e}", flush=True)
        if stop.wait(3600):
            return


@app.on_event("startup")
def _start_retention():
    if _features.profile() == "hosted":
        threading.Thread(target=_retention_loop, args=(threading.Event(),), daemon=True, name="retention").start()


def _disk_guard() -> None:
    """Hosted: refuse new uploads when the disk is low, so no dub breaks halfway."""
    if _features.profile() != "hosted" or not min_free_gb():
        return
    try:
        free_gb = shutil.disk_usage(str(OUTPUTS)).free / 2**30
    except OSError:
        return
    if free_gb < min_free_gb():
        raise HTTPException(status_code=503, detail="Uploads are paused for a short while (server storage is full). Please try again later.")


@app.get("/api/account/deletion")
def account_deletion_preview(request: Request):
    """What deleting the account removes and keeps, shown before the user confirms."""
    sess = _session_of(request)
    if sess is None:
        raise HTTPException(status_code=401, detail="Sign in first")
    return _deletion_plan(sess.user.id)


class AccountDeleteBody(BaseModel):
    confirm_email: str


@app.post("/api/account/delete")
def account_delete(body: AccountDeleteBody, request: Request):
    from fastapi.responses import JSONResponse
    sess = _session_of(request)
    if sess is None:
        raise HTTPException(status_code=401, detail="Sign in first")
    user = sess.user
    try:
        typed = _accounts_mod.normalise_email(body.confirm_email or "")
    except _accounts_mod.AuthError:
        typed = ""
    if typed != user.email:
        raise HTTPException(status_code=400, detail="Type your account email exactly to confirm")
    plan = _deletion_plan(user.id)
    if plan["active_jobs"]:
        raise HTTPException(status_code=409, detail=f"{len(plan['active_jobs'])} dub(s) are still running. "
                                                    "Cancel them or wait until they finish, then delete the account.")
    for jid in plan["queued_funded"]:           # not started: cancel and give the time back first
        j = JOBS.get(jid)
        if j and _queue().cancel(jid):
            j.state, j.error = "error", "Cancelled: account deleted"
            _store.save(j)
            _submission.close_billing(j, _ledger, _store.save)
    removed, bucket_failed = 0, []
    for j in [j for j in list(JOBS.values()) if getattr(j, "owner_id", None) == user.id]:
        if j.state in ("running", "queued"):
            continue
        _erase_job_files(j)
        if (getattr(j, "billing", None) or {}).get("stored"):
            import storage as _storage
            try:
                _storage.delete_prefix(_storage.job_prefix(user.id, j.id))
            except Exception as e:
                print(f"[DELETE] bucket cleanup failed for {j.id}: {e}", flush=True)
                bucket_failed.append(j.id)            # logged below so the operator can finish it
        JOBS.pop(j.id, None)
        _store.delete(j.id)
        removed += 1
    purged = _submissions().purge_owner(user.id)
    _accounts.erase_user(user.id)
    rec = {"user_id": user.id, "at": int(time.time()), "jobs": removed, **purged,
           "unused_seconds": plan["unused_seconds"], "bucket_cleanup_pending": bucket_failed}
    try:
        with open(STATE_DIR / "deletions.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    except OSError as e:
        print(f"[DELETE] could not write deletion log: {e}", flush=True)
    resp = JSONResponse({"deleted": True, "jobs_removed": removed, **purged, "kept": KEPT_ON_DELETION})
    resp.delete_cookie(_accounts_mod.SESSION_COOKIE, path="/")
    return resp


# ── Creator submission + funded jobs (W2, W4, W6 core) ──────────────────────
import submission as _submission


def _submissions() -> "_submission.SubmissionStore":
    st = getattr(_submissions, "_store", None)
    if st is None:
        st = _submission.SubmissionStore(STATE_DIR / "submission.db", STATE_DIR / "drafts")   # never under OUTPUTS (served by /static/jobs)
        _submissions._store = st
    return st


def _ledger():
    from billing.ledger import Ledger
    return Ledger(STATE_DIR / "ledger.db")


def free_trial_seconds() -> int:
    """VOICEDUB_FREE_SECONDS: free Standard time each new hosted account gets once (default 300 = 5 min; 0 = off)."""
    try:
        return max(0, int(os.environ.get("VOICEDUB_FREE_SECONDS", "300") or 0))
    except ValueError:
        return 0


def _ensure_trial(user_id: str) -> None:
    """Grant the one-time free sample. Idempotent on trial:<user id>, so a
    reload, a second device or a race can never grant it twice."""
    secs = free_trial_seconds()
    if not secs or _features.profile() != "hosted":
        return
    key = f"trial:{user_id}"
    try:
        led = _ledger()
        try:
            if led.get(key) is None:
                led.grant(_account_key(user_id), "standard", secs, key, note="free sample")
        finally:
            led.close()
    except Exception as e:                 # never block sign-in over the sample
        print(f"[trial] grant failed for {user_id}: {e}", flush=True)


def _account_key(owner: Optional[str]) -> str:
    return owner or "local"


def _require_owner(request: Request) -> Optional[str]:
    """Hosted: a signed-in account is required. Local: optional (None = this PC)."""
    owner = _owner_of(request)
    if owner is None and _features.profile() == "hosted":
        raise HTTPException(status_code=401, detail="Sign in first")
    return owner


def _submit_error(e: "_submission.SubmitError"):
    raise HTTPException(status_code=e.status, detail=str(e))


def _reconcile_billing(jobs) -> None:
    """After a restart: a funded job that is no longer running settles (if its
    result exists) or releases its reservation. Idempotent."""
    for job in list(jobs.values()):
        b = getattr(job, "billing", None)
        if b and not b.get("closed") and getattr(job, "state", "") not in ("running", "queued"):
            try:
                out = _submission.close_billing(job, _ledger, _store.save)
                print(f"[BILLING] reconciled {job.id}: {out}", flush=True)
            except Exception as e:
                print(f"[BILLING] reconcile failed for {job.id}: {e}", flush=True)


@app.post("/api/drafts")
async def create_draft(request: Request, file: UploadFile = File(...)):
    """Upload the original media: streamed with a size limit, checksummed and
    probed before any quote (P01, Q01). Nothing is charged here."""
    owner = _require_owner(request)
    try:
        return await _submissions().save_upload(file, owner)
    except _submission.SubmitError as e:
        _submit_error(e)


class UploadStart(BaseModel):
    filename: str
    size: int


@app.post("/api/uploads")
def start_upload(body: UploadStart, request: Request):
    """Resumable upload for large files: send CHUNK_BYTES pieces with PUT, then complete.
    Each request stays under the tunnel's request-size cap; a failed piece is just sent again."""
    owner = _require_owner(request)
    _disk_guard()
    try:
        return _submissions().start_upload(owner, body.filename, body.size)
    except _submission.SubmitError as e:
        _submit_error(e)


@app.get("/api/uploads/{upload_id}")
def upload_status(upload_id: str, request: Request):
    try:
        return _submissions().upload_status(upload_id, _require_owner(request))
    except _submission.SubmitError as e:
        _submit_error(e)


@app.put("/api/uploads/{upload_id}/chunks/{index}")
async def put_upload_chunk(upload_id: str, index: int, request: Request):
    owner = _require_owner(request)
    try:
        return await _submissions().put_chunk(upload_id, owner, index, request.stream())
    except _submission.SubmitError as e:
        _submit_error(e)


@app.post("/api/uploads/{upload_id}/complete")
def complete_upload(upload_id: str, request: Request):
    """Assemble, checksum and probe: the result is an ordinary draft (same as POST /api/drafts)."""
    owner = _require_owner(request)
    try:
        return _submissions().finish_upload(upload_id, owner)
    except _submission.SubmitError as e:
        _submit_error(e)


@app.get("/api/drafts/{draft_id}")
def get_draft(draft_id: str, request: Request):
    try:
        d = _submissions().draft(draft_id, _require_owner(request))
    except _submission.SubmitError as e:
        _submit_error(e)
    d.pop("path", None)
    return d


@app.get("/api/rights")
def get_rights():
    return {"version": _submission.RIGHTS_VERSION, "text": _submission.RIGHTS_TEXT}


class QuoteRequest(BaseModel):
    draft_id: str
    languages: List[str] = ["hi"]
    minutes: int = 0                     # 0 = full video, N = first N minutes
    style: str = "dialogue"
    quality: str = "standard"


@app.post("/api/quotes")
def create_quote(body: QuoteRequest, request: Request):
    owner = _require_owner(request)
    if body.minutes < 0 or body.minutes > 24 * 60:
        raise HTTPException(status_code=422, detail="minutes must be 0 (full video) or a positive number")
    if body.style == "multi_speaker" and not _features.is_on("option.multi_speaker"):
        raise HTTPException(status_code=422, detail="A voice per speaker is not available yet")
    led = _ledger()
    try:
        available = led.spendable(_account_key(owner))
    finally:
        led.close()
    import languages as _languages
    for lang in body.languages:
        why = _languages.refusal(lang, _features.profile() == "hosted")
        if why:
            raise HTTPException(status_code=422, detail=why)
    try:
        from billing import catalog as _cat
        q = _submissions().make_quote(draft_id=body.draft_id, owner_id=owner, languages=body.languages,
                                      minutes=body.minutes, style=body.style, quality=body.quality,
                                      batch=False, available=available,
                                      **_buyer_pricing(request))
    except _submission.SubmitError as e:
        _submit_error(e)
    c = _queue().counts()
    q["queue"] = {"ahead": int(c.get("queued", 0)) + int(c.get("running", 0)), "workers": _queue().max_global}
    return q


class SubmitRequest(BaseModel):
    quote_id: str
    idempotency_key: str
    rights_accepted: bool = False
    rights_version: str = ""


@app.post("/api/drafts/{draft_id}/submit")
def submit_draft(draft_id: str, body: SubmitRequest, request: Request):
    """Start a funded job. Same key twice = the same job (duplicate click);
    a quote is single-use (two tabs); the reservation and the job are
    created in one request and released again if anything fails."""
    from billing import catalog
    from billing.ledger import InsufficientBalance
    owner = _require_owner(request)
    st = _submissions()
    try:
        existing = st.claim(owner, body.idempotency_key, body.quote_id)
    except _submission.SubmitError as e:
        _submit_error(e)
    if existing:
        return {"id": existing, "duplicate": True}
    acct = _account_key(owner)
    reserved_ids, built = [], []
    job_id = uuid.uuid4().hex[:12]
    try:
        q = st.quote(body.quote_id, owner)
        if q["draft_id"] != draft_id:
            raise _submission.SubmitError("This quote is for another upload", 409)
        if q.get("used_job_id"):
            raise _submission.SubmitError("This quote was already used; get a new quote", 409)
        if int(time.time()) >= q["expires_at"]:
            raise _submission.SubmitError("The quote expired; get a new quote", 409)
        if q["price_version"] != _quote_mod._version(q.get("currency") or None):
            raise _submission.SubmitError("Prices changed; get a new quote", 409)
        st.record_rights(owner, draft_id, body.rights_accepted, body.rights_version)
        if q["cash_minor"] > 0:
            raise _submission.SubmitError(
                f"Your balance does not cover this job ({catalog.fmt_money(q['cash_minor'], q.get('currency') or 'INR')} due). "
                f"Buy prepaid time first; checkout opens with the Razorpay step.", 402)
        d = st.draft(draft_id, owner)
        hosted = _features.profile() == "hosted"
        import languages as _languages
        lines = q.get("lines") or [{"language": l, "standard_seconds": q["standard_seconds"],
                                    "premium_seconds": q["premium_seconds"]} for l in q["languages"][:1]]
        for ln in lines:
            why = _languages.refusal(ln["language"], hosted)
            if why:
                raise _submission.SubmitError(why, 422)
        # One job per target language, each with its own reservation (a quote
        # for N languages used to charge for N and dub only the first).
        for i, ln in enumerate(lines):
            jid = job_id if i == 0 else uuid.uuid4().hex[:12]
            req = _funded_request(d["path"], ln["language"], int(q.get("minutes") or 0), hosted,
                                  multi_speaker=q.get("style") == "multi_speaker")
            msg = _features.job_refusal(req, "upload")
            if msg:
                raise _submission.SubmitError(msg, 400)
            seconds = int(ln["standard_seconds"]) + int(ln["premium_seconds"])
            led = _ledger()
            try:
                split = led.reserve(acct, jid, seconds)
            except InsufficientBalance:
                raise _submission.SubmitError("Your balance changed since the quote; get a new quote", 409)
            finally:
                led.close()
            reserved_ids.append(jid)
            built.append((jid, req, seconds, split))
        if not st.use_quote(body.quote_id, job_id):
            raise _submission.SubmitError("This quote was already used; get a new quote", 409)
        for jid, req, seconds, split in built:
            job_dir = OUTPUTS / jid / "work"
            job_dir.mkdir(parents=True, exist_ok=True)
            src = job_dir / ("source" + Path(d["path"]).suffix)
            shutil.copy2(d["path"], src)              # the draft stays immutable
            req.url = str(src)
            job = Job(id=jid, source_url=f"upload:{d['filename']}", target_language=req.target_language)
            job.original_req = req
            job.owner_id = owner
            job.billing = {"account": acct, "reserve_key": jid, "seconds": seconds, "split": split,
                           "quote_id": body.quote_id, "price_version": q["price_version"], "draft_id": draft_id,
                           "language": req.target_language, "siblings": [b[0] for b in built]}
            job.state = "queued"
            job.message = "Waiting for a free worker"
            _write_manifest(job, d, q, req, body.rights_version)
            JOBS[jid] = job
            _store.save(job)
        st.complete_claim(owner, body.idempotency_key, job_id)
    except _submission.SubmitError as e:
        st.drop_claim(owner, body.idempotency_key)
        _release_all(acct, reserved_ids)
        _submit_error(e)
    except BaseException:
        st.drop_claim(owner, body.idempotency_key)
        _release_all(acct, reserved_ids)
        raise
    q_ = _queue()
    for jid, *_ in built:
        q_.enqueue(jid, acct)
    first = built[0]
    return {"id": job_id, "ids": [b[0] for b in built], "duplicate": False, "reserved": first[3],
            "queue_position": q_.position(job_id)}


def _funded_request(path: str, language: str, minutes: int, hosted: bool,
                    multi_speaker: bool = False) -> "JobCreateRequest":
    """The pipeline request for a paid dub. Hosted: the cloud-only stack from
    cloud_stack.py (one provider per step, no GPU, no Edge). Local: as before."""
    if hosted:
        fields = dict(_cloud_stack.request_fields(), multi_speaker=bool(multi_speaker))
        return JobCreateRequest(url=path, source_language="en", target_language=language, dub_duration=minutes,
                                visual_transforms=False, **fields)
    return JobCreateRequest(url=path, source_language="en", target_language=language, dub_duration=minutes,
                            use_edge_tts=_features.is_on("tts.edge"),
                            use_google_tts=(not _features.is_on("tts.edge")) and _features.is_on("tts.google"),
                            multi_speaker=bool(multi_speaker), visual_transforms=True)


def _release_all(acct: str, job_ids) -> None:
    for jid in job_ids:
        led = _ledger()
        try:
            led.release(acct, jid, note="submission failed before start")
        finally:
            led.close()


def _job_runner():
    """The pipeline entry point for submitted jobs (tests replace it)."""
    return _run_job


# ── Durable queue for funded jobs (W3: R01, S03, Q00) ───────────────────────
import workqueue as _workqueue

MANIFEST_VERSION = 1


def _manifest_path(job_id: str) -> Path:
    return STATE_DIR / "manifests" / f"{job_id}.json"


def _write_manifest(job, draft: dict, quote: dict, req, rights_version: str) -> None:
    """Q00: one versioned record of what this job was asked to make. Kept in
    STATE_DIR (work folders are wiped after a run)."""
    import subprocess as _sp
    try:
        commit = _sp.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(BASE_DIR), capture_output=True,
                         text=True, timeout=5).stdout.strip() or None
    except Exception:
        commit = None
    m = {
        "manifest_version": MANIFEST_VERSION, "job_id": job.id, "created_at": int(time.time()),
        "source": {"draft_id": draft["id"], "filename": draft["filename"], "sha256": draft.get("sha256"),
                   "size": draft.get("size"), "duration": draft.get("duration"),
                   "tracks": {k: (draft.get("probe") or {}).get(k) for k in ("video", "audio")}},
        "interval": {"start": 0, "minutes": int(quote.get("minutes") or 0)},
        "source_language": "en", "targets": list(quote.get("languages") or []),
        "style": quote.get("style"), "quality": quote.get("quality"),
        "voices": {"edge": bool(req.use_edge_tts), "google": bool(req.use_google_tts),
                   "sarvam": bool(getattr(req, "use_sarvam_bulbul", False))},
        "engines": {"asr": req.asr_model, "mt": req.translation_engine, "cloud_only": bool(getattr(req, "cloud_only", False)),
                    **({"openai_model": _cloud_stack.openai_model()} if req.translation_engine == "openai" else {}),
                    **({"sarvam_model": _cloud_stack.sarvam_model(), "sarvam_speaker": _cloud_stack.sarvam_speaker()}
                       if getattr(req, "use_sarvam_bulbul", False) else {})},
        "quote": {"id": quote["id"], "price_version": quote["price_version"],
                  "standard_seconds": quote["standard_seconds"], "premium_seconds": quote["premium_seconds"],
                  "cash_minor": quote["cash_minor"]},
        "consent": {"rights_version": rights_version},
        "code_version": commit, "profile": _features.profile(),
    }
    path = _manifest_path(job.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _run_funded(job_id: str) -> None:
    """Queue worker: run one funded job, then close its billing exactly once."""
    job = JOBS.get(job_id)
    if job is None or (job.billing or {}).get("closed"):
        return
    req = job.original_req
    src = Path(req.url)
    if not src.exists():                          # a retry after the work folder was wiped
        d = _submissions().draft(job.billing["draft_id"], job.owner_id)
        src.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(d["path"], src)
    job.state = "running"
    job.error = None
    job.message = "Starting"
    _store.save(job)
    _submission.run_billed(job, _ledger, lambda: _job_runner()(job, req), _store.save)


def _give_up_funded(job_id: str, why: str) -> None:
    job = JOBS.get(job_id)
    if job is None:
        return
    job.state = "error"
    job.error = f"The job could not finish ({why}); your time was returned."
    _store.save(job)
    _submission.close_billing(job, _ledger, _store.save)


def _queue() -> "_workqueue.WorkQueue":
    q = getattr(_queue, "_q", None)
    if q is None:
        q = _workqueue.WorkQueue(STATE_DIR / "queue.db", _run_funded, on_give_up=_give_up_funded,
                                 max_global=int(os.environ.get("VOICEDUB_MAX_FUNDED_JOBS") or _cloud_stack.max_pipelines()),
                                 max_per_account=int(os.environ.get("VOICEDUB_MAX_JOBS_PER_ACCOUNT", "1") or 1))
        _queue._q = q
        q.start()
    return q


def _recover_queue(jobs) -> None:
    """After a restart: interrupted funded jobs go back in the queue (or give up
    after the retry ceiling); queued ones stay queued."""
    q = _queue()
    q.recover()
    for job_id in q.queued_ids():
        j = jobs.get(job_id)
        if j is not None:
            j.state = "queued"
            j.error = None
            j.message = "Waiting for a free worker (resumed after a restart)"
            _store.save(j)


# ── Premium batches (W8: S04, M06) ──────────────────────────────────────────
class BatchQuoteRequest(BaseModel):
    draft_ids: List[str]
    minutes: int = 0
    languages: List[str] = ["hi"]


class BatchSubmitRequest(BaseModel):
    idempotency_key: str
    rights_accepted: bool = False
    rights_version: str = ""


MAX_BATCH_ITEMS = 50


from billing import quote as _quote_mod


def _quote_batch_children(owner, draft_ids, minutes, languages, pairs=None):
    """Itemized child quotes funded only by Premium time; each child sees the
    Premium left after the children before it. Raises SubmitError naming the item."""
    led = _ledger()
    try:
        available = led.spendable(_account_key(owner))
    finally:
        led.close()
    prem_left = int(available.get("premium", 0))
    children = []
    # one child per (upload, language): each child is one job and one reservation,
    # so N languages are N dubs, and a failed language returns exactly its own time
    if pairs is None:
        pairs = [(n, did, lang) for n, did in enumerate(draft_ids, 1) for lang in languages]
    for n, did, lang in pairs:
        d = _submissions().draft(did, owner)
        try:
            q = _submissions().make_quote(draft_id=did, owner_id=owner, languages=[lang], minutes=minutes,
                                          style="dialogue", quality="standard", batch=True,
                                          available={"premium": prem_left, "standard": 0})
        except _submission.SubmitError as e:
            raise _submission.SubmitError(f"Item {n} ({lang}): {e}", e.status)
        prem_left -= int(q["premium_seconds"])
        children.append({"n": n, "draft_id": did, "filename": d["filename"], "language": lang,
                         "quote_id": q["id"], "premium_seconds": int(q["premium_seconds"]),
                         "job_id": None, "attempts": []})
    return children


def _start_batch_child(owner, acct, child, batch_id, rights_version) -> str:
    """Reserve Premium for one child and queue its job. Raises SubmitError; on
    error nothing stays reserved for this child."""
    from billing import catalog
    from billing.ledger import InsufficientBalance, PREMIUM
    st = _submissions()
    q = st.quote(child["quote_id"], owner)
    if q.get("used_job_id"):
        raise _submission.SubmitError(f"Item {child['n']}: quote already used", 409)
    if int(time.time()) >= q["expires_at"] or q["price_version"] != _quote_mod._version(q.get("currency") or None):
        raise _submission.SubmitError("The batch price expired; price the batch again", 409)
    if len(q["languages"]) != 1:      # older multi-language child quotes: never dub fewer than were paid for
        raise _submission.SubmitError("This batch was priced before a fix; price the batch again", 409)
    d = st.draft(child["draft_id"], owner)
    hosted = _features.profile() == "hosted"
    req = _funded_request(d["path"], q["languages"][0], int(q.get("minutes") or 0), hosted,
                          multi_speaker=q.get("style") == "multi_speaker")
    msg = _features.job_refusal(req, "upload")
    if msg:
        raise _submission.SubmitError(msg, 400)
    job_id = uuid.uuid4().hex[:12]
    led = _ledger()
    try:
        split = led.reserve(acct, job_id, int(q["premium_seconds"]), order=(PREMIUM,), note=f"batch {batch_id}")
    except InsufficientBalance:
        raise _submission.SubmitError("Not enough Premium time for the whole batch; price it again", 409)
    finally:
        led.close()
    try:
        if not st.use_quote(child["quote_id"], job_id):
            raise _submission.SubmitError(f"Item {child['n']}: quote already used", 409)
        job_dir = OUTPUTS / job_id / "work"
        job_dir.mkdir(parents=True, exist_ok=True)
        src = job_dir / ("source" + Path(d["path"]).suffix)
        shutil.copy2(d["path"], src)
        req.url = str(src)
        job = Job(id=job_id, source_url=f"upload:{d['filename']}", target_language=req.target_language)
        job.original_req = req
        job.owner_id = owner
        job.billing = {"account": acct, "reserve_key": job_id, "seconds": int(q["premium_seconds"]), "split": split,
                       "quote_id": child["quote_id"], "price_version": q["price_version"],
                       "draft_id": child["draft_id"], "batch_id": batch_id}
        job.state = "queued"
        job.message = "Waiting for a free worker"
        _write_manifest(job, d, q, req, rights_version)
        JOBS[job_id] = job
        _store.save(job)
    except BaseException:
        led = _ledger()
        try:
            led.release(acct, job_id, note="batch child failed before start")
        finally:
            led.close()
        raise
    return job_id


def _batch_view(b: dict) -> dict:
    out = dict(b)
    kids = []
    for c in b.get("children", []):
        c = dict(c)
        j = JOBS.get(c["job_id"]) if c.get("job_id") else None
        c["state"] = getattr(j, "state", None) if j else ("not started" if not c.get("job_id") else "unknown")
        c["closed"] = (getattr(j, "billing", None) or {}).get("closed") if j else None
        c["error"] = getattr(j, "error", None) if j else None
        kids.append(c)
    out["children"] = kids
    out["summary"] = {s: sum(1 for c in kids if c["state"] == s) for s in ("queued", "running", "done", "error")}
    return out


@app.post("/api/batches")
def create_batch(body: BatchQuoteRequest, request: Request):
    from billing import catalog
    owner = _require_owner(request)
    ids = [d for d in body.draft_ids if d]
    if not ids:
        raise HTTPException(status_code=422, detail="Add at least one upload to the batch")
    if len(ids) > MAX_BATCH_ITEMS or len(set(ids)) != len(ids):
        raise HTTPException(status_code=422, detail=f"A batch holds up to {MAX_BATCH_ITEMS} different uploads")
    import languages as _languages
    if not body.languages or len(set(body.languages)) != len(body.languages):
        raise HTTPException(status_code=422, detail="Choose each target language once")
    for lang in body.languages:
        why = _languages.refusal(lang, _features.profile() == "hosted")
        if why:
            raise HTTPException(status_code=422, detail=why)
    try:
        children = _quote_batch_children(owner, ids, body.minutes, body.languages)
    except _submission.SubmitError as e:
        _submit_error(e)
    total = sum(c["premium_seconds"] for c in children)
    b = {"status": "quoted", "minutes": body.minutes, "languages": body.languages, "children": children,
         "premium_seconds": total, "display": {"premium": catalog.fmt_seconds(total)}}
    bid = _submissions().create_batch(owner, b)
    b["id"] = bid
    return b


@app.get("/api/batches")
def list_batches(request: Request):
    owner = _require_owner(request)
    return [_batch_view(b) for b in _submissions().batches(owner)]


@app.get("/api/batches/{batch_id}")
def get_batch(batch_id: str, request: Request):
    try:
        return _batch_view(_submissions().batch(batch_id, _require_owner(request)))
    except _submission.SubmitError as e:
        _submit_error(e)


def _start_children(owner, batch_id, b, children, rights_version):
    """All-or-nothing: every listed child is reserved and queued, or none is."""
    acct = _account_key(owner)
    started = []
    try:
        for c in children:
            jid = _start_batch_child(owner, acct, c, batch_id, rights_version)
            started.append((c, jid))
    except BaseException:
        led = _ledger()
        try:
            for _c, jid in started:
                led.release(acct, jid, note="batch start rolled back")
                JOBS.pop(jid, None)
        finally:
            led.close()
        raise
    for c, jid in started:
        if c.get("job_id"):
            c["attempts"].append(c["job_id"])
        c["job_id"] = jid
    _submissions().save_batch(batch_id, b)
    for _c, jid in started:
        _queue().enqueue(jid, acct)


@app.post("/api/batches/{batch_id}/submit")
def submit_batch(batch_id: str, body: BatchSubmitRequest, request: Request):
    owner = _require_owner(request)
    st = _submissions()
    try:
        existing = st.claim(owner, body.idempotency_key, batch_id)
    except _submission.SubmitError as e:
        _submit_error(e)
    if existing:
        return {"id": existing, "duplicate": True}
    try:
        b = st.batch(batch_id, owner)
        if b["status"] != "quoted":
            raise _submission.SubmitError("This batch was already started", 409)
        for c in b["children"]:
            st.record_rights(owner, c["draft_id"], body.rights_accepted, body.rights_version)
        _start_children(owner, batch_id, b, b["children"], body.rights_version)
        b["status"] = "submitted"
        st.save_batch(batch_id, b)
        st.complete_claim(owner, body.idempotency_key, batch_id)
    except _submission.SubmitError as e:
        st.drop_claim(owner, body.idempotency_key)
        _submit_error(e)
    except BaseException:
        st.drop_claim(owner, body.idempotency_key)
        raise
    return {"id": batch_id, "duplicate": False}


@app.post("/api/batches/{batch_id}/retry-failed")
def retry_batch_failures(batch_id: str, body: BatchSubmitRequest, request: Request):
    """Run again only the children that failed and had their time returned."""
    owner = _require_owner(request)
    st = _submissions()
    try:
        existing = st.claim(owner, body.idempotency_key, batch_id)
    except _submission.SubmitError as e:
        _submit_error(e)
    if existing:
        return {"id": existing, "duplicate": True}
    try:
        b = st.batch(batch_id, owner)
        if b["status"] != "submitted":
            raise _submission.SubmitError("Start the batch first", 409)
        failed = []
        for c in b["children"]:
            j = JOBS.get(c.get("job_id") or "")
            if j is not None and j.state == "error" and (j.billing or {}).get("closed") == "released":
                failed.append(c)
        if not failed:
            raise _submission.SubmitError("No failed items to retry", 409)
        fresh = _quote_batch_children(owner, None, b["minutes"], None,
                                      pairs=[(c["n"], c["draft_id"], c.get("language") or b["languages"][0])
                                             for c in failed])
        for c, f in zip(failed, fresh):
            c["quote_id"], c["premium_seconds"] = f["quote_id"], f["premium_seconds"]
        for c in failed:
            st.record_rights(owner, c["draft_id"], body.rights_accepted, body.rights_version)
        _start_children(owner, batch_id, b, failed, body.rights_version)
        st.complete_claim(owner, body.idempotency_key, batch_id)
    except _submission.SubmitError as e:
        st.drop_claim(owner, body.idempotency_key)
        _submit_error(e)
    except BaseException:
        st.drop_claim(owner, body.idempotency_key)
        raise
    return {"id": batch_id, "retried": len(failed)}


@app.get("/api/jobs/{job_id}/queue")
def job_queue(job_id: str):
    r = _queue().row(job_id)
    if r is None:
        raise HTTPException(status_code=404, detail="Not a queued job")
    return {"state": r["state"], "attempts": r["attempts"], "position": _queue().position(job_id),
            "note": r["note"]}


@app.get("/api/jobs/{job_id}/manifest")
def job_manifest(job_id: str):
    p = _manifest_path(job_id)
    if not p.exists():
        raise HTTPException(status_code=404, detail="No manifest")
    return json.loads(p.read_text(encoding="utf-8"))


def _refuse_switched_off(req, input_mode, cleanup: Optional[Path] = None) -> None:
    """HTTP 400 naming the switch when a job selects a module that is off."""
    msg = _features.job_refusal(req, input_mode)
    if msg:
        if cleanup is not None:
            shutil.rmtree(cleanup, ignore_errors=True)
        raise HTTPException(status_code=400, detail=msg)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _english_source(lang: Optional[str]) -> str:
    """The English->Hindi lock, enforced here as well as in the UI: an
    'auto' (or empty) source language means English. Auto-detection is not
    offered -- a misdetected source would translate the wrong way."""
    return "en" if (lang or "auto") == "auto" else lang


def _calc_overall(step: str, step_progress: float,
                  weights: Optional[Dict[str, float]] = None) -> float:
    """Calculate overall progress from current step and its progress."""
    weights = weights or STEP_WEIGHTS
    overall = 0.0
    for s in STEP_ORDER:
        if s == step:
            overall += weights.get(s, 0) * step_progress
            break
        overall += weights.get(s, 0)
    return min(overall, 1.0)


def _sanitize_filename(name: str) -> str:
    """Convert a video title to a safe folder/file name."""
    # Remove null bytes and control characters
    name = re.sub(r'[\x00-\x1f\x7f]', '', name)
    # Remove or replace characters unsafe on Windows/Linux/Mac
    name = re.sub(r'[<>:"/\\|?*#%&{}$!\'`@^+= ,;]', ' ', name)
    # Remove leading/trailing dots and spaces (Windows issue)
    name = name.strip('. ')
    # Collapse multiple spaces
    name = re.sub(r'\s+', ' ', name).strip()
    # Remove emoji and non-BMP characters that cause filesystem issues
    name = re.sub(r'[^\x20-\x7E\u0900-\u097F\u0980-\u09FF\u0A00-\u0A7F\u0A80-\u0AFF\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF\u0D00-\u0D7F\u0D80-\u0DFF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]', '', name)
    # Truncate to avoid filesystem limits (keep at word boundary)
    if len(name) > 100:
        name = name[:100].rsplit(' ', 1)[0]
    # Avoid reserved Windows names
    reserved = {'CON', 'PRN', 'AUX', 'NUL', 'COM1', 'COM2', 'COM3', 'COM4',
                'COM5', 'COM6', 'COM7', 'COM8', 'COM9', 'LPT1', 'LPT2', 'LPT3'}
    if name.upper().split('.')[0] in reserved:
        name = f"_{name}"
    return name or "Untitled"



def _save_to_titled_folder(job: Job):
    """Move dubbed video + SRT to a titled folder in dubbed_outputs/, then delete work dir."""
    if not job.result_path or not job.result_path.exists():
        return

    title = _sanitize_filename(job.video_title or "Untitled")
    lang = job.target_language or "hi"

    # Create folder: dubbed_outputs/<Title> [LANG Dubbed] (job_id)
    folder_name = f"{title} [{lang.upper()} Dubbed] ({job.id})"
    folder = SAVED_DIR / folder_name
    folder.mkdir(parents=True, exist_ok=True)

    # Move video with title as filename
    video_name = f"{title} - {lang.upper()} Dubbed.mp4"
    saved_video = folder / video_name
    shutil.move(str(job.result_path), str(saved_video))

    # Move SRT if available
    srt_src = job.result_path.parent / f"subtitles_{lang}.srt"
    if srt_src.exists():
        srt_name = f"{title} - {lang.upper()} Dubbed.srt"
        shutil.move(str(srt_src), str(folder / srt_name))
        job.subtitles_path = str(folder / srt_name)   # served by /srt after cleanup

    # Move manual review queue if present (must happen before job_dir cleanup)
    mrq_src = OUTPUTS / job.id / "manual_review_queue.json"
    if mrq_src.exists():
        shutil.move(str(mrq_src), str(folder / "manual_review_queue.json"))

    # Update job to point to new location
    job.result_path = saved_video
    job.saved_folder = str(folder)
    job.saved_video = str(saved_video)

    # Delete the entire work/outputs/<job_id> directory to free space
    job_work_dir = OUTPUTS / job.id
    if job_work_dir.exists():
        shutil.rmtree(job_work_dir, ignore_errors=True)
        print(f"[CLEANUP] Deleted work directory {job_work_dir}")


def _generate_youtube_description(job: Job) -> str:
    """Generate a 10-line YouTube summary description using Groq or fallback."""
    title = job.video_title or "Untitled"
    lang_names = {
        "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
        "mr": "Marathi", "es": "Spanish", "fr": "French", "de": "German",
        "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "pt": "Portuguese",
    }
    lang_name = lang_names.get(job.target_language, job.target_language)

    # Collect translated text from segments for context
    translated_texts = []
    for seg in (job.segments or [])[:20]:
        t = seg.get("text_translated") or seg.get("text", "")
        if t.strip():
            translated_texts.append(t.strip())
    context = " ".join(translated_texts[:15])

    prompt = (
        f"You are a YouTube description writer. Write a compelling 10-line YouTube video description "
        f"for a video titled \"{title}\" that has been dubbed into {lang_name}.\n\n"
        f"Content context from the video:\n{context[:1500]}\n\n"
        f"Rules:\n"
        f"- Line 1: Hook/attention-grabbing summary of the video\n"
        f"- Lines 2-4: Brief synopsis of what happens in the video\n"
        f"- Line 5: Mention it's dubbed in {lang_name}\n"
        f"- Lines 6-8: Relevant hashtags and keywords\n"
        f"- Line 9: Call to action (like, subscribe, share)\n"
        f"- Line 10: Credits/disclaimer about AI dubbing\n"
        f"- Write in English\n"
        f"- Each line should be a separate paragraph\n"
        f"- Keep it engaging and SEO-friendly\n"
        f"- Output ONLY the description, no extra text"
    )

    # Try Groq first (free, fast)
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        try:
            import requests
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={
                    "model": "openai/gpt-oss-120b",  # llama-3.3-70b-versatile retired Sept 2026
                    "messages": [
                        {"role": "system", "content": "You are a professional YouTube description writer."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.7,
                    "max_tokens": 500,
                },
                timeout=30,
            )
            if resp.status_code == 200:
                desc = resp.json()["choices"][0]["message"]["content"].strip()
                return desc
        except Exception:
            pass

    # Fallback: generate a simple template description
    return (
        f"{title} - {lang_name} Dubbed Version\n\n"
        f"Watch this amazing video now dubbed in {lang_name}!\n\n"
        f"This video has been professionally dubbed using AI voice technology "
        f"to bring you the best viewing experience in {lang_name}.\n\n"
        f"Original content translated and voiced with natural-sounding {lang_name} narration.\n\n"
        f"#{lang_name}Dubbed #{lang_name} #AIDubbing #HindiDubbing #YouTubeDubbing\n\n"
        f"If you enjoyed this dubbed version, please Like, Subscribe, and Share!\n\n"
        f"Turn on notifications to never miss a new dubbed video.\n\n"
        f"This video was dubbed using AI voice technology. "
        f"Original content belongs to the respective creators."
    )


def _get_video_duration(ffmpeg_path: str, video_path: Path) -> float:
    """Get video duration in seconds using ffprobe."""
    # Resolve ffprobe independently of ffmpeg_path (same rule as
    # Pipeline._resolve_ffprobe): the pipeline's ffmpeg can be the
    # imageio-ffmpeg binary, which has no ffprobe beside it. Deriving the
    # path from it made every probe return 0, so split mode silently ran
    # long videos as ONE part.
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        sib = Path(ffmpeg_path).parent / ("ffprobe.exe" if sys.platform == "win32" else "ffprobe")
        ffprobe = str(sib) if Path(ffmpeg_path).is_absolute() and sib.exists() else "ffprobe"
    try:
        result = subprocess.run(
            [ffprobe, "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            capture_output=True, text=True, timeout=15,
        )
        return float(result.stdout.strip())
    except Exception:
        return 0.0


def _split_video(ffmpeg_path: str, video_path: Path, split_mins: int, output_dir: Path) -> List[Path]:
    """Split a video into parts of split_mins duration each. Returns list of part paths."""
    duration = _get_video_duration(ffmpeg_path, video_path)
    if duration <= 0:
        return [video_path]

    split_secs = split_mins * 60
    num_parts = math.ceil(duration / split_secs)

    if num_parts <= 1:
        return [video_path]

    parts = []
    for i in range(num_parts):
        start = i * split_secs
        part_path = output_dir / f"part_{i+1:02d}.mp4"
        cmd = [
            ffmpeg_path, "-y",
            "-ss", f"{start:.3f}",
            "-i", str(video_path),
            "-t", f"{split_secs:.3f}",
            "-c", "copy",  # stream copy = instant, no re-encode
            "-avoid_negative_ts", "make_zero",
            str(part_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        if part_path.exists() and part_path.stat().st_size > 0:
            parts.append(part_path)

    return parts


def _make_progress_callback(job: Job, weights: Optional[Dict[str, float]] = None):
    """Create a progress callback that updates the job and appends events.
    `weights`: per-step share of the bar (default STEP_WEIGHTS)."""
    _prev_step = [job.current_step]  # mutable for closure

    def callback(step: str, progress: float, message: str):
        now = time.time()

        # Track step timing: when step changes, record previous step duration
        if step != _prev_step[0]:
            if _prev_step[0] and job._step_start > 0:
                job.step_times[_prev_step[0]] = round(now - job._step_start, 1)
            job._step_start = now
            _prev_step[0] = step

        # First call — init start time
        if job._step_start == 0:
            job._step_start = now

        # Update live elapsed for current step
        job.step_times[step] = round(now - job._step_start, 1)

        job.current_step = step
        job.step_progress = progress
        job.overall_progress = _calc_overall(step, progress, weights)
        job.message = message

        # Update job state for step-by-step pauses
        if job.pipeline_ref and job.pipeline_ref.paused_at:
            if job.pipeline_ref.paused_at == "review_transcription":
                job.state = "review_transcription"
                job.segments = job.pipeline_ref.segments  # Expose segments for review
            elif job.pipeline_ref.paused_at == "review_translation":
                job.state = "review_translation"
                job.segments = job.pipeline_ref.segments

        job.events.append({
            "step": step,
            "progress": round(progress, 3),
            "overall": round(job.overall_progress, 3),
            "message": message,
        })
        # Cap events list to prevent unbounded memory growth
        if len(job.events) > 500:
            job.events = job.events[-500:]
    return callback


def _translate_srt_content(
    srt_content: str,
    source_lang: str = "en",
    target_lang: str = "hi",
    on_progress=None,
) -> str:
    """Translate an SRT string in-place: keep timestamps, translate text lines.

    Uses Google Translate (deep_translator) with 20 parallel workers.
    Returns a new SRT string with translated text.
    """
    import re
    from deep_translator import GoogleTranslator
    from concurrent.futures import ThreadPoolExecutor, as_completed

    progress = on_progress or (lambda *_: None)

    # Parse SRT into blocks: (index_line, timestamp_line, text_lines)
    blocks = []
    raw_blocks = re.split(r"\n\n+", srt_content.strip())
    ts_re = re.compile(r"\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[.,]\d{3}")
    for block in raw_blocks:
        lines = block.strip().split("\n")
        if len(lines) < 2:
            continue
        # Find the timestamp line
        ts_idx = None
        for i, line in enumerate(lines):
            if ts_re.search(line):
                ts_idx = i
                break
        if ts_idx is None:
            continue
        idx_part = "\n".join(lines[:ts_idx]) if ts_idx > 0 else ""
        ts_line = lines[ts_idx]
        text_part = "\n".join(lines[ts_idx + 1:]).strip()
        if text_part:
            blocks.append((idx_part, ts_line, text_part))

    if not blocks:
        return srt_content  # nothing to translate, return as-is

    total = len(blocks)
    translated_texts = [""] * total
    completed = [0]

    def translate_one(idx: int, text: str):
        for attempt in range(3):
            try:
                translator = GoogleTranslator(source=source_lang, target=target_lang)
                result = translator.translate(text)
                if result and "<html" not in result.lower():
                    return idx, result
            except Exception:
                pass
            import time; time.sleep(1.0 * (attempt + 1))
        return idx, text  # fallback: keep original

    with ThreadPoolExecutor(max_workers=20) as pool:
        futures = {pool.submit(translate_one, i, b[2]): i for i, b in enumerate(blocks)}
        for future in as_completed(futures):
            idx, result = future.result()
            translated_texts[idx] = result
            completed[0] += 1
            if completed[0] % 10 == 0 or completed[0] == total:
                progress("translate", completed[0] / total,
                         f"Translated {completed[0]}/{total} cues...")

    # Rebuild SRT
    out_lines = []
    for i, (idx_part, ts_line, _orig_text) in enumerate(blocks):
        if idx_part:
            out_lines.append(idx_part)
        else:
            out_lines.append(str(i + 1))
        out_lines.append(ts_line)
        out_lines.append(translated_texts[i])
        out_lines.append("")  # blank separator

    return "\n".join(out_lines)


def _apply_legacy_outcome(job: Job, pipeline) -> None:
    """Surface legacy-pipeline gaps (missing segment audio, shortened retry
    text, voice substitutions, separation failure) instead of a bare
    "Complete"."""
    warnings = list(getattr(pipeline, "result_warnings", None) or [])
    status = getattr(pipeline, "result_status", "completed") if pipeline is not None else "completed"
    _apply_outcome(job, status, warnings)


def _apply_outcome(job: Job, status: str, warnings: List[str]) -> None:
    """Honest result status + reasons on the job, label appended to its message."""
    if not warnings and status == "completed":
        return
    if status == "completed":
        status = "completed_with_warnings"
    job.result_status = status
    job.status_reasons = warnings[:50]
    label = "DRAFT (incomplete)" if status == "draft_incomplete" else "with warnings"
    job.message = f"{job.message} — {label}: {warnings[0] if warnings else ''}"[:300]


_PROBE_CACHE: Dict[str, Any] = {"t": 0.0, "probe": None}


def _dialogue_probe(max_age: float = 60.0):
    """What this PC has installed (cached briefly; importing torch is slow)."""
    from dubbing.dialogue.modules import Probe
    now = time.time()
    if _PROBE_CACHE["probe"] is None or now - _PROBE_CACHE["t"] > max_age:
        _PROBE_CACHE["probe"] = Probe.detect()
        _PROBE_CACHE["t"] = now
    return _PROBE_CACHE["probe"]


def _legacy_dialogue_overrides(req: JobCreateRequest) -> Dict[str, Any]:
    """Map the older dialogue_* fields onto module overrides."""
    voices = [p.strip() for p in (req.dialogue_tts_providers or "edge").split(",") if p.strip()]
    engines = [e.strip() for e in (req.dialogue_translation_engines or "").split(",") if e.strip()]
    paid = any(v in ("sarvam", "elevenlabs", "google") for v in voices) or "openai" in engines
    return {
        "voices": voices or ["edge"],
        "translation": engines + ["google_basic"],
        "background": ["none" if req.dialogue_background == "none" else "keep"],
        "verify": ["off" if req.dialogue_verify == "off" else "whisper"],
        "asr": ["groq" if (req.asr_model or "").startswith("groq") else "auto"],
        "params": {"num_speakers": int(req.dialogue_num_speakers or 0), "allow_paid": paid},
    }


def _resolve_dialogue_modules(req: JobCreateRequest, source_kind: str, files: Dict[str, bool]):
    from dubbing.dialogue.modules import DEFAULT_PRESET, resolve
    overrides: Dict[str, Any] = {}
    raw = (getattr(req, "dialogue_modules_json", "") or "").strip()
    if raw:
        try:
            overrides = json.loads(raw)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"dialogue_modules_json is not valid JSON: {e}")
    elif not getattr(req, "dialogue_preset", ""):
        overrides = _legacy_dialogue_overrides(req)
    if req.dialogue_num_speakers and "num_speakers" not in overrides.get("params", {}):
        overrides.setdefault("params", {})["num_speakers"] = int(req.dialogue_num_speakers)
    return resolve(getattr(req, "dialogue_preset", "") or DEFAULT_PRESET, overrides,
                   ctx={"source_kind": source_kind, "files": files}, probe=_dialogue_probe())


def _dialogue_speakers(speakers_json: Path, providers: List[str],
                       turns: Optional[List[Any]] = None) -> List[Dict]:
    """job.speakers (the job page's Characters card) from a dialogue job's
    speakers.json, in the classic pipeline's shape: {speaker, gender, voice,
    voice_label, seconds, reused}.

    The voice is the speaker's binding for the first TTS provider that has
    one. Like a classic voice slot, "voice" carries the pitch variant, so
    Madhur and Madhur +20Hz count as two voices on the card. The UNKNOWN
    catch-all is listed only when lines were actually voiced by it.
    """
    from dubbing.dialogue.contracts import CATEGORY_FEMALE, UNKNOWN_SPEAKER
    from dubbing.hindi_voices import slot_label
    try:
        data = json.loads(Path(speakers_json).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"[hindi_dialogue] no speaker list for the job page ({e})", flush=True)
        return []
    # UNKNOWN has no diarized speech of its own but voices every unattributed
    # line (all of them when speaker detection is off): count its turn time.
    turn_s: Dict[str, float] = {}
    for t in turns or []:
        turn_s[t.speaker_id] = (turn_s.get(t.speaker_id, 0.0)
                                + max(0.0, float(t.source_end) - float(t.source_start)))
    out = []
    for sid, rec in (data.get("speakers") or {}).items():
        seconds = float(rec.get("total_speech_s") or 0.0) or turn_s.get(sid, 0.0)
        if sid == UNKNOWN_SPEAKER and seconds <= 0:
            continue   # placeholder that no line used
        pv = rec.get("provider_voices") or {}
        b = next((pv[p] for p in providers if pv.get(p)), {})
        voice = b.get("voice") or ""
        slot = f"{voice}|{b['pitch']}" if voice and b.get("pitch") else voice
        out.append({
            "speaker": sid,
            "gender": "female" if rec.get("voice_category") == CATEGORY_FEMALE else "male",
            "voice": slot,
            "voice_label": slot_label(slot),
            "seconds": round(seconds, 1),
            "reused": bool(b.get("indistinguishable_reuse")),
        })
    out.sort(key=lambda d: (-d["seconds"], d["speaker"]))
    return out


# ── Hindi dialogue: review before voicing, re-voice, voice options ──────────

DIALOGUE_REVIEW_MESSAGE = "Review the Hindi lines and voices, then continue"
_dialogue_lock = threading.Lock()   # review/re-voice state changes from API threads


def _is_dialogue_job(job: Job) -> bool:
    return getattr(job.original_req, "pipeline_mode", "") == "hindi_dialogue"


def _dialogue_checkpoint(job: Job) -> Path:
    """This job's own checkpoint (never another job's)."""
    return OUTPUTS / job.id / "work" / "checkpoint" / "state.json"


def _dialogue_voice_options() -> Dict[str, Dict[str, Any]]:
    """Voices a dialogue speaker can be bound to, per TTS provider.

    Exactly the slots SpeakerRegistry.bind_provider picks from (the curated
    pools; Edge's are MALE_SLOTS/FEMALE_SLOTS of dubbing/hindi_voices.py),
    each "voice|pitch" slot split into voice + pitch. Providers without
    voices here (ElevenLabs with no voice IDs set, IndicF5 with no
    references) are left out. "preview": a sample can be made right now
    (Edge, or a paid provider whose API key is set; local models load for
    minutes, so they are heard in the job only)."""
    from dubbing.dialogue.contracts import CATEGORY_FEMALE, CATEGORY_MALE
    from dubbing.dialogue.speaker_registry import curated_pools
    from dubbing.dialogue.tts import PROVIDER_CLASSES
    from dubbing.hindi_voices import slot_label, split_slot
    out: Dict[str, Dict[str, Any]] = {}
    for prov, pool in curated_pools().items():
        if prov == "mock" or prov not in PROVIDER_CLASSES:
            continue
        cats: Dict[str, List[Dict]] = {}
        for cat in (CATEGORY_MALE, CATEGORY_FEMALE):
            opts = []
            for slot in pool.get(cat) or []:
                voice, pitch = split_slot(slot)
                label = (slot_label(slot) if prov == "edge"
                         else voice.replace("hi-IN-", "") + (f" {pitch}" if pitch else ""))
                opts.append({"voice": voice, "pitch": pitch, "label": label})
            cats[cat] = opts
        if not any(cats.values()):
            continue
        entry: Dict[str, Any] = dict(cats)
        cls = PROVIDER_CLASSES[prov]
        entry["paid"] = bool(getattr(cls, "paid", False))
        if entry["paid"]:
            entry["key_set"] = bool(getattr(cls(), "key", ""))   # paid __init__ only reads env
        entry["preview"] = prov == "edge" or bool(entry.get("key_set"))
        out[prov] = entry
    return out


def _voice_option_ok(opts: Dict[str, Any], voice: Any, pitch: Optional[str]) -> bool:
    """(voice, pitch) is a bindable slot of this provider; a listed voice
    without a pitch is always fine."""
    from dubbing.dialogue.contracts import CATEGORY_FEMALE, CATEGORY_MALE
    return any(o["voice"] == voice and (pitch is None or o["pitch"] == pitch)
               for cat in (CATEGORY_MALE, CATEGORY_FEMALE) for o in opts.get(cat, []))


def _check_voice_overrides(raw: Any, options: Optional[Dict] = None) -> Dict[str, Dict]:
    """speaker_id -> {"provider","voice","pitch"} | {"category"}; raises
    ValueError naming the first bad entry."""
    if not isinstance(raw, dict):
        raise ValueError("voice_overrides must be an object keyed by speaker_id")
    out: Dict[str, Dict] = {}
    for sid, ov in raw.items():
        if not isinstance(ov, dict):
            raise ValueError(f"voice_overrides[{sid}] must be an object")
        if "category" in ov:
            if set(ov) != {"category"} or ov["category"] not in ("male_like", "female_like"):
                raise ValueError(f"voice_overrides[{sid}]: category must be male_like or "
                                 f"female_like (and nothing else)")
            out[str(sid)] = {"category": ov["category"]}
            continue
        extra = set(ov) - {"provider", "voice", "pitch"}
        if extra:
            raise ValueError(f"voice_overrides[{sid}]: unknown keys {sorted(extra)}")
        options = options if options is not None else _dialogue_voice_options()
        prov, voice, pitch = ov.get("provider"), ov.get("voice"), (ov.get("pitch") or None)
        if prov not in options:
            raise ValueError(f"voice_overrides[{sid}]: unknown TTS provider {prov!r}")
        if not _voice_option_ok(options[prov], voice, pitch):
            raise ValueError(f"voice_overrides[{sid}]: {prov} has no voice {voice!r}"
                             + (f" with pitch {pitch}" if pitch else ""))
        out[str(sid)] = {"provider": prov, "voice": voice, "pitch": pitch}
    return out


def _parse_voice_overrides_json(raw: str) -> Dict[str, Dict]:
    """JobCreateRequest.dialogue_voice_overrides_json -> checked overrides."""
    if not (raw or "").strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"dialogue_voice_overrides_json is not valid JSON: {e}")
    return _check_voice_overrides(data)


def _clean_dialogue_edits(body: Dict[str, Any]) -> Dict[str, Any]:
    """Validated {turn_edits, voice_overrides, speaker_merges} (empty parts
    dropped). Raises ValueError naming the first bad entry."""
    for key in ("turn_edits", "speaker_merges"):
        if not isinstance(body.get(key) or {}, dict):
            raise ValueError(f"{key} must be an object")
    turn_edits: Dict[str, Dict] = {}
    for tid, e in (body.get("turn_edits") or {}).items():
        if not isinstance(e, dict) or not e:
            raise ValueError(f"turn_edits[{tid}] must be a non-empty object")
        extra = set(e) - {"hi", "speaker_id", "delete"}
        if extra:
            raise ValueError(f"turn_edits[{tid}]: unknown keys {sorted(extra)}")
        clean: Dict[str, Any] = {}
        if "hi" in e:
            if not isinstance(e["hi"], str) or not e["hi"].strip():
                raise ValueError(f"turn_edits[{tid}]: 'hi' must be a non-empty line "
                                 f"(use delete to drop it)")
            clean["hi"] = e["hi"].strip()
        if "speaker_id" in e:
            if not isinstance(e["speaker_id"], str) or not e["speaker_id"].strip():
                raise ValueError(f"turn_edits[{tid}]: 'speaker_id' must be a speaker id")
            clean["speaker_id"] = e["speaker_id"].strip()
        if "delete" in e:
            if not isinstance(e["delete"], bool):
                raise ValueError(f"turn_edits[{tid}]: 'delete' must be true or false")
            clean["delete"] = e["delete"]
        turn_edits[str(tid)] = clean
    merges: Dict[str, str] = {}
    for frm, into in (body.get("speaker_merges") or {}).items():
        if not isinstance(into, str) or not into.strip() or into.strip() == frm:
            raise ValueError(f"speaker_merges[{frm}] must name another speaker")
        merges[str(frm)] = into.strip()
    out = {"turn_edits": turn_edits,
           "voice_overrides": _check_voice_overrides(body.get("voice_overrides") or {}),
           "speaker_merges": merges}
    return {k: v for k, v in out.items() if v}


def _merge_dialogue_edits(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Later edits win: per turn field by field, per speaker as a whole.
    Merges stay resolved (A->B then B->C is stored as A->C, B->C)."""
    turn_edits = {k: dict(v) for k, v in (base.get("turn_edits") or {}).items()}
    for tid, e in (new.get("turn_edits") or {}).items():
        turn_edits[tid] = {**turn_edits.get(tid, {}), **e}
    voice_overrides = {**(base.get("voice_overrides") or {}), **(new.get("voice_overrides") or {})}
    merges = dict(base.get("speaker_merges") or {})
    for frm, into in (new.get("speaker_merges") or {}).items():
        into = merges.get(into, into)
        if into == frm:
            continue                         # would merge a speaker into itself
        merges[frm] = into
        for k, v in list(merges.items()):
            if v == frm:
                merges[k] = into
    out = {"turn_edits": turn_edits, "voice_overrides": voice_overrides, "speaker_merges": merges}
    return {k: v for k, v in out.items() if v}


def _dialogue_request_overrides(req: JobCreateRequest) -> Dict[str, Any]:
    """DialogueConfig keys from the request's dialogue_* output/review options.
    Only values set away from their defaults are returned, so the same
    option given in the module matrix params is not reset by a default."""
    out: Dict[str, Any] = {}
    if getattr(req, "dialogue_review", False):
        out["review_before_voice"] = True
    overrides = _parse_voice_overrides_json(getattr(req, "dialogue_voice_overrides_json", ""))
    if overrides:
        out["voice_overrides"] = overrides
    if getattr(req, "dialogue_keep_original_audio", False):
        out["keep_original_audio"] = True
    if not getattr(req, "dialogue_english_subtitles", True):
        out["english_subtitles"] = False
    if getattr(req, "dialogue_burn_subtitles", False):
        out["burn_subtitles"] = True
    if (getattr(req, "dialogue_container", "mp4") or "mp4") != "mp4":
        out["container"] = req.dialogue_container
    return out


def _dialogue_review_hook(job: Job):
    """run_dialogue's review hook: called from the job thread after the
    translate stage with the "before_voice" packet. Pauses the job (state
    review_translation) until POST .../dialogue/review or /continue sets
    pause_event, polling the cancel flag. Returns this job's edits, or None
    (no edits, or cancelled; the orchestrator checks cancel right after)."""
    def review(packet: Dict) -> Optional[Dict]:
        if not isinstance(job.pause_event, threading.Event):
            job.pause_event = threading.Event()
        job.pause_event.clear()          # before the state flips: a quick POST is not lost
        job.dialogue_review = packet
        # The transcript view shows the lines under review (not the finished
        # download/ASR Pipeline's segments; it has no process left to kill).
        job.pipeline_ref = None
        job.segments = [{"start": t.get("start"), "end": t.get("end"), "text": t.get("english", ""),
                         "text_translated": t.get("hindi", ""), "speaker_id": t.get("speaker_id"),
                         "turn_id": t.get("turn_id")} for t in (packet or {}).get("turns") or []]
        job.state = "review_translation"
        job.message = DIALOGUE_REVIEW_MESSAGE
        job.events.append({"type": "review", "state": "review_translation", "step": "translate",
                           "progress": 1.0, "overall": round(job.overall_progress, 3),
                           "message": DIALOGUE_REVIEW_MESSAGE})
        _store.save(job)
        while not job.pause_event.wait(0.5):
            if job.cancel_event.is_set():
                break
        job.dialogue_review = None
        if job.cancel_event.is_set():
            return None
        job.state = "running"
        job.message = "Voicing the reviewed lines..."
        _store.save(job)
        return dict(job.dialogue_edits) or None
    return review


def _drop_saved_copy(job: Job) -> None:
    """Remove this job's earlier saved-folder copy before a re-voice copies
    its new outputs (the folder name carries the result status)."""
    if not job.saved_folder:
        return
    old = Path(job.saved_folder)
    try:
        if (old.is_dir() and old.parent.resolve() == SAVED_DIR.resolve()
                and old.name.endswith(f"({job.id})")):
            shutil.rmtree(old, ignore_errors=True)
    except OSError as e:
        print(f"[hindi_dialogue] could not remove the old copy {old}: {e}", flush=True)


def _save_dialogue_copy(job: Job, out_dir: Path, folder: Path, replace_old: bool) -> bool:
    """Copy out_dir to the saved folder: into a staging folder first, then
    (and only then) the job's earlier copy is removed and the new one put in
    its place. A copy that fails (disk full) leaves the earlier copy alone."""
    staging = folder.with_name(f".{folder.name}.partial")
    shutil.rmtree(staging, ignore_errors=True)
    try:
        shutil.copytree(out_dir, staging)
        if replace_old:
            _drop_saved_copy(job)
        if folder.exists():
            shutil.rmtree(folder)
        os.replace(staging, folder)
        return True
    except Exception as e:
        print(f"[hindi_dialogue] could not copy outputs to {folder}: {e}", flush=True)
        shutil.rmtree(staging, ignore_errors=True)
        return False


# Job fields a re-voice changes; a re-voice that does not finish puts them back.
_REVOICE_FIELDS = ("state", "message", "error", "result_status", "status_reasons", "result_path",
                   "saved_folder", "saved_video", "subtitles_path", "report_path", "speakers",
                   "segments", "dialogue_edits", "dialogue_output", "current_step", "step_progress",
                   "overall_progress", "step_times")
_REVOICE_REQUEST_FIELDS = ("dialogue_keep_original_audio", "dialogue_english_subtitles",
                           "dialogue_burn_subtitles", "dialogue_container")


def _revoice_snapshot(job: Job) -> Dict[str, Any]:
    """The job before a re-voice (JSON-safe: it is persisted with the job)."""
    import copy
    snap = {k: copy.deepcopy(getattr(job, k, None)) for k in _REVOICE_FIELDS}
    snap["result_path"] = str(job.result_path) if job.result_path else None
    snap["request"] = {k: getattr(job.original_req, k, None) for k in _REVOICE_REQUEST_FIELDS}
    return snap


def _restore_revoice(job: Job, outcome: str, reason: str = "") -> bool:
    """Put the job back as it was before its re-voice (caller holds
    _dialogue_lock). outcome: "cancelled" keeps the earlier message;
    "failed" / "interrupted" say why nothing changed. Idempotent: the
    snapshot stays (marked restored) until the re-voice's worker is gone,
    and applying it again gives the same job. False when there is none."""
    import copy
    snap = job.dialogue_revoice_prev
    if snap is None:
        return False
    for k in _REVOICE_FIELDS:
        if k in snap:
            setattr(job, k, copy.deepcopy(snap[k]))
    job.result_path = Path(snap["result_path"]) if snap.get("result_path") else None
    for k, v in (snap.get("request") or {}).items():
        if job.original_req is not None and v is not None:
            setattr(job.original_req, k, v)
    first = not snap.get("restored")
    if first:
        snap["restored"], snap["reason"] = outcome, reason
    outcome, reason = snap["restored"], snap.get("reason") or ""
    if outcome == "failed":
        job.message = (f"Re-voice failed — nothing was changed, the previous result is kept"
                       + (f": {reason}" if reason else ""))[:300]
    elif outcome == "interrupted":
        job.message = (f"Re-voice stopped ({reason}) — nothing was changed, "
                       f"the previous result is kept")[:300]
    if first:
        job.events.append({"type": "complete", "state": job.state, "result_status": job.result_status,
                           "revoice": outcome, "message": job.message})
    return True


def _recover_revoice_files(job: Job) -> None:
    """The job folder after a re-voice that did not finish: the outputs and
    checkpoint the orchestrator moved aside go back (no-op otherwise)."""
    try:
        from dubbing.dialogue.orchestrator import recover_interrupted_run
        job_dir = OUTPUTS / job.id
        recover_interrupted_run(job_dir / "work", job_dir / "dialogue_out")
    except Exception as e:  # noqa: BLE001
        print(f"[hindi_dialogue] could not put back the outputs of {job.id}: {e}", flush=True)


def _end_revoice_unchanged(job: Job, outcome: str, reason: str = "",
                           failed_report: Optional[Path] = None) -> None:
    """A re-voice ended without a new result: the job is put back as it was
    (its outputs and checkpoint were put back by the orchestrator)."""
    with _dialogue_lock:
        if failed_report is not None and Path(failed_report).is_file():
            job.events.append({"type": "note", "message": f"Report of the re-voice that did not "
                                                          f"finish: {failed_report}"})
        restored = _restore_revoice(job, outcome, reason)
        job.dialogue_revoice_prev = None
        if not restored:
            # No snapshot (should not happen): at least report it honestly.
            job.state = "error"
            job.result_status = outcome
            job.error = reason or outcome
            job.message = f"Re-voice {outcome}" + (f": {reason}" if reason else "")
            job.events.append({"type": "complete", "state": "error", "error": job.error,
                               "result_status": outcome})
    _store.save(job)


def _run_dialogue_mode(job: Job, req: JobCreateRequest, translated_srt: Optional[Path] = None,
                       english_srt: Optional[Path] = None, resume: bool = False,
                       cancel_event: Optional[threading.Event] = None):
    """pipeline_mode="hindi_dialogue": the shared speaker-aware dialogue path.

    Runs inside the caller's pipeline semaphore. Never deletes partial assets:
    a failed or draft job keeps its work folder and report for review.
    resume=True (re-voice): same work/output folders, this job's checkpoint,
    every edit in job.dialogue_edits; the saved-folder copy is replaced once
    the re-voice finished. One that fails or is cancelled changes nothing:
    the job, its outputs, checkpoint and saved copy stay as they were.
    `cancel_event`: this run's cancel flag (a re-voice's; job.cancel_event
    otherwise). Stopping a re-voice gives the job a fresh one.
    """
    cancel_ev = cancel_event or job.cancel_event
    from dataclasses import fields as _dc_fields
    from dubbing.dialogue.orchestrator import DialogueConfig, run_dialogue

    job_dir = OUTPUTS / job.id
    work_dir = job_dir / "work"
    out_dir = job_dir / "dialogue_out"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Visible normalisation of options this profile handles differently.
    notes = []
    if getattr(req, "use_yt_translate", False):  # option removed on this branch
        notes.append("YouTube auto-translated Hindi is not used (it cannot be attached to "
                     "speaker turns); contextual translation is used instead")
    if req.split_duration:
        notes.append("split_duration ignored (dialogue profile processes the video in one pass)")
    for n in notes:
        print(f"[hindi_dialogue] {n}", flush=True)
        job.events.append({"type": "note", "message": n})

    source_srt = english_srt
    transcript = (getattr(req, "transcript_srt_content", "") or "").strip()
    if transcript and not translated_srt and not source_srt:
        source_srt = work_dir / "transcript_upload_en.srt"
        source_srt.write_text(transcript, encoding="utf-8")

    # Module matrix: preset + user overrides + what this PC has -> every stage.
    resolution = _resolve_dialogue_modules(req, source_kind=(
        "url" if re.match(r"^https?://", req.url or "") else "file"),
        files={"english_srt": bool(source_srt), "hindi_srt": bool(translated_srt)})
    for ch in resolution.changes:
        msg = (f"[modules] {ch['stage']}: {ch['action']} {ch['choice']} — {ch['reason']}"
               + (f" (fix: {ch['fix']})" if ch.get("fix") else ""))
        print(f"[hindi_dialogue] {msg}", flush=True)
        job.events.append({"type": "note", "message": msg})
    if not resolution.ok:
        if resume:
            _end_revoice_unchanged(job, "failed", "cannot run on this PC: "
                                   + " | ".join(resolution.blocking))
            return
        job.state = "error"
        job.result_status = "failed"
        job.error = "Cannot run on this PC: " + " | ".join(resolution.blocking)
        job.message = job.error[:300]
        job.status_reasons = list(resolution.blocking)
        job.events.append({"type": "complete", "state": "error", "error": job.error})
        _store.save(job)
        return

    # Review/output options from the request on top of the module matrix
    # (output options a re-voice was given win over both); a re-voice adds
    # this job's checkpoint and every edit made so far (the user has
    # reviewed already, so it does not pause again).
    conf = dict(resolution.config)
    for k, v in _dialogue_request_overrides(req).items():
        conf[k] = {**(conf.get(k) or {}), **v} if k == "voice_overrides" else v
    conf.update(job.dialogue_output or {})
    if resume:
        edits = job.dialogue_edits or {}
        conf.update(resume=True, review_before_voice=False,
                    turn_edits=dict(edits.get("turn_edits") or {}),
                    speaker_merges=dict(edits.get("speaker_merges") or {}))
        conf["voice_overrides"] = {**(conf.get("voice_overrides") or {}),
                                   **(edits.get("voice_overrides") or {})}
    known = {f.name for f in _dc_fields(DialogueConfig)}
    for k in sorted(set(conf) - known):
        print(f"[hindi_dialogue] the orchestrator has no '{k}' option: ignored", flush=True)
    cfg = DialogueConfig(
        source=req.url, work_dir=work_dir, output_dir=out_dir,
        source_srt=source_srt, translated_srt=translated_srt,
        asr_model=req.asr_model if req.asr_model not in ("groq-whisper", "groq", "parakeet") else "large-v3",
        audio_bitrate=req.audio_bitrate,
        limit_seconds=float(req.dub_duration or 0) * 60.0,
        modules=resolution.to_dict(),
        **{k: v for k, v in conf.items() if k in known},
    )
    # Every legacy Pipeline the dialogue path creates (link download, local
    # Whisper) becomes job.pipeline_ref, so Cancel kills its yt-dlp/ffmpeg
    # children at once instead of waiting for them to finish. (Checked by
    # name so this works whichever side of that orchestrator change merges first.)
    import inspect
    run_kw: Dict[str, Any] = {}
    run_params = inspect.signature(run_dialogue).parameters
    if "on_legacy_pipeline" in run_params:
        run_kw["on_legacy_pipeline"] = lambda p: setattr(job, "pipeline_ref", p)
    else:
        print("[hindi_dialogue] orchestrator has no on_legacy_pipeline hook: Cancel cannot "
              "stop its download/ASR subprocesses early", flush=True)
    # Review before voicing: the orchestrator calls the hook only when
    # cfg.review_before_voice is set (same by-name check as above).
    if "review" in run_params:
        run_kw["review"] = _dialogue_review_hook(job)
    elif conf.get("review_before_voice"):
        n = "review before voicing is not available in this orchestrator: the job runs straight through"
        print(f"[hindi_dialogue] {n}", flush=True)
        job.events.append({"type": "note", "message": n})
    report_progress = _make_progress_callback(job, DIALOGUE_STEP_WEIGHTS)

    def on_progress(step: str, frac: float, msg: str):
        if not cancel_ev.is_set():     # once cancelled, the job shows the cancel, not the run stopping
            report_progress(step, frac, msg)
    try:
        res = run_dialogue(cfg, on_progress=on_progress, cancel_check=cancel_ev.is_set, **run_kw)
    finally:
        job.pipeline_ref = None   # run over: nothing left to kill; /transcript shows the turns

    status, reasons = res.status, list(res.reasons)
    if resume:
        if status in ("failed", "cancelled"):
            # Nothing changed: the orchestrator put the earlier outputs and
            # checkpoint back; the job and its saved copy go back too.
            _end_revoice_unchanged(job, status, "; ".join(reasons)[:300], res.report_md)
            return
        with _dialogue_lock:
            snap = job.dialogue_revoice_prev
            if snap is not None:
                snap["committing"] = True       # too late to stop: DELETE now answers 409
            late = bool(snap is None or snap.get("restored"))
        if late:
            # Stopped just as it finished: the new outputs are already in place.
            job.events.append({"type": "note", "message": "The re-voice finished before it "
                                                          "could be stopped"})
    elif cancel_ev.is_set() and status not in ("failed", "cancelled"):
        # Cancelled after the last check of the run: the cancel stands (its
        # cleanup removes this job folder once this thread is done).
        status, reasons = "cancelled", ["cancelled by user"]

    job.result_status = status
    job.status_reasons = reasons
    job.report_path = str(res.report_md)
    job.segments = [{"start": t.source_start, "end": t.source_end, "text": t.source_text,
                     "text_translated": t.speech_text, "speaker_id": t.speaker_id,
                     "turn_id": t.turn_id} for t in res.turns]
    # Characters card: who speaks, detected gender, the voice each one got.
    job.speakers = _dialogue_speakers(out_dir / "speakers.json",
                                      list(cfg.tts_providers or []), res.turns)
    if not job.video_title:
        # The acquire step saves the downloaded video's real title.
        try:
            lines = (work_dir / "source_title.txt").read_text(encoding="utf-8").strip().splitlines()
            job.video_title = lines[0].strip() if lines else ""
        except (OSError, ValueError):
            pass
    if not job.video_title and (job.source_url or "").startswith("upload:"):
        job.video_title = Path(job.source_url[len("upload:"):]).stem   # uploaded file's name
    if not job.video_title:
        job.video_title = (Path(req.url).stem if not re.match(r"^https?://", req.url or "")
                           else req.url.rstrip("/").split("/")[-1].split("=")[-1]) or "Untitled"

    # Save a titled copy of every deliverable (video, subtitles, report, stems).
    # A re-voice's copy replaces the earlier one (refreshed, not merged; the
    # output folder holds this run's files only).
    title = _sanitize_filename(job.video_title)
    folder = SAVED_DIR / f"{title} [HI Dialogue {status}] ({job.id})"
    saved = _save_dialogue_copy(job, out_dir, folder, replace_old=resume)
    if saved:
        job.saved_folder = str(folder)
        if res.output_video and res.output_video.exists():
            job.saved_video = str(folder / res.output_video.name)
    elif resume:
        job.events.append({"type": "note", "message": "The re-voiced outputs could not be copied to "
                                                      "the saved folder (the earlier copy is kept)"})
    # Subtitles button: the saved copy (outlives the job folder), else dialogue_out's.
    if res.subtitles:
        saved_srt = folder / res.subtitles.name
        srt = saved_srt if saved and saved_srt.exists() else res.subtitles
        if srt.exists():
            job.subtitles_path = str(srt)

    if status not in ("failed", "cancelled") and res.output_video and res.output_video.exists():
        job.result_path = res.output_video
    labels = {
        "completed": "Complete",
        "completed_with_warnings": "Complete with warnings — see report",
        "draft_incomplete": "DRAFT (incomplete) — see report for missing/unresolved turns",
        "cancelled": "Cancelled — partial assets kept",
        "failed": "Failed — partial assets and report kept",
    }
    job.message = labels.get(status, status)
    job.overall_progress = 1.0
    if status in ("failed", "cancelled"):
        job.state = "error"
        job.error = "; ".join(reasons)[:500] or status
        job.events.append({"type": "complete", "state": "error", "error": job.error,
                           "result_status": status})
    else:
        job.state = "done"
        job.events.append({"type": "complete", "state": "done", "result_status": status})
        if job.source_url and status == "completed" and not job.chain_languages:
            _mark_url_completed(job.source_url)
    if resume:
        with _dialogue_lock:
            job.dialogue_revoice_prev = None
    _store.save(job)


def _run_job(job: Job, req: JobCreateRequest):
    """Run the dubbing pipeline in a background thread."""
    # ── Status helper: every line below sets a visible message AND persists ──
    # Without these explicit setup messages the UI sees "Starting..." for the
    # entire 30-90 second gap between job submission and the first pipeline
    # _report() call, which is indistinguishable from a hang. Each call below
    # gives the UI something concrete and proves the worker thread is alive.
    def _setup_status(msg: str, pct: float = 0.0):
        job.current_step = "setup"
        job.step_progress = pct
        job.overall_progress = pct * 0.02   # setup is 0-2% of overall progress
        job.message = msg
        try:
            _store.save(job)
        except Exception:
            pass

    # ── TTS ENGINE LOCK ──
    # Desktop app: Edge-TTS only (all other engines forced OFF so a UI toggle
    # can't pick CosyVoice/etc.). Hosted paid dubs (cloud_only) keep the one
    # voice the submit step chose from cloud_stack: never Edge (no commercial
    # licence) and never a local GPU engine.
    if getattr(req, "cloud_only", False):
        import cloud_stack as _cloud
        for k, v in _cloud.request_fields().items():
            setattr(req, k, v)
        req.use_cosyvoice = req.use_chatterbox = req.use_indic_parler = False
        req.use_elevenlabs = req.use_coqui_xtts = req.use_fish_speech = False
    else:
        req.use_edge_tts       = True
        req.use_cosyvoice      = False
        req.use_chatterbox     = False
        req.use_indic_parler   = False
        req.use_sarvam_bulbul  = False
        req.use_elevenlabs     = False
        req.use_google_tts     = False
        req.use_coqui_xtts     = False
        req.use_fish_speech    = False

    # ── SOURCE LANGUAGE LOCK: English ──
    # Before any mode dispatch: every path below (classic, split, dialogue,
    # new/hybrid) reads req.source_language, and 'auto' must never reach them.
    if (req.source_language or "auto") == "auto":
        print(f"[Route] source_language={req.source_language!r} -> 'en' (English source lock)",
              flush=True)
    req.source_language = _english_source(req.source_language)

    # ── VOICE SELECTION: auto per language + user override ──
    # If user explicitly picked a voice in the UI → honor their choice.
    # If voice is empty or the old default (SwaraNeural) → auto-select the
    # best voice for the target language:
    #   Hindi  -> hi-IN-MadhurNeural (user's preferred male voice)
    #   Bengali -> bn-IN-TanishaaNeural
    #   Tamil  -> ta-IN-PallaviNeural
    #   etc.   -> DEFAULT_VOICES[target_language]
    # This way the voice picker UI stays functional: users CAN choose a
    # different voice (e.g., Swara for female Hindi) and it will be honored.
    _PREFERRED_VOICES = {
        "hi": "hi-IN-MadhurNeural",   # user's preferred Hindi male voice
    }
    if not req.voice or req.voice == "hi-IN-SwaraNeural":
        # User didn't explicitly pick — auto-select for target language.
        # Prefer Madhur for Hindi; for other languages use DEFAULT_VOICES.
        req.voice = _PREFERRED_VOICES.get(
            req.target_language,
            DEFAULT_VOICES.get(req.target_language, "hi-IN-MadhurNeural"),
        )

    # ── NO TIME PRESSURE on TTS ──
    # When the master flag is on (default ON per user request), the slot/duration
    # gates are bypassed in assembly and QC. The user can still pick a faster
    # baseline rate via the Speech Rate slider in the UI — that gets passed to
    # Edge-TTS at synthesis time as a native SSML prosody-rate setting (sounds
    # natural at faster rates, not chipmunk).
    #   - audio_priority = True (assembly adapts video to audio, never reverse)
    #   - enable_duration_fit = False (extra belt-and-suspenders)
    # NOTE: tts_rate is NOT forced here. The user's chosen rate (default "+0%",
    # range -50% to +75%) flows through to Edge-TTS unchanged.
    if getattr(req, 'tts_no_time_pressure', True):
        req.audio_priority      = True
        req.enable_duration_fit = False

    job.message = "Waiting in queue..."
    _setup_status("Waiting for pipeline slot...", 0.05)
    _t_start = time.time()   # defined before try so error handler can always use it
    pipeline = None           # defined before try so completion handler can always access it
    _pipeline_semaphore.acquire()
    try:
        job.state = "running"
        _setup_status("Initializing pipeline..." if getattr(req, "cloud_only", False)
                      else "Initializing pipeline (Edge-TTS Madhur locked)...", 0.10)

        job_dir = OUTPUTS / job.id
        job_dir.mkdir(parents=True, exist_ok=True)
        work_dir = job_dir / "work"
        work_dir.mkdir(exist_ok=True)
        _setup_status("Created working directory...", 0.20)

        out_path = job_dir / "dubbed.mp4"

        # Voice was auto-selected or user-chosen above. Use it as-is.
        voice = req.voice

        # ── HINDI DIALOGUE PROFILE: one shared speaker-aware path ──
        # Per-speaker voices come from the dialogue speaker registry, so the
        # single-voice Edge lock above does not apply to this profile.
        if getattr(req, "pipeline_mode", "classic") == "hindi_dialogue":
            _setup_status("Hindi dialogue profile (speaker-aware)...", 0.40)
            _run_dialogue_mode(job, req)
            return

        # Modes that cannot carry per-speaker voices: say so instead of
        # silently producing a single-voice dub.
        _mode_now = getattr(req, "pipeline_mode", "classic")
        if req.multi_speaker and _mode_now in ("new", "oneflow", "wordchunk", "srtdub"):
            _note = (f"multi_speaker is not supported in pipeline_mode={_mode_now}: output uses ONE "
                     f"voice. Use pipeline_mode=hindi_dialogue for per-speaker voices.")
            print(f"[Route] {_note}", flush=True)
            job.events.append({"type": "note", "message": _note})
            _setup_status(_note, 0.35)

        # ── SPLIT MODE: Split video into parts and dub each ──────────
        # SKIP split mode for pipelines that have their own single-pass
        # assembly: oneflow and srtdub both manage video/audio
        # themselves and don't want the classic Pipeline invoked per-part.
        _split_skipped_for = ("oneflow", "srtdub")
        _current_mode = getattr(req, 'pipeline_mode', 'classic')
        # An uploaded English transcript covers the WHOLE video, so it can
        # only be dubbed in one pass (run_from_source_srt below); split mode
        # would transcribe each part and silently ignore it. new/hybrid
        # transcribe the audio themselves and never read it: say so.
        _dub_from_transcript = bool((getattr(req, "transcript_srt_content", "") or "").strip())
        if _dub_from_transcript and _current_mode in ("new", "hybrid"):
            _note = (f"the uploaded transcript is not used by pipeline_mode={_current_mode} "
                     f"(it transcribes the audio itself); pick classic to dub from the transcript")
            print(f"[Route] {_note}", flush=True)
            job.events.append({"type": "note", "message": _note})
            _dub_from_transcript = False
        if (req.split_duration > 0 and _current_mode not in _split_skipped_for
                and not _dub_from_transcript):
            _setup_status(f"Split mode: video will be processed in "
                          f"{req.split_duration}-minute chunks", 0.30)
            _run_job_split(job, req, voice)
            return
        if req.split_duration > 0 and _current_mode in _split_skipped_for:
            print(f"[Route] split_duration={req.split_duration} ignored — "
                  f"pipeline_mode={_current_mode} has its own assembly", flush=True)
        elif req.split_duration > 0 and _dub_from_transcript:
            _note = (f"split_duration={req.split_duration} ignored: the uploaded transcript "
                     f"is dubbed in one pass")
            print(f"[Route] {_note}", flush=True)
            job.events.append({"type": "note", "message": _note})

        _setup_status("Building pipeline configuration...", 0.40)

        cfg = PipelineConfig(
            source=req.url,
            work_dir=work_dir,
            output_path=out_path,
            source_language=req.source_language,
            target_language=req.target_language,
            asr_model=req.asr_model,
            translation_engine=req.translation_engine,
            tts_voice=voice,
            tts_rate=req.tts_rate,
            mix_original=req.mix_original,
            original_volume=req.original_volume,
            use_cosyvoice=req.use_cosyvoice,
            use_chatterbox=req.use_chatterbox,
            use_indic_parler=req.use_indic_parler,
            use_sarvam_bulbul=req.use_sarvam_bulbul,
            use_elevenlabs=req.use_elevenlabs,
            use_google_tts=req.use_google_tts,
            use_coqui_xtts=req.use_coqui_xtts,
            use_fish_speech=req.use_fish_speech,
            use_edge_tts=req.use_edge_tts,
            multi_speaker=req.multi_speaker,
            transcribe_only=req.transcribe_only,
            audio_priority=req.audio_priority,
            audio_untouchable=req.audio_untouchable,
            video_slow_to_match=req.video_slow_to_match,
            post_tts_level=req.post_tts_level,
            audio_quality_mode=req.audio_quality_mode,
            enable_sentence_gap=req.enable_sentence_gap,
            enable_duration_fit=req.enable_duration_fit,
            audio_bitrate=req.audio_bitrate,
            encode_preset=req.encode_preset,
            download_mode=getattr(req, 'download_mode', 'remux'),
            split_duration=req.split_duration,
            dub_duration=req.dub_duration,
            fast_assemble=req.fast_assemble,
            enable_manual_review=req.enable_manual_review,
            use_whisperx=req.use_whisperx,
            cloud_only=getattr(req, 'cloud_only', False),
            hindi_style=getattr(req, 'hindi_style', 'recap'),
            whisper_gpu_fallback=getattr(req, 'whisper_gpu_fallback', True),
            whisper_fallback_model=getattr(req, 'whisper_fallback_model', 'large-v3'),
            visual_transforms=getattr(req, 'visual_transforms', True),
            vx_hflip=getattr(req, 'vx_hflip', False),
            vx_hue=getattr(req, 'vx_hue', 4.0),
            vx_zoom=getattr(req, 'vx_zoom', 1.04),
            simplify_english=req.simplify_english,
            step_by_step=req.step_by_step,
            enable_tts_verify_retry=req.enable_tts_verify_retry,
            tts_truncation_threshold=getattr(req, 'tts_truncation_threshold', 0.30),
            keep_subject_english=getattr(req, 'keep_subject_english', False),
            tts_word_match_verify=getattr(req, 'tts_word_match_verify', False),
            tts_word_match_tolerance=getattr(req, 'tts_word_match_tolerance', 0.15),
            tts_word_match_model=getattr(req, 'tts_word_match_model', 'auto'),
            tts_word_match_max_segments=getattr(req, 'tts_word_match_max_segments', 1000),
            use_wav2lip=getattr(req, 'use_wav2lip', False),
            long_segment_trace=getattr(req, 'long_segment_trace', True),
            long_segment_threshold_words=getattr(req, 'long_segment_threshold_words', 15),
            tts_no_time_pressure=getattr(req, 'tts_no_time_pressure', True),
            tempo_match=getattr(req, 'tempo_match', False),
            tempo_max_speedup=getattr(req, 'tempo_max_speedup', 1.5),
            tempo_gap_borrow_ms=getattr(req, 'tempo_gap_borrow_ms', 500),
            tts_dynamic_workers=getattr(req, 'tts_dynamic_workers', True),
            tts_dynamic_min=getattr(req, 'tts_dynamic_min', 10),
            tts_dynamic_max=getattr(req, 'tts_dynamic_max', 120),
            tts_dynamic_start=getattr(req, 'tts_dynamic_start', 30),
            tts_rate_mode=getattr(req, 'tts_rate_mode', 'auto'),
            tts_rate_ceiling=getattr(req, 'tts_rate_ceiling', '+25%'),
            tts_rate_target_wpm=getattr(req, 'tts_rate_target_wpm', 130),
            srt_needs_translation=req.srt_needs_translation,
            srt_speaker_genders=getattr(req, 'srt_speaker_genders', None),
            # ── AV Sync Modules ──
            av_sync_mode=getattr(req, 'av_sync_mode', 'original'),
            max_audio_speedup=getattr(req, 'max_audio_speedup', 1.30),
            min_video_speed=getattr(req, 'min_video_speed', 0.70),
            slot_verify=getattr(req, 'slot_verify', 'off'),
            use_global_stretch=getattr(req, 'use_global_stretch', False),
            global_stretch_speedup=getattr(req, 'global_stretch_speedup', 1.25),
            segmenter=getattr(req, 'segmenter', 'dp'),
            segmenter_buffer_pct=getattr(req, 'segmenter_buffer_pct', 0.20),
            max_sentences_per_cue=getattr(req, 'max_sentences_per_cue', 2),
            tts_chunk_words=getattr(req, 'tts_chunk_words', 0),
            gap_mode=getattr(req, 'gap_mode', 'micro'),
        )
        _setup_status("Pipeline configuration ready", 0.60)

        get_metrics().record_job_start(job.id, req.url, {
            "source_language": req.source_language,
            "target_language": req.target_language,
            "tts_engine": (
                "cosyvoice" if req.use_cosyvoice else
                "chatterbox" if req.use_chatterbox else
                "elevenlabs" if req.use_elevenlabs else
                "edge_tts"
            ),
            "asr_model": req.asr_model,
            "translation_engine": req.translation_engine,
        })

        pipeline_mode = getattr(req, 'pipeline_mode', 'classic')
        progress_cb = _make_progress_callback(job)
        _setup_status(f"Loading pipeline (mode: {pipeline_mode})...", 0.80)

        # ── Enforce mode constraints on backend ──
        if pipeline_mode == "oneflow":
            # ═══ ONEFLOW: Groq → Google → Edge-TTS → 1.15x → video adapts ═══
            from dubbing.oneflow import run_oneflow
            try:
                run_oneflow(
                    source_url=req.url,
                    work_dir=OUTPUTS / job.id / "work",
                    output_path=out_path,
                    target_language=req.target_language,
                    tts_voice=req.voice,
                    tts_rate=req.tts_rate,
                    audio_bitrate=req.audio_bitrate,
                    on_progress=progress_cb,
                    cancel_check=job.cancel_event.is_set,
                )
                job.result_path = out_path
                job.video_title = req.url.split("/")[-1]
            except Exception as e:
                raise RuntimeError(f"OneFlow failed: {e}")
            # Skip all other pipeline paths
            job.segments = []

        elif pipeline_mode == "srtdub":
            # ═══ SRT DIRECT: verbatim SRT → TTS → 0-gap concat → stretch 1-10× + freeze-pad ═══
            from dubbing.srtdub import run_srtdub

            # ── If English transcript SRT provided, translate it first ──
            _transcript_srt = getattr(req, "transcript_srt_content", "").strip()
            _srt_content = getattr(req, "sd_srt_content", "") or ""
            if _transcript_srt:
                progress_cb("translate", 0.0, "Translating English transcript SRT...")
                _srt_content = _translate_srt_content(
                    _transcript_srt,
                    source_lang=req.source_language if req.source_language != "auto" else "en",
                    target_lang=req.target_language,
                    on_progress=progress_cb,
                )
                progress_cb("translate", 1.0, "Translation complete — proceeding to TTS...")

            try:
                run_srtdub(
                    source_url=req.url,
                    srt_content=_srt_content,
                    work_dir=OUTPUTS / job.id / "work",
                    output_path=out_path,
                    tts_voice=req.voice,
                    tts_rate=req.tts_rate,
                    audio_bitrate=req.audio_bitrate,
                    audio_speed=float(getattr(req, "sd_audio_speed", 1.25) or 1.25),
                    vx_hflip=bool(getattr(req, "sd_vx_hflip", True)),
                    vx_hue=float(getattr(req, "sd_vx_hue", 5.0) or 0.0),
                    vx_zoom=float(getattr(req, "sd_vx_zoom", 1.05) or 1.0),
                    max_stretch=float(getattr(req, "sd_max_stretch", 20.0) or 20.0),
                    on_progress=progress_cb,
                    cancel_check=job.cancel_event.is_set,
                )
                job.result_path = out_path
                job.video_title = req.url.split("/")[-1]
            except Exception as e:
                raise RuntimeError(f"SrtDub failed: {e}")
            job.segments = []

        elif pipeline_mode == "new":
            # The new DP pipeline has some options it can't consume. Normalize.
            if (req.asr_model or "").lower() == "groq-whisper":
                req.asr_model = "parakeet"
            req.transcribe_only = False
            req.multi_speaker = False
            req.step_by_step = False
            req.simplify_english = False
            req.dub_chain = []
        elif pipeline_mode == "hybrid":
            # Hybrid keeps old ASR + translation, but disables old simplify (DP cues replace it)
            req.simplify_english = False

        if pipeline_mode == "new":
            # ═══ NEW MODULAR PIPELINE ═══
            # Everything new: Parakeet + WhisperX + DP cues + glossary
            # Old shell only for download + TTS + assembly
            from dubbing.runner import DubbingRunner
            runner = DubbingRunner(
                work_dir=OUTPUTS / job.id / "work",
                source_lang=req.source_language if req.source_language != "auto" else "en",
                target_lang=req.target_language,
                on_progress=progress_cb,
            )
            pipeline = Pipeline(cfg, on_progress=progress_cb,
                                cancel_check=job.cancel_event.is_set)
            job.pipeline_ref = pipeline

            # ── YouTube subs cascade: if found, use the CLASSIC proven pipeline ──
            # When YouTube subs are available, we bypass the entire "new" pipeline
            # (DubbingRunner, SentenceSplit, AV sync) and use the classic
            # Pipeline.run() flow instead. This is the PROVEN process that
            # achieved ±5 second duration matching. YouTube subs just replace
            # the Whisper step — everything else stays identical.
            #
            # The "new" pipeline's DubbingRunner adds SentenceSplit which
            # re-fragments the already-good YouTube sentences into 930 tiny
            # pieces, destroying the sentence scope. By falling through to
            # Pipeline.run(), we get: merge → translate → TTS → assembly
            # with auto rate, proportional balancing, micro-gaps — all proven.
            _use_classic_for_yt = False  # YouTube subs removed — always Whisper

            if _use_classic_for_yt:
                # Let Pipeline.run() handle EVERYTHING — it has the YouTube
                # cascade built in (lines 1817-1860), sentence merge, fragment
                # merge, translation, TTS, assembly, auto rate, proportional
                # balancing, micro-gaps. This is the proven path.
                progress_cb("transcribe", 0.0,
                            "YouTube subs available -> using proven classic pipeline flow...")

                # ── Transcript upload: skip transcription in new-pipeline classic path too ──
                _transcript_content_new = getattr(req, "transcript_srt_content", "").strip()
                if _transcript_content_new:
                    _transcript_path_new = work_dir / "transcript_upload.srt"
                    _transcript_path_new.write_text(_transcript_content_new, encoding="utf-8")
                    progress_cb("transcribe", 0.5, "Transcript SRT provided — skipping transcription...")
                    pipeline.run_from_source_srt(_transcript_path_new)
                else:
                    pipeline.run()

                # Copy results to job
                job.video_title = pipeline.video_title or "Untitled"
                job.segments = pipeline.segments
                job.qa_score = pipeline.qa_score
                job.speakers = list(getattr(pipeline, "speaker_summary", []) or [])
                job.speaker_warning = getattr(pipeline, "speaker_warning", None)
                _budget = getattr(pipeline, "_tts_budget", None)
                if _budget:
                    job.total_words = int(_budget.get("total_words", 0))
                    job.total_sentences = int(_budget.get("total_sentences", 0))
                    job.avg_words_per_sent = float(_budget.get("avg_words_per_sent", 0.0))

            else:
                # No YouTube subs available → use DubbingRunner (new pipeline)
                pipeline.download_and_extract()
                wav_path = OUTPUTS / job.id / "work" / "audio_raw.wav"

            # ── DubbingRunner ASR path (only when YouTube subs weren't found) ──
            if not _use_classic_for_yt:
                glossary_path = OUTPUTS / job.id / "work" / "glossary.json"

                _asr_choice = (req.asr_model or "parakeet").lower()
                use_parakeet = (_asr_choice == "parakeet")
                _whisper_size_map = {
                    "parakeet":       "large-v3",
                    "base":           "base",
                    "small":          "small",
                    "medium":         "medium",
                    "large-v3":       "large-v3",
                    "large-v3-turbo": "large-v3-turbo",
                    "groq-whisper":   "large-v3",
                }
                whisper_model_size = _whisper_size_map.get(_asr_choice, "large-v3")

                _untranslated_run = [0]

                def translate_fn(text, hints):
                    pipeline._check_cancelled()
                    segs = [{"text": text, "start": 0, "end": hints.get("duration_ms", 3000) / 1000}]
                    pipeline._translate_segments(segs)
                    out = segs[0].get("text_translated", text)
                    # One cue per call, so the engine's own ">5% failed" guard
                    # never fires here: stop after 5 English cues in a row
                    # instead of voicing untranslated English as "Hindi".
                    if out.strip() == text.strip() and any(c.isalpha() for c in text):
                        _untranslated_run[0] += 1
                        if _untranslated_run[0] >= 5:
                            raise RuntimeError(
                                "Translation is failing (5 cues in a row came back untranslated; "
                                "Google's free endpoint may be blocking this PC). Pick Groq or "
                                "Gemini in Advanced Settings -> Translation.")
                    else:
                        _untranslated_run[0] = 0
                    return out

                segments = runner.run_full(
                    wav_path, translate_fn=translate_fn,
                    glossary_path=glossary_path, use_parakeet=use_parakeet,
                    whisper_model_size=whisper_model_size,
                    segmenter=getattr(cfg, 'segmenter', 'dp'),
                    buffer_pct=getattr(cfg, 'segmenter_buffer_pct', 0.20),
                    max_sentences_per_cue=getattr(cfg, 'max_sentences_per_cue', 2),
                )
                runner.export_srt(OUTPUTS / job.id / "work" / f"transcript_{req.target_language}.srt")
                runner.export_source_srt(OUTPUTS / job.id / "work" / "transcript_source.srt")

                # TTS + assembly (old shell renders TTS wavs)
                pipeline.segments = segments
                pipeline._run_tts_and_assembly(segments, wav_path)

            # ── POST-TTS: AV Sync modules (only for DubbingRunner path) ──
            if not _use_classic_for_yt:
                _av_mode = getattr(cfg, 'av_sync_mode', 'original')
                _use_gs = getattr(cfg, 'use_global_stretch', False)
                _audio_untouchable = getattr(cfg, 'audio_untouchable', False)
                tts_wav_dir = OUTPUTS / job.id / "work" / "tts_wavs"

                if _audio_untouchable:
                    if _av_mode != "original" or _use_gs:
                        progress_cb("assembly", 0.85,
                                    "Audio Untouchable is ON -- skipping AV sync modules")
                        _av_mode = "original"
                        _use_gs = False

                if _av_mode != "original" and _use_gs:
                    progress_cb("assembly", 0.85,
                                "Both Slot Recompute and Global Stretch -- using Global Stretch")
                    _av_mode = "original"

                if (_av_mode != "original" or _use_gs) and tts_wav_dir.is_dir():
                    if _av_mode != "original":
                        progress_cb("assembly", 0.85, f"Running slot recompute (mode={_av_mode})...")
                        runner.recompute_slots(
                            tts_wav_dir=tts_wav_dir,
                            av_sync_mode=_av_mode,
                            max_audio_speedup=getattr(cfg, 'max_audio_speedup', 1.30),
                            min_video_speed=getattr(cfg, 'min_video_speed', 0.70),
                            slot_verify_mode=getattr(cfg, 'slot_verify', 'off'),
                        )
                        runner.export_srt(
                            OUTPUTS / job.id / "work" / f"transcript_{req.target_language}_revised.srt",
                            use_revised_timeline=True,
                        )

                    if _use_gs:
                        original_dur = pipeline._get_duration(wav_path) if hasattr(pipeline, '_get_duration') else 0
                        if original_dur > 0:
                            gs_result = runner.compute_global_stretch(
                                tts_wav_dir=tts_wav_dir,
                                original_video_duration=original_dur,
                                audio_speedup=getattr(cfg, 'global_stretch_speedup', 1.25),
                            )
                            progress_cb("assembly", 0.90,
                                        f"Global stretch: {gs_result.video_speed:.2f}x video speed")

        elif pipeline_mode == "hybrid":
            # ═══ HYBRID: Old shell + new core ═══
            # Old: download, extract, ASR (Whisper), TTS, assembly, retry, fallbacks
            # New: DP cue building, glossary, Hindi fitting, QC gates
            # Best of both: proven infrastructure + quality-critical intelligence
            from dubbing.runner import DubbingRunner
            from dubbing import glossary, glossary_builder, cue_builder, qc, fit_hi, format_hi, tts_bridge
            from dubbing.asr_runner import normalize_words
            from dubbing.contracts import Word

            pipeline = Pipeline(cfg, on_progress=progress_cb,
                                cancel_check=job.cancel_event.is_set,
                                pause_event=job.pause_event if req.step_by_step else None)
            job.pipeline_ref = pipeline

            # Step 1-2: Download + Extract (old shell — proven)
            pipeline.download_and_extract()

            # Step 3: ASR (old shell — Whisper/YouTube subs, all options work)
            pipeline._run_transcription()

            # Speakers come from the audio, whatever the text source was.
            if req.multi_speaker:
                _hy_audio = OUTPUTS / job.id / "work" / "audio_raw.wav"
                _hy_genders, _hy_ranges = pipeline._diarize(_hy_audio)
                if _hy_genders and _hy_ranges:
                    pipeline._assign_speaker_to_segments(pipeline.segments, _hy_ranges)
                    pipeline._voice_map = pipeline._assign_voices_to_speakers(_hy_genders)
                else:
                    pipeline.result_warnings.append(
                        "multi_speaker requested but diarization was unavailable: one voice used")

            # ─── NEW CORE TAKES OVER ───
            # Convert old segments to Word objects
            words = []
            for seg in pipeline.segments:
                # Carry the segment's speaker on every word so DP cues never
                # cross a speaker change and TTS can use the speaker's voice.
                _w_spk = seg.get("speaker_id")
                if seg.get("words"):
                    for w in seg["words"]:
                        words.append(Word(
                            text=w.get("word", w.get("text", "")),
                            start=w.get("start", 0), end=w.get("end", 0),
                            speaker=_w_spk, source="whisper",
                        ))
                else:
                    for word_text in seg.get("text", "").split():
                        words.append(Word(
                            text=word_text,
                            start=seg.get("start", 0), end=seg.get("end", 0),
                            speaker=_w_spk, source="whisper",
                        ))
            words = normalize_words(words)

            # Glossary
            glossary_path = OUTPUTS / job.id / "work" / "glossary.json"
            if glossary_path.exists():
                terms = glossary.load_glossary(glossary_path)
            else:
                terms = glossary_builder.extract_terms_from_words(words)
                glossary_builder.save_glossary(terms, glossary_path)

            progress_cb("transcribe", 0.75, f"Glossary: {len(terms)} terms")

            # Tag words + DP cue build
            words = glossary.tag_words(words, terms)
            progress_cb("transcribe", 0.8, "Building DP cues...")
            cues = cue_builder.build_cues(words)
            cues = glossary.tag_cues(cues, terms)
            cues = qc.english_qc(cues)
            issues = qc.count_issues(cues)
            progress_cb("transcribe", 0.9,
                        f"DP cues: {len(cues)} | QC: {issues['pass_rate']:.0%} pass")

            # Convert cues back to pipeline segments for translation
            text_segments = []
            for cue in cues:
                text_segments.append({
                    "start": cue.start, "end": cue.end,
                    "text": cue.text_clean_en,
                    "text_original": cue.text_original,
                    "speaker_id": cue.speaker,
                    "_protected_terms": cue.protected_terms,
                })

            pipeline.segments = text_segments

            # Step 4: Translate (old shell — all 12+ engines, proven)
            progress_cb("translate", 0.0, "Translating with old engine...")
            pipeline._translate_segments(text_segments)
            pipeline.segments = text_segments

            # ─── NEW CORE: Hindi fitting + QC ───
            # BUG FIX: cues and text_segments may have different lengths
            # Use index-based iteration, not zip()
            n_match = min(len(cues), len(text_segments))
            for i in range(n_match):
                cues[i].text_hi_raw = text_segments[i].get("text_translated", "")
                cues[i].text_clean_en = text_segments[i].get("text", "")  # FIX: was text_en_clean (typo)

            cues = fit_hi.fit_cues(cues, terms)
            cues = glossary.validate_hindi(cues, terms)
            cues = format_hi.format_cues(cues)
            cues = qc.pre_tts_qc(cues)

            pre_issues = qc.count_issues(cues)
            progress_cb("translate", 0.95,
                        f"Hindi fit + QC: {pre_issues['pass_rate']:.0%} pass")

            # Write fitted Hindi back to pipeline segments (index-based, not zip)
            for i in range(n_match):
                text_segments[i]["text_translated"] = cues[i].text_hi_fit or cues[i].text_hi_raw

            # Export debug artifacts
            tts_bridge.export_json(cues, OUTPUTS / job.id / "work" / "cues_debug.json")
            tts_bridge.export_csv(cues, OUTPUTS / job.id / "work" / "cues_elevenlabs.csv")

            # Step 5-6: TTS + Assembly (old shell — proven, all engines)
            audio_raw_path = OUTPUTS / job.id / "work" / "audio_raw.wav"
            if not audio_raw_path.exists():
                raise RuntimeError(f"audio_raw.wav not found: {audio_raw_path}")
            pipeline._run_tts_and_assembly(text_segments, audio_raw_path)

        elif pipeline_mode not in ("oneflow", "srtdub"):
            # ═══ CLASSIC MONOLITH PIPELINE ═══
            pipeline = Pipeline(cfg, on_progress=progress_cb,
                                cancel_check=job.cancel_event.is_set,
                                pause_event=job.pause_event if req.step_by_step else None)
            job.pipeline_ref = pipeline

            # ── Transcript upload: skip transcription → translate directly ──
            _transcript_content = getattr(req, "transcript_srt_content", "").strip()
            if _transcript_content:
                _transcript_path = work_dir / "transcript_upload.srt"
                _transcript_path.write_text(_transcript_content, encoding="utf-8")
                _setup_status("Transcript SRT provided — skipping transcription...", 0.85)
                pipeline.run_from_source_srt(_transcript_path)
            else:
                pipeline.run()

        # OneFlow / WordChunk set their own job data — skip pipeline access
        if pipeline_mode not in ("oneflow", "srtdub"):
            job.video_title = pipeline.video_title or "Untitled"
            job.segments = pipeline.segments
            job.qa_score = pipeline.qa_score
            job.speakers = list(getattr(pipeline, "speaker_summary", []) or [])
            job.speaker_warning = getattr(pipeline, "speaker_warning", None)
            # Copy TTS budget metrics (computed by _pretts_word_budget) onto
            # the Job so they show up in the API response and the UI.
            _budget = getattr(pipeline, "_tts_budget", None)
            if _budget:
                job.total_words        = int(_budget.get("total_words", 0))
                job.total_sentences    = int(_budget.get("total_sentences", 0))
                job.avg_words_per_sent = float(_budget.get("avg_words_per_sent", 0.0))
                job.max_seg_words      = int(_budget.get("max_seg_words", 0))
                job.max_sent_words     = int(_budget.get("max_sent_words", 0))

        if req.transcribe_only:
            job.overall_progress = 1.0
            job.state = "waiting_for_srt"
            job.message = "Transcription complete. Download SRT and upload translation."
            job.events.append({"type": "complete", "state": "waiting_for_srt"})
            _store.save(job)
            return

        if not out_path.exists():
            raise RuntimeError("Pipeline finished but output file not found")

        job.result_path = out_path

        # Stash QA report path before work dir is cleaned up
        _qa_src = OUTPUTS / job.id / "work" / "qa_report.txt"
        _qa_report_text = None
        if _qa_src.exists():
            try:
                _qa_report_text = _qa_src.read_text(encoding="utf-8")
            except Exception:
                pass

        # Auto-save to titled folder (deletes work dir)
        try:
            _save_to_titled_folder(job)
        except Exception as save_err:
            print(f"[WARN] Failed to save to titled folder: {save_err}")

        # Save QA report to output folder
        if _qa_report_text and job.saved_folder:
            try:
                (Path(job.saved_folder) / "qa_report.txt").write_text(_qa_report_text, encoding="utf-8")
            except Exception:
                pass

        # Generate YouTube description
        try:
            job.description = _generate_youtube_description(job)
            if job.saved_folder:
                desc_path = Path(job.saved_folder) / "description.txt"
                desc_path.write_text(job.description, encoding="utf-8")
        except Exception as desc_err:
            print(f"[WARN] Failed to generate description: {desc_err}")

        # Send completed translation to hinglish-ai trainer
        try:
            work_dir = OUTPUTS / job.id / "work"
            src_srt = work_dir / "transcript_source.srt"
            tr_srt = work_dir / f"transcript_{req.target_language}.srt"
            if not src_srt.exists():
                # Fallback: look for any cached transcription SRT
                for f in work_dir.glob("transcript_*.srt"):
                    if req.target_language not in f.name:
                        src_srt = f
                        break
            if src_srt.exists() and tr_srt.exists():
                _send_training_data(src_srt, tr_srt, source_lang=req.source_language)
        except Exception:
            pass

        job.overall_progress = 1.0
        job.state = "done"
        qa_msg = f" (QA: {job.qa_score:.0%})" if job.qa_score is not None else ""
        job.message = f"Complete{qa_msg}"
        _apply_legacy_outcome(job, pipeline if pipeline_mode not in ("oneflow", "wordchunk", "srtdub") else None)
        job.events.append({"type": "complete", "state": "done"})
        _store.save(job)

        # Record job metrics to Supabase (fire-and-forget)
        _render_time = time.time() - _t_start
        _pipeline_exists = pipeline_mode not in ("oneflow", "srtdub") and 'pipeline' in locals()
        _segs = (pipeline.segments if _pipeline_exists else job.segments) or []
        # Read manual review queue to count segments that needed review
        _mrq_path = OUTPUTS / job.id / "manual_review_queue.json"
        _mrq_path_saved = Path(job.saved_folder) / "manual_review_queue.json" if job.saved_folder else None
        _manual_review_count = 0
        for _mp in [_mrq_path_saved, _mrq_path]:
            if _mp and _mp.exists():
                try:
                    import json as _json
                    _manual_review_count = len(_json.loads(_mp.read_text(encoding="utf-8")))
                    break
                except Exception:
                    pass
        get_metrics().record_job_complete(job.id, "done", {
            "total_segments": len(_segs),
            "pass_rate_first_try": 1.0 if not _segs else
                max(0.0, (len(_segs) - _manual_review_count) / len(_segs)),
            "manual_review_count": _manual_review_count,
            "total_render_time_s": _render_time,
            "video_title": job.video_title,
        })
        if _segs:
            get_metrics().record_segments(job.id, [
                {
                    "segment_idx": i,
                    "start_time": s.get("start", 0),
                    "end_time": s.get("end", 0),
                    "source_text": s.get("text", ""),
                    "translated_text": s.get("text_translated", ""),
                    "emotion": s.get("emotion", "neutral"),
                }
                for i, s in enumerate(_segs)
            ])

        # Mark this URL as completed so it won't be re-queued on restart
        if job.source_url:
            # Only mark completed if no chain remaining (final language done)
            if not job.chain_languages:
                _mark_url_completed(job.source_url)

        # Chain dubbing: if more languages remain, queue next step
        if job.chain_languages and job.saved_video:
            _queue_chain_next(job)

    except Exception as e:
        import traceback
        err_text = f"[JOB ERROR] {e}\n{traceback.format_exc()}"
        print(err_text, flush=True)
        # Dump full job context + traceback to the per-run crash log
        _crash_dump_job(job, e)
        # Long-segment trace: write whatever we collected before the crash so
        # the user can still see WHERE the crash happened relative to long
        # segments. Best-effort.
        try:
            if pipeline is not None and hasattr(pipeline, "_trace_write_report"):
                pipeline._trace_write_report(job.id)
        except Exception:
            pass
        # Clean up work directory but keep error log in saved folder if available
        try:
            job_dir = OUTPUTS / job.id
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
        except Exception:
            pass
        job.state = "error"
        job.error = str(e)
        job.message = f"Error: {e}"
        job.events.append({"type": "complete", "state": "error", "error": str(e)})
        _store.save(job)
        try:
            get_metrics().record_job_complete(job.id, "error", {"error": str(e)})
        except Exception:
            pass
    finally:
        try:
            _purge_global_caches()
        except Exception:
            pass
        _pipeline_semaphore.release()


def _run_job_split(job: Job, req: JobCreateRequest, voice: str):
    """Split a long video into parts and dub each one separately.
    Called from within _run_job when split_duration > 0."""
    import math as _math

    job_dir = OUTPUTS / job.id
    work_dir = job_dir / "work"
    work_dir.mkdir(exist_ok=True)
    split_dir = work_dir / "splits"
    split_dir.mkdir(exist_ok=True)
    job.speakers = []          # parts append to this; start clean on re-runs
    job.speaker_warning = None

    callback = _make_progress_callback(job)

    # Step 1: Download the video first
    callback("download", 0.0, "Downloading video for splitting...")
    dl_cfg = PipelineConfig(
        source=req.url,
        work_dir=work_dir,
        output_path=job_dir / "dubbed.mp4",
        source_language=req.source_language,
        target_language=req.target_language,
    )
    dl_pipeline = Pipeline(dl_cfg, on_progress=callback, cancel_check=job.cancel_event.is_set)
    job.pipeline_ref = dl_pipeline   # cancel handler can kill in-flight subprocesses
    dl_pipeline._ensure_ffmpeg()
    video_path = dl_pipeline._ingest_source(req.url)
    job.video_title = dl_pipeline.video_title or "Untitled"
    callback("download", 1.0, f"Downloaded: {video_path.name}")

    if job.cancel_event.is_set():
        raise RuntimeError("Job cancelled")

    # Step 2: Split the video
    callback("extract", 0.0, f"Splitting video into {req.split_duration}-min parts...")
    ffmpeg_path = dl_pipeline._ffmpeg
    parts = _split_video(ffmpeg_path, video_path, req.split_duration, split_dir)
    num_parts = len(parts)
    callback("extract", 1.0, f"Split into {num_parts} parts")

    if num_parts <= 1:
        # Video is shorter than split duration — run normally
        callback("extract", 1.0, "Video is shorter than split duration, running as single part...")
        out_path = job_dir / "dubbed.mp4"
        cfg = PipelineConfig(
            source=str(video_path), work_dir=work_dir, output_path=out_path,
            source_language=req.source_language, target_language=req.target_language,
            asr_model=req.asr_model, translation_engine=req.translation_engine,
            tts_voice=voice, tts_rate=req.tts_rate,
            mix_original=req.mix_original, original_volume=req.original_volume,
            use_cosyvoice=req.use_cosyvoice,
            use_chatterbox=req.use_chatterbox,
            use_indic_parler=req.use_indic_parler,
            use_sarvam_bulbul=req.use_sarvam_bulbul,
            use_elevenlabs=req.use_elevenlabs,
            use_google_tts=req.use_google_tts,
            use_coqui_xtts=req.use_coqui_xtts,
            use_fish_speech=req.use_fish_speech,
            use_edge_tts=req.use_edge_tts,
            multi_speaker=req.multi_speaker,
            transcribe_only=req.transcribe_only,
            audio_priority=req.audio_priority,
            audio_untouchable=req.audio_untouchable,
            video_slow_to_match=req.video_slow_to_match,
            post_tts_level=req.post_tts_level,
            audio_quality_mode=req.audio_quality_mode,
            enable_sentence_gap=req.enable_sentence_gap,
            enable_duration_fit=req.enable_duration_fit,
            audio_bitrate=req.audio_bitrate,
            encode_preset=req.encode_preset,
            download_mode=getattr(req, 'download_mode', 'remux'),
            dub_duration=req.dub_duration,
            fast_assemble=req.fast_assemble,
            enable_manual_review=req.enable_manual_review,
            use_whisperx=req.use_whisperx,
            cloud_only=getattr(req, 'cloud_only', False),
            hindi_style=getattr(req, 'hindi_style', 'recap'),
            whisper_gpu_fallback=getattr(req, 'whisper_gpu_fallback', True),
            whisper_fallback_model=getattr(req, 'whisper_fallback_model', 'large-v3'),
            visual_transforms=getattr(req, 'visual_transforms', True),
            vx_hflip=getattr(req, 'vx_hflip', False),
            vx_hue=getattr(req, 'vx_hue', 4.0),
            vx_zoom=getattr(req, 'vx_zoom', 1.04),
            simplify_english=req.simplify_english,
            step_by_step=req.step_by_step,
            enable_tts_verify_retry=req.enable_tts_verify_retry,
            tts_truncation_threshold=getattr(req, 'tts_truncation_threshold', 0.30),
            keep_subject_english=getattr(req, 'keep_subject_english', False),
            tts_word_match_verify=getattr(req, 'tts_word_match_verify', False),
            tts_word_match_tolerance=getattr(req, 'tts_word_match_tolerance', 0.15),
            tts_word_match_model=getattr(req, 'tts_word_match_model', 'auto'),
            tts_word_match_max_segments=getattr(req, 'tts_word_match_max_segments', 1000),
            use_wav2lip=getattr(req, 'use_wav2lip', False),
            long_segment_trace=getattr(req, 'long_segment_trace', True),
            long_segment_threshold_words=getattr(req, 'long_segment_threshold_words', 15),
            tts_no_time_pressure=getattr(req, 'tts_no_time_pressure', True),
            tempo_match=getattr(req, 'tempo_match', False),
            tempo_max_speedup=getattr(req, 'tempo_max_speedup', 1.5),
            tempo_gap_borrow_ms=getattr(req, 'tempo_gap_borrow_ms', 500),
            tts_dynamic_workers=getattr(req, 'tts_dynamic_workers', True),
            tts_dynamic_min=getattr(req, 'tts_dynamic_min', 10),
            tts_dynamic_max=getattr(req, 'tts_dynamic_max', 120),
            tts_dynamic_start=getattr(req, 'tts_dynamic_start', 30),
            tts_rate_mode=getattr(req, 'tts_rate_mode', 'auto'),
            tts_rate_ceiling=getattr(req, 'tts_rate_ceiling', '+25%'),
            tts_rate_target_wpm=getattr(req, 'tts_rate_target_wpm', 130),
            srt_needs_translation=req.srt_needs_translation,
            srt_speaker_genders=getattr(req, 'srt_speaker_genders', None),
            av_sync_mode=getattr(req, 'av_sync_mode', 'original'),
            max_audio_speedup=getattr(req, 'max_audio_speedup', 1.30),
            min_video_speed=getattr(req, 'min_video_speed', 0.70),
            slot_verify=getattr(req, 'slot_verify', 'off'),
            use_global_stretch=getattr(req, 'use_global_stretch', False),
            global_stretch_speedup=getattr(req, 'global_stretch_speedup', 1.25),
            segmenter=getattr(req, 'segmenter', 'dp'),
            segmenter_buffer_pct=getattr(req, 'segmenter_buffer_pct', 0.20),
            max_sentences_per_cue=getattr(req, 'max_sentences_per_cue', 2),
            tts_chunk_words=getattr(req, 'tts_chunk_words', 0),
            gap_mode=getattr(req, 'gap_mode', 'micro'),
        )
        p = Pipeline(cfg, on_progress=callback, cancel_check=job.cancel_event.is_set)
        job.pipeline_ref = p   # so DELETE handler can _kill_all_procs() instantly
        p.video_title = job.video_title
        p.run()
        job.result_path = out_path
        job.segments = p.segments
        job.video_title = p.video_title or job.video_title
        job.qa_score = p.qa_score
        job.speakers = list(getattr(p, "speaker_summary", []) or [])
        job.speaker_warning = getattr(p, "speaker_warning", None)
        job.overall_progress = 1.0
        job.state = "done"
        job.message = "Complete"
        _apply_legacy_outcome(job, p)
        job.events.append({"type": "complete", "state": "done"})
        try:
            _save_to_titled_folder(job)
        except Exception:
            pass
        _store.save(job)
        return

    # Step 3: Process each part
    output_parts = []
    # Titled output folders (sanitized for Windows); parts are saved as they finish.
    base_title = _sanitize_filename(job.video_title or "Untitled")
    saved_parts = []
    saved_srts = []
    # (part_num, result_status, result_warnings) of every part: one part's
    # missing audio or English lines must not vanish behind "Complete".
    part_outcomes: List[tuple] = []
    # One character bank for the whole video: each part's speakers are matched
    # to the characters already met, so a character keeps one voice throughout.
    speaker_bank: Dict[str, Dict] = {}
    for part_idx, part_path in enumerate(parts):
        part_num = part_idx + 1
        part_label = f"Part {part_num}/{num_parts}"

        if job.cancel_event.is_set():
            raise RuntimeError("Job cancelled")

        # Create work dir for this part
        part_work = work_dir / f"part_{part_num:02d}"
        part_work.mkdir(exist_ok=True)
        part_out = job_dir / f"dubbed_part{part_num:02d}.mp4"

        # Progress callback that scales to this part's position in overall progress
        # Parts share transcribe (25%), translate (15%), synthesize (30%), assemble (10%) = 80%
        # Download (15%) + extract (5%) already done = 20%
        part_base = 0.20 + 0.80 * (part_idx / num_parts)
        part_range = 0.80 / num_parts

        def _part_callback(step, progress, message, _base=part_base, _range=part_range, _label=part_label):
            step_w = STEP_WEIGHTS.get(step, 0.1)
            step_idx = STEP_ORDER.index(step) if step in STEP_ORDER else 0
            # Map step progress to overall part progress
            step_offset = sum(STEP_WEIGHTS.get(s, 0) for s in STEP_ORDER[:step_idx])
            overall = _base + _range * (step_offset + step_w * progress) / 0.80
            job.current_step = step
            job.step_progress = progress
            job.overall_progress = min(overall, 0.99)
            job.message = f"[{_label}] {message}"
            job.events.append({
                "step": step,
                "progress": round(progress, 3),
                "overall": round(job.overall_progress, 3),
                "message": f"[{_label}] {message}",
            })
            if len(job.events) > 500:
                job.events = job.events[-500:]

        _part_callback("transcribe", 0.0, f"Starting {part_label}...")

        cfg = PipelineConfig(
            source=str(part_path),
            work_dir=part_work,
            output_path=part_out,
            source_language=req.source_language,
            target_language=req.target_language,
            asr_model=req.asr_model,
            translation_engine=req.translation_engine,
            tts_voice=voice,
            tts_rate=req.tts_rate,
            mix_original=req.mix_original,
            original_volume=req.original_volume,
            use_cosyvoice=req.use_cosyvoice,
            use_chatterbox=req.use_chatterbox,
            use_indic_parler=req.use_indic_parler,
            use_sarvam_bulbul=req.use_sarvam_bulbul,
            use_elevenlabs=req.use_elevenlabs,
            use_google_tts=req.use_google_tts,
            use_coqui_xtts=req.use_coqui_xtts,
            use_fish_speech=req.use_fish_speech,
            use_edge_tts=req.use_edge_tts,
            multi_speaker=req.multi_speaker,
            transcribe_only=req.transcribe_only,
            audio_priority=req.audio_priority,
            audio_untouchable=req.audio_untouchable,
            video_slow_to_match=req.video_slow_to_match,
            post_tts_level=req.post_tts_level,
            audio_quality_mode=req.audio_quality_mode,
            enable_sentence_gap=req.enable_sentence_gap,
            enable_duration_fit=req.enable_duration_fit,
            audio_bitrate=req.audio_bitrate,
            encode_preset=req.encode_preset,
            download_mode=getattr(req, 'download_mode', 'remux'),
            dub_duration=req.dub_duration,
            fast_assemble=req.fast_assemble,
            enable_manual_review=req.enable_manual_review,
            use_whisperx=req.use_whisperx,
            cloud_only=getattr(req, 'cloud_only', False),
            hindi_style=getattr(req, 'hindi_style', 'recap'),
            whisper_gpu_fallback=getattr(req, 'whisper_gpu_fallback', True),
            whisper_fallback_model=getattr(req, 'whisper_fallback_model', 'large-v3'),
            visual_transforms=getattr(req, 'visual_transforms', True),
            vx_hflip=getattr(req, 'vx_hflip', False),
            vx_hue=getattr(req, 'vx_hue', 4.0),
            vx_zoom=getattr(req, 'vx_zoom', 1.04),
            simplify_english=req.simplify_english,
            step_by_step=req.step_by_step,
            enable_tts_verify_retry=req.enable_tts_verify_retry,
            tts_truncation_threshold=getattr(req, 'tts_truncation_threshold', 0.30),
            keep_subject_english=getattr(req, 'keep_subject_english', False),
            tts_word_match_verify=getattr(req, 'tts_word_match_verify', False),
            tts_word_match_tolerance=getattr(req, 'tts_word_match_tolerance', 0.15),
            tts_word_match_model=getattr(req, 'tts_word_match_model', 'auto'),
            tts_word_match_max_segments=getattr(req, 'tts_word_match_max_segments', 1000),
            use_wav2lip=getattr(req, 'use_wav2lip', False),
            long_segment_trace=getattr(req, 'long_segment_trace', True),
            long_segment_threshold_words=getattr(req, 'long_segment_threshold_words', 15),
            tts_no_time_pressure=getattr(req, 'tts_no_time_pressure', True),
            tempo_match=getattr(req, 'tempo_match', False),
            tempo_max_speedup=getattr(req, 'tempo_max_speedup', 1.5),
            tempo_gap_borrow_ms=getattr(req, 'tempo_gap_borrow_ms', 500),
            tts_dynamic_workers=getattr(req, 'tts_dynamic_workers', True),
            tts_dynamic_min=getattr(req, 'tts_dynamic_min', 10),
            tts_dynamic_max=getattr(req, 'tts_dynamic_max', 120),
            tts_dynamic_start=getattr(req, 'tts_dynamic_start', 30),
            tts_rate_mode=getattr(req, 'tts_rate_mode', 'auto'),
            tts_rate_ceiling=getattr(req, 'tts_rate_ceiling', '+25%'),
            tts_rate_target_wpm=getattr(req, 'tts_rate_target_wpm', 130),
            srt_needs_translation=req.srt_needs_translation,
            srt_speaker_genders=getattr(req, 'srt_speaker_genders', None),
            av_sync_mode=getattr(req, 'av_sync_mode', 'original'),
            max_audio_speedup=getattr(req, 'max_audio_speedup', 1.30),
            min_video_speed=getattr(req, 'min_video_speed', 0.70),
            slot_verify=getattr(req, 'slot_verify', 'off'),
            use_global_stretch=getattr(req, 'use_global_stretch', False),
            global_stretch_speedup=getattr(req, 'global_stretch_speedup', 1.25),
            segmenter=getattr(req, 'segmenter', 'dp'),
            segmenter_buffer_pct=getattr(req, 'segmenter_buffer_pct', 0.20),
            max_sentences_per_cue=getattr(req, 'max_sentences_per_cue', 2),
            tts_chunk_words=getattr(req, 'tts_chunk_words', 0),
            gap_mode=getattr(req, 'gap_mode', 'micro'),
        )

        pipeline = Pipeline(cfg, on_progress=_part_callback,
                           cancel_check=job.cancel_event.is_set)
        job.pipeline_ref = pipeline   # cancel handler can kill in-flight subprocesses
        pipeline.video_title = f"{job.video_title} - Part {part_num}"
        pipeline._speaker_bank = speaker_bank
        pipeline.run()
        part_outcomes.append((part_num, getattr(pipeline, "result_status", "completed"),
                              list(getattr(pipeline, "result_warnings", None) or [])))

        # Each part diarizes its own audio; keep every part's speakers.
        job.speakers.extend({**d, "part": part_num}
                            for d in (getattr(pipeline, "speaker_summary", []) or []))
        if getattr(pipeline, "speaker_warning", None):
            job.speaker_warning = f"Part {part_num}: {pipeline.speaker_warning}"

        # Accumulate per-part TTS budget into the Job totals so the UI shows
        # the cumulative count across the whole split job, not just one part.
        _budget = getattr(pipeline, "_tts_budget", None)
        if _budget:
            job.total_words      += int(_budget.get("total_words", 0))
            job.total_sentences  += int(_budget.get("total_sentences", 0))
            _seg_max = int(_budget.get("max_seg_words", 0))
            _sent_max = int(_budget.get("max_sent_words", 0))
            if _seg_max > job.max_seg_words:
                job.max_seg_words = _seg_max
            if _sent_max > job.max_sent_words:
                job.max_sent_words = _sent_max
            # Recompute avg from accumulated totals (more accurate than averaging averages)
            if job.total_sentences > 0:
                job.avg_words_per_sent = round(job.total_words / job.total_sentences, 2)

        if part_out.exists():
            output_parts.append((part_num, part_out))
            print(f"[SPLIT] Part {part_num}/{num_parts} complete: {part_out}", flush=True)
            # Save each finished part NOW: if a later part fails (e.g. Google
            # rate-limits part 5 of 6), the error path must not take hours of
            # already-dubbed parts down with it.
            part_title = f"{base_title} - Part {part_num}"
            dest_dir = SAVED_DIR / part_title
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / f"{part_title}.mp4"
            shutil.copy2(part_out, dest_path)
            saved_parts.append(str(dest_path))
            job.saved_video = job.saved_video or str(dest_path)
            # This part's subtitles: every part writes the same job_dir path,
            # so take it now (moved, so a later part can never ship it again).
            part_srt = job_dir / f"subtitles_{req.target_language}.srt"
            if part_srt.exists():
                srt_dest = dest_dir / f"{part_title}.srt"
                shutil.move(str(part_srt), str(srt_dest))
                saved_srts.append(str(srt_dest))
            else:
                part_outcomes[-1][2].append("no subtitles file was written")
            _store.save(job)
            print(f"[SPLIT] Saved: {dest_path}", flush=True)
        else:
            part_outcomes[-1] = (part_num, "draft_incomplete",
                                 part_outcomes[-1][2] + ["no dubbed video was produced"])

    if not output_parts:
        raise RuntimeError("No parts were produced")

    job.result_path = output_parts[0][1]  # First part for preview
    # One part: its own "<title> - Part N" folder (SAVED_DIR/<title> never exists).
    job.saved_folder = str(Path(saved_parts[0]).parent) if len(output_parts) == 1 else str(SAVED_DIR)
    job.saved_video = saved_parts[0] if saved_parts else None
    job.subtitles_path = saved_srts[0] if saved_srts else None   # first part, like the preview
    job.overall_progress = 1.0
    job.state = "done"
    job.message = f"Complete — {len(output_parts)} parts dubbed!"
    # Every part's honest outcome, labelled by part.
    _apply_outcome(job,
                   "draft_incomplete" if any(s == "draft_incomplete" for _, s, _ in part_outcomes)
                   else "completed",
                   [f"Part {n}: {w}" for n, _, ws in part_outcomes for w in ws])
    job.events.append({"type": "complete", "state": "done",
                       "parts": len(output_parts)})
    _store.save(job)

    if job.source_url:
        _mark_url_completed(job.source_url)

    # Cleanup work directory
    try:
        shutil.rmtree(work_dir, ignore_errors=True)
    except Exception:
        pass


def _queue_chain_next(parent_job: Job):
    """Queue the next language in a dub chain, using the parent's output as input."""
    next_lang = parent_job.chain_languages[0]
    remaining = parent_job.chain_languages[1:]

    print(f"[CHAIN] Job {parent_job.id} done ({parent_job.target_language}). "
          f"Queuing next: {next_lang} (remaining: {remaining})", flush=True)

    job_id = uuid.uuid4().hex[:12]
    # Use the saved video from previous step as input
    input_path = parent_job.saved_video

    # Create request using the output video as source — carry all settings from original
    _orig = parent_job.original_req
    req = JobCreateRequest(
        url=input_path,
        source_language=parent_job.target_language,  # Previous output language
        target_language=next_lang,
        asr_model=_orig.asr_model if _orig else "large-v3",
        translation_engine=_orig.translation_engine if _orig else "auto",
        tts_rate=_orig.tts_rate if _orig else "+0%",
        use_cosyvoice=getattr(_orig, 'use_cosyvoice', False) if _orig else False,
        use_chatterbox=getattr(_orig, 'use_chatterbox', False) if _orig else False,
        use_indic_parler=getattr(_orig, 'use_indic_parler', False) if _orig else False,
        use_sarvam_bulbul=getattr(_orig, 'use_sarvam_bulbul', False) if _orig else False,
        use_elevenlabs=getattr(_orig, 'use_elevenlabs', False) if _orig else False,
        use_google_tts=getattr(_orig, 'use_google_tts', False) if _orig else False,
        use_coqui_xtts=getattr(_orig, 'use_coqui_xtts', False) if _orig else False,
        use_fish_speech=getattr(_orig, 'use_fish_speech', False) if _orig else False,
        use_edge_tts=getattr(_orig, 'use_edge_tts', True) if _orig else True,
        mix_original=getattr(_orig, 'mix_original', False) if _orig else False,
        original_volume=getattr(_orig, 'original_volume', 0.10) if _orig else 0.10,
        multi_speaker=getattr(_orig, 'multi_speaker', False) if _orig else False,
        audio_priority=getattr(_orig, 'audio_priority', True) if _orig else True,
        audio_untouchable=getattr(_orig, 'audio_untouchable', False) if _orig else False,
        video_slow_to_match=getattr(_orig, 'video_slow_to_match', True) if _orig else True,
        post_tts_level=getattr(_orig, 'post_tts_level', 'minimal') if _orig else 'minimal',
        audio_quality_mode=getattr(_orig, 'audio_quality_mode', 'fast') if _orig else 'fast',
        enable_sentence_gap=getattr(_orig, 'enable_sentence_gap', False) if _orig else False,
        enable_duration_fit=getattr(_orig, 'enable_duration_fit', False) if _orig else False,
        audio_bitrate=getattr(_orig, 'audio_bitrate', '192k') if _orig else '192k',
        encode_preset=getattr(_orig, 'encode_preset', 'fast') if _orig else 'fast',
        download_mode=getattr(_orig, 'download_mode', 'remux') if _orig else 'remux',
        dub_duration=getattr(_orig, 'dub_duration', 0) if _orig else 0,
        fast_assemble=getattr(_orig, 'fast_assemble', False) if _orig else False,
        enable_manual_review=getattr(_orig, 'enable_manual_review', False) if _orig else False,
        use_whisperx=getattr(_orig, 'use_whisperx', False) if _orig else False,
        simplify_english=getattr(_orig, 'simplify_english', False) if _orig else False,
        tts_no_time_pressure=getattr(_orig, 'tts_no_time_pressure', True) if _orig else True,
        tempo_match=getattr(_orig, 'tempo_match', False) if _orig else False,
        tempo_max_speedup=getattr(_orig, 'tempo_max_speedup', 1.5) if _orig else 1.5,
        tempo_gap_borrow_ms=getattr(_orig, 'tempo_gap_borrow_ms', 500) if _orig else 500,
        tts_rate_mode=getattr(_orig, 'tts_rate_mode', 'auto') if _orig else 'auto',
        tts_rate_ceiling=getattr(_orig, 'tts_rate_ceiling', '+25%') if _orig else '+25%',
        tts_rate_target_wpm=getattr(_orig, 'tts_rate_target_wpm', 130) if _orig else 130,
        tts_truncation_threshold=getattr(_orig, 'tts_truncation_threshold', 0.30) if _orig else 0.30,
        tts_word_match_verify=getattr(_orig, 'tts_word_match_verify', True) if _orig else True,
        tts_word_match_tolerance=getattr(_orig, 'tts_word_match_tolerance', 0.15) if _orig else 0.15,
        tts_word_match_model=getattr(_orig, 'tts_word_match_model', 'auto') if _orig else 'auto',
        tts_dynamic_workers=getattr(_orig, 'tts_dynamic_workers', True) if _orig else True,
        tts_dynamic_min=getattr(_orig, 'tts_dynamic_min', 10) if _orig else 10,
        tts_dynamic_max=getattr(_orig, 'tts_dynamic_max', 120) if _orig else 120,
        tts_dynamic_start=getattr(_orig, 'tts_dynamic_start', 30) if _orig else 30,
        long_segment_trace=getattr(_orig, 'long_segment_trace', True) if _orig else True,
        long_segment_threshold_words=getattr(_orig, 'long_segment_threshold_words', 15) if _orig else 15,
        keep_subject_english=getattr(_orig, 'keep_subject_english', False) if _orig else False,
        gap_mode=getattr(_orig, 'gap_mode', 'micro') if _orig else 'micro',
        tts_chunk_words=getattr(_orig, 'tts_chunk_words', 0) if _orig else 0,
    )

    job = Job(
        id=job_id,
        source_url=parent_job.source_url,  # Keep original URL for tracking
        target_language=next_lang,
        chain_languages=remaining,
        chain_parent_id=parent_job.id,
        owner_id=getattr(parent_job, "owner_id", None),
    )
    job.original_req = req
    job.video_title = parent_job.video_title  # Carry title forward
    JOBS[job_id] = job
    _store.save(job)

    parent_job.message = f"Complete — next: dubbing to {next_lang.upper()}"

    t = threading.Thread(target=_run_job, args=(job, req), daemon=True)
    t.start()
    job.worker_thread = t


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"status": "ok"}


# ── Translation Glossary API ──────────────────────────────────────────────────
GLOSSARY_PATH = Path(__file__).parent / "translation_glossary.json"

def _load_glossary() -> dict:
    try:
        if GLOSSARY_PATH.exists():
            import json
            data = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))
            return {k: v for k, v in data.items() if not k.startswith("_")}
    except Exception:
        pass
    return {}

def _save_glossary(glossary: dict):
    import json
    data = {"_comment": "Translation Glossary: English word -> Hindi output. Edit freely.", **glossary}
    GLOSSARY_PATH.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")

@app.get("/api/glossary")
def get_glossary():
    return _load_glossary()

@app.post("/api/glossary")
async def add_glossary_entry(request: Request):
    body = await request.json()
    english = body.get("english", "").strip().lower()
    hindi = body.get("hindi", "").strip()
    if not english or not hindi:
        return {"error": "Both 'english' and 'hindi' fields required"}, 400
    glossary = _load_glossary()
    glossary[english] = hindi
    _save_glossary(glossary)
    return {"ok": True, "glossary": glossary}

@app.delete("/api/glossary/{word}")
def delete_glossary_entry(word: str):
    glossary = _load_glossary()
    word_lower = word.strip().lower()
    if word_lower in glossary:
        del glossary[word_lower]
        _save_glossary(glossary)
        return {"ok": True, "glossary": glossary}
    return {"error": f"'{word}' not in glossary"}


@app.get("/api/cache")
def cache_stats():
    """Return content-hash cache statistics (entry counts and disk usage)."""
    import cache as _cache_mod
    return _cache_mod.cache_stats()


@app.delete("/api/cache")
def clear_cache(older_than_days: int = 0):
    """Clear cached ASR/translation/TTS entries.
    older_than_days=0 clears everything; N clears entries not accessed in N days."""
    import cache as _cache_mod
    return _cache_mod.clear_cache(older_than_days)


@app.get("/api/voices")
async def voices(lang: str = "hi") -> Any:
    return await list_voices(lang)


@app.get("/api/cookies/status")
def cookies_status():
    """Verify the YouTube cookies file is present and recognized as a Premium
    subscriber. Returns a JSON status the UI can show to the user.

    Test method: runs `yt-dlp -F --cookies <file> <test_url>` against a known
    public video and looks for "Premium" tags in the output. If any format row
    is marked Premium, the cookies are valid AND the account is Premium.

    Status values:
      - "ok"           — file present, Premium recognized
      - "logged_in"    — file present, recognized as logged-in but not Premium
      - "anonymous"    — file present but YouTube doesn't recognize the session
      - "missing"      — no cookies.txt file in any of the expected locations
      - "error"        — yt-dlp failed for an unrelated reason (network etc.)
    """
    # Find the cookies file using the same logic as Pipeline._find_cookies_file
    cookie_paths = [
        BASE_DIR / "cookies.txt",
        Path.home() / "cookies.txt",
    ]
    cookie_file = None
    for p in cookie_paths:
        if p.exists():
            cookie_file = str(p)
            break

    if not cookie_file:
        return {
            "status": "missing",
            "message": "No cookies.txt found. Save your YouTube cookies to "
                       f"{BASE_DIR / 'cookies.txt'} to enable Premium downloads.",
            "checked_paths": [str(p) for p in cookie_paths],
            "premium": False,
        }

    # Run yt-dlp -F against a known stable test video
    test_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    try:
        # Find yt-dlp on PATH
        ytdlp_exe = shutil.which("yt-dlp") or "yt-dlp"
        result = subprocess.run(
            [ytdlp_exe, "-F", "--cookies", cookie_file,
             "--no-warnings", "--quiet", test_url],
            capture_output=True, text=True, timeout=30,
            encoding="utf-8", errors="replace",
        )
        if result.returncode != 0:
            return {
                "status": "error",
                "message": f"yt-dlp failed: {(result.stderr or '')[:300]}",
                "cookie_file": cookie_file,
                "premium": False,
            }
        out = result.stdout or ""

        # Check for Premium markers in the format list. yt-dlp prints
        # "(Premium)" in the NOTES column for Premium-gated formats.
        is_premium = "Premium" in out

        # Check for "drm" or other login-required indicators
        has_formats = ("mp4" in out.lower()) or ("webm" in out.lower())

        if is_premium:
            return {
                "status": "ok",
                "message": "✅ Cookies recognized as YouTube Premium. Full bandwidth available.",
                "cookie_file": cookie_file,
                "premium": True,
            }
        if has_formats:
            return {
                "status": "logged_in",
                "message": "Cookies work but YouTube doesn't see this account as Premium. "
                           "Verify you exported from a Premium-subscribed browser session.",
                "cookie_file": cookie_file,
                "premium": False,
            }
        return {
            "status": "anonymous",
            "message": "Cookies file present but YouTube treats requests as anonymous. "
                       "The cookies may be expired — re-export from your browser.",
            "cookie_file": cookie_file,
            "premium": False,
        }
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "message": "yt-dlp timed out (>30s). Network or YouTube issue.",
            "cookie_file": cookie_file,
            "premium": False,
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Verification failed: {e}",
            "cookie_file": cookie_file,
            "premium": False,
        }


@app.get("/api/jobs")
def list_jobs(request: Request):
    """Jobs the caller may see, newest first (hosted: only the signed-in account's)."""
    uid = _owner_of(request)
    jobs = sorted([j for j in JOBS.values() if _job_visible(j, uid)],
                  key=lambda j: getattr(j, 'created_at', 0), reverse=True)
    result = []
    for j in jobs:
        try:
            result.append({
                "id": j.id,
                "state": getattr(j, "state", "unknown"),
                "current_step": getattr(j, "current_step", ""),
                "step_progress": getattr(j, "step_progress", 0),
                "overall_progress": getattr(j, "overall_progress", 0),
                "step_times": getattr(j, "step_times", {}),
                "message": getattr(j, "message", ""),
                "error": getattr(j, "error", None),
                "source_url": getattr(j, "source_url", ""),
                "video_title": getattr(j, "video_title", ""),
                "target_language": getattr(j, "target_language", ""),
                "created_at": getattr(j, "created_at", 0),
                "saved_folder": getattr(j, "saved_folder", None),
                "saved_video": getattr(j, "saved_video", None),
                "description": getattr(j, "description", None),
                "qa_score": getattr(j, "qa_score", None),
                "chain_languages": getattr(j, "chain_languages", []),
                "chain_parent_id": getattr(j, "chain_parent_id", None),
                "total_words": getattr(j, "total_words", None),
                "total_sentences": getattr(j, "total_sentences", None),
                "subtitles_path": (str(_job_srt(j)) if getattr(j, "state", "") == "done" and _job_srt(j) else None),
            })
        except Exception:
            # Skip corrupt jobs instead of crashing the entire list
            result.append({"id": getattr(j, "id", "?"), "state": "error",
                           "message": "Job data corrupted", "error": "corrupt"})
    return result


# ── Always-purge end-of-job hook ──────────────────────────────────────────────
# User requested NO REUSE of any cached data. Every successful or failed job
# wipes the global content-hash caches under backend/cache/ so the next job
# starts from scratch. The work_dir under OUTPUTS/<job_id>/ is already wiped
# by _save_to_titled_folder on success, and by the error handler on failure.

def _purge_global_caches() -> int:
    """Wipe backend/cache/{asr,translation,tts}/. Returns bytes freed."""
    cache_root = BASE_DIR / "cache"
    freed = 0
    for sub in ("asr", "translation", "tts"):
        d = cache_root / sub
        if not d.exists():
            continue
        for f in d.glob("*"):
            try:
                if f.is_file():
                    freed += f.stat().st_size
                    f.unlink()
            except OSError:
                pass
    if freed > 0:
        print(f"[CACHE-PURGE] Wiped {freed/1024/1024:.0f} MB of "
              f"backend/cache/ (no-reuse mode)", flush=True)
    return freed


# ── Per-URL disk purge ───────────────────────────────────────────────────────
# Tracks the most recently submitted URL so we can wipe its work artifacts
# (multi-GB) when a different URL is submitted next, keeping disk usage bounded.
_last_submitted_url: Optional[str] = None
_last_url_lock = threading.Lock()


def _purge_url_artifacts(url: str, *, also_caches: bool = False) -> Dict[str, int]:
    """Delete every work artifact tied to a specific source URL.

    Frees the multi-GB intermediate files (raw audio, source.mp4, TTS wavs)
    that the pipeline writes per job. Optionally also wipes the global
    content-hash caches under backend/cache/, but those are usually safe
    to keep across videos because they're SHA-keyed.

    Returns a small dict with bytes/files freed for logging.
    """
    if not url:
        return {"bytes": 0, "dirs": 0, "cache_files": 0}

    freed_bytes = 0
    freed_dirs = 0

    # 1. Find all jobs in JOBS that match this source_url and wipe their
    # work_dir on disk + dubbed_outputs folder + DB row.
    matching_ids = [jid for jid, j in list(JOBS.items())
                    if (j.source_url or "") == url]
    for jid in matching_ids:
        job_dir = OUTPUTS / jid
        if job_dir.exists():
            try:
                # Measure size before delete
                for p in job_dir.rglob("*"):
                    if p.is_file():
                        try:
                            freed_bytes += p.stat().st_size
                        except OSError:
                            pass
                shutil.rmtree(job_dir, ignore_errors=True)
                freed_dirs += 1
            except Exception as e:
                print(f"[PURGE] failed to remove {job_dir}: {e}", flush=True)

        # Drop from in-memory + DB so the UI doesn't show ghost entries
        JOBS.pop(jid, None)
        try:
            _store.delete(jid)
        except Exception:
            pass

    # 2. Optionally clean the global content-hash caches.
    cache_files = 0
    if also_caches:
        cache_root = BASE_DIR / "cache"
        for sub in ("asr", "translation", "tts"):
            d = cache_root / sub
            if not d.exists():
                continue
            for f in d.glob("*"):
                try:
                    if f.is_file():
                        freed_bytes += f.stat().st_size
                        f.unlink()
                        cache_files += 1
                except OSError:
                    pass

    return {"bytes": freed_bytes, "dirs": freed_dirs, "cache_files": cache_files}


def _maybe_purge_previous_url(new_url: str, enabled: bool):
    """Called at the top of create_job. If `enabled` is True and the new URL
    is different from the previously submitted one, purge the prior URL's
    work artifacts (frees multi-GB) before starting the new job."""
    global _last_submitted_url
    if _features.profile() == "hosted":
        return          # one global "last URL" would purge another account's work
    if not enabled:
        # Still update the tracker so a future enable can act on it
        with _last_url_lock:
            _last_submitted_url = new_url
        return

    with _last_url_lock:
        prev = _last_submitted_url
        _last_submitted_url = new_url

    if prev and prev != new_url:
        result = _purge_url_artifacts(prev, also_caches=False)
        if result["bytes"] > 0 or result["dirs"] > 0:
            print(
                f"[PURGE] new URL submitted, cleaned previous: "
                f"{result['dirs']} dirs, "
                f"{result['bytes']/1024/1024:.0f} MB freed "
                f"(prev URL: {prev[:80]})",
                flush=True,
            )


def _cleanup_old_jobs():
    """Remove oldest completed/errored jobs and orphaned work directories."""
    # Clean in-memory jobs exceeding limit
    if len(JOBS) > MAX_JOBS and _features.profile() != "hosted":   # hosted: paid dubs follow the retention policy, never evicted by count
        completed = sorted(
            [(jid, j) for jid, j in list(JOBS.items())
             if j.state in ("done", "error") and j.dialogue_revoice_prev is None],
            key=lambda x: x[1].created_at,
        )
        while len(JOBS) > MAX_JOBS and completed:
            jid, _ = completed.pop(0)
            JOBS.pop(jid, None)
            _store.delete(jid)
            job_dir = OUTPUTS / jid
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)

    # Clean orphaned work dirs on disk (not tracked in JOBS, older than 2 hours)
    if OUTPUTS.exists():
        now = time.time()
        for d in OUTPUTS.iterdir():
            if d.is_dir() and d.name not in JOBS:
                try:
                    age = now - d.stat().st_mtime
                    if age > 7200:  # 2 hours old
                        shutil.rmtree(d, ignore_errors=True)
                        print(f"[CLEANUP] Removed orphaned work dir: {d.name}", flush=True)
                except Exception:
                    pass


@app.post("/api/jobs")
def create_job(req: JobCreateRequest, request: Request):
    """Create a new dubbing job from a YouTube URL."""
    _cleanup_old_jobs()
    url = req.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")
    _refuse_switched_off(req, "url")

    # If user opted in: when the URL changes from the previous submission,
    # delete the prior video's work_dir and saved files (frees multi-GB).
    _maybe_purge_previous_url(url, enabled=getattr(req, "purge_on_new_url", False))

    # Handle dub chain: e.g. ["en", "hi"] means dub to English first, then Hindi
    if req.dub_chain and len(req.dub_chain) >= 2:
        first_lang = req.dub_chain[0]
        remaining = req.dub_chain[1:]
        req.target_language = first_lang
    else:
        remaining = []

    job_id = uuid.uuid4().hex[:12]
    job = Job(
        id=job_id,
        source_url=url,
        target_language=req.target_language,
        chain_languages=remaining,
    )
    job.original_req = req
    job.owner_id = _owner_of(request)
    JOBS[job_id] = job
    _store.save(job)

    t = threading.Thread(target=_run_job, args=(job, req), daemon=True)
    t.start()
    job.worker_thread = t

    return {"id": job_id}


@app.post("/api/jobs/upload")
async def create_job_upload(
    request: Request,
    file: UploadFile = File(...),
    source_language: str = Form("en"),
    target_language: str = Form("hi"),
    asr_model: str = Form("groq-whisper"),
    translation_engine: str = Form("groq"),
    tts_rate: str = Form("+0%"),
    mix_original: str = Form("false"),
    original_volume: float = Form(0.10),
    use_cosyvoice: str = Form("false"),
    use_chatterbox: str = Form("false"),
    use_indic_parler: str = Form("false"),
    use_sarvam_bulbul: str = Form("false"),
    use_elevenlabs: str = Form("false"),
    use_google_tts: str = Form("false"),
    use_coqui_xtts: str = Form("false"),
    use_edge_tts: str = Form("true"),
    multi_speaker: str = Form("false"),
    transcribe_only: str = Form("false"),
    audio_priority: str = Form("true"),
    audio_untouchable: str = Form("false"),
    video_slow_to_match: str = Form("true"),
    post_tts_level: str = Form("minimal"),
    enable_sentence_gap: str = Form("false"),
    enable_duration_fit: str = Form("false"),
    audio_bitrate: str = Form("192k"),
    encode_preset: str = Form("fast"),
    split_duration: int = Form(30),
    dub_duration: int = Form(0),
    fast_assemble: str = Form("false"),
    enable_manual_review: str = Form("false"),
    use_whisperx: str = Form("true"),
    simplify_english: str = Form("false"),
    step_by_step: str = Form("false"),
    voice: str = Form("hi-IN-SwaraNeural"),
    # ── AV Sync Modules ──
    av_sync_mode: str = Form("original"),
    max_audio_speedup: float = Form(1.30),
    min_video_speed: float = Form(0.70),
    slot_verify: str = Form("off"),
    use_global_stretch: str = Form("false"),
    global_stretch_speedup: float = Form(1.25),
    segmenter: str = Form("dp"),
    segmenter_buffer_pct: float = Form(0.20),
    max_sentences_per_cue: int = Form(2),
    tts_chunk_words: int = Form(0),
    gap_mode: str = Form("micro"),
    preset_name: str = Form(""),
    # Pipeline mode + mode-specific fields (SRT Direct)
    pipeline_mode: str = Form("classic"),
    dialogue_preset: str = Form(""),
    dialogue_modules_json: str = Form(""),
    dialogue_review: str = Form("false"),
    dialogue_voice_overrides_json: str = Form(""),
    dialogue_keep_original_audio: str = Form("false"),
    dialogue_english_subtitles: str = Form("true"),
    dialogue_burn_subtitles: str = Form("false"),
    dialogue_container: str = Form("mp4"),
    sd_srt_content: str = Form(""),
    sd_max_stretch: float = Form(20.0),
    # "Upload Transcript (Skip Transcription)": the UI sends it with the file;
    # without this field it was silently dropped and the video transcribed.
    transcript_srt_content: str = Form(""),
):
    """Create a dubbing job from an uploaded video file."""
    _cleanup_old_jobs()
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    job_id = uuid.uuid4().hex[:12]
    job_dir = OUTPUTS / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    work_dir = job_dir / "work"
    work_dir.mkdir(exist_ok=True)

    # Save uploaded file
    ext = Path(file.filename).suffix or ".mp4"
    saved_path = work_dir / f"source{ext}"
    with open(saved_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):  # 1MB chunks
            f.write(chunk)

    # Validate via Pydantic BEFORE adding to JOBS to prevent zombie entries
    def _bool(v) -> bool:
        return str(v).lower() in ("true", "1", "yes")

    try:
        req = JobCreateRequest(
            url=str(saved_path),
            source_language=_english_source(source_language),   # English source lock
            target_language=target_language,
            voice=voice,
            asr_model=asr_model,
            translation_engine=translation_engine,
            tts_rate=tts_rate,
            mix_original=_bool(mix_original),
            original_volume=original_volume,
            use_cosyvoice=_bool(use_cosyvoice), use_chatterbox=_bool(use_chatterbox),
            use_indic_parler=_bool(use_indic_parler),
            use_sarvam_bulbul=_bool(use_sarvam_bulbul),
            use_elevenlabs=_bool(use_elevenlabs),
            use_google_tts=_bool(use_google_tts),
            use_coqui_xtts=_bool(use_coqui_xtts),
            use_fish_speech=False,
            use_edge_tts=_bool(use_edge_tts),
            multi_speaker=_bool(multi_speaker),
            transcribe_only=_bool(transcribe_only),
            audio_priority=_bool(audio_priority),
            audio_untouchable=_bool(audio_untouchable),
            video_slow_to_match=_bool(video_slow_to_match),
            post_tts_level=post_tts_level,
            audio_quality_mode="fast",
            enable_sentence_gap=_bool(enable_sentence_gap),
            enable_duration_fit=_bool(enable_duration_fit),
            audio_bitrate=audio_bitrate,
            encode_preset=encode_preset,
            split_duration=split_duration,
            dub_duration=dub_duration,
            fast_assemble=_bool(fast_assemble),
            enable_manual_review=_bool(enable_manual_review),
            use_whisperx=_bool(use_whisperx),
            simplify_english=_bool(simplify_english),
            step_by_step=_bool(step_by_step),
            srt_needs_translation=_bool(srt_needs_translation) if 'srt_needs_translation' in dir() else False,
            # ── AV Sync Modules ──
            av_sync_mode=av_sync_mode,
            max_audio_speedup=max_audio_speedup,
            min_video_speed=min_video_speed,
            slot_verify=slot_verify,
            use_global_stretch=_bool(use_global_stretch),
            global_stretch_speedup=global_stretch_speedup,
            segmenter=segmenter,
            segmenter_buffer_pct=segmenter_buffer_pct,
            max_sentences_per_cue=max_sentences_per_cue,
            tts_chunk_words=tts_chunk_words,
            gap_mode=gap_mode,
            preset_name=preset_name,
            pipeline_mode=pipeline_mode,
            dialogue_preset=dialogue_preset,
            dialogue_modules_json=dialogue_modules_json,
            dialogue_review=_bool(dialogue_review),
            dialogue_voice_overrides_json=dialogue_voice_overrides_json,
            dialogue_keep_original_audio=_bool(dialogue_keep_original_audio),
            dialogue_english_subtitles=_bool(dialogue_english_subtitles),
            dialogue_burn_subtitles=_bool(dialogue_burn_subtitles),
            dialogue_container=dialogue_container,
            sd_srt_content=sd_srt_content,
            sd_max_stretch=sd_max_stretch,
            transcript_srt_content=transcript_srt_content,
        )
    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        if isinstance(e, ValidationError):   # a bad field value: say which, not a 500
            raise HTTPException(status_code=422, detail=[
                {"loc": list(err.get("loc", ())), "msg": err.get("msg", "")} for err in e.errors()])
        raise

    _refuse_switched_off(req, "upload", cleanup=job_dir)
    job = Job(id=job_id, source_url=f"upload:{file.filename}", target_language=target_language)
    job.original_req = req
    job.owner_id = _owner_of(request)
    JOBS[job_id] = job
    _store.save(job)

    t = threading.Thread(target=_run_job, args=(job, req), daemon=True)
    t.start()
    job.worker_thread = t

    return {"id": job_id}


def _run_job_with_srt(job: Job, req: JobCreateRequest, srt_path: Path):
    """Download/extract the video, then run TTS+assembly from the provided SRT."""
    # ── Apply same overrides as _run_job so behavior is consistent ──
    req.use_edge_tts = True
    req.use_cosyvoice = req.use_chatterbox = req.use_indic_parler = False
    req.use_sarvam_bulbul = req.use_elevenlabs = req.use_google_tts = False
    req.use_coqui_xtts = req.use_fish_speech = False
    # Voice: auto-select per target language (same logic as _run_job)
    _PREFERRED_SRT = {"hi": "hi-IN-MadhurNeural"}
    if not req.voice or req.voice == "hi-IN-SwaraNeural":
        req.voice = _PREFERRED_SRT.get(
            req.target_language,
            DEFAULT_VOICES.get(req.target_language, "hi-IN-MadhurNeural"),
        )
    if getattr(req, 'tts_no_time_pressure', True):
        req.audio_priority = True
        req.enable_duration_fit = False

    job.message = "Waiting in queue..."
    _pipeline_semaphore.acquire()
    try:
        job.state = "running"
        job.message = "Starting (SRT provided, skipping transcription)..."
        _store.save(job)

        if getattr(req, "pipeline_mode", "classic") == "hindi_dialogue":
            # Hindi SRT supplied: translation is skipped, but speakers still come
            # from audio diarization of the original video.
            if getattr(req, "srt_needs_translation", False):
                _run_dialogue_mode(job, req, english_srt=srt_path)
            else:
                _run_dialogue_mode(job, req, translated_srt=srt_path)
            return

        job_dir = OUTPUTS / job.id
        work_dir = job_dir / "work"
        out_path = job_dir / "dubbed.mp4"

        voice = req.voice

        cfg = PipelineConfig(
            source=req.url,
            work_dir=work_dir,
            output_path=out_path,
            source_language=req.source_language,
            target_language=req.target_language,
            asr_model=req.asr_model,
            translation_engine=req.translation_engine,
            tts_voice=voice,
            tts_rate=req.tts_rate,
            mix_original=req.mix_original,
            original_volume=req.original_volume,
            use_cosyvoice=req.use_cosyvoice,
            use_chatterbox=req.use_chatterbox,
            use_indic_parler=req.use_indic_parler,
            use_sarvam_bulbul=req.use_sarvam_bulbul,
            use_elevenlabs=req.use_elevenlabs,
            use_google_tts=req.use_google_tts,
            use_coqui_xtts=req.use_coqui_xtts,
            use_fish_speech=req.use_fish_speech,
            use_edge_tts=req.use_edge_tts,
            multi_speaker=req.multi_speaker,
            transcribe_only=req.transcribe_only,
            audio_priority=req.audio_priority,
            audio_untouchable=req.audio_untouchable,
            video_slow_to_match=req.video_slow_to_match,
            post_tts_level=req.post_tts_level,
            audio_quality_mode=req.audio_quality_mode,
            enable_sentence_gap=req.enable_sentence_gap,
            enable_duration_fit=req.enable_duration_fit,
            audio_bitrate=req.audio_bitrate,
            encode_preset=req.encode_preset,
            download_mode=getattr(req, 'download_mode', 'remux'),
            dub_duration=req.dub_duration,
            fast_assemble=req.fast_assemble,
            enable_manual_review=req.enable_manual_review,
            use_whisperx=req.use_whisperx,
            cloud_only=getattr(req, 'cloud_only', False),
            hindi_style=getattr(req, 'hindi_style', 'recap'),
            whisper_gpu_fallback=getattr(req, 'whisper_gpu_fallback', True),
            whisper_fallback_model=getattr(req, 'whisper_fallback_model', 'large-v3'),
            visual_transforms=getattr(req, 'visual_transforms', True),
            vx_hflip=getattr(req, 'vx_hflip', False),
            vx_hue=getattr(req, 'vx_hue', 4.0),
            vx_zoom=getattr(req, 'vx_zoom', 1.04),
            simplify_english=req.simplify_english,
            step_by_step=req.step_by_step,
            enable_tts_verify_retry=req.enable_tts_verify_retry,
            tts_truncation_threshold=getattr(req, 'tts_truncation_threshold', 0.30),
            keep_subject_english=getattr(req, 'keep_subject_english', False),
            tts_word_match_verify=getattr(req, 'tts_word_match_verify', False),
            tts_word_match_tolerance=getattr(req, 'tts_word_match_tolerance', 0.15),
            tts_word_match_model=getattr(req, 'tts_word_match_model', 'auto'),
            tts_word_match_max_segments=getattr(req, 'tts_word_match_max_segments', 1000),
            use_wav2lip=getattr(req, 'use_wav2lip', False),
            long_segment_trace=getattr(req, 'long_segment_trace', True),
            long_segment_threshold_words=getattr(req, 'long_segment_threshold_words', 15),
            tts_no_time_pressure=getattr(req, 'tts_no_time_pressure', True),
            tempo_match=getattr(req, 'tempo_match', False),
            tempo_max_speedup=getattr(req, 'tempo_max_speedup', 1.5),
            tempo_gap_borrow_ms=getattr(req, 'tempo_gap_borrow_ms', 500),
            tts_dynamic_workers=getattr(req, 'tts_dynamic_workers', True),
            tts_dynamic_min=getattr(req, 'tts_dynamic_min', 10),
            tts_dynamic_max=getattr(req, 'tts_dynamic_max', 120),
            tts_dynamic_start=getattr(req, 'tts_dynamic_start', 30),
            tts_rate_mode=getattr(req, 'tts_rate_mode', 'auto'),
            tts_rate_ceiling=getattr(req, 'tts_rate_ceiling', '+25%'),
            tts_rate_target_wpm=getattr(req, 'tts_rate_target_wpm', 130),
            srt_needs_translation=req.srt_needs_translation,
            srt_speaker_genders=getattr(req, 'srt_speaker_genders', None),
            # ── AV Sync Modules ──
            av_sync_mode=getattr(req, 'av_sync_mode', 'original'),
            max_audio_speedup=getattr(req, 'max_audio_speedup', 1.30),
            min_video_speed=getattr(req, 'min_video_speed', 0.70),
            slot_verify=getattr(req, 'slot_verify', 'off'),
            use_global_stretch=getattr(req, 'use_global_stretch', False),
            global_stretch_speedup=getattr(req, 'global_stretch_speedup', 1.25),
            segmenter=getattr(req, 'segmenter', 'dp'),
            segmenter_buffer_pct=getattr(req, 'segmenter_buffer_pct', 0.20),
            max_sentences_per_cue=getattr(req, 'max_sentences_per_cue', 2),
            tts_chunk_words=getattr(req, 'tts_chunk_words', 0),
            gap_mode=getattr(req, 'gap_mode', 'micro'),
        )

        pipeline = Pipeline(cfg, on_progress=_make_progress_callback(job),
                           cancel_check=job.cancel_event.is_set)
        job.pipeline_ref = pipeline   # cancel handler can kill in-flight subprocesses

        # Step 1-2: Download + extract audio (pipeline handles this)
        pipeline.download_and_extract()

        job.video_title = pipeline.video_title or "Untitled"

        # Check if SRT needs translation (source English) or is already translated
        srt_needs_translation = getattr(req, 'srt_needs_translation', False)
        if srt_needs_translation:
            # English SRT → translate → TTS → assembly
            pipeline.run_from_source_srt(srt_path)
        else:
            # Already translated SRT → TTS + assembly only
            pipeline.run_from_srt(srt_path)

        if not out_path.exists():
            raise RuntimeError("Pipeline finished but output file not found")

        job.result_path = out_path
        job.segments = pipeline.segments
        # SRT speaker labels -> per-speaker voices (or a failure warning)
        job.speakers = list(getattr(pipeline, "speaker_summary", []) or [])
        job.speaker_warning = getattr(pipeline, "speaker_warning", None)

        # Auto-save to titled folder
        try:
            _save_to_titled_folder(job)
        except Exception as save_err:
            print(f"[WARN] Failed to save to titled folder: {save_err}")

        # Generate YouTube description
        try:
            job.description = _generate_youtube_description(job)
            if job.saved_folder:
                desc_path = Path(job.saved_folder) / "description.txt"
                desc_path.write_text(job.description, encoding="utf-8")
        except Exception:
            pass

        # Send SRT pair to hinglish-ai trainer for auto-training
        try:
            work_dir = OUTPUTS / job.id / "work"
            source_srt = work_dir / "transcript_source.srt"
            if source_srt.exists() and srt_path.exists():
                _send_training_data(source_srt, srt_path, source_lang=req.source_language)
        except Exception:
            pass

        job.overall_progress = 1.0
        job.state = "done"
        job.message = "Complete"
        _apply_legacy_outcome(job, pipeline)
        job.events.append({"type": "complete", "state": "done"})
        _store.save(job)

        if job.source_url:
            _mark_url_completed(job.source_url)

    except Exception as e:
        import traceback
        try:
            (OUTPUTS / job.id / "error.log").write_text(
                f"[SRT-JOB ERROR] {e}\n{traceback.format_exc()}", encoding="utf-8"
            )
        except OSError:
            pass
        try:
            job_dir = OUTPUTS / job.id
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
        except Exception:
            pass
        job.state = "error"
        job.error = str(e)
        job.message = f"Error: {e}"
        job.events.append({"type": "complete", "state": "error", "error": str(e)})
        _store.save(job)
    finally:
        try:
            _purge_global_caches()
        except Exception:
            pass
        _pipeline_semaphore.release()


# ── Story -> video (local Wan 2.1 clips + the SRT dub path) ──────────────────
# Weights: breakdown is quick, clip generation is most of the job (minutes per
# 5 s clip on a 12 GB GPU); the SRT dub that follows uses the classic weights,
# so generation must end exactly where "translate" starts there (0.45).
STORY_STEP_WEIGHTS = {"download": 0.05, "extract": 0.40, "transcribe": 0.0,
                      "translate": 0.15, "synthesize": 0.30, "assemble": 0.10}


@app.post("/api/jobs/story")
async def create_job_story(
    request: Request,
    story_file: Optional[UploadFile] = File(None),
    story_text: str = Form(""),
    title: str = Form(""),
    voice: str = Form("hi-IN-MadhurNeural"),
    video_steps: int = Form(20),
    max_scenes: int = Form(0),          # >0: only the first N scenes (a quick test)
):
    """A written story becomes a Hindi short drama: script (LLM) -> clips (local
    Wan 2.1) -> silent video + SRT -> the SRT dub path (voices per character)."""
    if not _features.is_on("input.story"):
        raise HTTPException(status_code=403, detail="Story → video is switched off (Settings → Modules → input.story)")
    _cleanup_old_jobs()
    text = (story_text or "").strip()
    job_id = uuid.uuid4().hex[:12]
    job_dir = OUTPUTS / job_id
    work_dir = job_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    if story_file and story_file.filename:
        ext = Path(story_file.filename).suffix.lower() or ".txt"
        src = work_dir / f"story{ext}"
        with open(src, "wb") as f:
            while chunk := await story_file.read(1024 * 1024):
                f.write(chunk)
        from dubbing.story.breakdown import read_story_file
        try:
            text = read_story_file(src).strip()
        except Exception as e:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"Could not read the story file: {e}")
        title = title or Path(story_file.filename).stem
    if len(text) < 40:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Paste or upload a story (at least a few sentences)")
    (work_dir / "story.txt").write_text(text, encoding="utf-8")
    job = Job(id=job_id, source_url=f"story:{(title or text[:40]).strip()}", target_language="hi")
    job.owner_id = _owner_of(request)
    job.video_title = (title or "").strip() or "Story"
    JOBS[job_id] = job
    _store.save(job)
    t = threading.Thread(target=_run_story_job, args=(job, text, job.video_title, voice, int(video_steps), int(max_scenes)),
                         daemon=True)
    job.worker_thread = t
    t.start()
    return {"id": job_id}


@app.get("/api/jobs/{job_id}/story")
def get_story_script(job_id: str):
    """The generated script (cast, scenes, shots, Hindi lines) of a story job."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    for folder in (OUTPUTS / job_id / "story", Path(job.saved_folder or "") if job.saved_folder else None):
        if folder and (folder / "story.json").exists():
            return json.loads((folder / "story.json").read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail="No script yet")


def _run_story_job(job: Job, text: str, title: str, voice: str, steps: int, max_scenes: int):
    from dubbing.story.breakdown import break_down
    from dubbing.story.generate import WanGenerator
    from dubbing.story.assemble import assemble
    from dubbing.dialogue.translation import default_llm_clients

    job_dir = OUTPUTS / job.id
    story_dir = job_dir / "story"
    story_dir.mkdir(parents=True, exist_ok=True)
    cb = _make_progress_callback(job, STORY_STEP_WEIGHTS)
    job.message = "Waiting in queue..."
    _pipeline_semaphore.acquire()
    gen = None
    try:
        job.state = "running"
        _store.save(job)
        # 1. script
        clients = default_llm_clients(["groq", "gemini", "cerebras"])
        if not clients:
            raise RuntimeError("No LLM available to write the script (set GROQ_API_KEY or GEMINI_API_KEY)")
        story = break_down(text, clients[0], title_hint=title,
                           on_progress=lambda p, m: cb("download", p, m))
        if max_scenes > 0:
            story.scenes = story.scenes[:max_scenes]
        story.save(story_dir / "story.json")
        job.video_title = story.title or title
        if job.cancel_event.is_set():
            raise RuntimeError("Job cancelled by user")
        # 2. clips (local GPU, minutes per clip: the worker reports every step)
        cb("extract", 0.0, f"Loading the video model for {story.total_shots} clips...")
        gen = WanGenerator(story_dir / "clips", steps=steps)
        gen.start(lambda p, m: cb("extract", 0.0, m))
        clips = gen.generate_all(story, lambda p, m: cb("extract", p, m), cancel_check=job.cancel_event.is_set)
        gen.close()
        gen = None
        failed = [c for c in clips if c.error]
        if failed:
            job.status_reasons = [f"{c.scene_id} shot {c.index + 1} not generated: {c.error[:120]}" for c in failed][:50]
        # 3. silent video + SRT
        cb("extract", 1.0, "Joining the clips...")
        out = assemble(story, clips, story_dir, ffmpeg=shutil.which("ffmpeg") or "ffmpeg")
        req = JobCreateRequest(
            url=str(out["video"]), source_language="en", target_language="hi", voice=voice,
            multi_speaker=False, mix_original=False, audio_untouchable=True, post_tts_level="none",
            visual_transforms=False, split_duration=0, pipeline_mode="classic",
            srt_needs_translation=False,
            srt_speaker_genders={c.id: c.gender for c in story.cast})
        job.original_req = req
        job.source_url = f"story:{story.title}"
    except Exception as e:
        if gen is not None:
            gen.close()
        job.state = "error"
        job.error = str(e)
        job.message = f"Error: {e}"
        job.events.append({"type": "complete", "state": "error", "error": str(e)})
        _store.save(job)
        _pipeline_semaphore.release()
        return
    _pipeline_semaphore.release()
    # 4. voices + subtitles + final video (acquires the semaphore itself)
    _run_job_with_srt(job, req, out["srt"])
    if job.state == "done":
        try:
            if job.saved_folder:
                shutil.copy2(story_dir / "story.json", Path(job.saved_folder) / "story.json")
                missing = out.get("missing") or []
                if missing:
                    job.status_reasons = [f"not generated (dark card shown): {m}" for m in missing] + job.status_reasons
                    job.result_status = job.result_status or "completed_with_warnings"
                _store.save(job)
        except Exception:
            pass


@app.post("/api/jobs/with-srt")
async def create_job_with_srt(
    request: Request,
    srt_file: UploadFile = File(...),
    url: str = Form(""),
    video_file: Optional[UploadFile] = File(None),
    source_language: str = Form("en"),
    target_language: str = Form("hi"),
    asr_model: str = Form("groq-whisper"),
    translation_engine: str = Form("groq"),
    tts_rate: str = Form("+0%"),
    mix_original: str = Form("false"),
    original_volume: float = Form(0.10),
    use_cosyvoice: str = Form("false"),
    use_chatterbox: str = Form("false"),
    use_indic_parler: str = Form("false"),
    use_sarvam_bulbul: str = Form("false"),
    use_elevenlabs: str = Form("false"),
    use_google_tts: str = Form("false"),
    use_coqui_xtts: str = Form("false"),
    use_edge_tts: str = Form("true"),
    multi_speaker: str = Form("false"),
    audio_priority: str = Form("true"),
    audio_untouchable: str = Form("false"),
    video_slow_to_match: str = Form("true"),
    post_tts_level: str = Form("minimal"),
    enable_sentence_gap: str = Form("false"),
    enable_duration_fit: str = Form("false"),
    audio_bitrate: str = Form("192k"),
    encode_preset: str = Form("fast"),
    split_duration: int = Form(30),
    dub_duration: int = Form(0),
    fast_assemble: str = Form("false"),
    enable_manual_review: str = Form("false"),
    use_whisperx: str = Form("true"),
    simplify_english: str = Form("false"),
    step_by_step: str = Form("false"),
    srt_needs_translation: str = Form("false"),
    voice: str = Form("hi-IN-SwaraNeural"),
    # ── AV Sync Modules ──
    av_sync_mode: str = Form("original"),
    max_audio_speedup: float = Form(1.30),
    min_video_speed: float = Form(0.70),
    slot_verify: str = Form("off"),
    use_global_stretch: str = Form("false"),
    global_stretch_speedup: float = Form(1.25),
    segmenter: str = Form("dp"),
    segmenter_buffer_pct: float = Form(0.20),
    max_sentences_per_cue: int = Form(2),
    tts_chunk_words: int = Form(0),
    gap_mode: str = Form("micro"),
    preset_name: str = Form(""),
    # Pipeline mode + mode-specific fields (SRT Direct)
    pipeline_mode: str = Form("classic"),
    dialogue_preset: str = Form(""),
    dialogue_modules_json: str = Form(""),
    dialogue_review: str = Form("false"),
    dialogue_voice_overrides_json: str = Form(""),
    dialogue_keep_original_audio: str = Form("false"),
    dialogue_english_subtitles: str = Form("true"),
    dialogue_burn_subtitles: str = Form("false"),
    dialogue_container: str = Form("mp4"),
    sd_srt_content: str = Form(""),
    sd_max_stretch: float = Form(20.0),
    # visual transforms: the UI sends them for every mode; undeclared fields are dropped
    visual_transforms: str = Form("true"),
    vx_hflip: str = Form("false"),
    vx_hue: float = Form(4.0),
    vx_zoom: float = Form(1.04),
):
    """Create a dubbing job from a video (URL or file) + SRT file.
    If srt_needs_translation=true: English SRT → translate → TTS → assembly.
    If srt_needs_translation=false: Already translated SRT → TTS → assembly.
    Skips transcription and translation — goes straight to TTS + assembly."""
    _cleanup_old_jobs()

    if not url and (not video_file or not video_file.filename):
        raise HTTPException(status_code=400, detail="Provide either a URL or a video file")
    if not srt_file.filename:
        raise HTTPException(status_code=400, detail="SRT file is required")

    job_id = uuid.uuid4().hex[:12]
    job_dir = OUTPUTS / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    work_dir = job_dir / "work"
    work_dir.mkdir(exist_ok=True)

    # Determine video source
    source_url = url.strip()
    if video_file and video_file.filename:
        # Save uploaded video
        ext = Path(video_file.filename).suffix or ".mp4"
        saved_video_path = work_dir / f"source{ext}"
        with open(saved_video_path, "wb") as f:
            while chunk := await video_file.read(1024 * 1024):
                f.write(chunk)
        source_url = str(saved_video_path)
        display_source = f"upload:{video_file.filename}"
    else:
        display_source = source_url

    # Save uploaded SRT
    srt_path = work_dir / "translated_upload.srt"
    with open(srt_path, "wb") as f:
        while chunk := await srt_file.read(1024 * 1024):
            f.write(chunk)

    def _bool(v) -> bool:
        return str(v).lower() in ("true", "1", "yes")

    try:
        req = JobCreateRequest(
            url=source_url,
            source_language=_english_source(source_language),   # English source lock
            target_language=target_language,
            voice=voice,
            asr_model=asr_model,
            translation_engine=translation_engine,
            tts_rate=tts_rate,
            mix_original=_bool(mix_original),
            original_volume=original_volume,
            use_cosyvoice=_bool(use_cosyvoice), use_chatterbox=_bool(use_chatterbox),
            use_indic_parler=_bool(use_indic_parler),
            use_sarvam_bulbul=_bool(use_sarvam_bulbul),
            use_elevenlabs=_bool(use_elevenlabs),
            use_google_tts=_bool(use_google_tts),
            use_coqui_xtts=_bool(use_coqui_xtts),
            use_fish_speech=False,
            use_edge_tts=_bool(use_edge_tts),
            multi_speaker=_bool(multi_speaker),
            audio_priority=_bool(audio_priority),
            audio_untouchable=_bool(audio_untouchable),
            video_slow_to_match=_bool(video_slow_to_match),
            post_tts_level=post_tts_level,
            audio_quality_mode="fast",
            enable_sentence_gap=_bool(enable_sentence_gap),
            enable_duration_fit=_bool(enable_duration_fit),
            audio_bitrate=audio_bitrate,
            encode_preset=encode_preset,
            split_duration=split_duration,
            dub_duration=dub_duration,
            fast_assemble=_bool(fast_assemble),
            enable_manual_review=_bool(enable_manual_review),
            use_whisperx=_bool(use_whisperx),
            simplify_english=_bool(simplify_english),
            step_by_step=_bool(step_by_step),
            srt_needs_translation=_bool(srt_needs_translation) if 'srt_needs_translation' in dir() else False,
            # ── AV Sync Modules ──
            av_sync_mode=av_sync_mode,
            max_audio_speedup=max_audio_speedup,
            min_video_speed=min_video_speed,
            slot_verify=slot_verify,
            use_global_stretch=_bool(use_global_stretch),
            global_stretch_speedup=global_stretch_speedup,
            segmenter=segmenter,
            segmenter_buffer_pct=segmenter_buffer_pct,
            max_sentences_per_cue=max_sentences_per_cue,
            tts_chunk_words=tts_chunk_words,
            gap_mode=gap_mode,
            preset_name=preset_name,
            pipeline_mode=pipeline_mode,
            dialogue_preset=dialogue_preset,
            dialogue_modules_json=dialogue_modules_json,
            dialogue_review=_bool(dialogue_review),
            dialogue_voice_overrides_json=dialogue_voice_overrides_json,
            dialogue_keep_original_audio=_bool(dialogue_keep_original_audio),
            dialogue_english_subtitles=_bool(dialogue_english_subtitles),
            dialogue_burn_subtitles=_bool(dialogue_burn_subtitles),
            dialogue_container=dialogue_container,
            sd_srt_content=sd_srt_content,
            sd_max_stretch=sd_max_stretch,
            visual_transforms=_bool(visual_transforms),
            vx_hflip=_bool(vx_hflip),
            vx_hue=vx_hue,
            vx_zoom=vx_zoom,
        )
    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        if isinstance(e, ValidationError):   # a bad field value: say which, not a 500
            raise HTTPException(status_code=422, detail=[
                {"loc": list(err.get("loc", ())), "msg": err.get("msg", "")} for err in e.errors()])
        raise

    _refuse_switched_off(req, ("srt",) if (video_file and video_file.filename) else ("srt", "url"), cleanup=job_dir)
    job = Job(id=job_id, source_url=display_source, target_language=target_language)
    job.original_req = req
    job.owner_id = _owner_of(request)
    JOBS[job_id] = job
    _store.save(job)

    t = threading.Thread(target=_run_job_with_srt, args=(job, req, srt_path), daemon=True)
    t.start()
    job.worker_thread = t

    return {"id": job_id}


def _job_config(job: Job) -> Dict[str, Any]:
    """Extract the config/settings used for this job."""
    try:
        return _job_config_inner(job)
    except Exception:
        return {"error": "Failed to read job config"}

def _job_config_inner(job: Job) -> Dict[str, Any]:
    req = job.original_req
    if not req:
        return {}
    if getattr(req, 'use_coqui_xtts', False) and getattr(req, 'use_edge_tts', False):
        sarvam_on = getattr(req, 'use_sarvam_bulbul', False)
        if sarvam_on:
            tts = "Triple Parallel (XTTS+Sarvam+Edge)"
        else:
            tts = "Dual Parallel (XTTS+Edge)"
    elif getattr(req, 'use_chatterbox', False):
        tts = "Chatterbox"
    elif getattr(req, 'use_sarvam_bulbul', False):
        tts = "Sarvam Bulbul v3"
    elif getattr(req, 'use_indic_parler', False):
        tts = "Indic Parler-TTS"
    elif getattr(req, 'use_elevenlabs', False):
        tts = "ElevenLabs"
    elif getattr(req, 'use_cosyvoice', False):
        tts = "CosyVoice 2"
    elif getattr(req, 'use_coqui_xtts', False):
        tts = "Coqui XTTS"
    elif getattr(req, 'use_google_tts', False):
        tts = "Google TTS"
    else:
        tts = "Edge-TTS"
    engine_labels = {
        "auto":         "Auto",
        "gemma4":       "Gemma 4 (31B)",
        "turbo":        "Turbo (Groq+SambaNova)",
        "gemini":       "Gemini",
        "groq":         "Groq",
        "sambanova":    "SambaNova",
        "google_polish":"Google+LLM Polish",
        "ollama":       "Ollama",
        "google":       "Google Translate",
        "hinglish":     "Hinglish AI",
        "nllb_polish":  "IndicTrans2+",
        "nllb":         "IndicTrans2",
        "chain_dub":    "Chain Dub",
        "seamless":     "SeamlessM4T v2",
    }
    # Show actual transcription source, not just Whisper model
    pipeline_mode = getattr(req, "pipeline_mode", "classic")
    if pipeline_mode == "new":
        _asr = (getattr(req, "asr_model", "parakeet") or "parakeet").lower()
        if _asr == "parakeet":
            asr_label = "Parakeet + Whisper large-v3 + DP Cues"
        else:
            # Whisper-only run at the size the user picked.
            asr_label = f"Whisper {_asr} + DP Cues"
    elif pipeline_mode == "hybrid":
        asr_label = f"Whisper {getattr(req, 'asr_model', 'large-v3')} + DP Cues"
    else:
        asr_label = f"Whisper {getattr(req, 'asr_model', 'large-v3')}"

    return {
        # ── Core labels (always shown) ──
        "asr_model": asr_label,
        "translation_engine": engine_labels.get(getattr(req, "translation_engine", "auto"), "Auto"),
        "tts_engine": tts,
        "tts_rate": getattr(req, "tts_rate", "+0%"),
        "audio_bitrate": getattr(req, "audio_bitrate", "192k"),
        "encode_preset": getattr(req, "encode_preset", "veryfast"),
        "post_tts_level": getattr(req, "post_tts_level", "full"),
        "audio_quality_mode": getattr(req, "audio_quality_mode", "fast"),
        "download_mode": getattr(req, "download_mode", "remux"),
        "split_duration": getattr(req, "split_duration", 30),
        "dub_duration": getattr(req, "dub_duration", 0),
        "pipeline_mode": getattr(req, "pipeline_mode", "classic"),
        "source_language": getattr(req, "source_language", "en"),
        "target_language": getattr(req, "target_language", "hi"),
        "voice": getattr(req, "voice", "hi-IN-SwaraNeural"),
        "original_volume": getattr(req, "original_volume", 0.10),
        # ── Boolean toggles ──
        "audio_priority": getattr(req, "audio_priority", False),
        "audio_untouchable": getattr(req, "audio_untouchable", False),
        "video_slow_to_match": getattr(req, "video_slow_to_match", True),
        "mix_original": getattr(req, "mix_original", False),
        "multi_speaker": getattr(req, "multi_speaker", False),
        "fast_assemble": getattr(req, "fast_assemble", False),
        "enable_sentence_gap": getattr(req, "enable_sentence_gap", True),
        "enable_duration_fit": getattr(req, "enable_duration_fit", True),
        "use_whisperx": getattr(req, "use_whisperx", False),
        "simplify_english": getattr(req, "simplify_english", True),
        "enable_manual_review": getattr(req, "enable_manual_review", True),
        "transcribe_only": getattr(req, "transcribe_only", False),
        "use_sarvam_bulbul": getattr(req, "use_sarvam_bulbul", False),
        "enable_tts_verify_retry": getattr(req, "enable_tts_verify_retry", False),
        "keep_subject_english": getattr(req, "keep_subject_english", False),
        "tts_word_match_verify": getattr(req, "tts_word_match_verify", True),
        "long_segment_trace": getattr(req, "long_segment_trace", True),
        "tts_no_time_pressure": getattr(req, "tts_no_time_pressure", True),
        "tempo_match": getattr(req, "tempo_match", False),
        "tempo_max_speedup": getattr(req, "tempo_max_speedup", 1.5),
        "tempo_gap_borrow_ms": getattr(req, "tempo_gap_borrow_ms", 500),
        "tts_dynamic_workers": getattr(req, "tts_dynamic_workers", True),
        "purge_on_new_url": getattr(req, "purge_on_new_url", False),
        "step_by_step": getattr(req, "step_by_step", False),
        "use_new_pipeline": getattr(req, "use_new_pipeline", False),
        "srt_needs_translation": getattr(req, "srt_needs_translation", False),
        # ── Numeric thresholds ──
        "tts_truncation_threshold": getattr(req, "tts_truncation_threshold", 0.30),
        "tts_word_match_tolerance": getattr(req, "tts_word_match_tolerance", 0.15),
        "tts_word_match_model": getattr(req, "tts_word_match_model", "auto"),
        "long_segment_threshold_words": getattr(req, "long_segment_threshold_words", 15),
        "tts_dynamic_min": getattr(req, "tts_dynamic_min", 10),
        "tts_dynamic_max": getattr(req, "tts_dynamic_max", 120),
        "tts_dynamic_start": getattr(req, "tts_dynamic_start", 30),
        # ── AV Sync Modules ──
        "preset_name": getattr(req, "preset_name", ""),
        "av_sync_mode": getattr(req, "av_sync_mode", "original"),
        "max_audio_speedup": getattr(req, "max_audio_speedup", 1.30),
        "min_video_speed": getattr(req, "min_video_speed", 0.70),
        "slot_verify": getattr(req, "slot_verify", "off"),
        "use_global_stretch": getattr(req, "use_global_stretch", False),
        "global_stretch_speedup": getattr(req, "global_stretch_speedup", 1.25),
        "segmenter": getattr(req, "segmenter", "dp"),
        "segmenter_buffer_pct": getattr(req, "segmenter_buffer_pct", 0.20),
        "max_sentences_per_cue": getattr(req, "max_sentences_per_cue", 2),
        "tts_chunk_words": getattr(req, "tts_chunk_words", 0),
        "gap_mode": getattr(req, "gap_mode", "micro"),
        # ── Hindi dialogue review / outputs ──
        # (output options a re-voice was given win; the container is the one
        # the job's video was actually written in, a module param included)
        "dialogue_review": getattr(req, "dialogue_review", False),
        "dialogue_keep_original_audio": (job.dialogue_output or {}).get(
            "keep_original_audio", getattr(req, "dialogue_keep_original_audio", False)),
        "dialogue_english_subtitles": (job.dialogue_output or {}).get(
            "english_subtitles", getattr(req, "dialogue_english_subtitles", True)),
        "dialogue_burn_subtitles": (job.dialogue_output or {}).get(
            "burn_subtitles", getattr(req, "dialogue_burn_subtitles", False)),
        "dialogue_container": (job.result_path.suffix.lstrip(".").lower()
                               if job.result_path and job.result_path.suffix.lower() in (".mp4", ".mkv")
                               else (job.dialogue_output or {}).get(
                                   "container", getattr(req, "dialogue_container", "mp4"))),
    }


PIPELINE_STEPS = ("download", "extract", "transcribe", "translate", "synthesize", "assemble")


def _skipped_steps(job) -> Dict[str, str]:
    """P07: steps a finished job never ran, each with the reason. Only for a
    done job: while running, a missing step may simply not have started."""
    if job.state != "done":
        return {}
    req = job.original_req
    ran = set((job.step_times or {}).keys())
    src = str(job.source_url or "")
    sd_srt = bool(getattr(req, "sd_srt_content", "") or "")
    en_srt = bool(getattr(req, "transcript_srt_content", "") or "")
    needs_tr = bool(getattr(req, "srt_needs_translation", False))
    out: Dict[str, str] = {}
    for st in PIPELINE_STEPS:
        if st in ran:
            continue
        if st == "download" and not src.startswith(("http://", "https://")):
            out[st] = "Uploaded file: nothing to download"
        elif st == "transcribe" and (sd_srt or en_srt):
            out[st] = "Subtitles were supplied, so speech was not transcribed"
        elif st == "translate" and sd_srt and not needs_tr:
            out[st] = "Hindi subtitles were supplied, so no translation was needed"
        else:
            out[st] = "Not needed for this job"
    return out


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    srt = _job_srt(job)
    return {
        "id": job.id,
        "state": job.state,
        "current_step": job.current_step,
        "step_progress": round(job.step_progress, 3),
        "overall_progress": round(job.overall_progress, 3),
        "step_times": job.step_times,
        "skipped_steps": _skipped_steps(job),
        "delivery_check": (getattr(job, "billing", None) or {}).get("delivery"),
        "message": job.message,
        "error": job.error,
        "source_url": job.source_url,
        "video_title": job.video_title,
        "target_language": job.target_language,
        "created_at": job.created_at,
        "config": _job_config(job),
        "saved_folder": job.saved_folder,
        "saved_video": job.saved_video,
        "files_deleted_at": getattr(job, "files_deleted_at", None),
        "files_expire_at": (None if _features.profile() != "hosted" or job.state not in ("done", "error")
                            or getattr(job, "files_deleted_at", None)
                            else _job_finished_at(job) + retention_hours() * 3600),
        "description": job.description,
        "qa_score": job.qa_score,
        "speakers": getattr(job, "speakers", []),
        "speaker_warning": getattr(job, "speaker_warning", None),
        "chain_languages": job.chain_languages,
        "chain_parent_id": job.chain_parent_id,
        # Word/sentence budget — populated by _pretts_word_budget after TTS finishes
        "total_words":        job.total_words,
        "total_sentences":    job.total_sentences,
        "avg_words_per_sent": job.avg_words_per_sent,
        "max_seg_words":      job.max_seg_words,
        "max_sent_words":     job.max_sent_words,
        "result_status":      job.result_status,
        "status_reasons":     job.status_reasons,
        "report_path":        job.report_path,
        # The file /srt serves (also for jobs saved before subtitles_path existed)
        "subtitles_path":     str(srt) if srt else None,
        # hindi_dialogue: the review packet while the job waits for review
        # (None otherwise), and whether a re-voice can start now.
        "dialogue_review":    job.dialogue_review,
        "dialogue_revoice_ready": _dialogue_revoice_ready(job),
        # a re-voice of this job is queued or running (DELETE stops only it)
        "dialogue_revoice_running": _dialogue_revoice_running(job),
    }


def _dialogue_revoice_running(job: Job) -> bool:
    snap = job.dialogue_revoice_prev
    return bool(snap is not None and not snap.get("restored") and job.state in ("queued", "running"))


def _dialogue_revoice_ready(job: Job) -> bool:
    worker = job.worker_thread
    try:
        return (_is_dialogue_job(job) and job.state in ("done", "error")
                and job.dialogue_revoice_prev is None
                and not (worker is not None and worker.is_alive())
                and not job.cancel_event.is_set() and _dialogue_checkpoint(job).is_file())
    except OSError:
        return False


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str):
    """SSE endpoint for real-time progress updates."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_generator():
        last_index = 0
        sse_start = time.time()
        max_sse_secs = 1440000  # 400h max SSE connection
        while True:
            if time.time() - sse_start > max_sse_secs:
                yield {"data": json.dumps({"type": "complete", "state": "error", "error": "SSE timeout"})}
                return
            # Detect list reset (e.g. resume cleared events) — resync
            if last_index > len(job.events):
                last_index = 0
            if last_index < len(job.events):
                for event in job.events[last_index:]:
                    yield {"data": json.dumps(event)}
                    if event.get("type") == "complete":
                        return
                last_index = len(job.events)
            if job.state in ("done", "error", "waiting_for_srt"):
                if last_index >= len(job.events):
                    yield {"data": json.dumps({"type": "complete", "state": job.state})}
                    return
            await asyncio.sleep(0.5)

    return EventSourceResponse(event_generator())


@app.get("/api/jobs/{job_id}/transcript")
def get_transcript(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    # Prefer live pipeline segments (has latest state during step-by-step review)
    if job.pipeline_ref and job.pipeline_ref.segments:
        return {"segments": job.pipeline_ref.segments}
    return {"segments": job.segments}


class CompareRequest(BaseModel):
    engines: List[str] = []  # e.g. ["groq", "gemini", "google"] — empty = all available
    max_segments: int = 10


@app.post("/api/jobs/{job_id}/compare-translations")
def compare_translations(job_id: str, body: CompareRequest):
    """Run selected translation engines on a sample of segments for comparison.

    Returns: { engines: { engine_label: [{ text, text_translated }] }, available: [...] }
    """
    import copy
    import traceback

    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Get segments from pipeline or job
    segments = []
    if job.pipeline_ref and job.pipeline_ref.segments:
        segments = job.pipeline_ref.segments
    elif job.segments:
        segments = job.segments

    if not segments:
        raise HTTPException(status_code=400, detail="No transcribed segments available")

    # Detect available engines
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    sambanova_key = os.environ.get("SAMBANOVA_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()

    all_engines = {}
    if groq_key:
        all_engines["groq"] = "Groq"
    if sambanova_key:
        all_engines["sambanova"] = "SambaNova"
    if gemini_key:
        all_engines["gemini"] = "Gemini"
    all_engines["google"] = "Google"
    if groq_key or sambanova_key or gemini_key:
        all_engines["google_polish"] = "Google+Polish"
    # IndicTrans2 (raw local meaning model — no LLM key needed, runs on GPU)
    all_engines["nllb"] = "IndicTrans2"
    # IndicTrans2+ (local model + LLM polish — needs at least one LLM key)
    if groq_key or sambanova_key or gemini_key:
        all_engines["nllb_polish"] = "IndicTrans2+"
        all_engines["chain_dub"] = "Chain Dub"
    if groq_key and sambanova_key:
        all_engines["turbo"] = "Turbo"

    # If max_segments=0, just return available engines (no translation)
    if body.max_segments <= 0:
        return {
            "engines": {},
            "segment_count": 0,
            "available": [{"key": k, "label": v} for k, v in all_engines.items()],
        }

    sample = [s for s in segments if s.get("text", "").strip()][:body.max_segments]
    if not sample:
        raise HTTPException(status_code=400, detail="No text segments found")

    # Filter to selected engines (or use all if none specified)
    if body.engines:
        engines_to_run = [(all_engines[k], k) for k in body.engines if k in all_engines]
    else:
        engines_to_run = [(label, key) for key, label in all_engines.items()]

    if not engines_to_run:
        raise HTTPException(status_code=400, detail="No valid engines selected")

    req = job.original_req
    target_lang = req.target_language if req else "hi"
    source_lang = (req.source_language if req and req.source_language != "auto" else "en")

    from pipeline import PipelineConfig, Pipeline

    # Reuse existing work dir so IndicTrans2 model cache works
    work_dir = OUTPUTS / job_id / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    def run_engine(label, engine_key):
        try:
            # Redirect stdout/stderr to a UTF-8 string buffer for this thread
            # This prevents Windows cp1252 crashes when Hindi text is printed
            import sys as _sys, io as _io
            _old_stdout, _old_stderr = _sys.stdout, _sys.stderr
            _sys.stdout = _io.StringIO()
            _sys.stderr = _io.StringIO()
            try:
                cfg = PipelineConfig(
                    source="compare",
                    target_language=target_lang,
                    source_language=source_lang,
                    translation_engine=engine_key,
                    work_dir=work_dir,
                    output_path=work_dir / f"compare_{engine_key}.mp4",
                )
                p = Pipeline(cfg)
                engine_segs = [copy.deepcopy(s) for s in sample]
                for s in engine_segs:
                    s.pop("text_translated", None)

                p._translate_segments(engine_segs)
            finally:
                _sys.stdout, _sys.stderr = _old_stdout, _old_stderr

            return label, [
                {"start": s.get("start", 0), "end": s.get("end", 0), "text": s.get("text", ""),
                 "text_translated": s.get("text_translated", "")}
                for s in engine_segs
            ]
        except Exception as e:
            try:
                traceback.print_exc()
            except Exception:
                pass
            return label, [
                {"start": s.get("start", 0), "end": s.get("end", 0), "text": s.get("text", ""),
                 "text_translated": f"[ERROR: {str(e)[:80]}]"}
                for s in sample
            ]

    from concurrent.futures import ThreadPoolExecutor, as_completed
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(run_engine, label, key): label for label, key in engines_to_run}
            for fut in as_completed(futures):
                label, translated = fut.result()
                results[label] = translated
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Compare failed: {str(e)[:200]}")

    return {
        "engines": results,
        "segment_count": len(sample),
        "available": [{"key": k, "label": v} for k, v in all_engines.items()],
    }


@app.post("/api/jobs/{job_id}/continue")
def continue_job(job_id: str):
    """Resume a step-by-step job after reviewing transcription or translation.
    A paused hindi_dialogue job continues with no further edits."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    with _dialogue_lock:   # the dialogue review POST changes the same state
        from_state = job.state
        if from_state not in ("review_transcription", "review_translation"):
            raise HTTPException(status_code=400, detail=f"Job is not paused for review (state={job.state})")
        job.state = "running"
        job.pause_event.set()  # Unblock the pipeline thread
    return {"status": "resumed", "from_state": from_state}


@app.get("/api/jobs/{job_id}/result")
def get_result(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.state != "done" or not job.result_path:
        raise HTTPException(status_code=409, detail="Job not complete")
    if not job.result_path.exists():
        raise HTTPException(status_code=404, detail="Result file not found (cleaned up)")

    title = _sanitize_filename(job.video_title) if job.video_title else f"dubbed_{job_id}"
    mkv = job.result_path.suffix.lower() == ".mkv"   # hindi_dialogue container option
    return FileResponse(
        path=str(job.result_path),
        media_type="video/x-matroska" if mkv else "video/mp4",
        filename=f"{title} - Dubbed{'.mkv' if mkv else '.mp4'}",
    )


def _job_srt(job: Job) -> Optional[Path]:
    """The subtitle file /srt serves for this job, or None.

    A finished job's SRT lives in its saved folder (classic jobs delete the
    job folder once saved); the job-folder path covers runs in progress,
    and the saved-folder scan covers jobs saved before subtitles_path existed.
    The status payload reports the same file, so the job page offers the
    Subtitles button exactly when this finds one.
    """
    candidates = [Path(job.subtitles_path)] if job.subtitles_path else []
    candidates.append(OUTPUTS / job.id / f"subtitles_{job.target_language}.srt")
    try:   # the job status payload uses this too: a bad drive must not 500 it
        if job.saved_folder and Path(job.saved_folder) != SAVED_DIR and Path(job.saved_folder).is_dir():
            candidates += [p for p in sorted(Path(job.saved_folder).glob("*.srt"))
                           if not p.name.startswith("transcript_")]
        return next((p for p in candidates if p.is_file()), None)
    except OSError:
        return None


# ── Expiring download links (W7: P08, R01) ─────────────────────────────────
LINK_TTL_SECONDS = int(os.environ.get("VOICEDUB_LINK_TTL", "900") or 900)


def _link_key() -> bytes:
    import hashlib as _h, hmac as _hm
    return _hm.new(_accounts._pepper.encode(), b"download-links-v1", _h.sha256).digest()


def _sign_link(job_id: str, kind: str, exp: int) -> str:
    import hashlib as _h, hmac as _hm
    sig = _hm.new(_link_key(), f"{job_id}|{kind}|{exp}".encode(), _h.sha256).hexdigest()[:32]
    return f"{job_id}.{kind}.{exp}.{sig}"


@app.get("/api/jobs/{job_id}/links")
def job_download_links(job_id: str):
    """Short-lived links that work without the sign-in cookie (phones, download
    managers). The caller already passed the ownership gate for this job."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.state != "done" or not job.result_path:
        raise HTTPException(status_code=409, detail="Job not complete")
    exp = int(time.time()) + LINK_TTL_SECONDS
    out = {"expires_at": exp, "video": f"/api/dl/{_sign_link(job_id, 'video', exp)}", "srt": None}
    if _job_srt(job) is not None:
        out["srt"] = f"/api/dl/{_sign_link(job_id, 'srt', exp)}"
    return out


@app.get("/api/dl/{token}")
def download_by_link(token: str):
    import hmac as _hm
    try:
        job_id, kind, exp_s, sig = token.split(".")
        exp = int(exp_s)
    except ValueError:
        raise HTTPException(status_code=404, detail="Link not found")
    if kind not in ("video", "srt") or not _hm.compare_digest(_sign_link(job_id, kind, exp), token):
        raise HTTPException(status_code=404, detail="Link not found")
    if time.time() > exp:
        raise HTTPException(status_code=410, detail="This link expired; open the job again for a new one")
    job = JOBS.get(job_id)
    import storage as _storage
    if job is not None and _storage.configured():
        b = getattr(job, "billing", None) or {}
        if b.get("closed") == "settled" and kind not in (b.get("stored") or {}):
            _submission._store_delivery(job, b)          # retry an earlier upload failure
            _store.save(job)
        key = (b.get("stored") or {}).get(kind)
        if key:
            from fastapi.responses import RedirectResponse
            name = f"dubbed_{job_id}{Path(key).suffix}" if kind == "video" else f"subtitles_{job_id}.srt"
            return RedirectResponse(_storage.presigned(key, name), status_code=302)
    return get_result(job_id) if kind == "video" else get_srt(job_id)


@app.get("/api/jobs/{job_id}/srt")
def get_srt(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    srt_path = _job_srt(job)
    if srt_path is None:
        raise HTTPException(status_code=404, detail="Subtitles not found")

    return FileResponse(
        path=str(srt_path),
        media_type="text/plain",
        filename=f"subtitles_{job_id}.srt",
    )


@app.get("/api/jobs/{job_id}/source-srt")
def get_source_srt(job_id: str):
    """Download the source-language SRT (for manual translation)."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    srt_path = OUTPUTS / job_id / "work" / "transcript_source.srt"
    if not srt_path.exists():
        raise HTTPException(status_code=404, detail="Source SRT not found — run with Transcribe Only first")

    return FileResponse(
        path=str(srt_path),
        media_type="text/plain",
        filename=f"source_{job_id}.srt",
    )


class DialogueResolveRequest(BaseModel):
    preset: str = ""
    overrides: Dict[str, Any] = {}
    source_kind: str = "url"            # "url" | "file"
    files: Dict[str, bool] = {}         # {"english_srt": bool, "hindi_srt": bool}


@app.get("/api/dialogue/modules")
def dialogue_modules(source_kind: str = "url"):
    """Module matrix for the Hindi dialogue profile with availability on this PC."""
    from dubbing.dialogue.modules import describe_matrix
    return describe_matrix(probe=_dialogue_probe(), ctx={"source_kind": source_kind})


@app.get("/api/dialogue/presets")
def dialogue_presets():
    from dubbing.dialogue.modules import PRESETS
    return {"presets": list(PRESETS)}


@app.post("/api/dialogue/resolve")
def dialogue_resolve(body: DialogueResolveRequest):
    """Preview what a preset + overrides becomes on this PC (auto on/off + reasons)."""
    from dubbing.dialogue.modules import DEFAULT_PRESET, resolve
    res = resolve(body.preset or DEFAULT_PRESET, body.overrides,
                  ctx={"source_kind": body.source_kind, "files": body.files},
                  probe=_dialogue_probe())
    return res.to_dict()


@app.get("/api/jobs/{job_id}/report")
def get_dialogue_report(job_id: str, fmt: str = "md"):
    """Quality/coverage report of a hindi_dialogue job (fmt=md|json)."""
    job = JOBS.get(job_id)
    if not job or not job.report_path:
        raise HTTPException(status_code=404, detail="No dialogue report for this job")
    md = Path(job.report_path)
    path = md if fmt == "md" else md.with_name("report.json")
    if not path.exists() and job.saved_folder:
        path = Path(job.saved_folder) / path.name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report file missing")
    # "Open report" must show the report in the browser tab: text/markdown
    # and an attachment disposition both made the browser download it.
    media = "text/plain; charset=utf-8" if fmt == "md" else "application/json"
    return FileResponse(path=str(path), media_type=media, filename=path.name,
                        content_disposition_type="inline")


class DialogueEditsRequest(BaseModel):
    turn_edits: Dict[str, Dict[str, Any]] = {}      # turn_id -> {"hi"?, "speaker_id"?, "delete"?}
    voice_overrides: Dict[str, Dict[str, Any]] = {} # speaker_id -> {"provider","voice","pitch"} | {"category"}
    speaker_merges: Dict[str, str] = {}             # from speaker_id -> into speaker_id


class DialogueRevoiceRequest(DialogueEditsRequest):
    # Output options; None keeps what the job used last.
    keep_original_audio: Optional[bool] = None
    english_subtitles: Optional[bool] = None
    burn_subtitles: Optional[bool] = None
    container: Optional[str] = None                 # "mp4" | "mkv"


def _edits_from(body: Optional[DialogueEditsRequest]) -> Dict[str, Any]:
    raw = {k: getattr(body, k) for k in ("turn_edits", "voice_overrides", "speaker_merges")} if body else {}
    try:
        return _clean_dialogue_edits(raw)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/jobs/{job_id}/dialogue/review")
def get_dialogue_review(job_id: str):
    """The review packet: the live one while the job waits for review, else
    the last run's (job folder, then the saved copy), else the before_voice
    packet of a job stopped before voicing (server restart during the review
    pause). "job_stage" says which one it is."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    from dubbing.dialogue.speaker_review import annotate as _annotate_doubts
    if job.state == "review_translation" and job.dialogue_review is not None:
        return _annotate_doubts(job.dialogue_review)
    candidates = [OUTPUTS / job.id / "dialogue_out" / "review.json"]
    if job.saved_folder:
        candidates.append(Path(job.saved_folder) / "review.json")
    candidates.append(OUTPUTS / job.id / "work" / "review.json")
    for p in candidates:
        try:
            if p.is_file():
                return _annotate_doubts(json.loads(p.read_text(encoding="utf-8")))   # older packets too
        except (OSError, ValueError) as e:
            print(f"[hindi_dialogue] unreadable review packet {p}: {e}", flush=True)
    raise HTTPException(status_code=404, detail="No review for this job")


@app.post("/api/jobs/{job_id}/dialogue/review")
def submit_dialogue_review(job_id: str, body: Optional[DialogueEditsRequest] = None):
    """Store the user's edits and let the paused dialogue job voice them."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    edits = _edits_from(body)
    with _dialogue_lock:
        if (not _is_dialogue_job(job) or job.state != "review_translation"
                or job.dialogue_review is None):
            raise HTTPException(status_code=409,
                                detail=f"Job is not waiting for a dialogue review (state={job.state})")
        job.dialogue_edits = _merge_dialogue_edits(job.dialogue_edits or {}, edits)
        job.state = "running"
        job.message = "Voicing the reviewed lines..."
        job.pause_event.set()            # the job thread's review hook returns the edits
    return {"status": "resumed"}


def _dialogue_srt_inputs(job: Job, req: JobCreateRequest) -> Dict[str, Path]:
    """The SRT a with-srt dialogue job started from (a re-voice passes the same)."""
    srt = OUTPUTS / job.id / "work" / "translated_upload.srt"
    if not srt.is_file():
        return {}
    return ({"english_srt": srt} if getattr(req, "srt_needs_translation", False)
            else {"translated_srt": srt})


def _run_dialogue_revoice(job: Job, req: JobCreateRequest,
                          cancel_event: Optional[threading.Event] = None):
    """Re-voice a finished dialogue job from its own checkpoint (background
    thread, one pipeline at a time like every other job). `cancel_event` is
    this re-voice's own flag: stopping it (DELETE) sets it and gives the job
    a fresh one, so a later re-voice is not born cancelled."""
    cancel = cancel_event or job.cancel_event
    job.message = "Waiting for a pipeline slot..."
    while not _pipeline_semaphore.acquire(timeout=0.5):
        if cancel.is_set():              # stopped while queued: DELETE put the job back
            _end_revoice_unchanged(job, "cancelled")
            return
    try:
        with _dialogue_lock:             # DELETE decides queued-or-running under this lock
            snap = job.dialogue_revoice_prev
            go = not cancel.is_set() and snap is not None and not snap.get("restored")
            if go:
                job.state = "running"
                job.message = "Re-voicing from this job's checkpoint..."
        if not go:
            _end_revoice_unchanged(job, "cancelled")
            return
        _store.save(job)
        _run_dialogue_mode(job, req, resume=True, cancel_event=cancel,
                           **_dialogue_srt_inputs(job, req))
    except Exception as e:
        import traceback
        print(f"[REVOICE ERROR] {e}\n{traceback.format_exc()}", flush=True)
        _crash_dump_job(job, e)
        snap = job.dialogue_revoice_prev
        if snap is not None and snap.get("committing") and not snap.get("restored"):
            # The re-voice had finished (its outputs are in place) but saving
            # them failed: report that on the job as it now is.
            with _dialogue_lock:
                job.dialogue_revoice_prev = None
            job.state = "error"
            job.error = str(e)
            job.message = f"Error: {e}"
            job.events.append({"type": "complete", "state": "error", "error": str(e)})
            _store.save(job)
        else:
            # Nothing changes: the earlier outputs, checkpoint and saved copy stay.
            _recover_revoice_files(job)
            _end_revoice_unchanged(job, "cancelled" if cancel.is_set() else "failed", str(e)[:300])
    finally:
        try:
            _purge_global_caches()
        except Exception:
            pass
        _pipeline_semaphore.release()


@app.post("/api/jobs/{job_id}/dialogue/revoice")
def revoice_dialogue_job(job_id: str, body: Optional[DialogueRevoiceRequest] = None):
    """Run a finished dialogue job again from its own checkpoint with the
    given edits (and every earlier one): translation is reused, voicing,
    fit, verification and mix re-run, outputs and saved copy are replaced."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if _features.profile() == "hosted":
        used = int((job.billing or {}).get("revoices", 0))
        if used >= MAX_REVOICES:
            raise HTTPException(status_code=429, detail=f"This dub has been re-voiced {used} times, the most allowed. "
                                                        "Start a new dub for more changes.")
        job.billing = {**(job.billing or {}), "revoices": used + 1}
        _store.save(job)
    body = body or DialogueRevoiceRequest()
    edits = _edits_from(body)
    container = None
    if body.container is not None:
        container = body.container.strip().lower()
        if container not in ("mp4", "mkv"):
            raise HTTPException(status_code=400, detail="container must be mp4 or mkv")
    with _dialogue_lock:
        worker = job.worker_thread
        if not _is_dialogue_job(job):
            raise HTTPException(status_code=409, detail="Only Hindi dialogue jobs can be re-voiced")
        if job.state not in ("done", "error") or (worker is not None and worker.is_alive()) \
                or job.dialogue_revoice_prev is not None:
            raise HTTPException(status_code=409, detail=f"Job is still running (state={job.state})")
        if job.cancel_event.is_set():
            # Cancel removes the job folder once its worker stops.
            raise HTTPException(status_code=409, detail="A cancelled job cannot be re-voiced")
        if not _dialogue_checkpoint(job).is_file():
            raise HTTPException(status_code=409,
                                detail="This job has no checkpoint to re-voice from; run it again")
        req = job.original_req
        # The job as it is now: a re-voice that does not finish puts it back.
        job.dialogue_revoice_prev = _revoice_snapshot(job)
        # Output options given here replace the job's own, module matrix
        # params included (later re-voices keep them).
        output = dict(job.dialogue_output or {})
        for key in ("keep_original_audio", "english_subtitles", "burn_subtitles"):
            if getattr(body, key) is not None:
                setattr(req, f"dialogue_{key}", bool(getattr(body, key)))
                output[key] = bool(getattr(body, key))
        if container:
            req.dialogue_container = container
            output["container"] = container
        job.dialogue_output = output
        job.dialogue_edits = _merge_dialogue_edits(job.dialogue_edits or {}, edits)
        # A fresh run of the same job: same folders, new outcome.
        job.cancel_event = threading.Event()
        if not isinstance(job.pause_event, threading.Event):
            job.pause_event = threading.Event()
        job.pause_event.clear()
        job.dialogue_review = None
        job.state = "queued"
        job.error = None
        job.message = "Re-voice queued..."
        job.result_status, job.status_reasons = None, []
        job.result_path = job.saved_video = job.subtitles_path = None
        job.current_step, job.step_progress, job.overall_progress = "", 0.0, 0.0
        job.step_times, job._step_start = {}, 0.0
        job.events.clear()   # in place: SSE generators re-sync on the shorter list
        _store.save(job)
        t = threading.Thread(target=_run_dialogue_revoice, args=(job, req, job.cancel_event),
                             daemon=True)
        job.worker_thread = t
        t.start()
    out = {"status": "started"}
    if _features.profile() == "hosted":
        out["revoices_left"] = max(0, MAX_REVOICES - int((job.billing or {}).get("revoices", 0)))
    return out


_CLIP_NAME = re.compile(r"^[A-Za-z0-9_.-]+\.wav$")


@app.get("/api/jobs/{job_id}/dialogue/clip/{name}")
def get_dialogue_clip(job_id: str, name: str):
    """A voiced line or speaker reference of the review (output_dir/clips)."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if not _CLIP_NAME.fullmatch(name):
        raise HTTPException(status_code=400, detail="Invalid clip name")
    dirs = [OUTPUTS / job.id / "dialogue_out" / "clips"]
    if job.saved_folder:
        dirs.append(Path(job.saved_folder) / "clips")
    for d in dirs:
        p = d / name
        try:
            if p.is_file() and p.resolve().parent == d.resolve():
                return FileResponse(path=str(p), media_type="audio/wav", filename=name,
                                    content_disposition_type="inline")
        except OSError:
            continue
    raise HTTPException(status_code=404, detail="Clip not found")


@app.get("/api/dialogue/voices")
def dialogue_voices():
    """Voices a dialogue speaker can be given, per TTS provider (the review
    packet's voice_options shape); paid providers carry "paid": true."""
    return _dialogue_voice_options()


class VoicePreviewRequest(BaseModel):
    provider: str = "edge"
    voice: str
    pitch: Optional[str] = None
    text: str = ""


VOICE_PREVIEW_TEXT = "नमस्ते, यह मेरी आवाज़ है।"


def _pool_slot_ok(provider: str, voice: Any, pitch: Optional[str]) -> bool:
    """(voice, pitch) is a voice a speaker of this job can have been bound to
    with `provider`: any slot of its curated pools, child_like included, and,
    for a provider with pitch but no child pool, a female voice raised to
    +25Hz (SpeakerRegistry.bind_provider's child fallback)."""
    from dubbing.dialogue.contracts import CATEGORY_CHILD, CATEGORY_FEMALE, CATEGORY_MALE
    from dubbing.dialogue.speaker_registry import curated_pools
    from dubbing.hindi_voices import split_slot
    pool = curated_pools().get(provider) or {}
    slots = [split_slot(s) for cat in (CATEGORY_MALE, CATEGORY_FEMALE, CATEGORY_CHILD)
             for s in pool.get(cat) or []]
    if pool.get("supports_pitch") and not pool.get(CATEGORY_CHILD):
        slots += [(split_slot(s)[0], "+25Hz") for s in pool.get(CATEGORY_FEMALE) or []]
    return any(v == voice and (pitch is None or p == pitch) for v, p in slots)


@app.post("/api/dialogue/voice-preview")
def dialogue_voice_preview(body: VoicePreviewRequest, request: Request):
    """A short Hindi sample of one bindable voice, as WAV. Cached per
    (provider, voice, pitch, text); paid providers only with their key set."""
    import hashlib
    from dubbing.dialogue import tts as dialogue_tts
    from dubbing.dialogue.speaker_registry import curated_pools
    prov_name = (body.provider or "edge").strip()
    pitch = (body.pitch or "").strip() or None
    text = (body.text or "").strip() or VOICE_PREVIEW_TEXT
    if _features.profile() == "hosted":
        _signed_in(request)
        text = VOICE_PREVIEW_TEXT          # fixed sample: free text would be free paid TTS
    if len(text) > 300:
        raise HTTPException(status_code=400, detail="Preview text is limited to 300 characters")
    opts = _dialogue_voice_options().get(prov_name)
    if opts is None:
        raise HTTPException(status_code=400, detail=f"Unknown TTS provider {prov_name!r}")
    if not (_voice_option_ok(opts, body.voice, pitch) or _pool_slot_ok(prov_name, body.voice, pitch)):
        raise HTTPException(status_code=400, detail=f"{prov_name} has no voice {body.voice!r}"
                                                    + (f" with pitch {pitch}" if pitch else ""))
    if not opts.get("preview"):
        reason = ("its API key is not set" if opts.get("paid")
                  else "it is a local model (heard in the job only)")
        raise HTTPException(status_code=409, detail=f"No preview for {prov_name}: {reason}")
    key = hashlib.sha1(f"{prov_name}|{body.voice}|{pitch or ''}|{text}".encode("utf-8")).hexdigest()[:20]
    cache = OUTPUTS / "_voice_previews"
    out = cache / f"{prov_name}_{key}.wav"
    if not out.is_file():
        provider = dialogue_tts.PROVIDER_CLASSES[prov_name]()
        if getattr(provider, "paid", False) and not getattr(provider, "key", ""):
            raise HTTPException(status_code=409, detail=f"No preview for {prov_name}: its API key is not set")
        binding = {"voice": body.voice, "pitch": pitch, "rate": "+0%",
                   "model": curated_pools().get(prov_name, {}).get("model", "")}
        cache.mkdir(parents=True, exist_ok=True)
        tmp = cache / f"{out.stem}.{uuid.uuid4().hex[:8]}.tmp.wav"
        try:
            provider.synthesize(text, binding, tmp)
            os.replace(tmp, out)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"{prov_name} could not voice the sample: "
                                                        f"{str(e)[:200]}")
        finally:
            tmp.unlink(missing_ok=True)
            close = getattr(provider, "close", None)
            if close:
                try:
                    close()
                except Exception:
                    pass
    return FileResponse(path=str(out), media_type="audio/wav", filename=out.name,
                        content_disposition_type="inline")


@app.get("/api/jobs/{job_id}/qa")
def get_qa_report(job_id: str):
    """Get the QA report for a job."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Try work dir first, then saved folder
    qa_path = OUTPUTS / job_id / "work" / "qa_report.txt"
    if not qa_path.exists() and job.saved_folder:
        qa_path = Path(job.saved_folder) / "qa_report.txt"
    if not qa_path.exists():
        raise HTTPException(status_code=404, detail="QA report not available")

    report = qa_path.read_text(encoding="utf-8")
    return {"qa_score": job.qa_score, "report": report}


def _run_resume(job: Job):
    """Resume pipeline from uploaded translated SRT in a background thread."""
    job.message = "Waiting in queue..."
    _pipeline_semaphore.acquire()
    try:
        job.state = "running"
        job.message = "Resuming from uploaded SRT..."
        _store.save(job)
        job.events.clear()  # Clear in-place so SSE generators tracking last_index stay consistent

        job_dir = OUTPUTS / job.id
        work_dir = job_dir / "work"
        out_path = job_dir / "dubbed.mp4"
        translated_srt = work_dir / "translated_upload.srt"

        # Restore TTS settings from original request.
        # Apply same hard locks as _run_job for consistency.
        req = job.original_req
        # Voice: auto-select per target language (same as _run_job)
        _PREFERRED_RESUME = {"hi": "hi-IN-MadhurNeural"}
        voice = _PREFERRED_RESUME.get(
            job.target_language,
            DEFAULT_VOICES.get(job.target_language, "hi-IN-MadhurNeural"),
        )
        if req and req.voice and req.voice != "hi-IN-SwaraNeural":
            voice = req.voice  # user explicitly chose — honor it

        # ── Align fallback defaults with JobCreateRequest defaults ──
        # (Fixed 2026-04-12: old defaults were wrong — use_cosyvoice=True,
        # enable_sentence_gap=True, enable_duration_fit=True, etc. all
        # contradicted the actual JobCreateRequest defaults.)
        cfg = PipelineConfig(
            source="resume",
            work_dir=work_dir,
            output_path=out_path,
            source_language=_english_source(req.source_language if req else "en"),
            target_language=job.target_language,
            asr_model=req.asr_model if req else "groq-whisper",
            # Not "google": its free endpoint is IP-blocked on this PC.
            translation_engine=req.translation_engine if req else "groq",
            tts_voice=voice,
            tts_rate=req.tts_rate if req else "+0%",
            use_cosyvoice=False,
            use_chatterbox=False,
            use_indic_parler=False,
            use_sarvam_bulbul=False,
            use_elevenlabs=False,
            use_google_tts=False,
            use_coqui_xtts=False,
            use_fish_speech=False,
            use_edge_tts=True,
            mix_original=req.mix_original if req else False,
            original_volume=req.original_volume if req else 0.10,
            audio_priority=True,
            audio_untouchable=getattr(req, 'audio_untouchable', False) if req else False,
            post_tts_level=getattr(req, 'post_tts_level', 'none') if req else 'none',
            audio_quality_mode=getattr(req, 'audio_quality_mode', 'fast') if req else 'fast',
            enable_sentence_gap=getattr(req, 'enable_sentence_gap', False) if req else False,
            enable_duration_fit=False,
            audio_bitrate=req.audio_bitrate if req else "192k",
            encode_preset=req.encode_preset if req else "veryfast",
            download_mode=getattr(req, 'download_mode', 'remux') if req else 'remux',
            dub_duration=getattr(req, 'dub_duration', 0) if req else 0,
            fast_assemble=req.fast_assemble if req else True,
            multi_speaker=req.multi_speaker if req else False,
            enable_manual_review=req.enable_manual_review if req else True,
            use_whisperx=req.use_whisperx if req else False,
            simplify_english=req.simplify_english if req else True,
            tts_no_time_pressure=getattr(req, 'tts_no_time_pressure', True) if req else True,
            tempo_match=getattr(req, 'tempo_match', False) if req else False,
            tempo_max_speedup=getattr(req, 'tempo_max_speedup', 1.5) if req else 1.5,
            tempo_gap_borrow_ms=getattr(req, 'tempo_gap_borrow_ms', 500) if req else 500,
            tts_rate_mode=getattr(req, 'tts_rate_mode', 'auto') if req else 'auto',
            tts_rate_ceiling=getattr(req, 'tts_rate_ceiling', '+25%') if req else '+25%',
            tts_rate_target_wpm=getattr(req, 'tts_rate_target_wpm', 130) if req else 130,
            tts_truncation_threshold=getattr(req, 'tts_truncation_threshold', 0.30) if req else 0.30,
            tts_word_match_verify=getattr(req, 'tts_word_match_verify', True) if req else True,
            tts_word_match_tolerance=getattr(req, 'tts_word_match_tolerance', 0.15) if req else 0.15,
            tts_word_match_model=getattr(req, 'tts_word_match_model', 'auto') if req else 'auto',
            tts_word_match_max_segments=getattr(req, 'tts_word_match_max_segments', 1000) if req else 1000,
            use_wav2lip=getattr(req, 'use_wav2lip', False) if req else False,
            tts_dynamic_workers=getattr(req, 'tts_dynamic_workers', True) if req else True,
            tts_dynamic_min=getattr(req, 'tts_dynamic_min', 10) if req else 10,
            tts_dynamic_max=getattr(req, 'tts_dynamic_max', 120) if req else 120,
            tts_dynamic_start=getattr(req, 'tts_dynamic_start', 30) if req else 30,
            video_slow_to_match=getattr(req, 'video_slow_to_match', True) if req else True,
            gap_mode=getattr(req, 'gap_mode', 'micro') if req else 'micro',
            tts_chunk_words=getattr(req, 'tts_chunk_words', 0) if req else 0,
            long_segment_trace=getattr(req, 'long_segment_trace', True) if req else True,
            long_segment_threshold_words=getattr(req, 'long_segment_threshold_words', 15) if req else 15,
            enable_tts_verify_retry=getattr(req, 'enable_tts_verify_retry', False) if req else False,
            keep_subject_english=getattr(req, 'keep_subject_english', False) if req else False,
        )

        pipeline = Pipeline(cfg, on_progress=_make_progress_callback(job),
                           cancel_check=job.cancel_event.is_set)
        pipeline.run_from_srt(translated_srt)

        if not out_path.exists():
            raise RuntimeError("Pipeline finished but output file not found")

        job.result_path = out_path
        job.segments = pipeline.segments
        # Overwrite phase-1 (transcribe-only) speakers with what was dubbed
        job.speakers = list(getattr(pipeline, "speaker_summary", []) or [])
        job.speaker_warning = getattr(pipeline, "speaker_warning", None)
        job.video_title = job.video_title or "Untitled"

        # Auto-save to titled folder
        try:
            _save_to_titled_folder(job)
        except Exception:
            pass

        # Generate YouTube description
        try:
            job.description = _generate_youtube_description(job)
            if job.saved_folder:
                desc_path = Path(job.saved_folder) / "description.txt"
                desc_path.write_text(job.description, encoding="utf-8")
        except Exception:
            pass

        job.overall_progress = 1.0
        job.state = "done"
        job.message = "Complete"
        _apply_legacy_outcome(job, pipeline)
        job.events.append({"type": "complete", "state": "done"})
        _store.save(job)

        # Mark this URL as completed so it won't be re-queued on restart
        if job.source_url:
            _mark_url_completed(job.source_url)

    except Exception as e:
        import traceback
        try:
            (OUTPUTS / job.id / "error.log").write_text(
                f"[RESUME ERROR] {e}\n{traceback.format_exc()}", encoding="utf-8"
            )
        except OSError:
            pass
        # Clean up failed job's work directory
        try:
            job_dir = OUTPUTS / job.id
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
        except Exception:
            pass
        job.state = "error"
        job.error = str(e)
        job.message = f"Error: {e}"
        job.events.append({"type": "complete", "state": "error", "error": str(e)})
        _store.save(job)
    finally:
        try:
            _purge_global_caches()
        except Exception:
            pass
        _pipeline_semaphore.release()


@app.post("/api/jobs/{job_id}/resume-with-srt")
async def resume_with_srt(job_id: str, file: UploadFile = File(...)):
    """Upload a translated SRT and resume the pipeline (TTS + assembly)."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.state != "waiting_for_srt":
        raise HTTPException(status_code=409, detail=f"Job is '{job.state}', not waiting for SRT")

    # Transition state immediately to prevent duplicate resume from concurrent requests
    job.state = "running"

    work_dir = OUTPUTS / job_id / "work"
    srt_path = work_dir / "translated_upload.srt"
    try:
        with open(srt_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                f.write(chunk)
    except Exception:
        job.state = "waiting_for_srt"  # Revert so user can retry
        raise

    # Send SRT pair to hinglish-ai trainer (fire-and-forget)
    source_srt = work_dir / "transcript_source.srt"
    if source_srt.exists():
        src_lang = getattr(job.original_req, "source_language", "en") if job.original_req else "en"
        _send_training_data(source_srt, srt_path, source_lang=src_lang)

    t = threading.Thread(target=_run_resume, args=(job,), daemon=True)
    t.start()
    # Cancel's cleanup waits for THIS worker before deleting the job folder
    # (the job's original worker exited when it reached waiting_for_srt).
    job.worker_thread = t

    return {"id": job_id, "state": "running"}


@app.get("/api/jobs/{job_id}/original")
def get_original_video(job_id: str):
    """Serve the original downloaded video for preview."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    work_dir = OUTPUTS / job_id / "work"
    source = work_dir / "source.mp4"
    if not source.exists():
        sources = list(work_dir.glob("source.*"))
        source = sources[0] if sources else None

    if not source or not source.exists():
        raise HTTPException(status_code=404, detail="Original video not found")

    import mimetypes
    mime = mimetypes.guess_type(str(source))[0] or "video/mp4"
    return FileResponse(path=str(source), media_type=mime)


@app.get("/api/jobs/{job_id}/description")
def get_description(job_id: str):
    """Get the YouTube description for a completed job."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "description": job.description or "",
        "video_title": job.video_title,
        "saved_folder": job.saved_folder,
    }


@app.get("/api/outputs")
def list_outputs():
    """List all saved dubbed outputs (titled folders)."""
    outputs = []
    if SAVED_DIR.exists():
        try:
            folders = list(SAVED_DIR.iterdir())
        except OSError:
            return outputs
        for folder in folders:
            try:
                if not folder.is_dir() or folder.name.endswith(".partial"):
                    continue     # (a dialogue copy being written)
                videos = list(folder.glob("*.mp4"))
                desc_file = folder / "description.txt"
                outputs.append({
                    "folder_name": folder.name,
                    "folder_path": str(folder),
                    "video_file": str(videos[0]) if videos else None,
                    "has_description": desc_file.exists(),
                    "has_srt": bool(list(folder.glob("*.srt"))),
                    "created": folder.stat().st_mtime,
                })
            except OSError:
                continue  # folder deleted mid-scan — skip
        outputs.sort(key=lambda x: x.get("created", 0), reverse=True)
    return outputs


class PurgeRequest(BaseModel):
    url: Optional[str] = None  # if given, purge artifacts for THIS URL only
    also_caches: bool = False  # if True, also wipe content-hash caches


@app.post("/api/cache/purge")
def purge_cache(req: PurgeRequest):
    """Manually free disk by removing work artifacts.

    - With `url`: removes all jobs/work_dirs tied to that source URL.
    - Without `url`: removes ALL jobs in error/done state and their work_dirs.
    - With `also_caches=True`: also wipes backend/cache/{asr,translation,tts}/.

    Returns bytes/files freed.
    """
    if req.url:
        result = _purge_url_artifacts(req.url, also_caches=req.also_caches)
        return {
            "status": "ok",
            "scope": "url",
            "url": req.url,
            "freed_mb": round(result["bytes"] / 1024 / 1024, 1),
            "dirs_removed": result["dirs"],
            "cache_files_removed": result["cache_files"],
        }

    # Global purge: remove all completed/errored jobs' work_dirs
    freed = 0
    dirs = 0
    for jid in [jid for jid, j in list(JOBS.items())
                if j.state in ("done", "error")]:
        job_dir = OUTPUTS / jid
        if job_dir.exists():
            try:
                for p in job_dir.rglob("*"):
                    if p.is_file():
                        try:
                            freed += p.stat().st_size
                        except OSError:
                            pass
                shutil.rmtree(job_dir, ignore_errors=True)
                dirs += 1
            except Exception:
                pass

    cache_files = 0
    if req.also_caches:
        cache_root = BASE_DIR / "cache"
        for sub in ("asr", "translation", "tts"):
            d = cache_root / sub
            if not d.exists():
                continue
            for f in d.glob("*"):
                try:
                    if f.is_file():
                        freed += f.stat().st_size
                        f.unlink()
                        cache_files += 1
                except OSError:
                    pass

    return {
        "status": "ok",
        "scope": "all",
        "freed_mb": round(freed / 1024 / 1024, 1),
        "dirs_removed": dirs,
        "cache_files_removed": cache_files,
    }


@app.get("/api/jobs/{job_id}/manual-review")
def get_manual_review_queue(job_id: str):
    """Return segments flagged for manual review for a given job.

    Returns the contents of manual_review_queue.json if it exists.
    Empty list if the job passed QC or manual review is disabled.
    """
    # Look in saved titled folder first, then in work dir
    import json as _json
    locations = []
    if job_id in JOBS and JOBS[job_id].saved_folder:
        locations.append(Path(JOBS[job_id].saved_folder) / "manual_review_queue.json")
    locations.append(OUTPUTS / job_id / "manual_review_queue.json")

    for loc in locations:
        try:
            if loc.exists():
                items = _json.loads(loc.read_text(encoding="utf-8"))
                return {"job_id": job_id, "count": len(items), "items": items}
        except Exception:
            continue
    return {"job_id": job_id, "count": 0, "items": []}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    """Cancel a running job or delete a finished job.

    Cancel flow (running jobs) — RETURNS IMMEDIATELY, no blocking on the API
    thread. The previous version blocked the HTTP request for up to 8 seconds
    waiting for the worker thread, and longer if the worker was wedged in a
    native call (whisper, ffmpeg). The frontend would show "Cancelling..."
    forever and never know if the cancel succeeded.

    New flow:
      1. Signal cancel + kill subprocesses synchronously (fast, ~milliseconds)
      2. Mark state=error in DB synchronously so the UI sees "Cancelled" instantly
      3. Return 200 to the HTTP request
      4. A background thread joins the worker, escalates to thread-level kill
         if the worker is still alive after 5s, and removes the work directory
         once the worker has stopped touching files
    """
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if getattr(job, "billing", None) and job.state == "queued" and _queue().cancel(job_id):
        job.state = "error"
        job.error = "Cancelled before it started"
        _store.save(job)
        _submission.close_billing(job, _ledger, _store.save)
        return {"status": "cancelled"}

    # A re-voice of a finished dialogue job (queued or running): stop only the
    # re-voice. The job keeps its folder, checkpoint, earlier result and saved
    # copy, and is back as it was at once; the worker then puts back the
    # outputs it moved aside. (Asked again while it winds down: same answer.)
    with _dialogue_lock:
        snap = job.dialogue_revoice_prev
        if snap is not None and (snap.get("restored") or job.state in ("queued", "running")):
            if snap.get("restored"):
                return {"status": "revoice_cancelled"}
            if snap.get("committing"):
                raise HTTPException(status_code=409,
                                    detail="The re-voice has finished; its outputs are being saved")
            job.cancel_event.set()
            pipeline = getattr(job, "pipeline_ref", None)
            if pipeline is not None and hasattr(pipeline, "_kill_all_procs"):
                try:
                    pipeline._kill_all_procs()
                except Exception as e:
                    print(f"[CANCEL] _kill_all_procs failed for {job_id}: {e}", flush=True)
            _restore_revoice(job, "cancelled")
            job.cancel_event = threading.Event()   # the worker keeps the one it was given
            _store.save(job)
            return {"status": "revoice_cancelled"}

    # A job paused for review still has a live worker (a hindi_dialogue job
    # holds the pipeline slot and polls the cancel flag while it waits).
    if job.state in ("running", "queued", "review_transcription", "review_translation"):
        # ── Phase 1 (synchronous, fast): signal + mark cancelled ──
        # Signal cancellation so the pipeline's _check_cancelled() raises at
        # its next checkpoint
        job.cancel_event.set()

        # Kill in-flight subprocesses (yt-dlp, ffmpeg, ...) immediately.
        # Without this, the worker thread blocks inside subprocess.wait() for
        # the entire duration of the current child process.
        pipeline = getattr(job, "pipeline_ref", None)
        if pipeline is not None and hasattr(pipeline, "_kill_all_procs"):
            try:
                pipeline._kill_all_procs()
            except Exception as e:
                print(f"[CANCEL] _kill_all_procs failed for {job_id}: {e}", flush=True)

        # Mark cancelled in the DB IMMEDIATELY so the UI updates on next poll.
        # The actual worker thread shutdown happens asynchronously below.
        job.state = "error"
        job.error = "Cancelled by user"
        job.message = "Cancelled"
        job.events.append({"type": "complete", "state": "error", "error": "Cancelled by user"})
        try:
            _store.save(job)
        except Exception as e:
            print(f"[CANCEL] _store.save failed for {job_id}: {e}", flush=True)

        # ── Phase 2 (background): join worker + cleanup work dir ──
        # Spawn a daemon thread so the HTTP DELETE returns immediately.
        # Without this the API stalls until the worker actually exits, which
        # on a wedged native call (CUDA hang, ffmpeg input lock) can be minutes.
        def _async_cleanup():
            worker = getattr(job, "worker_thread", None)
            if worker is not None and worker.is_alive():
                try:
                    # Generous join — most cancels complete in <1s after
                    # _kill_all_procs returns. If the worker is still alive
                    # after 30s it's stuck in a native call we can't reach.
                    worker.join(timeout=30.0)
                except Exception as e:
                    print(f"[CANCEL] join failed for {job_id}: {e}", flush=True)
                if worker.is_alive():
                    # Never delete files under a live worker: it would fail in
                    # confusing ways or re-create half the folder. This daemon
                    # thread waits for it instead; if it never exits, the folder
                    # goes when the job is deleted or pruned.
                    print(f"[CANCEL] Worker thread for {job_id} did not exit in 30s — "
                          f"keeping {OUTPUTS / job_id} until it does", flush=True)
                    worker.join()

            # Remove the work directory now that no worker is using it.
            job_dir = OUTPUTS / job_id
            if job_dir.exists():
                try:
                    shutil.rmtree(job_dir, ignore_errors=False)
                except Exception as e:
                    print(f"[CANCEL] rmtree {job_dir} failed: {e} — "
                          f"retrying with ignore_errors", flush=True)
                    shutil.rmtree(job_dir, ignore_errors=True)
            print(f"[CANCEL] Async cleanup complete for {job_id}", flush=True)

        threading.Thread(target=_async_cleanup, daemon=True,
                         name=f"cancel-cleanup-{job_id[:8]}").start()

        return {"status": "cancelled"}

    # Not running — just a plain delete of a finished/failed job entry
    JOBS.pop(job_id, None)
    _store.delete(job_id)

    job_dir = OUTPUTS / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)

    return {"status": "deleted"}


# ── Saved Links (persistent) ─────────────────────────────────────────────────

LINKS_FILE = STATE_DIR / "saved_links.json"
COMPLETED_FILE = STATE_DIR / "completed_urls.json"
_links_lock = threading.Lock()


def _load_links() -> List[Dict]:
    if LINKS_FILE.exists():
        try:
            return json.loads(LINKS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _save_links(links: List[Dict]):
    LINKS_FILE.write_text(json.dumps(links, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_completed_urls() -> List[str]:
    if COMPLETED_FILE.exists():
        try:
            return json.loads(COMPLETED_FILE.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[WARN] Failed to load completed URLs: {e}", flush=True)
    return []


def _mark_url_completed(url: str):
    """Add a URL to the completed list (persisted to disk)."""
    with _links_lock:
        try:
            urls = _load_completed_urls()
            if url not in urls:
                urls.append(url)
                COMPLETED_FILE.write_text(json.dumps(urls, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            print(f"[WARN] Failed to mark URL completed: {e}", flush=True)


def _fetch_yt_title(url: str) -> str:
    """Fetch YouTube video title via yt-dlp. Returns empty string on failure."""
    try:
        ytdlp = shutil.which("yt-dlp")
        if not ytdlp:
            return ""
        cmd = [ytdlp]
        node = shutil.which("node")
        if node:
            cmd += ["--js-runtimes", f"node:{node}"]
        cmd += ["--dump-single-json", "--no-download", url]
        r = subprocess.run(cmd, capture_output=True, timeout=30)
        if r.returncode == 0 and r.stdout:
            data = json.loads(r.stdout.decode("utf-8", errors="replace"))
            title = data.get("title", "")
            # Sanitize: remove filesystem-unsafe chars
            return re.sub(r'[\\/:*?"<>|]', '', title).strip()
    except Exception:
        pass
    return ""


def _bg_fetch_title(link_id: str, url: str):
    """Background thread: fetch title and update the link in saved_links.json."""
    title = _fetch_yt_title(url)
    if not title:
        return
    with _links_lock:
        links = _load_links()
        for link in links:
            if link["id"] == link_id:
                link["title"] = title
                break
        _save_links(links)


@app.get("/api/links")
def get_links(request: Request):
    links = _load_links()
    completed = set(_load_completed_urls())
    # P08: a link's count is its delivered versions (finished jobs the caller can see)
    uid = _owner_of(request)
    delivered: Dict[str, int] = {}
    for j in list(JOBS.values()):
        if j.state == "done" and _job_visible(j, uid) and j.source_url:
            delivered[j.source_url] = delivered.get(j.source_url, 0) + 1
    for link in links:
        link["delivered"] = delivered.get(link["url"], 0)
        link["completed"] = link["url"] in completed or link["delivered"] > 0
    return links


class LinkAdd(BaseModel):
    url: str
    title: Optional[str] = None
    preset: Optional[Dict] = None


@app.post("/api/links")
def add_link(req: LinkAdd):
    with _links_lock:
        links = _load_links()
        # Deduplicate by URL — but update preset if provided
        for l in links:
            if l["url"] == req.url:
                if req.preset:
                    l["preset"] = req.preset
                    _save_links(links)
                return {"status": "exists", "links": links}
        link_id = uuid.uuid4().hex[:12]
        links.append({
            "id": link_id,
            "url": req.url,
            "title": req.title or "",
            "added_at": time.time(),
            "preset": req.preset or {},
        })
        _save_links(links)
    # Fetch title in background if not provided
    if not req.title:
        threading.Thread(target=_bg_fetch_title, args=(link_id, req.url), daemon=True).start()
    return {"status": "added", "links": links}


class LinkPresetUpdate(BaseModel):
    preset: Dict


@app.patch("/api/links/{link_id}")
def update_link_preset(link_id: str, req: LinkPresetUpdate):
    with _links_lock:
        links = _load_links()
        for l in links:
            if l["id"] == link_id:
                l["preset"] = req.preset
                _save_links(links)
                return {"status": "updated", "links": links}
    raise HTTPException(status_code=404, detail="Link not found")


@app.delete("/api/links/{link_id}")
def delete_link(link_id: str):
    with _links_lock:
        links = _load_links()
        links = [l for l in links if l["id"] != link_id]
        _save_links(links)
    return {"status": "deleted", "links": links}


# ════════════════════════════════════════════════════════════════════════
# PRESETS — named pipeline configurations (max 3)
# ════════════════════════════════════════════════════════════════════════
from dubbing.presets import (
    save_preset as _save_preset,
    load_preset as _load_preset,
    list_presets as _list_presets,
    delete_preset as _delete_preset,
)
from dubbing.builtin_presets import (
    list_builtin_presets as _list_builtin_presets,
    get_builtin_preset as _get_builtin_preset,
)

@app.get("/api/presets")
def get_presets():
    """List all saved presets (name + slug, plus `blocked` when it uses a switched-off module)."""
    out = []
    for p in _list_presets(WORK_ROOT):
        try:
            data = _load_preset(WORK_ROOT, p["slug"]) or {}
        except (ValueError, OSError):
            data = {}
        out.append({**p, "blocked": _features.job_refusal(data.get("settings") or {})})
    return {"presets": out}


@app.get("/api/presets/builtin")
def get_builtin_presets_list():
    """List built-in read-only quality presets (with `blocked` like /api/presets)."""
    out = []
    for p in _list_builtin_presets():
        data = _get_builtin_preset(p["slug"]) or {}
        out.append({**p, "blocked": _features.job_refusal(data.get("settings") or {})})
    return {"presets": out}


@app.get("/api/presets/builtin/{slug}")
def get_builtin_preset_detail(slug: str):
    """Load a built-in preset's full settings by slug."""
    data = _get_builtin_preset(slug)
    if not data:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=404, content={"error": f"Built-in preset '{slug}' not found"})
    return data

@app.get("/api/presets/{slug}")
def get_preset(slug: str):
    """Load a preset's full settings by slug."""
    try:
        data = _load_preset(WORK_ROOT, slug)
    except (ValueError, OSError) as e:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=400, content={"error": str(e)})
    if not data:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=404, content={"error": f"Preset '{slug}' not found"})
    return data

@app.post("/api/presets")
def create_preset(body: dict = Body(...)):
    """Save a named preset. Body: { name: string, settings: {...} }"""
    name = body.get("name", "").strip()
    settings = body.get("settings", {})
    if not name:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=400, content={"error": "Preset name is required"})
    try:
        result = _save_preset(WORK_ROOT, name, settings)
        return result
    except ValueError as e:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=400, content={"error": str(e)})

@app.delete("/api/presets/{slug}")
def remove_preset(slug: str):
    deleted = _delete_preset(WORK_ROOT, slug)
    if not deleted:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=404, content={"error": f"Preset '{slug}' not found"})
    return {"status": "deleted", "slug": slug}


def _refresh_ytdlp() -> None:
    """Keep yt-dlp fresh. YouTube breaks old yt-dlp builds every few weeks:
    on 2026-10-01 yt-dlp 2026.03.17 got HTTP 403 on every video until it was
    updated together with yt-dlp-ejs (the "[default]" extra; it solves
    YouTube's JS challenges with the Node runtime we pass via --js-runtimes).
    Runs at startup in the background, at most once every
    YTDLP_CHECK_EVERY_DAYS (stamp file), asking pip for the newest
    "yt-dlp[default]". Never fatal (offline is fine)."""
    YTDLP_CHECK_EVERY_DAYS = 3
    stamp = Path(__file__).resolve().parent / "cache" / ".ytdlp_last_check"
    try:
        from importlib.metadata import version as _version
        if stamp.exists() and time.time() - stamp.stat().st_mtime < YTDLP_CHECK_EVERY_DAYS * 86400:
            return
        before = _version("yt-dlp")
        # -c constraints.txt: an unattended upgrade must never be able to drag
        # torch/numpy/onnxruntime-gpu along if a future yt-dlp adds a dependency.
        cmd = [sys.executable, "-m", "pip", "install", "-q", "-U", "yt-dlp[default]"]
        constraints = Path(__file__).resolve().parent / "constraints.txt"
        if constraints.exists():
            cmd += ["-c", str(constraints)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if r.returncode == 0:
            stamp.parent.mkdir(parents=True, exist_ok=True)
            stamp.write_text(time.strftime("%Y-%m-%d %H:%M"), encoding="utf-8")
            after = subprocess.run([sys.executable, "-m", "yt_dlp", "--version"],
                                   capture_output=True, text=True, timeout=60).stdout.strip()
            print(f"[STARTUP] yt-dlp checked: {before} -> {after or '?'}", flush=True)
        else:
            print(f"[STARTUP] yt-dlp update FAILED (downloads may get HTTP 403): "
                  f"{(r.stderr or r.stdout or '')[-300:]}", flush=True)
    except Exception as e:
        print(f"[STARTUP] yt-dlp freshness check skipped: {e}", flush=True)


# ── Owner admin + alerts (hosted: admin token; ops/health.py) ──────────────
from ops import health as _health
from ops import metering as _metering
from ops import dashboard as _dashboard

_metering.init(STATE_DIR / "usage.db")
_metering.install()


def _metered_runner(fn):
    """Attribute provider usage to the job this thread runs (one pipeline at a time when hosted)."""
    import functools

    @functools.wraps(fn)
    def run(job, *a, **kw):
        _metering.set_job(getattr(job, "id", None))
        try:
            return fn(job, *a, **kw)
        finally:
            if _metering.current_job() == getattr(job, "id", None):
                _metering.set_job(None)
    return run


_run_job = _metered_runner(_run_job)
_run_job_with_srt = _metered_runner(_run_job_with_srt)
_run_dialogue_revoice = _metered_runner(_run_dialogue_revoice)
_run_resume = _metered_runner(_run_resume)
_run_story_job = _metered_runner(_run_story_job)
_alert_sink = None


def _alerts():
    global _alert_sink
    if _alert_sink is None:
        _alert_sink = _health.AlertSink(STATE_DIR)
    return _alert_sink


def _ops_snapshot() -> Dict[str, Any]:
    jobs = [{"id": j.id, "state": j.state, "created_at": j.created_at, "error": j.error, "owner_id": j.owner_id}
            for j in list(JOBS.values())]
    return _health.snapshot(STATE_DIR, jobs=jobs)


def _ops_check() -> Dict[str, Any]:
    from billing import reconcile
    snap = _ops_snapshot()
    try:
        active = {j.id for j in list(JOBS.values()) if j.state in ("queued", "running")}
        problems = reconcile.run(STATE_DIR, active_jobs=active)
    except Exception as e:
        problems = {"reconcile": [f"could not run: {e}"]}
    alerts = _health.alerts(snap, problems)
    try:
        for msg in _metering.low_balance_alerts():
            alerts.append({"key": "provider_credit", "level": "warning", "text": msg})
    except Exception:
        pass
    return {"snapshot": snap, "reconcile": problems, "alerts": alerts}


def _alert_loop(stop: threading.Event, every: float = 300.0):
    while not stop.wait(every):
        try:
            _alerts().emit(_ops_check()["alerts"])
            _metering.prune()
        except Exception as e:
            print(f"[ALERT] check failed: {e}", flush=True)


@app.get("/api/admin/overview")
def admin_overview(request: Request):
    _features_admin(request)
    out = _ops_check()
    out["recent_alerts"] = _alerts().recent(30)
    out["accounts"] = {"count": _accounts.account_count(), "max": _accounts_mod.max_accounts(),
                       "waitlist": _accounts.waitlist()}
    return out


def _client_ip(request: Request) -> str:
    return (request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "") or "")[:64]


@app.get("/api/admin/dashboard")
def admin_dashboard(request: Request, days: int = 30, auto: int = 0):
    _features_admin(request)
    days = max(1, min(int(days), 90))
    if not auto:                     # live refreshes are not separate visits
        _dashboard.audit(STATE_DIR, "view_dashboard", ip=_client_ip(request))
    data = _dashboard.build(STATE_DIR, days=days, meter_summary=_metering.summary(days))
    try:                             # previous period of the same length, for the up/down arrows
        both = _dashboard.build(STATE_DIR, days=days * 2, meter_summary=_metering.summary(days * 2))
        half = lambda rows, key: round(sum(float(r[key]) for r in rows[:days]), 2)
        data["prev"] = {"revenue": half(both["margin"]["daily"], "revenue"),
                        "provider_cost": half(both["margin"]["daily"], "provider_cost"),
                        "hours": half(both["time_daily"], "hours")}
    except Exception:
        data["prev"] = None
    data["days"] = days
    data["live"] = {"running": [{"id": j.id, "progress": round(j.overall_progress, 1), "step": j.current_step,
                                 "started": j.created_at} for j in list(JOBS.values()) if j.state == "running"],
                    "queued": sum(1 for j in list(JOBS.values()) if j.state == "queued")}
    try:
        wd = (STATE_DIR / "logs" / "watchdog.log")
        data["live"]["watchdog_restarts"] = [l.strip() for l in wd.read_text(encoding="utf-8").splitlines()[-5:]] if wd.exists() else []
    except Exception:
        data["live"]["watchdog_restarts"] = []
    data["audit"] = _dashboard.audit_log(STATE_DIR, 20)
    return data


class RevealBody(BaseModel):
    reason: str


@app.post("/api/admin/customers/{user_id}/reveal")
def admin_reveal(user_id: str, body: RevealBody, request: Request):
    _features_admin(request)
    reason = (body.reason or "").strip()
    if len(reason) < 4:
        raise HTTPException(status_code=400, detail="Give a reason (support, refund, billing, fraud check)")
    email = _dashboard.reveal(STATE_DIR, user_id)
    if email is None:
        raise HTTPException(status_code=404, detail="No such customer")
    _dashboard.audit(STATE_DIR, "reveal_email", target=user_id, reason=reason, ip=_client_ip(request))
    return {"email": email}


class TopupBody(BaseModel):
    provider: str
    amount_inr: float
    note: str = ""


@app.post("/api/admin/provider-topup")
def admin_topup(body: TopupBody, request: Request):
    _features_admin(request)
    if body.provider not in ("groq", "openai", "sarvam", "gemini", "elevenlabs", "cerebras") or body.amount_inr <= 0:
        raise HTTPException(status_code=400, detail="Unknown provider or amount")
    _metering.add_topup(body.provider, body.amount_inr, body.note)
    _dashboard.audit(STATE_DIR, "provider_topup", target=body.provider, reason=f"₹{body.amount_inr:.0f}", ip=_client_ip(request))
    return {"ok": True}


@app.get("/api/admin/totals.csv")
def admin_totals_csv(request: Request):
    from fastapi.responses import PlainTextResponse
    _features_admin(request)
    _dashboard.audit(STATE_DIR, "export_totals", ip=_client_ip(request))
    data = _dashboard.build(STATE_DIR, days=90, meter_summary=_metering.summary(90))
    return PlainTextResponse(_dashboard.totals_csv(data), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=videodub-totals.csv"})


@app.on_event("startup")
def _start_alerts():
    if _features.profile() == "hosted" and os.environ.get("VOICEDUB_ALERTS", "1") != "0":
        threading.Thread(target=_alert_loop, args=(threading.Event(),), daemon=True, name="alerts").start()


@app.on_event("startup")
def _on_startup():
    """Server startup hook — recover any jobs left in `running` state from a
    previous crash, wipe stale work directories + caches (no-reuse mode),
    then announce readiness."""
    threading.Thread(target=_refresh_ytdlp, daemon=True, name="ytdlp-refresh").start()
    # Auto-recover stuck jobs: if the backend crashed mid-job, the DB will still
    # show state="running" but no worker thread is alive to update it. Mark them
    # failed on startup so the UI doesn't show ghost "Starting..." entries forever.
    try:
        recovered = 0
        for jid, job in list(JOBS.items()):
            if getattr(job, "state", None) == "running":
                job.state = "error"
                job.error = "Server restarted"
                job.message = (
                    "Backend was restarted while this job was running — "
                    "please resubmit."
                )
                _store.save(job)
                recovered += 1
        if recovered:
            print(f"[STARTUP] Recovered {recovered} stuck running job(s) -> marked as error",
                  flush=True)
    except Exception as e:
        print(f"[STARTUP] Stuck-job recovery failed: {e}", flush=True)

    # NO-REUSE mode: every startup wipes the global content-hash caches AND
    # any orphaned work directories from crashed jobs. Guarantees a clean slate.
    try:
        freed_cache = _purge_global_caches()
        freed_work = 0
        if OUTPUTS.exists():
            for d in list(OUTPUTS.iterdir()):
                if d.is_dir() and d.name not in JOBS:
                    try:
                        for p in d.rglob("*"):
                            if p.is_file():
                                try:
                                    freed_work += p.stat().st_size
                                except OSError:
                                    pass
                        shutil.rmtree(d, ignore_errors=True)
                    except Exception:
                        pass
        if freed_cache > 0 or freed_work > 0:
            print(f"[STARTUP] No-reuse cleanup: cache={freed_cache/1024/1024:.0f} MB, "
                  f"orphan work={freed_work/1024/1024:.0f} MB freed", flush=True)
    except Exception as e:
        print(f"[STARTUP] Startup cleanup failed: {e}", flush=True)

    print("[STARTUP] Server ready.", flush=True)


def _load_jobs() -> None:
    """Job history from jobs.db. Runs once every helper above exists: a stored
    request is rebuilt through its validators (uvicorn app:app imports this
    module and reads the store before any request is served)."""
    _store.load_all(JOBS)
    _settle_loaded_jobs(JOBS, _store)
    try:
        _recover_queue(JOBS)
    except Exception as e:
        print(f"[QUEUE] recovery failed: {e}", flush=True)
    _reconcile_billing(JOBS)


_load_jobs()


# ── Direct-launch entry point ─────────────────────────────────────────────
# Allows `python app.py` to start the server. Without this, the obvious launch
# command silently imports the module and exits — leaving any submitted job
# stuck in "Starting..." forever because no worker thread is alive.
#
# Adds three crash-recovery features:
#   1. File-based logging (backend/logs/backend.log) — persists across crashes
#      so we can read the traceback after the cmd window closes.
#   2. Port-conflict check up front — refuses to start if port 8000 is held,
#      with a clear error pointing at the offending PID instead of silently
#      losing the bind race.
#   3. Tee print() to both stdout AND the log file so cmd-window output and
#      file output stay in sync.
if __name__ == "__main__":
    import socket
    import sys
    import datetime as _dt
    import uvicorn

    host = os.environ.get("VOICEDUB_HOST", "0.0.0.0")
    port = int(os.environ.get("VOICEDUB_PORT", "8000"))

    # ── Persistent log file ──
    log_dir = BASE_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "backend.log"

    # Tee class — writes to both terminal and log file.
    # MUST forward isatty/fileno/encoding to the first (real terminal) stream
    # so libraries like uvicorn that probe stdout for TTY-ness don't crash.
    class _Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, s):
            for st in self.streams:
                try:
                    st.write(s)
                    st.flush()
                except Exception:
                    pass
        def flush(self):
            for st in self.streams:
                try:
                    st.flush()
                except Exception:
                    pass
        def isatty(self):
            try:
                return self.streams[0].isatty()
            except Exception:
                return False
        def fileno(self):
            # Some libs call fileno() on stdout. Delegate to the real terminal.
            return self.streams[0].fileno()
        @property
        def encoding(self):
            try:
                return self.streams[0].encoding
            except Exception:
                return "utf-8"
        def writable(self):
            return True
        def readable(self):
            return False
        def seekable(self):
            return False
        def close(self):
            # Don't actually close — these are sys.__stdout__ etc.
            pass

    log_file = open(log_path, "a", encoding="utf-8", buffering=1)  # line-buffered
    log_file.write(f"\n\n========= BACKEND LAUNCH {_dt.datetime.now().isoformat()} =========\n")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)

    # ── Port-conflict pre-check ──
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
    try:
        s.bind(("127.0.0.1", port))
        s.close()
    except OSError:
        s.close()
        print(
            f"\n[FATAL] Port {port} is already in use.\n"
            f"        Another backend process is holding it.\n"
            f"        Run:  netstat -ano | findstr :{port}\n"
            f"        Then: taskkill /F /PID <pid>\n"
            f"        Or use a different port: set VOICEDUB_PORT=8001\n",
            flush=True,
        )
        sys.exit(1)

    print(f"[LAUNCH] Starting VideoDub backend on http://{host}:{port}", flush=True)
    print(f"[LAUNCH] Log file: {log_path}", flush=True)

    try:
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level="info",
        )
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("[SHUTDOWN] Ctrl+C received — closing down", flush=True)
        _clean_exit["value"] = True
    except Exception as _e:
        import traceback
        print(f"\n[FATAL] Backend crashed with unhandled exception: {_e}", flush=True)
        traceback.print_exc()
        # Re-raise so the cmd window keeps the traceback visible
        raise
    finally:
        print(f"[SHUTDOWN] Backend exited at {_dt.datetime.now().isoformat()}",
              flush=True)
        try:
            log_file.close()
        except Exception:
            pass
