"""Hosted cloud-only stack (owner decision 2026-12-10): Groq Whisper -> OpenAI ->
Sarvam Bulbul, no GPU. Each step uses exactly the configured provider; a provider
that stays down fails the job (time returned) instead of switching engine, falling
back to this PC's GPU, or delivering a dub with missing lines. No real API calls."""
import shutil
import subprocess
import sys
import types

import pytest

import cloud_stack
import features
import languages
import pipeline as pipeline_mod
from pipeline import Pipeline, PipelineConfig


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("VOICEDUB_HOSTED_MT", "VOICEDUB_HOSTED_TTS", "OPENAI_TRANSLATE_MODEL", "SARVAM_TTS_MODEL",
              "SARVAM_SPEAKER", "VOICEDUB_MAX_PIPELINES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(pipeline_mod.time, "sleep", lambda s: None)


@pytest.fixture()
def pipe(tmp_path):
    cfg = PipelineConfig(source="x.mp4", work_dir=tmp_path / "w", output_path=tmp_path / "o.mp4",
                         target_language="hi", cloud_only=True, translation_engine="openai",
                         asr_model="groq-whisper", use_sarvam_bulbul=True, use_edge_tts=False)
    cfg.work_dir.mkdir(parents=True)
    return Pipeline(cfg)


def _segs():
    return [{"start": float(i), "end": i + 0.9, "text": t, "text_translated": h}
            for i, (t, h) in enumerate([("Hello there.", "नमस्ते।"), ("Wait for me.", "मेरा इंतज़ार करो।")])]


# ── the stack ────────────────────────────────────────────────────────────────

def test_defaults_are_the_chosen_stack():
    f = cloud_stack.request_fields()
    assert f["asr_model"] == "groq-whisper" and f["translation_engine"] == "openai"
    assert f["use_sarvam_bulbul"] and not f["use_google_tts"] and not f["use_edge_tts"]
    assert not f["use_whisperx"] and not f["multi_speaker"] and not f["mix_original"] and f["cloud_only"]
    assert cloud_stack.openai_model() == "gpt-4.1-mini" and cloud_stack.sarvam_model() == "bulbul:v3"
    assert set(cloud_stack.required_keys()) == {"GROQ_API_KEY", "OPENAI_API_KEY", "SARVAM_API_KEY"}


def test_settings_switch_providers_and_bad_values_fall_back_to_the_default(monkeypatch):
    monkeypatch.setenv("VOICEDUB_HOSTED_MT", "groq")
    monkeypatch.setenv("VOICEDUB_HOSTED_TTS", "google")
    assert cloud_stack.request_fields()["translation_engine"] == "groq"
    assert cloud_stack.request_fields()["use_google_tts"] is True
    assert set(cloud_stack.required_keys()) == {"GROQ_API_KEY", "GOOGLE_TTS_API_KEY"}
    monkeypatch.setenv("VOICEDUB_HOSTED_MT", "gemini")          # not a hosted choice
    assert cloud_stack.mt() == "openai"
    monkeypatch.setenv("VOICEDUB_MAX_PIPELINES", "x")
    assert cloud_stack.max_pipelines() == 1


def test_hosted_paid_request_passes_the_module_switches(monkeypatch):
    import app
    monkeypatch.setenv("VOICEDUB_PROFILE", "hosted")
    monkeypatch.setenv("VOICEDUB_STATE_DIR", str(app.STATE_DIR / "__no_overrides__"))
    req = app._funded_request("in.mp4", "hi", 5, hosted=True)
    assert req.cloud_only and req.translation_engine == "openai" and req.use_sarvam_bulbul and not req.use_edge_tts
    assert features.job_refusal(req, "upload") is None
    # GPU-only options are off in hosted by default
    for m in ("asr.large-v3", "asr.whisperx", "option.mix_original",
              "pipeline.hindi_dialogue", "option.revoice"):
        assert not features.is_on(m, "hosted"), m
    # A voice per speaker is sold at the same price (diarization on this PC's GPU)
    assert features.is_on("option.multi_speaker", "hosted")
    assert features.job_refusal(app._funded_request("in.mp4", "hi", 5, hosted=True, multi_speaker=True), "upload") is None
    assert features.is_on("mt.openai", "hosted") and features.is_on("tts.sarvam", "hosted")


def test_run_job_never_turns_a_hosted_dub_into_edge(monkeypatch, tmp_path):
    """The desktop Edge lock used to apply to every job, hosted paid dubs included."""
    import app
    seen, split_reqs = {}, []

    def fake_config(**kw):
        seen.update(kw)
        raise RuntimeError("stop after the config")
    monkeypatch.setattr(app, "PipelineConfig", fake_config)
    monkeypatch.setattr(app, "_run_job_split", lambda job, req, voice: split_reqs.append(req))
    monkeypatch.setattr(app, "OUTPUTS", tmp_path)
    monkeypatch.setattr(app, "_store", types.SimpleNamespace(save=lambda j: None, delete=lambda i: None))
    monkeypatch.setattr(app, "_purge_global_caches", lambda: 0)

    # default: long videos go through split mode (30-minute parts)
    req = app._funded_request("in.mp4", "hi", 5, hosted=True)
    req.use_edge_tts = True                       # even if something flipped it on
    app._run_job(app.Job(id="cloudonly001"), req)
    r = split_reqs[0]
    assert r.cloud_only and r.use_sarvam_bulbul and not r.use_edge_tts and not r.use_google_tts

    # single pass
    req = app._funded_request("in.mp4", "hi", 5, hosted=True)
    req.split_duration, req.use_edge_tts = 0, True
    app._run_job(app.Job(id="cloudonly002"), req)
    assert seen["cloud_only"] is True and seen["use_sarvam_bulbul"] is True
    assert seen["use_edge_tts"] is False and seen["use_google_tts"] is False
    assert seen["translation_engine"] == "openai" and seen["use_whisperx"] is False
    assert seen["enable_tts_verify_retry"] is False


def test_desktop_jobs_keep_the_edge_lock(monkeypatch, tmp_path):
    import app
    seen = {}

    def fake_config(**kw):
        seen.update(kw)
        raise RuntimeError("stop after the config")
    monkeypatch.setattr(app, "PipelineConfig", fake_config)
    monkeypatch.setattr(app, "OUTPUTS", tmp_path)
    monkeypatch.setattr(app, "_store", types.SimpleNamespace(save=lambda j: None, delete=lambda i: None))
    monkeypatch.setattr(app, "_purge_global_caches", lambda: 0)
    req = app.JobCreateRequest(url="in.mp4", split_duration=0, use_sarvam_bulbul=True)
    app._run_job(app.Job(id="desktop00001"), req)
    assert seen["use_edge_tts"] is True and seen["use_sarvam_bulbul"] is False and seen["cloud_only"] is False


# ── transcription ────────────────────────────────────────────────────────────

def test_groq_failure_fails_the_job_and_never_runs_local_whisper(pipe, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline_mod, "get_groq_key", lambda: "k")
    monkeypatch.setattr(pipeline_mod._cache, "get_asr", lambda *a: None)
    monkeypatch.setattr(pipe, "_transcribe_groq", lambda *a: (_ for _ in ()).throw(RuntimeError("HTTP 503")))
    monkeypatch.setattr(pipe, "_transcribe_local", lambda *a: pytest.fail("local Whisper must not run"))
    with pytest.raises(RuntimeError, match="Transcription failed"):
        pipe._transcribe(tmp_path / "a.wav")


def test_missing_groq_key_fails_cleanly(pipe, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline_mod, "get_groq_key", lambda: "")
    monkeypatch.setattr(pipeline_mod._cache, "get_asr", lambda *a: None)
    monkeypatch.setattr(pipe, "_transcribe_local", lambda *a: pytest.fail("local Whisper must not run"))
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        pipe._transcribe(tmp_path / "a.wav")


def test_groq_whisper_retries_rate_limits_then_succeeds(pipe, monkeypatch, tmp_path):
    import requests
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    replies = [types.SimpleNamespace(status_code=429, headers={"retry-after": "1"}),
               types.SimpleNamespace(status_code=503, headers={}),
               types.SimpleNamespace(status_code=200, headers={}, raise_for_status=lambda: None,
                                     json=lambda: {"segments": [{"start": 0, "end": 1, "text": " hi "}]})]
    monkeypatch.setattr(requests, "post", lambda *a, **k: replies.pop(0))
    assert pipe._groq_whisper_single(audio, "k") == [{"start": 0.0, "end": 1.0, "text": "hi"}]
    assert replies == []


# ── translation ──────────────────────────────────────────────────────────────

class _FakeOpenAI:
    def __init__(self, replies, models):
        self.replies, self.models = list(replies), models

        def create(model, **kw):
            models.append(model)
            r = self.replies.pop(0)
            if isinstance(r, Exception):
                raise r
            msg = types.SimpleNamespace(content=r)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))


def _install_openai(monkeypatch, replies):
    models = []
    mod = types.ModuleType("openai")
    mod.OpenAI = lambda api_key=None, timeout=None: _FakeOpenAI(replies, models)
    monkeypatch.setitem(sys.modules, "openai", mod)
    return models


def test_openai_translates_with_the_configured_model(pipe, monkeypatch):
    models = _install_openai(monkeypatch, ["1. नमस्ते।\n2. मेरा इंतज़ार करो।"])
    segs = [{"start": 0.0, "end": 1.0, "text": "Hello there."}, {"start": 1.0, "end": 2.0, "text": "Wait for me."}]
    pipe._translate_segments_openai(segs, "k")
    assert models == ["gpt-4.1-mini"]
    assert [s["text_translated"] for s in segs] == ["नमस्ते।", "मेरा इंतज़ार करो।"]


def test_openai_failure_fails_the_job_and_never_switches_to_groq(pipe, monkeypatch):
    _install_openai(monkeypatch, [RuntimeError("HTTP 429 rate limit")] * 4)
    monkeypatch.setattr(pipe, "_translate_segments_groq", lambda *a: pytest.fail("must not fall back to Groq"))
    segs = [{"start": 0.0, "end": 1.0, "text": "Hello there."}]
    with pytest.raises(RuntimeError, match="Translation failed"):
        pipe._translate_segments_openai(segs, "k")


def test_dispatch_uses_only_the_configured_engine(pipe, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setattr(pipe, "_translate_segments_google", lambda *a: pytest.fail("no auto chain"))
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        pipe._dispatch_translation_engine(_segs())
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    called = []
    monkeypatch.setattr(pipe, "_translate_segments_openai", lambda segs, key: called.append(key))
    pipe._dispatch_translation_engine(_segs())
    assert called == ["k"]
    pipe.cfg.translation_engine = "gemini"
    with pytest.raises(RuntimeError, match="not allowed"):
        pipe._dispatch_translation_engine(_segs())


# ── voices ───────────────────────────────────────────────────────────────────

def test_voice_step_uses_sarvam_only(pipe, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "get_sarvam_key", lambda: "")
    with pytest.raises(RuntimeError, match="SARVAM_API_KEY"):
        pipe._generate_tts_natural(_segs())
    monkeypatch.setattr(pipeline_mod, "get_sarvam_key", lambda: "k")
    monkeypatch.setattr(pipe, "_tts_sarvam_bulbul", lambda segs: ["sarvam"])
    monkeypatch.setattr(pipe, "_tts_triple_parallel", lambda *a: pytest.fail("no Edge parallel"))
    assert pipe._generate_tts_natural(_segs()) == ["sarvam"]


def test_every_edge_entry_point_refuses_in_cloud_mode(pipe, tmp_path):
    import asyncio
    for call in (lambda: pipe._tts_edge(_segs()),
                 lambda: pipe._tts_continuous("नमस्ते"),
                 lambda: pipe._tts_time_aligned(_segs(), 2.0),
                 lambda: asyncio.run(pipe._edge_tts_single("नमस्ते", tmp_path / "a.mp3"))):
        with pytest.raises(RuntimeError, match="Edge-TTS is not allowed"):
            call()
    # calibration never sends the script to Edge: it uses the fixed baseline
    assert pipe._calibrate_voice_wpm(_segs()) == 130.0


def test_retries_use_sarvam_in_cloud_mode(pipe, monkeypatch, tmp_path):
    used = []
    monkeypatch.setattr(pipe, "_tts_sarvam_bulbul", lambda segs, work_dir=None: used.append(len(segs)) or [])
    pipe._tts_retry(_segs(), tmp_path)
    assert used == [2]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed")
def test_sarvam_line_that_stays_down_fails_the_job(pipe, monkeypatch):
    import requests
    monkeypatch.setattr(pipeline_mod, "get_sarvam_key", lambda: "k")
    calls = []

    def post(url, headers, json, timeout):
        calls.append(json)
        return types.SimpleNamespace(status_code=503, text="down")
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(RuntimeError, match="could not be voiced"):
        pipe._tts_sarvam_bulbul(_segs())
    assert len(calls) == 2 * 5                       # every line retried 5 times, then the job fails
    assert {c["model"] for c in calls} == {"bulbul:v3"} and {c["speaker"] for c in calls} == {"shubh"}


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed")
def test_sarvam_uses_the_configured_model_and_speaker(pipe, monkeypatch, tmp_path):
    import base64
    import requests
    mp3 = tmp_path / "t.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=0.6", str(mp3)], check=True)
    b64 = base64.b64encode(mp3.read_bytes()).decode()
    monkeypatch.setenv("SARVAM_TTS_MODEL", "bulbul:v2")
    monkeypatch.setenv("SARVAM_SPEAKER", "anushka")
    monkeypatch.setattr(pipeline_mod, "get_sarvam_key", lambda: "k")
    sent = []

    def post(url, headers, json, timeout):
        sent.append((json["model"], json["speaker"]))
        return types.SimpleNamespace(status_code=200, json=lambda: {"audios": [b64]})
    monkeypatch.setattr(requests, "post", post)
    out = pipe._tts_sarvam_bulbul(_segs())
    assert len(out) == 2 and set(sent) == {("bulbul:v2", "anushka")}


# ── Hindi style ──────────────────────────────────────────────────────────────

def test_hosted_dubs_use_the_neutral_hindi_style(pipe):
    assert cloud_stack.request_fields()["hindi_style"] == "standard"
    pipe.cfg.hindi_style = "standard"
    system, user = pipe._get_translation_prompt("system"), pipe._get_translation_prompt("user_prefix")
    assert "नहीं (never नी)" in system and "ADD NOTHING" in system and "आप by default" in system
    for recap in ("Anime Jeetu", "नहीं→नी", "अबे रुक", "बुड्ढा excited", "story recap"):
        assert recap not in system + user, recap


def test_desktop_keeps_the_recap_style(tmp_path):
    cfg = PipelineConfig(source="x.mp4", work_dir=tmp_path / "w", output_path=tmp_path / "o.mp4", target_language="hi")
    p = Pipeline(cfg)
    assert cfg.hindi_style == "recap" and "Anime Jeetu" in p._get_translation_prompt("system")


def test_hindi_style_reaches_the_pipeline_config(monkeypatch, tmp_path):
    import app
    seen = {}

    def fake_config(**kw):
        seen.update(kw)
        raise RuntimeError("stop after the config")
    monkeypatch.setattr(app, "PipelineConfig", fake_config)
    monkeypatch.setattr(app, "OUTPUTS", tmp_path)
    monkeypatch.setattr(app, "_store", types.SimpleNamespace(save=lambda j: None, delete=lambda i: None))
    monkeypatch.setattr(app, "_purge_global_caches", lambda: 0)
    req = app._funded_request("in.mp4", "hi", 5, hosted=True)
    req.split_duration = 0
    app._run_job(app.Job(id="hindistyle01"), req)
    assert seen["hindi_style"] == "standard"


# ── sign-off ─────────────────────────────────────────────────────────────────

def test_signoff_is_bound_to_the_hosted_sarvam_voice(monkeypatch, tmp_path):
    hi, es = languages.get("hi"), languages.get("es")
    assert languages.hosted_voice(hi) == "sarvam:bulbul:v3:shubh"
    assert languages.hosted_voice(es) is None                 # Sarvam has no Spanish voice
    so = tmp_path / "signoffs.json"
    so.write_text('{"hi": {"by": "r", "date": "2026-12-10", "voice": "hi-IN-Chirp3-HD-Kore"}}', encoding="utf-8")
    monkeypatch.setattr(languages, "SIGNOFFS", so)
    assert "sarvam:bulbul:v3:shubh" in languages.status("hi")["why"]          # signed for another voice
    so.write_text('{"hi": {"by": "r", "date": "2026-12-10", "voice": "sarvam:bulbul:v3:shubh"}}', encoding="utf-8")
    assert languages.status("hi")["sellable"] is True
    assert "commercially cleared voice" in languages.status("es")["why"]
