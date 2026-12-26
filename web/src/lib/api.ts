// Set NEXT_PUBLIC_API_URL to your backend URL when running remotely
// e.g., NEXT_PUBLIC_API_URL=https://abc-123.ngrok-free.app
// For desktop app (static export), defaults to same origin (served by FastAPI)
const API_BASE = process.env.NEXT_PUBLIC_API_URL || '';  // empty = same origin

// ngrok free tier requires this header to skip the interstitial warning page
const EXTRA_HEADERS: Record<string, string> = API_BASE.includes('ngrok')
    ? { 'ngrok-skip-browser-warning': 'true' }
    : {};

// ── Types ───────────────────────────────────────────────────────────────────

export interface Voice {
    ShortName: string;
    Gender: string;
    Locale: string;
    FriendlyName?: string;
}

export interface JobCreateRequest {
    url: string;
    source_language?: string;
    target_language?: string;
    voice?: string;
    asr_model?: string;
    translation_engine?: string;
    tts_rate?: string;
    mix_original?: boolean;
    original_volume?: number;
    use_cosyvoice?: boolean;
    use_chatterbox?: boolean;
    use_indic_parler?: boolean;
    use_sarvam_bulbul?: boolean;
    video_slow_to_match?: boolean;
    use_elevenlabs?: boolean;
    use_google_tts?: boolean;
    use_coqui_xtts?: boolean;
    use_fish_speech?: boolean;
    use_edge_tts?: boolean;
    multi_speaker?: boolean;
    transcribe_only?: boolean;
    audio_priority?: boolean;
    audio_untouchable?: boolean;
    post_tts_level?: string;
    audio_quality_mode?: string;
    enable_sentence_gap?: boolean;
    enable_duration_fit?: boolean;
    audio_bitrate?: string;
    encode_preset?: string;
    download_mode?: string;
    split_duration?: number;
    dub_duration?: number;
    fast_assemble?: boolean;
    dub_chain?: string[];
    enable_manual_review?: boolean;
    use_whisperx?: boolean;
    whisper_gpu_fallback?: boolean;
    whisper_fallback_model?: string;
    visual_transforms?: boolean;
    vx_hflip?: boolean;
    vx_hue?: number;
    vx_zoom?: number;
    simplify_english?: boolean;
    step_by_step?: boolean;
    use_new_pipeline?: boolean;
    enable_tts_verify_retry?: boolean;
    tts_truncation_threshold?: number;
    tts_word_match_verify?: boolean;
    tts_word_match_tolerance?: number;
    tts_word_match_model?: string;
    long_segment_trace?: boolean;
    long_segment_threshold_words?: number;
    tts_no_time_pressure?: boolean;
    tts_dynamic_workers?: boolean;
    tts_dynamic_min?: number;
    tts_dynamic_max?: number;
    tts_dynamic_start?: number;
    tts_rate_mode?: string;
    tts_rate_ceiling?: string;
    tts_rate_target_wpm?: number;
    keep_subject_english?: boolean;
    purge_on_new_url?: boolean;
    pipeline_mode?: string;
    srt_needs_translation?: boolean;
    // ── AV Sync Modules ──
    av_sync_mode?: string;
    max_audio_speedup?: number;
    min_video_speed?: number;
    slot_verify?: string;
    use_global_stretch?: boolean;
    global_stretch_speedup?: number;
    segmenter?: string;
    segmenter_buffer_pct?: number;
    max_sentences_per_cue?: number;
    tts_chunk_words?: number;
    gap_mode?: string;
    tempo_match?: boolean;
    tempo_max_speedup?: number;
    // ── SRT Direct mode ──
    sd_srt_content?: string;         // full SRT content (required for srtdub mode)
    sd_max_stretch?: number;         // 1.0 – 10.0
    sd_audio_speed?: number;         // post-TTS atempo (0.5-3.0, default 1.25)
    sd_vx_hflip?: boolean;           // horizontal mirror
    sd_vx_hue?: number;              // hue shift degrees (-30..+30)
    sd_vx_zoom?: number;             // zoom + crop back (1.0 = off, 1.05 = 5% zoom)
    // ── Hindi dialogue profile (pipeline_mode = 'hindi_dialogue') ──
    dialogue_tts_providers?: string;        // e.g. "edge" or "sarvam,edge" (paid only if listed)
    dialogue_translation_engines?: string;  // e.g. "gemini,groq,cerebras"
    dialogue_num_speakers?: number;         // 0 = detect
    dialogue_background?: 'auto' | 'demucs' | 'none';
    dialogue_verify?: 'auto' | 'on' | 'off';
    dialogue_preset?: string;               // module preset id (e.g. 'free-online')
    dialogue_modules_json?: string;         // JSON overrides {"<stage>": [...], "params": {...}}
    dialogue_review?: boolean;              // pause after translation to review lines + voices
    dialogue_voice_overrides_json?: string; // JSON {"<speaker_id>": {provider, voice, pitch}}
    dialogue_keep_original_audio?: boolean; // original audio as a 2nd (non-default) track
    dialogue_english_subtitles?: boolean;   // English subtitle track (default on)
    dialogue_burn_subtitles?: boolean;      // burn the Hindi subtitles into the picture
    dialogue_container?: 'mp4' | 'mkv';
}

export interface JobConfig {
    // Core labels
    asr_model?: string;
    translation_engine?: string;
    tts_engine?: string;
    tts_rate?: string;
    audio_bitrate?: string;
    encode_preset?: string;
    post_tts_level?: string;
    audio_quality_mode?: string;
    download_mode?: string;
    split_duration?: number;
    dub_duration?: number;
    pipeline_mode?: string;
    source_language?: string;
    target_language?: string;
    voice?: string;
    original_volume?: number;
    // Boolean toggles
    audio_priority?: boolean;
    audio_untouchable?: boolean;
    video_slow_to_match?: boolean;
    mix_original?: boolean;
    multi_speaker?: boolean;
    fast_assemble?: boolean;
    enable_sentence_gap?: boolean;
    enable_duration_fit?: boolean;
    use_whisperx?: boolean;
    whisper_gpu_fallback?: boolean;
    whisper_fallback_model?: string;
    visual_transforms?: boolean;
    vx_hflip?: boolean;
    vx_hue?: number;
    vx_zoom?: number;
    simplify_english?: boolean;
    enable_manual_review?: boolean;
    transcribe_only?: boolean;
    use_sarvam_bulbul?: boolean;
    enable_tts_verify_retry?: boolean;
    keep_subject_english?: boolean;
    tts_word_match_verify?: boolean;
    long_segment_trace?: boolean;
    tts_no_time_pressure?: boolean;
    tts_dynamic_workers?: boolean;
    purge_on_new_url?: boolean;
    step_by_step?: boolean;
    use_new_pipeline?: boolean;
    srt_needs_translation?: boolean;
    // Numeric thresholds
    tts_truncation_threshold?: number;
    tts_word_match_tolerance?: number;
    tts_word_match_model?: string;
    long_segment_threshold_words?: number;
    tts_dynamic_min?: number;
    tts_dynamic_max?: number;
    tts_dynamic_start?: number;
    tts_rate_mode?: string;
    tts_rate_ceiling?: string;
    tts_rate_target_wpm?: number;
    // ── Preset + AV-sync + segmenter (read by the job details page) ──
    preset_name?: string;
    av_sync_mode?: string;
    max_audio_speedup?: number;
    min_video_speed?: number;
    slot_verify?: string;
    use_global_stretch?: boolean;
    global_stretch_speedup?: number;
    segmenter?: string;
    segmenter_buffer_pct?: number;
    max_sentences_per_cue?: number;
    tts_chunk_words?: number;
    gap_mode?: string;
    tempo_match?: boolean;
    tempo_max_speedup?: number;
    // Hindi dialogue output options (when the backend reports them)
    dialogue_review?: boolean;
    dialogue_keep_original_audio?: boolean;
    dialogue_english_subtitles?: boolean;
    dialogue_burn_subtitles?: boolean;
    dialogue_container?: string;
}

export interface JobStatus {
    id: string;
    state: 'queued' | 'running' | 'done' | 'error' | 'waiting_for_srt' | 'review_transcription' | 'review_translation';
    current_step: string;
    step_progress: number;
    overall_progress: number;
    step_times?: Record<string, number>;
    skipped_steps?: Record<string, string>;
    delivery_check?: { ok: boolean; problems: string[]; warnings: string[]; metrics: Record<string, unknown> } | null;
    message: string;
    error?: string | null;
    source_url: string;
    video_title: string;
    target_language: string;
    created_at: number;
    config?: JobConfig;
    saved_folder?: string | null;
    saved_video?: string | null;
    files_expire_at?: number | null;
    files_deleted_at?: number | null;
    description?: string | null;
    qa_score?: number | null;
    // Multi-speaker outcome (per part in split jobs) + sticky failure warning
    speakers?: { speaker: string; gender: string; voice: string; voice_label?: string; reused?: boolean; seconds: number; part?: number }[];
    speaker_warning?: string | null;
    chain_languages?: string[];
    chain_parent_id?: string | null;
    // TTS budget metrics — populated after _pretts_word_budget runs
    total_words?: number;
    total_sentences?: number;
    avg_words_per_sent?: number;
    max_seg_words?: number;
    max_sent_words?: number;
    // Honest outcome (any mode) + the dialogue report. result_status is also
    // set for classic jobs with warnings, which have no report: the job page
    // links the report only when report_path is set.
    result_status?: 'completed' | 'completed_with_warnings' | 'draft_incomplete' | 'failed' | 'cancelled' | null;
    status_reasons?: string[];
    report_path?: string | null;
    // Subtitle file the backend serves at /api/jobs/{id}/srt (null = none)
    subtitles_path?: string | null;
    // Live review packet of a hindi_dialogue job paused before voicing
    // (state "review_translation"); GET .../dialogue/review is the source of truth.
    dialogue_review?: ReviewPacket | null;
}

export interface TranscriptSegment {
    start: number;
    end: number;
    text: string;
    text_original?: string;  // Original English before simplification
    text_translated: string;
}

export interface Transcript {
    segments: TranscriptSegment[];
}

export interface SSEEvent {
    step?: string;
    progress?: number;
    overall?: number;
    message?: string;
    type?: string;
    state?: string;
    error?: string;
}

// ── API Functions ───────────────────────────────────────────────────────────

export async function fetchVoices(lang: string = 'hi'): Promise<Voice[]> {
    const res = await fetch(`${API_BASE}/api/voices?lang=${lang}`, {
        headers: { ...EXTRA_HEADERS },
    });
    if (!res.ok) throw new Error('Failed to fetch voices');
    return res.json();
}

export async function createJob(req: JobCreateRequest): Promise<{ id: string }> {
    const res = await fetch(`${API_BASE}/api/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS },
        body: JSON.stringify(req),
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Request failed' }));
        throw new Error(err.detail || 'Failed to create job');
    }
    return res.json();
}

export async function createJobUpload(
    file: File,
    settings: Omit<JobCreateRequest, 'url'>,
): Promise<{ id: string }> {
    const form = new FormData();
    form.append('file', file);
    Object.entries(settings).forEach(([key, val]) => {
        if (val === undefined || val === null) return;
        if (typeof val === 'boolean') {
            form.append(key, val ? 'true' : 'false');
            return;
        }
        // Skip arrays (dub_chain) — not supported by upload endpoint
        if (Array.isArray(val)) return;
        form.append(key, String(val));
    });

    const res = await fetch(`${API_BASE}/api/jobs/upload`, {
        method: 'POST',
        headers: { ...EXTRA_HEADERS },
        body: form,
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Upload failed' }));
        throw new Error(err.detail || 'Failed to upload and create job');
    }
    return res.json();
}

export async function createJobStory(
    story: { text?: string; file?: File; title?: string; voice?: string; videoSteps?: number; maxScenes?: number },
): Promise<{ id: string }> {
    const form = new FormData();
    if (story.file) form.append('story_file', story.file);
    if (story.text) form.append('story_text', story.text);
    if (story.title) form.append('title', story.title);
    if (story.voice) form.append('voice', story.voice);
    if (story.videoSteps) form.append('video_steps', String(story.videoSteps));
    if (story.maxScenes) form.append('max_scenes', String(story.maxScenes));
    const res = await fetch(`${API_BASE}/api/jobs/story`, { method: 'POST', headers: { ...EXTRA_HEADERS }, body: form });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Upload failed' }));
        throw new Error(err.detail || 'Failed to start the story');
    }
    return res.json();
}

export async function createJobWithSrt(
    srtFile: File,
    settings: Omit<JobCreateRequest, 'url'>,
    videoSource?: { url?: string; file?: File },
): Promise<{ id: string }> {
    const form = new FormData();
    form.append('srt_file', srtFile);
    if (videoSource?.file) {
        form.append('video_file', videoSource.file);
    }
    if (videoSource?.url) {
        form.append('url', videoSource.url);
    }
    Object.entries(settings).forEach(([key, val]) => {
        if (val === undefined || val === null) return;
        if (typeof val === 'boolean') {
            form.append(key, val ? 'true' : 'false');
            return;
        }
        if (Array.isArray(val)) return;
        form.append(key, String(val));
    });

    const res = await fetch(`${API_BASE}/api/jobs/with-srt`, {
        method: 'POST',
        headers: { ...EXTRA_HEADERS },
        body: form,
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Upload failed' }));
        throw new Error(err.detail || 'Failed to create job with SRT');
    }
    return res.json();
}

// ── Narration style (P04) ───────────────────────────────────────────────────
export interface NarrationScene {
    id: string; start: number; end: number; cue_ids: string[]; english: string;
    budget_chars: number; hi: string; problems: string[];
}
export interface NarrationCue { id: string; start: number; end: number; text: string; }
export async function draftNarration(srt: string, engine = 'groq'): Promise<{ cues: NarrationCue[]; scenes: NarrationScene[]; engine: string }> {
    const res = await fetch(`${API_BASE}/api/narration/draft`, {
        method: 'POST', credentials: 'include', headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS },
        body: JSON.stringify({ srt, engine }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
    return res.json();
}
export async function approveNarration(passages: (NarrationScene & { selected: boolean })[]): Promise<{ srt: string; scenes: number; warnings: string[] }> {
    const res = await fetch(`${API_BASE}/api/narration/approve`, {
        method: 'POST', credentials: 'include', headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS },
        body: JSON.stringify({ passages }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
    return res.json();
}
/** Voice the approved narration word for word (SRT Direct). */
export async function dubNarration(srt: string, video: { url?: string; file?: File }): Promise<{ id: string }> {
    const form = new FormData();
    form.append('srt_file', new File([srt], 'narration_hi.srt', { type: 'text/plain' }));
    form.append('sd_srt_content', srt);
    form.append('pipeline_mode', 'srtdub');
    form.append('srt_needs_translation', 'false');
    form.append('source_language', 'en');
    form.append('target_language', 'hi');
    if (video.file) form.append('video_file', video.file);
    if (video.url) form.append('url', video.url);
    const res = await fetch(`${API_BASE}/api/jobs/with-srt`, { method: 'POST', credentials: 'include', headers: { ...EXTRA_HEADERS }, body: form });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || 'Could not start the dub');
    return res.json();
}

export async function getJob(id: string): Promise<JobStatus> {
    const res = await fetch(`${API_BASE}/api/jobs/${id}`, {
        headers: { ...EXTRA_HEADERS },
    });
    if (!res.ok) throw new Error('Failed to fetch job');
    return res.json();
}

export async function getJobs(): Promise<JobStatus[]> {
    const res = await fetch(`${API_BASE}/api/jobs`, {
        headers: { ...EXTRA_HEADERS },
    });
    if (!res.ok) throw new Error('Failed to fetch jobs');
    return res.json();
}

export async function getTranscript(id: string): Promise<Transcript> {
    const res = await fetch(`${API_BASE}/api/jobs/${id}/transcript`, {
        headers: { ...EXTRA_HEADERS },
    });
    if (!res.ok) throw new Error('Failed to fetch transcript');
    return res.json();
}

export async function deleteJob(id: string): Promise<void> {
    const res = await fetch(`${API_BASE}/api/jobs/${id}`, {
        method: 'DELETE',
        headers: { ...EXTRA_HEADERS },
    });
    if (!res.ok) throw new Error('Failed to delete job');
}

export interface CompareResult {
    engines: Record<string, Array<{ start: number; end: number; text: string; text_translated: string }>>;
    segment_count: number;
    available: Array<{ key: string; label: string }>;
}

export async function compareTranslations(id: string, engines: string[] = [], maxSegments: number = 10): Promise<CompareResult> {
    const res = await fetch(`${API_BASE}/api/jobs/${id}/compare-translations`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS },
        body: JSON.stringify({ engines, max_segments: maxSegments }),
    });
    if (!res.ok) {
        const text = await res.text().catch(() => '');
        throw new Error(text || 'Failed to compare translations');
    }
    return res.json();
}

export async function continueJob(id: string): Promise<void> {
    const res = await fetch(`${API_BASE}/api/jobs/${id}/continue`, {
        method: 'POST',
        headers: { ...EXTRA_HEADERS },
    });
    if (!res.ok) throw new Error('Failed to continue job');
}

export function resultVideoUrl(id: string): string {
    return `${API_BASE}/api/jobs/${id}/result`;
}

export function originalVideoUrl(id: string): string {
    return `${API_BASE}/api/jobs/${id}/original`;
}

export function resultSrtUrl(id: string): string {
    return `${API_BASE}/api/jobs/${id}/srt`;
}

// ── Hindi dialogue module matrix ─────────────────────────────────────────
export interface DialogueChoice {
    id: string; label: string; description: string;
    cost: 'free' | 'free_tier' | 'paid'; cloud: boolean; tags: string[];
    available: boolean; missing: { name: string; fix: string }[]; notes: string[];
}
export interface DialogueStage {
    id: string; label: string; description: string; multi: boolean; required: boolean;
    default: string[]; choices: DialogueChoice[];
}
export interface DialoguePreset {
    id: string; name: string; description: string;
    selections?: Record<string, string[]>; params?: Record<string, unknown>;
}
export interface DialogueMatrix {
    stages: DialogueStage[];
    params: Record<string, { label: string; type: string; default: unknown; help?: string; min?: number; max?: number }>;
    presets: DialoguePreset[];
    default_preset: string;
    environment: { gpu: boolean | null; ollama: boolean | null; ollama_models: string[] };
}
export interface DialogueResolution {
    preset: string; selections: Record<string, string[]>; params: Record<string, unknown>;
    changes: { stage: string; action: string; choice: string; reason: string; fix: string }[];
    warnings: string[]; blocking: string[]; ok: boolean;
}
export type DialogueOverrides = Record<string, string[] | Record<string, unknown>>;

export async function fetchDialogueModules(sourceKind: 'url' | 'file' = 'url'): Promise<DialogueMatrix> {
    const res = await fetch(`${API_BASE}/api/dialogue/modules?source_kind=${sourceKind}`, { headers: { ...EXTRA_HEADERS } });
    if (!res.ok) throw new Error('Failed to load dialogue modules');
    return res.json();
}

export async function fetchDialoguePresets(): Promise<DialoguePreset[]> {
    const res = await fetch(`${API_BASE}/api/dialogue/presets`, { headers: { ...EXTRA_HEADERS } });
    if (!res.ok) throw new Error('Failed to load dialogue presets');
    return (await res.json()).presets;
}

export async function resolveDialogue(preset: string, overrides: DialogueOverrides,
    sourceKind: 'url' | 'file', files: Record<string, boolean> = {}): Promise<DialogueResolution> {
    const res = await fetch(`${API_BASE}/api/dialogue/resolve`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS },
        body: JSON.stringify({ preset, overrides, source_kind: sourceKind, files }),
    });
    if (!res.ok) throw new Error('Failed to resolve dialogue modules');
    return res.json();
}

export function dialogueReportUrl(id: string, fmt: 'md' | 'json' = 'md'): string {
    return `${API_BASE}/api/jobs/${id}/report?fmt=${fmt}`;
}

// ── Hindi dialogue review: pause before voicing / re-voice after a run ──
export interface ReviewTurn {
    turn_id: string;
    speaker_id: string;
    start: number;
    end: number;
    english: string;
    hindi: string;
    flags: string[];
    required: boolean;
    clip: string | null;         // file name in the job's clips folder (after_run only)
    overflow_s: number | null;   // how far the voiced line runs past its slot
    speaker_doubt?: string[];    // why the speaker of this line may be wrong (P05)
}
export interface ReviewSpeaker {
    speaker_id: string;
    voice_category: string;      // male_like | female_like | child_like | unknown
    category_confidence: number | null;
    total_speech_s: number;
    turns: number;
    provider: string;
    voice: string;
    pitch: string | null;
    variant?: string | number | null;
    reference_clip: string | null;
    override: boolean;           // the voice is a user choice, not the automatic one
}
export interface VoiceOption { voice: string; pitch: string | null; label: string; }
export interface ProviderVoiceOptions {
    male_like?: VoiceOption[];
    female_like?: VoiceOption[];
    paid?: boolean;
}
export type VoiceOptions = Record<string, ProviderVoiceOptions>;
export interface ReviewPacket {
    job_stage: 'before_voice' | 'after_run';
    turns: ReviewTurn[];
    speakers: ReviewSpeaker[];
    voice_options: VoiceOptions;
    media_duration: number;
    speaker_doubt_count?: number;
}
export interface VoiceOverride { provider: string; voice: string; pitch: string | null; }
export interface TurnEdit { hi?: string; speaker_id?: string; delete?: boolean; }
// Only what the user changed: every key is optional.
export interface DialogueEdits {
    turn_edits?: Record<string, TurnEdit>;
    voice_overrides?: Record<string, VoiceOverride | { category: 'male_like' | 'female_like' }>;
    speaker_merges?: Record<string, string>;
}
export interface DialogueOutputOptions {
    keep_original_audio: boolean;
    english_subtitles: boolean;
    burn_subtitles: boolean;
    container: 'mp4' | 'mkv';
}
export type DialogueRevoiceRequest = DialogueEdits & Partial<DialogueOutputOptions>;

// FastAPI errors: {"detail": "..."} or a 422 list of {loc, msg}.
async function errorDetail(res: Response, fallback: string): Promise<string> {
    const body = await res.json().catch(() => null);
    const d = body?.detail;
    if (typeof d === 'string' && d) return d;
    if (Array.isArray(d)) return d.map((e) => e?.msg || JSON.stringify(e)).join('; ') || fallback;
    return `${fallback} (HTTP ${res.status})`;
}

/** The job's review packet: the live one while paused, else the last run's. null = none. */
export async function getDialogueReview(jobId: string): Promise<ReviewPacket | null> {
    const res = await fetch(`${API_BASE}/api/jobs/${jobId}/dialogue/review`, {
        headers: { ...EXTRA_HEADERS }, cache: 'no-store',
    });
    if (res.status === 404) return null;
    if (!res.ok) throw new Error(await errorDetail(res, 'Failed to load the review'));
    return res.json();
}

/** Resume a dialogue job paused before voicing, with the user's edits. */
export async function submitDialogueReview(jobId: string, edits: DialogueEdits): Promise<unknown> {
    const res = await fetch(`${API_BASE}/api/jobs/${jobId}/dialogue/review`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS },
        body: JSON.stringify(edits),
    });
    if (!res.ok) throw new Error(await errorDetail(res, 'Failed to send the review'));
    return res.json().catch(() => ({}));
}

/** Re-voice a finished dialogue job from its own checkpoint (new run, same job). */
export async function revoiceDialogue(jobId: string, body: DialogueRevoiceRequest): Promise<{ status: string; revoices_left?: number }> {
    const res = await fetch(`${API_BASE}/api/jobs/${jobId}/dialogue/revoice`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS },
        body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(await errorDetail(res, 'Failed to start the re-voice'));
    return res.json();
}

/** Voices per TTS provider, same shape as a review packet's voice_options. */
export async function fetchDialogueVoices(): Promise<VoiceOptions> {
    const res = await fetch(`${API_BASE}/api/dialogue/voices`, { headers: { ...EXTRA_HEADERS } });
    if (!res.ok) throw new Error(await errorDetail(res, 'Failed to load the voices'));
    const data = await res.json();
    // Accept a wrapped answer too ({"voice_options": {...}} / {"providers": {...}}).
    return (data?.voice_options || data?.providers || data) as VoiceOptions;
}

/** A short Hindi sample in this voice. Returns an object URL: revoke it when done. */
export async function previewVoice(req: { provider: string; voice: string; pitch?: string | null; text?: string }): Promise<string> {
    const res = await fetch(`${API_BASE}/api/dialogue/voice-preview`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS },
        body: JSON.stringify(req),
    });
    if (!res.ok) throw new Error(await errorDetail(res, 'Voice preview failed'));
    return URL.createObjectURL(await res.blob());
}

/** A voiced line or speaker reference clip; `version` busts the browser cache after a re-voice. */
export function dialogueClipUrl(jobId: string, name: string, version?: string | number): string {
    const v = version != null ? `?v=${encodeURIComponent(String(version))}` : '';
    return `${API_BASE}/api/jobs/${jobId}/dialogue/clip/${encodeURIComponent(name)}${v}`;
}

export function sourceSrtUrl(id: string): string {
    return `${API_BASE}/api/jobs/${id}/source-srt`;
}

export async function uploadTranslatedSrt(id: string, file: File): Promise<{ id: string; state: string }> {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${API_BASE}/api/jobs/${id}/resume-with-srt`, {
        method: 'POST',
        headers: { ...EXTRA_HEADERS },
        body: form,
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Upload failed' }));
        throw new Error(err.detail || 'Failed to upload translated SRT');
    }
    return res.json();
}

// ── Saved Links (persistent) ─────────────────────────────────────────────────

export interface LinkPreset {
    source_language?: string;
    target_language?: string;
    asr_model?: string;
    translation_engine?: string;
    tts_rate?: string;
    mix_original?: boolean;
    original_volume?: number;
    use_cosyvoice?: boolean;
    use_chatterbox?: boolean;
    use_indic_parler?: boolean;
    use_sarvam_bulbul?: boolean;
    video_slow_to_match?: boolean;
    use_elevenlabs?: boolean;
    use_google_tts?: boolean;
    use_coqui_xtts?: boolean;
    use_fish_speech?: boolean;
    use_edge_tts?: boolean;
    multi_speaker?: boolean;
    transcribe_only?: boolean;
    audio_priority?: boolean;
    audio_untouchable?: boolean;
    post_tts_level?: string;
    audio_quality_mode?: string;
    enable_sentence_gap?: boolean;
    enable_duration_fit?: boolean;
    audio_bitrate?: string;
    encode_preset?: string;
    download_mode?: string;
    split_duration?: number;
    dub_duration?: number;
    fast_assemble?: boolean;
    dub_chain?: string[];
    enable_manual_review?: boolean;
    use_whisperx?: boolean;
    whisper_gpu_fallback?: boolean;
    whisper_fallback_model?: string;
    visual_transforms?: boolean;
    vx_hflip?: boolean;
    vx_hue?: number;
    vx_zoom?: number;
    simplify_english?: boolean;
    step_by_step?: boolean;
    use_new_pipeline?: boolean;
    enable_tts_verify_retry?: boolean;
    tts_truncation_threshold?: number;
    tts_word_match_verify?: boolean;
    tts_word_match_tolerance?: number;
    tts_word_match_model?: string;
    long_segment_trace?: boolean;
    long_segment_threshold_words?: number;
    tts_no_time_pressure?: boolean;
    tts_dynamic_workers?: boolean;
    tts_dynamic_min?: number;
    tts_dynamic_max?: number;
    tts_dynamic_start?: number;
    tts_rate_mode?: string;
    tts_rate_ceiling?: string;
    tts_rate_target_wpm?: number;
    keep_subject_english?: boolean;
    purge_on_new_url?: boolean;
    pipeline_mode?: string;
    srt_needs_translation?: boolean;
    // ── AV Sync + Segmenter ──
    av_sync_mode?: string;
    max_audio_speedup?: number;
    min_video_speed?: number;
    slot_verify?: string;
    use_global_stretch?: boolean;
    global_stretch_speedup?: number;
    segmenter?: string;
    segmenter_buffer_pct?: number;
    max_sentences_per_cue?: number;
    tts_chunk_words?: number;
    gap_mode?: string;
    tempo_match?: boolean;
    tempo_max_speedup?: number;
}

export interface SavedLink {
    id: string;
    url: string;
    title: string;
    added_at: number;
    preset?: LinkPreset;
    completed?: boolean;
    delivered?: number;
}

export async function getLinks(): Promise<SavedLink[]> {
    const res = await fetch(`${API_BASE}/api/links`, { headers: { ...EXTRA_HEADERS } });
    if (!res.ok) return [];
    return res.json();
}

export async function addLink(url: string, title?: string, preset?: LinkPreset): Promise<SavedLink[]> {
    const res = await fetch(`${API_BASE}/api/links`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS },
        body: JSON.stringify({ url, title, preset }),
    });
    if (!res.ok) return [];
    const data = await res.json();
    return data.links || [];
}

export async function updateLinkPreset(id: string, preset: LinkPreset): Promise<SavedLink[]> {
    const res = await fetch(`${API_BASE}/api/links/${id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS },
        body: JSON.stringify({ preset }),
    });
    if (!res.ok) return [];
    const data = await res.json();
    return data.links || [];
}

export async function deleteLink(id: string): Promise<SavedLink[]> {
    const res = await fetch(`${API_BASE}/api/links/${id}`, {
        method: 'DELETE',
        headers: { ...EXTRA_HEADERS },
    });
    if (!res.ok) return [];
    const data = await res.json();
    return data.links || [];
}

// ── Presets (named pipeline configurations) ─────────────────────────────────

export interface Preset {
    name: string;
    slug: string;
    description?: string;
    settings?: Record<string, unknown>;
    builtin?: boolean;
    /** Set when the preset uses a module that is switched off. */
    blocked?: string | null;
}

export async function getPresets(): Promise<Preset[]> {
    const res = await fetch(`${API_BASE}/api/presets`, { headers: { ...EXTRA_HEADERS } });
    if (!res.ok) return [];
    const data = await res.json();
    return data.presets || [];
}

export async function getBuiltinPresets(): Promise<Preset[]> {
    const res = await fetch(`${API_BASE}/api/presets/builtin`, { headers: { ...EXTRA_HEADERS } });
    if (!res.ok) return [];
    const data = await res.json();
    return data.presets || [];
}

export async function getBuiltinPreset(slug: string): Promise<Preset | null> {
    const res = await fetch(`${API_BASE}/api/presets/builtin/${slug}`, { headers: { ...EXTRA_HEADERS } });
    if (!res.ok) return null;
    return res.json();
}

export async function getPreset(slug: string): Promise<Preset | null> {
    const res = await fetch(`${API_BASE}/api/presets/${slug}`, { headers: { ...EXTRA_HEADERS } });
    if (!res.ok) return null;
    return res.json();
}

export async function savePreset(name: string, settings: Record<string, unknown>): Promise<Preset> {
    const res = await fetch(`${API_BASE}/api/presets`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS },
        body: JSON.stringify({ name, settings }),
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ error: 'Failed to save preset' }));
        throw new Error(err.error || 'Failed to save preset');
    }
    return res.json();
}

export async function deletePreset(slug: string): Promise<void> {
    const res = await fetch(`${API_BASE}/api/presets/${slug}`, {
        method: 'DELETE',
        headers: { ...EXTRA_HEADERS },
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ error: 'Failed to delete preset' }));
        throw new Error(err.error || 'Failed to delete preset');
    }
}

// ── Local Download + Upload (for remote backend) ────────────────────────────

export const isRemoteBackend = !!API_BASE;

export async function localDownloadAndDub(
    url: string,
    settings: Omit<JobCreateRequest, 'url'>,
): Promise<{ id: string }> {
    const res = await fetch('/api/local-dub', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url, ...settings }),
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Local download failed' }));
        throw new Error(err.detail || 'Failed to download and dub');
    }
    return res.json();
}

// ── SSE Helper (with ngrok header support) ──────────────────────────────────

export function subscribeToJobEvents(
    jobId: string,
    onEvent: (event: SSEEvent) => void,
    onError?: (error: Error) => void,
): () => void {
    // EventSource can't send custom headers, so use fetch-based SSE
    // for ngrok compatibility
    const controller = new AbortController();
    let stopped = false;

    (async () => {
        try {
            const res = await fetch(`${API_BASE}/api/jobs/${jobId}/events`, {
                headers: {
                    'Accept': 'text/event-stream',
                    ...EXTRA_HEADERS,
                },
                signal: controller.signal,
            });

            if (!res.ok || !res.body) {
                onError?.(new Error('SSE connection failed'));
                return;
            }

            const reader = res.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';

            while (!stopped) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop() || '';

                for (const line of lines) {
                    if (line.startsWith('data:')) {
                        const jsonStr = line.slice(5).trim();
                        if (!jsonStr) continue;
                        try {
                            const data: SSEEvent = JSON.parse(jsonStr);
                            onEvent(data);
                            if (data.type === 'complete') {
                                stopped = true;
                                return;
                            }
                        } catch {
                            // ignore parse errors
                        }
                    }
                }
            }
        } catch (err: any) {
            if (!stopped && err.name !== 'AbortError') {
                onError?.(new Error('SSE connection lost'));
            }
        }
    })();

    return () => {
        stopped = true;
        controller.abort();
    };
}

// ── Translation Glossary ─────────────────────────────────────────────────────

export async function getGlossary(): Promise<Record<string, string>> {
    const res = await fetch(`${API_BASE}/api/glossary`, { headers: EXTRA_HEADERS });
    if (!res.ok) return {};
    return res.json();
}

export async function addGlossaryEntry(english: string, hindi: string): Promise<Record<string, string>> {
    const res = await fetch(`${API_BASE}/api/glossary`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS },
        body: JSON.stringify({ english, hindi }),
    });
    const data = await res.json();
    return data.glossary || {};
}

export async function deleteGlossaryEntry(word: string): Promise<Record<string, string>> {
    const res = await fetch(`${API_BASE}/api/glossary/${encodeURIComponent(word)}`, {
        method: 'DELETE',
        headers: EXTRA_HEADERS,
    });
    const data = await res.json();
    return data.glossary || {};
}


// ── Module on/off matrix (backend/features.py) ─────────────────────────────

export interface FeatureModule {
    id: string;
    group: string;
    label: string;
    desc: string;
    on: boolean;
    default: boolean;
    overridden: boolean;
    locked: boolean;
    why: string;
}

export interface FeatureMatrix {
    profile: 'local' | 'hosted';
    groups: { id: string; label: string }[];
    modules: FeatureModule[];
}

export async function getFeatures(): Promise<FeatureMatrix> {
    const res = await fetch(`${API_BASE}/api/features`, { headers: { ...EXTRA_HEADERS }, cache: 'no-store' });
    if (!res.ok) throw new Error(`Could not load modules (HTTP ${res.status})`);
    return res.json();
}

export async function setFeature(id: string, on: boolean, adminToken?: string): Promise<{ id: string; on: boolean }> {
    const res = await fetch(`${API_BASE}/api/features/${encodeURIComponent(id)}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json', ...EXTRA_HEADERS, ...(adminToken ? { 'X-Admin-Token': adminToken } : {}) },
        body: JSON.stringify({ on }),
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        throw new Error(err.detail || `HTTP ${res.status}`);
    }
    return res.json();
}

export async function resetFeatures(adminToken?: string): Promise<FeatureMatrix> {
    const res = await fetch(`${API_BASE}/api/features/reset`, {
        method: 'POST',
        headers: { ...EXTRA_HEADERS, ...(adminToken ? { 'X-Admin-Token': adminToken } : {}) },
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        throw new Error(err.detail || `HTTP ${res.status}`);
    }
    return res.json();
}

// ── Accounts (W1) ──────────────────────────────────────────────────────────

export interface AuthUser { id: string; email: string; name: string }
export interface AuthConfig {
    profile: 'local' | 'hosted';
    required: boolean;
    google_client_id: string | null;
    email: boolean;
    email_is_local_log: boolean;
}
export interface SessionInfo { id: string; created_at: number; last_seen: number; expires_at: number; user_agent: string; method: string }
export interface CreditBalance { spendable_seconds: number; reserved_seconds: number; consumed_seconds: number; debt_seconds: number }

async function authFetch<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(`${API_BASE}${path}`, {
        credentials: 'include',
        ...init,
        headers: { ...(init?.body ? { 'Content-Type': 'application/json' } : {}), ...EXTRA_HEADERS, ...(init?.headers || {}) },
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        throw new Error(typeof err.detail === 'string' ? err.detail : `HTTP ${res.status}`);
    }
    return res.json();
}

export const getAuthConfig = () => authFetch<AuthConfig>('/api/auth/config');
export const getMe = () => authFetch<{ user: AuthUser | null }>('/api/auth/me');
export const emailStart = (email: string, consent = false) => authFetch<{ sent: boolean }>('/api/auth/email/start', { method: 'POST', body: JSON.stringify({ email, consent }) });
export const emailVerify = (email: string, code: string) => authFetch<{ user: AuthUser }>('/api/auth/email/verify', { method: 'POST', body: JSON.stringify({ email, code }) });
export const googleSignIn = (credential: string, consent = false) => authFetch<{ user: AuthUser }>('/api/auth/google', { method: 'POST', body: JSON.stringify({ credential, consent }) });
export const reviewerEnabled = () => authFetch<{ enabled: boolean }>('/api/auth/reviewer');
export const reviewerSignIn = (email: string, password: string, consent = false) => authFetch<{ user: AuthUser }>('/api/auth/reviewer', { method: 'POST', body: JSON.stringify({ email, password, consent }) });
export const signOut = () => authFetch<{ signed_out: boolean }>('/api/auth/logout', { method: 'POST' });
export const getSessions = () => authFetch<{ current: string; sessions: SessionInfo[] }>('/api/auth/sessions');
export const revokeSession = (id: string) => authFetch<{ revoked: number }>(`/api/auth/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' });
export const signOutEverywhere = () => authFetch<{ revoked: number }>('/api/auth/sessions/revoke-all', { method: 'POST' });
export const getBalance = () => authFetch<Record<'standard' | 'premium', CreditBalance>>('/api/account/balance');

// ── Creator submission (W2) ─────────────────────────────────────────────────

export interface DraftInfo {
    id: string; filename: string; size: number; sha256: string; duration: number; created_at: number;
    probe: { duration: number; container: string; video: { codec: string; width: number; height: number }[];
             audio: { codec: string; channels: number; language?: string }[]; rotation: number; warnings: string[] };
}
export interface QuoteInfo {
    id: string; interval: [number, number]; languages: string[]; minutes: number; expires_at: number;
    standard_seconds: number; premium_seconds: number; cash_seconds: number; cash_minor: number; tax_minor: number;
    notes: string[]; display: { cash: string; tax: string; tax_label?: string; currency?: string; standard: string; premium: string; billed: string };
}

const CHUNKED_ABOVE = 50 * 1024 * 1024;   // larger files go in pieces (the tunnel caps one request at 100 MB)

async function uploadChunked(file: File, onProgress?: (fraction: number) => void): Promise<DraftInfo> {
    const u = await authFetch<{ id: string; chunk_size: number; chunks: number; received: number[] }>(
        '/api/uploads', { method: 'POST', body: JSON.stringify({ filename: file.name, size: file.size }) });
    let done = 0;
    for (let i = 0; i < u.chunks; i++) {
        const piece = file.slice(i * u.chunk_size, Math.min(file.size, (i + 1) * u.chunk_size));
        for (let attempt = 1; ; attempt++) {           // a dropped piece is simply sent again
            try {
                const res = await fetch(`${API_BASE}/api/uploads/${u.id}/chunks/${i}`, {
                    method: 'PUT', body: piece, credentials: 'include', headers: { ...EXTRA_HEADERS } });
                if (res.ok) break;
                if (res.status < 500 && res.status !== 429) {
                    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
                    throw Object.assign(new Error(typeof err.detail === 'string' ? err.detail : `Upload failed (HTTP ${res.status})`), { fatal: true });
                }
                throw new Error(`HTTP ${res.status}`);
            } catch (e) {
                if ((e as { fatal?: boolean }).fatal || attempt >= 4) throw e;
                await new Promise((r) => setTimeout(r, 1000 * 2 ** attempt));
            }
        }
        done += piece.size;
        onProgress?.(done / file.size);
    }
    return authFetch<DraftInfo>(`/api/uploads/${u.id}/complete`, { method: 'POST' });
}

export async function uploadDraft(file: File, onProgress?: (fraction: number) => void): Promise<DraftInfo> {
    if (file.size > CHUNKED_ABOVE) return uploadChunked(file, onProgress);
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${API_BASE}/api/drafts`, { method: 'POST', body: form, credentials: 'include', headers: { ...EXTRA_HEADERS } });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        throw new Error(typeof err.detail === 'string' ? err.detail : `Upload failed (HTTP ${res.status})`);
    }
    return res.json();
}
export const getDraft = (id: string) => authFetch<DraftInfo>(`/api/drafts/${encodeURIComponent(id)}`);
export const getRights = () => authFetch<{ version: string; text: string }>('/api/rights');
export const getQuote = (body: { draft_id: string; languages: string[]; minutes: number; style: string; quality: string }) =>
    authFetch<QuoteInfo>('/api/quotes', { method: 'POST', body: JSON.stringify(body) });
export const submitDraft = (draftId: string, body: { quote_id: string; idempotency_key: string; rights_accepted: boolean; rights_version: string }) =>
    authFetch<{ id: string; duplicate: boolean }>(`/api/drafts/${encodeURIComponent(draftId)}/submit`, { method: 'POST', body: JSON.stringify(body) });

// ── Premium batches (W8) ──
export interface BatchChild {
    n: number; draft_id: string; filename: string; quote_id: string; premium_seconds: number;
    job_id: string | null; attempts: string[]; state?: string | null; closed?: string | null; error?: string | null;
}
export interface BatchInfo {
    id: string; status: 'quoted' | 'submitted'; minutes: number; languages: string[]; children: BatchChild[];
    premium_seconds: number; display: { premium: string }; created_at?: number;
    summary?: Record<string, number>;
}
export const createBatch = (body: { draft_ids: string[]; minutes: number }) =>
    authFetch<BatchInfo>('/api/batches', { method: 'POST', body: JSON.stringify(body) });
export const getBatch = (id: string) => authFetch<BatchInfo>(`/api/batches/${encodeURIComponent(id)}`);
export const listBatches = () => authFetch<BatchInfo[]>('/api/batches');
type BatchStart = { idempotency_key: string; rights_accepted: boolean; rights_version: string };
export const submitBatch = (id: string, body: BatchStart) =>
    authFetch<{ id: string; duplicate: boolean }>(`/api/batches/${encodeURIComponent(id)}/submit`, { method: 'POST', body: JSON.stringify(body) });
export const retryBatchFailures = (id: string, body: BatchStart) =>
    authFetch<{ id: string; retried: number }>(`/api/batches/${encodeURIComponent(id)}/retry-failed`, { method: 'POST', body: JSON.stringify(body) });

// ── Prepaid-time checkout (W5) ──
export interface PackInfo { id: string; credit_type: 'standard' | 'premium'; seconds: number; price_minor?: number; display?: { price: string; time: string; tax: string; tax_label?: string } }
export interface CatalogInfo {
    price_version: string | null; currency: string | null; country: string; on_sale: boolean;
    tax: { label: string; note: string }; currencies: string[];
    checkout: { configured: boolean; test_mode: boolean; simulated?: boolean; script_url?: string }; packs: PackInfo[];
}
export interface LanguageInfo {
    code: string; name: string; native: string; script: string; rtl: boolean; flagship: boolean;
    voice: string | null; fallback: string | null; available: boolean; sellable: boolean; missing: string;
}
export const getLanguages = () => authFetch<{ flagship: string; languages: LanguageInfo[] }>('/api/languages');
export const setBillingCountry = (country: string) =>
    authFetch<{ country: string; currency: string | null; on_sale: boolean }>('/api/account/billing-country', { method: 'PUT', body: JSON.stringify({ country }) });
export const COUNTRIES: [string, string][] = [
    ['IN', 'India'], ['US', 'United States'], ['GB', 'United Kingdom'], ['CA', 'Canada'], ['AU', 'Australia'],
    ['DE', 'Germany'], ['FR', 'France'], ['ES', 'Spain'], ['IT', 'Italy'], ['NL', 'Netherlands'], ['IE', 'Ireland'],
    ['BR', 'Brazil'], ['MX', 'Mexico'], ['AR', 'Argentina'], ['AE', 'United Arab Emirates'], ['SA', 'Saudi Arabia'],
    ['EG', 'Egypt'], ['NG', 'Nigeria'], ['ZA', 'South Africa'], ['KE', 'Kenya'], ['BD', 'Bangladesh'], ['PK', 'Pakistan'],
    ['LK', 'Sri Lanka'], ['NP', 'Nepal'], ['SG', 'Singapore'], ['MY', 'Malaysia'], ['ID', 'Indonesia'], ['PH', 'Philippines'],
    ['TH', 'Thailand'], ['VN', 'Vietnam'], ['JP', 'Japan'], ['KR', 'South Korea'], ['TR', 'Turkey'], ['PL', 'Poland'],
];
export interface CheckoutOrder {
    order_id: string; razorpay_order_id: string; key_id: string; amount_minor: number; currency: string; pack_id: string;
    display: { amount: string; tax: string; time: string }; test_mode: boolean; prefill: { email: string; name: string };
}
export interface OrderInfo {
    id: string; pack_id: string; credit_type: string; seconds: number; amount_minor: number; status: string;
    receipt_no: string | null; paid_at: number | null; display: { amount: string; tax: string; net: string; time: string };
    credit_note_no?: string | null;
}
export interface PlacesInfo { max: number; taken: number; left: number | null; free_minutes?: number }
export const getPlaces = () => authFetch<PlacesInfo>('/api/places');
export const getCatalog = (country?: string) =>
    authFetch<CatalogInfo>(country ? `/api/catalog?country=${encodeURIComponent(country)}` : '/api/catalog');
export interface GstBuyer { state_code?: string; gstin?: string; buyer_name?: string }
export const startCheckout = (pack_id: string, buyer: GstBuyer = {}) => authFetch<CheckoutOrder>('/api/checkout', { method: 'POST', body: JSON.stringify({ pack_id, ...buyer }) });
export const getGstStates = () => authFetch<{ states: { code: string; name: string }[]; seller_state: string }>('/api/gst/states');
export const creditNoteUrl = (orderId: string) => `${API_BASE}/api/account/credit-notes/${encodeURIComponent(orderId)}`;
export const verifyCheckout = (body: { razorpay_order_id: string; razorpay_payment_id: string; razorpay_signature: string }) =>
    authFetch<OrderInfo>('/api/checkout/verify', { method: 'POST', body: JSON.stringify(body) });
export const getOrders = () => authFetch<OrderInfo[]>('/api/account/orders');
export interface DeletionPlan {
    jobs: number; active_jobs: string[]; queued_funded: string[]; drafts: number; batches: number;
    unused_seconds: Record<string, number>; kept: string[];
}
export const getDeletionPlan = () => authFetch<DeletionPlan>('/api/account/deletion');
export const deleteAccount = (confirm_email: string) =>
    authFetch<{ deleted: boolean; jobs_removed: number }>('/api/account/delete', { method: 'POST', body: JSON.stringify({ confirm_email }) });
export const receiptUrl = (orderId: string) => `${API_BASE}/api/account/receipts/${encodeURIComponent(orderId)}`;

// ── Owner admin (ops/health.py) ──
export interface AdminAlert { key: string; level: 'critical' | 'warning'; text: string; at?: number; emailed?: boolean }
export interface AdminOverview {
    snapshot: {
        at: number;
        queue: { by_state: Record<string, number>; oldest_queued_s: number; expired_leases: number };
        jobs_24h: { total: number; failed: number; done: number; recent_failures: { id: string; error: string }[] };
        orders_30d: Record<string, { count: number; amount_minor: number }>;
        paid_by_currency_30d: { currency: string; paid: number; amount_minor: number }[];
        disk: { free_gb: number; total_gb: number };
        backup: { dir: string; last_at: number | null; age_h: number | null };
    };
    reconcile: Record<string, string[]>;
    alerts: AdminAlert[];
    recent_alerts: AdminAlert[];
    accounts?: { count: number; max: number; waitlist: { email: string; created_at: number }[] };
}
export const getAdminOverview = (token: string) =>
    authFetch<AdminOverview>('/api/admin/overview', { headers: { 'x-admin-token': token } });

// ── Owner dashboard (hosted /admin) ──
export interface DashRow { day: string; [k: string]: number | string }
export interface AdminDashboard {
    generated_at: number;
    revenue: { today: number; '7d': number; '30d': number; gst_30d: number; refunds_30d: number; orders_30d: number };
    customers: { accounts: number; paying_30d: number; signups_7d: number };
    time: { sold_sec: number; free_sec: number; used_sec: number; refunded_sec: number; unused_sec: number };
    time_where: Record<string, { name: string; hours: number }[]>;
    time_daily: { day: string; hours: number }[];
    top_customers: DashCustomer[];
    customer_list: DashCustomer[];
    jobs: { total_30d: number; done_30d: number; failed_30d: number; success_rate: number | null; avg_minutes: number | null;
            fail_reasons: { reason: string; count: number }[]; hours_dubbed_30d: number };
    providers: { daily: DashRow[]; by_stage: { provider: string; stage: string; unit: string; calls: number; qty: number; cost_inr: number }[];
                 by_job: { job_id: string; cost_inr: number }[]; failed_calls: number;
                 spent: { today: number; '7d': number; '30d': number };
                 balances: Record<string, { topped_up_inr: number; used_inr: number; left_inr: number }>; estimate_note: string };
    margin: { revenue_30d: number; provider_cost_30d: number; revenue_ex_gst_30d: number; cost_per_hour: number | null;
              daily: { day: string; revenue: number; provider_cost: number }[] };
    live: { running: { id: string; progress: number; step: string; started: number }[]; queued: number; watchdog_restarts: string[] };
    audit: { ts: number; action: string; target: string; reason: string }[];
    prev: { revenue: number; provider_cost: number; hours: number } | null;
    days: number;
}
export interface DashCustomer { id: string; email: string; joined: number; bought_sec: number; used_sec: number; last_activity: number; paying: boolean }
export const getAdminDashboard = (token: string, days = 30, auto = false) =>
    authFetch<AdminDashboard>(`/api/admin/dashboard?days=${days}${auto ? '&auto=1' : ''}`, { headers: { 'x-admin-token': token } });
export const revealCustomer = (token: string, id: string, reason: string) =>
    authFetch<{ email: string }>(`/api/admin/customers/${encodeURIComponent(id)}/reveal`, { method: 'POST', headers: { 'x-admin-token': token }, body: JSON.stringify({ reason }) });
export const addProviderTopup = (token: string, provider: string, amount_inr: number, note = '') =>
    authFetch<{ ok: boolean }>('/api/admin/provider-topup', { method: 'POST', headers: { 'x-admin-token': token }, body: JSON.stringify({ provider, amount_inr, note }) });
