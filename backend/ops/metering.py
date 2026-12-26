"""Provider usage metering (Groq, OpenAI, Gemini, Sarvam, ElevenLabs).

Hooks the HTTP layer once (requests + httpx), so every call site is covered without
editing the pipeline. Per call it stores: time, provider, stage, model, quantity
(audio seconds / tokens / characters) and an ESTIMATED cost in INR from
ops/prices.json, plus the job that was running. It never stores request or response
content (no text, audio, transcripts or customer data).

DPDP: detail rows older than 90 days are folded into daily totals (prune()).
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

PRICES_PATH = Path(__file__).with_name("prices.json")
DETAIL_DAYS = 90

_lock = threading.Lock()
_db_path: Optional[Path] = None
_conn: Optional[sqlite3.Connection] = None
_current_job: Optional[str] = None     # hosted runs one pipeline at a time
_installed = False

SCHEMA = """
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL, job_id TEXT, provider TEXT NOT NULL, stage TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '', unit TEXT NOT NULL, qty REAL NOT NULL, cost_inr REAL NOT NULL,
    ok INTEGER NOT NULL DEFAULT 1);
CREATE INDEX IF NOT EXISTS usage_ts ON usage(ts);
CREATE TABLE IF NOT EXISTS usage_daily (
    day TEXT NOT NULL, provider TEXT NOT NULL, stage TEXT NOT NULL, unit TEXT NOT NULL,
    calls INTEGER NOT NULL, qty REAL NOT NULL, cost_inr REAL NOT NULL,
    PRIMARY KEY (day, provider, stage, unit));
CREATE TABLE IF NOT EXISTS topups (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, provider TEXT NOT NULL,
    amount_inr REAL NOT NULL, note TEXT NOT NULL DEFAULT '');
"""


def prices() -> Dict[str, Any]:
    try:
        return json.loads(PRICES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"usd_inr": 85.0}


def init(db_path: Path) -> None:
    global _db_path, _conn
    with _lock:
        _db_path = Path(db_path)
        _conn = sqlite3.connect(str(_db_path), check_same_thread=False, isolation_level=None)
        _conn.executescript(SCHEMA)


def set_job(job_id: Optional[str]) -> None:
    global _current_job
    _current_job = job_id


def current_job() -> Optional[str]:
    return _current_job


# ── cost model ──────────────────────────────────────────────────────────────
def _model_price(table: Dict[str, Any], model: str) -> Dict[str, float]:
    m = (model or "").lower()
    best = None
    for key, val in table.items():
        if key != "default" and key.lower() in m and (best is None or len(key) > len(best[0])):
            best = (key, val)
    return best[1] if best else table.get("default", {})


def cost_inr(provider: str, unit: str, qty: float, model: str = "", extra: Optional[Dict[str, float]] = None) -> float:
    p = prices()
    fx = float(p.get("usd_inr", 85.0))
    prov = p.get(provider, {})
    if unit == "audio_sec":
        rate = _model_price(prov.get("transcription", {}), model)
        return round(qty / 3600.0 * float(rate.get("usd_per_hour", 0)) * fx, 4)
    if unit == "tokens":
        rate = _model_price(prov.get("llm", {}), model)
        tin = (extra or {}).get("in", qty)
        tout = (extra or {}).get("out", 0)
        usd = tin / 1e6 * float(rate.get("usd_in_per_m", 0)) + tout / 1e6 * float(rate.get("usd_out_per_m", 0))
        return round(usd * fx, 4)
    if unit == "chars":
        rate = _model_price(prov.get("tts", {}), model)
        if "inr_per_10k_chars" in rate:
            return round(qty / 10000.0 * float(rate["inr_per_10k_chars"]), 4)
        return round(qty / 1e6 * float(rate.get("usd_per_m_chars", 0)) * fx, 4)
    return 0.0


def record(provider: str, stage: str, unit: str, qty: float, model: str = "", ok: bool = True,
           extra: Optional[Dict[str, float]] = None, job_id: Optional[str] = None, ts: Optional[int] = None) -> None:
    if _conn is None:
        return
    c = cost_inr(provider, unit, qty, model, extra) if ok else 0.0
    try:
        with _lock:
            _conn.execute("INSERT INTO usage(ts, job_id, provider, stage, model, unit, qty, cost_inr, ok) VALUES (?,?,?,?,?,?,?,?,?)",
                          (int(ts or time.time()), job_id if job_id is not None else _current_job, provider, stage,
                           model[:80], unit, float(qty), c, 1 if ok else 0))
    except Exception as e:                          # metering must never break a dub
        print(f"[METER] record failed: {e}", flush=True)


# ── HTTP observation ────────────────────────────────────────────────────────
_HOSTS = {"api.groq.com": "groq", "api.openai.com": "openai", "generativelanguage.googleapis.com": "gemini",
          "api.sarvam.ai": "sarvam", "api.elevenlabs.io": "elevenlabs", "api.cerebras.ai": "cerebras"}


def _json_body(raw: Any) -> Dict[str, Any]:
    try:
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", "ignore")
        if isinstance(raw, str) and raw.lstrip().startswith("{"):
            return json.loads(raw)
    except Exception:
        pass
    return {}


def observe(url: str, status: int, req_body: Any, resp_json: Any) -> None:
    """Turn one provider HTTP exchange into a usage row. Reads only sizes/counters."""
    try:
        u = urlparse(url)
        provider = _HOSTS.get(u.hostname or "")
        if not provider:
            return
        ok = 200 <= int(status) < 300
        path = u.path
        rj = resp_json if isinstance(resp_json, dict) else {}
        if "audio/transcriptions" in path or "speech-to-text" in path:
            model = str(rj.get("model") or "") or _guess_model(req_body) or "whisper-large-v3"
            record(provider, "transcription", "audio_sec", float(rj.get("duration") or 0), model, ok)
        elif "chat/completions" in path or ":generateContent" in path:
            usage = rj.get("usage") or {}
            tin = float(usage.get("prompt_tokens") or 0)
            tout = float(usage.get("completion_tokens") or 0)
            model = str(rj.get("model") or _json_body(req_body).get("model") or "")
            record(provider, "translation", "tokens", tin + tout, model, ok, extra={"in": tin, "out": tout})
        elif "text-to-speech" in path:
            body = _json_body(req_body)
            text = body.get("text") or body.get("inputs") or ""
            if isinstance(text, list):
                n = sum(len(str(t)) for t in text)
            else:
                n = len(str(text))
            model = str(body.get("model") or body.get("model_id") or "")
            record(provider, "voice", "chars", float(n), model, ok)
    except Exception as e:
        print(f"[METER] observe failed: {e}", flush=True)


def _guess_model(req_body: Any) -> str:
    try:
        raw = req_body if isinstance(req_body, (bytes, bytearray)) else b""
        i = raw.find(b'name="model"')
        if i >= 0:
            seg = raw[i:i + 200].split(b"\r\n\r\n", 1)[1]
            return seg.split(b"\r\n", 1)[0].decode("utf-8", "ignore")
    except Exception:
        pass
    return ""


def _resp_json(resp: Any) -> Any:
    try:
        ct = (resp.headers.get("content-type") or "").lower()
        if "json" in ct:
            return resp.json()
    except Exception:
        pass
    return None


def install() -> None:
    """Patch requests and httpx once. Safe to call many times."""
    global _installed
    if _installed:
        return
    _installed = True
    try:
        import requests
        orig_send = requests.Session.send

        def send(self, request, **kw):
            resp = orig_send(self, request, **kw)
            try:
                host = urlparse(request.url).hostname or ""
                if host in _HOSTS:
                    observe(request.url, resp.status_code, request.body, _resp_json(resp))
            except Exception:
                pass
            return resp
        requests.Session.send = send
    except Exception as e:
        print(f"[METER] requests hook failed: {e}", flush=True)
    try:
        import httpx
        orig_hsend = httpx.Client.send

        def hsend(self, request, **kw):
            resp = orig_hsend(self, request, **kw)
            try:
                if (request.url.host or "") in _HOSTS:
                    if not kw.get("stream"):
                        resp.read()
                    body = request.content if hasattr(request, "content") else b""
                    observe(str(request.url), resp.status_code, body, _resp_json(resp))
            except Exception:
                pass
            return resp
        httpx.Client.send = hsend
    except Exception as e:
        print(f"[METER] httpx hook failed: {e}", flush=True)


# ── queries ─────────────────────────────────────────────────────────────────
def _q(sql: str, args=()) -> List[tuple]:
    if _conn is None:
        return []
    with _lock:
        return _conn.execute(sql, args).fetchall()


def add_topup(provider: str, amount_inr: float, note: str = "") -> None:
    if _conn is None:
        return
    with _lock:
        _conn.execute("INSERT INTO topups(ts, provider, amount_inr, note) VALUES (?,?,?,?)",
                      (int(time.time()), provider, float(amount_inr), note[:200]))


def summary(days: int = 30, now: Optional[float] = None) -> Dict[str, Any]:
    now = now or time.time()
    since = int(now - days * 86400)
    day_expr = "strftime('%Y-%m-%d', ts, 'unixepoch', '+5 hours', '+30 minutes')"
    daily: Dict[str, Dict[str, float]] = {}
    for d, prov, cost in _q(f"SELECT {day_expr}, provider, SUM(cost_inr) FROM usage WHERE ts>=? GROUP BY 1,2", (since,)):
        daily.setdefault(d, {})[prov] = round(cost, 2)
    since_day = time.strftime("%Y-%m-%d", time.gmtime(since + 19800))
    for d, prov, cost in _q("SELECT day, provider, SUM(cost_inr) FROM usage_daily WHERE day>=? GROUP BY 1,2", (since_day,)):
        daily.setdefault(d, {})[prov] = round(daily.get(d, {}).get(prov, 0) + cost, 2)
    by_stage = {}
    for prov, stage, unit, calls, qty, cost in _q(
            "SELECT provider, stage, unit, COUNT(*), SUM(qty), SUM(cost_inr) FROM usage WHERE ts>=? GROUP BY 1,2,3", (since,)):
        by_stage[f"{prov}/{stage}"] = {"provider": prov, "stage": stage, "unit": unit, "calls": calls,
                                       "qty": round(qty or 0, 1), "cost_inr": round(cost or 0, 2)}
    by_job = [{"job_id": j, "cost_inr": round(c, 2)} for j, c in
              _q("SELECT job_id, SUM(cost_inr) FROM usage WHERE ts>=? AND job_id IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 200", (since,))]
    failed = _q("SELECT COUNT(*) FROM usage WHERE ts>=? AND ok=0", (since,))[0][0] if _conn else 0

    def spent(sec_back: int) -> float:
        r = _q("SELECT COALESCE(SUM(cost_inr),0) FROM usage WHERE ts>=?", (int(now - sec_back),))
        return round(r[0][0], 2) if r else 0.0
    today_start = int(now - ((now + 19800) % 86400))
    balances = {}
    for prov, total_in, first_ts in _q("SELECT provider, SUM(amount_inr), MIN(ts) FROM topups GROUP BY 1"):
        used = _q("SELECT COALESCE(SUM(cost_inr),0) FROM usage WHERE provider=? AND ts>=?", (prov, first_ts))[0][0]
        used += _q("SELECT COALESCE(SUM(cost_inr),0) FROM usage_daily WHERE provider=? AND day>=?",
                   (prov, time.strftime("%Y-%m-%d", time.gmtime(first_ts + 19800))))[0][0]
        balances[prov] = {"topped_up_inr": round(total_in, 2), "used_inr": round(used, 2),
                          "left_inr": round(total_in - used, 2)}
    return {"daily": [{"day": d, **v} for d, v in sorted(daily.items())],
            "by_stage": sorted(by_stage.values(), key=lambda r: -r["cost_inr"]),
            "by_job": by_job, "failed_calls": failed,
            "spent": {"today": round(_q("SELECT COALESCE(SUM(cost_inr),0) FROM usage WHERE ts>=?", (today_start,))[0][0], 2) if _conn else 0,
                      "7d": spent(7 * 86400), "30d": spent(30 * 86400)},
            "balances": balances, "estimate_note": "Costs are estimates from ops/prices.json; check against provider invoices."}


def low_balance_alerts(threshold_inr: Optional[float] = None) -> List[str]:
    thr = threshold_inr if threshold_inr is not None else float(os.environ.get("VOICEDUB_PROVIDER_LOW_INR", "500") or 500)
    return [f"{p} credit low: about ₹{b['left_inr']:.0f} left (estimate)"
            for p, b in summary(1)["balances"].items() if b["left_inr"] < thr]


def prune(now: Optional[float] = None) -> int:
    """Fold detail rows older than DETAIL_DAYS into usage_daily, then delete them."""
    if _conn is None:
        return 0
    cut = int((now or time.time()) - DETAIL_DAYS * 86400)
    day_expr = "strftime('%Y-%m-%d', ts, 'unixepoch', '+5 hours', '+30 minutes')"
    with _lock:
        _conn.execute("BEGIN IMMEDIATE")
        try:
            rows = _conn.execute(f"SELECT {day_expr}, provider, stage, unit, COUNT(*), SUM(qty), SUM(cost_inr) "
                                 "FROM usage WHERE ts<? GROUP BY 1,2,3,4", (cut,)).fetchall()
            for d, p, s, u, n, q, c in rows:
                _conn.execute("INSERT INTO usage_daily VALUES (?,?,?,?,?,?,?) ON CONFLICT(day,provider,stage,unit) DO UPDATE SET "
                              "calls=calls+excluded.calls, qty=qty+excluded.qty, cost_inr=cost_inr+excluded.cost_inr",
                              (d, p, s, u, n, q or 0, c or 0))
            n = _conn.execute("DELETE FROM usage WHERE ts<?", (cut,)).rowcount
            _conn.execute("COMMIT")
            return n
        except BaseException:
            _conn.execute("ROLLBACK")
            raise
