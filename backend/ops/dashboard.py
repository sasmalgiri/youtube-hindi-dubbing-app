"""Owner dashboard aggregates (hosted /admin). Read-only over the state DBs.

DPDP: returns totals and masked emails only. A full email is revealed one customer
at a time through reveal(), which writes an audit row (who/when/why). No video,
transcript or translation content is ever read here.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

IST = 19800


def _day(ts: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ts + IST))


def mask_email(email: str) -> str:
    if not email or "@" not in email:
        return "•••"
    name, dom = email.split("@", 1)
    return (name[:2] + "•••@" + dom) if len(name) > 2 else (name[:1] + "•••@" + dom)


def _ro(path: Path) -> Optional[sqlite3.Connection]:
    if not path.exists():
        return None
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)


AUDIT_SCHEMA = """CREATE TABLE IF NOT EXISTS admin_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, action TEXT NOT NULL,
    target TEXT NOT NULL DEFAULT '', reason TEXT NOT NULL DEFAULT '', ip TEXT NOT NULL DEFAULT '');"""


def audit(state: Path, action: str, target: str = "", reason: str = "", ip: str = "") -> None:
    c = sqlite3.connect(str(state / "admin_audit.db"))
    try:
        c.executescript(AUDIT_SCHEMA)
        c.execute("INSERT INTO admin_audit(ts, action, target, reason, ip) VALUES (?,?,?,?,?)",
                  (int(time.time()), action, target[:80], reason[:300], ip[:64]))
        c.commit()
    finally:
        c.close()


def audit_log(state: Path, limit: int = 50) -> List[Dict[str, Any]]:
    c = sqlite3.connect(str(state / "admin_audit.db"))
    try:
        c.executescript(AUDIT_SCHEMA)
        return [{"ts": r[0], "action": r[1], "target": r[2], "reason": r[3]} for r in
                c.execute("SELECT ts, action, target, reason FROM admin_audit ORDER BY id DESC LIMIT ?", (limit,))]
    finally:
        c.close()


def _jobs(state: Path, since: int) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    c = _ro(state / "jobs.db")
    if c is None:
        return out
    try:
        for jid, st, payload, created, updated, owner in c.execute(
                "SELECT id, state, payload, created_at, updated_at, owner_id FROM jobs WHERE created_at>=?", (since,)):
            try:
                p = json.loads(payload or "{}")
            except Exception:
                p = {}
            req = p.get("original_req") or p.get("req") or {}
            if not isinstance(req, dict):
                req = {}
            mode = "voice per speaker" if (req.get("multi_speaker") or req.get("pipeline_mode") == "hindi_dialogue") else "one voice"
            scope = "first N minutes" if int(req.get("dub_duration") or 0) > 0 else "full video"
            out[jid] = {"id": jid, "state": st, "owner": owner, "created_at": created, "updated_at": updated,
                        "mode": mode, "scope": scope, "error": (p.get("error") or "")[:160],
                        "seconds": int((p.get("billing") or {}).get("seconds") or 0)}
    finally:
        c.close()
    return out


def build(state: Path, now: Optional[float] = None, days: int = 30,
          meter_summary: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    now = now or time.time()
    since = int(now - days * 86400)
    today = _day(now)
    week_ago = now - 7 * 86400
    days_list = [_day(now - i * 86400) for i in range(days - 1, -1, -1)]

    # ── revenue ──
    rev_daily = {d: 0.0 for d in days_list}
    revenue = {"today": 0.0, "7d": 0.0, "30d": 0.0, "gst_30d": 0.0, "refunds_30d": 0.0, "orders_30d": 0}
    paying = set()
    c = _ro(state / "payments.db")
    if c is not None:
        try:
            for owner, amt, tax, paid_at, refund, status in c.execute(
                    "SELECT owner_id, amount_minor, tax_minor, paid_at, COALESCE(refund_minor,0), status FROM orders "
                    "WHERE paid_at IS NOT NULL AND paid_at>=?", (since,)):
                inr = (amt or 0) / 100.0
                d = _day(paid_at)
                if d in rev_daily:
                    rev_daily[d] += inr
                revenue["30d"] += inr
                revenue["gst_30d"] += (tax or 0) / 100.0
                revenue["refunds_30d"] += (refund or 0) / 100.0
                revenue["orders_30d"] += 1
                if paid_at >= week_ago:
                    revenue["7d"] += inr
                if d == today:
                    revenue["today"] += inr
                paying.add(owner)
        finally:
            c.close()
    revenue = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in revenue.items()}

    # ── customer time (ledger) ──
    jobs = _jobs(state, since - 7 * 86400)
    time_totals = {"sold_sec": 0, "free_sec": 0, "used_sec": 0, "refunded_sec": 0}
    used_daily = {d: 0 for d in days_list}
    where: Dict[str, Dict[str, int]] = {"plan": {}, "voice mode": {}, "scope": {}}
    per_account: Dict[str, Dict[str, int]] = {}
    c = _ro(state / "ledger.db")
    if c is not None:
        try:
            for acct, kind, ctype, secs, sign, bkey, ref, created in c.execute(
                    "SELECT account_id, kind, credit_type, seconds, sign, business_key, ref, created_at FROM ledger"):
                a = per_account.setdefault(acct, {"bought": 0, "used": 0, "last": 0})
                a["last"] = max(a["last"], created)
                if kind == "grant":
                    if bkey.startswith("trial:"):
                        time_totals["free_sec"] += secs
                    else:
                        time_totals["sold_sec"] += secs
                        a["bought"] += secs
                elif kind == "settle":
                    time_totals["used_sec"] += secs
                    a["used"] += secs
                    if created >= since:
                        d = _day(created)
                        if d in used_daily:
                            used_daily[d] += secs
                        j = jobs.get(ref) or {}
                        for dim, val in (("plan", ctype), ("voice mode", j.get("mode", "unknown")),
                                         ("scope", j.get("scope", "unknown"))):
                            where[dim][val] = where[dim].get(val, 0) + secs
                elif kind in ("refund", "chargeback"):
                    time_totals["refunded_sec"] += secs
        finally:
            c.close()
    time_totals["unused_sec"] = max(0, time_totals["sold_sec"] + time_totals["free_sec"]
                                    - time_totals["used_sec"] - time_totals["refunded_sec"])

    # ── accounts ──
    customers: List[Dict[str, Any]] = []
    signups_7d = 0
    c = _ro(state / "accounts.db")
    if c is not None:
        try:
            for uid, email, created in c.execute(
                    "SELECT id, email, created_at FROM users WHERE deleted_at IS NULL ORDER BY created_at DESC"):
                if created >= week_ago:
                    signups_7d += 1
                a = per_account.get(uid, {})
                customers.append({"id": uid, "email": mask_email(email), "joined": created,
                                  "bought_sec": a.get("bought", 0), "used_sec": a.get("used", 0),
                                  "last_activity": a.get("last") or created, "paying": uid in paying})
        finally:
            c.close()

    # ── jobs ──
    recent = [j for j in jobs.values() if j["created_at"] >= since]
    done = [j for j in recent if j["state"] == "done"]
    failed = [j for j in recent if j["state"] in ("error", "failed")]
    durations = [j["updated_at"] - j["created_at"] for j in done if j["updated_at"] and j["created_at"]]
    reasons: Dict[str, int] = {}
    for j in failed:
        key = (j["error"] or "unknown").split(":")[0][:60]
        reasons[key] = reasons.get(key, 0) + 1
    finished = len(done) + len(failed)
    jobs_block = {"total_30d": len(recent), "done_30d": len(done), "failed_30d": len(failed),
                  "success_rate": round(len(done) / finished * 100, 1) if finished else None,
                  "avg_minutes": round(sum(durations) / len(durations) / 60, 1) if durations else None,
                  "fail_reasons": sorted(({"reason": k, "count": v} for k, v in reasons.items()), key=lambda r: -r["count"]),
                  "hours_dubbed_30d": round(sum(used_daily.values()) / 3600, 2)}

    # ── providers / margin ──
    ms = meter_summary or {}
    spend_by_day = {r["day"]: sum(v for k, v in r.items() if k != "day") for r in ms.get("daily", [])}
    margin_daily = [{"day": d, "revenue": round(rev_daily[d], 2), "provider_cost": round(spend_by_day.get(d, 0), 2)}
                    for d in days_list]
    cost_30d = round(sum(spend_by_day.get(d, 0) for d in days_list), 2)
    hours = jobs_block["hours_dubbed_30d"]

    return {
        "generated_at": int(now),
        "revenue": revenue,
        "customers": {"accounts": len(customers), "paying_30d": len(paying), "signups_7d": signups_7d},
        "time": {k: round(v / 3600, 2) for k, v in time_totals.items()},
        "time_where": {dim: [{"name": k, "hours": round(v / 3600, 2)} for k, v in sorted(vals.items(), key=lambda kv: -kv[1])]
                       for dim, vals in where.items()},
        "time_daily": [{"day": d, "hours": round(used_daily[d] / 3600, 2)} for d in days_list],
        "top_customers": sorted(customers, key=lambda r: -r["used_sec"])[:10],
        "customer_list": customers[:500],
        "jobs": jobs_block,
        "providers": ms,
        "margin": {"revenue_30d": revenue["30d"], "provider_cost_30d": cost_30d,
                   "revenue_ex_gst_30d": round(revenue["30d"] - revenue["gst_30d"], 2),
                   "cost_per_hour": round(cost_30d / hours, 2) if hours else None,
                   "daily": margin_daily},
    }


def reveal(state: Path, user_id: str) -> Optional[str]:
    c = _ro(state / "accounts.db")
    if c is None:
        return None
    try:
        r = c.execute("SELECT email FROM users WHERE id=? AND deleted_at IS NULL", (user_id,)).fetchone()
        return r[0] if r else None
    finally:
        c.close()


def totals_csv(data: Dict[str, Any]) -> str:
    """Totals only (no personal data) for the accountant."""
    lines = ["day,revenue_inr,provider_cost_inr,hours_dubbed"]
    hours = {r["day"]: r["hours"] for r in data["time_daily"]}
    for r in data["margin"]["daily"]:
        lines.append(f'{r["day"]},{r["revenue"]},{r["provider_cost"]},{hours.get(r["day"], 0)}')
    return "\n".join(lines) + "\n"
