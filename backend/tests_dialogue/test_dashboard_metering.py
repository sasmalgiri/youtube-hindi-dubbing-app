"""Provider metering + owner dashboard: costs, attribution, masking, audit, pruning."""
import json, sqlite3, time
from pathlib import Path
from ops import metering, dashboard


def test_observe_and_costs(tmp_path):
    metering.init(tmp_path / "usage.db")
    metering.set_job("j1")
    metering.observe("https://api.groq.com/openai/v1/audio/transcriptions", 200, b"", {"duration": 3600, "model": "whisper-large-v3"})
    metering.observe("https://api.openai.com/v1/chat/completions", 200, b'{"model":"gpt-4.1-mini"}',
                     {"model": "gpt-4.1-mini", "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}})
    metering.observe("https://api.sarvam.ai/text-to-speech", 200, json.dumps({"text": "क" * 10000, "model": "bulbul:v3"}).encode(), None)
    metering.observe("https://api.sarvam.ai/text-to-speech", 500, json.dumps({"text": "abc"}).encode(), None)
    metering.observe("https://example.com/x", 200, b"", {})          # ignored
    metering.set_job(None)
    s = metering.summary(1)
    stages = {r["provider"] + "/" + r["stage"]: r for r in s["by_stage"]}
    assert set(stages) == {"groq/transcription", "openai/translation", "sarvam/voice"}
    p = metering.prices(); fx = p["usd_inr"]
    assert abs(stages["groq/transcription"]["cost_inr"] - 0.111 * fx) < 0.01
    assert abs(stages["openai/translation"]["cost_inr"] - 0.40 * fx) < 0.01
    assert abs(stages["sarvam/voice"]["cost_inr"] - 30) < 0.01
    assert s["failed_calls"] == 1
    assert s["by_job"][0]["job_id"] == "j1"


def test_topup_balance_and_alert(tmp_path):
    metering.init(tmp_path / "usage.db")
    metering.add_topup("sarvam", 100)
    metering.record("sarvam", "voice", "chars", 20000, "bulbul:v3")    # ₹60
    b = metering.summary(1)["balances"]["sarvam"]
    assert b["left_inr"] == 40
    assert metering.low_balance_alerts(50)


def test_prune_folds_into_daily(tmp_path):
    metering.init(tmp_path / "usage.db")
    old = int(time.time() - 100 * 86400)
    metering.record("groq", "translation", "tokens", 10, "x", ts=old)
    metering.record("groq", "translation", "tokens", 10, "x")
    assert metering.prune() == 1
    c = sqlite3.connect(tmp_path / "usage.db")
    assert c.execute("select count(*) from usage").fetchone()[0] == 1
    assert c.execute("select calls from usage_daily").fetchone()[0] == 1


def test_mask_and_reveal_audit(tmp_path):
    assert dashboard.mask_email("sasmal@gmail.com") == "sa•••@gmail.com"
    c = sqlite3.connect(tmp_path / "accounts.db")
    c.execute("create table users(id text, email text, google_sub text, name text, created_at int, deleted_at int)")
    c.execute("insert into users values ('u1','person@x.in',null,'',?,null)", (int(time.time()),)); c.commit(); c.close()
    d = dashboard.build(tmp_path, meter_summary={})
    assert d["customer_list"][0]["email"] == "pe•••@x.in"
    assert "person@x.in" not in json.dumps(d)
    assert dashboard.reveal(tmp_path, "u1") == "person@x.in"
    dashboard.audit(tmp_path, "reveal_email", "u1", "refund")
    assert dashboard.audit_log(tmp_path)[0]["action"] == "reveal_email"
