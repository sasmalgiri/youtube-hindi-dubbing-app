"""DPDP: hosted sign-in needs a ticked consent; the agreed notice version is recorded; data summary download."""
import pytest
from fastapi.testclient import TestClient

import app as app_mod


def test_hosted_sign_in_refused_without_consent(monkeypatch):
    monkeypatch.setenv("VOICEDUB_PROFILE", "hosted")
    c = TestClient(app_mod.app)
    r = c.post("/api/auth/email/start", json={"email": "x@example.com"})
    assert r.status_code == 400 and "privacy notice" in r.json()["detail"]
    r = c.post("/api/auth/google", json={"credential": "abc"})
    assert r.status_code == 400


def test_local_profile_needs_no_consent(monkeypatch):
    monkeypatch.setenv("VOICEDUB_PROFILE", "local")
    app_mod._require_consent(False)          # no exception


def test_consent_recorded_once_per_notice_version(tmp_path):
    import accounts
    s = accounts.AccountStore(tmp_path / "a.db", clock=lambda: 100, mailer=lambda e, c: None)
    u = s._upsert_user("a@x.com")
    s.record_consent(u.id, "v1", "email")
    s.record_consent(u.id, "v1", "email")
    s.record_consent(u.id, "v2", "google")
    assert [c["notice"] for c in s.consents(u.id)] == ["v1", "v2"]
