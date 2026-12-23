"""VOICEDUB_MAX_ACCOUNTS: new sign-ups past the cap go to a waitlist; existing accounts keep working."""
import pytest

import accounts


@pytest.fixture
def store(tmp_path, monkeypatch):
    sent = []
    s = accounts.AccountStore(tmp_path / "a.db", clock=lambda: 1_000_000, mailer=lambda e, c: sent.append(e))
    s.sent = sent
    yield s
    s.close()


def test_no_limit_by_default(store, monkeypatch):
    monkeypatch.delenv("VOICEDUB_MAX_ACCOUNTS", raising=False)
    for i in range(5):
        store._upsert_user(f"u{i}@x.com")
    assert store.account_count() == 5 and store.waitlist() == []


def test_cap_sends_new_people_to_waitlist(store, monkeypatch):
    monkeypatch.setenv("VOICEDUB_MAX_ACCOUNTS", "2")
    store._upsert_user("a@x.com")
    store._upsert_user("b@x.com")
    with pytest.raises(accounts.AuthError) as e:
        store.start_email("c@x.com")
    assert e.value.status == 403 and "full" in str(e.value)
    assert "c@x.com" not in store.sent                     # no code sent to someone who cannot get in
    with pytest.raises(accounts.AuthError):
        store._upsert_user("d@x.com", google_sub="g1")    # Google sign-in is capped too
    assert [w["email"] for w in store.waitlist()] == ["c@x.com", "d@x.com"]
    assert store.account_count() == 2


def test_existing_accounts_never_locked_out(store, monkeypatch):
    monkeypatch.setenv("VOICEDUB_MAX_ACCOUNTS", "1")
    store._upsert_user("a@x.com")
    store.start_email("a@x.com")                            # still gets a code
    assert store._upsert_user("a@x.com").email == "a@x.com"


def test_raising_the_cap_lets_people_in(store, monkeypatch):
    monkeypatch.setenv("VOICEDUB_MAX_ACCOUNTS", "1")
    store._upsert_user("a@x.com")
    with pytest.raises(accounts.AuthError):
        store._upsert_user("b@x.com")
    monkeypatch.setenv("VOICEDUB_MAX_ACCOUNTS", "2")
    assert store._upsert_user("b@x.com").email == "b@x.com"


def test_public_places_counts_only(monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_mod
    monkeypatch.setenv("VOICEDUB_MAX_ACCOUNTS", "50")
    monkeypatch.setattr(app_mod._accounts, "account_count", lambda: 12)
    r = TestClient(app_mod.app).get("/api/places").json()
    assert {k: r[k] for k in ("max", "taken", "left")} == {"max": 50, "taken": 12, "left": 38}
    monkeypatch.setattr(app_mod._accounts, "account_count", lambda: 60)
    assert TestClient(app_mod.app).get("/api/places").json()["left"] == 0


def test_free_sample_granted_once_hosted_only(monkeypatch, tmp_path):
    import app as app_mod
    from billing.ledger import Ledger
    monkeypatch.setattr(app_mod, "_ledger", lambda: Ledger(tmp_path / "l.db"))
    monkeypatch.setenv("VOICEDUB_PROFILE", "local")
    app_mod._ensure_trial("u_local")
    led = Ledger(tmp_path / "l.db")
    assert led.get("trial:u_local") is None
    monkeypatch.setenv("VOICEDUB_PROFILE", "hosted")
    for _ in range(3):                                   # reloads never grant twice
        app_mod._ensure_trial("u_1")
    assert led.balance("u_1", "standard").spendable == 300
    monkeypatch.setenv("VOICEDUB_FREE_SECONDS", "0")
    app_mod._ensure_trial("u_2")
    assert led.get("trial:u_2") is None
