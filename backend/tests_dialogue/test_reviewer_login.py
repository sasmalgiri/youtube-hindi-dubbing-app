"""Reviewer password sign-in: off by default, right password works, wrong fails, not in the cap."""
import pytest
from pathlib import Path
import accounts


def _store(tmp_path):
    return accounts.AccountStore(tmp_path / "a.db")


def test_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("VOICEDUB_REVIEWER_EMAIL", raising=False)
    monkeypatch.delenv("VOICEDUB_REVIEWER_PASSWORD", raising=False)
    with pytest.raises(accounts.AuthError) as e:
        _store(tmp_path).verify_reviewer("r@x.in", "anything")
    assert e.value.status == 404


def test_login_and_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEDUB_REVIEWER_EMAIL", "Rev@X.in")
    monkeypatch.setenv("VOICEDUB_REVIEWER_PASSWORD", "s3cret-pass-123")
    monkeypatch.setenv("VOICEDUB_MAX_ACCOUNTS", "1")
    st = _store(tmp_path)
    with pytest.raises(accounts.AuthError):
        st.verify_reviewer("rev@x.in", "wrong")
    tok = st.verify_reviewer("rev@x.in", "s3cret-pass-123")
    assert st.session(tok).user.email == "rev@x.in"
    assert st.account_count() == 0            # reviewer not counted
    st._upsert_user("real@x.in")              # the one real place still free
    assert st.account_count() == 1


def test_lockout(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEDUB_REVIEWER_EMAIL", "rev@x.in")
    monkeypatch.setenv("VOICEDUB_REVIEWER_PASSWORD", "pw-123456789")
    st = _store(tmp_path)
    for _ in range(10):
        with pytest.raises(accounts.AuthError):
            st.verify_reviewer("rev@x.in", "bad")
    with pytest.raises(accounts.AuthError) as e:
        st.verify_reviewer("rev@x.in", "pw-123456789")
    assert e.value.status == 429
