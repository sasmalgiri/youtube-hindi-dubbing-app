"""Hosted retention: finished dubs and uploads are deleted after 24 h; active work is never touched."""
import time
from pathlib import Path

import pytest

import app as app_mod


@pytest.fixture
def hosted(monkeypatch):
    monkeypatch.setenv("VOICEDUB_PROFILE", "hosted")
    monkeypatch.setattr(app_mod._store, "save", lambda job: None)


def _job(tmp_path, jid, state, age_h):
    out = app_mod.OUTPUTS / jid
    out.mkdir(parents=True, exist_ok=True)
    video = tmp_path / f"{jid}.mp4"
    video.write_bytes(b"x")
    t = time.time() - age_h * 3600
    import os
    os.utime(video, (t, t)); os.utime(out, (t, t))
    j = app_mod.Job(id=jid)
    j.state = state; j.saved_video = str(video); j.created_at = t; j.owner_id = "u_cust"
    return j, video, out


def test_old_finished_job_files_deleted_new_and_running_kept(hosted, tmp_path, monkeypatch):
    old, old_v, old_d = _job(tmp_path, "ret_old", "done", 30)
    new, new_v, _ = _job(tmp_path, "ret_new", "done", 2)
    run, run_v, _ = _job(tmp_path, "ret_run", "running", 30)
    monkeypatch.setattr(app_mod, "JOBS", {j.id: j for j in (old, new, run)})
    monkeypatch.setattr(app_mod, "_submissions", lambda: type("S", (), {"purge_older_than": lambda self, c, in_use=None: 0})())
    r = app_mod.run_retention()
    assert r["jobs"] == 1
    assert not old_v.exists() and not old_d.exists() and old.files_deleted_at and old.saved_video is None
    assert new_v.exists() and new.files_deleted_at is None
    assert run_v.exists() and run.files_deleted_at is None
    assert app_mod.run_retention()["jobs"] == 0          # never twice


def test_local_profile_never_deletes(monkeypatch, tmp_path):
    monkeypatch.setenv("VOICEDUB_PROFILE", "local")
    old, old_v, _ = _job(tmp_path, "ret_local", "done", 300)
    monkeypatch.setattr(app_mod, "JOBS", {old.id: old})
    assert app_mod.run_retention() == {"jobs": 0, "uploads": 0} and old_v.exists()


def test_upload_purge_skips_files_in_use(tmp_path):
    import submission
    st = submission.SubmissionStore(tmp_path / "s.db", tmp_path / "drafts", clock=lambda: 1000)
    a = tmp_path / "drafts" / "a.mp4"; a.write_bytes(b"1")
    b = tmp_path / "drafts" / "b.mp4"; b.write_bytes(b"2")
    for did, p in (("d_a", a), ("d_b", b)):
        st._x("INSERT INTO drafts(id, owner_id, path, filename, size, sha256, duration, probe, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
              (did, "u_cust", str(p), p.name, 1, "h", 1.0, "{}", 1000))
    n = st.purge_older_than(5000, in_use={f"queued job reading {repr(str(b))}"})
    assert n == 1 and not a.exists() and b.exists()


def test_disk_guard_pauses_uploads(hosted, monkeypatch):
    from fastapi import HTTPException
    monkeypatch.setenv("VOICEDUB_MIN_FREE_GB", "100")
    monkeypatch.setattr(app_mod.shutil, "disk_usage", lambda p: type("U", (), {"free": 50 * 2**30})())
    with pytest.raises(HTTPException) as e:
        app_mod._disk_guard()
    assert e.value.status_code == 503
    monkeypatch.setattr(app_mod.shutil, "disk_usage", lambda p: type("U", (), {"free": 500 * 2**30})())
    app_mod._disk_guard()


def test_this_pcs_own_jobs_are_never_deleted(hosted, tmp_path, monkeypatch):
    """Desktop dubs (no owner account) live in the owner's own folders: retention must never touch them."""
    mine, v, _ = _job(tmp_path, "ret_mine", "done", 500)
    mine.owner_id = None
    monkeypatch.setattr(app_mod, "JOBS", {mine.id: mine})
    monkeypatch.setattr(app_mod, "_submissions", lambda: type("S", (), {"purge_older_than": lambda self, c, in_use=None: 0})())
    assert app_mod.run_retention()["jobs"] == 0 and v.exists() and mine.files_deleted_at is None
