"""8-year encrypted financial records: export, decrypt round trip, wrong password fails, prune after FY + 8 years."""
import io
import time
import zipfile
from pathlib import Path

import pytest

from ops import records


def test_export_and_decrypt_round_trip(tmp_path):
    state = Path(__file__).resolve().parents[1]          # the real state dir: read-only snapshots
    out = records.export(state, tmp_path / "rec", "a-long-test-password")
    blob = out.read_bytes()
    assert blob.startswith(records.MAGIC) and b"invoices.csv" not in blob     # encrypted, not readable as is
    z = zipfile.ZipFile(io.BytesIO(records.decrypt_bytes(blob, "a-long-test-password")))
    names = z.namelist()
    assert "invoices.csv" in names and "payments.db" in names and "ledger.db" in names
    assert z.read("invoices.csv").decode().startswith("receipt_no,")
    with pytest.raises(Exception):
        records.decrypt_bytes(blob, "wrong-password-here")


def test_short_password_refused(tmp_path):
    with pytest.raises(SystemExit):
        records.export(tmp_path, tmp_path / "rec", "short")


def test_prune_keeps_eight_financial_years(tmp_path):
    for m in ("2026-12", "2027-03", "2027-04"):
        (tmp_path / m).mkdir()
    # FY 2026-27 (Apr 2026..Mar 2027) ends 31 Mar 2027; keep until 31 Mar 2035
    t = lambda s: time.mktime(time.strptime(s, "%Y-%m-%d"))
    assert records.prune(tmp_path, now=t("2035-03-15")) == []
    assert records.prune(tmp_path, now=t("2035-04-15")) == ["2026-12", "2027-03"]
    assert (tmp_path / "2027-04").exists()
