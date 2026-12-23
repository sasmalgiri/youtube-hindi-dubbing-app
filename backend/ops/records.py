"""8-year financial records, encrypted, for a synced folder such as Google Drive.

    python -m ops.records export  [--state DIR] [--dest DIR]
    python -m ops.records decrypt FILE --out DIR
    python -m ops.records prune   [--dest DIR]

export   writes DEST/<YYYY-MM>/videodub_records_<YYYY-MM>.vdrec: one encrypted zip with
         consistent copies of payments.db, ledger.db, accounts.db and submission.db,
         invoices.csv (every paid, refunded or disputed order to date, with the buyer's
         email), receipts/<receipt no>.html and .pdf, and invoice_register.pdf (PDFs are
         printed with the Edge or Chrome already on Windows). Rewritten nightly, so the newest file of
         each month holds everything up to that month's end.
decrypt  turns a .vdrec back into its folder (needs the same password).
prune    deletes month folders whose financial year (April to March) ended more than
         8 years ago: tax law needs them that long, the DPDP Act says not longer.

The password is VOICEDUB_RECORDS_PASSWORD (backend/.env). Keep a copy of it somewhere
other than this PC: without it the records cannot be opened.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import os
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Optional

MAGIC = b"VDREC1"
KEEP_YEARS = 8
DBS = ("payments.db", "ledger.db", "accounts.db", "submission.db")
IST = 19_800


def _key(password: str, salt: bytes) -> bytes:
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
    return base64.urlsafe_b64encode(Scrypt(salt=salt, length=32, n=2 ** 15, r=8, p=1).derive(password.encode()))


def encrypt(data: bytes, password: str) -> bytes:
    from cryptography.fernet import Fernet
    salt = os.urandom(16)
    return MAGIC + salt + Fernet(_key(password, salt)).encrypt(data)


def decrypt_bytes(blob: bytes, password: str) -> bytes:
    from cryptography.fernet import Fernet
    if not blob.startswith(MAGIC):
        raise ValueError("not a VideoDub records file")
    salt = blob[len(MAGIC):len(MAGIC) + 16]
    return Fernet(_key(password, salt)).decrypt(blob[len(MAGIC) + 16:])


def _month(now: float) -> str:
    return time.strftime("%Y-%m", time.gmtime(now + IST))


def _snapshot(src: Path, dst: Path) -> None:
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    d = sqlite3.connect(str(dst))
    try:
        s.backup(d)
    finally:
        d.close()
        s.close()


def _invoices(state: Path) -> tuple[str, dict]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from billing import payments
    emails = {}
    if (state / "accounts.db").exists():
        c = sqlite3.connect(f"file:{state / 'accounts.db'}?mode=ro", uri=True)
        try:
            emails = dict(c.execute("SELECT id, email FROM users"))
        finally:
            c.close()
    out, receipts = io.StringIO(), {}
    w = csv.writer(out)
    w.writerow(["receipt_no", "paid_at_ist", "order_id", "status", "pack", "currency", "amount", "tax_included",
                "tax_label", "country", "buyer_email", "payment_id", "sac", "place_of_supply", "taxable_value",
                "cgst", "sgst", "igst", "buyer_gstin", "buyer_name", "credit_note_no", "refund_amount", "refunded_at_ist"])
    from billing import gst
    if not (state / "payments.db").exists():
        return out.getvalue(), receipts
    c = sqlite3.connect(f"file:{state / 'payments.db'}?mode=ro", uri=True)
    try:
        cur = c.execute("SELECT * FROM orders WHERE receipt_no IS NOT NULL ORDER BY paid_at, rowid")
        cols = [x[0] for x in cur.description]
        for r in cur.fetchall():
            o = dict(zip(cols, r))
            email = emails.get(o["owner_id"], "")
            w.writerow([o["receipt_no"], time.strftime("%Y-%m-%d %H:%M", time.gmtime((o["paid_at"] or 0) + IST)),
                        o["id"], o["status"], o["pack_id"], o["currency"], o["amount_minor"] / 100,
                        o["tax_minor"] / 100, o.get("tax_label", ""), o.get("country", ""), email, o["payment_id"],
                        *(_gst_cols(o, gst))])
            if o.get("credit_note_no"):
                try:
                    receipts[o["credit_note_no"]] = gst.credit_note_html(payments.PaymentStore._public(o), email)
                except Exception as e:
                    receipts[o["credit_note_no"]] = f"<p>credit note could not be rendered: {e}</p>"
            try:
                receipts[o["receipt_no"]] = payments.receipt_html(payments.PaymentStore._public(o), email)
            except Exception as e:          # a receipt that cannot render must not stop the CSV
                receipts[o["receipt_no"]] = f"<p>receipt could not be rendered: {e}</p>"
    finally:
        c.close()
    return out.getvalue(), receipts


_BROWSERS = (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def _browser() -> Optional[str]:
    return os.environ.get("VOICEDUB_PDF_BROWSER") or next((b for b in _BROWSERS if Path(b).exists()), None)


def html_to_pdf(html: str, out: Path, work: Path) -> bool:
    """Print HTML to PDF with headless Edge/Chrome (already on Windows). False if no browser or it fails."""
    import subprocess
    b = _browser()
    if not b:
        return False
    src = work / (out.stem + ".html")
    src.write_text(html, encoding="utf-8")
    try:
        subprocess.run([b, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={work / 'profile'}",
                        f"--print-to-pdf={out}", src.resolve().as_uri()],
                       capture_output=True, timeout=90, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.exists() and out.stat().st_size > 0


def _register_html(csv_text: str, upto: str) -> str:
    import html as h
    rows = list(csv.reader(io.StringIO(csv_text)))
    head, body = rows[0], rows[1:]
    seller = h.escape(os.environ.get("VOICEDUB_SELLER_NAME", "VideoDub"))
    gstin = h.escape(os.environ.get("VOICEDUB_SELLER_GSTIN", ""))
    total = sum(float(r[6]) for r in body if r[3] != "refunded") if body else 0.0
    tax = sum(float(r[7]) for r in body if r[3] != "refunded") if body else 0.0
    tr = "".join("<tr>" + "".join(f"<td>{h.escape(c)}</td>" for c in r) + "</tr>" for r in body)
    return (f"<!doctype html><meta charset='utf-8'><style>@page{{size:A4 landscape}}body{{font:9px Arial;margin:16px}}table{{border-collapse:collapse;width:100%}}"
            f"td,th{{border:1px solid #999;padding:3px 5px;text-align:left}}th{{background:#eee}}</style>"
            f"<h2>Invoice register</h2><p>{seller} · GSTIN {gstin}<br>All invoices up to {h.escape(upto)} · {len(body)} invoice(s) · "
            f"total {total:.2f} incl. tax {tax:.2f} (refunded orders excluded)</p>"
            f"<table><tr>{''.join(f'<th>{h.escape(c)}</th>' for c in head)}</tr>{tr}</table>")


def _gst_cols(o: dict, gst) -> list:
    india = (o.get("country") or "IN") == "IN"
    pos = gst.place_of_supply(o.get("state_code"), o.get("buyer_gstin")) if india else None
    sp = gst.split(int(o["tax_minor"]), pos) if india else {"cgst": 0, "sgst": 0, "igst": 0}
    refunded = gst.credit_amounts(o)["amount_minor"] / 100 if o.get("credit_note_no") else ""
    when = time.strftime("%Y-%m-%d %H:%M", time.gmtime(o["refunded_at"] + IST)) if o.get("refunded_at") else ""
    return [gst.sac() if india else "", f"{gst.STATES[pos]} ({pos})" if pos else "",
            (int(o["amount_minor"]) - int(o["tax_minor"])) / 100, sp["cgst"] / 100, sp["sgst"] / 100, sp["igst"] / 100,
            o.get("buyer_gstin") or "", o.get("buyer_name") or "", o.get("credit_note_no") or "", refunded, when]


def export(state: Path, dest: Path, password: str, now: Optional[float] = None, pdf: bool = True) -> Path:
    if not password or len(password) < 12:
        raise SystemExit("VOICEDUB_RECORDS_PASSWORD is missing or shorter than 12 characters")
    now = now or time.time()
    month = _month(now)
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in DBS:
            if (state / name).exists():
                _snapshot(state / name, Path(tmp) / name)
                z.write(Path(tmp) / name, name)
        csv_text, receipts = _invoices(state)
        z.writestr("invoices.csv", csv_text)
        upto = time.strftime('%d %b %Y', time.gmtime(now + IST))
        for no, html in receipts.items():
            z.writestr(f"receipts/{no.replace('/', '-')}.html", html)
        if pdf:
            work = Path(tmp) / "pdf"
            work.mkdir()
            made = 0
            for no, html in receipts.items():
                f = work / f"{no.replace('/', '-')}.pdf"
                if html_to_pdf(html, f, work):
                    z.write(f, f"receipts/{f.name}"); made += 1
            reg = work / "invoice_register.pdf"
            if html_to_pdf(_register_html(csv_text, upto), reg, work):
                z.write(reg, "invoice_register.pdf"); made += 1
            if not made and receipts:
                print("records: PDFs skipped (no Edge/Chrome found or printing failed); HTML and CSV are included", flush=True)
        z.writestr("README.txt", f"VideoDub financial records up to {time.strftime('%d %b %Y', time.gmtime(now + IST))}.\n"
                                  f"Keep until 31 March of the financial year's end + {KEEP_YEARS} years.\n")
    folder = dest / month
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"videodub_records_{month}.vdrec"
    part = final.with_suffix(".part")
    part.write_bytes(encrypt(buf.getvalue(), password))
    os.replace(part, final)                  # never a half-written file under the real name
    return final


def _fy_end_year(month: str) -> int:
    y, m = (int(x) for x in month.split("-"))
    return y + 1 if m >= 4 else y           # FY April..March ends 31 March of this year


def prune(dest: Path, now: Optional[float] = None) -> list:
    now = now or time.time()
    y, m = (int(x) for x in _month(now).split("-"))
    removed = []
    for d in sorted(p for p in dest.glob("????-??") if p.is_dir()):
        end_year = _fy_end_year(d.name)
        if (y, m) > (end_year + KEEP_YEARS, 3):   # past 31 March, FY end + 8 years
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
    return removed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ops.records")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("--state", default="."); e.add_argument("--dest")
    d = sub.add_parser("decrypt"); d.add_argument("file"); d.add_argument("--out", required=True)
    p = sub.add_parser("prune"); p.add_argument("--dest")
    a = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    except ImportError:
        pass
    pw = os.environ.get("VOICEDUB_RECORDS_PASSWORD", "")
    dest = Path(getattr(a, "dest", None) or os.environ.get("VOICEDUB_RECORDS_DIR") or "")
    if a.cmd in ("export", "prune") and not str(dest):
        raise SystemExit("Set VOICEDUB_RECORDS_DIR (e.g. G:\\My Drive\\VideoDub Records) or pass --dest")
    if a.cmd == "export":
        print(f"records: {export(Path(a.state), dest, pw)}")
        print(f"pruned: {prune(dest) or 'nothing'}")
    elif a.cmd == "prune":
        print(f"pruned: {prune(dest) or 'nothing'}")
    else:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(decrypt_bytes(Path(a.file).read_bytes(), pw))) as z:
            z.extractall(out)
        print(f"decrypted to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
