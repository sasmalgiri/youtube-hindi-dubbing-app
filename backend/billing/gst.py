"""India GST: place of supply, CGST+SGST vs IGST, GSTIN check, Tax Invoice and Credit Note (CGST Rules 46 and 53).

Prices are GST-inclusive; tax_minor (the total GST in an order) is already worked out by
billing.tax. This module only splits it and lays out the documents.
"""
from __future__ import annotations

import html
import os
import re
import time
from typing import Any, Dict, Optional

# GST state / union territory codes
STATES: Dict[str, str] = {
    "01": "Jammu and Kashmir", "02": "Himachal Pradesh", "03": "Punjab", "04": "Chandigarh", "05": "Uttarakhand",
    "06": "Haryana", "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh", "10": "Bihar", "11": "Sikkim",
    "12": "Arunachal Pradesh", "13": "Nagaland", "14": "Manipur", "15": "Mizoram", "16": "Tripura", "17": "Meghalaya",
    "18": "Assam", "19": "West Bengal", "20": "Jharkhand", "21": "Odisha", "22": "Chhattisgarh", "23": "Madhya Pradesh",
    "24": "Gujarat", "26": "Dadra and Nagar Haveli and Daman and Diu", "27": "Maharashtra", "29": "Karnataka",
    "30": "Goa", "31": "Lakshadweep", "32": "Kerala", "33": "Tamil Nadu", "34": "Puducherry",
    "35": "Andaman and Nicobar Islands", "36": "Telangana", "37": "Andhra Pradesh", "38": "Ladakh",
}
GSTIN_RE = re.compile(r"^[0-3][0-9][A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
IST = 19_800


def sac() -> str:
    return os.environ.get("VOICEDUB_SAC", "998439")


def seller_state() -> str:
    g = (os.environ.get("VOICEDUB_SELLER_GSTIN") or "").strip().upper()
    return g[:2] if len(g) >= 2 and g[:2] in STATES else "19"


def clean_gstin(gstin: Optional[str]) -> Optional[str]:
    """None for empty; ValueError for a malformed GSTIN or an unknown state code."""
    g = (gstin or "").strip().upper().replace(" ", "")
    if not g:
        return None
    if not GSTIN_RE.match(g) or g[:2] not in STATES:
        raise ValueError("That GSTIN does not look right (15 characters, e.g. 19ABCDE1234F1Z5)")
    return g


def place_of_supply(state_code: Optional[str], gstin: Optional[str]) -> str:
    """B2B: the buyer's GSTIN state. B2C: the state the buyer gave; with no address on record,
    the location of the supplier (IGST Act s.12(2)(b))."""
    if gstin:
        return gstin[:2]
    return state_code if state_code in STATES else seller_state()


def split(tax_minor: int, pos: Optional[str]) -> Dict[str, int]:
    """Intra-state supply: CGST + SGST halves. Inter-state (or unknown): IGST."""
    if pos and pos == seller_state():
        c = tax_minor // 2
        return {"cgst": c, "sgst": tax_minor - c, "igst": 0}
    return {"cgst": 0, "sgst": 0, "igst": tax_minor}


def _money(minor: int) -> str:
    return f"₹{minor / 100:,.2f}"


def _seller_block() -> str:
    e = html.escape
    return (f"<p><strong>{e(os.environ.get('VOICEDUB_SELLER_NAME', 'VideoDub'))}</strong><br>"
            f"{e(os.environ.get('VOICEDUB_SELLER_ADDRESS', ''))}<br>GSTIN {e(os.environ.get('VOICEDUB_SELLER_GSTIN', ''))}"
            f" · State {STATES.get(seller_state(), '')} ({seller_state()})</p>")


_STYLE = ("<style>body{font:13px system-ui,Arial,sans-serif;max-width:720px;margin:28px auto;padding:0 16px;color:#111}"
          "table{width:100%;border-collapse:collapse;margin-top:8px}td,th{padding:6px;border:1px solid #ccc;text-align:left}"
          "td.r,th.r{text-align:right}h1{margin-bottom:4px}.m{color:#555;font-size:12px}.s{color:#b45309}"
          "@media print{button{display:none}}</style>")


def _doc(o: Dict[str, Any], buyer_email: str, title: str, number: str, when: int, sign: str = "") -> str:
    e = html.escape
    pos = place_of_supply(o.get("state_code"), o.get("buyer_gstin"))
    tax = int(o["tax_minor"])
    net = int(o["amount_minor"]) - tax
    sp = split(tax, pos)
    kind = "Premium" if o["credit_type"] == "premium" else "Standard"
    hours = int(o["seconds"]) / 3600
    buyer = [f"Email: {e(buyer_email)}"]
    if o.get("buyer_name"):
        buyer.insert(0, f"<strong>{e(o['buyer_name'])}</strong>")
    if o.get("buyer_gstin"):
        buyer.append(f"GSTIN: {e(o['buyer_gstin'])}")
    if o.get("state_code") or o.get("buyer_gstin"):
        buyer.append(f"State: {e(STATES[pos])} ({pos})")
    rows = (f"<tr><td>1</td><td>{kind} prepaid AI video dubbing time ({hours:g} hour{'s' if hours != 1 else ''})</td>"
            f"<td>{e(sac())}</td><td class=r>{sign}{_money(net)}</td></tr>")
    tax_rows = ""
    if sp["igst"]:
        tax_rows = f"<tr><td colspan=3>IGST 18%</td><td class=r>{sign}{_money(sp['igst'])}</td></tr>"
    else:
        tax_rows = (f"<tr><td colspan=3>CGST 9%</td><td class=r>{sign}{_money(sp['cgst'])}</td></tr>"
                    f"<tr><td colspan=3>SGST 9%</td><td class=r>{sign}{_money(sp['sgst'])}</td></tr>")
    ref = ""
    if title == "Credit Note":
        ref = f"<br>Against Tax Invoice <strong>{e(o.get('receipt_no') or '')}</strong> dated {time.strftime('%d %b %Y', time.gmtime((o.get('paid_at') or 0) + IST))}"
    status = f"<p class=s>Status: {e(o['status'])}</p>" if title == "Tax Invoice" and o["status"] not in ("paid",) else ""
    return (f"<!doctype html><html><head><meta charset=utf-8><title>{title} {e(number)}</title>{_STYLE}</head><body>"
            f"<h1>{title}</h1><p class=m>Original for recipient</p>{_seller_block()}"
            f"<p>{title} no. <strong>{e(number)}</strong><br>Date {time.strftime('%d %b %Y %H:%M IST', time.gmtime(when + IST))}{ref}<br>"
            f"Place of supply: {e(STATES[pos])} ({pos}){'' if (o.get('state_code') or o.get('buyer_gstin')) else ' (location of supplier; buyer address not given)'}<br>"
            f"Reverse charge: No<br>Payment ref {e(o.get('payment_id') or '')}</p>"
            f"<p><strong>Billed to</strong><br>{'<br>'.join(buyer)}</p>{status}"
            f"<table><tr><th>#</th><th>Description</th><th>SAC</th><th class=r>Taxable value</th></tr>{rows}{tax_rows}"
            f"<tr><td colspan=3><strong>Total {'refunded' if sign else '(GST included)'}</strong></td>"
            f"<td class=r><strong>{sign}{_money(int(o['amount_minor']))}</strong></td></tr></table>"
            f"<p class=m>Computer-generated document; no signature required.</p>"
            f"<button onclick=\"print()\">Print / save as PDF</button></body></html>")


def invoice_html(o: Dict[str, Any], buyer_email: str) -> str:
    return _doc(o, buyer_email, "Tax Invoice", o.get("receipt_no") or "", int(o.get("paid_at") or 0))


def credit_amounts(o: Dict[str, Any]) -> Dict[str, int]:
    """A refund may be partial: the credit note covers the refunded amount, with GST in the same proportion."""
    amount = int(o["amount_minor"])
    refund = int(o.get("refund_minor") or amount)
    refund = max(0, min(refund, amount))
    tax = round(int(o["tax_minor"]) * refund / amount) if amount else 0
    return {"amount_minor": refund, "tax_minor": tax}


def credit_note_html(o: Dict[str, Any], buyer_email: str) -> str:
    c = dict(o, **credit_amounts(o))
    return _doc(c, buyer_email, "Credit Note", o.get("credit_note_no") or "", int(o.get("refunded_at") or 0), sign="−")
