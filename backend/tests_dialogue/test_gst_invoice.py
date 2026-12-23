"""GST Tax Invoice / Credit Note: place of supply, CGST+SGST vs IGST, GSTIN, credit notes on refunds, emails once."""
import pytest

from billing import gst
from billing import payments as P
from billing.ledger import Ledger
from tests_dialogue.test_payments import pay, sig, hook, captured  # noqa: F401
from tests_dialogue.test_submission import env  # noqa: F401


@pytest.fixture(autouse=True)
def seller(monkeypatch):
    monkeypatch.setenv("VOICEDUB_SELLER_GSTIN", "19AAICE8830D1ZJ")
    monkeypatch.setenv("VOICEDUB_SELLER_NAME", "TEST SELLER PVT LTD")


def test_split_intra_and_inter_state():
    assert gst.split(7627, "19") == {"cgst": 3813, "sgst": 3814, "igst": 0}
    assert gst.split(7627, "27") == {"cgst": 0, "sgst": 0, "igst": 7627}
    assert gst.place_of_supply(None, None) == "19"            # no address: location of supplier
    assert gst.place_of_supply("27", "29ABCDE1234F1Z5") == "29"  # B2B: GSTIN state wins


def test_gstin_validation():
    assert gst.clean_gstin(" 29abcde1234f1z5 ") == "29ABCDE1234F1Z5"
    assert gst.clean_gstin("") is None
    with pytest.raises(ValueError):
        gst.clean_gstin("29ABCDE1234")
    with pytest.raises(ValueError):
        gst.clean_gstin("99ABCDE1234F1Z5")                     # unknown state code


def _buy(pay, body):
    c, uid = pay["client"]("g@example.com")
    r = c.post("/api/checkout", json=body)
    assert r.status_code == 200, r.text
    o = r.json()
    r2 = c.post("/api/checkout/verify", json={"razorpay_order_id": o["razorpay_order_id"], "razorpay_payment_id": "pay_g1",
                                              "razorpay_signature": sig(o["razorpay_order_id"], "pay_g1")})
    assert r2.status_code == 200, r2.text
    return c, uid, o


def test_invoice_inter_state_igst_and_emailed_once(pay):
    sent = []
    pay["app"]._payments_store._store.on_paid = lambda row: sent.append(row["receipt_no"])
    c, uid, o = _buy(pay, {"pack_id": "std_1h", "state_code": "27"})
    h = c.get(f"/api/account/receipts/{o['order_id']}").text
    assert "Tax Invoice" in h and "998439" in h and "Maharashtra (27)" in h and "IGST 18%" in h and "CGST" not in h
    # webhook for the same payment: no second invoice email
    hook(c, "payment.captured", captured(o["razorpay_order_id"], "pay_g1", o["amount_minor"]), eid="e1")
    assert len(sent) == 1


def test_invoice_west_bengal_cgst_sgst(pay):
    c, uid, o = _buy(pay, {"pack_id": "std_1h", "state_code": "19"})
    h = c.get(f"/api/account/receipts/{o['order_id']}").text
    assert "CGST 9%" in h and "SGST 9%" in h and "IGST" not in h


def test_b2b_needs_name_and_valid_gstin(pay):
    c, _ = pay["client"]("b@example.com")
    assert c.post("/api/checkout", json={"pack_id": "std_1h", "gstin": "29ABCDE1234F1Z5"}).status_code == 422
    assert c.post("/api/checkout", json={"pack_id": "std_1h", "gstin": "bad", "buyer_name": "X"}).status_code == 422
    r = c.post("/api/checkout", json={"pack_id": "std_1h", "gstin": "29ABCDE1234F1Z5", "buyer_name": "Acme Pvt Ltd"})
    assert r.status_code == 200


def test_partial_refund_issues_one_credit_note(pay):
    notes = []
    pay["app"]._payments_store._store.on_refunded = lambda row: notes.append(row["credit_note_no"])
    c, uid, o = _buy(pay, {"pack_id": "std_1h", "state_code": "19"})
    refund = {"refund": {"entity": {"id": "rfnd_1", "payment_id": "pay_g1", "amount": 25000}}}
    hook(c, "refund.processed", refund, eid="r1")
    hook(c, "refund.processed", refund, eid="r2")                # retried delivery
    assert len(notes) == 1 and notes[0].startswith("VDCN/")
    h = c.get(f"/api/account/credit-notes/{o['order_id']}").text
    assert "Credit Note" in h and "−₹250.00" in h and o and "Against Tax Invoice" in h
