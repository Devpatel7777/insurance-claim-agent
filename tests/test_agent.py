"""End-to-end unit and FastAPI integration tests for HealthGuard Claim Agent."""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
# Force deterministic offline LLM path during unit tests unless explicitly overridden
os.environ.pop("GROQ_API_KEY", None)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
import pytest

import app.main as app_main
from src.audit_db import ClaimAuditDB
from src.bill_parser import parse_claim_document


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_main, "audit_db", ClaimAuditDB(tmp_path / "test_audit.db"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    return TestClient(app_main.app)


def test_health_and_metrics(client):
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["policy_chunks"] > 0

    m = client.get("/metrics")
    assert m.status_code == 200
    body = m.json()
    assert body["rag_benchmark"]["hybrid"]["source_hit_rate"] == 1.0
    assert body["rag_benchmark"]["hybrid"]["refusal_accuracy"] == 1.0
    assert body["claim_audit_benchmark"]["exact_payout_accuracy"] == 1.0


def test_sample_pdfs_parse_cleanly():
    raw_102 = (ROOT / "data" / "samples" / "CLM-2026-102_Apex_Bill.pdf").read_bytes()
    parsed = parse_claim_document("CLM-2026-102_Apex_Bill.pdf", raw_102)
    assert parsed.claim_id == "CLM-2026-102"
    assert parsed.policy_plan == "Silver"
    assert parsed.patient_age == 64
    assert parsed.room_rent_per_day == 8000.0
    assert "Payment Receipt" not in parsed.submitted_docs
    assert sum(x.amount for x in parsed.non_medical_items) == 2000.0


def test_bad_file_upload_rejected(client):
    res = client.post(
        "/evaluate-claim-pdf",
        files={"file": ("malware.exe", b"not a pdf", "application/octet-stream")},
    )
    assert res.status_code == 400


def test_policy_qa_citations_and_adversarial_refusal(client):
    ok = client.post(
        "/ask-policy",
        json={"question": "What is the Silver daily room rent limit and proportionate deduction?", "mode": "hybrid"},
    )
    assert ok.status_code == 200
    data_ok = ok.json()
    assert data_ok["refused"] is False
    assert "HealthGuard_Silver_Policy.pdf" in {c["source"] for c in data_ok["citations"]}

    # Adversarial off-topic query intentionally borrowing policy plan name
    trap = client.post(
        "/ask-policy",
        json={"question": "Does HealthGuard Gold cover two-wheeler motor bumper repair?", "mode": "hybrid"},
    )
    assert trap.status_code == 200
    assert trap.json()["refused"] is True
    assert trap.json()["citations"] == []


def test_claim_pdf_upload_and_human_hitl_audit(client):
    pdf_bytes = (ROOT / "data" / "samples" / "CLM-2026-101_MetroCare_Bill.pdf").read_bytes()
    eval_res = client.post(
        "/evaluate-claim-pdf",
        files={"file": ("CLM-2026-101_MetroCare_Bill.pdf", pdf_bytes, "application/pdf")},
    )
    assert eval_res.status_code == 200
    report = eval_res.json()
    assert report["recommended_status"] == "APPROVE_RECOMMENDED"
    assert report["net_payable_inr"] == 92000.0
    assert report["workflow_status"] == "AWAITING_HUMAN_APPROVAL"
    assert len(report["trace"]) == 4

    hitl = client.post(
        f"/claims/{report['claim_id']}/decision",
        json={"decision": "APPROVE", "reviewer_name": "Dev Patel", "notes": "Verified all 4 docs."},
    )
    assert hitl.status_code == 200
    assert hitl.json()["workflow_status"] == "HUMAN_APPROVED"
    assert hitl.json()["reviewer_name"] == "Dev Patel"
    assert hitl.json().get("langgraph_resumed") is True

    ledger = client.get("/audit-log").json()["entries"]
    assert any(x["claim_id"] == report["claim_id"] and x["workflow_status"] == "HUMAN_APPROVED" for x in ledger)


def test_unrecognized_pdf_and_sum_insured_cap(client):
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 10, "Random Restaurant Receipt Total Rs 500")
    raw = bytes(pdf.output())
    bad_pdf = client.post("/evaluate-claim-pdf", files={"file": ("receipt.pdf", raw, "application/pdf")})
    assert bad_pdf.status_code == 400

    big_claim = client.post(
        "/evaluate-claim",
        json={
            "claim_id": "CLM-BIG-CAP",
            "policy_plan": "Silver",
            "patient_age": 42,
            "policy_tenure_months": 36,
            "admission_type": "emergency_surgery",
            "diagnosis": "Cardiac Bypass Surgery",
            "days_admitted": 10,
            "room_rent_per_day": 5000,
            "doctor_and_procedures_inr": 650000,
            "diagnostics_inr": 50000,
            "pharmacy_inr": 40000,
            "non_medical_items": [],
            "submitted_docs": ["Discharge Summary", "Itemized Bill", "Payment Receipt", "Diagnostic Report"],
        },
    )
    assert big_claim.status_code == 200
    assert big_claim.json()["net_payable_inr"] == 500000.0


def test_missing_claim_decision_returns_404(client):
    res = client.post(
        "/claims/DOES-NOT-EXIST/decision",
        json={"decision": "REJECT", "reviewer_name": "Officer"},
    )
    assert res.status_code == 404


def test_waiting_period_cataract_and_accident_waiver(client):
    cat_res = client.post(
        "/evaluate-claim",
        json={
            "claim_id": "CLM-TEST-CAT",
            "policy_plan": "Silver",
            "patient_age": 58,
            "policy_tenure_months": 11,
            "admission_type": "planned_specific_illness",
            "diagnosis": "Right Eye Cataract",
            "days_admitted": 1,
            "room_rent_per_day": 3500,
            "doctor_and_procedures_inr": 28500,
            "diagnostics_inr": 3500,
            "pharmacy_inr": 6500,
            "non_medical_items": [],
            "submitted_docs": ["Discharge Summary", "Itemized Bill", "Payment Receipt", "Diagnostic Report"],
        },
    )
    assert cat_res.status_code == 200
    assert cat_res.json()["recommended_status"] == "REJECT_RECOMMENDED"
    assert cat_res.json()["net_payable_inr"] == 0.0

    acc_res = client.post(
        "/evaluate-claim",
        json={
            "claim_id": "CLM-TEST-ACC",
            "policy_plan": "Silver",
            "patient_age": 29,
            "policy_tenure_months": 0,
            "admission_type": "accident",
            "diagnosis": "Road Accident Fracture",
            "days_admitted": 2,
            "room_rent_per_day": 4500,
            "doctor_and_procedures_inr": 35000,
            "diagnostics_inr": 6000,
            "pharmacy_inr": 5000,
            "non_medical_items": [{"name": "Admission Fee", "amount": 500}],
            "submitted_docs": ["Discharge Summary", "Itemized Bill", "Payment Receipt", "Diagnostic Report"],
        },
    )
    assert acc_res.status_code == 200
    assert acc_res.json()["recommended_status"] == "APPROVE_RECOMMENDED"
    assert acc_res.json()["net_payable_inr"] == 55000.0
