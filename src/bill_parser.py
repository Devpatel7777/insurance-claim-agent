"""Strict Pydantic claim schemas and hospital bill PDF/TXT parser."""
from __future__ import annotations

import io
from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, Field
from pypdf import PdfReader

MANDATORY_DOCUMENTS = [
    "Discharge Summary",
    "Itemized Bill",
    "Payment Receipt",
    "Diagnostic Report",
]

IRDAI_NON_MEDICAL_KEYWORDS = (
    "admission", "registration", "file charge", "mrd", "toiletries",
    "soap", "toothbrush", "tissue", "slipper", "gloves", "mask", "apron",
    "thermometer", "ice bag", "hot water bag", "nebulizer", "attendant food",
    "visitor bed", "guest meal", "dietician", "photocopy", "courier",
)

SPECIFIC_ILLNESS_KEYWORDS = (
    "cataract", "hernia", "knee replacement", "joint replacement",
    "calculus", "kidney stone", "gallstone", "sinusitis", "piles", "fissure",
)

SPECIFIC_PED_KEYWORDS = (
    "diabetes", "hypertension", "asthma", "pre-existing", "pre existing",
)


class NonMedicalItem(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    amount: float = Field(..., ge=0, le=1_000_000)


class ClaimRequest(BaseModel):
    claim_id: str | None = Field(default=None, max_length=40)
    policy_plan: Literal["Silver", "Gold"] = "Silver"
    patient_age: int = Field(..., ge=0, le=120)
    policy_tenure_months: int = Field(..., ge=0, le=600)
    admission_type: Literal["illness", "accident", "emergency_surgery", "planned_specific_illness"] = "illness"
    diagnosis: str = Field(..., min_length=2, max_length=300)
    days_admitted: int = Field(..., ge=1, le=365)
    room_rent_per_day: float = Field(..., ge=0, le=500_000)
    doctor_and_procedures_inr: float = Field(..., ge=0, le=5_000_000)
    diagnostics_inr: float = Field(..., ge=0, le=2_000_000)
    pharmacy_inr: float = Field(..., ge=0, le=5_000_000)
    non_medical_items: list[NonMedicalItem] = Field(default_factory=list)
    submitted_docs: list[str] = Field(default_factory=list)


class HumanDecisionRequest(BaseModel):
    decision: Literal["APPROVE", "HOLD_FOR_DOCS", "REJECT"]
    reviewer_name: str = Field(..., min_length=2, max_length=80)
    notes: str = Field(default="", max_length=500)


class PolicyQueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    top_k: int = Field(default=4, ge=1, le=8)


def extract_uploaded_text(filename: str, content: bytes) -> str:
    """Safely extract text from an uploaded PDF or TXT hospital dossier."""
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise ValueError("Only PDF or TXT claim files are supported.")
    if not content or len(content) > 10 * 1024 * 1024:
        raise ValueError("File is empty or exceeds the 10 MB upload limit.")

    if suffix == ".txt":
        return content.decode("utf-8", errors="replace").strip()

    reader = PdfReader(io.BytesIO(content), strict=False)
    pages = [(pg.extract_text() or "").strip() for pg in reader.pages]
    text = "\n".join(p for p in pages if p)
    if not text:
        raise ValueError("No selectable text found in PDF (scanned images require OCR).")
    return text


def _has_marker(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _num_after(pattern: str, text: str, default: float = 0.0) -> float:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return default
    raw = m.group(1).replace(",", "").strip()
    try:
        return float(raw)
    except ValueError:
        return default


def _str_after(pattern: str, text: str, default: str = "") -> str:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    return m.group(1).strip() if m else default


def parse_claim_document(filename: str, content: bytes) -> ClaimRequest:
    """Parse structured fields and itemized charges from a hospital bill PDF or TXT."""
    text = extract_uploaded_text(filename, content)

    has_claim_structure = any(
        _has_marker(pat, text)
        for pat in (
            r"CLAIM_ID:",
            r"PATIENT_AGE:",
            r"ROOM_RENT_PER_DAY_INR:",
            r"Doctor\s*&\s*Procedure\s*Charges:",
            r"Diagnostic\s*&\s*Lab\s*Charges:",
            r"Pharmacy\s*&\s*IV\s*Medicines:",
        )
    )
    if not has_claim_structure:
        raise ValueError(
            "Unrecognized claim document format: missing hospital billing fields "
            "(PATIENT_AGE, ROOM_RENT_PER_DAY_INR, or itemized INR charges)."
        )

    claim_id = _str_after(r"CLAIM_ID:\s*([A-Z0-9-]+)", text, "") or None
    plan_raw = _str_after(r"POLICY_PLAN:\s*(Silver|Gold)", text, "")
    if not plan_raw:
        plan_raw = "Gold" if "healthguard gold" in text.lower() else "Silver"
    policy_plan: Literal["Silver", "Gold"] = "Gold" if plan_raw.lower() == "gold" else "Silver"

    age = int(_num_after(r"PATIENT_AGE:\s*(\d+)", text, 35))
    tenure = int(_num_after(r"TENURE_MONTHS:\s*(\d+)", text, 24))

    adm_raw = _str_after(r"ADMISSION_TYPE:\s*([a-z_]+)", text, "").lower()
    if adm_raw not in {"illness", "accident", "emergency_surgery", "planned_specific_illness"}:
        low = text.lower()
        if "accident" in low or "trauma" in low or "fracture" in low:
            adm_raw = "accident"
        elif any(kw in low for kw in SPECIFIC_ILLNESS_KEYWORDS):
            adm_raw = "planned_specific_illness"
        elif "emergency" in low:
            adm_raw = "emergency_surgery"
        else:
            adm_raw = "illness"

    diagnosis = _str_after(r"DIAGNOSIS:\s*([^\n]+)", text, "Hospital Inpatient Admission")
    days = max(1, int(_num_after(r"DAYS_ADMITTED:\s*(\d+)", text, 1)))
    room_per_day = _num_after(r"ROOM_RENT_PER_DAY_INR:\s*([\d,]+(?:\.\d+)?)", text, 4000.0)
    doctor_fee = _num_after(r"Doctor\s*&\s*Procedure\s*Charges:\s*(?:INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)", text, 0.0)
    diag_fee = _num_after(r"Diagnostic\s*&\s*Lab\s*Charges:\s*(?:INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)", text, 0.0)
    pharma_fee = _num_after(r"Pharmacy\s*&\s*IV\s*Medicines:\s*(?:INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)", text, 0.0)

    docs_line = _str_after(r"ATTACHED_DOCS:\s*([^\n]+)", text, "")
    if docs_line:
        submitted_docs = [d.strip() for d in docs_line.split(",") if d.strip()]
    else:
        submitted_docs = [doc for doc in MANDATORY_DOCUMENTS if doc.lower() in text.lower()]

    non_medical_items: list[NonMedicalItem] = []
    for m in re.finditer(r"^-\s*([^:\n]+?):\s*(?:INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)", text, flags=re.MULTILINE | re.IGNORECASE):
        item_name = m.group(1).strip()
        amt = float(m.group(2).replace(",", ""))
        if amt > 0 and ("none" not in item_name.lower()):
            non_medical_items.append(NonMedicalItem(name=item_name, amount=amt))

    # Fallback catch for unlabelled lines containing IRDAI excluded keywords
    if not non_medical_items:
        for line in text.splitlines():
            low_ln = line.lower()
            if any(kw in low_ln for kw in IRDAI_NON_MEDICAL_KEYWORDS):
                m_amt = re.search(r"(?:INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)", line, flags=re.IGNORECASE)
                if m_amt:
                    non_medical_items.append(
                        NonMedicalItem(
                            name=line.split(":")[0].strip(" -")[:80],
                            amount=float(m_amt.group(1).replace(",", "")),
                        )
                    )

    return ClaimRequest(
        claim_id=claim_id,
        policy_plan=policy_plan,
        patient_age=age,
        policy_tenure_months=tenure,
        admission_type=adm_raw,  # type: ignore[arg-type]
        diagnosis=diagnosis,
        days_admitted=days,
        room_rent_per_day=room_per_day,
        doctor_and_procedures_inr=doctor_fee,
        diagnostics_inr=diag_fee,
        pharmacy_inr=pharma_fee,
        non_medical_items=non_medical_items,
        submitted_docs=submitted_docs,
    )
