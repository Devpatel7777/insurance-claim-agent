"""Generate synthetic health insurance policy PDFs, hospital bill PDFs, and eval cases."""
from __future__ import annotations

import json
from pathlib import Path
from fpdf import FPDF

ROOT_DIR = Path(__file__).resolve().parent.parent
POLICY_DIR = ROOT_DIR / "data" / "policies"
SAMPLE_DIR = ROOT_DIR / "data" / "samples"
EVAL_PATH = ROOT_DIR / "data" / "eval_questions.json"


def _write_pdf(out_path: Path, title: str, subtitle: str, pages: list[list[tuple[str, str]]]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    for page_idx, sections in enumerate(pages, start=1):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 5, f"{subtitle}  |  Page {page_idx} of {len(pages)}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)
        for heading, body in sections:
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 7, heading, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 5.5, body.strip())
            pdf.ln(3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))


def build_policy_pdfs() -> None:
    silver_pages = [
        [
            (
                "Clause 1.1: Plan Identity & Base Sum Insured",
                "Plan Name: HealthGuard Silver Family Floater (Synthetic Benchmark Policy). "
                "Base Annual Sum Insured: INR 500,000. Coverage applies to inpatient hospitalization exceeding 24 continuous hours "
                "and specified daycare procedures performed in registered hospitals across India.",
            ),
            (
                "Clause 2.1: Room Rent Cap & Proportionate Deduction Rule",
                "Under HealthGuard Silver, standard room rent (including nursing charges) is capped at INR 5,000 per day "
                "(1% of Base Sum Insured). Intensive Care Unit (ICU) charges are capped at INR 10,000 per day.\n"
                "Proportionate Deduction: If the insured chooses a hospital room exceeding INR 5,000 per day, then all associated "
                "hospital charges - specifically doctor visit fees, surgeon fees, diagnostic investigations, and OT charges "
                "(excluding pharmacy consumables and medical implants billed at MRP) - shall be reduced proportionally using "
                "the ratio (Allowed Room Limit / Actual Daily Room Rent).",
            ),
        ],
        [
            (
                "Clause 3.1: Waiting Periods (30-Day Initial, 24-Month Specific, 36-Month PED)",
                "1) 30-Day Initial Waiting Period: Claims arising from any illness contracted within the first 30 days from policy "
                "inception are excluded. Exception: Claims arising directly from an Accidental bodily injury are covered from Day 1.\n"
                "2) 24-Month Specific Illness Waiting Period: Expenses for listed planned conditions - Cataract, Hernia, Knee or Joint "
                "Replacement, Kidney or Gallbladder Calculus (Stones), Sinusitis, and Piles/Fissure - carry a mandatory 24-month continuous "
                "waiting period under HealthGuard Silver.\n"
                "3) 36-Month Pre-Existing Disease (PED) Period: Chronic pre-existing conditions declared at onboarding (Diabetes, "
                "Hypertension, Asthma) require 36 months of continuous renewals before claim eligibility.",
            ),
            (
                "Clause 3.2: Senior Citizen Co-Payment Rule",
                "For any claimant aged 60 years or above at the time of admission under HealthGuard Silver, a mandatory 20% "
                "Co-Payment applies on the net admissible claim amount after room-rent proportionate deductions and non-medical exclusions.",
            ),
        ],
        [
            (
                "Clause 4.1: Pre-Hospitalization, Post-Hospitalization & Ambulance",
                "HealthGuard Silver covers medically necessary diagnostic and consultation costs incurred up to 30 days prior to admission "
                "and 60 days post-discharge directly related to the hospitalized condition. Emergency road ambulance charges are capped at "
                "INR 2,000 per hospitalization.",
            ),
            (
                "Clause 5.1: Mandatory Reimbursement Documentation Checklist",
                "Every reimbursement claim submission must include four mandatory documents:\n"
                "1. Signed Discharge Summary detailing diagnosis, treatment given, and admission/discharge dates.\n"
                "2. Itemized Hospital Bill with line-by-line breakup (room rent, doctor fees, pharmacy, diagnostics).\n"
                "3. Stamped Official Payment Receipt matching settled hospital amount.\n"
                "4. Supporting Diagnostic Lab or Radiology Reports confirming the primary diagnosis.\n"
                "Incomplete submissions missing any required document must be placed on HOLD_FOR_DOCS pending submission.",
            ),
        ],
    ]
    _write_pdf(
        POLICY_DIR / "HealthGuard_Silver_Policy.pdf",
        "HealthGuard Silver - Health Insurance Policy Wording",
        "Synthetic Reference Wording | Policy Code: HG-SLV-2026",
        silver_pages,
    )

    gold_pages = [
        [
            (
                "Clause 1.1: Plan Identity & Base Sum Insured",
                "Plan Name: HealthGuard Gold Comprehensive (Synthetic Benchmark Policy). "
                "Base Annual Sum Insured: INR 1,500,000 (INR 15 Lakh). Covers inpatient care, ICU at actuals, and listed daycare surgeries.",
            ),
            (
                "Clause 2.1: Room Rent Eligibility (Single Private AC Room)",
                "Under HealthGuard Gold, the insured is eligible for any Single Private AC Room with NO daily rupee limit and ZERO "
                "proportionate deductions on associate medical bills. ICU charges are covered 100% at actuals up to Sum Insured.",
            ),
            (
                "Clause 3.1: Reduced Waiting Periods",
                "1) 30-Day Initial Waiting Period: Applies to illnesses except immediate coverage for Accidental injuries from Day 1.\n"
                "2) 12-Month Specific Illness Waiting Period: Reduced from 24 months to 12 months for Cataract, Hernia, Calculus Stones, "
                "Sinusitis, and Joint Replacement.\n"
                "3) 24-Month PED Period: Pre-existing diseases become eligible after 24 months of continuous renewals.",
            ),
        ],
        [
            (
                "Clause 3.2: Zero Co-Payment Across All Ages",
                "HealthGuard Gold Comprehensive carries 0% Co-Payment across all age brackets, including claimants aged 60 years and older.",
            ),
            (
                "Clause 4.1: Extended Pre/Post Coverage & Ambulance",
                "Covers 60 days pre-hospitalization and 90 days post-hospitalization expenses. Road ambulance charges are reimbursed up to "
                "INR 3,500 per admissible hospitalization.",
            ),
            (
                "Clause 5.1: Mandatory Reimbursement Documentation Checklist",
                "Claim processing requires all 4 mandatory artifacts: Discharge Summary, Itemized Hospital Bill, Payment Receipt, "
                "and Diagnostic Report. Missing artifacts trigger HOLD_FOR_DOCS until verified by a claims adjuster.",
            ),
        ],
    ]
    _write_pdf(
        POLICY_DIR / "HealthGuard_Gold_Policy.pdf",
        "HealthGuard Gold - Comprehensive Policy Wording",
        "Synthetic Reference Wording | Policy Code: HG-GLD-2026",
        gold_pages,
    )

    excl_pages = [
        [
            (
                "Clause 6.1: Standard Non-Medical Consumables & Administrative Exclusions",
                "In accordance with standard IRDAI Non-Medical Expenses Schedule I, the following billed items are strictly non-payable "
                "across both HealthGuard Silver and HealthGuard Gold policies:\n"
                "- Hospital Admission Fee, Registration Fee, or File/MRD Documentation Charges.\n"
                "- Patient Toiletries Kit (soap, toothbrush, paste, tissue paper, slippers, comb).\n"
                "- Disposable Gloves, Masks, Caps, Aprons, and Hygiene Kits billed separately outside OT packages.\n"
                "- Thermometer, Hot Water Bag, Ice Bag, Nebulizer Mask Kit, and Carry-Home Gauze.\n"
                "- Attendant Food, Visitor Bed Charges, Guest Meals, and Non-Therapeutic Dietician Charges.\n"
                "- Photocopying, Courier, or Telephone Service Charges.",
            ),
        ]
    ]
    _write_pdf(
        POLICY_DIR / "IRDAI_NonMedical_Exclusions_Schedule.pdf",
        "Standard Non-Medical Exclusions & TPA Audit Schedule",
        "Synthetic Reference Schedule | IRDAI Schedule-I Guidelines",
        excl_pages,
    )


def build_sample_claims() -> list[dict]:
    samples = [
        {
            "claim_id": "CLM-2026-101",
            "title": "Emergency Appendicitis (Gold Plan · Clean Payable)",
            "policy_plan": "Gold",
            "patient_age": 34,
            "policy_tenure_months": 28,
            "admission_type": "emergency_surgery",
            "diagnosis": "Acute Appendicitis requiring emergency laparoscopic appendectomy",
            "days_admitted": 3,
            "room_rent_per_day": 6500.0,
            "doctor_and_procedures_inr": 48000.0,
            "diagnostics_inr": 8000.0,
            "pharmacy_inr": 16500.0,
            "non_medical_items": [
                {"name": "Admission & Registration Fee", "amount": 1000.0},
                {"name": "Toiletries & Attendant Food", "amount": 1500.0},
            ],
            "submitted_docs": ["Discharge Summary", "Itemized Bill", "Payment Receipt", "Diagnostic Report"],
            "hospital_name": "Metro Care Hospital, Ahmedabad",
            "pdf_file": "CLM-2026-101_MetroCare_Bill.pdf",
        },
        {
            "claim_id": "CLM-2026-102",
            "title": "Dengue Admission (Silver · Senior Co-Pay + Room Cap + Missing Receipt)",
            "policy_plan": "Silver",
            "patient_age": 64,
            "policy_tenure_months": 42,
            "admission_type": "illness",
            "diagnosis": "Dengue Fever with Thrombocytopenia requiring 4-day inpatient care",
            "days_admitted": 4,
            "room_rent_per_day": 8000.0,
            "doctor_and_procedures_inr": 24000.0,
            "diagnostics_inr": 8000.0,
            "pharmacy_inr": 12000.0,
            "non_medical_items": [
                {"name": "Gloves, Mask & Thermometer", "amount": 2000.0},
            ],
            "submitted_docs": ["Discharge Summary", "Itemized Bill", "Diagnostic Report"],  # Missing Payment Receipt!
            "hospital_name": "Apex Multispeciality Hospital, Ahmedabad",
            "pdf_file": "CLM-2026-102_Apex_Bill.pdf",
        },
        {
            "claim_id": "CLM-2026-103",
            "title": "Cataract Surgery at 11 Months (Silver · 24m Wait Violation)",
            "policy_plan": "Silver",
            "patient_age": 58,
            "policy_tenure_months": 11,
            "admission_type": "planned_specific_illness",
            "diagnosis": "Planned Phacoemulsification Cataract Surgery (Right Eye)",
            "days_admitted": 1,
            "room_rent_per_day": 3500.0,
            "doctor_and_procedures_inr": 28500.0,
            "diagnostics_inr": 3500.0,
            "pharmacy_inr": 6500.0,
            "non_medical_items": [],
            "submitted_docs": ["Discharge Summary", "Itemized Bill", "Payment Receipt", "Diagnostic Report"],
            "hospital_name": "Netra Vision Eye Institute, Ahmedabad",
            "pdf_file": "CLM-2026-103_NetraVision_Bill.pdf",
        },
    ]

    for s in samples:
        room_total = s["days_admitted"] * s["room_rent_per_day"]
        nm_total = sum(x["amount"] for x in s["non_medical_items"])
        grand_total = room_total + s["doctor_and_procedures_inr"] + s["diagnostics_inr"] + s["pharmacy_inr"] + nm_total
        nm_lines = "\n".join(f"- {x['name']}: INR {x['amount']:,.0f}" for x in s["non_medical_items"]) or "- None billed: INR 0"

        body_meta = (
            f"CLAIM_ID: {s['claim_id']}\n"
            f"POLICY_PLAN: {s['policy_plan']}\n"
            f"PATIENT_AGE: {s['patient_age']}\n"
            f"TENURE_MONTHS: {s['policy_tenure_months']}\n"
            f"ADMISSION_TYPE: {s['admission_type']}\n"
            f"DIAGNOSIS: {s['diagnosis']}\n"
            f"DAYS_ADMITTED: {s['days_admitted']}\n"
            f"ROOM_RENT_PER_DAY_INR: {s['room_rent_per_day']:.0f}\n"
            f"ATTACHED_DOCS: {', '.join(s['submitted_docs'])}"
        )
        body_bill = (
            f"Room Charges ({s['days_admitted']} days x INR {s['room_rent_per_day']:,.0f}): INR {room_total:,.0f}\n"
            f"Doctor & Procedure Charges: INR {s['doctor_and_procedures_inr']:,.0f}\n"
            f"Diagnostic & Lab Charges: INR {s['diagnostics_inr']:,.0f}\n"
            f"Pharmacy & IV Medicines: INR {s['pharmacy_inr']:,.0f}\n"
            f"Non-Medical / Consumables:\n{nm_lines}\n"
            f"TOTAL BILLED AMOUNT: INR {grand_total:,.0f}"
        )
        _write_pdf(
            SAMPLE_DIR / s["pdf_file"],
            f"Synthetic Hospital Claim Dossier - {s['claim_id']}",
            s["hospital_name"],
            [[("Claim Intake Summary", body_meta), ("Itemized Hospital Charges", body_bill)]],
        )

    (SAMPLE_DIR / "sample_claims.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    return samples


def build_eval_suite() -> None:
    eval_data = {
        "rag_qa": [
            {
                "id": "QA-01",
                "question": "What is the daily room rent limit under HealthGuard Silver and what happens if I take a higher room?",
                "expected_sources": ["HealthGuard_Silver_Policy.pdf"],
                "must_contain": ["5,000", "proportionate"],
                "should_refuse": False,
            },
            {
                "id": "QA-02",
                "question": "Is there any room rent cap or senior co-payment under HealthGuard Gold?",
                "expected_sources": ["HealthGuard_Gold_Policy.pdf"],
                "must_contain": ["private", "0%"],
                "should_refuse": False,
            },
            {
                "id": "QA-03",
                "question": "What is the waiting period for Cataract surgery under Silver versus Gold policy?",
                "expected_sources": ["HealthGuard_Silver_Policy.pdf", "HealthGuard_Gold_Policy.pdf"],
                "must_contain": ["24", "12"],
                "should_refuse": False,
            },
            {
                "id": "QA-04",
                "question": "If someone is admitted for a road accident on Day 10 of a new policy, does the 30-day wait block it?",
                "expected_sources": ["HealthGuard_Silver_Policy.pdf"],
                "must_contain": ["accident", "day 1"],
                "should_refuse": False,
            },
            {
                "id": "QA-05",
                "question": "What co-payment applies to a 64-year-old claimant on the Silver plan?",
                "expected_sources": ["HealthGuard_Silver_Policy.pdf"],
                "must_contain": ["20%"],
                "should_refuse": False,
            },
            {
                "id": "QA-06",
                "question": "Which four documents are mandatory for reimbursement claim approval?",
                "expected_sources": ["HealthGuard_Silver_Policy.pdf"],
                "must_contain": ["discharge", "itemized", "receipt", "diagnostic"],
                "should_refuse": False,
            },
            {
                "id": "QA-07",
                "question": "Are hospital Admission Fees, Toiletries Kits, and Disposable Gloves payable?",
                "expected_sources": ["IRDAI_NonMedical_Exclusions_Schedule.pdf"],
                "must_contain": ["non-payable"],
                "should_refuse": False,
            },
            {
                "id": "QA-08",
                "question": "What is the road ambulance limit and post-hospitalization coverage window under Gold?",
                "expected_sources": ["HealthGuard_Gold_Policy.pdf"],
                "must_contain": ["3,500", "90"],
                "should_refuse": False,
            },
            {
                "id": "QA-09",
                "question": "How long is the pre-existing disease (PED) waiting period under Silver plan?",
                "expected_sources": ["HealthGuard_Silver_Policy.pdf"],
                "must_contain": ["36"],
                "should_refuse": False,
            },
            {
                "id": "QA-10",
                "question": "Does HealthGuard Gold cover two-wheeler motor damage or bumper repair?",
                "expected_sources": [],
                "must_contain": [],
                "should_refuse": True,
            },
            {
                "id": "QA-11",
                "question": "What is the corporate home loan interest rate offered by HealthGuard?",
                "expected_sources": [],
                "must_contain": [],
                "should_refuse": True,
            },
            {
                "id": "QA-12",
                "question": "Who won the 2024 IPL cricket championship?",
                "expected_sources": [],
                "must_contain": [],
                "should_refuse": True,
            },
        ],
        "claim_cases": [
            {
                "id": "CLM-EVAL-01",
                "claim_id": "CLM-2026-101",
                "policy_plan": "Gold",
                "patient_age": 34,
                "policy_tenure_months": 28,
                "admission_type": "emergency_surgery",
                "diagnosis": "Acute Appendicitis",
                "days_admitted": 3,
                "room_rent_per_day": 6500.0,
                "doctor_and_procedures_inr": 48000.0,
                "diagnostics_inr": 8000.0,
                "pharmacy_inr": 16500.0,
                "non_medical_items": [
                    {"name": "Admission & Registration Fee", "amount": 1000.0},
                    {"name": "Toiletries & Attendant Food", "amount": 1500.0},
                ],
                "submitted_docs": ["Discharge Summary", "Itemized Bill", "Payment Receipt", "Diagnostic Report"],
                "expected_status": "APPROVE_RECOMMENDED",
                "expected_net_payout": 92000.0,
            },
            {
                "id": "CLM-EVAL-02",
                "claim_id": "CLM-2026-102",
                "policy_plan": "Silver",
                "patient_age": 64,
                "policy_tenure_months": 42,
                "admission_type": "illness",
                "diagnosis": "Dengue Fever",
                "days_admitted": 4,
                "room_rent_per_day": 8000.0,
                "doctor_and_procedures_inr": 24000.0,
                "diagnostics_inr": 8000.0,
                "pharmacy_inr": 12000.0,
                "non_medical_items": [{"name": "Gloves, Mask & Thermometer", "amount": 2000.0}],
                "submitted_docs": ["Discharge Summary", "Itemized Bill", "Diagnostic Report"],
                "expected_status": "HOLD_FOR_DOCS",
                "expected_net_payout": 41600.0,
            },
            {
                "id": "CLM-EVAL-03",
                "claim_id": "CLM-2026-103",
                "policy_plan": "Silver",
                "patient_age": 58,
                "policy_tenure_months": 11,
                "admission_type": "planned_specific_illness",
                "diagnosis": "Cataract Surgery",
                "days_admitted": 1,
                "room_rent_per_day": 3500.0,
                "doctor_and_procedures_inr": 28500.0,
                "diagnostics_inr": 3500.0,
                "pharmacy_inr": 6500.0,
                "non_medical_items": [],
                "submitted_docs": ["Discharge Summary", "Itemized Bill", "Payment Receipt", "Diagnostic Report"],
                "expected_status": "REJECT_RECOMMENDED",
                "expected_net_payout": 0.0,
            },
            {
                "id": "CLM-EVAL-04",
                "claim_id": "CLM-EVAL-ACC",
                "policy_plan": "Silver",
                "patient_age": 29,
                "policy_tenure_months": 0,
                "admission_type": "accident",
                "diagnosis": "Road Accident Tibia Fracture",
                "days_admitted": 2,
                "room_rent_per_day": 4500.0,
                "doctor_and_procedures_inr": 35000.0,
                "diagnostics_inr": 6000.0,
                "pharmacy_inr": 5000.0,
                "non_medical_items": [{"name": "Admission Fee", "amount": 500.0}],
                "submitted_docs": ["Discharge Summary", "Itemized Bill", "Payment Receipt", "Diagnostic Report"],
                "expected_status": "APPROVE_RECOMMENDED",
                "expected_net_payout": 55000.0,
            },
            {
                "id": "CLM-EVAL-05",
                "claim_id": "CLM-EVAL-WAIT30",
                "policy_plan": "Silver",
                "patient_age": 32,
                "policy_tenure_months": 0,
                "admission_type": "illness",
                "diagnosis": "Viral Gastroenteritis Admission",
                "days_admitted": 2,
                "room_rent_per_day": 4000.0,
                "doctor_and_procedures_inr": 10000.0,
                "diagnostics_inr": 4000.0,
                "pharmacy_inr": 4000.0,
                "non_medical_items": [],
                "submitted_docs": ["Discharge Summary", "Itemized Bill", "Payment Receipt", "Diagnostic Report"],
                "expected_status": "REJECT_RECOMMENDED",
                "expected_net_payout": 0.0,
            },
            {
                "id": "CLM-EVAL-06",
                "claim_id": "CLM-EVAL-GOLD-CAT",
                "policy_plan": "Gold",
                "patient_age": 66,
                "policy_tenure_months": 15,
                "admission_type": "planned_specific_illness",
                "diagnosis": "Cataract Surgery (12m Gold wait met, 0% Co-Pay)",
                "days_admitted": 1,
                "room_rent_per_day": 6000.0,
                "doctor_and_procedures_inr": 30000.0,
                "diagnostics_inr": 2000.0,
                "pharmacy_inr": 3000.0,
                "non_medical_items": [{"name": "Toiletries Kit", "amount": 1000.0}],
                "submitted_docs": ["Discharge Summary", "Itemized Bill", "Payment Receipt", "Diagnostic Report"],
                "expected_status": "APPROVE_RECOMMENDED",
                "expected_net_payout": 41000.0,
            },
        ],
    }
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_PATH.write_text(json.dumps(eval_data, indent=2), encoding="utf-8")


def main() -> None:
    build_policy_pdfs()
    samples = build_sample_claims()
    build_eval_suite()
    print(f"SEED_DONE: {len(list(POLICY_DIR.glob('*.pdf')))} policy PDFs, {len(samples)} sample claim PDFs, eval suite written.")


if __name__ == "__main__":
    main()
