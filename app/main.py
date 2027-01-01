"""FastAPI API & Workbench backend for HealthGuard Claim & Policy Assistant."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

load_dotenv(BASE_DIR / ".env")

from src.agent_graph import InsuranceClaimAgent, answer_policy_question, build_groq_llm
from src.audit_db import ClaimAuditDB
from src.bill_parser import ClaimRequest, HumanDecisionRequest, PolicyQueryRequest, parse_claim_document
from src.evaluate import run_evaluation
from src.retriever import HybridPolicyRetriever
from src.seed_docs import build_policy_pdfs, build_sample_claims

DATA_DIR = BASE_DIR / "data"
POLICY_DIR = DATA_DIR / "policies"
SAMPLE_DIR = DATA_DIR / "samples"
ART_DIR = BASE_DIR / "artifacts"

if not any(POLICY_DIR.glob("*.pdf")):
    build_policy_pdfs()
if not (SAMPLE_DIR / "sample_claims.json").exists():
    build_sample_claims()

retriever = HybridPolicyRetriever(POLICY_DIR)
agent = InsuranceClaimAgent(retriever=retriever)
audit_db = ClaimAuditDB(ART_DIR / "claims_audit.db")

if not (ART_DIR / "eval_report.json").exists():
    run_evaluation()

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SAMPLES = json.loads((SAMPLE_DIR / "sample_claims.json").read_text(encoding="utf-8"))
ALLOWED_SAMPLE_PDFS = {s["pdf_file"] for s in SAMPLES}

app = FastAPI(
    title="HealthGuard Insurance Policy & Claim Agent API",
    description="Hybrid Chroma+BM25 Policy RAG and LangGraph Claim Adjudication with Human-in-the-Loop Audit Log.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "web" / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "policy_chunks": len(retriever.chunks),
        "groq_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "llm_model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    }


@app.get("/metrics")
def get_metrics():
    eval_file = ART_DIR / "eval_report.json"
    if not eval_file.exists():
        return run_evaluation()
    return json.loads(eval_file.read_text(encoding="utf-8"))


@app.get("/samples")
def get_samples():
    return {"samples": SAMPLES}


@app.get("/samples/{filename}")
def download_sample_pdf(filename: str):
    if filename not in ALLOWED_SAMPLE_PDFS:
        raise HTTPException(status_code=404, detail="Sample bill PDF not found.")
    path = SAMPLE_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample file missing on disk.")
    return FileResponse(path, media_type="application/pdf", filename=filename)


@app.post("/ask-policy")
def ask_policy(payload: PolicyQueryRequest):
    llm = build_groq_llm()
    return answer_policy_question(
        question=payload.question,
        retriever=retriever,
        llm=llm,
        mode=payload.mode,
        top_k=payload.top_k,
    )


@app.post("/evaluate-claim")
def evaluate_claim(claim: ClaimRequest):
    report = agent.evaluate_claim(claim)
    audit_db.record_ai_draft(report)
    return report


@app.post("/evaluate-claim-pdf")
def evaluate_claim_pdf(file: UploadFile = File(...)):
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded claim file exceeds 10 MB limit.")
    try:
        claim = parse_claim_document(file.filename or "claim.pdf", content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    report = agent.evaluate_claim(claim)
    report["parsed_claim"] = claim.model_dump()
    audit_db.record_ai_draft(report)
    return report


@app.post("/claims/{claim_id}/decision")
def record_decision(claim_id: str, body: HumanDecisionRequest):
    updated = audit_db.record_human_decision(
        claim_id=claim_id,
        decision=body.decision,
        reviewer_name=body.reviewer_name.strip(),
        notes=body.notes.strip(),
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Claim '{claim_id}' not found in audit ledger.")
    trace_step = agent.resume_human_decision(
        claim_id=claim_id,
        decision=body.decision,
        reviewer_name=body.reviewer_name.strip(),
    )
    if trace_step is not None:
        updated["langgraph_resumed"] = True
        updated["human_gate_step"] = trace_step
    return updated


@app.get("/audit-log")
def get_audit_log():
    return {"entries": audit_db.list_audit_log(limit=25)}
