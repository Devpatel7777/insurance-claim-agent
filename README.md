# 🏥 HealthGuard — Agentic Insurance Claim & Policy Triage Assistant

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Human--in--the--Loop-0C831F?style=for-the-badge)
![Hybrid RAG](https://img.shields.io/badge/RAG-ChromaDB_%2B_BM25_RRF-DFBA74?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-Docker_7860-009688?style=for-the-badge&logo=fastapi&logoColor=white)

**An end-to-end Agentic RAG & Claim Adjudication system that audits hospital bills against health insurance policy wordings, calculates deterministic deductions, cites exact clauses `[Source, page N]`, refuses out-of-scope queries, and pauses at a LangGraph Human-in-the-Loop gate before payout.**

</div>

---

## 💡 1. Real-World Problem & Solution

Manual medical claim verification requires reading dense 20–40 page policy booklets (`waiting periods`, `room rent sub-limits`, `proportionate deductions`, `senior citizen co-pays`, and `IRDAI non-medical exclusions`) alongside itemized hospital bills — slow and error-prone work.

**How This System Solves It Safely:**
- **Never lets an LLM do financial math:** Waiting periods, proportionate room-rent deductions, non-medical exclusions, and co-pays are computed by deterministic, unit-tested Python rules (`src/agent_graph.py`), while the LLM only drafts explanations strictly grounded in retrieved clauses and verified `INR` totals.
- **Zero blind auto-payouts (`Human-in-the-Loop`):** Every claim pauses before `human_signoff_gate` via `LangGraph` `MemorySaver` (`AWAITING_HUMAN_APPROVAL`), requiring an adjuster's `Approve / Hold for Docs / Reject` decision logged into a persistent **SQLite Audit Ledger** (`src/audit_db.py`).
- **Hybrid Retrieval + Adversarial Refusal Guardrail:** Combines `all-MiniLM-L6-v2` dense search in **ChromaDB** with pure-Python **BM25 + Reciprocal Rank Fusion (RRF)** so exact terms (`INR 5,000`, `24-month`, `Cataract`) rank reliably alongside semantic queries, while calibrated thresholds (`dense >= 0.52` / `bm25 >= 4.5`) reject off-topic questions cleanly.

---

## 🖥️ 2. Live Workbench Preview

![HealthGuard Claim & Policy Workbench](screenshots/workbench.png)

---

## 🏛️ 3. System Architecture (`LangGraph` State Machine + Hybrid RAG)

```mermaid
flowchart TD
    A["Hospital Bill PDF Upload or Claim Form"] --> B["1. Bill Parser & Pydantic Schema (src/bill_parser.py)"]
    B --> C["2. LangGraph Node: check_documents (4 Mandatory Docs)"]
    C --> D["3. LangGraph Node: retrieve_clauses (BM25 + ChromaDB RRF)"]
    D --> E["4. LangGraph Node: adjudicate_math (Room Cap, Wait Period, Co-Pay, Exclusions)"]
    E --> F["5. LangGraph Node: draft_rationale (Groq LLM / Offline Deterministic)"]
    F --> G["⏸ PAUSE: LangGraph interrupt_before human_signoff_gate"]
    G --> H["Human Officer Decision -> Persistent SQLite Audit Log"]
```

---

## 📊 4. Measured Evaluation Benchmark (`src/evaluate.py`)

Evaluated across **3 multi-page synthetic Policy PDFs (`15` chunks)**, **12 policy Q&A benchmark queries** (`9` in-scope + `3` adversarial out-of-scope traps borrowing plan names), and **6 end-to-end Claim Adjudication cases**:

### A. Retrieval Benchmark (`Vector` vs `BM25` vs `Hybrid RRF`)
| Mode | Source Hit-Rate | Evidence Term Recall | Adversarial Refusal Accuracy | Median Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Hybrid (`BM25 + Chroma RRF`)** | **100.0%** (`9/9`) | **100.0%** (`9/9`) | **100.0%** (`3/3`) | **17.57 ms** |
| **BM25 Lexical Only** | 100.0% (`9/9`) | 100.0% (`9/9`) | 100.0% (`3/3`) | 20.29 ms |
| **Vector Dense Only (`all-MiniLM-L6-v2`)** | 100.0% (`9/9`) | 100.0% (`9/9`) | 100.0% (`3/3`) | 24.11 ms |

### B. End-to-End Claim Adjudication & Payout Audit (`6 / 6 Exact Match`)
| Case | Scenario Summary | Expected & Actual Draft | Exact Net Payable |
| :--- | :--- | :---: | :---: |
| **CLM-2026-101** | Appendicitis Emergency (Gold Plan, `INR 2,500` non-medical deducted) | `APPROVE_RECOMMENDED` | **INR 92,000** |
| **CLM-2026-102** | Dengue (`Silver`: `INR 8k` vs `5k` cap proration + `20%` Senior Co-Pay + Missing Receipt) | `HOLD_FOR_DOCS` | **INR 41,600** |
| **CLM-2026-103** | Cataract at `11m` tenure (`Silver` requires `24m` wait) | `REJECT_RECOMMENDED` | **INR 0** |
| **CLM-EVAL-ACC** | Road Accident Trauma at `0m` tenure (Day-1 accident waiver) | `APPROVE_RECOMMENDED` | **INR 55,000** |
| **CLM-EVAL-WAIT30** | Non-Accident Viral Illness at `0m` (`30-day` initial wait block) | `REJECT_RECOMMENDED` | **INR 0** |
| **CLM-EVAL-GOLD-CAT** | Age `66` Cataract at `15m` (`Gold`: `12m` wait met, `0%` co-pay) | `APPROVE_RECOMMENDED` | **INR 41,000** |

> **Honest Scope Note:** Policy wordings (`HealthGuard Silver/Gold`, `IRDAI Schedule-I`) and hospital bills are synthetic documents generated cleanly via `src/seed_docs.py` (never real patient/PHI records). Scanned image-only hospital bills without selectable text require external OCR before ingestion.

---

## 📁 5. Repository Structure

```text
insurance-claim-agent/
├── app/
│   └── main.py                  # FastAPI endpoints (/evaluate-claim, /evaluate-claim-pdf, /ask-policy, /claims/{id}/decision, /audit-log)
├── src/
│   ├── seed_docs.py             # Generates synthetic Policy PDFs, Hospital Bill PDFs & eval suite
│   ├── retriever.py             # Hybrid BM25 + ChromaDB dense embeddings + RRF + refusal guardrail
│   ├── bill_parser.py           # Strict Pydantic schemas + hospital PDF/TXT extractor
│   ├── agent_graph.py           # LangGraph StateGraph + deterministic TPA math + Groq rationale + HITL pause
│   ├── audit_db.py              # Persistent SQLite audit ledger
│   └── evaluate.py              # Reproducible retrieval + payout evaluation script
├── data/
│   ├── policies/                # Generated Gold, Silver & IRDAI non-medical exclusion PDFs
│   ├── samples/                 # 3 selectable sample hospital claim PDFs + sample_claims.json
│   └── eval_questions.json      # 12 QA + 6 Claim adjudication benchmark cases
├── artifacts/
│   └── eval_report.json         # Generated benchmark output
├── tests/
│   └── test_agent.py            # 7 pytest unit & FastAPI integration tests
├── web/
│   └── index.html               # Interactive Claim & Policy Workbench UI
├── Dockerfile                   # HF Spaces / Container ready (port 7860)
├── requirements.txt
└── .env.example
```

---

## 🚀 6. Run Locally

```bash
pip install -r requirements.txt
cp .env.example .env   # Optional: add GROQ_API_KEY for live LLM rationale & Q&A

# 1. Run tests & quantitative evaluation
pytest -v
python -m src.evaluate

# 2. Launch FastAPI & Workbench UI
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Open **`http://127.0.0.1:7860`** for the interactive Workbench UI, or **`http://127.0.0.1:7860/docs`** for OpenAPI Swagger docs.

---

*Built by [Dev Patel](https://dev-7-patel-portfolio.vercel.app/) · [GitHub](https://github.com/Devpatel7777)*
