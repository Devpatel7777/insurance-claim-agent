"""Quantitative evaluation benchmarking Vector vs BM25 vs Hybrid RAG and Claim Adjudication."""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import time

from src.agent_graph import InsuranceClaimAgent
from src.bill_parser import ClaimRequest
from src.retriever import HybridPolicyRetriever

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ART_DIR = ROOT_DIR / "artifacts"


def run_evaluation() -> dict:
    eval_suite = json.loads((DATA_DIR / "eval_questions.json").read_text(encoding="utf-8"))
    retriever = HybridPolicyRetriever(DATA_DIR / "policies")
    agent = InsuranceClaimAgent(retriever=retriever, llm=None)

    rag_modes = {}
    qa_items = eval_suite["rag_qa"]
    in_scope = [q for q in qa_items if not q["should_refuse"]]
    out_of_scope = [q for q in qa_items if q["should_refuse"]]

    for mode in ("vector", "bm25", "hybrid"):
        source_hits = 0
        answer_term_hits = 0
        refusals_correct = 0
        latencies = []

        for q in qa_items:
            hits, lat_ms = retriever.retrieve(q["question"], top_k=4, mode=mode)
            latencies.append(lat_ms)
            if q["should_refuse"]:
                if not hits:
                    refusals_correct += 1
            else:
                hit_sources = {h["source"] for h in hits}
                if all(src in hit_sources for src in q["expected_sources"]):
                    source_hits += 1
                combined_text = " ".join(h["excerpt"].lower() for h in hits)
                if all(term.lower() in combined_text for term in q["must_contain"]):
                    answer_term_hits += 1

        rag_modes[mode] = {
            "in_scope_queries": len(in_scope),
            "out_of_scope_queries": len(out_of_scope),
            "source_hit_rate": round(source_hits / max(1, len(in_scope)), 4),
            "evidence_term_recall": round(answer_term_hits / max(1, len(in_scope)), 4),
            "refusal_accuracy": round(refusals_correct / max(1, len(out_of_scope)), 4),
            "median_latency_ms": round(statistics.median(latencies), 2),
        }

    # Evaluate Claim Adjudication Agent across all 6 structured scenarios
    claim_results = []
    status_matches = 0
    payout_matches = 0
    claim_latencies = []
    for case in eval_suite["claim_cases"]:
        t0 = time.perf_counter()
        req = ClaimRequest(**case)
        out = agent.evaluate_claim(req)
        claim_latencies.append(round((time.perf_counter() - t0) * 1000, 2))
        s_ok = out["recommended_status"] == case["expected_status"]
        p_ok = abs(out["net_payable_inr"] - case["expected_net_payout"]) < 0.01
        status_matches += int(s_ok)
        payout_matches += int(p_ok)
        claim_results.append({
            "id": case["id"],
            "claim_id": out["claim_id"],
            "expected_status": case["expected_status"],
            "actual_status": out["recommended_status"],
            "expected_net_payout": case["expected_net_payout"],
            "actual_net_payout": out["net_payable_inr"],
            "passed": s_ok and p_ok,
        })

    report = {
        "policy_pdfs_indexed": len(list((DATA_DIR / "policies").glob("*.pdf"))),
        "policy_chunks": len(retriever.chunks),
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "rag_benchmark": rag_modes,
        "claim_audit_benchmark": {
            "total_cases": len(claim_results),
            "status_accuracy": round(status_matches / max(1, len(claim_results)), 4),
            "exact_payout_accuracy": round(payout_matches / max(1, len(claim_results)), 4),
            "median_agent_ms": round(statistics.median(claim_latencies), 2),
            "cases": claim_results,
        },
    }
    ART_DIR.mkdir(parents=True, exist_ok=True)
    (ART_DIR / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_evaluation()
    print(json.dumps(res, indent=2))
