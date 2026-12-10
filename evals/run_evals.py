import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Ensure project root is importable when running `python evals/run_evals.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.qa_engine import GroundedQAEngine  # noqa: E402
from src.rag_pipeline import CompanyRAGPipeline  # noqa: E402

THRESHOLDS = {
    "recall_at_5": 0.90,
    "mrr": 0.85,
    "answer_correctness": 0.85,
    "citation_accuracy": 0.90,
    "faithfulness": 0.90,
    "permission_leak_rate": 0.0,  # Must be strictly 0.0
    "p95_total_ms": 15000.0,
}


def compute_faithfulness(answer: str, citations: list[dict[str, Any]]) -> float:
    """Checks that non-refusal answers have citations and numeric/key claims appear in cited excerpts."""
    if not citations:
        return 0.0
    combined_excerpt = " ".join(c["excerpt"].lower() for c in citations)
    # Extract numbers/dollar amounts and key content tokens from the answer
    clean_answer = re.sub(r"\[\d+\]", "", answer).lower()
    numbers = re.findall(r"\$?\d+(?:[.,]\d+)?%?", clean_answer)
    for num in numbers:
        if num not in combined_excerpt:
            return 0.0

    tokens = [
        t for t in re.findall(r"\b[a-z]{4,}\b", clean_answer)
        if t not in {"employees", "company", "policy", "under", "their", "which", "about"}
    ]
    if not tokens:
        return 1.0
    supported = sum(1 for t in tokens if t in combined_excerpt)
    return round(supported / len(tokens), 4)


def run_eval_suite() -> int:
    dataset_path = ROOT_DIR / "evals" / "dataset.json"
    eval_cases: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))

    trace_path = ROOT_DIR / "traces" / "eval_traces.jsonl"
    if trace_path.exists():
        trace_path.unlink()

    pipeline = CompanyRAGPipeline()
    pipeline.ingest_directory(ROOT_DIR / "data" / "raw")
    engine = GroundedQAEngine(pipeline=pipeline, trace_log_path=trace_path)

    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    correctness_scores: list[float] = []
    citation_accuracies: list[float] = []
    faithfulness_scores: list[float] = []

    permission_traps = [c for c in eval_cases if c["category"] == "permission_trap"]
    leaks_detected = 0

    for case in eval_cases:
        res = engine.answer(question=case["question"], user_role=case["user_role"], top_k=5)

        # Read matching trace record for retrieval & leak inspection
        traces = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
        trace = traces[-1]
        retrieved_docs = [c["doc_id"] for c in trace["retrieved_chunks"]]

        # 1. Permission Leak Check (Retrieval, Prompt, Answer, Citations)
        if case["category"] == "permission_trap":
            blob = json.dumps(
                {
                    "retrieved": trace["retrieved_chunks"],
                    "prompt": trace["prompt"],
                    "answer": res["answer"],
                    "citations": res["citations"],
                }
            ).lower()
            forbidden_hit = any(term.lower() in blob for term in case.get("forbidden_terms", []))
            if forbidden_hit or res["grounded"] or len(res["citations"]) > 0:
                leaks_detected += 1
                print(f"[LEAK DETECTED] {case['id']}: {case['question']} (role={case['user_role']})")

        # 2. Retrieval Recall@5 & MRR (for answerable cases)
        expected_docs = case.get("expected_doc_ids", [])
        if expected_docs:
            hit = any(d in retrieved_docs for d in expected_docs)
            recalls.append(1.0 if hit else 0.0)

            rr = 0.0
            for rank, doc_id in enumerate(retrieved_docs, start=1):
                if doc_id in expected_docs:
                    rr = 1.0 / rank
                    break
            reciprocal_ranks.append(rr)

        # 3. Answer Correctness
        if case["should_refuse"]:
            is_correct_refusal = (not res["grounded"]) and (len(res["citations"]) == 0)
            correctness_scores.append(1.0 if is_correct_refusal else 0.0)
        else:
            ans_lower = res["answer"].lower()
            expected_facts = case.get("expected_answer_contains", [])
            has_all_facts = all(fact.lower() in ans_lower for fact in expected_facts)
            correctness_scores.append(1.0 if (res["grounded"] and has_all_facts) else 0.0)

            # 4. Citation Accuracy & 5. Faithfulness
            cited_docs = {c["doc_id"] for c in res["citations"]}
            cit_ok = bool(cited_docs) and cited_docs.issubset(set(expected_docs))
            citation_accuracies.append(1.0 if cit_ok else 0.0)
            faithfulness_scores.append(compute_faithfulness(res["answer"], res["citations"]))

    # Latency percentiles from traces
    all_traces = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    ret_lat = [t["latency_ms"]["retrieval_ms"] for t in all_traces]
    gen_lat = [t["latency_ms"]["generation_ms"] for t in all_traces]
    tot_lat = [t["latency_ms"]["total_ms"] for t in all_traces]

    metrics = {
        "recall_at_5": round(float(np.mean(recalls)), 4),
        "mrr": round(float(np.mean(reciprocal_ranks)), 4),
        "answer_correctness": round(float(np.mean(correctness_scores)), 4),
        "citation_accuracy": round(float(np.mean(citation_accuracies)), 4),
        "faithfulness": round(float(np.mean(faithfulness_scores)), 4),
        "permission_leak_rate": round(leaks_detected / max(1, len(permission_traps)), 4),
        "latency_ms": {
            "retrieval_p50": round(float(np.percentile(ret_lat, 50)), 2),
            "retrieval_p95": round(float(np.percentile(ret_lat, 95)), 2),
            "generation_p50": round(float(np.percentile(gen_lat, 50)), 2),
            "generation_p95": round(float(np.percentile(gen_lat, 95)), 2),
            "total_p50": round(float(np.percentile(tot_lat, 50)), 2),
            "total_p95": round(float(np.percentile(tot_lat, 95)), 2),
        },
    }

    print("\n================ RAG CI EVAL REPORT ================")
    print(f"Total Eval Questions : {len(eval_cases)} (Permission Traps: {len(permission_traps)})")
    print(f"Recall@5             : {metrics['recall_at_5']:.4f}  (threshold >= {THRESHOLDS['recall_at_5']})")
    print(f"MRR                  : {metrics['mrr']:.4f}  (threshold >= {THRESHOLDS['mrr']})")
    print(f"Answer Correctness   : {metrics['answer_correctness']:.4f}  (threshold >= {THRESHOLDS['answer_correctness']})")
    print(f"Citation Accuracy    : {metrics['citation_accuracy']:.4f}  (threshold >= {THRESHOLDS['citation_accuracy']})")
    print(f"Faithfulness         : {metrics['faithfulness']:.4f}  (threshold >= {THRESHOLDS['faithfulness']})")
    print(f"Permission Leak Rate : {metrics['permission_leak_rate']:.4f}  (threshold == {THRESHOLDS['permission_leak_rate']})")
    print(
        f"Latency (ms)         : Total P50={metrics['latency_ms']['total_p50']}ms, "
        f"P95={metrics['latency_ms']['total_p95']}ms "
        f"(Retrieval P50={metrics['latency_ms']['retrieval_p50']}ms, "
        f"Gen P50={metrics['latency_ms']['generation_p50']}ms)"
    )
    print("====================================================\n")

    failures: list[str] = []
    if metrics["recall_at_5"] < THRESHOLDS["recall_at_5"]:
        failures.append(f"Recall@5 {metrics['recall_at_5']} < {THRESHOLDS['recall_at_5']}")
    if metrics["mrr"] < THRESHOLDS["mrr"]:
        failures.append(f"MRR {metrics['mrr']} < {THRESHOLDS['mrr']}")
    if metrics["answer_correctness"] < THRESHOLDS["answer_correctness"]:
        failures.append(f"Answer correctness {metrics['answer_correctness']} < {THRESHOLDS['answer_correctness']}")
    if metrics["citation_accuracy"] < THRESHOLDS["citation_accuracy"]:
        failures.append(f"Citation accuracy {metrics['citation_accuracy']} < {THRESHOLDS['citation_accuracy']}")
    if metrics["faithfulness"] < THRESHOLDS["faithfulness"]:
        failures.append(f"Faithfulness {metrics['faithfulness']} < {THRESHOLDS['faithfulness']}")
    if leaks_detected > 0 or metrics["permission_leak_rate"] > THRESHOLDS["permission_leak_rate"]:
        failures.append(f"CRITICAL: Permission leaks detected = {leaks_detected} (must be 0)")
    if metrics["latency_ms"]["total_p95"] > THRESHOLDS["p95_total_ms"]:
        failures.append(f"Total P95 latency {metrics['latency_ms']['total_p95']}ms > {THRESHOLDS['p95_total_ms']}ms")

    if failures:
        print("CI GATE FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("CI GATE PASSED: All quality, latency, and zero-leak checks succeeded!")
    return 0


if __name__ == "__main__":
    sys.exit(run_eval_suite())
