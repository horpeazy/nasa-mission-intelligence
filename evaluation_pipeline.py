"""Offline evaluation and review of NASA RAG interactions.

Reviewed cases are the benchmark. Live interactions are candidates only.
"""

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from openai import AsyncOpenAI

import llm_client
import rag_client
import ragas_evaluator
import rag_workflow


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{number}") from exc
    return records


def read_cases(path: Path) -> list[dict[str, Any]]:
    """Read a JSON test-question array or the earlier JSONL reviewed-case format."""
    if path.suffix.lower() != ".json":
        return read_jsonl(path)
    try:
        cases = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}") from exc
    if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
        raise ValueError(f"Expected a JSON array of test questions in {path}")
    return cases


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as target:
        for record in records:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")


def record_interaction(
    path: Path,
    *,
    question: str,
    answer: str,
    retrieved_ids: list[str],
    retrieved_contexts: list[str],
    collection: str,
    model: str,
    retrieval_strategy: str = "semantic",
    workflow_status: str = "answered",
    retrieval_retries: int = 0,
    generation_retries: int = 0,
) -> None:
    """Append one opt-in chat trace; credentials are never accepted or stored."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "answer": answer,
        "retrieved_ids": retrieved_ids,
        "retrieved_contexts": retrieved_contexts,
        "collection": collection,
        "model": model,
        "retrieval_strategy": retrieval_strategy,
        "workflow_status": workflow_status,
        "retrieval_retries": retrieval_retries,
        "generation_retries": generation_retries,
    }
    with path.open("a", encoding="utf-8") as target:
        target.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate_reviewed_case(case: dict[str, Any]) -> None:
    if case.get("status") != "reviewed":
        raise ValueError("Only reviewed cases may enter the benchmark")
    for field in ("id", "question", "reference_answer"):
        if not isinstance(case.get(field), str) or not case[field].strip():
            raise ValueError(f"Reviewed case requires {field}")
    if not isinstance(case.get("reference_ids"), list) or not case["reference_ids"]:
        raise ValueError("Reviewed case requires reference_ids from the collection")
    if not all(isinstance(item, str) and item for item in case["reference_ids"]):
        raise ValueError("reference_ids must contain nonempty strings")


def score_retrieval_ids(retrieved_ids: list[str], reference_ids: list[str]) -> dict[str, float]:
    """Compute deterministic retrieval scores over the returned top-k list."""
    relevant = set(reference_ids)
    hits = [index for index, item in enumerate(retrieved_ids, 1) if item in relevant]
    return {
        "hit_at_k": float(bool(hits)),
        "precision_at_k": len(hits) / len(retrieved_ids) if retrieved_ids else 0.0,
        "recall_at_k": len(set(retrieved_ids) & relevant) / len(relevant),
        "mrr": 1 / hits[0] if hits else 0.0,
    }


def score_ragas_retrieval(
    question: str, contexts: list[str], reference: str, api_key: str
) -> dict[str, float]:
    """Use reference-based RAGAS metrics on real retrieved text."""
    if not ragas_evaluator.RAGAS_AVAILABLE:
        raise RuntimeError("RAGAS is unavailable")
    if not contexts:
        return {"context_relevance": 0.0, "context_precision": 0.0, "context_recall": 0.0}

    url = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    return asyncio.run(_score_ragas_retrieval(question, contexts, reference, api_key, url))


async def _score_ragas_retrieval(
    question: str, contexts: list[str], reference: str, api_key: str, url: str
) -> dict[str, float]:
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextPrecision, ContextRecall, ContextRelevance

    client = AsyncOpenAI(api_key=api_key, base_url=url)
    try:
        llm = llm_factory("gpt-4.1-mini", client=client)
        return {
            "context_relevance": (await ContextRelevance(llm=llm).ascore(
                user_input=question, retrieved_contexts=contexts
            )).value,
            "context_precision": (await ContextPrecision(llm=llm).ascore(
                user_input=question, retrieved_contexts=contexts, reference=reference
            )).value,
            "context_recall": (await ContextRecall(llm=llm).ascore(
                user_input=question, retrieved_contexts=contexts, reference=reference
            )).value,
        }
    finally:
        await client.close()


def evaluate_case(
    case: dict[str, Any], collection: Any, api_key: str, *, top_k: int = 3,
    ragas: bool = False, generate: bool = False, model: str = "gpt-4.1-mini",
    strategy: str = "semantic", guarded: bool = False,
) -> dict[str, Any]:
    validate_reviewed_case(case)
    if guarded and not generate:
        raise ValueError("Guarded benchmark requires answer generation")
    outcome = None
    if guarded:
        outcome = rag_workflow.answer_question(
            collection, case["question"], api_key, n_results=top_k,
            strategy=strategy, conversation_history=case.get("conversation_history"),
            model=model,
        )
        result = outcome["retrieval_result"]
    else:
        result = rag_client.retrieve_documents(
            collection, case["question"], n_results=top_k, api_key=api_key,
            conversation_history=case.get("conversation_history"),
        )
    ids = result["ids"][0]
    contexts = result["documents"][0]
    row = {
        "id": case["id"],
        "question": case["question"],
        "reference_ids": case["reference_ids"],
        "retrieved_ids": ids,
        "retrieved_contexts": contexts,
        "scores": score_retrieval_ids(ids, case["reference_ids"]),
        "retrieval_info": result.get("retrieval_info", {"strategy": strategy}),
    }
    if outcome:
        row.update({
            "workflow_status": outcome["status"],
            "retrieval_retries": outcome["retrieval_retries"],
            "generation_retries": outcome["generation_retries"],
        })
        row["scores"]["answer_guard_pass"] = float(outcome["status"] == "answered")
    if ragas or generate:
        row["scores"].update(score_ragas_retrieval(
            case["question"], contexts, case["reference_answer"], api_key
        ))
    if generate:
        if outcome:
            answer = outcome["answer"]
        else:
            context_text = rag_client.format_context(
                contexts, result["metadatas"][0], ids
            )
            answer = llm_client.generate_response(
                api_key, case["question"], context_text, [], model=model
            )
        row["answer"] = answer
        if contexts and (not outcome or outcome["status"] == "answered"):
            judged = ragas_evaluator.evaluate_response_quality(
                case["question"], answer, contexts, api_key=api_key
            )
            if "error" in judged:
                raise RuntimeError(judged["error"])
            row["scores"].update({
                "answer_relevancy": judged["answer_relevancy"],
                "faithfulness": judged["faithfulness"],
            })
    return row


def triage_interaction(
    interaction: dict[str, Any], critic_scores: dict[str, float] | None = None,
    threshold: float = 0.6,
) -> dict[str, Any]:
    """Flag possible failures; this record is never trusted as a reference."""
    reasons = []
    if interaction.get("feedback") == "negative":
        reasons.append("negative_feedback")
    if not interaction.get("retrieved_contexts"):
        reasons.append("no_context")
    if interaction.get("workflow_status", "answered") != "answered":
        reasons.append(interaction["workflow_status"])
    if interaction.get("retrieval_retries", 0) > 0:
        reasons.append("retrieval_retry")
    if interaction.get("generation_retries", 0) > 0:
        reasons.append("generation_retry")
    for metric, value in (critic_scores or {}).items():
        if value < threshold:
            reasons.append(f"low_{metric}")
    return {
        **interaction,
        "status": "needs_review",
        "reasons": reasons,
        "critic_scores": critic_scores or {},
    }


def run_benchmark(args: argparse.Namespace) -> None:
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")
    cases = read_cases(args.cases)
    if not cases:
        raise ValueError("Benchmark has no cases")
    for case in cases:
        validate_reviewed_case(case)
    collection = rag_client.initialize_rag_system(args.chroma_dir, args.collection)
    known_ids = set(collection.get(ids=list({
        item for case in cases for item in case["reference_ids"]
    }))["ids"])
    missing = {
        item for case in cases for item in case["reference_ids"] if item not in known_ids
    }
    if missing:
        raise ValueError(f"Reference IDs missing from collection: {sorted(missing)}")

    rows = []
    for case in cases:
        try:
            rows.append(evaluate_case(
                case, collection, args.api_key, top_k=args.top_k,
                ragas=args.ragas, generate=args.generate, model=args.model,
                strategy=getattr(args, "strategy", "semantic"),
                guarded=getattr(args, "guarded", False),
            ))
        except Exception as exc:
            rows.append({"id": case["id"], "error": str(exc)})
    metric_names = {key for row in rows for key in row.get("scores", {})}
    averages = {
        metric: mean(row["scores"][metric] for row in rows if metric in row.get("scores", {}))
        for metric in sorted(metric_names)
    }
    metric_counts = {
        metric: sum(metric in row.get("scores", {}) for row in rows)
        for metric in sorted(metric_names)
    }
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "collection": args.collection,
        "chroma_dir": args.chroma_dir,
        "top_k": args.top_k,
        "strategy": getattr(args, "strategy", "semantic"),
        "guarded": getattr(args, "guarded", False),
        "case_count": len(cases),
        "scored_count": sum("scores" in row for row in rows),
        "error_count": sum("error" in row for row in rows),
        "averages": averages,
        "metric_counts": metric_counts,
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.output} ({report['scored_count']}/{len(cases)} scored)")


def run_triage(args: argparse.Namespace) -> None:
    candidates = []
    for interaction in read_jsonl(args.interactions):
        scores = None
        if (args.judge and interaction.get("workflow_status", "answered") == "answered"
                and interaction.get("retrieved_contexts") and interaction.get("answer")):
            scores = ragas_evaluator.evaluate_response_quality(
                interaction["question"], interaction["answer"],
                interaction["retrieved_contexts"], api_key=args.api_key,
            )
            if "error" in scores:
                raise RuntimeError(scores["error"])
        candidate = triage_interaction(interaction, scores, args.threshold)
        if candidate["reasons"]:
            candidates.append(candidate)
    write_jsonl(args.output, candidates)
    print(f"Wrote {len(candidates)} candidates to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline NASA RAG evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser("benchmark", help="Evaluate reviewed cases")
    benchmark.add_argument("--cases", type=Path, default=Path("evaluation/test_questions.json"))
    benchmark.add_argument("--output", type=Path, default=Path("evaluation/results/baseline.json"))
    benchmark.add_argument("--chroma-dir", default="./chroma_db_openai")
    benchmark.add_argument("--collection", default="nasa_space_missions_text")
    benchmark.add_argument("--top-k", type=int, default=3)
    benchmark.add_argument("--strategy", choices=rag_client.RETRIEVAL_STRATEGIES,
                           default="semantic")
    benchmark.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    benchmark.add_argument("--ragas", action="store_true")
    benchmark.add_argument("--generate", action="store_true")
    benchmark.add_argument("--guarded", action="store_true",
                           help="Run the same bounded retry and answer checks as chat (requires --generate)")
    benchmark.add_argument("--model", default="gpt-4.1-mini")
    triage = commands.add_parser("triage", help="Flag recorded interactions for review")
    triage.add_argument("--interactions", type=Path, default=Path("evaluation/interactions.jsonl"))
    triage.add_argument("--output", type=Path, default=Path("evaluation/candidates.jsonl"))
    triage.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    triage.add_argument("--judge", action="store_true")
    triage.add_argument("--threshold", type=float, default=0.6)
    args = parser.parse_args()
    if (args.command == "benchmark" or args.judge) and not args.api_key:
        parser.error("Set OPENAI_API_KEY for retrieval or LLM judging")
    if args.command == "benchmark":
        if args.guarded and not args.generate:
            parser.error("--guarded requires --generate")
        run_benchmark(args)
    else:
        run_triage(args)


if __name__ == "__main__":
    main()
