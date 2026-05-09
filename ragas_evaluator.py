"""
RAGAS-based real-time evaluation for the NASA Mission Intelligence RAG system.

This module provides:
  - evaluate_response_quality(question, answer, contexts) -> per-metric scores
  - batch_evaluate(...) -> end-to-end RAG + evaluation over a question set
  - a __main__ CLI that loads questions from evaluation_dataset.txt /
    test_questions.json, runs retrieval + generation + scoring per question,
    prints a per-question summary, and reports aggregate metric means.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings

# RAGAS imports
try:
    from ragas import SingleTurnSample
    from ragas.metrics import (
        BleuScore,
        NonLLMContextPrecisionWithReference,
        ResponseRelevancy,
        Faithfulness,
        RougeScore,
    )
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False


# ---------------------------------------------------------------------------
# Single-question evaluation
# ---------------------------------------------------------------------------

def _run_async(coro):
    """Helper to safely run async metric scoring from sync code."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            return asyncio.run_coroutine_threadsafe(coro, loop).result()
    except RuntimeError:
        pass
    return asyncio.run(coro)


def evaluate_response_quality(question: str, answer: str, contexts: List[str]) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics for a single (question, answer, contexts) triple."""
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}

    if not question or not answer:
        return {"error": "Question and answer must be non-empty"}
    if not contexts:
        contexts = [""]

    try:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("CHROMA_OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")

        # Build evaluator LLM and embeddings (wrapped for RAGAS)
        llm_kwargs = {"model": "gpt-3.5-turbo", "temperature": 0, "api_key": api_key}
        emb_kwargs = {"model": "text-embedding-3-small", "api_key": api_key}
        if base_url:
            llm_kwargs["base_url"] = base_url
            emb_kwargs["base_url"] = base_url

        evaluator_llm = LangchainLLMWrapper(ChatOpenAI(**llm_kwargs))
        evaluator_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(**emb_kwargs))

        sample = SingleTurnSample(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
            reference=" ".join(contexts)[:2000],  # used for reference-based metrics (BLEU/ROUGE)
        )

        response_relevancy = ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
        faithfulness = Faithfulness(llm=evaluator_llm)
        bleu = BleuScore()
        rouge = RougeScore()

        results: Dict[str, float] = {}

        # Each metric is isolated so a single failure doesn't kill the others.
        try:
            results["response_relevancy"] = float(_run_async(response_relevancy.single_turn_ascore(sample)))
        except Exception as e:
            results["response_relevancy_error"] = str(e)[:120]

        try:
            results["faithfulness"] = float(_run_async(faithfulness.single_turn_ascore(sample)))
        except Exception as e:
            results["faithfulness_error"] = str(e)[:120]

        try:
            results["bleu_score"] = float(_run_async(bleu.single_turn_ascore(sample)))
        except Exception as e:
            results["bleu_error"] = str(e)[:120]

        try:
            results["rouge_score"] = float(_run_async(rouge.single_turn_ascore(sample)))
        except Exception as e:
            results["rouge_error"] = str(e)[:120]

        return results

    except Exception as e:
        return {"error": f"Evaluation failed: {str(e)}"}


# ---------------------------------------------------------------------------
# Batch evaluation: end-to-end RAG (retrieval + generation + scoring)
# ---------------------------------------------------------------------------

def _load_questions(path: str) -> List[Dict]:
    """
    Load test questions from either:
      - a JSON file (test_questions.json) containing a list of {question, ...}
      - a .txt file containing an embedded JSON array (evaluation_dataset.txt)
    Returns a list of dicts each containing at least {"question": str, "category": str}.
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8")

    # If the file is straight JSON, parse it directly.
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    # Otherwise extract the first JSON array we find inside the text.
    match = re.search(r"\[\s*{[\s\S]*?}\s*\]", text)
    if match:
        return json.loads(match.group(0))

    # Fallback: treat each non-empty, non-header line as a question.
    return [
        {"question": line.strip(), "category": "general"}
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith(("=", "-", "#"))
    ]


def _print_question_report(idx: int, total: int, item: Dict, scores: Dict, retrieved_n: int) -> None:
    """Pretty-print a per-question evaluation summary to stdout."""
    print("\n" + "=" * 78)
    print(f"[{idx}/{total}]  category: {item.get('category', 'n/a')}")
    print(f"Q: {item['question']}")
    print(f"-- retrieved {retrieved_n} context chunks --")
    answer = item.get("answer", "")
    if answer:
        print(f"A: {answer[:400]}{'...' if len(answer) > 400 else ''}")
    print("Scores:")
    for k, v in scores.items():
        if isinstance(v, (int, float)):
            print(f"   - {k:<22s}: {v:.4f}")
        else:
            print(f"   - {k:<22s}: {v}")


def batch_evaluate(
    test_set: Optional[List[Dict]] = None,
    *,
    questions_path: Optional[str] = None,
    chroma_dir: str = "./chroma_db_openai",
    collection_name: str = "nasa_space_missions_text",
    n_results: int = 3,
    model: str = "gpt-3.5-turbo",
    output_path: Optional[str] = None,
    verbose: bool = True,
) -> Dict:
    """
    Run the full RAG pipeline (retrieval + generation) and RAGAS evaluation for
    each question in the test set, printing a per-question summary.

    The function imports the project's RAG/LLM clients lazily so the module
    can still be used for single-question evaluation without ChromaDB/LLM
    being available.

    Args:
        test_set:       List of dicts with at least {"question": ...} (optional).
        questions_path: Path to evaluation_dataset.txt or test_questions.json.
                        Used when test_set is None.
        chroma_dir:     ChromaDB persistence directory.
        collection_name: Collection inside ChromaDB.
        n_results:      Number of chunks to retrieve per question.
        model:          OpenAI chat model for answer generation.
        output_path:    Optional path to write the JSON report.
        verbose:        Whether to print per-question summaries to stdout.

    Returns:
        Dict with "per_question" (list) and "summary" (aggregate means).
    """
    # Lazy imports so a missing chromadb/openai doesn't break single-question evaluation.
    import rag_client
    import llm_client

    # 1) Load test set
    if test_set is None:
        if questions_path is None:
            raise ValueError("Either test_set or questions_path must be provided.")
        test_set = _load_questions(questions_path)

    if not test_set:
        raise ValueError("Empty test set.")

    # 2) Connect to ChromaDB
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("CHROMA_OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY (or CHROMA_OPENAI_API_KEY) must be set.")
    os.environ.setdefault("CHROMA_OPENAI_API_KEY", api_key)

    if verbose:
        print(f"Connecting to ChromaDB: dir={chroma_dir} collection={collection_name}")
    collection, ok, err = rag_client.initialize_rag_system(chroma_dir, collection_name)
    if not ok:
        raise RuntimeError(f"Failed to initialize RAG system: {err}")

    per_question: List[Dict] = []
    aggregates: Dict[str, List[float]] = {}
    total = len(test_set)

    for i, item in enumerate(test_set, start=1):
        question = item.get("question", "").strip()
        if not question:
            continue

        # 3) Retrieve from ChromaDB
        try:
            docs_result = rag_client.retrieve_documents(collection, question, n_results=n_results)
            retrieved_docs = docs_result["documents"][0] if docs_result and docs_result.get("documents") else []
            retrieved_metas = docs_result["metadatas"][0] if docs_result and docs_result.get("metadatas") else []
            context_str = rag_client.format_context(retrieved_docs, retrieved_metas)
        except Exception as e:
            retrieved_docs, retrieved_metas, context_str = [], [], ""
            if verbose:
                print(f"[{i}/{total}] retrieval error: {e}")

        # 4) Generate answer
        try:
            answer = llm_client.generate_response(
                openai_key=api_key,
                user_message=question,
                context=context_str,
                conversation_history=[],
                model=model,
            )
        except Exception as e:
            answer = f"[generation error: {e}]"

        # 5) Score with RAGAS
        scores = evaluate_response_quality(question, answer, retrieved_docs or [""])

        # 6) Record + print per-question summary
        record = {
            "category": item.get("category", "general"),
            "question": question,
            "answer": answer,
            "n_retrieved": len(retrieved_docs),
            "scores": scores,
        }
        per_question.append(record)

        for k, v in scores.items():
            if isinstance(v, (int, float)):
                aggregates.setdefault(k, []).append(float(v))

        if verbose:
            _print_question_report(i, total, record, scores, len(retrieved_docs))

    # 7) Aggregate
    summary = {k: (sum(v) / len(v) if v else None) for k, v in aggregates.items()}

    if verbose:
        print("\n" + "=" * 78)
        print("AGGREGATE METRIC MEANS")
        print("=" * 78)
        for k, v in summary.items():
            if v is not None:
                print(f"  {k:<22s}: {v:.4f}   (n={len(aggregates[k])})")

    report = {"per_question": per_question, "summary": summary}

    if output_path:
        Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        if verbose:
            print(f"\nWrote report to: {output_path}")

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run RAG + RAGAS batch evaluation over a question set.")
    parser.add_argument("--questions", default="evaluation_dataset.txt",
                        help="Path to evaluation_dataset.txt or test_questions.json")
    parser.add_argument("--chroma-dir", default="./chroma_db_openai")
    parser.add_argument("--collection-name", default="nasa_space_missions_text")
    parser.add_argument("--n-results", type=int, default=3)
    parser.add_argument("--model", default="gpt-3.5-turbo")
    parser.add_argument("--output", default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    batch_evaluate(
        questions_path=args.questions,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection_name,
        n_results=args.n_results,
        model=args.model,
        output_path=args.output,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
