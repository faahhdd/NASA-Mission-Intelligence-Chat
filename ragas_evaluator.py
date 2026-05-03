from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from typing import Dict, List, Optional
import asyncio
import os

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


def _run_async(coro):
    """Helper to safely run async metric scoring from sync code."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Streamlit might already have a running loop in some contexts.
            return asyncio.run_coroutine_threadsafe(coro, loop).result()
    except RuntimeError:
        pass
    return asyncio.run(coro)


def evaluate_response_quality(question: str, answer: str, contexts: List[str]) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics"""
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}

    if not question or not answer:
        return {"error": "Question and answer must be non-empty"}
    if not contexts:
        contexts = [""]

    try:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("CHROMA_OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")

        # 1) Build evaluator LLM and embeddings (wrapped for RAGAS)
        llm_kwargs = {"model": "gpt-3.5-turbo", "temperature": 0, "api_key": api_key}
        emb_kwargs = {"model": "text-embedding-3-small", "api_key": api_key}
        if base_url:
            llm_kwargs["base_url"] = base_url
            emb_kwargs["base_url"] = base_url

        evaluator_llm = LangchainLLMWrapper(ChatOpenAI(**llm_kwargs))
        evaluator_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(**emb_kwargs))

        # 2) Build the sample shared by all metrics
        sample = SingleTurnSample(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
            reference=" ".join(contexts)[:2000],  # used for non-LLM metrics like BLEU/ROUGE
        )

        # 3) Define metric instances
        response_relevancy = ResponseRelevancy(
            llm=evaluator_llm, embeddings=evaluator_embeddings
        )
        faithfulness = Faithfulness(llm=evaluator_llm)
        bleu = BleuScore()
        rouge = RougeScore()

        # 4) Score
        results: Dict[str, float] = {}

        try:
            results["response_relevancy"] = float(
                _run_async(response_relevancy.single_turn_ascore(sample))
            )
        except Exception as e:
            results["response_relevancy_error"] = str(e)[:120]

        try:
            results["faithfulness"] = float(
                _run_async(faithfulness.single_turn_ascore(sample))
            )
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


def batch_evaluate(test_set: List[Dict]) -> Dict:
    """Evaluate a batch of (question, answer, contexts) triples and aggregate results."""
    per_question = []
    aggregates: Dict[str, List[float]] = {}

    for item in test_set:
        q = item.get("question", "")
        a = item.get("answer", "")
        ctx = item.get("contexts", [])
        scores = evaluate_response_quality(q, a, ctx)
        per_question.append({"question": q, "scores": scores})
        for k, v in scores.items():
            if isinstance(v, (int, float)):
                aggregates.setdefault(k, []).append(float(v))

    summary = {k: (sum(v) / len(v) if v else None) for k, v in aggregates.items()}
    return {"per_question": per_question, "summary": summary}
