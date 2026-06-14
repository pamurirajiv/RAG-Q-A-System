import json
import logging
import os
from pathlib import Path

from datasets import Dataset
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
EVAL_MODEL = "google/gemma-4-31b-it:free"


def load_eval_dataset(dataset_path: str) -> list[dict]:
    path = Path(dataset_path)

    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at: {dataset_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or not data:
        raise ValueError("Evaluation dataset must be a non-empty JSON array.")

    required_keys = {"question", "ground_truth"}
    for i, item in enumerate(data):
        missing = required_keys - set(item.keys())
        if missing:
            raise ValueError(f"Item {i} in dataset is missing keys: {missing}")

    logger.info(f"Loaded {len(data)} evaluation sample(s) from: {dataset_path}")
    return data


def run_pipeline_for_eval(pipeline, question: str) -> dict:
    from app.rag.retriever import retrieve_documents
    from app.rag.prompt import build_prompt
    from app.rag.generator import generate_answer

    retrieved_docs = retrieve_documents(question, pipeline.retriever)
    messages = build_prompt(question=question, documents=retrieved_docs)
    result = generate_answer(messages=messages, llm=pipeline.llm)
    contexts = [doc.page_content for doc in retrieved_docs]

    return {
        "question": question,
        "answer": result["answer"],
        "contexts": contexts,
    }


def build_ragas_dataset(pipeline, eval_samples: list[dict]) -> Dataset:
    logger.info(f"Building RAGAS dataset for {len(eval_samples)} sample(s)...")

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for i, sample in enumerate(eval_samples):
        logger.info(f"  Running pipeline for sample {i + 1}/{len(eval_samples)}: '{sample['question']}'")
        try:
            result = run_pipeline_for_eval(pipeline, sample["question"])
            questions.append(result["question"])
            answers.append(result["answer"])
            contexts.append(result["contexts"])
            ground_truths.append(sample["ground_truth"])
        except Exception as e:
            logger.error(f"  Failed to process sample {i + 1}: {e}")
            continue

    if not questions:
        raise RuntimeError("No samples were successfully processed for evaluation.")

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    logger.info(f"RAGAS dataset built with {len(questions)} sample(s).")
    return dataset


def get_judge_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not set. Add it to your .env file."
        )

    return ChatOpenAI(
        model=EVAL_MODEL,
        temperature=0.0,
        openai_api_key=api_key,
        openai_api_base=OPENROUTER_BASE_URL,
        request_timeout=120,
    )


def extract_score(results, metric_name: str) -> float:
    try:
        value = results[metric_name]

        if isinstance(value, float):
            return round(value, 4)

        if isinstance(value, list):
            valid = [v for v in value if v is not None and isinstance(v, (int, float))]
            if valid:
                return round(sum(valid) / len(valid), 4)
            return 0.0

        if hasattr(value, "mean"):
            return round(float(value.mean()), 4)

        return round(float(value), 4)

    except Exception as e:
        logger.warning(f"Could not extract score for '{metric_name}': {e}")
        return 0.0


def run_evaluation(pipeline, dataset_path: str) -> dict:
    logger.info("Starting RAG evaluation...")

    eval_samples = load_eval_dataset(dataset_path)
    ragas_dataset = build_ragas_dataset(pipeline, eval_samples)
    judge_llm = get_judge_llm()

    wrapped_llm = LangchainLLMWrapper(judge_llm)
    wrapped_embeddings = LangchainEmbeddingsWrapper(pipeline.embedding_model)

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]

    for metric in metrics:
        metric.llm = wrapped_llm
        if hasattr(metric, "embeddings"):
            metric.embeddings = wrapped_embeddings

    logger.info("Running RAGAS evaluation (sequential mode to avoid timeouts)...")

    results = evaluate(
        dataset=ragas_dataset,
        metrics=metrics,
        raise_exceptions=False,
        is_async=False,
    )

    logger.info(f"Raw RAGAS result type: {type(results)}")
    logger.info(f"Raw RAGAS result: {results}")

    scores = {
        "faithfulness": extract_score(results, "faithfulness"),
        "answer_relevancy": extract_score(results, "answer_relevancy"),
        "context_precision": extract_score(results, "context_precision"),
        "context_recall": extract_score(results, "context_recall"),
        "samples_evaluated": len(eval_samples),
    }

    scores["overall_score"] = round(
        sum([
            scores["faithfulness"],
            scores["answer_relevancy"],
            scores["context_precision"],
            scores["context_recall"],
        ]) / 4,
        4,
    )

    logger.info("Evaluation complete.")
    return scores


def print_evaluation_report(scores: dict):
    print("\n" + "=" * 55)
    print("   RAG EVALUATION REPORT")
    print("=" * 55)
    print(f"\n  Samples Evaluated   : {scores['samples_evaluated']}")
    print(f"\n  --- Generation Metrics ---")
    print(f"  Faithfulness        : {scores['faithfulness']:.4f}  {_score_label(scores['faithfulness'])}")
    print(f"  Answer Relevancy    : {scores['answer_relevancy']:.4f}  {_score_label(scores['answer_relevancy'])}")
    print(f"\n  --- Retrieval Metrics ---")
    print(f"  Context Precision   : {scores['context_precision']:.4f}  {_score_label(scores['context_precision'])}")
    print(f"  Context Recall      : {scores['context_recall']:.4f}  {_score_label(scores['context_recall'])}")
    print(f"\n  --- Overall ---")
    print(f"  Overall Score       : {scores['overall_score']:.4f}  {_score_label(scores['overall_score'])}")
    print("=" * 55 + "\n")


def _score_label(score: float) -> str:
    if score >= 0.85:
        return "✅ Excellent"
    elif score >= 0.70:
        return "🟡 Good"
    elif score >= 0.50:
        return "🟠 Needs Improvement"
    else:
        return "❌ Poor"


def save_evaluation_report(scores: dict, output_path: str = "evaluation_report.json"):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
    logger.info(f"Evaluation report saved to: {output_path}")