import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.rag.langsmith_config import setup_langsmith, verify_langsmith_connection
from app.rag.pipeline import RAGPipeline
from app.rag.graph import build_graph, run_graph
from app.evaluation.evaluator import run_evaluation, print_evaluation_report, save_evaluation_report


def print_separator(title: str = ""):
    line = "=" * 55
    if title:
        print(f"\n{line}")
        print(f"   {title}")
        print(f"{line}")
    else:
        print(f"\n{line}\n")


def print_answer_result(result: dict):
    print(f"\n  Question : {result['question']}")
    print(f"\n  Answer   :\n  {result['answer']}")
    print(f"\n  Sources  :")
    for i, source in enumerate(result["sources"]):
        print(f"    [{i + 1}] {source['file_name']} | Page {source['page']}")
        print(f"         {source['preview']}...")
    print(f"\n  Chunks retrieved : {result['chunks_retrieved']}")
    print(f"  Input tokens     : {result['input_tokens']}")
    print(f"  Output tokens    : {result['output_tokens']}")
    print(f"  Total tokens     : {result['total_tokens']}")


def main():
    data_path = str(Path(__file__).resolve().parent.parent / "data"/"quantum_computing.pdf")
    chroma_db_path = Path(__file__).resolve().parent.parent / "chroma_db"
    eval_dataset_path = str(Path(__file__).resolve().parent.parent / "data" / "eval_dataset.json")

    print_separator("RAG PIPELINE — COMPLETE (STEPS 1–11)")

    print("\n--- Configuring LangSmith ---")
    tracing_active = setup_langsmith()
    if tracing_active:
        verify_langsmith_connection()
    else:
        print("  Continuing without LangSmith tracing.")

    pipeline = RAGPipeline(
        chunk_size=1000,
        chunk_overlap=200,
        retrieval_k=4,
        model="google/gemma-4-31b-it:free",
        temperature=0.0,
        max_tokens=1024,
    )

    db_exists = chroma_db_path.exists() and any(chroma_db_path.iterdir())

    if db_exists:
        print_separator("Loading Existing Vector Store")
        store_info = pipeline.load_existing_store()
        print(f"  Documents in store : {store_info['documents_in_store']}")
    else:
        print_separator("Ingesting Documents into ChromaDB")
        ingestion_result = pipeline.ingest_documents(data_path, force_recreate=False)
        print(f"  Pages loaded       : {ingestion_result['pages_loaded']}")
        print(f"  Chunks created     : {ingestion_result['chunks_created']}")
        print(f"  Documents in store : {ingestion_result['documents_in_store']}")

    print_separator("Building LangGraph")
    compiled_graph = build_graph(pipeline)
    print("  Graph compiled successfully.")

    print_separator("Running Demo Queries via LangGraph")

    questions = [
        "What is quantum computing?",
        "Define quantum computing",
    ]

    for question in questions:
        print(f"\n{'─' * 55}")
        result = run_graph(compiled_graph, question)
        print_answer_result(result)

    print_separator("Running Evaluation (RAGAS)")
    try:
        scores = run_evaluation(pipeline, eval_dataset_path)
        print_evaluation_report(scores)
        report_path = str(Path(__file__).resolve().parent.parent / "evaluation_report.json")
        save_evaluation_report(scores, report_path)
    except FileNotFoundError:
        print("  eval_dataset.json not found in data/. Skipping evaluation.")
    except Exception as e:
        print(f"  Evaluation failed: {e}")

    if tracing_active:
        import os
        project = os.getenv("LANGCHAIN_PROJECT", "rag-project")
        print(f"\n  View traces at: https://smith.langchain.com/projects/{project}")

    print_separator("Pipeline completed successfully.")
    print("  All 11 steps are fully operational.\n")


if __name__ == "__main__":
    main()