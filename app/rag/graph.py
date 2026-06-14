import logging
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph import END, StateGraph
from langsmith import traceable

from app.rag.generator import generate_answer
from app.rag.prompt import build_prompt
from app.rag.retriever import retrieve_documents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


class RAGState(TypedDict):
    question: str
    retrieved_documents: list[Document]
    messages: list[BaseMessage]
    answer: str
    input_tokens: int
    output_tokens: int
    total_tokens: int


def build_graph(pipeline):
    @traceable(name="retrieve_node", run_type="retriever")
    def retrieve_node(state: RAGState) -> RAGState:
        logger.info(f"[retrieve_node] Query: '{state['question']}'")
        docs = retrieve_documents(state["question"], pipeline.retriever)
        logger.info(f"[retrieve_node] Retrieved {len(docs)} document(s).")
        return {**state, "retrieved_documents": docs}

    @traceable(name="prompt_node", run_type="chain")
    def prompt_node(state: RAGState) -> RAGState:
        logger.info("[prompt_node] Building prompt from retrieved documents.")
        messages = build_prompt(
            question=state["question"],
            documents=state["retrieved_documents"],
        )
        logger.info("[prompt_node] Prompt built successfully.")
        return {**state, "messages": messages}

    @traceable(name="generate_node", run_type="llm")
    def generate_node(state: RAGState) -> RAGState:
        logger.info("[generate_node] Sending prompt to LLM.")
        result = generate_answer(messages=state["messages"], llm=pipeline.llm)
        logger.info("[generate_node] Answer received.")
        return {
            **state,
            "answer": result["answer"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_tokens": result["total_tokens"],
        }

    graph = StateGraph(RAGState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("prompt", prompt_node)
    graph.add_node("generate", generate_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "prompt")
    graph.add_edge("prompt", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


def run_graph(compiled_graph, question: str) -> dict:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    logger.info(f"Running RAG graph for question: '{question}'")

    initial_state: RAGState = {
        "question": question.strip(),
        "retrieved_documents": [],
        "messages": [],
        "answer": "",
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }

    final_state = compiled_graph.invoke(initial_state)

    return {
        "question": final_state["question"],
        "answer": final_state["answer"],
        "chunks_retrieved": len(final_state["retrieved_documents"]),
        "sources": [
            {
                "file_name": doc.metadata.get("file_name", "Unknown"),
                "page": doc.metadata.get("page", "N/A"),
                "preview": doc.page_content[:100].strip(),
            }
            for doc in final_state["retrieved_documents"]
        ],
        "input_tokens": final_state["input_tokens"],
        "output_tokens": final_state["output_tokens"],
        "total_tokens": final_state["total_tokens"],
    }