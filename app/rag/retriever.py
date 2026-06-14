import logging
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_huggingface import HuggingFaceEmbeddings

from app.rag.embedding import load_embedding_model
from app.rag.vectorstore import load_vector_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_K = 4


def build_retriever(
    vector_store: Chroma,
    k: int = DEFAULT_K,
) -> VectorStoreRetriever:
    if k <= 0:
        raise ValueError(f"k must be a positive integer. Got: {k}")

    logger.info(f"Building retriever with top-k={k}")

    retriever = vector_store.as_retriever(
        search_type="cosine_similarity",
        search_kwargs={"k": k},
    )

    logger.info("Retriever built successfully.")
    return retriever


def retrieve_documents(
    query: str,
    retriever: VectorStoreRetriever,
) -> list[Document]:
    if not query or not query.strip():
        raise ValueError("Query string cannot be empty.")

    logger.info(f"Retrieving documents for query: '{query}'")

    results = retriever.invoke(query)

    logger.info(f"Retrieved {len(results)} document(s).")
    return results


def format_retrieved_documents(documents: list[Document]) -> str:
    if not documents:
        return "No relevant documents found."

    formatted_parts = []
    for i, doc in enumerate(documents):
        source = doc.metadata.get("file_name", "Unknown")
        page = doc.metadata.get("page", "N/A")
        header = f"[Chunk {i + 1} | File: {source} | Page: {page}]"
        formatted_parts.append(f"{header}\n{doc.page_content.strip()}")

    return "\n\n".join(formatted_parts)


def get_retriever(k: int = DEFAULT_K) -> tuple[VectorStoreRetriever, Chroma]:
    embedding_model = load_embedding_model()
    vector_store = load_vector_store(embedding_model)

    total = vector_store._collection.count()
    if total == 0:
        raise RuntimeError(
            "ChromaDB collection is empty. Run the pipeline first to ingest documents."
        )

    retriever = build_retriever(vector_store, k=k)
    return retriever, vector_store