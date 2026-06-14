import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    if not documents:
        logger.warning("No documents provided for splitting. Returning empty list.")
        return []

    if not isinstance(documents, list) or not all(isinstance(d, Document) for d in documents):
        raise TypeError("Input must be a list of LangChain Document objects.")

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer. Got: {chunk_size}")

    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap cannot be negative. Got: {chunk_overlap}")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})."
        )

    logger.info(
        f"Splitting {len(documents)} document page(s) | "
        f"chunk_size={chunk_size} | chunk_overlap={chunk_overlap}"
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )

    chunks = splitter.split_documents(documents)

    empty_before = len(documents)
    chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
    logger.info(f"Removed {len(splitter.split_documents(documents)) - len(chunks)} empty chunk(s).")

    logger.info(f"Splitting complete. Total chunks produced: {len(chunks)}")

    return chunks


def get_chunk_statistics(chunks: list[Document]) -> dict:
    if not chunks:
        return {
            "total_chunks": 0,
            "avg_chunk_length": 0,
            "min_chunk_length": 0,
            "max_chunk_length": 0,
            "unique_sources": [],
        }

    lengths = [len(chunk.page_content) for chunk in chunks]
    sources = list({chunk.metadata.get("source", "unknown") for chunk in chunks})

    return {
        "total_chunks": len(chunks),
        "avg_chunk_length": round(sum(lengths) / len(lengths), 2),
        "min_chunk_length": min(lengths),
        "max_chunk_length": max(lengths),
        "unique_sources": sources,
    }