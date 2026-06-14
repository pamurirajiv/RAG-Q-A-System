import logging
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384


def load_embedding_model() -> HuggingFaceEmbeddings:
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")

    model_kwargs = {"device": "cpu"}
    encode_kwargs = {"normalize_embeddings": True}

    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
    )

    logger.info("Embedding model loaded successfully.")
    return embedding_model


def embed_chunks(
    chunks: list[Document],
    embedding_model: HuggingFaceEmbeddings,
) -> tuple[list[Document], list[list[float]]]:
    if not chunks:
        logger.warning("No chunks provided for embedding. Returning empty results.")
        return [], []

    if not isinstance(chunks, list) or not all(isinstance(c, Document) for c in chunks):
        raise TypeError("Input must be a list of LangChain Document objects.")

    logger.info(f"Generating embeddings for {len(chunks)} chunk(s)...")

    texts = [chunk.page_content for chunk in chunks]
    embeddings = embedding_model.embed_documents(texts)

    if len(embeddings) != len(chunks):
        raise RuntimeError(
            f"Embedding count mismatch: expected {len(chunks)}, got {len(embeddings)}"
        )

    logger.info(
        f"Embeddings generated successfully. "
        f"Total: {len(embeddings)} | Dimensions: {len(embeddings[0])}"
    )

    return chunks, embeddings


def get_embedding_statistics(embeddings: list[list[float]]) -> dict:
    if not embeddings:
        return {
            "total_embeddings": 0,
            "embedding_dimensions": 0,
            "sample_values": [],
        }

    return {
        "total_embeddings": len(embeddings),
        "embedding_dimensions": len(embeddings[0]),
        "sample_values": [round(v, 6) for v in embeddings[0][:5]],
    }