import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

COLLECTION_NAME = "rag_documents"
DEFAULT_DB_PATH = str(Path(__file__).resolve().parent.parent.parent / "chroma_db")


def create_vector_store(
    chunks: list[Document],
    embedding_model: HuggingFaceEmbeddings,
    db_path: str = DEFAULT_DB_PATH,
) -> Chroma:
    if not chunks:
        raise ValueError("Cannot create a vector store from an empty chunk list.")

    Path(db_path).mkdir(parents=True, exist_ok=True)
    logger.info(f"Creating new vector store at: {db_path}")
    logger.info(f"Storing {len(chunks)} chunk(s) into collection '{COLLECTION_NAME}'")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=COLLECTION_NAME,
        persist_directory=db_path,
    )

    count = vector_store._collection.count()
    logger.info(f"Vector store created. Documents stored: {count}")
    return vector_store


def load_vector_store(
    embedding_model: HuggingFaceEmbeddings,
    db_path: str = DEFAULT_DB_PATH,
) -> Chroma:
    if not Path(db_path).exists():
        raise FileNotFoundError(
            f"ChromaDB directory not found at: {db_path}. "
            "Run the pipeline once to create it."
        )

    logger.info(f"Loading existing vector store from: {db_path}")

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=db_path,
    )

    count = vector_store._collection.count()
    logger.info(f"Vector store loaded. Documents in collection: {count}")
    return vector_store


def get_vector_store(
    chunks: list[Document],
    embedding_model: HuggingFaceEmbeddings,
    db_path: str = DEFAULT_DB_PATH,
    force_recreate: bool = False,
) -> Chroma:
    db_exists = Path(db_path).exists() and any(Path(db_path).iterdir())

    if db_exists and not force_recreate:
        logger.info("Existing vector store detected. Loading from disk.")
        return load_vector_store(embedding_model, db_path)

    if force_recreate:
        logger.info("force_recreate=True. Building a fresh vector store.")

    return create_vector_store(chunks, embedding_model, db_path)


def get_collection_info(vector_store: Chroma) -> dict:
    count = vector_store._collection.count()
    name = vector_store._collection.name

    sample_docs = vector_store.similarity_search("test", k=min(1, count))
    sample_metadata = sample_docs[0].metadata if sample_docs else {}

    return {
        "collection_name": name,
        "total_documents": count,
        "sample_metadata_keys": list(sample_metadata.keys()),
    }