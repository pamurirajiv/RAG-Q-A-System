import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

from app.rag.embedding import load_embedding_model, embed_chunks
from app.rag.generator import generate_answer, load_llm
from app.rag.loader import load_documents
from app.rag.prompt import build_prompt
from app.rag.retriever import build_retriever, retrieve_documents
from app.rag.splitter import split_documents
from app.rag.vectorstore import get_vector_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        retrieval_k: int = 4,
        model: str = "google/gemma-4-31b-it:free",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retrieval_k = retrieval_k
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.embedding_model: HuggingFaceEmbeddings = None
        self.vector_store: Chroma = None
        self.retriever: VectorStoreRetriever = None
        self.llm: ChatOpenAI = None

        self._initialise_models()

    def _initialise_models(self):
        logger.info("Initialising embedding model and LLM...")
        self.embedding_model = load_embedding_model()
        self.llm = load_llm(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        logger.info("Models initialised successfully.")

    def ingest_documents(self, data_path: str, force_recreate: bool = False) -> dict:
        path = Path(data_path)

        if not path.exists():
            raise FileNotFoundError(f"Data path does not exist: {data_path}")

        logger.info(f"Starting document ingestion from: {data_path}")

        documents = load_documents(data_path)

        if not documents:
            raise RuntimeError("No documents were loaded. Check your data folder for PDF files.")

        chunks = split_documents(
            documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        if not chunks:
            raise RuntimeError("No chunks were produced from the loaded documents.")

        chunks, embeddings = embed_chunks(chunks, self.embedding_model)

        self.vector_store = get_vector_store(
            chunks=chunks,
            embedding_model=self.embedding_model,
            force_recreate=force_recreate,
        )

        self.retriever = build_retriever(self.vector_store, k=self.retrieval_k)

        total_stored = self.vector_store._collection.count()

        logger.info(f"Ingestion complete. Total documents in store: {total_stored}")

        return {
            "pages_loaded": len(documents),
            "chunks_created": len(chunks),
            "embeddings_generated": len(embeddings),
            "documents_in_store": total_stored,
        }

    def load_existing_store(self) -> dict:
        logger.info("Loading existing ChromaDB vector store...")

        from app.rag.vectorstore import load_vector_store
        self.vector_store = load_vector_store(self.embedding_model)
        self.retriever = build_retriever(self.vector_store, k=self.retrieval_k)

        total_stored = self.vector_store._collection.count()
        logger.info(f"Existing store loaded. Documents in store: {total_stored}")

        return {"documents_in_store": total_stored}

    def ask_question(self, question: str) -> dict:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if self.retriever is None:
            raise RuntimeError(
                "Retriever is not initialised. "
                "Call ingest_documents() or load_existing_store() first."
            )

        logger.info(f"Processing question: '{question}'")

        retrieved_docs = retrieve_documents(question, self.retriever)

        if not retrieved_docs:
            logger.warning("No relevant documents retrieved for the given question.")

        messages = build_prompt(question=question, documents=retrieved_docs)
        result = generate_answer(messages=messages, llm=self.llm)

        sources = [
            {
                "file_name": doc.metadata.get("file_name", "Unknown"),
                "page": doc.metadata.get("page", "N/A"),
                "preview": doc.page_content[:100].strip(),
            }
            for doc in retrieved_docs
        ]

        logger.info("Answer generated successfully.")

        return {
            "question": question.strip(),
            "answer": result["answer"],
            "sources": sources,
            "chunks_retrieved": len(retrieved_docs),
            "model": result["model"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_tokens": result["total_tokens"],
        }

    def is_ready(self) -> bool:
        return self.retriever is not None and self.vector_store is not None