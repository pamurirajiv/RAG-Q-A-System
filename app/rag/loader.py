import logging
import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFDirectoryLoader, PyPDFLoader
from langchain_core.documents import Document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_single_pdf(file_path: str) -> list[Document]:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"File is not a PDF: {file_path}")

    logger.info(f"Loading single PDF: {path.name}")

    loader = PyPDFLoader(str(path))
    documents = loader.load()

    for doc in documents:
        doc.metadata["file_name"] = path.name
        doc.metadata["source"] = str(path)

    logger.info(f"Loaded {len(documents)} page(s) from '{path.name}'")
    return documents


def load_pdfs_from_directory(directory_path: str) -> list[Document]:
    dir_path = Path(directory_path)

    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory_path}")

    if not dir_path.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {directory_path}")

    pdf_files = list(dir_path.glob("*.pdf"))

    if not pdf_files:
        logger.warning(f"No PDF files found in directory: {directory_path}")
        return []

    logger.info(f"Found {len(pdf_files)} PDF file(s) in '{dir_path.name}'")

    loader = PyPDFDirectoryLoader(str(dir_path))
    documents = loader.load()

    for doc in documents:
        source_path = Path(doc.metadata.get("source", ""))
        doc.metadata["file_name"] = source_path.name

    logger.info(f"Loaded {len(documents)} total page(s) from directory '{dir_path.name}'")
    return documents


def load_documents(path: str) -> list[Document]:
    input_path = Path(path)

    if not input_path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    if input_path.is_file():
        return load_single_pdf(path)

    if input_path.is_dir():
        return load_pdfs_from_directory(path)

    raise ValueError(f"Path is neither a file nor a directory: {path}")