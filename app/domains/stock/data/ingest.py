"""
Document ingestion module using LangChain 1.2.0 document loaders.

Supports PDF, DOCX, TXT, and MD files with automatic chunking
and vector store ingestion.

LangChain 1.2.0 Features:
- langchain-community 0.3.16 document loaders
- PyPDFLoader for page-by-page PDF processing
- Docx2txtLoader for Word documents
- TextLoader with UTF-8 support
- Automatic metadata extraction
"""

import logging
import os
from pathlib import Path
from typing import List, Dict

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_core.documents import Document

from app.core.config import get_config
from app.domains.stock.services.retriever import Retriever

logger = logging.getLogger(__name__)


SUPPORTED_EXTS = {".pdf", ".docx", ".txt", ".md"}


def load_document(path: str) -> List[Document]:
    """
    Load document using LangChain 1.2.0 document loaders.

    Uses specialized loaders from langchain-community 0.3.16:
    - PDF: PyPDFLoader (page-by-page loading with metadata)
    - DOCX: Docx2txtLoader (preserves formatting)
    - TXT/MD: TextLoader (UTF-8 encoding)

    Args:
        path: Path to document file

    Returns:
        List of Document objects with content and metadata

    Raises:
        ValueError: If file type is not supported
        Exception: If document loading fails
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {SUPPORTED_EXTS}")

    try:
        if ext == ".pdf":
            loader = PyPDFLoader(path)
        elif ext == ".docx":
            loader = Docx2txtLoader(path)
        else:  # .txt or .md - both use TextLoader
            loader = TextLoader(path, encoding="utf-8")

        documents = loader.load()

        # Ensure all docs have source metadata
        for doc in documents:
            if "source" not in doc.metadata:
                doc.metadata["source"] = path
            # Add file type metadata
            doc.metadata["file_type"] = ext[1:]  # Remove the dot

        logger.debug(f"Loaded {len(documents)} document(s) from {path}")
        return documents

    except Exception as e:
        logger.error(f"Failed to load document {path}: {str(e)}", exc_info=True)
        raise


class DocumentIngestor:
    """
    Document ingestion handler for the RAG knowledge base.

    Handles loading, chunking, and storing documents in the vector database.
    Supports batch ingestion from directories and individual files.
    """

    def __init__(self) -> None:
        """Initialize DocumentIngestor with default Retriever."""
        self.retriever = Retriever()

    def ingest_path(self, path: str) -> int:
        """
        Ingest documents from a file or directory.

        Recursively processes directories, loading all supported file types.
        Documents are chunked and added to the vector store with metadata.

        Args:
            path: Path to file or directory

        Returns:
            Number of document chunks ingested

        Raises:
            FileNotFoundError: If path doesn't exist

        Example:
            >>> ingestor = DocumentIngestor()
            >>> count = ingestor.ingest_path("data/sample_docs")
            >>> print(f"Ingested {count} chunks")
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Path not found: {path}")

        # Collect all supported files
        files = []
        if os.path.isdir(path):
            logger.info(f"Scanning directory: {path}")
            for root, _, filenames in os.walk(path):
                for name in filenames:
                    ext = os.path.splitext(name)[1].lower()
                    if ext in SUPPORTED_EXTS:
                        files.append(os.path.join(root, name))
        else:
            files.append(path)

        if not files:
            logger.warning(f"No supported files found in {path}")
            return 0

        logger.info(f"Found {len(files)} supported files")

        # Load all documents
        documents: List[Document] = []
        failed_files = []

        for file_path in files:
            try:
                logger.info(f"Loading document: {file_path}")
                docs = load_document(file_path)
                documents.extend(docs)
                logger.debug(f"Loaded {len(docs)} document(s) from {file_path}")
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {str(e)}")
                failed_files.append(file_path)

        if not documents:
            logger.warning("No documents loaded successfully")
            return 0

        logger.info(f"Loaded {len(documents)} total documents from {len(files) - len(failed_files)}/{len(files)} files")

        # Split into chunks
        logger.info("Splitting documents into chunks...")
        chunks = self.retriever.split_documents(documents)
        logger.info(f"Created {len(chunks)} chunks")

        # Add to vector store
        logger.info("Adding chunks to vector store...")
        vectorstore = self.retriever.get_vectorstore()
        vectorstore.add_documents(chunks)

        logger.info(
            f"Successfully ingested {len(chunks)} chunks from {len(files) - len(failed_files)} files",
            extra={
                "total_chunks": len(chunks),
                "successful_files": len(files) - len(failed_files),
                "failed_files": len(failed_files),
            },
        )

        return len(chunks)

    def get_collection_stats(self) -> Dict:
        """Get statistics about the vector store collection."""
        try:
            vectorstore = self.retriever.get_vectorstore()
            collection = vectorstore._collection
            count = collection.count()
            return {
                "total_documents": count,
                "status": "ready" if count > 0 else "empty",
            }
        except Exception as e:
            logger.error(f"Failed to get collection stats: {str(e)}")
            return {"error": str(e)}

    def clear_collection(self) -> bool:
        """Clear all documents from the vector store."""
        try:
            vectorstore = self.retriever.get_vectorstore()
            collection = vectorstore._collection
            collection.delete()
            logger.info("Vector store collection cleared")
            return True
        except Exception as e:
            logger.error(f"Failed to clear collection: {str(e)}")
            return False


def ingest_path(path: str) -> int:
    ingestor = DocumentIngestor()
    return ingestor.ingest_path(path)


def save_upload(file_name: str, content: bytes) -> str:
    config = get_config()
    os.makedirs(config.upload_dir, exist_ok=True)
    dest = os.path.join(config.upload_dir, file_name)
    with open(dest, "wb") as file:
        file.write(content)
    return dest


def save_source_file(file_name: str, content: bytes) -> str:
    config = get_config()
    os.makedirs(config.ingest_sources_dir, exist_ok=True)
    dest = os.path.join(config.ingest_sources_dir, file_name)
    with open(dest, "wb") as file:
        file.write(content)
    return dest
