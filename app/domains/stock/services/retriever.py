"""
RAG Retriever using LangChain 1.2.0 and Chroma vector store.

This module handles document retrieval with context size control,
token counting, and automatic truncation for the stock analysis agent.

LangChain 1.2.0 Features:
- langchain-chroma 0.2.3 official integration
- Unified Runnable interface with invoke() method
- VectorStoreRetriever with configurable search
- Automatic persistence (Chroma 0.5+)
"""

import logging
import os
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_config

logger = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    """
    Estimate token count using character-based approximation.

    Uses a conservative 1 token ≈ 4 characters heuristic.

    Args:
        text: Input text

    Returns:
        Estimated token count
    """
    return len(text) // 4


def truncate_to_token_limit(text: str, max_tokens: int) -> str:
    """
    Truncate text to approximate token limit.

    Args:
        text: Input text to truncate
        max_tokens: Maximum allowed tokens

    Returns:
        Truncated text with indicator if truncation occurred
    """
    estimated = estimate_tokens(text)
    if estimated <= max_tokens:
        return text

    ratio = max_tokens / estimated
    target_chars = int(len(text) * ratio * 0.95)  # 5% safety margin
    truncated = text[:target_chars]

    logger.warning(
        f"Context truncated from ~{estimated} to ~{max_tokens} tokens",
        extra={"original_tokens": estimated, "target_tokens": max_tokens},
    )

    return truncated + "\n\n[...context truncated due to length...]"


class Retriever:
    """
    RAG retriever with Chroma vector store and context size control.

    LangChain 1.2.0 Implementation:
    - Uses langchain-chroma 0.2.3 for native Chroma integration
    - VectorStoreRetriever with Runnable interface
    - OpenAI text-embedding-3-small embeddings
    - Automatic token counting and truncation
    - Configurable document limits
    - Persistent storage (automatic with Chroma 0.5+)
    """
    def __init__(self, max_context_docs: int = 4, max_tokens_per_doc: int = 500) -> None:
        """
        Initialize Retriever with configuration.

        Args:
            max_context_docs: Maximum number of documents to retrieve
            max_tokens_per_doc: Maximum tokens per document
        """
        self._embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self._config = get_config()
        self._max_context_docs = max_context_docs
        self._max_tokens_per_doc = max_tokens_per_doc

    def ensure_chroma_dir(self) -> None:
        """Ensure Chroma storage directory exists."""
        os.makedirs(self._config.chroma_dir, exist_ok=True)

    def get_vectorstore(self) -> Chroma:
        """
        Get or create Chroma vector store.

        Uses persistent storage in the configured directory.
        Automatically creates the directory if it doesn't exist.

        Returns:
            Configured Chroma instance
        """
        self.ensure_chroma_dir()
        return Chroma(
            persist_directory=self._config.chroma_dir,
            embedding_function=self._embeddings,
            collection_name="stock_knowledge_base",
        )

    def get_retriever(self, k: int = 4) -> VectorStoreRetriever:
        """
        Get configured VectorStoreRetriever.

        Args:
            k: Number of documents to retrieve

        Returns:
            VectorStoreRetriever instance
        """
        vectorstore = self.get_vectorstore()
        return vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": min(k, self._max_context_docs)},
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks for embedding.

        Uses RecursiveCharacterTextSplitter with overlap for context preservation.

        Args:
            documents: List of documents to split

        Returns:
            List of document chunks
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )
        return splitter.split_documents(documents)

    def retrieve_context(self, query: str, k: int = 4) -> str:
        """
        Retrieve relevant context from vector store with token control.

        Performs semantic search and formats results with automatic
        token counting and truncation to stay within limits.

        Args:
            query: Search query
            k: Number of documents to retrieve (default: 4)

        Returns:
            Formatted string with retrieved documents and sources

        Example:
            >>> retriever = Retriever()
            >>> context = retriever.retrieve_context("NVIDIA analysis", k=3)
            >>> print(context)
            Source: tech_sector_analysis.md
            NVIDIA (NVDA) showed strong performance...
        """
        k = min(k, self._max_context_docs)
        retriever = self.get_retriever(k=k)

        try:
            docs = retriever.invoke(query)
        except Exception as e:
            logger.error(f"Retrieval failed: {str(e)}", exc_info=True)
            return "Error retrieving documents from knowledge base."

        if not docs:
            logger.info("No relevant documents found for query")
            return "No relevant documents found in local knowledge base."

        parts = []
        total_tokens = 0
        max_total_tokens = self._max_tokens_per_doc * k

        for doc in docs:
            source = doc.metadata.get("source", "unknown")
            content = doc.page_content

            # Estimate and potentially truncate content
            content_tokens = estimate_tokens(content)
            if content_tokens > self._max_tokens_per_doc:
                content = truncate_to_token_limit(content, self._max_tokens_per_doc)
                content_tokens = self._max_tokens_per_doc

            # Check if adding this doc exceeds total limit
            if total_tokens + content_tokens > max_total_tokens:
                remaining_tokens = max_total_tokens - total_tokens
                if remaining_tokens > 100:  # Only add if meaningful content remains
                    content = truncate_to_token_limit(content, remaining_tokens)
                    parts.append(f"Source: {source}\n{content}")
                break

            parts.append(f"Source: {source}\n{content}")
            total_tokens += content_tokens

        result = "\n\n".join(parts)

        logger.info(
            f"Retrieved {len(parts)} documents with ~{total_tokens} tokens",
            extra={
                "num_docs": len(parts),
                "estimated_tokens": total_tokens,
                "query_length": len(query),
            },
        )

        return result
