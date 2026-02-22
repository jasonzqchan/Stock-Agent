#!/usr/bin/env python3
"""
RAG (Retrieval-Augmented Generation) Management Script

This script helps manage the vector knowledge base:
- View stats about stored documents
- Ingest new documents
- Test retrieval
- Clear the knowledge base
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.config import get_config
from app.domains.stock.data.ingest import DocumentIngestor
from app.domains.stock.services.retriever import Retriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


class RAGManager:
    """Manages the RAG knowledge base."""

    def __init__(self):
        self.config = get_config()
        self.ingestor = DocumentIngestor()
        self.retriever = Retriever()

    def show_stats(self):
        """Display knowledge base statistics."""
        print("\n" + "="*60)
        print("KNOWLEDGE BASE STATISTICS")
        print("="*60)

        stats = self.ingestor.get_collection_stats()

        if "error" in stats:
            print(f"Error: {stats['error']}")
            return

        print(f"Total Documents: {stats.get('total_documents', 0)}")
        print(f"Status: {stats.get('status', 'unknown')}")
        print(f"Storage Directory: {self.config.chroma_dir}")

        if os.path.exists(self.config.chroma_dir):
            size = sum(
                os.path.getsize(os.path.join(dirpath, filename))
                for dirpath, _, filenames in os.walk(self.config.chroma_dir)
                for filename in filenames
            )
            print(f"Storage Size: {size / (1024*1024):.2f} MB")
        else:
            print("Storage Directory: Not created yet")

        print("="*60 + "\n")

    def ingest_documents(self, path: str):
        """Ingest documents from a file or directory."""
        if not os.path.exists(path):
            print(f"Error: Path not found: {path}")
            return

        print(f"\nIngesting documents from: {path}")
        print("-"*60)

        try:
            count = self.ingestor.ingest_path(path)
            print(f"\n✓ Successfully ingested {count} document chunks")
            self.show_stats()
        except Exception as e:
            print(f"\n✗ Failed to ingest documents: {str(e)}")
            logger.exception("Ingestion failed")

    def test_retrieval(self, query: str, k: int = 4):
        """Test document retrieval with a query."""
        print(f"\nTesting retrieval for query: '{query}'")
        print("-"*60)

        try:
            context = self.retriever.retrieve_context(query, k=k)

            if "No relevant documents" in context:
                print("\n⚠ No relevant documents found in knowledge base")
                print("Tip: Ingest some documents first using the --ingest option")
            else:
                print(f"\nRetrieved Context ({k} documents):")
                print("="*60)
                print(context)
                print("="*60)

        except Exception as e:
            print(f"\n✗ Retrieval failed: {str(e)}")
            logger.exception("Retrieval failed")

    def clear_knowledge_base(self, confirm: bool = False):
        """Clear all documents from the knowledge base."""
        stats = self.ingestor.get_collection_stats()
        total_docs = stats.get('total_documents', 0)

        if total_docs == 0:
            print("\nKnowledge base is already empty")
            return

        if not confirm:
            print(f"\n⚠ Warning: This will delete {total_docs} documents from the knowledge base")
            response = input("Are you sure you want to continue? (yes/no): ")
            if response.lower() not in ["yes", "y"]:
                print("Operation cancelled")
                return

        print("\nClearing knowledge base...")

        try:
            success = self.ingestor.clear_collection()
            if success:
                print("✓ Knowledge base cleared successfully")
                self.show_stats()
            else:
                print("✗ Failed to clear knowledge base")
        except Exception as e:
            print(f"✗ Error: {str(e)}")
            logger.exception("Clear failed")


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Manage the RAG knowledge base for Stock Market Q&A Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # View knowledge base stats
  python scripts/manage_rag.py --stats

  # Ingest documents
  python scripts/manage_rag.py --ingest /path/to/documents

  # Test retrieval
  python scripts/manage_rag.py --test "semiconductor industry trends"

  # Clear knowledge base
  python scripts/manage_rag.py --clear
        """
    )

    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show knowledge base statistics"
    )

    parser.add_argument(
        "--ingest",
        type=str,
        metavar="PATH",
        help="Ingest documents from a file or directory"
    )

    parser.add_argument(
        "--test",
        type=str,
        metavar="QUERY",
        help="Test retrieval with a query"
    )

    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="Number of documents to retrieve (default: 4)"
    )

    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear all documents from knowledge base"
    )

    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation prompts"
    )

    args = parser.parse_args()

    manager = RAGManager()

    # Execute requested operations
    if args.stats:
        manager.show_stats()

    if args.ingest:
        manager.ingest_documents(args.ingest)

    if args.test:
        manager.test_retrieval(args.test, k=args.k)

    if args.clear:
        manager.clear_knowledge_base(confirm=args.yes)

    # If no arguments, show stats by default
    if not any([args.stats, args.ingest, args.test, args.clear]):
        manager.show_stats()


if __name__ == "__main__":
    main()
