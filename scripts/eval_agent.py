#!/usr/bin/env python3
"""
Evaluation script to demonstrate Stock Market Q&A Agent capabilities.

This script tests:
1. Real-time price lookup
2. Historical data analysis
3. Technical indicator computation
4. Multi-step reasoning
5. RAG-based context retrieval
6. Fallback mechanisms
"""

import json
import logging
import os
import sys
from typing import List, Dict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.config import get_config
from app.domains.stock.services.agent import build_agent_with_fallback

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


class AgentEvaluator:
    """Evaluates agent capabilities across various stock analysis tasks."""

    def __init__(self):
        config = get_config()
        logger.info(f"Building agent with model: {config.llm_model}")
        self.agent = build_agent_with_fallback()
        self.results: List[Dict] = []

    def run_query(self, query: str, description: str) -> Dict:
        """Run a single query and record the result."""
        logger.info(f"\n{'='*60}")
        logger.info(f"Test: {description}")
        logger.info(f"Query: {query}")
        logger.info(f"{'='*60}")

        try:
            result = self.agent.invoke_with_fallback({"input": query})
            output = result.get("output", "")

            logger.info(f"\nResponse:\n{output}")

            test_result = {
                "description": description,
                "query": query,
                "output": output,
                "success": True,
            }
        except Exception as e:
            logger.error(f"Error: {str(e)}")
            test_result = {
                "description": description,
                "query": query,
                "error": str(e),
                "success": False,
            }

        self.results.append(test_result)
        return test_result

    def test_real_time_price_lookup(self):
        """Test real-time price lookup capability."""
        self.run_query(
            query="What is the current price of AAPL?",
            description="Real-time Price Lookup",
        )

    def test_historical_analysis(self):
        """Test historical data analysis."""
        self.run_query(
            query="Show me the price trend for TSLA over the last month.",
            description="Historical Data Analysis",
        )

    def test_technical_indicators(self):
        """Test technical indicator computation."""
        self.run_query(
            query="Calculate the RSI, MACD, and Bollinger Bands for MSFT. Is it overbought or oversold?",
            description="Technical Indicator Computation",
        )

    def test_multi_step_reasoning(self):
        """Test multi-step reasoning and tool selection."""
        self.run_query(
            query="Compare the technical indicators for AAPL and GOOGL. Which one looks better from a technical analysis perspective?",
            description="Multi-step Reasoning and Comparison",
        )

    def test_volume_analysis(self):
        """Test volume indicator analysis."""
        self.run_query(
            query="What does the volume data and OBV indicator suggest about NVDA?",
            description="Volume Analysis with OBV",
        )

    def test_volatility_analysis(self):
        """Test volatility analysis with ATR."""
        self.run_query(
            query="What is the ATR for AMZN? Is it more or less volatile than usual?",
            description="Volatility Analysis with ATR",
        )

    def test_international_markets(self):
        """Test international market support."""
        self.run_query(
            query="[market=HK] What is the current price of 0700 (Tencent)?",
            description="International Market Support (Hong Kong)",
        )

    def test_rag_context_retrieval(self):
        """Test RAG-based context retrieval (if documents are available)."""
        self.run_query(
            query="What do analyst reports say about the semiconductor industry?",
            description="RAG-based Context Retrieval",
        )

    def run_all_tests(self):
        """Run all evaluation tests."""
        logger.info("\n" + "="*60)
        logger.info("Starting Stock Market Q&A Agent Evaluation")
        logger.info("="*60 + "\n")

        tests = [
            self.test_real_time_price_lookup,
            self.test_historical_analysis,
            self.test_technical_indicators,
            self.test_multi_step_reasoning,
            self.test_volume_analysis,
            self.test_volatility_analysis,
            self.test_international_markets,
            self.test_rag_context_retrieval,
        ]

        for test in tests:
            try:
                test()
            except Exception as e:
                logger.error(f"Test failed: {str(e)}")

        self.print_summary()

    def print_summary(self):
        """Print evaluation summary."""
        logger.info("\n" + "="*60)
        logger.info("EVALUATION SUMMARY")
        logger.info("="*60)

        total = len(self.results)
        successful = sum(1 for r in self.results if r.get("success", False))
        failed = total - successful

        logger.info(f"Total Tests: {total}")
        logger.info(f"Successful: {successful}")
        logger.info(f"Failed: {failed}")
        logger.info(f"Success Rate: {(successful/total*100):.1f}%")

        if failed > 0:
            logger.info("\nFailed Tests:")
            for result in self.results:
                if not result.get("success", False):
                    logger.info(f"  - {result['description']}: {result.get('error', 'Unknown error')}")

        logger.info("="*60 + "\n")


def main():
    """Main evaluation function."""
    evaluator = AgentEvaluator()
    evaluator.run_all_tests()


if __name__ == "__main__":
    main()
