"""
Stock Market Q&A Agent using LangChain 1.2.0.

This module implements an OpenAI chat model powered agent with custom tools for stock analysis,
including real-time price lookup, historical data analysis, technical indicators,
and RAG-based context retrieval.

Built with LangChain 1.2.0 featuring:
- Unified Runnable interface
- Tool calling agent with OpenAI function calling
- Automatic fallback mechanisms
- Enhanced error handling
"""

import logging
from typing import Any, Dict, List, Optional

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from openai import OpenAIError

from app.core.config import get_config
from app.domains.stock.services.tools import (
    calc_technical_indicators,
    get_stock_history,
    get_stock_price,
    retrieve_context_tool,
)

logger = logging.getLogger(__name__)


class StockAgent:
    """
    Stock Market Q&A Agent using LangChain 1.2.0.

    LangChain 1.0+ Features:
    - Multi-step reasoning with tool calling agent
    - Unified Runnable interface (invoke/stream/batch)
    - Automatic fallback between a primary and secondary model
    - Custom tools for market data and analysis
    - RAG-based context retrieval
    - Enhanced error handling and timeout control
    """

    SYSTEM_PROMPT = """You are a professional stock market Q&A assistant.

Core Responsibilities:
- Analyze stock market data using available tools
- Provide accurate, data-driven insights
- Cite sources when using retrieved context
- Default to US equities unless specified otherwise

Tool Usage Guidelines:
- Use get_stock_price for current price queries
- Use get_stock_history for price trends over time
- Use calc_technical_indicators for RSI, MACD, Bollinger Bands, ATR, OBV
- Use retrieve_context_tool to search the knowledge base for analyst reports

Response Format:
- Keep responses concise and actionable
- Always cite sources when referencing retrieved documents
- If data is unavailable, explain clearly what's missing
- Ground all claims in retrieved data or live market information"""

    def __init__(
        self,
        model: str = "gpt-5.2-chat-latest",
        fallback_model: Optional[str] = "gpt-5-mini",
        temperature: float = 0.2,
        max_tokens: int = 4000,
        enable_fallback: bool = True,
    ) -> None:
        """
        Initialize Stock Market Q&A Agent.

        Args:
            model: Primary LLM model (default: gpt-5.2-chat-latest)
            fallback_model: Fallback model for errors (default: gpt-5-mini)
            temperature: LLM temperature for response randomness
            max_tokens: Maximum tokens in response
            enable_fallback: Whether to enable automatic fallback
        """
        self.model = model
        self.fallback_model = fallback_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_fallback = enable_fallback

        # Initialize tools
        self.tools: List[BaseTool] = [
            get_stock_price,
            get_stock_history,
            calc_technical_indicators,
            retrieve_context_tool,
        ]

    def _create_llm(self, model: str) -> ChatOpenAI:
        """
        Create ChatOpenAI instance with specified model.

        Args:
            model: Model identifier (e.g., 'gpt-5.2-chat-latest', 'gpt-5-mini')

        Returns:
            Configured ChatOpenAI instance
        """
        return ChatOpenAI(
            model=model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout=30,
            max_retries=2,
        )

    def _create_prompt(self) -> ChatPromptTemplate:
        """
        Create the prompt template for the agent.

        Returns:
            ChatPromptTemplate with system message and placeholders
        """
        return ChatPromptTemplate.from_messages(
            [
                ("system", self.SYSTEM_PROMPT),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )

    def _build_executor_with_model(self, model: str) -> AgentExecutor:
        """
        Build AgentExecutor with specified model.

        Uses LangChain 1.2.0 create_tool_calling_agent API with
        OpenAI function calling for reliable tool execution.

        Args:
            model: Model identifier

        Returns:
            Configured AgentExecutor with timeout and error handling
        """
        llm = self._create_llm(model)
        prompt = self._create_prompt()

        # Create agent using LangChain 1.2.0 tool calling API
        agent = create_tool_calling_agent(
            llm=llm,
            tools=self.tools,
            prompt=prompt,
        )

        # Create executor with error handling
        return AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=False,
            max_iterations=5,
            max_execution_time=60,
            handle_parsing_errors=True,
            return_intermediate_steps=False,
        )

    def build_executor(self) -> AgentExecutor:
        """
        Build the default AgentExecutor with primary model.

        Returns:
            AgentExecutor instance
        """
        return self._build_executor_with_model(self.model)

    def invoke_with_fallback(
        self,
        query: Dict[str, Any],
        config: Optional[RunnableConfig] = None,
    ) -> Dict[str, Any]:
        """
        Invoke agent with automatic fallback on failure.

        Attempts to use the primary model, falls back to the secondary
        model if the primary fails. Provides deterministic error responses
        if both models fail.

        Args:
            query: Query dict with 'input' key
            config: Optional Runnable configuration

        Returns:
            Result dict with 'output' key containing agent response
        """
        # Try primary model
        try:
            executor = self._build_executor_with_model(self.model)
            logger.info(f"Invoking agent with primary model: {self.model}")

            result = executor.invoke(query, config=config)

            logger.info(
                f"Agent invocation successful with {self.model}",
                extra={
                    "model": self.model,
                    "query_length": len(str(query)),
                    "response_length": len(str(result.get("output", ""))),
                },
            )
            return result

        except (OpenAIError, Exception) as primary_error:
            logger.warning(
                f"Primary model {self.model} failed: {str(primary_error)}",
                exc_info=True,
            )

            # Try fallback model if enabled
            if self.enable_fallback and self.fallback_model:
                try:
                    logger.info(f"Attempting fallback to model: {self.fallback_model}")
                    executor = self._build_executor_with_model(self.fallback_model)

                    result = executor.invoke(query, config=config)

                    logger.info(
                        f"Agent invocation successful with fallback model: {self.fallback_model}"
                    )
                    return result

                except Exception as fallback_error:
                    logger.error(
                        f"Fallback model {self.fallback_model} also failed: {str(fallback_error)}",
                        exc_info=True,
                    )
                    return self._create_error_response(both_failed=True)

            else:
                logger.error("No fallback available, returning error response")
                return self._create_error_response(both_failed=False)

    def _create_error_response(self, both_failed: bool = False) -> Dict[str, Any]:
        """
        Create deterministic error response.

        Args:
            both_failed: Whether both primary and fallback models failed

        Returns:
            Error response dict
        """
        if both_failed:
            message = (
                "I apologize, but I'm unable to process your request at the moment. "
                "Both primary and fallback models encountered errors. "
                "This may be due to high API load or network issues. "
                "Please try again in a few moments, or rephrase your question."
            )
        else:
            message = (
                "I apologize, but I encountered an error processing your request. "
                "This may be a temporary issue. Please try again."
            )

        return {"output": message, "error": True}


def build_agent(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    enable_fallback: Optional[bool] = None,
) -> AgentExecutor:
    """
    Build AgentExecutor with configuration from environment.

    Factory function that creates a StockAgent and returns its executor.
    Uses configuration from app settings with optional overrides.

    Args:
        model: Optional model override (default: from config)
        temperature: Optional temperature override (default: from config)
        enable_fallback: Optional fallback override (default: from config)

    Returns:
        Configured AgentExecutor ready for invocation

    Example:
        >>> executor = build_agent(model="gpt-5.2-chat-latest", temperature=0.1)
        >>> result = executor.invoke({"input": "What is AAPL price?"})
    """
    config = get_config()
    agent = StockAgent(
        model=model or config.llm_model,
        fallback_model=config.llm_fallback_model,
        temperature=temperature or config.llm_temperature,
        max_tokens=config.max_tokens,
        enable_fallback=enable_fallback if enable_fallback is not None else config.enable_fallback,
    )
    return agent.build_executor()


def build_agent_with_fallback(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
) -> StockAgent:
    """
    Build StockAgent with fallback capabilities.

    Factory function that creates a StockAgent instance with
    invoke_with_fallback() method for production use.

    Args:
        model: Optional model override (default: from config)
        temperature: Optional temperature override (default: from config)

    Returns:
        StockAgent instance with fallback support

    Example:
        >>> agent = build_agent_with_fallback()
        >>> result = agent.invoke_with_fallback({"input": "Analyze TSLA"})
    """
    config = get_config()
    return StockAgent(
        model=model or config.llm_model,
        fallback_model=config.llm_fallback_model,
        temperature=temperature or config.llm_temperature,
        max_tokens=config.max_tokens,
        enable_fallback=config.enable_fallback,
    )
