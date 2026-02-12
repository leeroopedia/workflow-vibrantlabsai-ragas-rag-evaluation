"""
Configure LLM and embedding models for Ragas evaluation.

Supports multiple providers (OpenAI, Anthropic, etc.) through Ragas's
llm_factory and LangchainLLMWrapper abstractions.
"""

import logging
from typing import Any, Optional

from ragas.embeddings.base import BaseRagasEmbeddings, embedding_factory
from ragas.llms import llm_factory
from ragas.llms.base import BaseRagasLLM, LangchainLLMWrapper

logger = logging.getLogger(__name__)


def configure_llm(
    model: str = "gpt-4o-mini",
    provider: str = "openai",
    client: Optional[Any] = None,
    langchain_llm: Optional[Any] = None,
    **kwargs: Any,
) -> BaseRagasLLM:
    """Configure the evaluator LLM for Ragas metrics.

    This LLM is used as the "judge" for LLM-based metrics like Faithfulness,
    ContextPrecision, and ContextRecall. It is separate from the LLM used
    in the RAG system being evaluated.

    Args:
        model: Model name (e.g., "gpt-4o-mini", "gpt-4o", "claude-3-sonnet").
        provider: LLM provider ("openai", "anthropic", "google", etc.).
        client: Pre-configured API client instance. If None, one will be created.
        langchain_llm: A LangChain BaseLanguageModel instance to wrap. If
            provided, model/provider/client are ignored.
        **kwargs: Additional keyword arguments passed to llm_factory.

    Returns:
        A configured Ragas LLM instance.
    """
    if langchain_llm is not None:
        logger.info("Wrapping LangChain LLM: %s", type(langchain_llm).__name__)
        return LangchainLLMWrapper(langchain_llm)

    logger.info("Configuring LLM: model=%s, provider=%s", model, provider)
    llm = llm_factory(model=model, provider=provider, client=client, **kwargs)
    logger.info("LLM configured successfully")
    return llm


def configure_embeddings(
    provider: str = "openai",
    client: Optional[Any] = None,
    langchain_embeddings: Optional[Any] = None,
) -> BaseRagasEmbeddings:
    """Configure the embedding model for Ragas metrics.

    The embedding model is used by metrics that compute semantic similarity,
    such as AnswerRelevancy and SemanticSimilarity.

    Args:
        provider: Embedding provider ("openai", etc.).
        client: Pre-configured API client instance.
        langchain_embeddings: A LangChain Embeddings instance to wrap.

    Returns:
        A configured Ragas embeddings instance.
    """
    if langchain_embeddings is not None:
        from ragas.embeddings.base import LangchainEmbeddingsWrapper

        logger.info("Wrapping LangChain embeddings: %s", type(langchain_embeddings).__name__)
        return LangchainEmbeddingsWrapper(langchain_embeddings)

    logger.info("Configuring embeddings: provider=%s", provider)
    embeddings = embedding_factory(provider=provider, client=client)
    logger.info("Embeddings configured successfully")
    return embeddings
