"""
Run Ragas evaluation on a prepared dataset with selected metrics.

Orchestrates the evaluation pipeline using Ragas's evaluate() function with
configurable concurrency, timeouts, and cost tracking.
"""

import logging
from typing import Any, Dict, Optional, Sequence

from ragas import EvaluationDataset
from ragas.dataset_schema import EvaluationResult
from ragas.evaluation import evaluate
from ragas.llms.base import BaseRagasLLM
from ragas.metrics.base import Metric
from ragas.run_config import RunConfig

logger = logging.getLogger(__name__)


def run_evaluation(
    dataset: EvaluationDataset,
    metrics: Sequence[Metric],
    llm: Optional[BaseRagasLLM] = None,
    embeddings: Optional[Any] = None,
    run_config: Optional[RunConfig] = None,
    show_progress: bool = True,
    raise_exceptions: bool = False,
    batch_size: Optional[int] = None,
    column_map: Optional[Dict[str, str]] = None,
) -> EvaluationResult:
    """Run Ragas evaluation on the dataset with the given metrics.

    This function wraps Ragas's evaluate() to score each sample in the dataset
    against each metric. The Executor manages concurrent async evaluation with
    configurable concurrency limits, timeouts, and retries.

    Args:
        dataset: The EvaluationDataset containing samples to evaluate.
        metrics: Sequence of Metric instances to score.
        llm: Optional evaluator LLM. If None, Ragas defaults to OpenAI gpt-4o-mini.
        embeddings: Optional embedding model for metrics that require it.
        run_config: Configuration for timeouts, retries, and concurrency.
            Defaults to RunConfig(timeout=180, max_retries=10, max_workers=16).
        show_progress: Whether to display a progress bar.
        raise_exceptions: If True, raise on metric failures. If False, return
            NaN for failed samples.
        batch_size: Optional batch size for batched execution.
        column_map: Optional column name remapping for non-standard datasets.

    Returns:
        EvaluationResult containing per-sample scores, aggregate means, and
        optional cost tracking data.
    """
    if run_config is None:
        run_config = RunConfig()

    logger.info(
        "Starting evaluation: %d samples, %d metrics",
        len(dataset),
        len(metrics),
    )
    logger.info("Metrics: %s", [m.name for m in metrics])
    logger.info(
        "RunConfig: timeout=%ds, max_retries=%d, max_workers=%d",
        run_config.timeout,
        run_config.max_retries,
        run_config.max_workers,
    )

    result = evaluate(
        dataset=dataset,
        metrics=list(metrics),
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
        show_progress=show_progress,
        raise_exceptions=raise_exceptions,
        batch_size=batch_size,
        column_map=column_map,
    )

    logger.info("Evaluation complete. Aggregate scores: %s", result)
    return result
