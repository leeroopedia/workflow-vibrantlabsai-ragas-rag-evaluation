"""
Select and configure Ragas evaluation metrics for RAG systems.

Provides functions to select from Ragas's built-in metrics organized into
retrieval metrics (ContextPrecision, ContextRecall, ContextEntityRecall)
and generation metrics (Faithfulness, FactualCorrectness, AnswerRelevancy,
AnswerCorrectness).
"""

import logging
from typing import Dict, List, Optional, Sequence

from ragas.metrics.base import Metric

logger = logging.getLogger(__name__)

# Registry of available metric names to their import paths
AVAILABLE_METRICS: Dict[str, str] = {
    # Retrieval metrics
    "context_precision": "ragas.metrics._context_precision:LLMContextPrecisionWithReference",
    "context_recall": "ragas.metrics._context_recall:LLMContextRecall",
    "context_entity_recall": "ragas.metrics._context_entities_recall:ContextEntityRecall",
    # Generation metrics
    "faithfulness": "ragas.metrics._faithfulness:Faithfulness",
    "factual_correctness": "ragas.metrics._factual_correctness:FactualCorrectness",
    "answer_relevancy": "ragas.metrics._answer_relevance:AnswerRelevancy",
    "answer_correctness": "ragas.metrics._answer_correctness:AnswerCorrectness",
    "answer_similarity": "ragas.metrics._answer_similarity:AnswerSimilarity",
    # Other metrics
    "noise_sensitivity": "ragas.metrics._noise_sensitivity:NoiseSensitivity",
    "aspect_critic": "ragas.metrics._aspect_critic:AspectCritic",
}

DEFAULT_METRIC_NAMES = [
    "faithfulness",
    "context_precision",
    "answer_relevancy",
    "context_recall",
]


def _import_metric(import_path: str) -> type:
    """Dynamically import a metric class from its module path.

    Args:
        import_path: String in "module.path:ClassName" format.

    Returns:
        The metric class.
    """
    module_path, class_name = import_path.rsplit(":", 1)
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def get_metrics_by_name(
    metric_names: List[str],
    metric_params: Optional[Dict[str, Dict]] = None,
) -> Sequence[Metric]:
    """Get a list of Ragas metric instances by their names.

    Args:
        metric_names: List of metric names to instantiate (e.g., ["faithfulness",
            "context_precision"]).
        metric_params: Optional dictionary mapping metric names to keyword
            arguments for their constructors.

    Returns:
        Sequence of initialized Metric instances.

    Raises:
        ValueError: If a metric name is not recognized.
    """
    metric_params = metric_params or {}
    metrics = []

    for name in metric_names:
        if name not in AVAILABLE_METRICS:
            available = ", ".join(sorted(AVAILABLE_METRICS.keys()))
            raise ValueError(
                f"Unknown metric '{name}'. Available metrics: {available}"
            )

        metric_cls = _import_metric(AVAILABLE_METRICS[name])
        params = metric_params.get(name, {})
        metric = metric_cls(**params)
        metrics.append(metric)
        logger.info("Selected metric: %s", name)

    return metrics


def get_default_metrics() -> Sequence[Metric]:
    """Get the default set of RAG evaluation metrics.

    Returns Faithfulness, ContextPrecision, AnswerRelevancy, and ContextRecall.

    Returns:
        Sequence of default Metric instances.
    """
    logger.info("Using default metrics: %s", DEFAULT_METRIC_NAMES)
    return get_metrics_by_name(DEFAULT_METRIC_NAMES)


def list_available_metrics() -> List[str]:
    """List all available metric names.

    Returns:
        Sorted list of metric name strings.
    """
    return sorted(AVAILABLE_METRICS.keys())
