"""
Prepare evaluation datasets for Ragas RAG evaluation.

Handles loading raw evaluation samples from various formats (dicts, CSV, JSON)
and converting them into Ragas EvaluationDataset objects with proper validation.
"""

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from ragas import EvaluationDataset

logger = logging.getLogger(__name__)

REQUIRED_FIELDS_BY_METRIC = {
    "faithfulness": {"response", "retrieved_contexts"},
    "context_precision": {"user_input", "retrieved_contexts", "reference"},
    "context_recall": {"user_input", "retrieved_contexts", "reference"},
    "answer_relevancy": {"user_input", "response"},
    "factual_correctness": {"response", "reference"},
    "context_entity_recall": {"retrieved_contexts", "reference"},
    "answer_correctness": {"user_input", "response", "reference"},
    "answer_similarity": {"response", "reference"},
}


def validate_sample(sample: Dict[str, Any], metrics: Optional[List[str]] = None) -> List[str]:
    """Validate that a sample has the required fields for the given metrics.

    Args:
        sample: Dictionary containing evaluation sample data.
        metrics: List of metric names to validate against. If None, only checks
            that at least 'user_input' is present.

    Returns:
        List of warning messages for any missing fields.
    """
    warnings = []
    if "user_input" not in sample:
        warnings.append("Sample is missing 'user_input' field")

    if metrics:
        for metric_name in metrics:
            required = REQUIRED_FIELDS_BY_METRIC.get(metric_name, set())
            missing = required - set(sample.keys())
            if missing:
                warnings.append(
                    f"Sample is missing fields {missing} required by metric '{metric_name}'"
                )

    return warnings


def build_evaluation_dataset(
    samples: List[Dict[str, Any]],
    metrics: Optional[List[str]] = None,
) -> EvaluationDataset:
    """Build a Ragas EvaluationDataset from a list of sample dictionaries.

    Each sample should contain fields like:
        - user_input: The user query
        - response: The RAG system's generated response
        - retrieved_contexts: List of retrieved document strings
        - reference: The expected/golden answer

    Args:
        samples: List of dictionaries, each representing one evaluation sample.
        metrics: Optional list of metric names. Used to validate that each sample
            has the fields required by the chosen metrics.

    Returns:
        An EvaluationDataset ready for use with ragas.evaluate().

    Raises:
        ValueError: If no samples are provided or samples are invalid.
    """
    if not samples:
        raise ValueError("At least one evaluation sample is required")

    for i, sample in enumerate(samples):
        warnings = validate_sample(sample, metrics)
        for w in warnings:
            logger.warning("Sample %d: %s", i, w)

    logger.info("Building EvaluationDataset from %d samples", len(samples))
    dataset = EvaluationDataset.from_list(samples)
    logger.info("EvaluationDataset created with %d samples", len(dataset))
    return dataset


def load_samples_from_json(path: str) -> List[Dict[str, Any]]:
    """Load evaluation samples from a JSON file.

    The JSON file should contain a list of dictionaries, each with fields like
    user_input, response, retrieved_contexts, and reference.

    Args:
        path: Path to the JSON file.

    Returns:
        List of sample dictionaries.

    Raises:
        FileNotFoundError: If the JSON file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with open(file_path, "r") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("JSON file must contain a list of sample dictionaries")

    logger.info("Loaded %d samples from %s", len(data), path)
    return data


def load_samples_from_csv(path: str, context_separator: str = "|||") -> List[Dict[str, Any]]:
    """Load evaluation samples from a CSV file.

    The CSV file should have columns matching the expected sample fields.
    The 'retrieved_contexts' column should contain contexts separated by the
    given separator (default '|||').

    Args:
        path: Path to the CSV file.
        context_separator: String used to separate multiple contexts in the
            retrieved_contexts column.

    Returns:
        List of sample dictionaries.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    samples = []
    with open(file_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sample: Dict[str, Any] = dict(row)
            if "retrieved_contexts" in sample and isinstance(sample["retrieved_contexts"], str):
                sample["retrieved_contexts"] = [
                    ctx.strip() for ctx in sample["retrieved_contexts"].split(context_separator)
                ]
            samples.append(sample)

    logger.info("Loaded %d samples from %s", len(samples), path)
    return samples
