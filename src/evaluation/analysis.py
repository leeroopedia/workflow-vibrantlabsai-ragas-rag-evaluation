"""
Analyze and export Ragas evaluation results.

Provides functions for inspecting EvaluationResult objects, extracting
per-metric scores, identifying failure cases, and exporting to various formats.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from ragas.dataset_schema import EvaluationResult

logger = logging.getLogger(__name__)


def analyze_results(result: EvaluationResult) -> Dict[str, Any]:
    """Analyze evaluation results and return a summary dictionary.

    Extracts aggregate scores, per-metric statistics, and identifies
    low-scoring samples that may need attention.

    Args:
        result: The EvaluationResult from ragas.evaluate().

    Returns:
        Dictionary with keys:
            - aggregate_scores: Dict of metric name -> mean score
            - per_metric_stats: Dict of metric name -> {mean, min, max, std}
            - low_scoring_samples: List of (sample_index, metric, score) for
              scores below 0.5
            - total_samples: Number of samples evaluated
    """
    df = result.to_pandas()
    metric_columns = [col for col in df.columns if col not in _NON_METRIC_COLUMNS]

    aggregate_scores = {}
    per_metric_stats = {}
    low_scoring_samples = []

    for col in metric_columns:
        scores = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(scores) == 0:
            continue

        aggregate_scores[col] = float(scores.mean())
        per_metric_stats[col] = {
            "mean": float(scores.mean()),
            "min": float(scores.min()),
            "max": float(scores.max()),
            "std": float(scores.std()),
        }

        for idx, score in scores.items():
            if score < 0.5:
                low_scoring_samples.append({
                    "sample_index": int(idx),
                    "metric": col,
                    "score": float(score),
                })

    summary = {
        "aggregate_scores": aggregate_scores,
        "per_metric_stats": per_metric_stats,
        "low_scoring_samples": low_scoring_samples,
        "total_samples": len(df),
    }

    logger.info("Analysis complete: %d samples, %d metrics", len(df), len(metric_columns))
    if low_scoring_samples:
        logger.warning(
            "Found %d low-scoring entries (score < 0.5)", len(low_scoring_samples)
        )

    return summary


def export_results(
    result: EvaluationResult,
    output_path: str,
    format: str = "csv",
) -> str:
    """Export evaluation results to a file.

    Args:
        result: The EvaluationResult to export.
        output_path: Path where the results file will be written.
        format: Output format, one of "csv", "json".

    Returns:
        The path where results were saved.

    Raises:
        ValueError: If the format is not supported.
    """
    df = result.to_pandas()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if format == "csv":
        df.to_csv(output, index=False)
    elif format == "json":
        df.to_json(output, orient="records", indent=2)
    else:
        raise ValueError(f"Unsupported format '{format}'. Use 'csv' or 'json'.")

    logger.info("Results exported to %s (%s format)", output, format)
    return str(output)


def print_summary(result: EvaluationResult) -> None:
    """Print a formatted summary of evaluation results to stdout.

    Args:
        result: The EvaluationResult to summarize.
    """
    analysis = analyze_results(result)

    print("\n" + "=" * 60)
    print("  RAG Evaluation Results")
    print("=" * 60)
    print(f"\n  Total samples evaluated: {analysis['total_samples']}")
    print("\n  Aggregate Scores:")
    print("  " + "-" * 40)

    for metric, score in analysis["aggregate_scores"].items():
        bar = _score_bar(score)
        print(f"  {metric:<30} {score:.4f}  {bar}")

    if analysis["low_scoring_samples"]:
        print(f"\n  Low-scoring samples (< 0.5): {len(analysis['low_scoring_samples'])}")
        for entry in analysis["low_scoring_samples"][:5]:
            print(
                f"    Sample {entry['sample_index']}: "
                f"{entry['metric']} = {entry['score']:.4f}"
            )
        if len(analysis["low_scoring_samples"]) > 5:
            print(f"    ... and {len(analysis['low_scoring_samples']) - 5} more")

    print("\n" + "=" * 60 + "\n")


def _score_bar(score: float, width: int = 20) -> str:
    """Create a simple text-based score bar."""
    filled = int(score * width)
    return "[" + "#" * filled + "." * (width - filled) + "]"


# Columns in the DataFrame that are not metric scores
_NON_METRIC_COLUMNS = {
    "user_input",
    "response",
    "retrieved_contexts",
    "reference",
    "reference_contexts",
    "multi_responses",
    "rubrics",
}
