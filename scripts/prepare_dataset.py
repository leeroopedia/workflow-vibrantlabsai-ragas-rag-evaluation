#!/usr/bin/env python3
"""
Prepare an evaluation dataset from RAG system outputs.

Collects query-response-context triplets and packages them into a format
suitable for Ragas evaluation. Supports outputting to JSON or CSV.

Usage:
    python scripts/prepare_dataset.py --output data/samples.json
    python scripts/prepare_dataset.py --output data/samples.csv --format csv
    python scripts/prepare_dataset.py --help
"""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


SAMPLE_DATA = [
    {
        "user_input": "Who introduced the theory of relativity?",
        "response": "Albert Einstein introduced the theory of relativity.",
        "retrieved_contexts": [
            "Albert Einstein proposed the theory of relativity, which transformed "
            "our understanding of time, space, and gravity."
        ],
        "reference": "Albert Einstein proposed the theory of relativity, which "
        "transformed our understanding of time, space, and gravity.",
    },
    {
        "user_input": "Who was the first computer programmer?",
        "response": "Ada Lovelace is regarded as the first computer programmer.",
        "retrieved_contexts": [
            "Ada Lovelace is regarded as the first computer programmer for her "
            "work on Charles Babbage's early mechanical computer, the Analytical Engine."
        ],
        "reference": "Ada Lovelace is regarded as the first computer programmer "
        "for her work on Charles Babbage's early mechanical computer, the Analytical Engine.",
    },
    {
        "user_input": "What did Isaac Newton contribute to science?",
        "response": "Isaac Newton formulated the laws of motion and universal gravitation.",
        "retrieved_contexts": [
            "Isaac Newton formulated the laws of motion and universal gravitation, "
            "laying the foundation for classical mechanics."
        ],
        "reference": "Isaac Newton formulated the laws of motion and universal "
        "gravitation, laying the foundation for classical mechanics.",
    },
]


def write_json(samples, output_path: str) -> None:
    """Write samples to a JSON file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(samples, f, indent=2)
    logger.info("Wrote %d samples to %s (JSON)", len(samples), output_path)


def write_csv(samples, output_path: str, context_separator: str = "|||") -> None:
    """Write samples to a CSV file.

    Multiple retrieved_contexts are joined with the separator.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["user_input", "response", "retrieved_contexts", "reference"]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            row = dict(sample)
            if isinstance(row.get("retrieved_contexts"), list):
                row["retrieved_contexts"] = context_separator.join(row["retrieved_contexts"])
            writer.writerow(row)

    logger.info("Wrote %d samples to %s (CSV)", len(samples), output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare evaluation dataset for Ragas RAG evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output file path (e.g., data/samples.json or data/samples.csv)",
    )
    parser.add_argument(
        "--format",
        choices=["json", "csv"],
        default=None,
        help="Output format (auto-detected from file extension if not specified)",
    )

    args = parser.parse_args()

    fmt = args.format
    if fmt is None:
        if args.output.endswith(".json"):
            fmt = "json"
        elif args.output.endswith(".csv"):
            fmt = "csv"
        else:
            logger.error("Cannot infer format from extension. Use --format json|csv")
            sys.exit(1)

    if fmt == "json":
        write_json(SAMPLE_DATA, args.output)
    else:
        write_csv(SAMPLE_DATA, args.output)

    print(f"Sample dataset written to: {args.output}")
    print("Edit this file with your own RAG system outputs before running evaluation.")


if __name__ == "__main__":
    main()
