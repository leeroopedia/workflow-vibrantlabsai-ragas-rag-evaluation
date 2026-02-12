#!/usr/bin/env python3
"""
Run a RAG evaluation workflow using Ragas metrics.

This is the main entry point for running the full evaluation pipeline:
1. Load evaluation samples from a file or use built-in examples
2. Configure the evaluator LLM and embeddings
3. Select metrics
4. Run evaluation
5. Analyze and export results

Usage:
    python scripts/run_evaluation.py --config config/default.yaml
    python scripts/run_evaluation.py --data samples.json --metrics faithfulness context_precision
    python scripts/run_evaluation.py --example
    python scripts/run_evaluation.py --help

Environment Variables:
    OPENAI_API_KEY    Required for OpenAI-based evaluation (default provider)
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import (
    build_evaluation_dataset,
    load_samples_from_csv,
    load_samples_from_json,
)
from src.evaluation.analysis import export_results, print_summary
from src.evaluation.runner import run_evaluation
from src.llm.config import configure_embeddings, configure_llm
from src.metrics.selector import get_default_metrics, get_metrics_by_name, list_available_metrics
from src.utils.config_loader import get_nested, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


EXAMPLE_SAMPLES = [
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
    {
        "user_input": "Who won two Nobel Prizes for research on radioactivity?",
        "response": "Marie Curie won two Nobel Prizes for her research on radioactivity.",
        "retrieved_contexts": [
            "Marie Curie was a physicist and chemist who conducted pioneering "
            "research on radioactivity and won two Nobel Prizes."
        ],
        "reference": "Marie Curie was a physicist and chemist who conducted "
        "pioneering research on radioactivity and won two Nobel Prizes.",
    },
    {
        "user_input": "What is the theory of evolution by natural selection?",
        "response": "Charles Darwin introduced the theory of evolution by natural selection.",
        "retrieved_contexts": [
            "Charles Darwin introduced the theory of evolution by natural "
            "selection in his book 'On the Origin of Species'."
        ],
        "reference": "Charles Darwin introduced the theory of evolution by "
        "natural selection in his book 'On the Origin of Species'.",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run RAG evaluation using Ragas metrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--data",
        type=str,
        help="Path to evaluation data file (JSON or CSV)",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        help="Metric names to use (e.g., faithfulness context_precision)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="Evaluator LLM model name (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="openai",
        help="LLM provider (default: openai)",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to save results file (CSV or JSON based on extension)",
    )
    parser.add_argument(
        "--example",
        action="store_true",
        help="Run with built-in example data (no data file needed)",
    )
    parser.add_argument(
        "--list-metrics",
        action="store_true",
        help="List all available metrics and exit",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Timeout in seconds for each metric evaluation (default: 180)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=16,
        help="Maximum concurrent evaluation workers (default: 16)",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar",
    )

    args = parser.parse_args()

    if args.list_metrics:
        print("Available metrics:")
        for name in list_available_metrics():
            print(f"  - {name}")
        return

    # Load configuration from YAML if provided
    config = {}
    if args.config:
        config = load_config(args.config)

    # Step 1: Load evaluation samples
    logger.info("Step 1: Preparing evaluation dataset...")

    if args.example:
        logger.info("Using built-in example samples")
        samples = EXAMPLE_SAMPLES
    elif args.data:
        data_path = args.data
        if data_path.endswith(".json"):
            samples = load_samples_from_json(data_path)
        elif data_path.endswith(".csv"):
            samples = load_samples_from_csv(data_path)
        else:
            logger.error("Unsupported data format. Use .json or .csv")
            sys.exit(1)
    elif "data" in config and "path" in config["data"]:
        data_path = config["data"]["path"]
        if data_path.endswith(".json"):
            samples = load_samples_from_json(data_path)
        elif data_path.endswith(".csv"):
            samples = load_samples_from_csv(data_path)
        else:
            logger.error("Unsupported data format in config. Use .json or .csv")
            sys.exit(1)
    else:
        logger.error(
            "No data source specified. Use --data <file>, --example, or --config <yaml>"
        )
        sys.exit(1)

    # Step 2: Configure LLM and embeddings
    logger.info("Step 2: Configuring evaluator LLM and embeddings...")

    model = args.model or get_nested(config, "llm.model", "gpt-4o-mini")
    provider = args.provider or get_nested(config, "llm.provider", "openai")

    llm = configure_llm(model=model, provider=provider)

    # Step 3: Select metrics
    logger.info("Step 3: Selecting evaluation metrics...")

    metric_names = args.metrics or get_nested(config, "metrics", None)
    if metric_names:
        metrics = get_metrics_by_name(metric_names)
    else:
        metrics = get_default_metrics()

    dataset = build_evaluation_dataset(samples, metrics=[m.name for m in metrics])

    # Step 4: Run evaluation
    logger.info("Step 4: Running evaluation...")

    from ragas.run_config import RunConfig

    timeout = args.timeout or get_nested(config, "run_config.timeout", 180)
    max_workers = args.max_workers or get_nested(config, "run_config.max_workers", 16)
    run_config = RunConfig(timeout=timeout, max_workers=max_workers)

    result = run_evaluation(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        run_config=run_config,
        show_progress=not args.no_progress,
    )

    # Step 5: Analyze results
    logger.info("Step 5: Analyzing results...")

    print_summary(result)

    output_path = args.output or get_nested(config, "output.path", None)
    if output_path:
        fmt = "json" if output_path.endswith(".json") else "csv"
        export_results(result, output_path, format=fmt)
        logger.info("Results saved to %s", output_path)

    logger.info("Evaluation workflow complete!")


if __name__ == "__main__":
    main()
