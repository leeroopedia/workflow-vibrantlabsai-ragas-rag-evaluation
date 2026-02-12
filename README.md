# RAG Evaluation with Ragas

> Evaluate Retrieval-Augmented Generation (RAG) systems using Ragas metrics for retrieval quality, faithfulness, and answer correctness.

## Overview

### What is this?

This workflow provides a structured pipeline for evaluating RAG systems. It measures how well a RAG system retrieves relevant context from documents, whether the generated response is faithful to that context, and whether the final answer is factually correct. It uses the [Ragas](https://github.com/explodinggradients/ragas) evaluation toolkit under the hood.

### Why use this?

Without systematic evaluation, RAG system quality is assessed through manual "vibe checks" -- reading outputs and guessing whether they're good enough. This workflow replaces that with objective, reproducible metrics that quantify retrieval and generation quality across dimensions like faithfulness, context precision, and answer relevancy. It helps catch hallucinations, poor retrieval ranking, and missing context retrieval before they reach production.

### When to use this?

Use this workflow when you have a functioning RAG system and need to quantify its performance. You should have a set of test queries with expected answers and want to assess how well your retrieval pipeline ranks relevant documents and how faithfully the LLM generates answers from retrieved context.

**Example use cases:**

- Benchmarking a new RAG pipeline before deployment
- Comparing retrieval strategies (e.g., keyword vs. semantic search)
- Detecting hallucination regressions after model or prompt changes
- Measuring the impact of chunking strategy changes on answer quality

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (or another supported LLM provider)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-vibrantlabsai-ragas-rag-evaluation.git
cd workflow-vibrantlabsai-ragas-rag-evaluation
pip install -r requirements.txt
```

### Set your API key

```bash
export OPENAI_API_KEY="your-api-key-here"
```

### Run with example data

```bash
python scripts/run_evaluation.py --example
```

### Run with your own data

```bash
python scripts/run_evaluation.py --data examples/sample_data.json --metrics faithfulness answer_relevancy
```

---

## Project Structure

```
workflow-vibrantlabsai-ragas-rag-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml               # Default evaluation configuration
│   ├── minimal.yaml               # Quick smoke-test configuration
│   └── comprehensive.yaml         # Full evaluation with all metrics
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py             # Dataset loading and preparation
│   ├── llm/
│   │   ├── __init__.py
│   │   └── config.py              # LLM and embedding configuration
│   ├── metrics/
│   │   ├── __init__.py
│   │   └── selector.py            # Metric selection and instantiation
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── runner.py              # Evaluation execution
│   │   └── analysis.py            # Result analysis and export
│   └── utils/
│       ├── __init__.py
│       └── config_loader.py       # YAML configuration loader
├── scripts/
│   ├── run_evaluation.py          # Main entry point
│   └── prepare_dataset.py         # Dataset preparation helper
├── examples/
│   └── sample_data.json           # Example evaluation dataset
└── tests/
    ├── __init__.py
    ├── test_dataset.py            # Dataset preparation tests
    └── test_metrics.py            # Metric selection tests
```

**Why this structure?** This is an evaluation/benchmarking workflow, so the code is organized around the five-step evaluation pipeline: data preparation, LLM configuration, metric selection, evaluation execution, and result analysis. Each step lives in its own module under `src/`, with entry-point scripts in `scripts/` and preset configurations in `config/`.

---

## Configuration

The workflow can be configured via YAML files, command-line arguments, or a combination of both. Command-line arguments override YAML values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `llm.model` | Evaluator LLM model name | `gpt-4o-mini` |
| `llm.provider` | LLM provider | `openai` |
| `metrics` | List of metric names to evaluate | `[faithfulness, context_precision, answer_relevancy, context_recall]` |
| `run_config.timeout` | Per-metric timeout in seconds | `180` |
| `run_config.max_workers` | Max concurrent evaluation tasks | `16` |
| `run_config.max_retries` | Retries on transient failures | `10` |
| `output.path` | Path to save results file | _(none)_ |

### Available Metrics

| Metric | Type | Required Fields | What It Measures |
|--------|------|-----------------|------------------|
| `faithfulness` | Generation | `response`, `retrieved_contexts` | Whether the response is grounded in retrieved context |
| `context_precision` | Retrieval | `user_input`, `retrieved_contexts`, `reference` | Whether relevant contexts are ranked higher |
| `context_recall` | Retrieval | `user_input`, `retrieved_contexts`, `reference` | Whether all relevant information is retrieved |
| `answer_relevancy` | Generation | `user_input`, `response` | Whether the response addresses the question |
| `factual_correctness` | Generation | `response`, `reference` | Whether the response is factually accurate |
| `answer_correctness` | Generation | `user_input`, `response`, `reference` | Combined semantic and factual correctness |
| `answer_similarity` | Generation | `response`, `reference` | Semantic similarity to the reference answer |
| `context_entity_recall` | Retrieval | `retrieved_contexts`, `reference` | Whether key entities are present in retrieved context |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare your evaluation data

Create a JSON file with your RAG system's outputs. Each sample needs:

```json
[
  {
    "user_input": "What is machine learning?",
    "response": "Machine learning is a subset of AI...",
    "retrieved_contexts": ["Machine learning (ML) is a field of..."],
    "reference": "Machine learning is a branch of artificial intelligence..."
  }
]
```

Or generate a template file:

```bash
python scripts/prepare_dataset.py --output data/my_samples.json
```

#### 2. Run evaluation

With a config file:

```bash
python scripts/run_evaluation.py --config config/default.yaml --data data/my_samples.json
```

With command-line arguments:

```bash
python scripts/run_evaluation.py \
    --data data/my_samples.json \
    --metrics faithfulness context_precision answer_relevancy \
    --model gpt-4o \
    --output results/eval_results.csv
```

#### 3. Review results

The evaluation prints a summary table to stdout and optionally exports full per-sample results to CSV or JSON.

### Advanced Options

```bash
# List all available metrics
python scripts/run_evaluation.py --list-metrics

# Adjust concurrency and timeout
python scripts/run_evaluation.py --example --timeout 300 --max-workers 8

# Export as JSON
python scripts/run_evaluation.py --example --output results/eval.json

# Disable progress bar (useful for CI)
python scripts/run_evaluation.py --example --no-progress
```

### Interpreting Results

| Metric Score | Interpretation |
|-------------|----------------|
| **Low Faithfulness** (< 0.7) | The LLM is hallucinating or adding information not in the retrieved context |
| **Low Context Precision** (< 0.7) | Irrelevant documents are ranked too high in retrieval results |
| **Low Context Recall** (< 0.7) | Relevant information is not being retrieved at all |
| **Low Answer Relevancy** (< 0.7) | The response doesn't address the user's actual question |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## References

- [Ragas Documentation](https://docs.ragas.io)
- [Ragas GitHub Repository](https://github.com/explodinggradients/ragas)
- [RAG Evaluation Tutorial](https://docs.ragas.io/en/latest/getstarted/rag_eval/)

---

## License

This project is provided under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0), consistent with the Ragas project.
