"""Tests for dataset preparation utilities."""

import json
import os
import tempfile

import pytest

from src.data.dataset import (
    build_evaluation_dataset,
    load_samples_from_csv,
    load_samples_from_json,
    validate_sample,
)


VALID_SAMPLE = {
    "user_input": "What is gravity?",
    "response": "Gravity is a fundamental force.",
    "retrieved_contexts": ["Gravity is one of the four fundamental forces."],
    "reference": "Gravity is a fundamental force of nature.",
}


class TestValidateSample:
    def test_valid_sample_no_metrics(self):
        warnings = validate_sample(VALID_SAMPLE)
        assert warnings == []

    def test_missing_user_input(self):
        sample = {"response": "test"}
        warnings = validate_sample(sample)
        assert any("user_input" in w for w in warnings)

    def test_validates_metric_fields(self):
        sample = {"user_input": "test"}
        warnings = validate_sample(sample, metrics=["faithfulness"])
        assert any("faithfulness" in w for w in warnings)

    def test_valid_for_answer_relevancy(self):
        sample = {"user_input": "test", "response": "test"}
        warnings = validate_sample(sample, metrics=["answer_relevancy"])
        assert warnings == []


class TestBuildEvaluationDataset:
    def test_builds_from_valid_samples(self):
        dataset = build_evaluation_dataset([VALID_SAMPLE])
        assert len(dataset) == 1

    def test_raises_on_empty_samples(self):
        with pytest.raises(ValueError, match="At least one"):
            build_evaluation_dataset([])


class TestLoadSamplesFromJson:
    def test_loads_json(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump([VALID_SAMPLE], f)
            f.flush()
            samples = load_samples_from_json(f.name)
        os.unlink(f.name)
        assert len(samples) == 1
        assert samples[0]["user_input"] == VALID_SAMPLE["user_input"]

    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_samples_from_json("/nonexistent/file.json")


class TestLoadSamplesFromCsv:
    def test_loads_csv(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("user_input,response,retrieved_contexts,reference\n")
            f.write(
                "What is gravity?,Gravity is a force.,Context 1|||Context 2,Reference\n"
            )
            f.flush()
            samples = load_samples_from_csv(f.name)
        os.unlink(f.name)
        assert len(samples) == 1
        assert isinstance(samples[0]["retrieved_contexts"], list)
        assert len(samples[0]["retrieved_contexts"]) == 2

    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_samples_from_csv("/nonexistent/file.csv")
