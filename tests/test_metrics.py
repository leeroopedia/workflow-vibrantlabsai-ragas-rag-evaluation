"""Tests for metric selection utilities."""

import pytest

from src.metrics.selector import (
    get_default_metrics,
    get_metrics_by_name,
    list_available_metrics,
)


class TestListAvailableMetrics:
    def test_returns_sorted_list(self):
        names = list_available_metrics()
        assert names == sorted(names)
        assert len(names) > 0

    def test_contains_core_metrics(self):
        names = list_available_metrics()
        assert "faithfulness" in names
        assert "context_precision" in names
        assert "answer_relevancy" in names


class TestGetMetricsByName:
    def test_raises_on_unknown_metric(self):
        with pytest.raises(ValueError, match="Unknown metric"):
            get_metrics_by_name(["nonexistent_metric"])


class TestGetDefaultMetrics:
    def test_returns_four_metrics(self):
        metrics = get_default_metrics()
        assert len(metrics) == 4
