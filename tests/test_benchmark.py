"""Benchmark smoke test: the CLI command runs and produces numbers.

This test does not assert specific latency thresholds; it only verifies that
the benchmark completes without error and produces the expected output shape.
"""

from __future__ import annotations

from typer.testing import CliRunner

from drone_agent.cli import app

runner = CliRunner()


def test_benchmark_smoke(cli_config):
    """The benchmark command should run and print tables for each frame count."""
    result = runner.invoke(
        app,
        ["benchmark"],
        env={"DRONE_AGENT_CONFIG": str(cli_config)},
    )
    assert result.exit_code == 0, result.output
    # Should contain tables for all three frame counts
    for count in (10000, 50000, 100000):
        assert f"{count:,} frames" in result.output or f"{count} frames" in result.output
    # Should have the metric names
    assert "insert ms/batch" in result.output
    assert "index ms/batch" in result.output
    assert "time query" in result.output
    assert "object query" in result.output
    assert "fts query" in result.output
    assert "knn query" in result.output
    assert "hybrid query" in result.output