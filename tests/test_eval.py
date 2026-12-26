"""The offline benchmark must run and pass its quality gate."""

from app.eval.runner import check_thresholds, render_markdown, run_benchmark


def test_offline_benchmark_runs_and_passes_gate():
    report = run_benchmark()
    assert report["dataset"]["documents"] >= 20
    assert report["dataset"]["queries"] >= 25
    hybrid = report["retrieval"]["hybrid_rerank"]
    vector = report["retrieval"]["vector"]
    assert hybrid["recall_at_5"] >= vector["recall_at_5"]
    assert report["agent"]["task_success_rate"] >= 0.9
    assert check_thresholds(report) == []
    markdown = render_markdown(report)
    assert "Recall@5" in markdown
    assert "Task success rate" in markdown
