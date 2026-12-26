"""python -m app.eval [--check] [--output-dir docs/benchmarks]"""

import argparse
import json
import sys
from pathlib import Path

from app.eval.runner import (
    DEFAULT_DATASET,
    check_thresholds,
    render_markdown,
    run_benchmark,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the AgentHub offline benchmark")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/benchmarks"))
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero when quality thresholds regress (CI gate)",
    )
    parser.add_argument("--no-write", action="store_true", help="do not write report files")
    args = parser.parse_args(argv)

    report = run_benchmark(args.dataset)
    if not args.no_write:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "results.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (args.output_dir / "REPORT.md").write_text(
            render_markdown(report), encoding="utf-8"
        )
    hybrid = report["retrieval"]["hybrid_rerank"]
    print(
        "retrieval hybrid+rerank: "
        f"recall@5={hybrid['recall_at_5']} mrr={hybrid['mrr']} "
        f"citation_accuracy={hybrid['citation_accuracy']} "
        f"refusal={hybrid['out_of_scope_refusal_rate']}"
    )
    print(
        "agent: "
        f"success={report['agent']['task_success_rate']} "
        f"tool_exact={report['agent']['tool_sequence_exact_match_rate']}"
    )
    if args.check:
        failures = check_thresholds(report)
        if failures:
            for failure in failures:
                print(f"EVAL GATE FAILED: {failure}", file=sys.stderr)
            return 1
        print("eval gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
