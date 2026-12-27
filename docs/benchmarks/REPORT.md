# AgentHub Offline Benchmark Report

Generated: 2026-12-27T02:29:11.422767+00:00
Environment: Python 3.12.3, Linux-7.0.0-58-generic-x86_64-with-glibc2.39
Providers: offline deterministic (hash embeddings, fake LLM, fixture GitHub)

Dataset: 22 documents, 30 labeled queries, 4 out-of-scope queries, 10 agent tasks.

## Retrieval

| Config | Recall@1 | Recall@3 | Recall@5 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| vector | 0.8278 | 0.8278 | 0.8278 | 0.8667 | 3.426 | 4.464 |
| lexical_bm25 | 0.7944 | 0.8222 | 0.8222 | 0.8333 | 1.756 | 2.112 |
| hybrid | 0.8278 | 0.8556 | 0.8556 | 0.8667 | 4.137 | 5.161 |
| hybrid_rerank | 0.8278 | 0.8556 | 0.8556 | 0.8667 | 4.21 | 5.12 |

Citation accuracy (hybrid+rerank answers): 1.0 over 42 citations (citation precision 0.6667).
Out-of-scope refusal rate: 1.0.

## Agent tasks

- Tasks: 10
- Task success rate: 1.0
- Tool sequence exact-match rate: 1.0
- Tool precision / recall: 1.0 / 1.0
- Latency p50 / p95 ms: 5.875 / 6.836

Per-Skill (declared eval sets):

| Skill | Tasks | Success | Tool sequence |
|---|---|---|---|
| code_analysis | 10 | 1.0 | 1.0 |

## Orchestration engines (native vs LangGraph)

| Engine | Success | Tool sequence | Avg context tokens | Mean ms | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| native | 1.0 | 1.0 | 154.5 | 5.905 | 5.765 | 6.816 |
| langgraph | 1.0 | 1.0 | 154.5 | 8.619 | 8.455 | 10.225 |

LangGraph version: 1.3.6. Same dataset, same fake provider, 3 runs per engine; graph compile time excluded from per-task latency. Both engines share all governance steps, so metric equality is expected and any latency delta is framework overhead.

## Context budget ablation

| Tier | Window | Knowledge budget | Context recall | Avg knowledge tokens | Avg snippets | Truncated | Agent success | Avg agent context tokens |
|---|---|---|---|---|---|---|---|---|
| small | 768 | 281 | 0.8556 | 102.5 | 1.43 | 1 | 0.6 | 135.0 |
| medium | 2048 | 844 | 0.8556 | 108.1 | 1.5 | 0 | 1.0 | 154.5 |
| large | 8192 | 3379 | 0.8556 | 108.1 | 1.5 | 0 | 1.0 | 154.5 |

## Interpretation

These numbers are from actually running the bundled dataset through
the real retrieval and agent pipelines with deterministic offline
providers. They validate pipeline correctness, ACL/citation/refusal
behavior and relative retrieval configuration quality. They do not
measure production LLM or embedding model quality; rerun with real
providers before quoting model-level numbers.
