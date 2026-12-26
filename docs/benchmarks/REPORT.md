# AgentHub Offline Benchmark Report

Generated: 2026-12-26T13:10:53.942859+00:00
Environment: Python 3.12.3, Linux-7.0.0-58-generic-x86_64-with-glibc2.39
Providers: offline deterministic (hash embeddings, fake LLM, fixture GitHub)

Dataset: 22 documents, 30 labeled queries, 4 out-of-scope queries, 10 agent tasks.

## Retrieval

| Config | Recall@1 | Recall@3 | Recall@5 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| vector | 0.8278 | 0.8278 | 0.8278 | 0.8667 | 2.584 | 3.614 |
| lexical_bm25 | 0.7944 | 0.8222 | 0.8222 | 0.8333 | 1.576 | 1.883 |
| hybrid | 0.8278 | 0.8556 | 0.8556 | 0.8667 | 4.057 | 5.178 |
| hybrid_rerank | 0.8278 | 0.8556 | 0.8556 | 0.8667 | 4.24 | 5.162 |

Citation accuracy (hybrid+rerank answers): 1.0 over 42 citations (citation precision 0.6667).
Out-of-scope refusal rate: 1.0.

## Agent tasks

- Tasks: 10
- Task success rate: 1.0
- Tool sequence exact-match rate: 1.0
- Tool precision / recall: 1.0 / 1.0
- Latency p50 / p95 ms: 5.881 / 7.113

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
