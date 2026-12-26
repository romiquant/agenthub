# AgentHub Offline Benchmark Report

Generated: 2026-12-26T11:10:15.055277+00:00
Environment: Python 3.12.3, Linux-7.0.0-58-generic-x86_64-with-glibc2.39
Providers: offline deterministic (hash embeddings, fake LLM, fixture GitHub)

Dataset: 22 documents, 30 labeled queries, 4 out-of-scope queries, 10 agent tasks.

## Retrieval

| Config | Recall@1 | Recall@3 | Recall@5 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| vector | 0.8278 | 0.8278 | 0.8278 | 0.8667 | 2.619 | 3.934 |
| lexical_bm25 | 0.7944 | 0.8222 | 0.8222 | 0.8333 | 1.799 | 2.282 |
| hybrid | 0.8278 | 0.8556 | 0.8556 | 0.8667 | 4.096 | 5.146 |
| hybrid_rerank | 0.8278 | 0.8556 | 0.8556 | 0.8667 | 4.291 | 5.485 |

Citation accuracy (hybrid+rerank answers): 1.0 over 42 citations (citation precision 0.6667).
Out-of-scope refusal rate: 1.0.

## Agent tasks

- Tasks: 10
- Task success rate: 1.0
- Tool sequence exact-match rate: 1.0
- Tool precision / recall: 1.0 / 1.0
- Latency p50 / p95 ms: 5.539 / 7.305

## Interpretation

These numbers are from actually running the bundled dataset through
the real retrieval and agent pipelines with deterministic offline
providers. They validate pipeline correctness, ACL/citation/refusal
behavior and relative retrieval configuration quality. They do not
measure production LLM or embedding model quality; rerun with real
providers before quoting model-level numbers.
