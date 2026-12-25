# AgentHub

**An Extensible Agent Platform for Work**

AgentHub connects external systems through **Connectors**, packages professional capabilities as **Skills**, and executes long-running work through a reliable **Agent Runtime**.

## Current milestone: Memory Service

This repository is in early development. The first vertical slice provides:
- FastAPI endpoints for adding, searching, listing, updating, and deleting memories.
- A Mem0 OSS adapter behind a provider protocol.
- JWT-authenticated tenant/user identity; callers cannot choose their own memory scope.
- PostgreSQL + pgvector configuration for Mem0.
- Docker Compose, health endpoints, and unit tests for identity scoping.

### Architecture

```text
Client -- Bearer JWT (sub + tenant_id) --> FastAPI
  --> MemoryService (derives tenant/user namespace)
  --> MemoryProvider protocol
  --> Mem0 OSS
  --> PostgreSQL + pgvector
```

Mem0 is the memory engine, not the authorization boundary. AgentHub derives the Mem0 user scope from verified JWT claims. Update/delete additionally verify that the memory ID appears in the caller's scoped memory list.

## Run locally

Requirements: Python 3.12+, Docker Compose, and an OpenAI API key for the default Mem0 LLM/embedder.

```bash
cp .env.example .env
# Set OPENAI_API_KEY and replace JWT_SECRET / POSTGRES_PASSWORD.
docker compose up --build
```

API docs: http://localhost:8000/docs

Create a development JWT (do not use this approach in production):

```python
import time, jwt
print(jwt.encode(
    {"sub": "alice", "tenant_id": "demo", "exp": int(time.time()) + 3600},
    "replace-with-a-long-random-secret",
    algorithm="HS256",
))
```

Example request:

```bash
curl -X POST http://localhost:8000/api/v1/memories \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"I prefer Python for backend services."}]}'
```

Endpoints:
- `POST /api/v1/memories`
- `POST /api/v1/memories/search`
- `GET /api/v1/memories`
- `PATCH /api/v1/memories/{memory_id}`
- `DELETE /api/v1/memories/{memory_id}`
- `GET /health/live`, `GET /health/ready`

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Security and known limitations

- Configure a strong secret and integrate a real identity provider before deployment.
- Do not expose development JWT signing examples or default credentials in production.
- Memory scope is tenant + user. Authorization must remain server-side; never trust a tenant/user ID from request JSON.
- Mem0 provider behavior and the selected pgvector configuration must be integration-tested against the exact pinned Mem0 release before production use.
- The current readiness endpoint checks process readiness only; database/provider readiness checks are a follow-up.
- This is an early personal project, not a production-ready service.

## Roadmap

1. Harden Memory Service: integration tests, source/provenance, deletion semantics, conflict policy, token-budgeted retrieval.
2. Agent Runtime: task state machine, durable checkpoints, lease/fencing, approval and cancellation.
3. Connectors and Skills: GitHub Connector + Code Analysis Skill.
4. Incident Investigation Skill with metrics/log evidence.
5. Sandbox, observability, and failure-injection demos.
