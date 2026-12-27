import logging
from contextlib import asynccontextmanager
from uuid import UUID

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, status
from fastapi.responses import JSONResponse

from app.auth import Principal, get_principal
from app.config import get_settings
from app.agent.skill_registry import SkillError
from app.dependencies import (
    get_knowledge_service,
    get_memory_service,
    get_skill_registry,
    get_task_service,
)
from app.memory.lock import FactLockUnavailable
from app.memory.service import MemoryConflict, MemoryNotFound, MemoryService
from app.memory.policy import MemoryConfirmationRequired, MemoryWriteRejected
from app.runtime.repository import TaskNotFound
from app.runtime.schemas import TaskCreateRequest
from app.runtime.service import TaskService
from app.schemas import (
    KnowledgeDocumentRequest,
    KnowledgeSearchRequest,
    MemoryAddRequest,
    MemoryFactUpsertRequest,
    MemorySearchRequest,
    MemoryUpdateRequest,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("agenthub.memory")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("starting AgentHub Memory Service")
    try:
        yield
    finally:
        try:
            if get_memory_service.cache_info().currsize:
                get_memory_service().close()
        except Exception:
            logger.exception("failed to close Mem0 resources")
        finally:
            get_memory_service.cache_clear()
            get_task_service.cache_clear()
            get_knowledge_service.cache_clear()
            get_skill_registry.cache_clear()
            logger.info("stopping AgentHub Memory Service")


settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    response = await call_next(request)
    logger.info(
        "request method=%s path=%s status=%s",
        request.method,
        request.url.path,
        response.status_code,
    )
    return response


@app.get("/health/live", tags=["health"])
def liveness():
    return {"status": "ok"}

@app.post(f"{settings.api_prefix}/tasks", status_code=status.HTTP_202_ACCEPTED, tags=["tasks"])
def submit_task(
    body: TaskCreateRequest,
    principal: Principal = Depends(get_principal),
    service: TaskService = Depends(get_task_service),
):
    try:
        return service.submit(principal, body.task_type, body.input, max_attempts=body.max_attempts)
    except psycopg.Error:
        logger.exception("task submission failed")
        raise HTTPException(status_code=503, detail="Task persistence is unavailable") from None


@app.get(f"{settings.api_prefix}/tasks/{{task_id}}", tags=["tasks"])
def get_task(
    task_id: UUID,
    principal: Principal = Depends(get_principal),
    service: TaskService = Depends(get_task_service),
):
    try:
        return service.get(principal, task_id)
    except TaskNotFound:
        raise HTTPException(status_code=404, detail="Task not found") from None
    except psycopg.Error:
        logger.exception("task read failed")
        raise HTTPException(status_code=503, detail="Task persistence is unavailable") from None


@app.post(f"{settings.api_prefix}/tasks/{{task_id}}/cancel", tags=["tasks"])
def cancel_task(
    task_id: UUID,
    principal: Principal = Depends(get_principal),
    service: TaskService = Depends(get_task_service),
):
    try:
        return service.cancel(principal, task_id)
    except TaskNotFound:
        raise HTTPException(status_code=404, detail="Task not found") from None
    except psycopg.Error:
        logger.exception("task cancellation failed")
        raise HTTPException(status_code=503, detail="Task persistence is unavailable") from None



@app.get("/health/ready", tags=["health"])
def readiness():
    try:
        # Force construction of the configured Mem0 adapter and verify PostgreSQL connectivity.
        get_memory_service()
        with psycopg.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            dbname=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password,
            connect_timeout=2,
        ) as connection:
            vector_extension = connection.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
            ).fetchone()
            if not vector_extension or not vector_extension[0]:
                raise RuntimeError("PostgreSQL pgvector extension is not installed")
        return {"status": "ready"}
    except Exception:
        logger.exception("readiness check failed")
        raise HTTPException(status_code=503, detail="Memory dependencies are not ready") from None


@app.post(f"{settings.api_prefix}/memories")
def add_memories(
    body: MemoryAddRequest,
    principal: Principal = Depends(get_principal),
    service: MemoryService = Depends(get_memory_service),
):
    messages = [message.model_dump() for message in body.messages]
    try:
        source = body.source.model_dump(exclude_none=True) if body.source else None
        return service.add(
            principal,
            messages,
            source=source,
            write_intent=body.write_intent,
            user_confirmed=body.user_confirmed,
            memory_type=body.memory_type,
        )
    except MemoryConfirmationRequired as exc:
        return JSONResponse(status_code=202, content=exc.response())
    except MemoryWriteRejected as exc:
        raise HTTPException(status_code=422, detail=exc.reason) from None
    except Exception:
        logger.exception("memory add failed")
        raise HTTPException(status_code=502, detail="Memory provider failed") from None


@app.post(f"{settings.api_prefix}/memories/search")
def search_memories(
    body: MemorySearchRequest,
    principal: Principal = Depends(get_principal),
    service: MemoryService = Depends(get_memory_service),
):
    try:
        return service.search(principal, body.query, body.limit)
    except Exception:
        logger.exception("memory search failed")
        raise HTTPException(status_code=502, detail="Memory provider failed") from None


@app.get(f"{settings.api_prefix}/memories")
def list_memories(
    limit: int = Query(default=20, ge=1, le=100),
    principal: Principal = Depends(get_principal),
    service: MemoryService = Depends(get_memory_service),
):
    try:
        return service.get_all(principal, limit)
    except Exception:
        logger.exception("memory list failed")
        raise HTTPException(status_code=502, detail="Memory provider failed") from None


@app.put(f"{settings.api_prefix}/memories/facts/{{fact_key}}")
def upsert_memory_fact(
    body: MemoryFactUpsertRequest,
    fact_key: str = Path(
        min_length=1,
        max_length=128,
        pattern=r"^[a-z0-9][a-z0-9._:-]*$",
    ),
    principal: Principal = Depends(get_principal),
    service: MemoryService = Depends(get_memory_service),
):
    try:
        source = body.source.model_dump(exclude_none=True)
        return service.upsert_fact(
            principal,
            fact_key,
            body.text,
            source,
            write_intent=body.write_intent,
            user_confirmed=body.user_confirmed,
            memory_type=body.memory_type,
        )
    except MemoryConfirmationRequired as exc:
        return JSONResponse(status_code=202, content=exc.response())
    except MemoryWriteRejected as exc:
        raise HTTPException(status_code=422, detail=exc.reason) from None
    except MemoryConflict:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Multiple memories already use this fact key",
        ) from None
    except FactLockUnavailable:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Fact lock service is temporarily unavailable",
        ) from None
    except Exception:
        logger.exception("memory fact upsert failed")
        raise HTTPException(status_code=502, detail="Memory provider failed") from None


@app.get(f"{settings.api_prefix}/memories/{{memory_id}}")
def get_memory(
    memory_id: str,
    principal: Principal = Depends(get_principal),
    service: MemoryService = Depends(get_memory_service),
):
    try:
        return service.get(principal, memory_id)
    except MemoryNotFound:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found") from None
    except Exception:
        logger.exception("memory get failed")
        raise HTTPException(status_code=502, detail="Memory provider failed") from None


@app.patch(f"{settings.api_prefix}/memories/{{memory_id}}")
def update_memory(
    memory_id: str,
    body: MemoryUpdateRequest,
    principal: Principal = Depends(get_principal),
    service: MemoryService = Depends(get_memory_service),
):
    try:
        return service.update(principal, memory_id, body.text)
    except MemoryNotFound:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found") from None
    except MemoryWriteRejected as exc:
        raise HTTPException(status_code=422, detail=exc.reason) from None
    except FactLockUnavailable:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Fact lock service is temporarily unavailable",
        ) from None
    except Exception:
        logger.exception("memory update failed")
        raise HTTPException(status_code=502, detail="Memory provider failed") from None


@app.delete(f"{settings.api_prefix}/memories/{{memory_id}}")
def delete_memory(
    memory_id: str,
    principal: Principal = Depends(get_principal),
    service: MemoryService = Depends(get_memory_service),
):
    try:
        return service.delete(principal, memory_id)
    except MemoryNotFound:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found") from None
    except FactLockUnavailable:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Fact lock service is temporarily unavailable",
        ) from None
    except Exception:
        logger.exception("memory delete failed")
        raise HTTPException(status_code=502, detail="Memory provider failed") from None


@app.post(f"{settings.api_prefix}/knowledge/documents", tags=["knowledge"])
def ingest_document(
    body: KnowledgeDocumentRequest,
    principal: Principal = Depends(get_principal),
    service=Depends(get_knowledge_service),
):
    from app.rag.service import CredentialContentRejected, KnowledgeError

    try:
        return service.ingest(
            principal,
            document_id=body.document_id,
            title=body.title,
            text=body.text,
            visibility=body.visibility,
            shared_with=body.shared_with,
            groups=body.groups,
        )
    except CredentialContentRejected:
        raise HTTPException(
            status_code=422, detail="Document contains credential-like content"
        ) from None
    except KnowledgeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except Exception:
        logger.exception("knowledge ingest failed")
        raise HTTPException(status_code=503, detail="Knowledge service unavailable") from None


@app.delete(f"{settings.api_prefix}/knowledge/documents/{{document_id}}", tags=["knowledge"])
def delete_document(
    document_id: str,
    principal: Principal = Depends(get_principal),
    service=Depends(get_knowledge_service),
):
    from app.rag.service import DocumentNotFound

    try:
        return service.delete_document(principal, document_id)
    except DocumentNotFound:
        raise HTTPException(status_code=404, detail="Document not found") from None
    except Exception:
        logger.exception("knowledge delete failed")
        raise HTTPException(status_code=503, detail="Knowledge service unavailable") from None


@app.post(f"{settings.api_prefix}/knowledge/search", tags=["knowledge"])
def search_knowledge(
    body: KnowledgeSearchRequest,
    principal: Principal = Depends(get_principal),
    service=Depends(get_knowledge_service),
):
    try:
        return service.search(
            principal,
            body.query,
            limit=body.limit,
            groups=body.groups,
            mode=body.mode,
            rerank=body.rerank,
        )
    except Exception:
        logger.exception("knowledge search failed")
        raise HTTPException(status_code=503, detail="Knowledge service unavailable") from None


@app.post(f"{settings.api_prefix}/knowledge/answer", tags=["knowledge"])
def answer_knowledge(
    body: KnowledgeSearchRequest,
    principal: Principal = Depends(get_principal),
    service=Depends(get_knowledge_service),
):
    try:
        return service.answer(
            principal,
            body.query,
            limit=body.limit,
            groups=body.groups,
            mode=body.mode,
            rerank=body.rerank,
        )
    except Exception:
        logger.exception("knowledge answer failed")
        raise HTTPException(status_code=503, detail="Knowledge service unavailable") from None


@app.get(f"{settings.api_prefix}/skills", tags=["skills"])
def list_skills(
    principal: Principal = Depends(get_principal),
    registry=Depends(get_skill_registry),
):
    """Declared Skills (all versions). System prompts are never listed."""
    return {
        "skills": [
            skill.definition.public_dict() for skill in registry.list_skills()
        ]
    }


@app.get(f"{settings.api_prefix}/skills/{{name}}", tags=["skills"])
def get_skill(
    name: str,
    version: str | None = Query(default=None),
    principal: Principal = Depends(get_principal),
    registry=Depends(get_skill_registry),
):
    """One Skill declaration; the system prompt is admin-only."""
    try:
        skill = registry.resolve(name, version)
    except SkillError:
        raise HTTPException(status_code=404, detail="Skill not found") from None
    return skill.definition.public_dict(include_prompt=principal.role == "admin")


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.exception("unhandled error path=%s", request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
