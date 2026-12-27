import json as _json
import logging
from contextlib import asynccontextmanager
from uuid import UUID

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.auth import Principal, get_principal
from app.channels.repository import ApprovalNotFound, ConversationNotFound
from app.channels.schemas import (
    AdminBindRequest,
    ApprovalCreateRequest,
    ApprovalDecisionRequest,
    BindingCodeRequest,
    ConversationCreateRequest,
    FeishuBindRequest,
    MessageCreateRequest,
    UserCreateRequest,
    UserUpdateRequest,
)
from app.channels.service import (
    ApprovalRejected,
    ConversationService,
    PermissionDenied,
)
from app.identity import BindingConflict, IdentityError, IdentityService, UserNotFound
from app.config import get_settings
from app.agent.skill_registry import SkillError
from app.dependencies import (
    get_conversation_service,
    get_identity_service,
    get_knowledge_service,
    get_observability_service,
    get_memory_service,
    get_skill_registry,
    get_task_service,
)
from app.memory.lock import FactLockUnavailable
from app.observability import init_observability, shutdown_observability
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
    init_observability(settings)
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
            get_conversation_service.cache_clear()
            get_identity_service.cache_clear()
            get_observability_service.cache_clear()
            shutdown_observability()
            logger.info("stopping AgentHub Memory Service")


settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)


def get_current_principal(
    principal: Principal = Depends(get_principal),
    identity: IdentityService = Depends(get_identity_service),
) -> Principal:
    """JWT subject resolved against the users table (role from record).

    Channel/user/binding APIs require a known, active user: Web Chat
    must name its user, there is no anonymous conversation. Unknown
    subjects are refused unless AUTH_AUTO_PROVISION_USERS is on (dev).
    """
    try:
        return identity.resolve_principal(principal)
    except IdentityError as exc:
        raise HTTPException(status_code=403, detail=exc.reason) from None


def require_admin(principal: Principal) -> None:
    if principal.role != "admin":
        raise HTTPException(status_code=403, detail="admin_required")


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



# -- channel layer: conversations / Web Chat / approvals -------------------


@app.post(f"{settings.api_prefix}/conversations", tags=["channels"])
def create_conversation(
    body: ConversationCreateRequest,
    principal: Principal = Depends(get_current_principal),
    service: ConversationService = Depends(get_conversation_service),
):
    try:
        return service.create_conversation(principal, body.channel, body.title)
    except PermissionDenied:
        raise HTTPException(status_code=403, detail="viewer_read_only") from None


@app.get(f"{settings.api_prefix}/conversations", tags=["channels"])
def list_conversations(
    principal: Principal = Depends(get_current_principal),
    service: ConversationService = Depends(get_conversation_service),
):
    return {"conversations": service.list_conversations(principal)}


@app.get(f"{settings.api_prefix}/conversations/{{conversation_id}}/messages", tags=["channels"])
def list_messages(
    conversation_id: UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(get_current_principal),
    service: ConversationService = Depends(get_conversation_service),
):
    try:
        return {"messages": service.history(principal, conversation_id, limit, offset)}
    except ConversationNotFound:
        raise HTTPException(status_code=404, detail="Conversation not found") from None


@app.post(
    f"{settings.api_prefix}/conversations/{{conversation_id}}/messages",
    status_code=status.HTTP_202_ACCEPTED,
    tags=["channels"],
)
def post_message(
    conversation_id: UUID,
    body: MessageCreateRequest,
    principal: Principal = Depends(get_current_principal),
    service: ConversationService = Depends(get_conversation_service),
):
    try:
        return service.post_message(
            principal, conversation_id, body.content, body.channel_message_id
        )
    except ConversationNotFound:
        raise HTTPException(status_code=404, detail="Conversation not found") from None
    except PermissionDenied:
        raise HTTPException(status_code=403, detail="viewer_read_only") from None


@app.get(f"{settings.api_prefix}/conversations/{{conversation_id}}/events", tags=["channels"])
def conversation_events(
    conversation_id: UUID,
    request: Request,
    task_id: UUID | None = Query(default=None),
    since: str | None = Query(default=None),
    principal: Principal = Depends(get_current_principal),
    service: ConversationService = Depends(get_conversation_service),
):
    """SSE stream: token / tool_start / tool_end / approval_required /
    done / error. Resume with Last-Event-ID header or ?since=<event id>."""
    last_event_id = since or request.headers.get("last-event-id")

    def stream():
        try:
            for event in service.events(
                principal, conversation_id, task_id=task_id, since=last_event_id
            ):
                yield (
                    f"id: {event['id']}\n"
                    f"event: {event['event']}\n"
                    f"data: {_json.dumps(event['data'], ensure_ascii=False, default=str)}\n\n"
                )
        except ConversationNotFound:
            yield "event: error\ndata: {\"detail\": \"Conversation not found\"}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post(f"{settings.api_prefix}/approvals", tags=["channels"])
def create_approval(
    body: ApprovalCreateRequest,
    principal: Principal = Depends(get_current_principal),
    service: ConversationService = Depends(get_conversation_service),
):
    try:
        return service.create_approval(
            principal,
            UUID(body.conversation_id) if body.conversation_id else None,
            body.proposal,
        )
    except ConversationNotFound:
        raise HTTPException(status_code=404, detail="Conversation not found") from None


@app.post(f"{settings.api_prefix}/approvals/{{approval_id}}/decision", tags=["channels"])
def decide_approval(
    approval_id: UUID,
    body: ApprovalDecisionRequest,
    principal: Principal = Depends(get_current_principal),
    service: ConversationService = Depends(get_conversation_service),
):
    try:
        return service.decide_approval(
            principal, approval_id, body.token, body.decision,
            actor_external_id=body.actor_external_id,
        )
    except ApprovalNotFound:
        raise HTTPException(status_code=404, detail="Approval not found") from None
    except ApprovalRejected as exc:
        raise HTTPException(status_code=409, detail=exc.reason) from None



# -- identity: users / channel bindings ------------------------------------


@app.get(f"{settings.api_prefix}/users/me", tags=["identity"])
def get_me(
    principal: Principal = Depends(get_current_principal),
    identity: IdentityService = Depends(get_identity_service),
):
    return identity.get_user(principal.tenant_id, principal.user_id)


@app.post(f"{settings.api_prefix}/users", tags=["identity"])
def create_user(
    body: UserCreateRequest,
    principal: Principal = Depends(get_principal),
    identity: IdentityService = Depends(get_identity_service),
):
    """Admin creates users. Bootstrap: when the tenant has no users yet,
    the first authenticated caller may create their own admin record."""
    if identity.has_any_user(principal.tenant_id):
        resolved = get_current_principal(principal, identity)
        require_admin(resolved)
    elif body.user_id != principal.user_id:
        raise HTTPException(status_code=403, detail="bootstrap_self_only")
    try:
        return identity.create_user(
            principal.tenant_id, body.user_id, body.display_name, body.role
        )
    except IdentityError as exc:
        raise HTTPException(status_code=422, detail=exc.reason) from None


@app.get(f"{settings.api_prefix}/users", tags=["identity"])
def list_users(
    principal: Principal = Depends(get_current_principal),
    identity: IdentityService = Depends(get_identity_service),
):
    require_admin(principal)
    return {"users": identity.list_users(principal.tenant_id)}


@app.patch(f"{settings.api_prefix}/users/{{user_id}}", tags=["identity"])
def update_user(
    user_id: str,
    body: UserUpdateRequest,
    principal: Principal = Depends(get_current_principal),
    identity: IdentityService = Depends(get_identity_service),
):
    require_admin(principal)
    try:
        return identity.update_user(
            principal.tenant_id, user_id,
            body.model_dump(exclude_none=True),
        )
    except UserNotFound:
        raise HTTPException(status_code=404, detail="User not found") from None
    except IdentityError as exc:
        raise HTTPException(status_code=422, detail=exc.reason) from None


@app.post(f"{settings.api_prefix}/bindings/code", tags=["identity"])
def issue_binding_code(
    body: BindingCodeRequest,
    principal: Principal = Depends(get_current_principal),
    identity: IdentityService = Depends(get_identity_service),
):
    """One-time code the user sends to the Feishu bot to bind open_id."""
    try:
        return identity.issue_binding_code(principal, body.channel)
    except IdentityError as exc:
        raise HTTPException(status_code=403, detail=exc.reason) from None


@app.post(f"{settings.api_prefix}/bindings/feishu", tags=["identity"])
def bind_feishu(
    body: FeishuBindRequest,
    identity: IdentityService = Depends(get_identity_service),
):
    """Redeem a binding code for a Feishu open_id.

    The code itself is the credential (one-time, short TTL, hashed at
    rest); the Feishu adapter calls the same service method in-process.
    """
    try:
        principal = identity.bind_with_code("feishu", body.external_id, body.code)
    except BindingConflict:
        raise HTTPException(status_code=409, detail="binding_conflict") from None
    except IdentityError as exc:
        raise HTTPException(status_code=403, detail=exc.reason) from None
    return {
        "channel": "feishu", "external_id": body.external_id,
        "tenant_id": principal.tenant_id, "user_id": principal.user_id,
    }


@app.get(f"{settings.api_prefix}/bindings", tags=["identity"])
def list_bindings(
    principal: Principal = Depends(get_current_principal),
    identity: IdentityService = Depends(get_identity_service),
):
    return {"bindings": identity.list_bindings(principal)}


@app.delete(f"{settings.api_prefix}/bindings/{{channel}}/{{external_id}}",
            tags=["identity"])
def delete_binding(
    channel: str,
    external_id: str,
    principal: Principal = Depends(get_current_principal),
    identity: IdentityService = Depends(get_identity_service),
):
    if not identity.unbind(principal, channel, external_id):
        raise HTTPException(status_code=404, detail="Binding not found")
    return {"unbound": True, "channel": channel, "external_id": external_id}


@app.post(f"{settings.api_prefix}/bindings/admin", tags=["identity"])
def admin_bind(
    body: AdminBindRequest,
    principal: Principal = Depends(get_current_principal),
    identity: IdentityService = Depends(get_identity_service),
):
    """Admin pre-binds an employee open_id without a code round-trip."""
    require_admin(principal)
    try:
        return identity.admin_bind(
            principal.tenant_id, body.user_id, body.channel, body.external_id
        )
    except UserNotFound:
        raise HTTPException(status_code=404, detail="User not found") from None
    except BindingConflict:
        raise HTTPException(status_code=409, detail="binding_conflict") from None


# -- observability: aggregate metrics + audit reads -------------------------


def _require_not_viewer(principal: Principal) -> None:
    if principal.role == "viewer":
        raise HTTPException(status_code=403, detail="viewer_read_only")


@app.get(f"{settings.api_prefix}/observability/summary", tags=["observability"])
def observability_summary(
    principal: Principal = Depends(get_current_principal),
    service=Depends(get_observability_service),
):
    _require_not_viewer(principal)
    return service.summary(principal)


@app.get(
    f"{settings.api_prefix}/tasks/{{task_id}}/checkpoints",
    tags=["observability"],
)
def task_checkpoints(
    task_id: UUID,
    limit: int = Query(default=200, ge=1, le=1000),
    principal: Principal = Depends(get_current_principal),
    service=Depends(get_observability_service),
):
    _require_not_viewer(principal)
    try:
        return {"checkpoints": service.checkpoints(principal, task_id, limit)}
    except TaskNotFound:
        raise HTTPException(status_code=404, detail="Task not found") from None


@app.get(
    f"{settings.api_prefix}/tasks/{{task_id}}/tool-executions",
    tags=["observability"],
)
def task_tool_executions(
    task_id: UUID,
    limit: int = Query(default=200, ge=1, le=1000),
    principal: Principal = Depends(get_current_principal),
    service=Depends(get_observability_service),
):
    _require_not_viewer(principal)
    try:
        return {
            "tool_executions": service.tool_executions(
                principal, task_id, limit
            )
        }
    except TaskNotFound:
        raise HTTPException(status_code=404, detail="Task not found") from None


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.exception("unhandled error path=%s", request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
