import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from app.auth import Principal, get_principal
from app.config import get_settings
from app.dependencies import get_memory_service
from app.memory.service import MemoryNotFound, MemoryService
from app.schemas import MemoryAddRequest, MemorySearchRequest, MemoryUpdateRequest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("agenthub.memory")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("starting AgentHub Memory Service")
    yield
    logger.info("stopping AgentHub Memory Service")


app = FastAPI(title="AgentHub Memory Service", version="0.1.0", lifespan=lifespan)
settings = get_settings()


@app.middleware("http")
async def request_logging(request: Request, call_next):
    response = await call_next(request)
    logger.info("request method=%s path=%s status=%s", request.method, request.url.path, response.status_code)
    return response


@app.get("/health/live", tags=["health"])
def liveness():
    return {"status": "ok"}


@app.get("/health/ready", tags=["health"])
def readiness():
    # Dependency initialization is lazy; this endpoint intentionally reports process readiness only.
    return {"status": "ready"}


@app.post(f"{settings.api_prefix}/memories")
def add_memories(
    body: MemoryAddRequest,
    principal: Principal = Depends(get_principal),
    service: MemoryService = Depends(get_memory_service),
):
    messages = [message.model_dump() for message in body.messages]
    try:
        return service.add(principal, messages)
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
    principal: Principal = Depends(get_principal),
    service: MemoryService = Depends(get_memory_service),
):
    try:
        return service.get_all(principal)
    except Exception:
        logger.exception("memory list failed")
        raise HTTPException(status_code=502, detail="Memory provider failed") from None


@app.patch(f"{settings.api_prefix}/memories/{{memory_id}}")
def update_memory(
    memory_id: str,
    body: MemoryUpdateRequest,
    principal: Principal = Depends(get_principal),
    service: MemoryService = Depends(get_memory_service),
):
    try:
        return service.update(principal, memory_id, body.data)
    except MemoryNotFound:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found") from None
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
    except Exception:
        logger.exception("memory delete failed")
        raise HTTPException(status_code=502, detail="Memory provider failed") from None


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.exception("unhandled error path=%s", request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
