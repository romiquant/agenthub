from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Message(StrictRequest):
    role: str = Field(min_length=1, max_length=32)
    content: str = Field(min_length=1, max_length=20000)


class MemorySource(StrictRequest):
    type: Literal["conversation", "task", "connector", "manual"]
    id: str = Field(min_length=1, max_length=256)
    message_id: str | None = Field(default=None, min_length=1, max_length=256)
    skill_id: str | None = Field(default=None, min_length=1, max_length=128)


class MemoryAddRequest(StrictRequest):
    messages: list[Message] = Field(min_length=1, max_length=100)
    source: MemorySource | None = None
    write_intent: Literal[
        "explicit_user_request", "runtime_recommendation", "task_local"
    ] = "runtime_recommendation"
    user_confirmed: bool = False
    memory_type: Literal["semantic", "episodic", "procedural"] = "semantic"


class MemorySearchRequest(StrictRequest):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=5, ge=1, le=50)


class MemoryUpdateRequest(StrictRequest):
    text: str = Field(min_length=1, max_length=20000)



class MemoryFactUpsertRequest(StrictRequest):
    text: str = Field(min_length=1, max_length=20000)
    source: MemorySource
    write_intent: Literal[
        "explicit_user_request", "runtime_recommendation", "task_local"
    ] = "runtime_recommendation"
    user_confirmed: bool = False
    memory_type: Literal["semantic", "episodic", "procedural"] = "semantic"


class KnowledgeDocumentRequest(StrictRequest):
    document_id: str = Field(min_length=1, max_length=256)
    title: str = Field(min_length=1, max_length=512)
    text: str = Field(min_length=1, max_length=200000)
    visibility: Literal["private", "tenant", "shared"] = "private"
    shared_with: list[str] = Field(default_factory=list, max_length=100)
    groups: list[str] = Field(default_factory=list, max_length=100)


class KnowledgeSearchRequest(StrictRequest):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=5, ge=1, le=50)
    groups: list[str] = Field(default_factory=list, max_length=100)
    mode: Literal["hybrid", "vector", "lexical"] = "hybrid"
    rerank: bool = True
