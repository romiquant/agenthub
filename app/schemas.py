from pydantic import BaseModel, ConfigDict, Field


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Message(StrictRequest):
    role: str = Field(min_length=1, max_length=32)
    content: str = Field(min_length=1, max_length=20000)


class MemoryAddRequest(StrictRequest):
    messages: list[Message] = Field(min_length=1, max_length=100)


class MemorySearchRequest(StrictRequest):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=5, ge=1, le=50)


class MemoryUpdateRequest(StrictRequest):
    text: str = Field(min_length=1, max_length=20000)
