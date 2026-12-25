from pydantic import BaseModel, Field


class Message(BaseModel):
    role: str = Field(min_length=1, max_length=32)
    content: str = Field(min_length=1, max_length=20000)


class MemoryAddRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=100)


class MemorySearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=5, ge=1, le=50)


class MemoryUpdateRequest(BaseModel):
    data: str = Field(min_length=1, max_length=20000)
