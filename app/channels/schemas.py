from typing import Any, Literal

from pydantic import BaseModel, Field


class ConversationCreateRequest(BaseModel):
    channel: Literal["web", "feishu"] = "web"
    title: str = Field(default="", max_length=256)


class MessageCreateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=20000)
    channel_message_id: str | None = Field(default=None, max_length=256)


class ApprovalCreateRequest(BaseModel):
    conversation_id: str | None = None
    proposal: dict[str, Any] = Field(default_factory=dict)


class ApprovalDecisionRequest(BaseModel):
    token: str = Field(min_length=1, max_length=512)
    decision: Literal["approved", "rejected"]
    actor_external_id: str | None = Field(default=None, max_length=256)


class UserCreateRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=256)
    display_name: str = Field(default="", max_length=256)
    role: Literal["admin", "member", "viewer"] = "member"


class UserUpdateRequest(BaseModel):
    display_name: str | None = Field(default=None, max_length=256)
    role: Literal["admin", "member", "viewer"] | None = None
    status: Literal["active", "disabled"] | None = None


class BindingCodeRequest(BaseModel):
    channel: Literal["feishu"] = "feishu"


class FeishuBindRequest(BaseModel):
    external_id: str = Field(min_length=1, max_length=256)
    code: str = Field(min_length=1, max_length=64)


class AdminBindRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=256)
    channel: Literal["feishu"] = "feishu"
    external_id: str = Field(min_length=1, max_length=256)
