"""Feishu channel adapter: one bot, identity by sender open_id.

The adapter renders and delivers only; agent logic stays behind the
Conversation Service. Core parsing/card logic is SDK-free and testable
with a fake client; ``lark-oapi`` (optional ``feishu`` extra) is imported
lazily by the worker entrypoint (``app.channels.feishu_worker``).

Identity model: a single Feishu bot serves everyone. The sender's
open_id resolves through ``channel_identities`` to an AgentHub user;
unbound senders are refused with binding instructions and no task is
created. Binding happens by sending a one-time code (issued on Web)
to the bot in DM.
"""

import json
import logging
import threading
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

from app.channels.service import (
    ApprovalRejected,
    ConversationService,
    PermissionDenied,
)
from app.identity import BindingConflict, IdentityError, IdentityService

logger = logging.getLogger("agenthub.channels.feishu")

BINDING_PROMPT = (
    "你还没有绑定 AgentHub 账号。请在 Web 端登录后生成绑定码，"
    "然后把绑定码私聊发给我（例如：绑定 AH-XXXXXXXX），完成绑定后即可对话。"
)


@dataclass
class InboundMessage:
    message_id: str
    chat_id: str
    chat_type: str  # "p2p" | "group"
    sender_open_id: str
    text: str


class FeishuClient(Protocol):
    """Delivery surface; the lark-oapi client and test fakes implement it."""

    def send_text(self, chat_id: str, text: str) -> None: ...

    def send_card(self, chat_id: str, card: dict[str, Any]) -> None: ...


def _extract_text(message_type: str, content: str) -> str | None:
    try:
        payload = json.loads(content) if content else {}
    except ValueError:
        return None
    if message_type == "text":
        return str(payload.get("text") or "").strip() or None
    if message_type == "post":
        parts: list[str] = []
        body = payload.get("zh_cn") or payload
        if body.get("title"):
            parts.append(str(body["title"]))
        for line in body.get("content") or []:
            for node in line:
                if node.get("tag") in ("text", "a") and node.get("text"):
                    parts.append(str(node["text"]))
        text = " ".join(parts).strip()
        return text or None
    return None  # image/file/etc: ignored by design


def parse_message_event(
    event: dict[str, Any], *, bot_open_id: str = ""
) -> InboundMessage | None:
    """Parse im.message.receive_v1; None means ignore this event.

    Group chats require an @mention of the bot (matched against
    bot_open_id when configured); DMs pass through. Non-text/post
    messages are ignored.
    """
    body = event.get("event") or event
    sender = (body.get("sender") or {}).get("sender_id") or {}
    sender_open_id = sender.get("open_id") or ""
    message = body.get("message") or {}
    chat_type = message.get("chat_type") or ""
    if not sender_open_id or not message.get("message_id"):
        return None
    text = _extract_text(
        message.get("message_type") or "", message.get("content") or ""
    )
    if text is None:
        return None
    if chat_type == "group":
        mentions = message.get("mentions") or []
        if not mentions:
            return None
        if bot_open_id:
            mentioned = {
                (m.get("id") or {}).get("open_id") for m in mentions
            }
            if bot_open_id not in mentioned:
                return None
        for mention in mentions:
            key = mention.get("key")
            if key:
                text = text.replace(key, " ")
        text = " ".join(text.split())
        if not text:
            return None
    elif chat_type != "p2p":
        return None
    return InboundMessage(
        message_id=message["message_id"],
        chat_id=message.get("chat_id") or "",
        chat_type=chat_type,
        sender_open_id=sender_open_id,
        text=text,
    )


def build_conclusion_card(content: str, title: str = "排查结论") -> dict[str, Any]:
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": f"🛠 {title}"},
            "template": "blue",
        },
        "elements": [
            {"tag": "markdown", "content": content or "（无内容）"},
        ],
    }


def build_approval_card(
    approval: dict[str, Any], token: str
) -> dict[str, Any]:
    """Approval card; button values carry only approval_id + one-time token."""
    proposal = approval.get("proposal") or {}
    preview = proposal.get("diff") or proposal.get("summary") or json.dumps(
        proposal, ensure_ascii=False
    )
    approval_id = str(approval["id"])

    def button(label: str, decision: str, style: str) -> dict[str, Any]:
        return {
            "tag": "button",
            "text": {"tag": "plain_text", "content": label},
            "type": style,
            "value": {
                "approval_id": approval_id,
                "token": token,
                "decision": decision,
            },
        }

    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": "🔧 修复提案待审批"},
            "template": "orange",
        },
        "elements": [
            {"tag": "markdown", "content": f"```\n{preview}\n```"},
            {
                "tag": "action",
                "actions": [
                    button("✅ 确认", "approved", "primary"),
                    button("❌ 拒绝", "rejected", "danger"),
                ],
            },
        ],
    }


class FeishuChannelAdapter:
    def __init__(
        self,
        conversations: ConversationService,
        identity: IdentityService,
        client: FeishuClient,
        *,
        bot_open_id: str = "",
    ):
        self._conversations = conversations
        self._identity = identity
        self._client = client
        self._bot_open_id = bot_open_id
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def _conversation_lock(self, key: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(key, threading.Lock())

    # -- inbound messages ----------------------------------------------------
    def handle_message_event(
        self, event: dict[str, Any], *, wait_for_result: bool = True
    ) -> dict[str, Any]:
        inbound = parse_message_event(event, bot_open_id=self._bot_open_id)
        if inbound is None:
            return {"status": "ignored"}
        # Serialize per chat+sender so replies never interleave out of order.
        lock = self._conversation_lock(
            f"{inbound.chat_id}:{inbound.sender_open_id}"
        )
        with lock:
            return self._handle(inbound, wait_for_result=wait_for_result)

    def _handle(self, inbound: InboundMessage, *, wait_for_result: bool):
        principal = self._identity.resolve_channel_identity(
            "feishu", inbound.sender_open_id
        )
        code = IdentityService.code_matches(inbound.text)
        if principal is None:
            if code and inbound.chat_type == "p2p":
                return self._bind(inbound, code)
            self._client.send_text(inbound.chat_id, BINDING_PROMPT)
            return {"status": "unbound"}
        if principal.role == "viewer":
            self._client.send_text(
                inbound.chat_id, "你的账号是只读角色，不能发起对话。"
            )
            return {"status": "viewer_read_only"}

        conversation_key = f"{inbound.chat_id}:{inbound.sender_open_id}"
        conversation = self._conversations.create_conversation(
            principal, channel="feishu", title="飞书对话",
            channel_conversation_key=conversation_key,
        )
        conversation_id = UUID(conversation["id"])
        try:
            posted = self._conversations.post_message(
                principal, conversation_id, inbound.text,
                channel_message_id=inbound.message_id,
            )
        except PermissionDenied:
            self._client.send_text(
                inbound.chat_id, "你的账号是只读角色，不能发起对话。"
            )
            return {"status": "viewer_read_only"}
        if posted["deduplicated"]:
            return {"status": "deduplicated",
                    "conversation_id": conversation["id"]}
        task = posted["task"]
        self._client.send_text(inbound.chat_id, "🔍 排查中…")
        result: dict[str, Any] = {
            "status": "accepted",
            "conversation_id": conversation["id"],
            "task_id": task["id"] if task else None,
        }
        if wait_for_result and task:
            result["status"] = self._deliver_result(
                principal, conversation_id, UUID(task["id"]), inbound.chat_id
            )
        return result

    def _bind(self, inbound: InboundMessage, code: str) -> dict[str, Any]:
        try:
            principal = self._identity.bind_with_code(
                "feishu", inbound.sender_open_id, code
            )
        except BindingConflict:
            self._client.send_text(
                inbound.chat_id, "该飞书账号已绑定其他用户，绑定失败。"
            )
            return {"status": "binding_conflict"}
        except IdentityError:
            self._client.send_text(
                inbound.chat_id, "绑定码无效或已过期，请在 Web 端重新生成。"
            )
            return {"status": "binding_failed"}
        self._client.send_text(
            inbound.chat_id,
            f"绑定成功，你好 {principal.user_id}。现在可以直接发消息给我。",
        )
        return {"status": "bound", "user_id": principal.user_id}

    def _deliver_result(self, principal, conversation_id, task_id, chat_id):
        """Consume conversation events; send the conclusion card at done."""
        for event in self._conversations.events(
            principal, conversation_id, task_id=task_id
        ):
            if event["event"] == "token":
                self._client.send_card(
                    chat_id, build_conclusion_card(event["data"].get("text", ""))
                )
                return "delivered"
            if event["event"] == "error":
                self._client.send_card(
                    chat_id,
                    build_conclusion_card(
                        f"任务未完成：{event['data'].get('error')}",
                        title="排查失败",
                    ),
                )
                return "failed"
        return "pending"

    # -- approval cards --------------------------------------------------------
    def send_approval_card(
        self, chat_id: str, approval: dict[str, Any], token: str
    ) -> None:
        self._client.send_card(chat_id, build_approval_card(approval, token))

    def handle_card_action(self, event: dict[str, Any]) -> dict[str, Any]:
        """card.action.trigger: decide an approval fail-closed.

        The clicker must resolve to the approval owner (principal scoping
        in the repository) and, when the approval records an initiator
        open_id, must be that initiator.
        """
        body = event.get("event") or event
        operator = (body.get("operator") or {}).get("open_id") or ""
        action = body.get("action") or {}
        value = action.get("value") or {}
        chat_id = (body.get("context") or {}).get("open_chat_id") or ""
        principal = self._identity.resolve_channel_identity("feishu", operator)
        if principal is None:
            return {"status": "unbound"}
        try:
            decided = self._conversations.decide_approval(
                principal,
                UUID(str(value.get("approval_id"))),
                str(value.get("token") or ""),
                str(value.get("decision") or ""),
                actor_external_id=operator,
            )
        except (ApprovalRejected, ValueError) as exc:
            reason = getattr(exc, "reason", "invalid_action")
            logger.warning("feishu approval refused: %s", reason)
            if chat_id:
                self._client.send_text(chat_id, f"审批未生效：{reason}")
            return {"status": "refused", "reason": reason}
        except Exception:
            logger.exception("feishu approval failed")
            return {"status": "refused", "reason": "not_found"}
        if chat_id:
            label = "已确认" if decided["status"] == "approved" else "已拒绝"
            self._client.send_text(chat_id, f"提案{label}。")
        return {"status": decided["status"], "approval_id": decided["id"]}
