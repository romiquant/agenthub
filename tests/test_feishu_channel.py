"""Feishu adapter: parsing, binding gate, dialogue, approval cards."""

import json
from uuid import UUID

from app.auth import Principal
from app.channels.feishu import (
    FeishuChannelAdapter,
    build_approval_card,
    parse_message_event,
)
from app.channels.repository import InMemoryChannelRepository
from app.channels.service import ConversationService
from app.identity import IdentityService, InMemoryUserRepository
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.service import TaskService

ALICE = Principal(tenant_id="acme", user_id="alice", role="member")


class FakeFeishuClient:
    def __init__(self, on_send=None):
        self.texts = []
        self.cards = []
        self._on_send = on_send

    def send_text(self, chat_id, text):
        self.texts.append((chat_id, text))
        if self._on_send:
            self._on_send()

    def send_card(self, chat_id, card):
        self.cards.append((chat_id, card))


def message_event(text="consumer 挂了吗", *, chat_type="p2p",
                  open_id="ou_alice", message_id="om_1", chat_id="oc_1",
                  message_type="text", mentions=None):
    if message_type == "text":
        content = json.dumps({"text": text})
    elif message_type == "post":
        content = json.dumps({"zh_cn": {"title": "", "content": [
            [{"tag": "text", "text": text}]
        ]}})
    else:
        content = json.dumps({"image_key": "img_1"})
    message = {
        "message_id": message_id, "chat_id": chat_id,
        "chat_type": chat_type, "message_type": message_type,
        "content": content,
    }
    if mentions is not None:
        message["mentions"] = mentions
    return {"event": {
        "sender": {"sender_id": {"open_id": open_id}},
        "message": message,
    }}


def make_adapter(client=None, bot_open_id="ou_bot"):
    channels = InMemoryChannelRepository()
    task_repo = InMemoryTaskRepository()
    conversations = ConversationService(
        channels, TaskService(task_repo), poll_interval_seconds=0
    )
    identity = IdentityService(InMemoryUserRepository(), channels)
    identity.create_user("acme", "alice", role="member")
    adapter = FeishuChannelAdapter(
        conversations, identity, client or FakeFeishuClient(),
        bot_open_id=bot_open_id,
    )
    return adapter, conversations, identity, task_repo


def finish_pending_tasks(task_repo):
    for row in task_repo._rows.values():
        if row["state"] == "PENDING":
            row["state"] = "SUCCEEDED"
            row["result"] = {
                "summary": "consumer 正常",
                "findings": ["端口监听正常"],
                "tool_calls": [],
            }


def test_parse_group_requires_bot_mention():
    no_mention = message_event(chat_type="group")
    assert parse_message_event(no_mention, bot_open_id="ou_bot") is None
    other_mention = message_event(
        "@_user_1 看一下", chat_type="group",
        mentions=[{"key": "@_user_1", "id": {"open_id": "ou_someone"}}],
    )
    assert parse_message_event(other_mention, bot_open_id="ou_bot") is None
    bot_mention = message_event(
        "@_user_1 consumer 挂了吗", chat_type="group",
        mentions=[{"key": "@_user_1", "id": {"open_id": "ou_bot"}}],
    )
    parsed = parse_message_event(bot_mention, bot_open_id="ou_bot")
    assert parsed.text == "consumer 挂了吗"
    assert parsed.sender_open_id == "ou_alice"


def test_parse_post_and_ignore_image():
    post = parse_message_event(message_event("日志报错", message_type="post"))
    assert post.text == "日志报错"
    assert parse_message_event(message_event(message_type="image")) is None


def test_unbound_sender_refused_no_task():
    client = FakeFeishuClient()
    adapter, _, _, task_repo = make_adapter(client)
    result = adapter.handle_message_event(message_event(open_id="ou_guest"))
    assert result["status"] == "unbound"
    assert "绑定" in client.texts[0][1]
    assert task_repo._rows == {}


def test_binding_via_dm_code_then_dialogue():
    task_repo_holder = {}

    def finish():
        if task_repo_holder.get("repo"):
            finish_pending_tasks(task_repo_holder["repo"])

    client = FakeFeishuClient(on_send=finish)
    adapter, conversations, identity, task_repo = make_adapter(client)
    task_repo_holder["repo"] = task_repo

    issued = identity.issue_binding_code(ALICE)
    bound = adapter.handle_message_event(
        message_event(f"绑定 {issued['code']}", message_id="om_bind")
    )
    assert bound == {"status": "bound", "user_id": "alice"}

    result = adapter.handle_message_event(
        message_event("consumer 挂了吗", message_id="om_2")
    )
    assert result["status"] == "delivered"
    assert any("排查中" in text for _, text in client.texts)
    assert client.cards, "conclusion card sent"
    card_text = json.dumps(client.cards[-1][1], ensure_ascii=False)
    assert "consumer 正常" in card_text

    # Redelivery of the same message_id starts no second task.
    again = adapter.handle_message_event(
        message_event("consumer 挂了吗", message_id="om_2")
    )
    assert again["status"] == "deduplicated"
    assert len(task_repo._rows) == 1


def test_approval_card_callback_decides_and_rejects_intruder():
    client = FakeFeishuClient()
    adapter, conversations, identity, _ = make_adapter(client)
    identity.admin_bind("acme", "alice", "feishu", "ou_alice")
    identity.create_user("acme", "mallory", role="member")
    identity.admin_bind("acme", "mallory", "feishu", "ou_mallory")

    conversation = conversations.create_conversation(
        ALICE, channel="feishu", channel_conversation_key="oc_1:ou_alice"
    )
    approval = conversations.create_approval(
        ALICE, UUID(conversation["id"]), {"diff": "+fix"},
        initiator_external_id="ou_alice",
    )
    card = build_approval_card(approval, approval["token"])
    buttons = card["elements"][1]["actions"]
    assert buttons[0]["value"]["approval_id"] == approval["id"]
    assert set(buttons[0]["value"]) == {"approval_id", "token", "decision"}

    def card_action(open_id, decision="approved", token=None):
        return {"event": {
            "operator": {"open_id": open_id},
            "context": {"open_chat_id": "oc_1"},
            "action": {"value": {
                "approval_id": approval["id"],
                "token": token if token is not None else approval["token"],
                "decision": decision,
            }},
        }}

    # Intruder with the token still refused: not the initiator/owner.
    intruder = adapter.handle_card_action(card_action("ou_mallory"))
    assert intruder["status"] == "refused"
    # Unbound clicker refused.
    assert adapter.handle_card_action(
        card_action("ou_guest"))["status"] == "unbound"
    # Initiator approves exactly once.
    decided = adapter.handle_card_action(card_action("ou_alice"))
    assert decided["status"] == "approved"
    replay = adapter.handle_card_action(card_action("ou_alice"))
    assert replay["status"] == "refused"
