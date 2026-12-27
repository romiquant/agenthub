"""Feishu long-connection worker: `python -m app.channels.feishu_worker`.

Independent process from the API/Worker so a channel outage never takes
task execution down (and vice versa). One bot app serves every user;
identity resolves from the sender open_id. Requires the optional
``feishu`` extra and FEISHU_APP_ID / FEISHU_APP_SECRET in deployment
config — secrets never live in the repository.
"""

import json
import logging
import sys
from datetime import timedelta
from typing import Any

from app.channels.feishu import FeishuChannelAdapter
from app.channels.repository import PostgresChannelRepository
from app.channels.service import ConversationService
from app.config import get_settings
from app.identity import IdentityService, PostgresUserRepository
from app.runtime.repository import PostgresTaskRepository
from app.runtime.service import TaskService

logger = logging.getLogger("agenthub.channels.feishu_worker")


class LarkFeishuClient:
    """FeishuClient over lark-oapi; imported lazily, SDK stays optional."""

    def __init__(self, app_id: str, app_secret: str):
        try:
            import lark_oapi as lark
        except ImportError as exc:
            raise RuntimeError(
                "lark-oapi is not installed; install the optional extra: "
                'pip install -e ".[feishu]"'
            ) from exc
        self._lark = lark
        self._client = (
            lark.Client.builder()
            .app_id(app_id)
            .app_secret(app_secret)
            .build()
        )

    def _send(self, chat_id: str, msg_type: str, content: dict[str, Any]):
        from lark_oapi.api.im.v1 import (
            CreateMessageRequest,
            CreateMessageRequestBody,
        )

        request = (
            CreateMessageRequest.builder()
            .receive_id_type("chat_id")
            .request_body(
                CreateMessageRequestBody.builder()
                .receive_id(chat_id)
                .msg_type(msg_type)
                .content(json.dumps(content, ensure_ascii=False))
                .build()
            )
            .build()
        )
        response = self._client.im.v1.message.create(request)
        if not response.success():
            logger.error(
                "feishu send failed code=%s msg=%s", response.code, response.msg
            )

    def send_text(self, chat_id: str, text: str) -> None:
        self._send(chat_id, "text", {"text": text})

    def send_card(self, chat_id: str, card: dict[str, Any]) -> None:
        self._send(chat_id, "interactive", card)


def build_adapter(settings) -> FeishuChannelAdapter:
    channel_repo = PostgresChannelRepository(settings)
    conversations = ConversationService(
        channel_repo, TaskService(PostgresTaskRepository(settings))
    )
    identity = IdentityService(
        PostgresUserRepository(settings),
        channel_repo,
        auto_provision=settings.auth_auto_provision_users,
        binding_code_ttl=timedelta(minutes=settings.binding_code_ttl_minutes),
    )
    client = LarkFeishuClient(settings.feishu_app_id, settings.feishu_app_secret)
    return FeishuChannelAdapter(
        conversations, identity, client,
        bot_open_id=settings.feishu_bot_open_id,
    )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    settings = get_settings()
    if not settings.feishu_app_id or not settings.feishu_app_secret:
        logger.error(
            "FEISHU_APP_ID / FEISHU_APP_SECRET not configured; refusing to start"
        )
        return 2
    try:
        import lark_oapi as lark
    except ImportError:
        logger.error(
            'lark-oapi is not installed; install: pip install -e ".[feishu]"'
        )
        return 2

    adapter = build_adapter(settings)

    def on_message(data) -> None:
        event = json.loads(lark.JSON.marshal(data))
        adapter.handle_message_event({"event": event.get("event") or event})

    def on_card_action(data):
        event = json.loads(lark.JSON.marshal(data))
        adapter.handle_card_action({"event": event.get("event") or event})
        return None

    handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(on_message)
        .register_p2_card_action_trigger(on_card_action)
        .build()
    )
    ws_client = lark.ws.Client(
        settings.feishu_app_id,
        settings.feishu_app_secret,
        event_handler=handler,
        log_level=lark.LogLevel.INFO,
    )
    logger.info("feishu worker starting (single bot, open_id identity)")
    ws_client.start()
    return 0


if __name__ == "__main__":
    sys.exit(main())
