"""Streamlit Web Chat frontend for AgentHub.

Channel adapter only: this file talks to the AgentHub HTTP API / SSE
stream and contains no agent logic. It must never import app.* modules;
all orchestration, governance and state live behind the API.

Run:
    pip install -e ".[webui]"
    AGENTHUB_API_BASE=http://localhost:8000 streamlit run webui/app.py
"""

import json
import os

import httpx
import streamlit as st

API_BASE = os.environ.get("AGENTHUB_API_BASE", "http://localhost:8000")
API_PREFIX = "/api/v1"


def headers() -> dict[str, str]:
    token = st.session_state.get("token", "")
    return {"Authorization": f"Bearer {token}"} if token else {}


def api_get(path: str, **kwargs):
    response = httpx.get(f"{API_BASE}{API_PREFIX}{path}", headers=headers(),
                         timeout=30, **kwargs)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict):
    response = httpx.post(f"{API_BASE}{API_PREFIX}{path}", headers=headers(),
                          json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def api_delete(path: str):
    response = httpx.delete(f"{API_BASE}{API_PREFIX}{path}",
                            headers=headers(), timeout=30)
    response.raise_for_status()
    return response.json()


def render_identity() -> None:
    """Who am I + Feishu binding. Identity only; no agent logic here."""
    st.sidebar.subheader("身份")
    try:
        me = api_get("/users/me")
    except httpx.HTTPError as exc:
        st.sidebar.error(f"身份校验失败（无此用户或已停用）：{exc}")
        return
    st.sidebar.caption(
        f"{me.get('display_name') or me['id']}（{me['id']}）"
        f" · {me['role']} · {me['status']}"
    )
    try:
        bindings = api_get("/bindings")["bindings"]
    except httpx.HTTPError:
        bindings = []
    feishu = [b for b in bindings if b["channel"] == "feishu"]
    if feishu:
        for binding in feishu:
            st.sidebar.caption(f"飞书已绑定：{binding['external_id']}")
            if st.sidebar.button("解绑飞书",
                                  key=f"unbind-{binding['external_id']}"):
                api_delete(f"/bindings/feishu/{binding['external_id']}")
                st.rerun()
    else:
        st.sidebar.caption("飞书未绑定")
        if st.sidebar.button("生成飞书绑定码"):
            issued = api_post("/bindings/code", {"channel": "feishu"})
            st.sidebar.code(issued["code"])
            st.sidebar.caption(
                "把绑定码私聊发给飞书 bot 完成绑定，"
                f"过期时间 {issued['expires_at']}"
            )


def stream_events(conversation_id: str, task_id: str):
    """Render SSE events: tool progress, approval cards, final token."""
    url = f"{API_BASE}{API_PREFIX}/conversations/{conversation_id}/events"
    with httpx.stream("GET", url, headers=headers(),
                      params={"task_id": task_id}, timeout=300) as response:
        response.raise_for_status()
        event_type = None
        for line in response.iter_lines():
            if line.startswith("event:"):
                event_type = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event_type:
                data = json.loads(line.split(":", 1)[1].strip())
                yield event_type, data
                event_type = None


def render_approval(approval: dict) -> None:
    st.warning(f"待审批提案：{approval.get('proposal', {})}")
    token = st.text_input("审批 token（卡片下发）",
                          key=f"approval-token-{approval['id']}")
    col_ok, col_no = st.columns(2)
    for column, label, decision in (
        (col_ok, "确认", "approved"), (col_no, "拒绝", "rejected")
    ):
        if column.button(label, key=f"approval-{decision}-{approval['id']}"):
            try:
                api_post(f"/approvals/{approval['id']}/decision",
                         {"token": token, "decision": decision})
                st.success(f"已{label}")
            except httpx.HTTPStatusError as exc:
                st.error(f"审批失败：{exc.response.text}")


def main() -> None:
    st.set_page_config(page_title="AgentHub Chat")
    st.title("AgentHub Chat")
    st.session_state.setdefault("token", os.environ.get("AGENTHUB_TOKEN", ""))
    st.session_state["token"] = st.sidebar.text_input(
        "Bearer token", value=st.session_state["token"], type="password"
    )

    conversations = []
    if st.session_state["token"]:
        render_identity()
        try:
            conversations = api_get("/conversations")["conversations"]
        except httpx.HTTPError as exc:
            st.sidebar.error(f"会话列表加载失败：{exc}")

    labels = {c["id"]: c.get("title") or c["id"][:8] for c in conversations}
    selected = st.sidebar.selectbox(
        "会话", options=list(labels), format_func=lambda cid: labels[cid]
    ) if labels else None
    if st.sidebar.button("新建会话"):
        created = api_post("/conversations", {"channel": "web", "title": ""})
        st.session_state["conversation_id"] = created["id"]
        st.rerun()
    conversation_id = st.session_state.get("conversation_id") or selected
    if not conversation_id:
        st.info("先在左侧新建会话。")
        return
    st.session_state["conversation_id"] = conversation_id

    for message in api_get(f"/conversations/{conversation_id}/messages")["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("发消息给 Agent")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        result = api_post(f"/conversations/{conversation_id}/messages",
                          {"content": prompt})
        task = result.get("task")
        if task:
            with st.chat_message("assistant"):
                placeholder = st.empty()
                for event_type, data in stream_events(conversation_id, task["id"]):
                    if event_type in ("tool_start", "tool_end"):
                        st.caption(f"{event_type}: {data.get('tool')}")
                    elif event_type == "approval_required":
                        render_approval(data)
                    elif event_type == "token":
                        placeholder.markdown(data.get("text", ""))
                    elif event_type == "error":
                        st.error(str(data))
            st.rerun()


if __name__ == "__main__":
    main()
