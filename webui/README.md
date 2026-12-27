# AgentHub Web Chat (Streamlit)

Streamlit is only the Web channel frontend. It calls the AgentHub HTTP
API and SSE event stream; it contains no agent logic and must not import
`app.*` modules. All orchestration, governance, approvals and state live
behind the API, shared with the future Feishu adapter.

```bash
pip install -e ".[webui]"
AGENTHUB_API_BASE=http://localhost:8000 \
AGENTHUB_TOKEN=<jwt> \
streamlit run webui/app.py
```

Features: conversation list/create, message history, send message,
SSE rendering of tool progress / approval cards (confirm/reject with the
one-time token) / final answer.
