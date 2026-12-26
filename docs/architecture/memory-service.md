# Memory Service 技术方案

- 项目：AgentHub
- 模块：Memory Service
- 方案版本：0.1
- 状态：Implementation Baseline
- Python：3.12
- Mem0 OSS：mem0ai 2.2.1
- PostgreSQL Driver：Psycopg 3（binary + pool extras）

## 1. 目标与范围

AgentHub 是一个可扩展 Agent 平台，Connectors 负责接入外部系统，Skills 封装专业工作能力，Agent Runtime 负责执行任务。Memory Service 为 Agent Runtime 提供跨任务、跨会话的长期记忆读写能力。

本阶段只交付长期 Memory Service，不实现完整 Agent Runtime。

### 1.1 本阶段目标

1. 提供新增、语义检索、列表、单条读取、更新、删除 API。
2. 使用 Mem0 OSS 提供记忆抽取、语义检索，以及显式单条记忆更新/删除能力。
3. 使用 PostgreSQL + pgvector 保存向量记忆。
4. 在 API 服务端完成身份认证和租户/用户隔离。
5. 通过 Provider 接口隔离 Mem0 SDK。
6. 提供本地部署配置、接口文档和自动化测试。

### 1.2 本阶段不做

- LangGraph Agent 编排及多 Agent 协作。
- Runtime Task State、Checkpoint、Lease、Fencing。
- 面向组织的跨用户共享知识库。
- 自研 Embedding、向量检索或记忆抽取模型。
- Memory 管理后台、复杂可视化。
- 多副本高可用和生产级 SLA 承诺。

## 2. 设计原则

### 2.1 Mem0 是记忆引擎，不是安全边界

Mem0 OSS 负责：
- 从输入消息中抽取候选记忆；
- 对抽取结果去重并新增记忆（mem0ai 2.2.1 的默认抽取流程是 ADD-only）；
- 生成 Embedding 并执行向量检索；
- 提供显式单条记忆读取、更新和删除接口；
- 管理记忆记录及变化历史。

**重要边界：不能依赖 Mem0 2.2.1 的默认 Add 流程自动把旧事实替换为新事实。** 例如用户先说“使用 Go”，后改为“使用 Python”，ADD-only 抽取不等同于可靠的事实 supersede。当前版本通过明确的 memory_id 执行单条更新；自动事实冲突识别、实体/属性匹配和旧事实失效策略属于 AgentHub 后续 Memory Policy / Conflict Resolver。

AgentHub 负责：
- API、认证和身份上下文；
- tenant/user 作用域的计算与强制校验；
- 请求校验、错误映射、日志和限额；
- Mem0 SDK 适配；
- 当前保存调用方提供的来源引用 metadata；后续增加记忆写入策略、事实冲突处理和质量评估。

客户端不能自行指定 Mem0 的 `user_id`，也不能通过请求体覆盖 tenant/user 身份。

### 2.2 Checkpoint 和长期 Memory 分离

| 概念 | Checkpoint | Long-term Memory |
|---|---|---|
| 目的 | 恢复当前任务的执行现场 | 为未来任务提供历史知识 |
| 内容 | 节点状态、执行进度、恢复位置 | 用户偏好、项目事实、历史经验 |
| 生命周期 | 随任务创建、更新和清理 | 跨任务、跨会话 |
| 本阶段 | 不实现 | 实现 |

Memory 不能被当作任务执行状态数据库，Checkpoint 也不应作为长期事实检索库。

### 2.3 同步调用模式

首版使用 Mem0 OSS 的同步 `Memory` 类。FastAPI 路由采用同步 `def` Handler，由 FastAPI 在线程池执行阻塞调用，避免同步模型/数据库 I/O 阻塞 Async Event Loop。

当前不混用 `Memory` 与 `AsyncMemory`。只有在后续压测确认同步线程池成为瓶颈时，才评估完整切换到 Mem0 `AsyncMemory`。服务进程退出时通过 Provider 的 `close()` 释放 Mem0 的 SQLite History Store 等资源。

事实 Upsert 另使用 PostgreSQL transaction-scoped advisory lock。锁连接持有 `(scope, fact_key)` 锁，Mem0 通过自身连接池完成 Vector Store 写入；因此它提供同一 fact key 的跨请求写入串行化，但不是把 SQLite History 与 pgvector 写入合并为一个数据库事务。

### 2.4 Memory Write Policy

MemoryService applies deterministic write gates before invoking Mem0. The LLM extraction prompt is advisory only and is not the policy enforcement layer.

Every conversation-extraction and fact-upsert request declares:
- `write_intent`: `explicit_user_request`, `runtime_recommendation`, or `task_local`;
- `user_confirmed`: whether a real user action authorized persistence;
- `memory_type`: `semantic`, `episodic`, or `procedural`.

Rules:
1. Reject `task_local`; current task state belongs in the Runtime checkpoint.
2. Reject credential-like content before any Mem0 call (defense-in-depth pattern screening, not comprehensive DLP).
3. For `runtime_recommendation`, require `user_confirmed=true`; otherwise return HTTP 202 `confirmation_required` without persisting.
4. `explicit_user_request` can proceed only when the trusted Runtime derived this intent from a direct user instruction such as "remember this".
5. Record memory type and write intent in AgentHub metadata.

The current JWT identifies the user/tenant but does not independently prove a confirmation action. Therefore write endpoints are an internal Runtime contract: production deployments must restrict them to the trusted Runtime service or add a dedicated service identity/approval token. The Runtime must never forward an LLM-generated confirmation boolean as proof of user consent.

See [Memory Write Policy](memory-write-policy.md) for request examples, responsibility boundaries, and limitations.

## 3. 总体架构

```text
Client / Agent Runtime
        |
        | HTTPS + Bearer JWT
        v
FastAPI API Layer
  - Request Schema Validation
  - JWT Authentication
  - Error Mapping / Request Logging
        |
        v
MemoryService
  - Derive tenant-user scope
  - Enforce ownership on get/update/delete
  - Deterministic fact-key upsert
  - Apply result limits
        |
        +--> PostgresFactLock (transaction-scoped advisory lock)
        |
        v
MemoryProvider (Python Protocol)
        |
        v
Mem0 OSS Adapter
  - Memory.from_config(...)
  - add / search / get_all / get / update / delete
        |
        +--------------------------+
        |                          |
        v                          v
PostgreSQL + pgvector        SQLite History Store
(vector memories)            (Mem0 memory history)
```

依赖方向必须保持为：

```text
API -> Service -> MemoryProvider Protocol -> Mem0 Adapter
```

API 和业务 Service 不得直接 import 或操作 Mem0 SDK 对象。

## 4. 技术选型

| 层 | 选型 | 用途 |
|---|---|---|
| Runtime | Python 3.12 | 服务端语言 |
| HTTP API | FastAPI + Pydantic | REST API 与参数校验 |
| Authentication | PyJWT | 校验 Bearer JWT |
| Memory Engine | mem0ai 2.2.1 OSS | 事实抽取/去重新增、语义检索、单条记忆 CRUD |
| Vector Store | PostgreSQL 16 + pgvector | 记忆向量持久化和相似度检索 |
| History Store | SQLite（Mem0 内部使用） | 保存记忆变化历史 |
| Deployment | Docker Compose | 本地依赖编排 |
| Tests | pytest + FastAPI TestClient | 单元测试和接口测试 |

Mem0 SDK 固定到 `mem0ai==2.2.1`，禁止使用宽松的 `>=0.1.0` 范围。依赖升级必须经过 SDK 接口回归和 PostgreSQL 集成测试。

## 5. 身份认证和数据隔离

### 5.1 身份来源

API 从经过签名校验的 JWT 中读取：
- `sub`：用户 ID；
- `tenant_id`：租户 ID；
- `exp`：Token 过期时间。

身份字段只能来自可信 JWT，不能来自请求 Body、Query 或普通自定义 Header。

首版开发环境使用 HS256。生产接入前需要使用实际身份服务签发的 Token，并配置 issuer、audience、密钥轮换等验证规则。仓库中的默认密钥只允许本地开发使用。

### 5.2 Mem0 Scope 生成

AgentHub 不直接把用户提交的任意字符串传给 Mem0，而是从认证上下文计算稳定的 scope：

```python
scope = "ah_" + sha256(
    encode(tenant_id) + encode(user_id)
).hexdigest()
```

其中 `encode(x)` 使用长度前缀编码，避免简单拼接歧义。相同 tenant/user 在不同 API 实例上得到相同 scope；不同租户的同名用户得到不同 scope。

### 5.3 每个操作的隔离规则

| 操作 | Mem0 调用 | 隔离要求 |
|---|---|---|
| Add | `add(messages, user_id=scope)` | 只能使用服务端 scope |
| Search | `search(query, filters={"user_id": scope}, top_k=n)` | 必须传 filters |
| List | `get_all(filters={"user_id": scope}, top_k=n)` | 必须传 filters |
| Get | `get(memory_id)` | 校验返回对象 user_id == scope |
| Update | 先 Get 校验，再 `update(memory_id, text=...)` | 校验所有权后更新 |
| Delete | 先 Get 校验，再 `delete(memory_id)` | 校验所有权后删除 |

未知 ID 和其他租户的 ID 统一返回 404，避免泄露记录是否存在。

**安全不变量：任何读取、检索、更新和删除都必须使用或验证当前请求身份对应的 scope。Search/List 不仅向 Mem0 传入 filters，Service 还会逐条校验返回记录的 user_id，避免底层过滤异常导致越权数据进入 API 响应。**

Mem0 OSS 的 Get-by-ID 不提供过滤参数，因此必须先读取记录并校验其 `user_id`，之后才能执行 Update/Delete。ID 应使用 Mem0 生成的高熵 ID；业务层不得允许客户端指定 ID。

## 6. Mem0 OSS 接口约定

只使用 `from mem0 import Memory` 和 `Memory.from_config(config)`。不得把 Mem0 Platform 的 `MemoryClient` 方法参数移植到 OSS SDK。

| AgentHub 操作 | Mem0 OSS 2.2.1 调用 |
|---|---|
| Add | `memory.add(messages, user_id=scope, metadata={"agenthub_source": source})` |
| Search | `memory.search(query, filters={"user_id": scope}, top_k=limit)` |
| List | `memory.get_all(filters={"user_id": scope}, top_k=limit)` |
| Get | `memory.get(memory_id)` |
| Update | `memory.update(memory_id=memory_id, text=text)` |
| Delete | `memory.delete(memory_id)` |
| Fact upsert create | `memory.add(messages, user_id=scope, metadata=..., infer=False)` | 只新增调用方指定的单条事实，不触发 LLM 抽取 |
| Fact upsert update | `memory.update(memory_id=..., text=..., metadata=...)` | 仅更新同一 scope + fact_key 找到的唯一记录 |

重要差异：
- OSS 的 `search` / `get_all` 使用 `filters={"user_id": ...}`，不能传顶层 `user_id`。
- OSS 检索结果数参数是 `top_k`，不是 `limit`。
- 更新正文参数是 `text`，不使用历史示例中的 `data`。
- OSS `get_all` 不应误用 Platform 的分页参数；首版通过 `top_k` 做有上限的列表读取。
- OSS 本地历史数据库由 `history_db_path` 配置，部署时必须持久化。

## 7. 模型与存储配置

### 7.1 LLM 与 Embedding

默认配置：
- Memory extraction LLM：OpenAI `gpt-5-mini`；
- Embedding：OpenAI `text-embedding-3-small`；
- Embedding dimensions：1536；
- Mem0 anonymous telemetry：默认关闭（`MEM0_TELEMETRY=false`）。

API Key 通过环境变量注入，不能写入仓库或日志。模型名称和维度必须配置化。

向量维度必须与 Embedding 模型输出一致。更换模型或维度时，应使用新的 collection 或执行明确的数据迁移，不允许同一向量列混用不同维度。

### 7.2 pgvector

Mem0 的 pgvector 配置使用 Python snake_case 字段。运行时还需安装 Psycopg 3 及连接池依赖（`psycopg[binary,pool]`），仅安装 `mem0ai` 基础包并不代表已经安装 pgvector 所需驱动。配置字段包括：
- `host`、`port`、`dbname`、`user`、`password`；
- `collection_name`；
- `embedding_model_dims`。

PostgreSQL 初始化时执行：

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

### 7.3 History Store

Mem0 OSS 使用 SQLite 保存记忆变化历史。配置 `history_db_path` 指向容器持久化目录，并通过 Docker Volume 保存。SQLite History Store 与 PostgreSQL Vector Store 是两种不同职责的存储。

第一阶段按单实例方式部署。多 API 副本之前，必须重新评估 SQLite 并发和共享方式，不能简单共享一个 SQLite 文件并宣称具备多副本高可用。

## 8. HTTP API 设计

统一前缀：`/api/v1`。除健康检查外，所有 API 必须携带 Bearer JWT。

### 8.1 新增记忆

`POST /api/v1/memories`

请求：

```json
{
  "messages": [
    {"role": "user", "content": "后端服务主要使用 Python。"},
    {"role": "assistant", "content": "了解，后续建议会优先考虑 Python。"}
  ],
  "write_intent": "explicit_user_request",
  "user_confirmed": false,
  "memory_type": "semantic",
  "source": {
    "type": "conversation",
    "id": "conversation-123",
    "message_id": "message-456",
    "skill_id": "code-analysis"
  }
}
```

服务端从 JWT 推导 scope，再调用 Mem0 Add。请求不接收 `user_id` 或 `tenant_id` 作为路由参数。还需提供 `write_intent`（默认 `runtime_recommendation`）、`user_confirmed`（默认 `false`）和 `memory_type`（默认 `semantic`）。推荐型候选在用户确认前返回 HTTP 202，不会写入 Mem0；task_local 会被拒绝；凭证特征检查在调用 Mem0 前执行。只有可信 Runtime 可以声明 explicit_user_request 或 user_confirmed。可选 source 被校验后放入 Mem0 metadata 的 `agenthub_source` 字段，随记忆保存在向量记录 payload 中。

source 只表示调用方声明的来源引用，不代表 AgentHub 已验证来源系统里的原始记录。可省略 source。Mem0 对本次请求抽取出的记忆会携带这份来源 metadata；若抽取流程判定内容重复而没有创建新记录，则不会生成新的 memory/source 关联。

### 8.2 语义检索

`POST /api/v1/memories/search`

请求：

```json
{"query": "用户偏好的后端开发语言", "limit": 5}
```

服务端将 limit 映射为 Mem0 的 `top_k`，只检索当前用户 scope。首版限制 1 到 50。

### 8.3 列表

`GET /api/v1/memories?limit=20`

只返回当前用户 scope 的记忆，limit 默认 20，范围 1 到 100。通过 Mem0 OSS `get_all(..., top_k=limit)` 实现。首版不承诺全量无限分页。

### 8.4 读取单条

`GET /api/v1/memories/{memory_id}`

调用 Mem0 Get，检查返回对象存在且 `user_id` 等于当前 scope。不存在或不属于当前用户均返回 404。

### 8.5 更新

`PATCH /api/v1/memories/{memory_id}`

请求：

```json
{"text": "后端服务主要使用 Go。"}
```

先执行 Get 和所有权校验，再调用 Mem0 Update。更新操作只允许修改记忆正文，不允许修改身份字段。Mem0 会保留现有 payload metadata，因此已有 `agenthub_source` 来源引用随正文更新保留。此接口是显式的单条覆盖更新，不是自动冲突解决。

### 8.6 删除

`DELETE /api/v1/memories/{memory_id}`

先执行 Get 和所有权校验，再调用 Mem0 Delete。未知 ID 与跨租户 ID 均返回 404。

**删除语义限制：** Mem0 OSS 2.2.1 会从向量库移除当前记录，并在 SQLite History Store 中写入 `DELETE` 历史事件，其中包含删除前的记忆文本。因此这个接口保证记忆不再通过当前 Memory API 的 Get/Search/List 访问，但不等于从所有持久化介质彻底擦除。首版不提供 history 查询接口，因为 Mem0 History 记录没有可用于 API 租户授权的 user scope。彻底擦除和合规删除需要后续专门实现并测试。

### 8.7 确定性事实 Upsert

`PUT /api/v1/memories/facts/{fact_key}`

请求：

```json
{
  "text": "后端服务主要使用 Python。",
  "write_intent": "explicit_user_request",
  "user_confirmed": false,
  "memory_type": "semantic",
  "source": {
    "type": "conversation",
    "id": "conversation-123",
    "message_id": "message-456"
  }
}
```

`fact_key` 由调用方提供，长度 1–128，只允许小写字母、数字以及 `.`、`_`、`:`、`-`。例如：

- `profile.backend_language`
- `project.agenthub.database`
- `service.kafka.consumer_group`

Scope 仍由 JWT 中 tenant/user 派生。有效的唯一键是 `(tenant_id, user_id, fact_key)`，而不是全局 fact_key。请求同样携带 `write_intent`、`user_confirmed` 和 `memory_type`，并在获取锁和访问 Mem0 之前执行写入策略校验。

执行流程：

1. 从 Principal 派生 Mem0 scope。
2. 通过 PostgreSQL transaction-scoped advisory lock 锁定 `(scope, fact_key)`。
3. 用 Mem0 `get_all(filters={user_id: scope, agenthub_fact_key: fact_key}, top_k=2)` 查找活动记录。
4. 如果没有记录，调用 `add(..., metadata=..., infer=False)` 直接创建一条事实，不调用 LLM 抽取。
5. 如果恰好一条，调用 `update(memory_id, text=..., metadata=...)` 更新同一条记录。
6. 将新的 source 去重后追加到 `agenthub_sources`，保留已有来源。
7. 重新 Get 并验证 scope、fact_key 后返回当前记录。

成功响应：

```json
{
  "action": "updated",
  "memory": {
    "id": "mem-...",
    "memory": "后端服务主要使用 Python。",
    "user_id": "ah_...",
    "metadata": {
      "agenthub_fact_key": "profile.backend_language",
      "agenthub_sources": [
        {"type": "conversation", "id": "conversation-123"}
      ]
    }
  }
}
```

首次写入返回 `action=created`，后续同 key 更新返回 `action=updated`。如果查询发现两条或更多活动记录都带有相同 fact_key，返回 409，不随意选择其中一条。

### 8.8 写入策略响应

当 `write_intent=runtime_recommendation` 且 `user_confirmed=false` 时，Add/Fact Upsert 返回 HTTP 202：

```json
{
  "status": "confirmation_required",
  "reason": "runtime_recommendation_requires_user_confirmation",
  "memory_type": "semantic"
}
```

该结果不创建 pending memory 记录，也不调用 Mem0。Runtime 应向用户询问确认；确认后重新提交并设置 `user_confirmed=true`。task_local 和凭证类内容返回 422，不调用 Mem0。

### 8.9 健康检查

- `GET /health/live`：进程存活检查，不依赖外部服务。
- `GET /health/ready`：检查 Mem0 实例可初始化、PostgreSQL 可访问且 pgvector extension 已安装。


## 9. 错误处理

| HTTP 状态码 | 语义 |
|---|---|
| 400 | 请求参数非法 |
| 401 | Token 缺失、过期、签名错误或身份声明缺失 |
| 404 | 记忆不存在或不属于当前用户 |
| 422 | Pydantic 请求 Schema 校验失败 |
| 409 | 同一 scope 下存在多个相同 fact_key 的活动记录，需人工修复数据 |
| 502 | Mem0 / 模型 / 向量存储调用失败 |
| 503 | 必需依赖不可用，服务暂时无法提供请求 |

不得向调用者返回数据库连接串、API Key、模型供应商原始凭证或内部堆栈。详细异常写入服务端日志，但不得记录 Token 和原始敏感消息。

Memory Add 涉及模型推理和写入，首版不做无条件自动重试，避免上游超时但写入已成功时重复执行。后续需要重试时，应先引入请求幂等键和执行结果记录。

## 10. 测试方案

### 10.1 单元测试

- JWT 缺失、签名错误、过期、缺少 tenant_id；
- 相同 tenant/user 得到稳定 scope；
- 相同 scope + fact_key 的重复 upsert 更新原记录而不是增加新记录；
- 不同 scope 的相同 fact_key 创建独立记录；
- 并发 upsert 对同一 scope + fact_key 只创建一条活动记录；
- 同一 fact_key 的重复来源不重复追加；
- 不同 tenant 的同名用户得到不同 scope；
- Search/List 的 Mem0 调用包含正确 filters 和 top_k；
- Add 的来源引用被写入 `agenthub_source` metadata；
- Update 保留已存在的来源 metadata；
- Update/Delete 在执行副作用前完成归属校验；
- 跨租户 ID 与不存在 ID 对外表现一致；
- Provider 异常被映射为稳定 HTTP 错误。

### 10.2 API 测试

使用 FastAPI TestClient 和 Fake MemoryProvider，不需要真实模型 API Key：
- 未认证请求返回 401；
- Add/Search/List/Get/Update/Delete 的成功路径；
- 参数边界和非法请求；
- 租户隔离；
- Provider 异常响应。

### 10.3 集成测试

使用真实 PostgreSQL + pgvector 和 Mem0 OSS：
1. 初始化 pgvector extension；
2. 创建 Mem0 实例；
3. 写入记忆；
4. 按相同 scope 检索并读取；
5. 使用另一个租户的 scope 确认不可读取；
6. 更新并验证新内容；
7. 删除并验证 Get/Search/List 均不再返回该记录。

集成测试需要有效的模型 API Key，和普通单元测试分开运行。

## 11. 部署与配置

本地依赖通过 Docker Compose 编排：
- PostgreSQL 16 + pgvector；
- FastAPI Memory Service；
- PostgreSQL 数据 Volume；
- Mem0 SQLite History Volume。

密钥放在本地 `.env`，提交 `.env.example`，`.env` 必须加入 `.gitignore`。默认密码和开发 JWT Secret 不能用于公开部署。`MEM0_TELEMETRY=false` 默认关闭 Mem0 匿名遥测，只有明确 opt-in 时才开启。

## 12. 实施顺序与验收标准

### Step 1 — 方案与依赖基线
- 完成本文档；
- 固定 Mem0 OSS SDK 版本；
- 校正 Mem0 OSS 调用参数。

### Step 2 — Provider 与隔离逻辑
- MemoryProvider Protocol；
- Mem0Provider；
- scope 生成；
- Get/Update/Delete 所有权验证。

### Step 3 — API 和配置
- JWT 认证；
- 请求/响应 Schema；
- CRUD/Search API；
- 稳定错误映射和健康检查。

### Step 4 — 自动化验证
- Fake Provider 单元测试；
- API 测试（含来源 metadata 持久化与非法来源字段拒绝）；
- Mem0 + pgvector 集成测试；
- Docker Compose 启动检查。

验收标准：
1. 未认证请求不能访问记忆 API；
2. 不同租户下的相同 user_id 完全隔离；
3. 任何 Get/Update/Delete 都先校验记录归属；
4. Mem0 OSS 调用符合锁定版本的真实接口；
5. 单元测试、API 测试和集成测试分别可执行；
6. 文档中的启动命令和实际配置一致。

## 13. 后续演进

Memory Service 稳定后，再考虑以下增量：
- Memory Source：扩展来源任务、会话和消息引用，并评估重复记忆的多来源关联；
- Memory Policy：写入重要性、敏感信息过滤和用户授权策略；
- Conflict Resolver：从自然语言识别实体/属性/时间并处理事实冲突；
- Hard Delete：设计可验证的完整擦除流程，覆盖向量记录与 Mem0 历史内容；
- Retrieval Builder：按 Token Budget 组织记忆上下文；
- Memory Evaluation：Recall@K、Precision@K、更新准确率；
- 与 Agent Runtime 的 Context Manager 集成。

当前的 fact_key upsert 要求调用方先确定稳定 key；它不自动做自然语言实体解析。更复杂的 Conflict Resolver 不作为当前 M1 的前置依赖。

## 14. 参考资料

- Mem0 OSS Python SDK Reference：<https://github.com/mem0ai/mem0/blob/main/skills/mem0/client/python.md>
- Mem0 OSS Python SDK Reference（Add metadata、Search filters、Get/Update/Delete）：<https://github.com/mem0ai/mem0/blob/main/skills/mem0/client/python.md>
- Mem0 OSS Quickstart：<https://github.com/mem0ai/mem0/blob/main/docs/open-source/python-quickstart.mdx>
- Mem0 OSS Configuration：<https://github.com/mem0ai/mem0/blob/main/docs/open-source/configuration.mdx>
- Mem0 pgvector Configuration：<https://github.com/mem0ai/mem0/blob/main/docs/components/vectordbs/dbs/pgvector.mdx>
- mem0ai 2.2.1：<https://pypi.org/project/mem0ai/2.2.1/>
