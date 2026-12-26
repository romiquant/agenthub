# RAG 混合检索技术方案

- 项目：AgentHub
- 模块：`app/rag`
- 状态：Implementation Baseline
- Python：3.12
- 存储：InMemory（测试/单机）/ PostgreSQL + pgvector（`migrations/007_knowledge_base.sql`）

## 1. 目标与范围

提供可被 Agent Runtime 调用的知识库能力：文档入库（切分、Embedding、ACL）、
混合检索（向量 + BM25 词法，RRF 融合，可选 Rerank）、无答案拒答、带引用的
抽取式回答。本模块不调用 LLM 生成答案；`answer()` 只拼检索到的原文句子并标注
引用，生成式回答由上层 Agent 基于 `search()` 结果完成。

设计约束：

- 离线可运行：默认 Embedding 与 Reranker 都是确定性本地实现，无网络、无重依赖，
  测试不依赖外部服务。
- ACL 是存储层谓词，不是检索后过滤：不可见 chunk 不进入候选集，BM25 的 IDF
  也只在可见语料上计算，避免通过词频统计泄漏他人文档的存在。
- 拒答基于绝对相关性而非排名分数（见 §6）。

## 2. 组件

| 文件 | 职责 |
| --- | --- |
| `app/rag/tokenize.py` | 中英文分词：英文词 + 中文单字/bigram，去停用词 |
| `app/rag/embeddings.py` | `EmbeddingProvider` 协议；离线 Hash 与 OpenAI 兼容实现 |
| `app/rag/chunking.py` | 段落感知的切分，长度/overlap 可配 |
| `app/rag/store.py` | `KnowledgeStore` 协议；内存与 PostgreSQL/pgvector 实现、自研 BM25、ACL 谓词 |
| `app/rag/rerank.py` | `Reranker` 协议；离线词法 Reranker 与 Cross-Encoder 适配（callable/HTTP） |
| `app/rag/service.py` | `KnowledgeService`：ingest / delete / search / answer 编排 |

## 3. Embedding

协议：`embed(texts) -> list[list[float]]`（L2 归一化）+ `dimensions`。

- `HashEmbeddingProvider(dimensions=384)`：每个 token（及相邻 token bigram，
  半权重）经 SHAKE-128 哈希为确定性的伪随机稠密向量，按 `1 + ln(tf)` 加权求和
  后归一化。同文本同向量；共享 token 越多余弦越高；无共享 token 时余弦噪声
  约 `1/sqrt(dimensions)`。它只有词面重叠语义，同义词/改写不匹配，只适合测试、
  本地开发与离线演示，不能替代语义 Embedding 模型。
- `OpenAIEmbeddingProvider`：httpx 调用 OpenAI 兼容 `/v1/embeddings`，
  `trust_env=False` 防止代理环境变量劫持携带 API key 的请求；错误信息只包含
  状态码/异常类型，永不包含 key 或响应体。`from_settings(settings)` 读取
  `openai_api_key / embedding_model / embedding_dims`。请求体带 `dimensions`
  参数，适用于 `text-embedding-3-*` 系列。

维度一致性：`KnowledgeService` 构造时校验 store 与 provider 维度一致。
Migration 中 `embedding vector(1536)` 对应默认 `text-embedding-3-small` 与
`Settings.embedding_dims=1536`；离线 Hash 模式默认 384 维用于内存 store，
若要落 PostgreSQL，需把 Hash provider 与 `PostgresKnowledgeStore` 都构造为
1536 维，或 ALTER 列宽。更换 provider/模型/维度后必须全量重嵌——不同来源的
向量即使同维也不可比。

## 4. 入库与切分

`ingest(principal, *, document_id, title, text, visibility="private",
shared_with=(), groups=(), metadata=None)`：

1. 校验非空与 visibility 取值；对 title/text/metadata 做凭证模式检查
   （复用 `app.memory.policy.contains_credential_like_content`），命中直接拒绝，
   不嵌入、不落库。该检查是纵深防御，不能替代入库前的脱敏流程。
2. 切分（`ChunkConfig(max_chars=800, overlap_chars=120)`，按字符计）：先按空行
   分段贪心打包；超长段落按句界（`。！？.!?;；`）拆分；超长句子按
   `max_chars` 窗口硬切、步长 `max_chars - overlap_chars`。相邻打包 chunk
   共享至多 `overlap_chars` 的尾部上下文。每个 chunk 长度不超过 `max_chars`。
3. 以 `title + "\n" + chunk` 做 Embedding（标题参与召回），chunk_id 由
   `(tenant_id, owner_id, document_id, chunk_index)` 哈希确定。
4. 文档身份是 `(tenant_id, owner_id, document_id)`：同一 owner 重复 ingest
   同一 `document_id` 原子替换全部旧 chunk（PostgreSQL 在同一事务内
   DELETE + INSERT）；不同 owner 的同名文档互不影响。

`delete_document(principal, document_id)` 仅 owner 可执行；非 owner 与不存在
统一抛 `DocumentNotFound`，不泄漏文档存在性。

## 5. ACL

可见性谓词（内存与 PostgreSQL 语义一致，跨租户永远不可见）：

| 条件 | 可见 |
| --- | --- |
| `chunk.tenant_id != principal.tenant_id` | 否（无例外） |
| owner 本人 | 是 |
| `visibility="tenant"` | 同租户所有用户 |
| `visibility="shared"` 且用户在 `shared_with` | 是 |
| 文档 `allowed_groups` 与 search 传入的 `groups` 有交集 | 是 |

注意：`allowed_groups` 是**附加授权**而非限制条件——它让持有该 group 的
同租户用户可见，但不会收窄 `tenant` 可见性；`shared_with` 仅在
`visibility="shared"` 时生效。group 的真实性由调用方（Runtime 的身份层）
保证，本模块只做集合交集判断。修改 ACL 需重新 ingest 文档。

## 6. 混合检索、融合与拒答

`search(principal, query, *, limit=5, groups=(), mode="hybrid", rerank=True,
min_score=None)` 返回 `{query, mode, threshold, refused, results}`，每条结果含
`chunk_id, document_id, chunk_index, title, text, score, relevance,
vector_score, lexical_score, citation, metadata`，引用格式 `[document_id#chunk_index]`。

流程：

1. **候选召回**：store 返回向量 Top-N 与词法 Top-N 的并集（N 默认 50），
   均已过 ACL。词法在内存实现为自研 BM25（`k1=1.5, b=0.75`，非负 Robertson
   IDF，分词含中文单字+bigram）；PostgreSQL 实现为预分词文本上的
   `ts_rank`（见 §7）。两种词法分数不可跨后端比较，只用其排名。
2. **相关性门（拒答）**：排名分数永远有第一名，无关 query 也会“命中”，所以
   拒答必须用绝对信号。定义 relevance：
   - `vector` 模式：`max(0, cosine)`
   - `lexical` 模式：query token 在 chunk（标题+正文）中的覆盖率
   - `hybrid` 模式：`max(max(0, cosine), 0.85 * coverage)`
   
   relevance 低于阈值（默认 `0.18`，`min_score` 可覆盖）的候选被丢弃；
   全部丢弃时 `refused=True, results=[]`。默认阈值使无关 query
   （余弦≈0、覆盖率 0）被拒、共享关键词的 query 通过；换语义 Embedding
   模型后应按其余弦分布重新标定。
3. **RRF 融合**（hybrid 模式）：对通过相关性门的候选，按向量排名与词法排名
   计算 Reciprocal Rank Fusion：
   
   `rrf(d) = Σ 1 / (k + rank_i(d))`，`k=60`，仅对 d 出现的排名表求和；
   报告分数为归一化值 `rrf(d) / (2 / (k + 1)) ∈ [0, 1]`，并列时以
   relevance 高者优先。`vector` 模式按余弦排序、报告余弦；`lexical` 模式按
   BM25/ts_rank 排序、报告覆盖率。
4. **Rerank**（默认开启）：对融合结果做第二阶段打分并重排，报告分数改为
   Rerank 分数。默认 `LexicalReranker` 为离线确定性实现：
   `0.65 * coverage + 0.35 * mean(tf/(tf+1))`，加精确短语命中奖励，
   纠正“单个稀有词重复刷高 BM25/向量分”的排序。`CrossEncoderReranker`
   可注入本地模型 callable，或调用外部 HTTP rerank API（Cohere/Jina 响应
   形状，`trust_env=False`，错误不泄漏 key）；本模块不引入模型重依赖。

## 7. PostgreSQL 存储

表 `knowledge_chunks`（migration 007）：tenant/owner/document/chunk_index、
title、text、预分词 `tokenized_text`、生成列 `search_tsv`
（`to_tsvector('simple', tokenized_text)`）、visibility、shared_with /
allowed_groups（`TEXT[]` + GIN）、metadata（JSONB）、`embedding vector(1536)`
（HNSW `vector_cosine_ops` 索引）。

预分词的原因：PostgreSQL 内置配置不切中文；入库时由应用写入含中文
单字+bigram 的 token 串，`'simple'` 配置即可做中文词法召回，无需
zhparser/pg_jieba 扩展。代价是多存一份 token 文本，且分词规则变更后需回填。

候选召回单条 SQL：`visible` CTE 先做 ACL 谓词（tenant + owner/tenant/shared
数组包含/group 数组重叠），`vector_hits` 按 `embedding <=> query` 余弦距离
取 Top-N，`lexical_hits` 按 `ts_rank(search_tsv, to_tsquery('simple', ...))`
取 Top-N（query token 以 `|` 连接，token 只含字母数字/汉字且以参数传入），
最后 LEFT JOIN 取并集。连接可注入 `connection_factory`（如连接池的
`connection` 方法），否则按 DSN 或 `Settings.postgres_*` 新建连接；
psycopg 延迟导入，导入本模块不要求驱动存在。

## 8. 抽取式回答

`answer(principal, query, ...)` 调用 `search`（默认 `limit=3`），对每条结果
挑与 query token 重叠最多的至多 2 句原文，拼为带 `[doc#chunk]` 引用的文本，
并返回 `citations` 列表。拒答时返回明确文本
“知识库中没有找到足够相关的内容，无法回答该问题。”，不编造内容。

## 9. 限制与未验证项

- Hash Embedding 无语义泛化：改写/同义词 query 在离线模式下会被拒答或漏召回；
  生产应使用真实 Embedding 模型并重新标定拒答阈值。
- BM25 在内存实现中对全部可见 chunk 全量打分，适合中小语料；大语料应使用
  PostgreSQL 后端（倒排索引 + HNSW）。HNSW 为近似索引且 ACL 谓词在其外层，
  ACL 极具选择性时可能需要调大候选数 / `ef_search` 才能凑满结果。
- 词法分数跨后端不可比（BM25 vs ts_rank），融合只用排名；relevance 门中的
  覆盖率在两后端一致。
- 切分按字符而非 token 计长；超长无标点文本硬切可能切断词义，靠 overlap 缓解。
- 凭证检查为模式匹配纵深防御，会漏检变形/编码后的秘密。
- PostgreSQL 路径目前由 fake connection 的 SQL 生成单测覆盖（ACL 谓词、
  向量距离、ts_rank、参数顺序、行映射），**尚未做真实 PostgreSQL/pgvector
  集成验证**；上线前需在带 pgvector 的环境跑通 migration 007 与端到端检索，
  并确认 HNSW 索引构建与查询计划。
