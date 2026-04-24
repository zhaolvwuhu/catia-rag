# CATIA RAG / SFD 开发者参考手册

本文档按模块列出**公开 API** 与核心函数：**参数**、**返回值**、**实现要点**（实现方式）。私有辅助函数（以下划线 `_` 开头）仅在与行为强相关时简述。

---

## 1. 模块总览

| 模块 | 职责 |
|------|------|
| `api/main.py` | FastAPI：手册检索、SFD 上下文检索、编排；可选挂载 `web/dist` |
| `catia_rag/config.py` | `.env` 加载、`AppSettings` |
| `catia_rag/pipeline.py` | 嵌入、Qdrant、稠密/BM25/融合/重排/答题引擎 |
| `catia_rag/ingest.py` | 手册 HTML → Qdrant + BM25 + `ingest_manifest.json` |
| `catia_rag/html_parse.py` | HTML → 文本与元数据 |
| `catia_rag/corpus_hash.py` | 语料指纹（MD5） |
| `catia_rag/query_service.py` | 程序化检索/答题（供 HTTP 与测试） |
| `catia_rag/query_cli.py` | CLI 与各检索策略实现 |
| `catia_rag/transforms.py` | Qwen/OpenAI 兼容的英文查询改写 |
| `catia_rag/sfd/*` | Bridge、执行器、编排、B 路入库与检索 |

---

## 2. `catia_rag/config.py`

### `_normalize_hf_cache_paths()`

| 项目 | 说明 |
|------|------|
| **参数** | 无 |
| **返回值** | `None` |
| **实现要点** | 将环境变量 `HF_HOME`、`HF_HUB_CACHE`、`TRANSFORMERS_CACHE` 展开为绝对路径；模块导入时执行一次。 |

### `_strip_hub_endpoint_when_offline()`

| 项目 | 说明 |
|------|------|
| **参数** | 无 |
| **返回值** | `None` |
| **实现要点** | 若 `HF_HUB_OFFLINE` 或 `EMBED_LOCAL_FILES_ONLY` 为真，从环境中 `pop` 掉 `HF_ENDPOINT`、`HUGGINGFACE_HUB_ENDPOINT`，避免离线仍访问自定义 Hub。 |

### `AppSettings`（dataclass）

| 项目 | 说明 |
|------|------|
| **字段** | 见类内 docstring：`catia_html_root`、`qdrant_*`、`collection_name`、`embed_model`、`rerank_model`、`storage_dir`、OpenAI 兼容 API 字段、`sfd_*`、`profile_catalog_path` 等。 |
| **实现要点** | `frozen=True`，不可变配置快照。 |

### `AppSettings.from_env() -> AppSettings`

| 项目 | 说明 |
|------|------|
| **参数** | 无（读取 `os.environ`） |
| **返回值** | `AppSettings` |
| **实现要点** | `load_dotenv` 已在模块级执行；路径类字段 `expanduser().resolve()`；`SFD_BRIDGE_URL` 去尾部 `/`。 |

---

## 3. `catia_rag/pipeline.py`

### `_sentence_transformer_local_files_only() -> bool`

| 项目 | 说明 |
|------|------|
| **参数** | 无 |
| **返回值** | 是否仅本地文件加载句向量/交叉编码器 |
| **实现要点** | 读 `HF_HUB_OFFLINE`、`EMBED_LOCAL_FILES_ONLY` 真值。 |

### `_hub_snapshots_root(repo_id: str) -> Path`

| 项目 | 说明 |
|------|------|
| **参数** | `repo_id`：如 `BAAI/bge-m3` |
| **返回值** | `HF_HUB_CACHE/models--org--name/snapshots` |
| **实现要点** | 将 `/` 替换为 `--` 拼缓存目录。 |

### `_resolved_local_model_dir(model_name_or_id: str) -> str | None`

| 项目 | 说明 |
|------|------|
| **参数** | Hub id 或本地目录 |
| **返回值** | 含 `config.json` 的快照目录绝对路径，或 `None` |
| **实现要点** | 优先本地目录；再扫 `snapshots/*/config.json`；否则 `try_to_load_from_cache` 且路径中含 `snapshots` 时截取到 revision 目录。避免仅用 blob 父目录。 |

### `_has_local_hf_snapshot(model_name_or_id: str) -> bool`

| 项目 | 说明 |
|------|------|
| **参数** | 同上 |
| **返回值** | `_resolved_local_model_dir` 非空则为真 |
| **实现要点** | 包装调用。 |

### `_offline_hub_load_context()`

| 项目 | 说明 |
|------|------|
| **参数** | 无（上下文管理器） |
| **返回值** | `yield None` |
| **实现要点** | 临时移除 `HF_ENDPOINT` 等，设 `HF_HUB_OFFLINE=1`，`finally` 恢复环境。 |

### `resolve_retrieval_settings(settings: AppSettings) -> AppSettings`

| 项目 | 说明 |
|------|------|
| **参数** | `settings` |
| **返回值** | 可能与 manifest 对齐后的 `AppSettings`（`dataclasses.replace`） |
| **实现要点** | 读 `storage_dir/ingest_manifest.json` 中 `embed_model`，若与当前不一致则替换并打日志，避免向量维度不匹配。 |

### `build_embed_model(settings: AppSettings) -> HuggingFaceEmbedding`

| 项目 | 说明 |
|------|------|
| **参数** | `settings` |
| **返回值** | LlamaIndex `HuggingFaceEmbedding` |
| **实现要点** | 离线标志或本地缓存命中时 `local_files_only=True`，解析本地快照路径为 `model_name`，在 `_offline_hub_load_context` 内构造，减少 Hub/DNS 调用。 |

### `build_qdrant_client(settings: AppSettings) -> QdrantClient`

| 项目 | 说明 |
|------|------|
| **参数** | `settings` |
| **返回值** | `QdrantClient` |
| **实现要点** | 有 `qdrant_url` 用 URL+可选 `api_key`；否则本地 `path=qdrant_local_path`。 |

### `build_vector_store(settings, client) -> QdrantVectorStore`

| 项目 | 说明 |
|------|------|
| **参数** | `settings`、`client` |
| **返回值** | `QdrantVectorStore` |
| **实现要点** | `collection_name=settings.collection_name`。 |

### `reciprocal_rank_fusion(result_lists, *, k=60) -> List[NodeWithScore]`

| 项目 | 说明 |
|------|------|
| **参数** | 多路检索结果列表；`k` 为 RRF 常数 |
| **返回值** | 融合排序后的节点列表，`score` 为 RRF 分 |
| **实现要点** | 按 rank 贡献 `1/(rank+k)` 聚合同 `node.hash`。 |

### `build_dense_retriever(index, *, similarity_top_k=20)`

| 项目 | 说明 |
|------|------|
| **参数** | `VectorStoreIndex`、top_k |
| **返回值** | `VectorIndexRetriever` |
| **实现要点** | `index.as_retriever(...)`。 |

### `build_bm25_retriever(nodes, *, similarity_top_k=20) -> BM25Retriever`

| 项目 | 说明 |
|------|------|
| **参数** | 节点序列、top_k |
| **返回值** | `BM25Retriever`（`language="en"`） |
| **实现要点** | 与 ingest 使用相同节点集合以保证一致。 |

### `build_fusion_retriever(dense, bm25, *, similarity_top_k=50) -> QueryFusionRetriever`

| 项目 | 说明 |
|------|------|
| **参数** | 稠密与 BM25 检索器、融合截断长度 |
| **返回值** | `QueryFusionRetriever`，`RECIPROCAL_RANK` |
| **实现要点** | `num_queries=1`，`llm=MockLLM()` 避免无 key 时融合器依赖 LLM。 |

### `build_reranker(settings, *, top_n=8) -> SentenceTransformerRerank`

| 项目 | 说明 |
|------|------|
| **参数** | `settings`、`top_n` |
| **返回值** | 交叉编码器重排器 |
| **实现要点** | `model=settings.rerank_model`，`trust_remote_code=True`；离线依赖 HF 缓存。 |

### `rerank_nodes(reranker, query_bundle, nodes) -> List[NodeWithScore]`

| 项目 | 说明 |
|------|------|
| **参数** | 重排器、查询 bundle、候选节点 |
| **返回值** | 重排后节点 |
| **实现要点** | `reranker.postprocess_nodes`。 |

### `load_index_from_qdrant(settings) -> VectorStoreIndex`

| 项目 | 说明 |
|------|------|
| **参数** | `settings` |
| **返回值** | `VectorStoreIndex.from_vector_store` |
| **实现要点** | 先 `resolve_retrieval_settings`，再 `build_embed_model` 与 vector store。 |

### `load_bm25_from_cache(path: str) -> BM25Retriever`

| 项目 | 说明 |
|------|------|
| **参数** | 持久化目录 |
| **返回值** | `BM25Retriever.from_persist_dir` |
| **实现要点** | 与 manifest fingerprint 目录对应。 |

### `apply_bm25_top_k(bm25, k: int) -> None`

| 项目 | 说明 |
|------|------|
| **参数** | BM25 实例、期望 k |
| **返回值** | `None`（原地修改 `similarity_top_k`） |
| **实现要点** | `k` 不得超过语料文档数（bm25s 约束），否则降级并告警。 |

### `build_answer_engine(retriever, settings) -> RetrieverQueryEngine`

| 项目 | 说明 |
|------|------|
| **参数** | 最终检索器、`settings` |
| **返回值** | `RetrieverQueryEngine` |
| **实现要点** | LlamaIndex `OpenAI`（`api_base` 兼容多厂商），中文 QA 模板 `_CATIA_ZH_ANSWER_TEMPLATE`，`response_mode="compact"`。 |

### `apply_query_transform(transform, query_str: str) -> QueryBundle`

| 项目 | 说明 |
|------|------|
| **参数** | 变换器、原始查询串 |
| **返回值** | `QueryBundle` |
| **实现要点** | 直接 `transform(query_str)`。 |

---

## 4. `catia_rag/ingest.py`

### `load_manifest(settings) -> Dict[str, Any] | None`

| 项目 | 说明 |
|------|------|
| **参数** | `settings` |
| **返回值** | JSON 字典或缺失时 `None` |
| **实现要点** | 读 `storage_dir/ingest_manifest.json`。 |

### `save_manifest(settings, payload: Dict) -> None`

| 项目 | 说明 |
|------|------|
| **参数** | `settings`、manifest 内容 |
| **返回值** | 无 |
| **实现要点** | 确保 `storage_dir` 存在后写入 JSON。 |

### `documents_from_paths(root, paths) -> List[Document]`

| 项目 | 说明 |
|------|------|
| **参数** | 语料根、HTML 路径列表 |
| **返回值** | LlamaIndex `Document` 列表 |
| **实现要点** | 调用 `html_file_to_text_and_meta`，跳过空文本。 |

### `run_ingest(settings, *, paths, force=False, skip_if_same=False, subset_system=False, max_files=None) -> Tuple[str, int]`

| 项目 | 说明 |
|------|------|
| **参数** | 见 docstring：`paths` 必填；`force` 删集合重建；`skip_if_same` 指纹一致则跳过 |
| **返回值** | `(fingerprint_hex, node_count)` |
| **实现要点** | `compute_corpus_fingerprint`；`VectorStoreIndex` 写入 Qdrant；BM25 `persist` 到 `bm25_{fp}`；写 manifest（含 `embed_dim`、`embed_model`）。 |

### `main(argv) -> None`

| 项目 | 说明 |
|------|------|
| **参数** | CLI 参数列表 |
| **返回值** | 无 |
| **实现要点** | `--dry-run` 只算指纹；否则 `collect_paths_for_subset` + `run_ingest`。 |

---

## 5. `catia_rag/html_parse.py`（公开函数）

### `html_file_to_text_and_meta(path, root) -> Tuple[str, Dict[str, Any]]`

| 项目 | 说明 |
|------|------|
| **参数** | HTML 文件路径、语料根（用于相对 `source_path`） |
| **返回值** | `(text, metadata)`，`metadata` 含 `source_path`、`framework`、`doc_kind`、`page_title` |
| **实现要点** | `iso-8859-1` 解码；`activateLink` 脚本替换为类型名；BeautifulSoup 解析；表格转伪文本；API 页抽取方法签名块。 |

### `collect_paths_for_subset(root, *, subset_system=False, max_files=None, extra_rel_paths=None) -> List[Path]`

| 项目 | 说明 |
|------|------|
| **参数** | 根目录；`subset_system` 仅 System/SystemTS；`max_files` 截断；额外相对路径 |
| **返回值** | 去重排序后的绝对路径 |
| **实现要点** | `rglob` 收集 `.htm`/`.html`。 |

---

## 6. `catia_rag/corpus_hash.py`

### `iter_html_files(root: Path) -> List[Path]`

| 项目 | 说明 |
|------|------|
| **参数** | 根目录 |
| **返回值** | 排序后的 HTML 路径列表 |
| **实现要点** | `rglob` 两种扩展名。 |

### `compute_corpus_fingerprint(root, files) -> str`

| 项目 | 说明 |
|------|------|
| **参数** | 根、`Iterable[Path]` |
| **返回值** | 32 位十六进制 MD5 |
| **实现要点** | 对每个文件：相对路径 UTF-8 + `\0` + 文件字节累加进 MD5。 |

---

## 7. `catia_rag/query_service.py`

### `QueryServiceError`

| 项目 | 说明 |
|------|------|
| **说明** | 配置或语料缺失时抛出（如无 manifest、无 BM25）。 |

### `_bm25_cache_dir(settings) -> str`

| 项目 | 说明 |
|------|------|
| **参数** | `settings` |
| **返回值** | BM25 目录绝对路径字符串 |
| **实现要点** | 从 manifest 读 `fingerprint`，路径 `storage_dir/bm25_{fp}`。 |

### `nodes_to_chunks(nodes, *, limit) -> List[Dict[str, Any]]`

| 项目 | 说明 |
|------|------|
| **参数** | 打分节点、条数上限 |
| **返回值** | `score`、`source_path`、`text`、`preview` |
| **实现要点** | 预览截断 2000 字符。 |

### `QueryResult`（dataclass）

| 字段 | `chunks`、`mode`、`rewrite`（可选） |

### `run_retrieval(settings, *, mode, query, top_k=8, ...) -> QueryResult`

| 项目 | 说明 |
|------|------|
| **参数** | `mode`: `dense` \| `fusion_cached` \| `fusion_qwen`（`answer` 不可用）；`fusion_qwen` 需 API key；`dual_dense`、`fusion_qwen_both_en`、`hyde` 等见源码 |
| **返回值** | `QueryResult` |
| **实现要点** | 分支调用 `query_cli.retrieve_*`；`hyde` 时追加 HyDE 分支并再 rerank。 |

### `run_answer(settings, *, query, per_channel_k=20, fusion_top_k=50) -> str`

| 项目 | 说明 |
|------|------|
| **参数** | `settings`、用户问题、通道深度 |
| **返回值** | 模型生成的中文回答字符串 |
| **实现要点** | 融合检索 + `build_answer_engine(...).query(query)`。 |

---

## 8. `catia_rag/query_cli.py`

### `retrieve_dense(settings, query, *, top_k=8) -> List[NodeWithScore]`

| 项目 | 说明 |
|------|------|
| **实现要点** | `load_index_from_qdrant` + 稠密检索。 |

### `retrieve_hybrid_cached(settings, query, *, per_channel_k=20, fusion_top_k=50, rerank_top_n=8, rerank_query=None)`

| 项目 | 说明 |
|------|------|
| **实现要点** | 稠密 + 磁盘 BM25 + `QueryFusionRetriever` RRF + cross-encoder rerank。 |

### `retrieve_hybrid_dense_sparse_split(settings, q_dense, q_sparse, *, ...)`

| 项目 | 说明 |
|------|------|
| **实现要点** | 两路分别检索后 `reciprocal_rank_fusion`，再 rerank。 |

### `retrieve_dual_dense_bm25(settings, q_zh, q_en, *, ...)`

| 项目 | 说明 |
|------|------|
| **实现要点** | 三路 RRF：dense(zh)、dense(en)、BM25(en)，rerank 用 `q_en`。 |

### `retrieve_with_hyde_branch(settings, query, base_nodes, *, per_channel_k=20)`

| 项目 | 说明 |
|------|------|
| **实现要点** | `HyDEQueryTransform` 生成假设文档，再稠密检索，与 `base_nodes` RRF。 |

### `main(argv) -> None`

| 项目 | 说明 |
|------|------|
| **实现要点** | argparse：`--mode` 等，打印或运行各模式（见文件后部）。 |

---

## 9. `catia_rag/transforms.py`

### `QwenJsonEnQueryTransform`

| 项目 | 说明 |
|------|------|
| **方法** | `_run(query_bundle, metadata) -> QueryBundle` |
| **实现要点** | LLM 输出仅 JSON `{"q_en":"..."}`；失败则返回原 bundle，不用正则抽英文。 |

### `_strip_json_fence(text) -> str` / `_coerce_llm_json_object(text) -> str`

| 项目 | 说明 |
|------|------|
| **实现要点** | 去 markdown 围栏；从大段文本中截取首尾 `{` `}` 子串。 |

### `build_qwen_llm(settings) -> LLM`

| 项目 | 说明 |
|------|------|
| **参数** | `AppSettings` |
| **返回值** | LlamaIndex 兼容 OpenAI 的 LLM |
| **实现要点** | 委托 `catia_rag.llm_openai_compat.build_llama_openai_llm`。 |

---

## 10. `catia_rag/sfd/models.py`（Pydantic）

| 类型 | 字段摘要 |
|------|----------|
| `Step` | `op: str`、`args: dict` |
| `ExecuteRequest` | `trace_id`、`run_id`、`steps: list[Step]` |
| `StepResult` | `step_index`、`ok`、`op`、`executor_hint`、`message`、`echo` |
| `ExecuteResponse` | `ok`、`trace_id`、`catia_connected`、`results`、`error_code`、`message` |

---

## 11. `catia_rag/sfd/catalog.py`

### `load_profile_catalog(path: Path) -> Set[str]`

| 项目 | 说明 |
|------|------|
| **参数** | CSV 路径 |
| **返回值** | `section_name` 列非空值的集合 |
| **实现要点** | `csv.DictReader`，列名大小写不敏感；无列则空集。 |

---

## 12. `catia_rag/sfd/executor.py`

### `probe_catia_com() -> bool`

| 项目 | 说明 |
|------|------|
| **参数** | 无 |
| **返回值** | 是否探测到 CATIA COM |
| **实现要点** | `SFD_SIMULATE_CATIA_CONNECTED=1` 为真则 True；非 Windows False；Windows 尝试 `GetObject(..., "CATIA.Application")`。 |

### `SfdExecutor`

| 方法 | 参数 | 返回值 | 实现要点 |
|------|------|--------|----------|
| `__init__` | `stub_com=True`、`profile_catalog_path=None` | — | 加载型材目录白名单；内部 grid/panel 集合。 |
| `set_grid_context` | `export_obj: dict` | `None` | 从 `grid_dictionary`、`semantic_aliases` 收集合法 `Grid:` id。 |
| `load_context_json` | `path: Path` | `None` | 读 JSON 后 `set_grid_context`。 |
| `grid_id_count` | — | `int` | 当前上下文 id 数量。 |
| `execute` | `req: ExecuteRequest` | `ExecuteResponse` | 顺序执行 `KNOWN_OPS`；校验 grid 引用、型材目录；失败返回 `StepResult` 带 `executor_hint`。 |

---

## 13. `catia_rag/sfd/bridge_server.py`

### `create_bridge_app(*, token="", stub_com=True, profile_catalog_path=None) -> FastAPI`

| 项目 | 说明 |
|------|------|
| **参数** | 可选共享密钥、COM stub、型材 CSV |
| **返回值** | FastAPI 应用 |
| **实现要点** | 后台线程串行执行 `executor`；路由 `GET /health`、`POST /context`（body 为 ExportGridIndex）、`POST /execute`（body 为 `ExecuteRequest`）；Header `X-SFD-Token` 校验。 |

### `main()`（`python -m catia_rag.sfd.bridge_server`）

| 项目 | 说明 |
|------|------|
| **环境** | `SFD_BRIDGE_BIND`（默认 `127.0.0.1`）、`SFD_BRIDGE_PORT`（默认 `8765`）等 |
| **实现要点** | `uvicorn.run(app, host=..., port=...)`。 |

---

## 14. `catia_rag/sfd/context_ingest.py`

### `iter_grid_points(export_obj: dict) -> Iterator[dict]`

| 项目 | 说明 |
|------|------|
| **参数** | ExportGridIndex 根对象 |
| **返回值** | 每条含 `catia_id`、`entity_group`、`coordinate`、`semantic_text`、`session_meta_json` |
| **实现要点** | 遍历 `grid_dictionary`；无 `semantic_text` 时生成默认描述句。 |

### `ingest_grid_export(settings, json_path: Path, *, recreate_collection=False) -> int`

| 项目 | 说明 |
|------|------|
| **参数** | 配置、JSON 路径、是否删集合重建 |
| **返回值** | 写入点数 |
| **实现要点** | `build_embed_model` 探针向量维；`create_collection` 余弦；逐条嵌入 `semantic_text` 后 `upsert`。 |

---

## 15. `catia_rag/sfd/context_query.py`

### `search_sfd_context(settings, query, *, top_k=8, entity_group=None) -> list[dict]`

| 项目 | 说明 |
|------|------|
| **参数** | 配置、查询文本、top_k、可选 Qdrant 过滤字段 |
| **返回值** | `score`、`catia_id`、`entity_group`、`semantic_text`、`coordinate`、`session_meta_json` |
| **实现要点** | `build_embed_model` 向量化；集合不存在则告警并返回 `[]`。 |

### `resolve_alias_from_export(export_obj, phrase: str) -> Optional[str]`

| 项目 | 说明 |
|------|------|
| **参数** | 内存中的 ExportGridIndex、`phrase` |
| **返回值** | 命中别名时的 `catia_id`，否则 `None` |
| **实现要点** | 精确键查找 `semantic_aliases`。 |

---

## 16. `catia_rag/sfd/context_cli.py`

### `main(argv) -> None`

| 子命令 `ingest` | 参数：`json_path`、`--recreate` |
| **实现要点** | `ingest_grid_export` 后打印点数。 |

---

## 17. `catia_rag/sfd/orchestrator.py`

### `classify_executor_hint(hint: Optional[str]) -> str`

| 项目 | 说明 |
|------|------|
| **返回值** | `retryable` \| `transient` \| `fatal` |
| **实现要点** | 映射 `INVALID_REFERENCE`、`CATALOG_NOT_FOUND` 等为可重试。 |

### `OrchestratorResult`（dataclass）

| 字段 | `user_query`、`manual_chunks`、`context_hits`、`available_refs`、`plan_steps`、`execute`、`replan_attempts`、`diagnostics` |

### `build_available_refs(export_obj, context_hits, *, max_refs=64) -> list[str]`

| 项目 | 说明 |
|------|------|
| **实现要点** | 合并别名目标、`grid_dictionary` 中 id、向量命中 id，去重截断。 |

### `_llm_plan_json(settings, *, user_query, manual_chunks, available_refs, extra_system="") -> list[dict]`

| 项目 | 说明 |
|------|------|
| **返回值** | `[{"op","args"}, ...]` |
| **实现要点** | `httpx` POST `openai_api_base/chat/completions`；可选 `response_format json_object`；解析 `steps`。 |

### `run_sfd_orchestration(settings, *, user_query, export_obj=None, context_query=None, max_replan=3, plan_fn=None) -> OrchestratorResult`

| 项目 | 说明 |
|------|------|
| **实现要点** | `fusion_cached` 手册检索 + `search_sfd_context`；`build_available_refs`；默认 `_llm_plan_json`；循环 POST `SFD_BRIDGE_URL/execute`；失败且 `retryable` 时带诊断重问 LLM（Re-plan）。 |

### `strip_grid_ids_from_text(text, allowed: set[str]) -> list[str]`

| 项目 | 说明 |
|------|------|
| **返回值** | 文本中不在 `allowed` 的 `Grid:...` 令牌 |
| **实现要点** | 正则 `Grid:[^\s\"']+`。 |

---

## 18. `api/main.py`

### `create_app() -> FastAPI`

| 项目 | 说明 |
|------|------|
| **实现要点** | CORS 全开；注册路由；若存在 `web/dist` 则 `mount("/", StaticFiles(html=True))`（API 路由先注册，优先匹配 `/api/*`）。 |

### HTTP 路由摘要

| 方法路径 | 请求体模型 | 响应 | 实现要点 |
|----------|------------|------|----------|
| `GET /api/health` | — | `{"status":"ok"}` | 存活探测 |
| `POST /api/query` | `QueryRequest` | `QueryResponse` | 委托 `run_retrieval` / `run_answer` |
| `POST /api/sfd/context/search` | `SfdContextSearchRequest` | `{"hits": [...]}` | `search_sfd_context` |
| `POST /api/sfd/orchestrate` | `SfdOrchestrateRequest` | `SfdOrchestrateResponse` | `run_sfd_orchestration`；`RuntimeError`→400 |

### Pydantic 请求/响应字段

- **`QueryRequest`**：`query`、`mode`、`top_k`、`per_channel_k`、`fusion_top_k`、`dual_dense`、`fusion_qwen_both_en`、`hyde`
- **`QueryResponse`**：`chunks`、`mode`、`answer`、`rewrite`
- **`SfdContextSearchRequest`**：`query`、`top_k`、`entity_group`
- **`SfdOrchestrateRequest`**：`user_query`、`export_json`、`context_query`、`max_replan`
- **`SfdOrchestrateResponse`**：与 `OrchestratorResult` 对外字段一致

---

## 19. 相关脚本（摘要）

| 脚本 | 作用 |
|------|------|
| `scripts/run_api.sh` | 在仓库根执行 `uvicorn api.main:app --host 0.0.0.0 --port 8000` |
| `scripts/download_hf_models.py` | 下载嵌入/重排模型到 HF 缓存（支持镜像开关） |

更细的命令行参数以各文件 `argparse` 为准。

---

*文档版本与仓库代码同步；若签名变更请以源码为准。*
