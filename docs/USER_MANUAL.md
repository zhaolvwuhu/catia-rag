# CATIA RAG / SFD Text-to-CAD 使用手册

本文面向**运维与最终用户**：说明**输入**、**输出**与**操作步骤**。开发者接口级说明见 [DEVELOPER_REFERENCE.md](./DEVELOPER_REFERENCE.md)。

---

## 1. 系统能做什么

| 能力 | 说明 |
|------|------|
| **手册检索（A 路）** | 对离线 CATIA HTML 帮助做向量+BM25 混合检索，可选 LLM 中文回答 |
| **网格上下文检索（B 路）** | 对 ExportGridIndex 导出的网格语义做向量检索（独立 Qdrant 集合） |
| **Text-to-SFD 编排** | 结合手册片段 + 上下文 + LLM 生成 DSL 步骤，经 Bridge 执行（Stub 或真实 COM） |

---

## 2. 环境准备（输入：配置文件）

### 2.1 必填与常用变量

在仓库根目录复制并编辑 `.env`（可参考 `.env.example`）：

| 变量 | 输入（含义） | 影响输出 |
|------|----------------|----------|
| `CATIA_HTML_ROOT` | 解压后的帮助根目录（含 `English/` 或 `generated/` 等） | 入库与检索语料范围 |
| `STORAGE_DIR` | 存储目录 | `ingest_manifest.json`、BM25 缓存、`qdrant_local` 等 |
| `COLLECTION_NAME` | 手册向量集合名 | Qdrant 中 A 路集合 |
| `EMBED_MODEL` | HuggingFace 句向量模型 id | 向量维度；须与已 ingest 的 manifest 一致（或重建 ingest） |
| `QDRANT_URL` | 空=本地嵌入式 DB；非空=远程 Qdrant URL | 向量库存储位置 |
| `OPENAI_API_BASE` / `OPENAI_API_KEY` / `LLM_MODEL` | OpenAI 兼容 API | `fusion_qwen`、`answer`、编排、HyDE 等 |
| `SFD_CONTEXT_COLLECTION` | B 路集合名 | 默认 `sfd_active_context` |
| `SFD_BRIDGE_URL` | Bridge 基址，无尾斜杠 | 默认 `http://127.0.0.1:8765` |
| `HF_HOME` / `HF_HUB_CACHE` | 模型缓存目录 | 大模型权重磁盘位置；**须与下载脚本一致** |

### 2.2 离线嵌入（可选）

若服务器无法访问 Hugging Face 镜像：

- 设置 `HF_HUB_OFFLINE=1` 或 `EMBED_LOCAL_FILES_ONLY=1`
- 建议注释无法解析的 `HF_ENDPOINT`
- 事先用 `scripts/download_hf_models.py` 或项目内 shell 脚本把权重拉到 `HF_HOME`

---

## 3. 操作步骤：首次数据准备

### 3.1 手册入库（A 路）

**输入：**

- 已配置 `CATIA_HTML_ROOT`、`STORAGE_DIR`、`EMBED_MODEL` 等
- 磁盘上有目标 HTML 语料

**操作：**

```bash
cd /path/to/catia-rag
source .venv/bin/activate
python -m catia_rag.ingest --subset-system --force
```

（`--subset-system`：仅 System 相关子集，适合 MVP；全量可去掉该参数。）

**输出：**

- Qdrant 集合 `COLLECTION_NAME` 中的向量点
- `STORAGE_DIR/bm25_<指纹>/` BM25 索引目录
- `STORAGE_DIR/ingest_manifest.json`（含 `fingerprint`、`embed_model`、`embed_dim`、`num_nodes`）

**成功判据：** 命令结束无异常；manifest 文件存在。

### 3.2 网格上下文入库（B 路，可选）

**输入：**

- ExportGridIndex JSON 文件（结构见 `sample_data/export_grid_index.sample.json`）

**操作：**

```bash
python -m catia_rag.sfd.context_cli ingest path/to/export.json
# 或重建集合：
python -m catia_rag.sfd.context_cli ingest path/to/export.json --recreate
```

**输出：**

- 终端打印：`Ingested N points into sfd_active_context`（集合名以 `.env` 为准）
- Qdrant 中可向量检索网格条目

**未做 B 路时：** `POST /api/sfd/context/search` 仍返回 200，但 `hits` 可能为空（日志会提示集合不存在）。

---

## 4. 操作步骤：启动服务

### 4.1 SFD Bridge（编排执行必需）

**输入：** 与 Bridge 相关的 `.env`（`SFD_BRIDGE_TOKEN`、`PROFILE_CATALOG_PATH`、`SFD_BRIDGE_STUB_COM` 等）

**操作：**

```bash
cd /path/to/catia-rag
source .venv/bin/activate
python -m catia_rag.sfd.bridge_server
```

**输出：** 默认监听 `http://127.0.0.1:8765`

**探测：**

```bash
curl -s http://127.0.0.1:8765/health
```

期望 JSON 中含 `"status":"ok"`。

### 4.2 FastAPI 后端

**操作（须在仓库根）：**

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
# 或使用：
./scripts/run_api.sh
```

**输出：**

- API：`http://<主机>:8000/api/...`
- 若已执行 `cd web && npm run build`：浏览器可访问 `http://<主机>:8000/` 打开前端 SPA

**探测：**

```bash
curl -s http://127.0.0.1:8000/api/health
```

### 4.3 前端开发模式（可选）

**操作：**

```bash
cd web && npm install && npm run dev
```

**输入/输出：**

- 默认 `http://0.0.0.0:5173`（以终端为准）
- 浏览器请求 `/api` 由 Vite **代理**到本机 `127.0.0.1:8000`

远程访问时需在 `vite.config.ts` 中配置 `host: '0.0.0.0'`（若尚未配置）。

---

## 5. Web 界面操作说明

打开打包后的站点根路径或 Vite 地址，顶部有两个 Tab。

### 5.1 「手册检索」

| 步骤 | 操作 |
|------|------|
| 1 | 在查询框输入中文或英文问题 |
| 2 | 选择模式（与 API `mode` 对应：`dense` / `fusion_cached` / `fusion_qwen` / `answer`） |
| 3 | 提交检索 |

**输出：**

- 引用片段列表：`score`、`source_path`、`text`/`preview`
- `answer` 模式额外返回合成回答字符串

### 5.2 「SFD Text-to-CAD」

| 区域 | 输入 | 输出 |
|------|------|------|
| 网格上下文检索 | 查询语句、可选 `entity_group`（若前端未暴露则仅用 API） | 命中列表：`catia_id`、分数、`semantic_text` 等 |
| 编排 | 自然语言目标、可选内联 ExportGridIndex JSON、`max_replan` | 手册片段、上下文命中、LLM 步骤、Bridge `execute` 结果、诊断信息 |

**依赖：** `OPENAI_API_KEY`、Bridge 已启动；首次向量加载可能较慢。

---

## 6. HTTP API：输入 / 输出速查

### 6.1 `GET /api/health`

| 项目 | 内容 |
|------|------|
| **输入** | 无 body |
| **输出** | `{"status":"ok"}` |

### 6.2 `POST /api/query`

**输入（JSON）：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `query` | string | 必填，用户问题 |
| `mode` | string | `dense` \| `fusion_cached` \| `fusion_qwen` \| `answer` |
| `top_k` | int | 返回条数上限（检索模式） |
| `per_channel_k` | int | 各通道深度 |
| `fusion_top_k` | int | 融合池大小 |
| `dual_dense` | bool | 仅 `fusion_qwen`：三路稠密+BM25 |
| `fusion_qwen_both_en` | bool | 仅 `fusion_qwen`：BM25 也用英文查询 |
| `hyde` | bool | 是否追加 HyDE 分支 |

**输出（JSON）：**

| 字段 | 说明 |
|------|------|
| `chunks` | `{score, source_path, text, preview}[]`；`answer` 模式可为空列表 |
| `mode` | 实际模式 |
| `answer` | 仅 `answer` 模式有长文本 |
| `rewrite` | 如 `{"q_en":"..."}`（`fusion_qwen` 成功改写时） |

**错误：** HTTP 400，`detail` 为可读错误信息（缺 key、缺 manifest 等）。

### 6.3 `POST /api/sfd/context/search`

**输入：**

| 字段 | 类型 |
|------|------|
| `query` | string，必填 |
| `top_k` | int，默认 8 |
| `entity_group` | string，可选，Qdrant 过滤 |

**输出：**

```json
{ "hits": [ { "score", "catia_id", "entity_group", "semantic_text", "coordinate", "session_meta_json" } ] }
```

### 6.4 `POST /api/sfd/orchestrate`

**输入：**

| 字段 | 类型 |
|------|------|
| `user_query` | string，必填 |
| `export_json` | object，可选，ExportGridIndex |
| `context_query` | string，可选，默认等于 `user_query` |
| `max_replan` | int，0–10 |

**输出：**

| 字段 | 说明 |
|------|------|
| `user_query` | 回显 |
| `available_refs` | 供 LLM 约束的 Grid id 列表 |
| `plan_steps` | `{op, args}[]` |
| `manual_chunks` | 手册检索片段 |
| `context_hits` | B 路命中 |
| `execute` | Bridge 返回体（字典）或 `null` |
| `replan_attempts` | 重规划次数 |
| `diagnostics` | 字符串诊断列表 |

**错误：** HTTP 400（如编排内部 `RuntimeError`）。

### 6.5 `curl` 示例

手册检索：

```bash
curl -s -X POST http://127.0.0.1:8000/api/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"如何创建草图","mode":"fusion_cached","top_k":5}'
```

网格上下文：

```bash
curl -s -X POST http://127.0.0.1:8000/api/sfd/context/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"10号肋位甲板","top_k":8}'
```

---

## 7. 验证与测试（可选）

```bash
./scripts/run_sfd_tests.sh
# 或
python -m pytest tests/test_sfd_*.py -q
```

---

## 8. 常见问题

| 现象 | 可能原因 | 建议 |
|------|----------|------|
| `No module named 'api'` | 未在仓库根启动 uvicorn | `cd catia-rag` 后再启动 |
| 检索报缺 manifest / BM25 | 未 ingest 或路径错误 | 执行 3.1，检查 `STORAGE_DIR` |
| 向量维度错误 | `EMBED_MODEL` 与 ingest 不一致 | 对齐 `.env` 与 manifest，或 `--force` 重建 |
| 嵌入加载连 Hub 失败 | DNS/镜像/代理 | 使用本地缓存 + 离线环境变量，见 2.2 |
| `sfd_active_context` 不存在 | 未做 B 路 ingest | 执行 3.2 |
| 编排失败 / 无 execute | 未配置 API Key 或 Bridge 未起 | 检查 `.env` 与 4.1 |
| 远程打不开页面 | 只监听了 127.0.0.1 | 使用 `--host 0.0.0.0`，云安全组放行端口 |

---

*更完整的全栈说明可参考 [SFD_FULLSTACK.md](./SFD_FULLSTACK.md)。*
