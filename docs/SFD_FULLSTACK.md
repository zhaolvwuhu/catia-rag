# SFD Text-to-CAD 全栈使用说明

本文说明在 **测试全链路通过后**，如何同时运行 **SFD Bridge（执行 DSL）**、**FastAPI 后端**、**Vite 前端**，以及各 HTTP 接口与页面功能。

## 1. 架构与端口

| 组件 | 默认地址 | 作用 |
|------|----------|------|
| SFD Bridge | `http://127.0.0.1:8765` | 解析/校验 JSON DSL，Stub 或真实 COM（见环境变量） |
| FastAPI | `http://127.0.0.1:8000` | 手册 RAG、`/api/sfd/*` 编排与 B 路检索 |
| Vite 开发服务器 | `http://127.0.0.1:5173`（以终端输出为准） | 前端 SPA，`/api` 代理到 8000 |

数据流：**浏览器 → Vite → FastAPI →（编排时）Bridge**；手册检索不经过 Bridge。

## 2. 环境变量（`.env` 摘录）

与全链路相关的变量（完整列表见仓库根目录 `.env.example`）：

- `CATIA_HTML_ROOT`、`STORAGE_DIR`、`COLLECTION_NAME`、`EMBED_MODEL`：手册 A 路 ingest/检索。
- `QDRANT_URL`：为空时使用 `storage/qdrant_local`。
- `SFD_CONTEXT_COLLECTION`：B 路集合名，默认 `sfd_active_context`。
- `SFD_BRIDGE_URL`：编排调用 Bridge 的基址，默认 `http://127.0.0.1:8765`。
- `SFD_BRIDGE_TOKEN`：若设置，Bridge 与编排请求需带请求头 `X-SFD-Token`（当前 Web 未传 Token，生产需扩展）。
- `OPENAI_API_KEY`、`OPENAI_API_BASE`、`LLM_MODEL`：`/api/sfd/orchestrate` 生成 DSL 必需。
- `PROFILE_CATALOG_PATH`：Phase 4 型材 CSV；Bridge 启动时也会读取（`python -m catia_rag.sfd.bridge_server`）。
- `SFD_BRIDGE_STUB_COM=1`（默认）：Bridge 不强制 COM；`0` 时 `InitSfdSystem` 会探测 `CATIA.Application`。
- `LLM_JSON_OBJECT_MODE=0`：兼容不支持 `response_format: json_object` 的接口。

## 3. 推荐启动顺序

在项目根目录 `catia-rag/` 下：

**终端 1 — SFD Bridge**

```bash
source .venv/bin/activate
python -m catia_rag.sfd.bridge_server
```

**终端 2 — 后端**

```bash
source .venv/bin/activate
cd /path/to/catia-rag   # 仓库根
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

**终端 3 — 前端**

```bash
cd web && npm install && npm run dev
```

浏览器打开 Vite 提示的本地 URL（一般为 `http://127.0.0.1:5173`）。

生产可 `npm run build` 后仅用 uvicorn 挂载 `web/dist`（见主 `README.md`）。

## 4. B 路：网格上下文入库（可选）

编排与「网格上下文检索」依赖 Qdrant 集合 `sfd_active_context`（与手册集合分离）：

```bash
python -m catia_rag.sfd.context_cli ingest sample_data/export_grid_index.sample.json
```

若未 ingest，`POST /api/sfd/context/search` 可能返回空列表，但不影响手册检索与 Bridge 直连调试。

首次调用 B 路检索时，进程会加载句向量模型，**可能耗时数十秒**（取决于是否已缓存权重）；属正常现象。

## 5. 自动化测试（全链路逻辑）

```bash
./scripts/run_sfd_tests.sh
# 或
python -m pytest tests/test_sfd_*.py -q
```

Phase 0 烟测（需已完成手册 ingest、BM25 缓存可用）：

```bash
python scripts/run_sfd_baseline.py
```

## 6. 前端功能说明

应用顶部有两个 Tab：

### 6.1 「手册检索」

- 调用 `POST /api/query`，模式与 CLI 一致：`dense` / `fusion_cached` / `fusion_qwen` / `answer`。
- 展示引用片段与可选 LLM 回答。

### 6.2 「SFD Text-to-CAD」

1. **网格上下文检索**  
   - 请求：`POST /api/sfd/context/search`，body：`{ "query", "top_k", "entity_group?" }`。  
   - 展示命中 `catia_id`、分数与 `semantic_text`。

2. **Text-to-SFD 编排**  
   - 请求：`POST /api/sfd/orchestrate`，body：`user_query`、`export_json`（可选，ExportGridIndex）、`max_replan`。  
   - 后端行为：并行 **手册检索 + B 路检索** → 组装 Available refs → **LLM 输出 JSON steps** → **`POST {SFD_BRIDGE_URL}/execute`** → 失败时按 `executor_hint` **Re-plan**（最多 `max_replan` 次）。  
   - 页面展示完整 JSON 结果（含 `plan_steps`、`execute`、`diagnostics`）。

## 7. 主要 REST 接口速查

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 后端存活 |
| POST | `/api/query` | 手册 RAG |
| POST | `/api/sfd/context/search` | B 路向量检索 |
| POST | `/api/sfd/orchestrate` | 编排 + Bridge 执行 |
| GET | Bridge `/health` | Bridge 存活 |
| POST | Bridge `/context` | 上传 ExportGridIndex 到 Bridge 内存（解析 Grid id） |
| POST | Bridge `/execute` | 执行 `steps[]` DSL |

### 7.1 `curl` 示例

**Bridge 执行（Stub）**

```bash
curl -s http://127.0.0.1:8765/health
curl -s -X POST http://127.0.0.1:8765/execute \
  -H 'Content-Type: application/json' \
  -d '{"steps":[{"op":"InitSfdSystem","args":{"part_name":"Demo"}}]}'
```

**先向 Bridge 注入上下文再建板（需与 `sample_data` 中 Grid 一致）**

```bash
curl -s -X POST http://127.0.0.1:8765/context \
  -H 'Content-Type: application/json' \
  -d @sample_data/export_grid_index.sample.json

curl -s -X POST http://127.0.0.1:8765/execute \
  -H 'Content-Type: application/json' \
  -d '{"steps":[
    {"op":"InitSfdSystem","args":{"part_name":"Structure_01"}},
    {"op":"CreatePanel","args":{"id":"P1","support":"Grid:Deck_03","material":"Steel_A36","thickness":12,"limits":[]}}
  ]}'
```

## 8. Windows C# Bridge 参考

与 Python Bridge **同契约**的独立进程示例：`sfd_bridge_dotnet/SfdBridge`（`dotnet run`）。生产环境建议在 **CATIA 进程内 Add-in** 中实现同等 HTTP/管道接口。

## 9. 常见问题

- **编排报连接失败**：确认 Bridge 已监听 `SFD_BRIDGE_URL`，防火墙未拦本机回环。  
- **编排报缺 Key**：配置 `OPENAI_API_KEY`。  
- **B 路无结果**：执行第 4 节 ingest；嵌入模型需与 `.env` 一致。  
- **`CreateStiffener` 报 CATALOG_NOT_FOUND`**：设置 `PROFILE_CATALOG_PATH` 指向含 `section_name` 列的 CSV，并重启 Bridge。

更全面的阶段划分与设计背景见项目内 **SFD Text-to-CAD MVP** 计划文档（`.cursor/plans/`，勿与本文混淆为运行手册）。
