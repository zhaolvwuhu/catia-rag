# CATIA RAG (MVP)

Offline help ingestion and hybrid retrieval (Qdrant dense + in-memory BM25 + optional rerank and Qwen query rewrite).

## Setup

### GPU (NVIDIA, optional — faster for larger embedding / reranker models)

Requires a recent driver (your machine: **RTX 4090**, driver **575.x** is fine). Uses **PyTorch CUDA 12.4** wheels (~3GB+ download).

```bash
cd /home/lz/catia-rag
chmod +x scripts/install_gpu_env.sh
# If /tmp is tight during pip unpack:
export TMPDIR="$(pwd)/.pip-tmp"
mkdir -p "$TMPDIR"
./scripts/install_gpu_env.sh
```

Manual equivalent:

```bash
source .venv/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### CPU-only (smaller download)

```bash
chmod +x scripts/install_cpu_env.sh
./scripts/install_cpu_env.sh
```

### Config

```bash
cp .env.example .env
# Edit .env: CATIA_HTML_ROOT, QDRANT_URL, keys if using Qwen
```

### 一键跑通 MVP（默认轻量嵌入）

`scripts/run_mvp_once.sh` 与 `.env.example` 默认 **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** 与 **`cross-encoder/ms-marco-MiniLM-L-6-v2`**（体积小、镜像友好）。入库后 `ingest_manifest.json` 含 `embed_model` 与 **`embed_dim`**，与 Qdrant 一致。

**ingest / query 须用同一 `EMBED_MODEL`**。若 `.env` 与 manifest 不一致，检索会**自动采用 manifest** 并告警；换模型后执行 **`python -m catia_rag.ingest --subset-system --force`** 重建向量。

网络稳定且需要更强检索时，可在 `.env` 改为 **`BAAI/bge-m3`** / **`BAAI/bge-reranker-base`**（体积大，常需代理或直连 HF），再 **`ingest --force`**。

```bash
cd /home/lz/catia-rag
chmod +x scripts/run_mvp_once.sh
./scripts/run_mvp_once.sh
```

### 代理（`Network is unreachable` / 连不上 Hugging Face）

嵌入模型会从 **Hugging Face** 拉取权重（如 **`BAAI/bge-m3`**）。须让 **跑 Python 的那台机器** 的出口走代理：把变量写进 **`.env`**（推荐）或在 shell 里 `export`（与 Clash「系统代理」无关，**多数情况下 Python 不会自动跟系统代理**）。

#### 场景 A：代码跑在远程 Linux，Clash 在你本地电脑（最常见误区）

- **不要**在服务器上写 `127.0.0.1:7980`（那是服务器本机，不是你的 Clash）。
- 在 Clash 打开 **「允许局域网连接」**，在 **常规** 里记下 **端口**（如 7980）和 **局域网 IP**（鼠标悬停状态栏或看 WLAN，例如 `10.12.61.63`）。
- 在服务器 **`.env`** 中设置（把 IP/端口改成你的）：

```env
HTTP_PROXY=http://10.12.61.63:7980
HTTPS_PROXY=http://10.12.61.63:7980
NO_PROXY=localhost,127.0.0.1
```

- **前提**：服务器能访问该 IP（同一办公室网段、VPN 同一虚拟局域网等）。纯公网云主机一般 **ping 不到** 你家 `10.x`，需要 **Tailscale / 公司 VPN / 在能访问外网的机器上跑 ingest** 等方案。
- **Windows 防火墙** 需放行 Clash 对应端口的 **入站**（否则服务器 `Connection refused`）。
- 在服务器上自测：

```bash
curl -x http://10.12.61.63:7980 -I --connect-timeout 5 https://huggingface.co
```

返回 `HTTP/2 200` 或 `301` 再继续 `python -m catia_rag.ingest ...`。

#### 场景 B：Clash 与程序在同一台 Linux

```bash
export HTTP_PROXY=http://127.0.0.1:7980
export HTTPS_PROXY=http://127.0.0.1:7980
export NO_PROXY=localhost,127.0.0.1
python -m catia_rag.ingest --subset-system
```

**WSL2**（本机）：用宿主机 IP，例如 `export HTTPS_PROXY=http://$(grep nameserver /etc/resolv.conf | awk '{print $2}'):7980` 与同值 `HTTP_PROXY`。

把代理写进 **`.env`** 即可（`config` 已 `load_dotenv()`，`huggingface_hub` / `httpx` 会认）。

**不挂代理时的备选**：镜像站（见 `.env.example` 里 `HF_ENDPOINT`）。若镜像对个别文件返回 **403**（常见为仓库里的 `.DS_Store` 等），可：① 使用更新后的 `scripts/download_hf_models.py`（已默认跳过这些文件）；或② 下载时加 **`--no-mirror`** 走官方 `huggingface.co`；或③ 暂时从 `.env` 注释掉 `HF_ENDPOINT`。

**手动下载模型到数据盘缓存（避免占满根分区 `/`）**：

1. 在 `.env` 中设置 **`HF_HOME`**（例如 `HF_HOME=/data2/lz/cache/huggingface`）与 **`HF_ENDPOINT=https://hf-mirror.com`**（国内镜像），与脚本默认一致时可省略部分。
2. **推荐一键**：国内镜像 + 数据盘 + **bge-m3 + bge-reranker-base**：

```bash
source .venv/bin/activate
chmod +x scripts/download_models_cn_data_disk.sh
./scripts/download_models_cn_data_disk.sh
```

等价于显式指定路径时：

```bash
HF_HOME=/data2/lz/cache/huggingface HF_ENDPOINT=https://hf-mirror.com \
  python scripts/download_hf_models.py --with-rerank
```

或分步：

```bash
python scripts/download_hf_models.py              # 官方 Hub（.env 未设 HF_ENDPOINT 时）
python scripts/download_hf_models.py --mirror     # 国内镜像 hf-mirror
python scripts/download_hf_models.py --no-mirror  # 强制官方（覆盖 .env 里打不开的镜像）
python scripts/download_hf_models.py --with-rerank
```

断点续传：`huggingface_hub` 会复用 **`HF_HOME/hub`** 里已有文件，无需删缓存重下。长时间下载可放 **tmux**（SSH 断线不中断）：

```bash
chmod +x scripts/download_hf_models_tmux.sh
./scripts/download_hf_models_tmux.sh --with-rerank   # 后台会话名默认 hf-models-dl
tmux attach -t hf-models-dl   # 回看进度
```

`config` 会在启动时把 `HF_HOME` 等解析为绝对路径；**ingest / query 前请保证 `.env` 里的 `HF_HOME` 与下载时一致**，否则仍可能去 `~/.cache` 再找一份。若希望 **ingest 也走镜像**，在 `.env` 中设置 `HF_ENDPOINT=https://hf-mirror.com`，或下载时执行 `python scripts/download_hf_models.py --mirror`。

### Qdrant（向量库）

**需要多进程同时访问向量库**（例如多个 uvicorn / 脚本，或报错 `already accessed by another instance`）时，使用 **Qdrant Server**，不要用嵌入式 `qdrant_local`：

```bash
chmod +x scripts/run_qdrant_server.sh
./scripts/run_qdrant_server.sh
# 等价：docker compose up -d
```

在 `.env` 设置 **`QDRANT_URL=http://127.0.0.1:6333`**（见 `.env.example`）。**首次从嵌入式切换过来须重新 ingest**（及 B 路 `context_cli`），旧 `storage/qdrant_local` 不会自动进 Docker 卷。

**拉不动 Docker 镜像时**（如 `registry-1.docker.io` 超时）：在 `.env` 把 **`QDRANT_URL` 留空**，仅用 **`storage/qdrant_local`**（注意：**同一目录只能被一个进程打开**）。

无外网时也可本机安装 Qdrant 二进制，仍设 `QDRANT_URL` 指向该服务。

## Ingest (subset: System + SystemTS)

```bash
python -m catia_rag.ingest --subset-system
```

Full tree under `CATIA_HTML_ROOT`（全量语料，内存与耗时会显著增加）：

```bash
# 换用 BAAI/bge-m3 后须加 --force 重建 Qdrant + BM25
python -m catia_rag.ingest --force
```

长时间运行可用 tmux（SSH 断线不中断）：

```bash
chmod +x scripts/ingest_full_tmux.sh
./scripts/ingest_full_tmux.sh          # 等价于 ingest --force
./scripts/ingest_full_tmux.sh --dry-run  # 仅统计全量文件数与 fingerprint
```

仅统计将入库文件数与语料 **fingerprint**（路径+内容 MD5，与 BM25 缓存目录 `bm25_<fp>` 一致），不跑向量：

```bash
python -m catia_rag.ingest --subset-system --dry-run
python -m catia_rag.ingest --dry-run
```

指纹与 manifest 一致且需跳过重复入库时：

```bash
python -m catia_rag.ingest --subset-system --skip-if-same
```

## Query

```bash
# Dense only (MVP-0)
python -m catia_rag.query_cli --mode dense --query "CATBaseUnknown 是什么"

# Fusion + rerank (MVP-1; BM25 from ingest cache)
python -m catia_rag.query_cli --mode fusion_cached --query "SettingRepository GetAttr"

# With Qwen JSON rewrite (MVP-2); needs OPENAI_API_KEY + API base
# 默认：Dense=q_zh，BM25=q_en（分裂检索）；若要对两路都用英文改写结果，加 --fusion-qwen-both-en
python -m catia_rag.query_cli --mode fusion_qwen --query "批量读设置项用哪个对象"

# Dual dense (zh + en) + BM25 (after Qwen provides q_en)
python -m catia_rag.query_cli --mode fusion_qwen --dual-dense --query "..."

# Eval
python -m catia_rag.eval_run --mode dense --k 5
python -m catia_rag.eval_run --mode fusion_cached --k 5
python -m catia_rag.eval_run --compare --k 5
python -m catia_rag.eval_run --compare --k 5 -v
# ``-v``：打印每条问句的 gold_paths、各模式 Top-k 路径与分数（便于对照 Recall 判定过程）
# 有 API key 时 --compare 会额外跑 fusion_qwen 与 dual 并列对比 Recall@k

# Answer (needs LLM)
python -m catia_rag.query_cli --mode answer --query "..."
```

## 常见报错对照

**`Connection refused` / `127.0.0.1:6333`（query / Qdrant）**  
`.env` 里若写了 **`QDRANT_URL=http://127.0.0.1:6333`**，必须先 **`docker compose up -d`**（或 `./scripts/run_qdrant_server.sh`）再起 API。若希望不用 Docker，把 **`QDRANT_URL` 留空** 仅用嵌入式库（单进程）。

**`RuntimeError: Cannot send a request, as the client has been closed`（ingest / Hugging Face）**  
多出现在多次网络失败后 `huggingface_hub` 复用已关闭的 HTTP 客户端。处理：  
1）在 `.env` 或终端配置可用的 **`HTTP_PROXY` / `HTTPS_PROXY`**（或 **`HF_ENDPOINT=https://hf-mirror.com`**）；  
2）网络正常后**重新执行** `python -m catia_rag.ingest ...`；  
3）仍失败可尝试 `pip install -U huggingface_hub httpx`。

## Web UI（FastAPI + Vite / React）

单仓库：`api/` 提供 JSON API，`web/` 为 Vite + React 前端。

**必须在项目根目录启动**，否则会出现 `ModuleNotFoundError: No module named 'api'`（`api` 是根目录下的包，不是已安装的 site-packages）。错误表现：uvicorn 日志里 `Will watch for changes in these directories: ['/home/lz']` 而**不是** `.../catia-rag`，说明当前目录错了。

**开发**（两个终端；前端通过 Vite 把 `/api` 代理到后端）：

```bash
# 终端 1：API（先进入 catia-rag 根目录，例如）
cd /home/lz/catia-rag
source .venv/bin/activate   # 或 conda activate 等你装依赖的环境
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# 等价：从任意目录执行（脚本会 cd 到仓库根，并优先使用仓库内 ``.venv/bin/python``）
/home/lz/catia-rag/scripts/run_api.sh --reload
```

```bash
# 终端 2：前端（同样在仓库根下的 web/）
cd /home/lz/catia-rag/web && npm install && npm run dev
```

浏览器打开 Vite 提示的地址（一般为 `http://127.0.0.1:5173`）。接口为 `POST /api/query`，与 `query_cli` 的 `dense` / `fusion_cached` / `fusion_qwen` / `answer` 模式一致。

**生产**（同机同端口提供静态页 + API；例如 `http://222.20.97.210:8080`）：

```bash
cd /home/lz/catia-rag/web && npm ci && npm run build
cd /home/lz/catia-rag && uvicorn api.main:app --host 0.0.0.0 --port 8080
```

构建产物为 `web/dist/` 时，FastAPI 会自动挂载单页应用；`/api/*` 仍为 JSON API。

**若浏览器出现 HTTP 502**（前面有 Nginx 等反代）：多半是**上游未启动**或**反代端口与 uvicorn 不一致**。先在服务器本机执行 `curl -s http://127.0.0.1:8080/api/health`（或你实际监听端口），应返回 `{"status":"ok"}`；若本机都失败，先按上文修正**工作目录**并确认进程无 `No module named 'api'`。

## SFD Text-to-CAD（结构功能设计，分阶段 MVP）

实现覆盖方案中的 **Phase 0–6**：手册 A 路 + 动态网格 B 路（Qdrant）+ 型材目录 C 路 + HTTP Bridge + 编排与 Re-plan。

| 阶段 | 内容 |
|------|------|
| 0 | `scripts/sfd_baseline_queries.json` + `scripts/run_sfd_baseline.py`（SFD 检索烟测） |
| 1–2 | Python：`python -m catia_rag.sfd.bridge_server`（默认 Stub COM；`SFD_BRIDGE_STUB_COM=0` 时 `InitSfdSystem` 走 `probe_catia_com`）。Windows 参考：`sfd_bridge_dotnet/SfdBridge` |
| 3 | `python -m catia_rag.sfd.context_cli ingest sample_data/export_grid_index.sample.json`；检索：`POST /api/sfd/context/search` |
| 4 | `PROFILE_CATALOG_PATH` 指向 CSV（`section_name` 列）；`CreateStiffener` 校验 |
| 5–6 | `POST /api/sfd/orchestrate`（手册 + B 路 → LLM JSON Plan → `SFD_BRIDGE_URL/execute`；`INVALID_REFERENCE` / `CATALOG_NOT_FOUND` 可 Re-plan） |

样例数据：`sample_data/export_grid_index.sample.json`、`sample_data/profile_catalog.sample.csv`。

测试（需 `pip install -e ".[dev]"` 或 `pip install pytest`）：

```bash
python -m pytest tests/test_sfd_*.py -q
# 或 ./scripts/run_sfd_tests.sh
```

**全栈运行与接口说明**（Bridge + uvicorn + Vite、REST 速查、`curl` 示例）：见 [docs/SFD_FULLSTACK.md](docs/SFD_FULLSTACK.md)。

**函数级开发者参考**（参数、返回值、实现要点）：[docs/DEVELOPER_REFERENCE.md](docs/DEVELOPER_REFERENCE.md)。**使用手册**（输入输出、操作步骤）：[docs/USER_MANUAL.md](docs/USER_MANUAL.md)。

## Layout

- `eval_queries.json` — shared golden queries for all MVP stages.
- `storage/` — ingest manifest + BM25 cache keyed by corpus fingerprint.
  - **`ingest_manifest.json`** 里的 **`fingerprint`** 决定当前生效的 BM25 目录：**`storage/bm25_<fingerprint>/`**。
  - 换语料或全量/子集切换后指纹会变，**会新建**新的 `bm25_*`；旧的目录**不会自动删除**，若只看到一个旧文件夹「没更新」，多半是仍在看**上一批入库**的缓存，可对照 manifest 里的 fingerprint；确认无用后可手动删旧 `bm25_*` 省空间。
  - 稠密向量在 **`storage/qdrant_local/`**（`QDRANT_URL` 为空时）。
- `api/` — FastAPI 入口（`uvicorn api.main:app`）；含 `/api/sfd/context/search`、`/api/sfd/orchestrate`。
- `catia_rag/sfd/` — SFD DSL、Bridge、B 路 ingest/query、编排。
- `sfd_bridge_dotnet/` — Windows 下与 Bridge 同契约的 .NET 8 参考实现。
- `web/` — Vite + React 前端源码；`web/dist` 为生产静态资源。
