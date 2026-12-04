# 言陵智库 Docker 部署

在项目根目录执行 `docker compose up -d --build`，同时启动前端、问答服务、文档导入服务及其依赖。首次构建需要下载 CPU 版模型运行库。

## 配置

保留现有根目录 `.env`。新环境先复制 `.env.example`，填写以下内容：

| 变量 | 用途 |
| --- | --- |
| `OPENAI_API_KEY` | 百炼问答、图片理解与联网检索凭据 |
| `MINERU_API_TOKEN` | PDF 解析凭据，纯 Markdown 导入不需要此项 |
| `BGE_M3_PATH` | 宿主机 BGE-M3 目录，包含 `config.json` 和模型权重 |
| `BGE_RERANKER_LARGE` | 宿主机 bge-reranker-large 目录，包含配置与权重 |
| `WEB_PORT` | 前端端口，默认 8080 |
| `ATTU_PORT` | 向量库管理端口，默认 8081 |
| `MONGO_ROOT_USER` / `MONGO_ROOT_PASSWORD` | 与现有 MongoDB 数据中账号一致 |
| `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` | MinIO 账号；可用 `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` 覆盖 |

Windows 路径建议使用 `D:/ai_models/...`，指向实际模型快照目录，而非 ModelScope 缓存根目录。两个目录会只读挂载进容器，启动时检查配置与权重是否存在。宿主机无需安装 Python 来运行服务。

运行时用到的 `MILVUS_URL`、`MONGO_URL`、`MINIO_ENDPOINT` 和容器模型路径由 Compose 设置，不会把宿主机的 `127.0.0.1` 或盘符直接带进容器。

配置统一放在根 `.env`。旧 `deploy/.env` 中的 `../volumes/...` 相对路径与 Attu 8000 端口适用于旧编排，不要直接作为当前启动参数使用。

## 启动与访问

```powershell
docker compose config --quiet
docker compose up -d --build
docker compose ps --all
```

打开 <http://localhost:8080/>。文档导入位于 `/import`，查询监控位于 `/monitor`。其他入口：Attu <http://localhost:8081/login>，MinIO 控制台 <http://localhost:9001/>。Attu 首次访问需创建管理员账号，连接配置会保存在命名卷中。

启动顺序为：存储健康检查 → `minio-init` 创建存储桶 → Milvus 就绪 → 两个 API → Nginx。`minio-init` 显示 `Exited (0)` 表示成功。

Nginx 将 `/api/query/`、`/api/import/` 转发到对应 API，关闭 SSE 缓冲；`/files/` 只允许读取参考图片。前端可通过 `WEB_BIND_HOST` 控制监听地址，默认 `0.0.0.0`；其余宿主端口默认仅监听本机。

Milvus 保持原有 v3.0.2，Attu 使用支持 Milvus 3.x 的 v3.0.0，并用 `MILVUS_ADDRESS=milvus:19530` 配置连接。MinIO 默认使用已固定摘要的镜像，可通过 `MINIO_IMAGE` 设置其他兼容镜像。

## 常用操作

```powershell
docker compose logs -f query-api import-api
docker compose logs --tail 80 milvus minio-init
docker compose stop
docker compose up -d
docker compose up -d --build
docker compose down
```

`stop` 和 `down` 都保留项目的持久化目录。更新页面或 Python 代码后执行带 `--build` 的启动命令。后端必须保持一个 worker，因为进度与 SSE 队列保存在各自进程中。

| 数据 | 保存位置 |
| --- | --- |
| 数据库和对象文件 | `volumes/` |
| 上传和解析结果 | `output/` |
| 应用日志 | `logs/` |
| 模型 | `.env` 指定的宿主机目录，只读 |
| Hugging Face / ModelScope 缓存 | `model-cache` 命名卷 |
| Attu 连接与偏好 | `attu-data` 命名卷 |

已有数据库账号保存在数据目录里，改 `.env` 不会修改账号。沿用原账号即可，无需删除数据。

## 验证

```powershell
Invoke-RestMethod http://localhost:8080/healthz
Invoke-RestMethod http://localhost:8080/api/query/health
Invoke-RestMethod http://localhost:8080/api/import/health
```

然后导入一份文档，在问答页提问，并在监控页查看请求。健康检查验证进程可访问；问答与导入仍需要正确的模型文件和外部 API 凭据。

若页面正常、问答却返回 `Connection error`，可在容器内检查外部接口：

```powershell
docker compose exec query-api python -c "import requests; print(requests.get('https://dashscope.aliyuncs.com/compatible-mode/v1', timeout=15).status_code)"
```

能收到 HTTP 状态码就说明 TLS 连接已建立。若出现 `SSL: UNEXPECTED_EOF_WHILE_READING`，检查本机代理与 Docker Desktop 的出站代理规则，确保百炼与 MinerU 域名可以从容器访问。

## 本地开发

需要在宿主机调试 Python 时，只启动依赖：

```powershell
docker compose up -d milvus mongodb attu
uv sync
.\.venv\Scripts\python.exe -m app.import_process.api.import_server
.\.venv\Scripts\python.exe -m app.query_process.api.query_server
```

此时直接访问 <http://localhost:8008/chat.html>、<http://localhost:8000/import>。`.env` 中保留宿主机可访问的存储地址与本地模型路径。不要同时启动占用相同宿主端口的容器 API。

参考：[Compose 启动顺序](https://docs.docker.com/compose/how-tos/startup-order/)、[Attu 官方配置](https://github.com/zilliztech/attu#quick-start)。
