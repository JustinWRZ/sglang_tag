# sglang-h3-media-api

MiniMax-H3 引擎端口门面插件（v0.3.3）：把 cluster 入口形状 + **media v1 B.1-B.7
完整合同 + latent 归档**合入 sglang 自身监听端口——原独立 `:30119 h3-latent`
服务并入引擎进程，对外单进程单端口。零引擎改动——经 `create_app` AROUND
钩子挂载路由；安装后由 `SGLANG_PLUGINS`（或自动发现）加载。

## 双合同共存与分发（同一端口）

| 请求形状 | 分发目标 |
|---|---|
| `POST /generate` 请求体含 cluster 专属字段（`task`/`target`/`conditions`/`quality`/`export_state`/`h3_continuation`） | cluster 门面（`routes.py`，ray 入口 parity） |
| `POST /generate` media v1 形状（`prompt`/`assets`/`output`/`extra`） | media v1 合同（`media_v1_routes.py`） |
| `GET/DELETE /{job_id}`：hex32 作业 ID | media v1 作业（B.4/B.5 信封、幂等 409、取消） |
| `GET /{job_id}`：uuid 形状 | cluster 作业（cluster 结果信封） |
| `GET /health` | media 信封（附加 `status=ok` 兼容 cluster 探活方） |

## media v1 路由（media_v1_routes.py）

- `POST /generate`：B.2 白名单严格校验 422 / hex32 `job_id` 预分配幂等 409 /
  202 受理；`background=false` 同步等待至多 60s 后降级 202
- `GET /{job_id}/status?wait=0..60`：B.4 状态信封（长轮询）
- `GET /{job_id}?wait=`：B.5 结果信封 + `extra.latent_id`/`latent_expires_at`/`delivery`；
  进行中 202；failed/cancelled 410
- `DELETE /{job_id}`：未终态取消 200，终态 409
- `GET /jobs?status=&limit=&offset=`：本地持久登记扫描（引擎重启不丢）
- `GET /healthz`：latent 存活与协议版本
- `GET /media-files/{job_id}/video.mp4/{签名}`：签名视频取件（优先交付裁切版，
  未裁切作业流式回源引擎原片）
- `GET /media-state/{artifact}/{state.safetensors|state.manifest.json}?sig=`：
  签名 latent 取件（引擎续接自回环下载的同一合同）
- `POST /v1/prefixes`：Drama 完整配方显式物化（`Store.compose`）
- `GET /v1/jobs/{job_id}/latent`：作业原生状态首次读取归档
- `GET /v1/prefix-files/{artifact}/{state|manifest}/{签名}`：前缀产物取件

### 续接（latent 以 ID 引用）

`extra` 三形态：仅 `{"latent_id": "source-…"}` → 尾 7 槽；
`latent_id`+`latent_range` → 单切片（跨度 ∈ {7,12,17}）；
`segments[]` → 多来源多段拼接（数组序=剧情序）。张量切割合同与
Business_rust `h3_prefix::materialize` 一致（半开区间、档位 7/12/17、
`prefix_frames=(slots-2)//5*17+5`、audio 置零、几何/采样一致）。
`lead_trim`（缺省=全裁）经 `boundary_frames(前 N 段累计槽)` 掐头交付，
ffmpeg 掐头重编码（四道闸：引擎回执档位、manifest fps=24、ffprobe 对账、
新内容 ≥96 帧）。

## cluster 路由（routes.py）

`POST /generate`（MinimaxH3Request：task/target/conditions/seed/
export_state/h3_continuation）、`GET /{job_id}/status`、`GET /{job_id}`
（含 latent 对象）、`GET /health`、`GET /files/{job_id}/{video.mp4|
state.safetensors|state.manifest.json}`。内部管线：资产下载 →
engine 原生 `/v1/videos`（localhost 自回环）→ 轮询 → 本地盘出制品。

## 鉴权

- `MEDIA_API_KEY` 非空 → `ApiKeyMiddleware` 保护引擎原生路由（如 `/v1/videos`）；
  分发路径（`/generate`、`/{job_id}` 家族）与 media 取件路径豁免，由处理器内
  鉴权补偿：cluster 分支强制 Bearer `MEDIA_API_KEY`，media 分支的 token 鉴权
  与原 30119 服务一致处于停用态（`_require_media_token`，按需恢复）
- media v1 签名取件：`/media-files/`、`/media-state/`、`/v1/prefix-files/`
  自带 HMAC-SHA256 签名（密钥 `H3_LATENT_TOKEN`）

## 环境变量

### cluster 门面

| 变量 | 默认 | 说明 |
|---|---|---|
| `MEDIA_API_KEY` | 空 | Bearer 鉴权（空=关闭） |
| `MEDIA_OUT_ROOT` | `<测试路径>/outputs_cluster` | cluster 制品根 |
| `MEDIA_ARTIFACT_TTL_S` | `86400` | cluster 制品 TTL |
| `MEDIA_ENGINE_BASE` | 自身端口推导 | 自回环基址 |
| `MEDIA_PUBLIC_BASE` | 请求 base_url | cluster 结果 URL 前缀 |

### media v1 / latent（原 :30119 h3-latent 服务同名同义）

| 变量 | 默认 | 说明 |
|---|---|---|
| `H3_LATENT_TOKEN` | **必填**（≥32 字符） | HMAC 签名密钥；缺失/过短引擎拒启（fail-fast） |
| `H3_LATENT_ROOT` | `/var/lib/business/h3-latent` | 归档根（objects/exports/media/delivery） |
| `H3_LATENT_RETENTION_DAYS` | `30` | 完整原生状态保留（1..30） |
| `H3_LATENT_PREFIX_HOURS` | `24` | 派生前缀保留（1..720，不晚于最早来源到期） |
| `H3_LATENT_INTERNAL_URL` | 自身端口推导 | 签名取件 URL 基址（引擎自回环可达） |
| `H3_MEDIA_ENGINE_URL` | 自身端口推导 | media 层自回环门面基址 |
| `H3_MEDIA_PUBLIC_URL` | internal | 对外根地址（结果信封 URL 前缀） |

部署侧经 `/etc/business/h3-latent.env`（business-runtime.service 的
EnvironmentFile）注入。

## 测试

```bash
cd packages/media_api && python -m unittest discover -s tests -v
# 需带 fastapi/uvicorn 的解释器（如 sglang venv）；不依赖模型与 GPU
```
覆盖：张量合同/幂等/过期清扫（latent_store）、签名取件/归档路由
（ASGI 进程内）、media v1 全合同端到端（假引擎自回环，含交付裁切实拍视频
141 帧→119 帧）、双合同分发与处理器内 cluster 鉴权。
