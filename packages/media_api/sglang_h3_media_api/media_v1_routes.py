"""media v1 完整合同的 ASGI 路由层（挂进引擎 app，30119 前置层合并进引擎端口）。

拓扑：下游(CDN) ──media v1 B.1-B.7──► 本路由(引擎端口) ──自回环──► cluster 门面
(同插件 routes.py) ──自回环──► sglang 原生 /v1/videos。

与 cluster 门面共存于同一端口，按请求形状分发（两套合同的调用方互不影响）：
- POST /generate：请求体含 cluster 专属字段（task/target/conditions/…）→ cluster
  门面；否则按 media v1 校验（prompt/assets/output/extra）。
- GET/DELETE /{job_id}：hex32 → media v1 作业；uuid 形状 → cluster 作业。
- GET /health：media 信封（cluster 探活方按 200/字段判定，信封附加 status=ok）。

鉴权：media v1 路径（含分发路径）不经 ApiKeyMiddleware，由本层自理——
media_token 鉴权与原 30119 服务一致处于停用态（按需恢复见 _require_media_token）；
cluster 分支在处理器内强制 MEDIA_API_KEY（middleware 对分发路径豁免，
引擎原生路由如 /v1/videos 仍受 middleware 保护）。

阻塞合同（compose 张量拷贝、ffprobe/ffmpeg、引擎自回环 HTTP）一律
asyncio.to_thread；长轮询 wait 用异步循环逐拍 to_thread(refresh)，不占线程池。
"""

from __future__ import annotations

import asyncio
import functools
import hmac
import json
import logging
import re
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import capabilities as caps
from .latent_store import DAY, MAX_JSON, PROTOCOL, LatentError, Store, encode
from .media_v1 import (
    API_NAME, API_VERSION, MEDIA_JOB, MODALITIES, MODES, MODEL, POLL_INTERVAL,
    SERVICE, SYNC_WAIT, WAIT_MAX, EngineClient, Media, media_error, validation,
)

logger = logging.getLogger("sglang_h3_media_api")

media_router = APIRouter()
# FastAPI 0.162 的 include_router 产生带 original_router 的 _IncludedRouter 整体对象；
# routes.install_cluster_routes 的 legacy 容器剥离按 issubset(paths) 判定，会把同样
# 提供 /generate、/{job_id}、/{job_id}/status 的本路由表误删——标记位使其免于误判。
media_router.is_media_v1_router = True

# ── facade 单例（wrap_create_app 时以引擎自身端口初始化） ──

_facade: Media | None = None
_facade_lock = threading.Lock()


def _checked_url(value: str, name: str) -> None:
    parsed = urlsplit(value)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.query or parsed.fragment):
        raise RuntimeError(f"{name} 需为无凭据的 HTTP(S) 基址: {value}")


def init_media_facade(self_base: str) -> Media:
    """构建 Store/EngineClient/Media 单例。配置无效即抛 RuntimeError——引擎启动
    失败（对齐原 30119 独立服务的 fail-fast 合同：缺 H3_LATENT_TOKEN 拒绝起服务）。"""
    global _facade
    with _facade_lock:
        if _facade is not None:
            return _facade
        if not self_base:
            raise RuntimeError("media v1 facade: 无法推导引擎自身基址（server_args.port 缺失）")
        if not re.fullmatch(r"[!-~]{32,}", caps.LATENT_TOKEN):
            raise RuntimeError(
                "media v1 facade: H3_LATENT_TOKEN 需为至少 32 字符的服务凭据"
                "（/etc/business/h3-latent.env，EngineFile=business-runtime.service）")
        if not 1 <= caps.LATENT_RETENTION_DAYS <= 30 or not 1 <= caps.LATENT_PREFIX_HOURS <= 720:
            raise RuntimeError("media v1 facade: 归档保留 1–30 天，前缀保留 1–720 小时")
        internal_url = caps.MEDIA_INTERNAL_URL or self_base
        engine_url = caps.MEDIA_ENGINE_URL or self_base
        public_url = caps.MEDIA_PUBLIC_URL or internal_url
        for name, value in (("H3_LATENT_INTERNAL_URL", internal_url),
                            ("H3_MEDIA_ENGINE_URL", engine_url),
                            ("H3_MEDIA_PUBLIC_URL", public_url)):
            _checked_url(value, name)
        store = Store(caps.LATENT_ROOT, internal_url,
                      caps.LATENT_RETENTION_DAYS * DAY, caps.LATENT_PREFIX_HOURS * 3600)
        _facade = Media(store, EngineClient(engine_url, caps.API_KEY), public_url, caps.LATENT_TOKEN)
        logger.warning("media v1 facade merged into engine port: root=%s public=%s engine=%s",
                       caps.LATENT_ROOT, public_url, engine_url)
        return _facade


def facade() -> Media:
    if _facade is None:
        raise LatentError(500, "LATENT_CONTRACT_INVALID", "media v1 facade 尚未初始化")
    return _facade


# ── 惰性 latent 清扫（venv FastAPI 无 startup hook，沿用 cluster sweeper 模式） ──

_BG_TASKS: set[asyncio.Task] = set()


async def _latent_sweep_loop() -> None:
    while True:
        await asyncio.sleep(60)
        try:
            await asyncio.to_thread(facade().store.sweep)
        except Exception:  # noqa: BLE001
            logger.exception("latent 清理失败，将在下一轮重试")


def _ensure_latent_sweeper() -> None:
    if getattr(_ensure_latent_sweeper, "_started", False):
        return
    if not any(getattr(t, "_h3_latent_sweeper", False) for t in _BG_TASKS):
        loop = asyncio.get_running_loop()
        task = loop.create_task(_latent_sweep_loop())
        task._h3_latent_sweeper = True
        _BG_TASKS.add(task)
        task.add_done_callback(_BG_TASKS.discard)
        # 启动即清扫一次（对齐原独立服务的启动行为）。
        loop.create_task(asyncio.to_thread(facade().store.sweep))
    _ensure_latent_sweeper._started = True


# ── 错误映射（对齐原 30119 服务的异常合同） ──


def _error_response(error: LatentError) -> JSONResponse:
    try:
        body = json.loads(str(error))
    except ValueError:
        body = {"code": error.code, "detail": str(error)}
    return JSONResponse(body, status_code=error.status,
                        headers={"Cache-Control": "no-store"})


def _media_handler(fn):
    """LatentError→合同错误信封；ValueError/Unicode→422；OSError→503（原合同）。"""
    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        try:
            return await fn(*args, **kwargs)
        except LatentError as error:
            return _error_response(error)
        except (UnicodeError, ValueError):
            return JSONResponse({"code": "LATENT_CONTRACT_INVALID", "detail": "请求或产物格式无效"},
                                status_code=422, headers={"Cache-Control": "no-store"})
        except OSError:
            logger.exception("latent 文件操作失败")
            return JSONResponse({"code": "LATENT_IO_FAILED", "detail": "产物存储暂不可用"},
                                status_code=503, headers={"Cache-Control": "no-store"})
    return wrapper


def register_exception_handlers(app) -> None:
    """app 级兜底（未经装饰器包装的路径抛 LatentError 时）。"""
    app.add_exception_handler(LatentError, lambda request, error: _error_response(error))


# ── 鉴权 ──


def _require_media_token(request: Request) -> None:
    # media_token 鉴权已停用(按需恢复:取消下两行注释即可):
    # require(hmac.compare_digest(request.headers.get("Authorization", ""),
    #                             f"Bearer {facade().token}"),
    #         "需要服务凭据", "LATENT_UNAUTHORIZED", 401)
    return


def _require_cluster_key(request: Request) -> None:
    """cluster 分支鉴权（分发路径已豁免 middleware，此处等价复刻其行为）。"""
    if not caps.API_KEY:
        return
    auth = request.headers.get("authorization", "")
    presented = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not presented:
        presented = request.headers.get("x-api-key", "").strip()
    if not presented or not secrets.compare_digest(presented, caps.API_KEY):
        raise LatentError(
            401, "user_error",
            json.dumps({"error": {"type": "user_error", "message": "invalid or missing API key",
                                  "status_code": 401}}))


# ── 双合同分发 ──

_CLUSTER_ONLY_FIELDS = ("task", "target", "conditions", "quality", "export_state",
                        "h3_continuation")


def _is_cluster_body(body: dict) -> bool:
    return any(key in body for key in _CLUSTER_ONLY_FIELDS)


def _is_media_job(job_id: str) -> bool:
    return bool(MEDIA_JOB.fullmatch(job_id))


async def _read_json_object(request: Request, limit: int = MAX_JSON,
                            code: str = "validation_error") -> dict:
    size = int(request.headers.get("content-length", "0") or 0)
    if not 0 < size <= limit:
        raise LatentError(422, code, "请求体大小无效")
    try:
        payload = json.loads(await request.body())
    except ValueError:
        raise LatentError(422, "LATENT_CONTRACT_INVALID", "请求或产物格式无效")
    if not isinstance(payload, dict):
        raise LatentError(422, code, "请求体必须是对象")
    return payload


# ── 长轮询（异步逐拍，不占线程池） ──


async def _wait_record(media: Media, record: dict, budget: float) -> dict:
    deadline = time.monotonic() + max(0, min(budget, WAIT_MAX))
    while True:
        record = await asyncio.to_thread(media.refresh, record)
        if record["status"] not in {"pending", "running"} or time.monotonic() >= deadline:
            return record
        await asyncio.sleep(POLL_INTERVAL)


async def _wait_budget(request: Request) -> int:
    raw = request.query_params.get("wait", "0")
    if not (raw.isdigit() and int(raw) <= WAIT_MAX):
        raise validation([(["wait"], "wait 须为 0-60 秒")])
    return int(raw)


# ── 本地文件流（锁内 stat+open、锁外发送，复刻原服务的并发语义） ──


def _file_stream(media: Media, file_path: Path, media_type: str,
                 expected: int | None = None) -> StreamingResponse:
    with media.store.lock:
        size = file_path.stat().st_size
        if expected is not None and size != expected:
            raise LatentError(409, "LATENT_CORRUPT", "前缀大小与回执不一致")
        file = file_path.open("rb")

    def iterate():
        try:
            while True:
                chunk = file.read(1 << 18)
                if not chunk:
                    break
                yield chunk
        finally:
            file.close()

    return StreamingResponse(iterate(), media_type=media_type,
                             headers={"Cache-Control": "no-store",
                                      "Content-Length": str(size)})


# ════════════ 媒体路由（原 MediaRoutes.dispatch 全量改写） ════════════
# 注册顺序即匹配顺序：精确/多段路由在前，兜底的 /{job_id} 两行必须保持在最后。


@media_router.get("/health")
@_media_handler
async def media_health():
    # 原独立服务会自探引擎 /health（不可达 503）；合同并入引擎进程后该状态
    # 不复存在。信封附加 status=ok 兼容 cluster 探活方按字段判定的习惯。
    return JSONResponse({"status": "ok", "api": API_NAME, "api_version": API_VERSION,
                         "service": SERVICE, "modalities": MODALITIES,
                         "models": [MODEL], "mode": MODES},
                        headers={"Cache-Control": "no-store"})


@media_router.get("/healthz")
@_media_handler
async def media_healthz():
    _ensure_latent_sweeper()
    return JSONResponse({"status": "ok", "protocol": PROTOCOL},
                        headers={"Cache-Control": "no-store"})


@media_router.post("/generate")
@_media_handler
async def media_generate(request: Request):
    _ensure_latent_sweeper()
    payload = await _read_json_object(request)
    if _is_cluster_body(payload):
        # cluster 门面分发（business h3mix 直连形态）：处理器内鉴权后走原管线。
        _require_cluster_key(request)
        from . import routes as _cluster
        return await _cluster.cluster_generate_core(payload, request)
    _require_media_token(request)
    media = facade()
    submitted = await asyncio.to_thread(media.submit, payload)
    if submitted["sync"]:
        record = await asyncio.to_thread(media.load, submitted["job_id"])
        record = await _wait_record(media, record, SYNC_WAIT)
        if record["status"] == "completed":
            body = await asyncio.to_thread(media.result_body, record)
            return JSONResponse(body, headers={"Cache-Control": "no-store"})
        return Response(content=encode(media.status_body(record)), status_code=202,
                        media_type="application/json",
                        headers={"Retry-After": "3", "Cache-Control": "no-store"})
    data = encode({"job_id": submitted["job_id"], "status": "pending", "model": MODEL})
    return Response(content=data, status_code=202, media_type="application/json",
                    headers={"X-Job-Id": submitted["job_id"],
                             "Location": f"/{submitted['job_id']}/status",
                             "Retry-After": "3", "Cache-Control": "no-store"})


@media_router.get("/jobs")
@_media_handler
async def media_jobs(request: Request):
    _ensure_latent_sweeper()
    _require_media_token(request)
    params = request.query_params
    status = params.get("status")
    if status not in {None, "pending", "running", "completed", "failed", "cancelled"}:
        raise validation([(["status"], "status 过滤值无效")])
    try:
        limit = min(max(int(params.get("limit", 50)), 1), 100)
        offset = max(int(params.get("offset", 0)), 0)
    except ValueError:
        raise validation([(["limit"], "须为整数")])
    media = facade()

    def listing():
        records = []
        for receipt in sorted(media.jobs.glob("*.json"), reverse=True):
            record = media.refresh(media.load(receipt.name.removesuffix(".json")))
            if status and record["status"] != status:
                continue
            records.append(media.status_body(record))
        return records[offset:offset + limit], len(records)

    page, total = await asyncio.to_thread(listing)
    return JSONResponse({"jobs": page, "count": total, "limit": limit, "offset": offset},
                        headers={"Cache-Control": "no-store"})


@media_router.delete("/{job_id}")
@_media_handler
async def media_cancel(job_id: str):
    if not _is_media_job(job_id):
        # 对齐原 30119：未知单段路径（含 cluster uuid）一律 404。
        raise LatentError(404, "NOT_FOUND", "接口不存在")
    media = facade()
    record = await asyncio.to_thread(media.load, job_id)
    if record["status"] in {"completed", "failed", "cancelled"}:
        raise LatentError(409, "H3_JOB_CONFLICT", "作业已终态")
    record["status"] = "cancelled"
    await asyncio.to_thread(media.save, record)
    return JSONResponse({"job_id": record["job_id"], "status": "cancelled"},
                        headers={"Cache-Control": "no-store"})


@media_router.get("/media-files/{job_id}/video.mp4/{signature}")
@_media_handler
async def media_video(job_id: str, signature: str):
    media = facade()
    if not _is_media_job(job_id):
        raise LatentError(404, "NOT_FOUND", "接口不存在")
    if not hmac.compare_digest(signature, media.sign(f"video/{job_id}")):
        raise LatentError(401, "LATENT_UNAUTHORIZED", "媒体取件凭据无效")
    record = await asyncio.to_thread(media.load, job_id)
    if record["status"] != "completed":
        raise LatentError(410, "VIDEO_NOT_READY", "视频尚未就绪")
    # 优先交付裁切版；未裁切/裁切降级的作业直接流式回源引擎（原片即取即弃）。
    local = Path(media.store.root) / "delivery" / job_id / "delivered.mp4"
    if local.is_file():
        return _file_stream(media, local, "video/mp4")
    upstream = await asyncio.to_thread(
        media.engine.open_stream, record["engine_job_id"], "video.mp4")

    def iterate():
        try:
            while True:
                chunk = upstream.read(1 << 18)
                if not chunk:
                    break
                yield chunk
        finally:
            upstream.close()

    headers = {"Cache-Control": "no-store"}
    length = upstream.headers.get("Content-Length")
    if length:
        headers["Content-Length"] = length
    return StreamingResponse(iterate(), media_type="video/mp4", headers=headers)


@media_router.get("/media-state/{artifact}/{part}")
@_media_handler
async def media_state(artifact: str, part: str, request: Request):
    media = facade()
    if part not in {"state.safetensors", "state.manifest.json"}:
        raise LatentError(404, "NOT_FOUND", "接口不存在")
    if not hmac.compare_digest(request.query_params.get("sig", ""),
                                media.sign(f"state/{artifact}")):
        raise LatentError(401, "LATENT_UNAUTHORIZED", "latent 取件凭据无效")
    with media.store.lock:
        media.store.describe(artifact)
        tensor, manifest, _ = media.store.paths(artifact)
        file_path = manifest if part.endswith(".json") else tensor
    return _file_stream(media, file_path,
                        "application/json" if part.endswith(".json")
                        else "application/octet-stream")


# ── latent 原生路由（原 h3_latent serve 的合同） ──


@media_router.post("/v1/prefixes")
@_media_handler
async def media_prefixes(request: Request):
    _require_media_token(request)
    payload = await _read_json_object(request)
    media = facade()

    def compose():
        with media.store.lock:
            return media.store.compose(payload.get("recipe"), payload.get("sources"))

    record = await asyncio.to_thread(compose)
    if record["artifact_id"].startswith("prefix-"):
        artifact = record["artifact_id"]
        token = media.token.encode()
        record["url"] += "/" + hmac.new(token, f"{artifact}/state".encode(),
                                        "sha256").hexdigest()
        record["manifest_url"] += "/" + hmac.new(token, f"{artifact}/manifest".encode(),
                                                 "sha256").hexdigest()
    return JSONResponse(record, headers={"Cache-Control": "no-store"})


@media_router.get("/v1/jobs/{job_id}/latent")
@_media_handler
async def media_job_latent(job_id: str):
    media = facade()
    record = await asyncio.to_thread(media.store.archive, job_id)
    return JSONResponse(record, headers={"Cache-Control": "no-store"})


@media_router.get("/v1/prefix-files/{artifact}/{part}/{key}")
@_media_handler
async def media_prefix_files(artifact: str, part: str, key: str):
    media = facade()
    if not artifact.startswith("prefix-") or part not in {"state", "manifest"}:
        raise LatentError(404, "NOT_FOUND", "接口不存在")
    token = media.token.encode()
    if not hmac.compare_digest(
            key, hmac.new(token, f"{artifact}/{part}".encode(), "sha256").hexdigest()):
        raise LatentError(401, "LATENT_UNAUTHORIZED", "前缀取件凭据无效")
    with media.store.lock:
        record = media.store.describe(artifact)
        tensor, manifest, _ = media.store.paths(artifact)
        file_path = manifest if part == "manifest" else tensor
        expected = record["bytes"] if part == "state" else None
    return _file_stream(media, file_path,
                        "application/json" if part == "manifest"
                        else "application/octet-stream",
                        expected=expected)


# ── 分发路由（单段路径：hex32 → media；其余 → cluster 门面） ──


@media_router.get("/{job_id}/status")
@_media_handler
async def media_job_status(job_id: str, request: Request):
    if not _is_media_job(job_id):
        _require_cluster_key(request)
        from . import routes as _cluster
        return await _cluster.cluster_job_status(job_id, request)
    _ensure_latent_sweeper()
    _require_media_token(request)
    media = facade()
    budget = await _wait_budget(request)
    record = await asyncio.to_thread(media.load, job_id)
    record = await _wait_record(media, record, budget)
    return JSONResponse(media.status_body(record), headers={"Cache-Control": "no-store"})


@media_router.get("/{job_id}")
@_media_handler
async def media_job_result(job_id: str, request: Request):
    if not _is_media_job(job_id):
        _require_cluster_key(request)
        from . import routes as _cluster
        return await _cluster.cluster_job_result(job_id, request)
    _ensure_latent_sweeper()
    _require_media_token(request)
    media = facade()
    budget = await _wait_budget(request)
    record = await asyncio.to_thread(media.load, job_id)
    record = await _wait_record(media, record, budget)
    if record["status"] == "completed":
        body = await asyncio.to_thread(media.result_body, record)
        return Response(content=encode(body), media_type="application/json",
                        headers={"X-Job-Id": record["job_id"],
                                 "X-Elapsed-S": str(record.get("elapsed_s", "")),
                                 "Cache-Control": "no-store"})
    if record["status"] in {"failed", "cancelled"}:
        raise media_error(410, "gone" if record["status"] == "cancelled" else "failed",
                          record.get("error", {}).get("message", record["status"]))
    return JSONResponse(media.status_body(record), status_code=202,
                        headers={"Cache-Control": "no-store"})
