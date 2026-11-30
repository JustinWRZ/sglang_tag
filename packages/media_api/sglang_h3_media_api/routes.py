"""Cluster-entry-shaped HTTP facade (minimax_h3 @ :8000/minimax_h3 parity)
+ media v1 B.1-B.7 full contract (merged from the standalone :30119 layer).

2026-11-19 rewrite: mirrors the ray cluster ingress API shape —
POST /generate (MinimaxH3Request), GET /{job_id}/status (3 fields),
GET /{job_id} (completed envelope + latent object, 410/202/404 semantics),
GET /health (2 fields). Internal pipeline is the simplest local
implementation: asset downloads -> engine-native /v1/videos over localhost
self-HTTP -> poll -> serve artifacts from local disk via /files/... urls.
Media-v1 facade is retired; backups: *.bak_clustermode (media+auth version).
API key middleware (local addition) is retained.

2026-11-27: media v1 contract re-enters through media_v1_routes (mounted on
this same app, BEFORE the cluster router): POST /generate with media-v1
shape, hex32 /{job_id} family, /jobs, signed /media-files/ + /media-state/,
latent native routes. Shared paths dispatch by request shape; cluster
branches enforce MEDIA_API_KEY in-handler (middleware exempts dispatch
paths), engine-native routes (e.g. /v1/videos) stay behind the middleware.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import time
import uuid
from typing import Any, Optional

import requests as _requests
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field, ValidationError

from . import capabilities as caps

cluster_router = APIRouter()

# ── Models (ported from ray-deployment/minimax_h3/deploy.py, pydantic v2) ──


class TargetConfig(BaseModel):
    short_edge: int = Field(768, description="Short edge of output video（H3 仅支持 768）")
    aspect_ratio: str = Field("16:9", description="Aspect ratio (e.g., 16:9)")
    duration_seconds: int = Field(5, description="Video duration in seconds (5-15)")


class Condition(BaseModel):
    type: str = Field("image", description="Condition type: image, video, audio, or video_audio")
    role: str = Field("reference", description="Condition role: reference")
    uri: str = Field(..., description="Reference file URL (image/video/audio)")


class H3ContinuationSpec(BaseModel):
    """Latent continuation input (protocol h3-native-av-state/v1): the previous
    segment's exported latent tail anchors the head of this video's target rows.
    The bundle is downloaded to a replica-local temp file before the sglang call."""

    state_url: str = Field(..., description="URL of the .state.safetensors bundle")
    state_sha256: Optional[str] = Field(None, description="Optional sha256 hex digest of the bundle")
    state_manifest_url: Optional[str] = Field(None, description="Companion manifest URL; defaults to the state URL with .manifest.json suffix")
    anchor_latent_frames: int = Field(..., ge=1, description="Number of latent frames to anchor at the head")
    anchored_timestep: Optional[float] = Field(None, ge=0.0, le=1.0, description="Optional anchoring timestep")


def download_continuation_bundle(cont, temp_files):
    """Stage both files required by state_export loader before invoking GPU work."""
    from urllib.parse import urlsplit, urlunsplit
    parts = urlsplit(cont.state_url)
    if parts.scheme not in {"http", "https"} or not parts.path.endswith(".safetensors"):
        raise ValueError("LATENT_INVALID: expected an HTTP safetensors URL")
    manifest_url = cont.state_manifest_url or urlunsplit(parts._replace(
        path=parts.path[:-len(".safetensors")] + ".manifest.json"))
    manifest_response = _requests.get(manifest_url, timeout=caps.DOWNLOAD_TIMEOUT_S)
    manifest_response.raise_for_status()
    if len(manifest_response.content) > 1024 * 1024:
        raise ValueError("LATENT_INVALID: manifest too large")
    manifest = manifest_response.json()
    if manifest.get("protocol") != "h3-native-av-state/v1":
        raise ValueError("LATENT_INVALID: unsupported manifest protocol")
    response = _requests.get(cont.state_url, timeout=caps.DOWNLOAD_TIMEOUT_S)
    response.raise_for_status()
    if cont.state_sha256 and hashlib.sha256(response.content).hexdigest() != cont.state_sha256.strip().lower():
        raise ValueError("LATENT_INVALID: state sha256 mismatch")
    fd, state_path = tempfile.mkstemp(prefix="h3_state_", suffix=".safetensors")
    manifest_path = os.path.splitext(state_path)[0] + ".manifest.json"
    temp_files.extend([state_path, manifest_path])
    with os.fdopen(fd, "wb") as output:
        output.write(response.content)
    with open(manifest_path, "w", encoding="utf-8") as output:
        json.dump(manifest, output)
    return {"state_path": state_path, "anchor_latent_frames": cont.anchor_latent_frames}


_EXT_WHITELIST = {
    "image": (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jpg"),
    "video": (".mp4", ".mov", ".avi", ".mkv", ".webm", ".mp4"),
    "video_audio": (".mp4", ".mov", ".avi", ".mkv", ".webm", ".mp4"),
    "audio": (".mp3", ".wav", ".flac", ".aac", ".ogg", ".mp3"),
}


def _download_conditions(conditions, temp_files: list) -> list[dict]:
    """Download reference uri's to local temp files; the engine only accepts
    local paths. Extension whitelist mirrors the ray replica worker."""
    out: list[dict] = []
    for c in conditions:
        if c.role != "reference" or c.type not in (
            "image", "video", "audio", "video_audio"
        ):
            continue
        resp = _requests.get(c.uri, timeout=caps.DOWNLOAD_TIMEOUT_S)
        resp.raise_for_status()
        ext = os.path.splitext(c.uri.split("?")[0])[1].lower()
        if ext not in _EXT_WHITELIST.get(c.type, ()):
            ext = _EXT_WHITELIST[c.type][-1]
        fd, path = tempfile.mkstemp(prefix=f"h3_{c.type}_", suffix=ext)
        with os.fdopen(fd, "wb") as f:
            f.write(resp.content)
        temp_files.append(path)
        out.append({"type": c.type, "uri": path, "role": c.role})
    return out


_REQUEST_FIELDS = frozenset(
    {
        "task",
        "prompt",
        "target",
        "conditions",
        "quality",
        "seed",
        "export_state",
        "h3_continuation",
    }
)


class MinimaxH3Request(BaseModel):
    # Unknown root fields are deleted explicitly in the /generate handler
    # (dropped keys logged) — no pydantic extra config, no silent pass-through.

    task: str = Field("ref2va", description="Task type: ref2va")
    prompt: str = Field("", description="Text prompt")
    target: TargetConfig = Field(default_factory=TargetConfig)
    conditions: list[Condition] = Field(default_factory=list, description="Reference conditions")
    quality: str = Field("high", description="Quality mode")
    seed: Optional[int] = Field(None, description="Random seed for reproducibility")
    # Latent state export / continuation（缺省全关：不传则行为与旧版逐字节一致）
    export_state: bool = Field(False, description="Export the final pre-decode latent bundle alongside the video")
    h3_continuation: Optional[H3ContinuationSpec] = Field(None, description="Latent continuation anchor from a previous segment")

    def validate_conditions(self) -> None:
        """Validate conditions according to official H3 Ref2VA constraints.

        Official H3-Base-Ref2VA Omni-reference mode supports:
        - Images: ≤ 9 images
        - Videos: ≤ 3 clips; each 2–15 seconds; total ≤ 15 seconds
        - Audio: ≤ 3 clips; must accompany image/video; each 2–15 seconds; total ≤ 15 seconds
        - Mixed: Max 12 files across all input types
        """
        if not self.conditions:
            return
        image_count = sum(1 for c in self.conditions if c.type == "image")
        video_count = sum(1 for c in self.conditions if c.type in ("video", "video_audio"))
        audio_count = sum(1 for c in self.conditions if c.type == "audio")
        total_count = len(self.conditions)
        if image_count > 9:
            raise ValueError(f"Maximum 9 images allowed, got {image_count}")
        if video_count > 3:
            raise ValueError(f"Maximum 3 video clips allowed, got {video_count}")
        if audio_count > 3:
            raise ValueError(f"Maximum 3 audio clips allowed, got {audio_count}")
        if total_count > 12:
            raise ValueError(f"Maximum 12 files allowed across all types, got {total_count}")
        if audio_count > 0 and image_count == 0 and video_count == 0:
            raise ValueError("Audio input must accompany image or video input")


# ── In-memory job store (jobs are lost on restart; artifacts swept after TTL) ──

JOBS: dict[str, dict[str, Any]] = {}
_BG_TASKS: set[asyncio.Task] = set()

_TERMINAL_OK = {"completed", "succeeded"}
_TERMINAL_BAD = {"failed", "error", "cancelled", "canceled"}


def _self_headers() -> dict[str, str]:
    if caps.API_KEY:
        return {"Authorization": f"Bearer {caps.API_KEY}"}
    return {}


def _sha256_file(path: str) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


async def _run_job(job_id: str, req: MinimaxH3Request) -> None:
    job = JOBS.get(job_id)
    if job is None:
        return
    job["status"] = "running"
    t0 = time.time()
    temp_files: list[str] = []
    try:
        conditions = await asyncio.to_thread(
            _download_conditions, req.conditions, temp_files)
        if not conditions:
            raise ValueError(
                "task ref2va requires at least one image/video/audio reference "
                "condition (this engine has no t2va partition)")
        cont = None
        if req.h3_continuation is not None:
            cont = await asyncio.to_thread(
                download_continuation_bundle, req.h3_continuation, temp_files)
            if req.h3_continuation.anchored_timestep is not None:
                cont["anchored_timestep"] = req.h3_continuation.anchored_timestep

        out_dir = os.path.join(caps.OUT_ROOT, job_id)
        os.makedirs(out_dir, exist_ok=True)
        payload: dict[str, Any] = {
            "task": "ref2va",
            "prompt": req.prompt,
            "target": req.target.model_dump(),
            "conditions": conditions,
            "num_inference_steps": caps.STEPS,
            "minimax_h3_sampler": caps.SAMPLER,
            "minimax_h3_sigmas": {"video": list(caps.SIGMAS)},
            "output_path": out_dir + "/",
            "output_mode": "decoded_files",
        }
        if req.seed is not None:
            payload["seed"] = req.seed
        if req.export_state:
            payload["export_state"] = True
        if cont:
            payload["h3_continuation"] = cont

        # submit to our own engine via native /v1/videos (behind auth)
        submit = await asyncio.to_thread(
            _requests.post,
            f"{caps.ENGINE_BASE}/v1/videos",
            json=payload,
            headers=_self_headers(),
            timeout=caps.SUBMIT_TIMEOUT_S,
        )
        submit.raise_for_status()
        engine_id = submit.json().get("id")
        if not engine_id:
            raise RuntimeError(f"no id in engine response: {submit.json()}")
        job["engine_id"] = engine_id

        # poll engine until terminal (replica formula: duration*150 + 900s)
        max_wait = req.target.duration_seconds * caps.POLL_RATE_S_PER_S + caps.POLL_BASE_S
        deadline = time.monotonic() + max_wait
        body: dict[str, Any] = {}
        while True:
            try:
                poll = await asyncio.to_thread(
                    _requests.get,
                    f"{caps.ENGINE_BASE}/v1/videos/{engine_id}",
                    headers=_self_headers(),
                    timeout=60,
                )
                poll.raise_for_status()
                body = poll.json()
            except Exception:
                body = {}
            status = str(body.get("status") or "")
            if status in _TERMINAL_OK:
                break
            if status in _TERMINAL_BAD:
                raise RuntimeError(str(body.get("error") or f"engine job {status}"))
            if time.monotonic() > deadline:
                raise RuntimeError(f"engine job not terminal within {max_wait:.0f}s (status={status})")
            await asyncio.sleep(caps.POLL_INTERVAL_S)

        file_path = body.get("file_path") or (body.get("file_paths") or [None])[0]
        if not file_path:
            raise RuntimeError(f"no file_path in engine response: {body}")
        for _ in range(10):
            if os.path.isfile(file_path):
                break
            await asyncio.sleep(1.0)
        if not os.path.isfile(file_path):
            raise RuntimeError(f"engine reported completion but file missing: {file_path}")
        job["file_path"] = file_path

        # latent artifacts live next to the mp4 (written at decode entry)
        if req.export_state:
            base_out = os.path.splitext(file_path)[0]
            spath = base_out + ".state.safetensors"
            mpath = base_out + ".state.manifest.json"
            for _ in range(30):
                if os.path.isfile(spath) and os.path.isfile(mpath):
                    break
                await asyncio.sleep(2.0)
            if os.path.isfile(spath) and os.path.isfile(mpath):
                sha, nbytes = await asyncio.to_thread(_sha256_file, spath)
                try:
                    with open(mpath, encoding="utf-8") as f:
                        manifest = json.load(f)
                    protocol = manifest.get("protocol", "")
                    shape = (manifest.get("tensor_spec", {})
                             .get("video.latent", {}).get("shape"))
                except Exception:
                    protocol, shape = "", None
                job["state_path"] = spath
                job["manifest_path"] = mpath
                job["latent_meta"] = {
                    "protocol": protocol, "shape": shape,
                    "sha256": sha, "bytes": nbytes, "upload_status": "ok",
                }
            else:
                job["latent_meta"] = {"upload_status": "failed"}

        job["status"] = "completed"
        job["elapsed_s"] = round(time.time() - t0, 3)
    except Exception as exc:  # noqa: BLE001
        job["status"] = "failed"
        job["error"] = str(exc)
        job["elapsed_s"] = round(time.time() - t0, 3)
    finally:
        for p in temp_files:
            try:
                os.remove(p)
            except OSError:
                pass


async def _sweep_loop() -> None:
    while True:
        await asyncio.sleep(caps.SWEEP_INTERVAL_S)
        now = time.time()
        for job_id in list(JOBS):
            job = JOBS[job_id]
            ts = job.get("elapsed_s") and (job.get("completed_at") or job.get("created_at", 0))
            anchor = job.get("completed_at") or job.get("created_at", 0)
            if now - float(anchor or ts or now) > caps.ARTIFACT_TTL_S:
                shutil.rmtree(os.path.join(caps.OUT_ROOT, job_id), ignore_errors=True)
                JOBS.pop(job_id, None)


def _ensure_sweeper() -> None:
    """Lazily start the TTL sweeper on the first /generate (this venv's
    FastAPI lacks add_event_handler, so no startup hook)."""
    if getattr(_ensure_sweeper, "_started", False):
        return
    if not any(getattr(t, "_h3_sweeper", False) for t in _BG_TASKS):
        task = asyncio.get_running_loop().create_task(_sweep_loop())
        task._h3_sweeper = True
        _BG_TASKS.add(task)
    _ensure_sweeper._started = True


# ── Routes (cluster ingress shape) ──


@cluster_router.get("/health")
async def cluster_health():
    return {"status": "ok", "service": caps.SERVICE_NAME}


@cluster_router.post("/generate")
async def cluster_generate(request: Request):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(422, "request body is not valid JSON")
    if not isinstance(body, dict):
        raise HTTPException(422, "request body must be a JSON object")
    return await cluster_generate_core(body, request)


async def cluster_generate_core(body: dict, request: Request) -> Response:
    """cluster 形态 /generate 核心——media v1 分发层（media_v1_routes）与本
    路由共用。分发路径不受 ApiKeyMiddleware 保护，鉴权在此强制。"""
    from .media_v1_routes import _require_cluster_key
    _require_cluster_key(request)
    extra_keys = [k for k in body if k not in _REQUEST_FIELDS]
    if extra_keys:
        logging.getLogger("sglang_h3_media_api").warning(
            "generate: deleting extra business fields from request: %s",
            sorted(extra_keys),
        )
        body = {k: v for k, v in body.items() if k in _REQUEST_FIELDS}
    try:
        req = MinimaxH3Request(**body)
    except ValidationError as e:
        raise HTTPException(422, e.errors())
    try:
        req.validate_conditions()
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not any(c.role == "reference" for c in req.conditions):
        raise HTTPException(
            400, "task ref2va requires at least one reference condition")

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "pending",
        "created_at": time.time(),
        "request": req.model_dump(),
    }
    _ensure_sweeper()
    task = asyncio.create_task(_run_job(job_id, req))
    _BG_TASKS.add(task)
    task.add_done_callback(_BG_TASKS.discard)
    return Response(
        content=json.dumps({"job_id": job_id, "status": "pending"}),
        status_code=202, media_type="application/json",
        headers={"X-Job-Id": job_id, "Location": f"/{job_id}/status"},
    )


def _get_job(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job


@cluster_router.get("/{job_id}/status")
async def cluster_job_status(job_id: str, request: Request):
    from .media_v1_routes import _require_cluster_key
    _require_cluster_key(request)
    job = _get_job(job_id)
    return {
        "job_id": job_id,
        "status": job["status"],
        "created_at": float(job.get("created_at", 0)),
    }


def _base_url(request: Request) -> str:
    base = caps.PUBLIC_BASE or str(request.base_url)
    return base if base.endswith("/") else base + "/"


def _latent_body(job: dict[str, Any], base: str) -> dict[str, Any]:
    meta = job.get("latent_meta")
    if not meta:
        return {}
    if meta.get("upload_status") != "ok":
        return {"upload_status": meta.get("upload_status")}
    return {
        "url": f"{base}files/{job['job_id']}/state.safetensors",
        "manifest_url": f"{base}files/{job['job_id']}/state.manifest.json",
        "protocol": meta.get("protocol", ""),
        "shape": meta.get("shape"),
        "sha256": meta.get("sha256", ""),
        "bytes": int(meta.get("bytes", 0)),
        "upload_status": "ok",
    }


@cluster_router.get("/{job_id}")
async def cluster_job_result(job_id: str, request: Request):
    from .media_v1_routes import _require_cluster_key
    _require_cluster_key(request)
    job = _get_job(job_id)
    if job["status"] == "completed":
        base = _base_url(request)
        body = {
            "job_id": job_id,
            "status": "completed",
            "url": f"{base}files/{job_id}/video.mp4",
            "elapsed_s": float(job.get("elapsed_s", 0)),
        }
        latent = _latent_body(job, base)
        if latent:
            body["latent"] = latent
        return Response(
            content=json.dumps(body),
            media_type="application/json",
            headers={"X-Processing-Time-S": str(job.get("elapsed_s", ""))},
        )
    if job["status"] == "failed":
        raise HTTPException(410, job.get("error", "Unknown error"))
    raise HTTPException(202, f"Job not complete: {job['status']}")


async def _serve_artifact(job_id: str, kind: str, media_type: str, path: str):
    job = _get_job(job_id)
    if job["status"] == "failed":
        raise HTTPException(410, "Job failed; no artifact available")
    if job["status"] != "completed":
        raise HTTPException(202, f"Job not complete: {job['status']}")
    if not path or not os.path.isfile(path):
        raise HTTPException(410, "artifact no longer available (expired or missing)")
    return FileResponse(path, media_type=media_type)


@cluster_router.get("/files/{job_id}/video.mp4")
async def cluster_artifact_video(job_id: str):
    return await _serve_artifact(
        job_id, "video", "video/mp4", JOBS.get(job_id, {}).get("file_path", ""))


@cluster_router.get("/files/{job_id}/state.safetensors")
async def cluster_artifact_state(job_id: str):
    return await _serve_artifact(
        job_id, "state", "application/octet-stream",
        JOBS.get(job_id, {}).get("state_path", ""))


@cluster_router.get("/files/{job_id}/state.manifest.json")
async def cluster_artifact_manifest(job_id: str):
    return await _serve_artifact(
        job_id, "manifest", "application/json",
        JOBS.get(job_id, {}).get("manifest_path", ""))


# ── API key middleware (local addition, unchanged from 2026-11-19 morning) ──


class ApiKeyMiddleware:
    """Require a static API key on every route except health probes and CORS
    preflights. Enabled only when MEDIA_API_KEY is set."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "").rstrip("/") or "/"
        if (
            scope.get("method") == "OPTIONS"
            or path in caps.AUTH_EXEMPT_PATHS
            or any(path.startswith(p.rstrip("/")) for p in caps.AUTH_EXEMPT_PREFIXES)
            or any(pattern.fullmatch(path) for pattern in caps.AUTH_EXEMPT_PATTERNS)
        ):
            await self.app(scope, receive, send)
            return
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", [])
        }
        presented = ""
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            presented = auth[7:].strip()
        if not presented:
            presented = headers.get("x-api-key", "").strip()
        if presented and secrets.compare_digest(presented, caps.API_KEY):
            await self.app(scope, receive, send)
            return
        body = json.dumps(
            {
                "error": {
                    "type": "user_error",
                    "message": "invalid or missing API key",
                    "status_code": 401,
                }
            }
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"www-authenticate", b'Bearer realm="media"'),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


# ── Installation: strip engine built-ins that would shadow these routes ──

_LEGACY_COMPAT_PATHS = frozenset({"/generate", "/{job_id}", "/{job_id}/status"})

_STRIP_ROUTES = frozenset(
    {
        ("POST", "/generate"),
        ("GET", "/health"),
        ("GET", "/{job_id}"),
        ("GET", "/{job_id}/status"),
        ("GET", "/jobs"),
        ("DELETE", "/{job_id}"),
    }
)


def _strip_child_routes(router) -> int:
    removed = 0
    kept = []
    for route in router.routes:
        methods = getattr(route, "methods", None) or set()
        path = getattr(route, "path", None)
        if path and any((method, path) in _STRIP_ROUTES for method in methods):
            removed += 1
            continue
        kept.append(route)
    if removed:
        router.routes[:] = kept
    return removed


def install_cluster_routes(app) -> None:
    import logging

    logger = logging.getLogger("sglang_h3_media_api")
    removed_containers = []
    removed_children = 0
    kept_top = []
    for route in list(app.router.routes):
        inner = getattr(route, "original_router", None)
        if inner is not None and hasattr(inner, "routes"):
            # media v1 路由表（含 /generate、/{job_id} 家族，issubset 会误中）——保留。
            if getattr(inner, "is_media_v1_router", False):
                kept_top.append(route)
                continue
            paths = {getattr(r, "path", None) for r in inner.routes}
            if paths and _LEGACY_COMPAT_PATHS.issubset(paths):
                removed_containers.append(
                    sorted(p for p in paths if p in _LEGACY_COMPAT_PATHS)
                )
                continue
            removed_children += _strip_child_routes(inner)
            kept_top.append(route)
            continue
        kept_top.append(route)
    app.router.routes[:] = kept_top
    app.include_router(cluster_router)
    logger.warning(
        "h3 cluster-shaped routes installed: removed legacy containers=%s "
        "stripped child routes=%d",
        removed_containers,
        removed_children,
    )


def wrap_create_app(original_fn, server_args):
    app = original_fn(server_args)
    self_base = os.environ.get("MEDIA_ENGINE_BASE")
    if not self_base:
        port = getattr(server_args, "port", None)
        if port:
            self_base = f"http://127.0.0.1:{port}"
            caps.ENGINE_BASE = self_base
    # media v1 完整合同（原 :30119 h3-latent 层）并入引擎端口：facade 初始化
    # （配置无效即抛错、引擎拒启）→ 异常兜底 → 路由挂载（必须先于 cluster 路由，
    # 分发层优先匹配）→ cluster 门面安装。
    from . import media_v1_routes
    media_v1_routes.init_media_facade(self_base or "")
    media_v1_routes.register_exception_handlers(app)
    app.include_router(media_v1_routes.media_router)
    install_cluster_routes(app)
    if caps.API_KEY:
        app.add_middleware(ApiKeyMiddleware)
        import logging

        logging.getLogger("sglang_h3_media_api").warning(
            "api key auth enabled: exempt=%s (MEDIA_API_KEY set)",
            sorted(caps.AUTH_EXEMPT_PATHS),
        )
    return app
