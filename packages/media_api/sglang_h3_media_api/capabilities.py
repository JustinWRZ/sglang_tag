"""Capability constants for the engine-port facade.

2026-11-19: cluster-entry shape (ray ingress parity) — mirrors the ray
cluster ingress (minimax_h3 @ :8000/minimax_h3) API shape.
2026-11-27: media v1 B.1-B.7 full contract merged into the engine port
(the former standalone :30119 h3-latent layer); latent knobs and media
route exemptions added below. Both contracts coexist, dispatched by
request shape (see media_v1_routes).
"""

from __future__ import annotations

import os
import re

SERVICE_NAME = "minimax_h3"
API_NAME = "media"
API_VERSION = "1"


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise RuntimeError(f"{name} 需为整数: {raw!r}") from None


# ── API key auth (local addition; empty MEDIA_API_KEY disables) ──
API_KEY = os.environ.get("MEDIA_API_KEY", "")
AUTH_EXEMPT_PATHS = frozenset({"/health", "/liveness", "/healthz", "/v1/prefixes"})
# Artifact downloads stay open (uuid4 unguessable + TTL): result.url must be
# GET-able without headers, mirroring the cluster's open S3 urls.
# media v1 取件路径自带 HMAC 签名（/media-files/、/media-state/、/v1/prefix-files/）；
# /v1/jobs/ 与 /v1/prefixes 为 media 层合同路径——引擎原生 /v1/videos 不在豁免内。
AUTH_EXEMPT_PREFIXES = ("/files/", "/media-files/", "/media-state/",
                        "/v1/prefix-files/", "/v1/jobs/")
# 分发路径（/{job_id} 与 /{job_id}/status）按 ID 形状分发：hex32 → media v1
# （鉴权自理），uuid → cluster（处理器内强制 MEDIA_API_KEY）。仅放行
# hex/连字符形状的作业 ID，避免误开 /docs 等任意单段路径。
AUTH_EXEMPT_PATTERNS = tuple(re.compile(p) for p in (
    r"/[0-9a-fA-F-]{8,}",
    r"/[0-9a-fA-F-]{8,}/status",
))

# ── Sampling recipe (T3 engine pairing; equals the ray 5090 replica.
#    PRO6000 ingress uses a 7-step turbo-lora recipe — engine-intrinsic,
#    not part of the API shape.) ──
SAMPLER = "er_sde"
STEPS = 8
SIGMAS = (1.0, 0.9844, 0.9627, 0.9304, 0.878, 0.7579, 0.5527, 0.2368, 0.0)

# ── Job / artifact storage ──
OUT_ROOT = os.environ.get(
    "MEDIA_OUT_ROOT",
    "/mnt/lv2t/h3_latent_test/h3_sglang_v0.5.22/outputs_cluster",
)
ARTIFACT_TTL_S = float(os.environ.get("MEDIA_ARTIFACT_TTL_S", "86400"))
SWEEP_INTERVAL_S = float(os.environ.get("MEDIA_SWEEP_INTERVAL_S", "3600"))

# ── Asset download (conditions[].uri / continuation state_url are HTTP URLs;
#    the engine only accepts local paths) ──
DOWNLOAD_TIMEOUT_S = float(os.environ.get("MEDIA_DOWNLOAD_TIMEOUT_S", "120"))
# Engine submission timeout (engine queues fast; downloads happen before)
SUBMIT_TIMEOUT_S = float(os.environ.get("MEDIA_SUBMIT_TIMEOUT_S", "120"))
POLL_INTERVAL_S = 2.0
# Engine completion wait: duration*rate + fixed headroom (seconds)
POLL_RATE_S_PER_S = 150.0
POLL_BASE_S = 900.0

# ── Self-call base (the facade talks to its own engine over localhost HTTP,
#    reusing the engine's native /v1/videos behind the auth middleware).
#    Filled at wrap_create_app time from server_args. ──
ENGINE_BASE = os.environ.get(
    "MEDIA_ENGINE_BASE", "http://127.0.0.1:30314"
)

# Optional public base for result urls (default: requesting client's base_url)
PUBLIC_BASE = os.environ.get("MEDIA_PUBLIC_BASE", "")

# ── media v1 / latent facade（原 :30119 h3-latent 独立服务合并进引擎端口）──
# 数据目录/凭据/保留期与原服务同名同义（/etc/business/h3-latent.env 经
# business-runtime.service 的 EnvironmentFile 注入引擎进程）。
LATENT_ROOT = os.environ.get("H3_LATENT_ROOT", "/var/lib/business/h3-latent")
LATENT_TOKEN = os.environ.get("H3_LATENT_TOKEN", "")
LATENT_RETENTION_DAYS = _int_env("H3_LATENT_RETENTION_DAYS", 30)
LATENT_PREFIX_HOURS = _int_env("H3_LATENT_PREFIX_HOURS", 24)
# internal（签名 URL 基址）/engine（自回环门面）缺省推导自引擎自身端口，
# 在 wrap_create_app 传入 self_base 后生效（见 media_v1_routes.init_media_facade）。
MEDIA_INTERNAL_URL = os.environ.get("H3_LATENT_INTERNAL_URL", "")
MEDIA_ENGINE_URL = os.environ.get("H3_MEDIA_ENGINE_URL", "")
MEDIA_PUBLIC_URL = os.environ.get("H3_MEDIA_PUBLIC_URL", "")
