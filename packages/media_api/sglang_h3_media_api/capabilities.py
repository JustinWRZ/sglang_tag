"""Capability constants for the cluster-entry-shaped facade.

2026-11-19 rewrite: the facade now mirrors the ray cluster ingress
(minimax_h3 @ :8000/minimax_h3) API shape instead of the media v1 spec.
Backups of the previous media-v1 version: *.bak_clustermode / *.bak_apiauth.
"""

from __future__ import annotations

import os

SERVICE_NAME = "minimax_h3"
API_NAME = "media"
API_VERSION = "1"

# ── API key auth (local addition; empty MEDIA_API_KEY disables) ──
API_KEY = os.environ.get("MEDIA_API_KEY", "")
AUTH_EXEMPT_PATHS = frozenset({"/health", "/liveness"})
# Artifact downloads stay open (uuid4 unguessable + TTL): result.url must be
# GET-able without headers, mirroring the cluster's open S3 urls.
AUTH_EXEMPT_PREFIXES = ("/files/",)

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
