"""media v1 / latent 合同端到端测试（原 business-runtime tests/test_h3_latent.py 迁入）。

不依赖 sglang 引擎与模型：
- Store 层（张量合同/幂等/过期清扫）直测核心模块；
- HTTP 层以 FastAPI + uvicorn 进程内承载 media_v1_routes（对齐引擎挂载形态），
  cluster 门面以 ThreadingHTTPServer 假引擎模拟（自回环合同与真实插件一致）。

运行（需带 fastapi/uvicorn 的解释器，如 sglang venv）：
  cd packages/media_api && python -m unittest discover -s tests -v
"""

import importlib
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sglang_h3_media_api import capabilities as caps  # noqa: E402
from sglang_h3_media_api import media_v1_routes  # noqa: E402
from sglang_h3_media_api.latent_store import (  # noqa: E402
    DAY, PROTOCOL, LatentError, Store, encode, make_bundle, sha, tensors,
)
from sglang_h3_media_api.media_v1 import probe_video  # noqa: E402

TOKEN = "test-credential-" * 3
ENGINE_KEY = "engine-secret-" * 3


def _restart_facade(env: dict) -> object:
    """按测试需求重配环境并重建 facade（caps 为 import 期常量，经 reload 生效；
    reload 同时复位 media_v1_routes 的单例）。"""
    for key, value in env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    importlib.reload(caps)
    module = importlib.reload(media_v1_routes)
    module.init_media_facade(env["H3_LATENT_INTERNAL_URL"])
    return module


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(directory.name, "http://worker.invalid")
        snapshot = dict(os.environ)
        self.addCleanup(lambda: os.environ.clear() or os.environ.update(snapshot))

    def export(self, job, offset=0, created=None):
        output = self.store.exports / job
        output.mkdir(exist_ok=True)
        video_shape, audio_shape = [1, 24, 7, 48, 84], [2, 32, 37]
        pixels = b"".join(struct.pack("<f", offset + channel * 100 + slot) * (48 * 84)
                          for channel in range(24) for slot in range(7))
        raw = make_bundle(video_shape, pixels, audio_shape)
        manifest = {
            "protocol": PROTOCOL, "artifact_kind": "h3-native-av-state",
            "created_at_unix": time.time() if created is None else created,
            "tensor_spec": {
                "video.latent": {"shape": video_shape, "dtype": "torch.float32"},
                "audio.latent": {"shape": audio_shape, "dtype": "torch.float32"},
            },
            "sampling": {"sampler": "euler"}, "geometry": {"latent_t": 7},
            "video_timeline": {"frame_count": 22, "video_latent_t": 7, "fps": 24},
            "audio_timeline": {"audio_latent_t": 37},
            "validity": {"final_denoised_pre_decode": True},
            "delivery": {"state_file": "private-path"},
        }
        (output / "a.state.safetensors").write_bytes(raw)
        (output / "a.state.manifest.json").write_bytes(encode(manifest))

    def recipe(self, sources):
        segments = []
        for index, record in enumerate(sources):
            start, end = ([1, 3] if index == 0 else [2, 7]) if len(sources) == 2 else [0, 7]
            segments.append({
                "source_shot_id": str(index), "source_story_index": index,
                "observed_frame": 21, "state_authority": "fixture",
                "state_sha256": record["sha256"], "latent_range": [start, end], "latent_slots": end - start,
            })
        recipe = {
            "status": "requires_materialization", "assembly": "temporal_concat",
            "audio_policy": "do_not_copy_source_audio", "anchor_latent_frames": 7,
            "prefix_frames": 22, "segments": segments,
        }
        recipe["recipe_sha256"] = sha(encode(recipe))
        return recipe, {str(index): record["artifact_id"] for index, record in enumerate(sources)}

    def test_channel_order_and_idempotency(self):
        self.export("job-a")
        self.export("job-b", 1000)
        a, b = self.store.archive("job-a"), self.store.archive("job-b")
        self.assertEqual(a["manifest"]["delivery"], {})
        recipe, sources = self.recipe([a, b])
        result = self.store.compose(recipe, sources)
        self.assertEqual(result, self.store.compose(recipe, sources))
        self.assertLessEqual(result["expires_at"], min(a["expires_at"], b["expires_at"]))
        raw = self.store.paths(result["artifact_id"])[0].read_bytes()
        self.assertEqual(result["sha256"], sha(raw))
        output = tensors(raw)
        pixels = output["video.latent"][1]
        for channel in (0, 17, 23):
            values = [struct.unpack_from("<f", pixels, (channel * 7 + slot) * 48 * 84 * 4)[0]
                      for slot in range(7)]
            self.assertEqual(values, [100 * channel + offset for offset in (1, 2, 1002, 1003, 1004, 1005, 1006)])
        self.assertFalse(any(output["audio.latent"][1]))
        reopened = Store(self.store.root, self.store.internal_url)
        self.assertEqual(a, reopened.archive("job-a"))

    def test_rejects_wrong_digest_and_corrupt_source(self):
        self.export("job-a")
        record = self.store.archive("job-a")
        recipe, sources = self.recipe([record])
        modified = {**recipe, "prefix_frames": 39}
        with self.assertRaisesRegex(LatentError, "摘要"):
            self.store.compose(modified, sources)
        path = self.store.paths(record["artifact_id"])[0]
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(LatentError, "来源校验失败"):
            self.store.compose(recipe, sources)

    def test_expires_by_generation_time_and_keeps_video(self):
        self.export("job-old", created=time.time() - 30 * DAY - 5)
        output = self.store.exports / "job-old"
        (output / "a.mp4").write_bytes(b"video")
        with self.assertRaises(LatentError) as context:
            self.store.archive("job-old")
        self.assertEqual(context.exception.code, "LATENT_EXPIRED")
        self.store.sweep()
        self.assertEqual([file.name for file in output.iterdir()], ["a.mp4"])
        with self.assertRaises(LatentError) as context:
            self.store.archive("job-old")
        self.assertEqual(context.exception.code, "LATENT_EXPIRED")

        self.export("job-live")
        record = self.store.archive("job-live")
        prefix = self.store.compose(*self.recipe([record]))
        tensor, manifest, receipt = self.store.paths(prefix["artifact_id"])
        data = json.loads(receipt.read_bytes())
        data["expires_at"] = 1
        receipt.write_bytes(encode(data))
        self.store.sweep()
        self.assertFalse(tensor.exists())
        self.assertFalse(manifest.exists())
        self.assertEqual(self.store.archive("job-live"), record)

    # ── ASGI 服务测试基建 ──

    def serve_routes(self, engine_url=None, public_url=None, api_key=None):
        """起一个承载 media_v1_routes 的 uvicorn 线程（对齐引擎挂载形态）。
        返回 (server, module, base)。"""
        import uvicorn
        from fastapi import FastAPI
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        module = _restart_facade({
            "H3_LATENT_TOKEN": TOKEN,
            "H3_LATENT_ROOT": str(self.store.root),
            "H3_LATENT_INTERNAL_URL": base,
            "H3_MEDIA_PUBLIC_URL": public_url or base,
            "H3_MEDIA_ENGINE_URL": engine_url,
            "MEDIA_API_KEY": api_key,
        })
        app = FastAPI()
        module.register_exception_handlers(app)
        app.include_router(module.media_router)
        server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="error", lifespan="off"))
        threading.Thread(target=server.run, daemon=True).start()
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.05)
        else:
            self.fail("ASGI service did not start")
        return server, module, base

    def test_http_archive_and_signed_prefix(self):
        self.export("job-a")
        server, _, base = self.serve_routes()

        def call(url, data=None, authorized=True, binary=False):
            headers = {"Authorization": f"Bearer {TOKEN}"} if authorized else {}
            request = urllib.request.Request(
                url, data=None if data is None else encode(data), headers=headers)
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.read() if binary else json.load(response)

        self.assertEqual(call(base + "/healthz")["protocol"], PROTOCOL)
        # media_token 鉴权已停用:无凭据请求同样放行(与 media_v1_routes 中
        # 被注释的 401 拦截保持一致;恢复鉴权时把此断言改回 401)。
        self.assertEqual(call(base + "/v1/jobs/job-a/latent", authorized=False)["status"], "stored")
        source = call(base + "/v1/jobs/job-a/latent")
        recipe, sources = self.recipe([source])
        prefix = call(base + "/v1/prefixes", {"recipe": recipe, "sources": sources})
        self.assertEqual(sha(call(prefix["url"], authorized=False, binary=True)), prefix["sha256"])
        self.assertEqual(call(prefix["manifest_url"], authorized=False), prefix["manifest"])
        with self.assertRaisesRegex(urllib.error.HTTPError, "401"):
            call(re.sub(r"/[0-9a-f]{64}$", "/unauthorized", prefix["url"]), authorized=False)

    def test_media_contract_and_latent_chain(self):
        """media v1 对外合同：提交/状态/信封 extra.latent_id/ID 续接/DELETE//jobs。"""
        submissions = []
        hold = {"name": None}
        # 141 帧(5.875s)真视频 + 正弦音轨:交付裁切的实拍对象
        real_video_path = Path(self.store.root) / "crop_fixture.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                        "-i", "testsrc=size=320x240:rate=24", "-f", "lavfi",
                        "-i", "sine=frequency=440:sample_rate=44100",
                        "-frames:v", "141", "-c:v", "libx264", "-preset", "ultrafast",
                        "-c:a", "aac", "-shortest", str(real_video_path)],
                       check=True, capture_output=True, timeout=120)
        real_video_bytes = real_video_path.read_bytes()

        def make_bundle_files(anchor=None, slots=7):
            video_shape, audio_shape = [1, 24, slots, 48, 84], [2, 32, 37]
            size = 24 * slots * 48 * 84 * 4
            pixels = (bytes(range(256)) * (size // 256 + 1))[:size]
            raw = make_bundle(video_shape, pixels, audio_shape)
            manifest = {
                "protocol": PROTOCOL, "artifact_kind": "h3-native-av-state",
                "created_at_unix": time.time(),
                "tensor_spec": {
                    "video.latent": {"shape": video_shape, "dtype": "torch.float32"},
                    "audio.latent": {"shape": audio_shape, "dtype": "torch.float32"},
                },
                "sampling": {"sampler": "euler"}, "geometry": {"latent_t": slots},
                "video_timeline": {"frame_count": (slots - 2) // 5 * 17 + 5,
                                   "video_latent_t": slots, "fps": 24},
                "audio_timeline": {"audio_latent_t": 37},
                "validity": {"final_denoised_pre_decode": True},
                "delivery": {},
                "continuation": ({"resolved_anchor_latent_frames": anchor} if anchor else None),
            }
            return raw, manifest

        class Engine(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, status, value, content_type="application/json"):
                data = value if isinstance(value, bytes) else encode(value)
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def authorized(self):
                return self.headers.get("Authorization") == f"Bearer {ENGINE_KEY}"

            def route(self):
                path = urlsplit(self.path).path
                parts = path.strip("/").split("/")
                jobs = engine_jobs
                if self.command == "GET" and path == "/health":
                    return self.reply(200, {"status": "ok", "service": "minimax_h3"})
                if self.command == "POST" and path == "/generate":
                    if not self.authorized():
                        return self.reply(401, {"detail": "unauthorized"})
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    submissions.append(body)
                    job_id = f"{uuid.uuid4().hex}"
                    # prompt=crop-me → 42 槽(合法 T,(40)%5==0;141 帧)真视频,验证交付裁切
                    cropme = body.get("prompt") == "crop-me"
                    raw, manifest = make_bundle_files(
                        anchor=(body.get("h3_continuation") or {}).get("anchor_latent_frames"),
                        slots=42 if cropme else 7)
                    jobs[job_id] = {"status": "completed", "created_at": time.time(),
                                    "request": body, "raw": raw, "manifest": manifest,
                                    "video": (real_video_bytes if cropme
                                              else b"mock media video mp4")}
                    return self.reply(202, {"job_id": job_id, "status": "pending"})
                if self.command == "GET" and len(parts) == 3 and parts[0] == "files":
                    job = jobs.get(parts[1])
                    if job is None:
                        return self.reply(404, {"detail": "no job"})
                    name = parts[2]
                    if name == "video.mp4":
                        return self.reply(200, job["video"], "video/mp4")
                    if name == "state.safetensors":
                        return self.reply(200, job["raw"], "application/octet-stream")
                    if name == "state.manifest.json":
                        return self.reply(200, job["manifest"])
                    return self.reply(404, {"detail": "no file"})
                if self.command == "GET" and parts and parts[0] in jobs:
                    if not self.authorized():
                        return self.reply(401, {"detail": "unauthorized"})
                    job = jobs[parts[0]]
                    if len(parts) == 2 and parts[1] == "status":
                        if hold["name"] == parts[0]:
                            return self.reply(200, {"job_id": parts[0], "status": "pending",
                                                    "created_at": job["created_at"]})
                        return self.reply(200, {"job_id": parts[0], "status": job["status"],
                                                "created_at": job["created_at"]})
                    if len(parts) == 1:
                        if job["status"] == "completed":
                            return self.reply(200, {"job_id": parts[0], "status": "completed",
                                                    "elapsed_s": 1.5})
                        return self.reply(202, {"detail": "running"})
                return self.reply(404, {"detail": "no route"})

            do_GET = route
            do_POST = route

        engine_jobs: dict = {}
        engine = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
        self.addCleanup(engine.server_close)
        threading.Thread(target=engine.serve_forever, daemon=True).start()

        server, _, base = self.serve_routes(
            engine_url=f"http://127.0.0.1:{engine.server_port}",
            api_key=ENGINE_KEY,
        )

        def call(path, data=None, auth=True, binary=False, method=None):
            url = path if path.startswith("http://") else base + path
            headers = {"Authorization": f"Bearer {TOKEN}"} if auth else {}
            request = urllib.request.Request(url, data=encode(data) if data is not None else None,
                                             headers=headers, method=method)
            with urllib.request.urlopen(request, timeout=15) as response:
                payload = response.read()
                return payload if binary else json.loads(payload)

        def failing(path, data=None, method=None):
            request = urllib.request.Request(base + path, data=encode(data) if data is not None else None,
                                             headers={"Authorization": f"Bearer {TOKEN}"}, method=method)
            try:
                with urllib.request.urlopen(request, timeout=15) as response:
                    return response.status, json.load(response)
            except urllib.error.HTTPError as error:
                return error.code, json.loads(error.read())

        health = call("/health", auth=False)
        self.assertEqual(health["api_version"], "1")
        self.assertEqual(health["service"], "minimax_h3")
        self.assertEqual(health["modalities"], ["video"])
        self.assertEqual(health["mode"], "sync+background")

        good = {"prompt": "fixture", "seed": 42,
                "assets": [{"type": "image", "url": "http://127.0.0.1:9/ref.png"}],
                "output": {"ratio": "16:9", "duration": 5}}
        for mutate, loc in (
                ({"negative_prompt": "x"}, ["negative_prompt"]),
                ({"batch": 2}, ["batch"]),
                ({"n": 1}, ["n"]),
                ({"model": "other"}, ["model"]),
                ({"job_id": "zz"}, ["job_id"]),
                ({"output": {"style": "vivid"}}, ["output", "style"]),
                ({"output": {"short_edge": 512}}, ["output", "short_edge"]),
                ({"assets": []}, ["assets"]),
                ({"assets": [{"type": "mask", "url": "http://x/a.png"}]}, ["assets", "0", "type"]),
        ):
            status, body = failing("/generate", {**good, **mutate})
            self.assertEqual(status, 422, f"{mutate}")
            self.assertEqual(body["error"], "validation_error")
            self.assertIn(loc, [error["loc"] for error in body["errors"]], f"{mutate}")

        job_a = uuid.uuid4().hex
        status, body = failing("/generate", {**good, "job_id": job_a, "extra": {"lead_trim": 0}})
        self.assertEqual(status, 202)
        self.assertEqual(body, {"job_id": job_a, "status": "pending", "model": "minimax_h3"})
        status, body = failing("/generate", {**good, "job_id": job_a, "prompt": "changed",
                                             "extra": {"lead_trim": 0}})
        self.assertEqual(status, 409)

        state = call(f"/{job_a}/status?wait=10")
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["stage"], "done")
        self.assertIsNone(state["progress"])
        self.assertIsNone(state["started_at"])
        self.assertIsNotNone(state["completed_at"])

        result = call(f"/{job_a}")
        artifact = result["artifacts"][0]
        self.assertEqual(artifact["type"], "video")
        self.assertEqual(artifact["mime_type"], "video/mp4")
        self.assertEqual(artifact["seed"], 42)
        self.assertEqual(call(artifact["url"], auth=False, binary=True), b"mock media video mp4")
        latent_a = result["extra"]["latent_id"]
        self.assertTrue(latent_a.startswith("source-"))
        self.assertIn("latent_expires_at", result["extra"])
        descriptor = call(f"/v1/jobs/{job_a}/latent")
        self.assertEqual(descriptor["artifact_id"], latent_a)

        # 同步等待（background=false）→ 引擎即时完成 → 200 B5 信封。
        job_sync = uuid.uuid4().hex
        sync_result = call("/generate", {**good, "job_id": job_sync,
                                         "background": False, "extra": {"lead_trim": 0}})
        self.assertEqual(sync_result["status"], "completed")
        self.assertTrue(sync_result["extra"]["latent_id"].startswith("source-"))

        job_b = uuid.uuid4().hex
        status, body = failing("/generate", {**good, "job_id": job_b,
                                             "extra": {"latent_id": latent_a, "lead_trim": 1}})
        self.assertEqual(status, 202)
        continuation = submissions[-1].get("h3_continuation")
        self.assertEqual(continuation["anchor_latent_frames"], 7)
        self.assertTrue(continuation["state_url"].endswith(".safetensors") or "sig=" in continuation["state_url"])
        with urllib.request.urlopen(continuation["state_url"], timeout=10) as state_file:
            fetched = state_file.read()
        self.assertEqual(sha(fetched), continuation["state_sha256"])
        result_b = call(f"/{job_b}")
        self.assertTrue(result_b["extra"]["latent_id"].startswith("source-"))
        receipt = call(f"/v1/jobs/{job_b}/latent")["manifest"].get("continuation") or {}
        self.assertEqual(receipt.get("resolved_anchor_latent_frames"), 7)

        # 切片合同：形态2（ID+单切片）与形态3（多来源多段拼接，数组序=剧情序）。
        source_b = call(f"/v1/jobs/{job_b}/latent")["artifact_id"]
        job_d = uuid.uuid4().hex
        status, _ = failing("/generate", {**good, "job_id": job_d, "extra": {
            "latent_id": latent_a, "latent_range": [0, 7], "lead_trim": 1}})
        self.assertEqual(status, 202)
        job_e = uuid.uuid4().hex
        status, _ = failing("/generate", {**good, "job_id": job_e, "extra": {
            "lead_trim": 1,
            "segments": [
                {"latent_id": latent_a, "latent_range": [0, 2]},
                {"latent_id": source_b, "latent_range": [2, 7]},
            ]}})
        self.assertEqual(status, 202)
        cont = submissions[-1].get("h3_continuation") or {}
        self.assertEqual(cont.get("anchor_latent_frames"), 7)
        with urllib.request.urlopen(cont["state_url"], timeout=10) as state_file:
            fetched = state_file.read()
        self.assertEqual(sha(fetched), cont["state_sha256"])
        # 结构负例 → 422 校验结构（loc 精确）。
        for extra_mutate, loc in (
            ({"segments": []}, ["extra", "segments"]),
            ({"anchor_latent_frames": 5}, ["extra", "anchor_latent_frames"]),
            ({"segments": [{"latent_id": latent_a, "range": [0, 2]}]},
             ["extra", "segments", "0", "latent_range"]),
            ({"latent_id": latent_a, "latent_range": [5, 2]}, ["extra", "latent_range"]),
            ({"segments": [{"latent_id": latent_a, "latent_range": [0, 2]}], "latent_id": latent_a},
             ["extra", "segments"]),
        ):
            status, body = failing("/generate", {**good, "extra": extra_mutate})
            self.assertEqual(status, 422, f"{extra_mutate}")
            self.assertIn(loc, [error["loc"] for error in body["errors"]], f"{extra_mutate}")
        # 运行期负例 → 422 LATENT_CONTRACT_INVALID（越界/档位外/档位不符）。
        for extra_mutate in (
            {"segments": [{"latent_id": latent_a, "latent_range": [0, 99]}], "lead_trim": 1},
            {"latent_id": latent_a, "latent_range": [0, 3], "lead_trim": 1},
            {"latent_id": latent_a, "latent_range": [0, 7], "anchor_latent_frames": 12, "lead_trim": 1},
        ):
            status, body = failing("/generate", {**good, "extra": extra_mutate})
            self.assertEqual(status, 422, f"{extra_mutate}")
            self.assertEqual(body["code"], "LATENT_CONTRACT_INVALID")

        # 交付裁切:单段(尾7槽) + lead_trim=1(全裁) → 引擎目标 6s;141 帧裁 22 → 交付 119。
        job_f = uuid.uuid4().hex
        status, _ = failing("/generate", {**good, "job_id": job_f, "prompt": "crop-me",
                                          "extra": {"latent_id": latent_a, "lead_trim": 1}})
        self.assertEqual(status, 202)
        self.assertEqual(submissions[-1]["target"]["duration_seconds"], 6)
        result_f = call(f"/{job_f}")
        delivery = result_f["extra"]["delivery"]
        self.assertEqual(delivery["status"], "applied")
        self.assertEqual(delivery["trim_start_frame"], 22)
        self.assertEqual(delivery["content_slot_offset"], 7)
        self.assertEqual(delivery["raw_frame_count"], 141)
        self.assertEqual(delivery["delivered_frames"], 119)
        self.assertNotIn("raw_video_url", result_f["extra"])
        tmp = Path(self.store.root) / "delivered_check.mp4"
        tmp.write_bytes(call(result_f["artifacts"][0]["url"], auth=False, binary=True))
        self.assertEqual(probe_video(tmp), (119, "24/1"))
        self.assertFalse(list((Path(self.store.root) / "delivery" / job_f).glob("raw*")))
        # 存量短内容(22 帧-22=0<96)→ 标注 uncropped-short-content,原片直出
        result_b2 = call(f"/{job_b}")
        self.assertEqual(result_b2["extra"]["delivery"]["status"], "uncropped-short-content")
        self.assertEqual(call(result_b2["artifacts"][0]["url"], auth=False, binary=True),
                         b"mock media video mp4")
        # 档位上限:7 槽全裁(22 帧补偿) + 15s → 引擎需 16s>15 → 422
        status, body = failing("/generate", {**good, "output": {"ratio": "16:9", "duration": 15},
                                             "extra": {"latent_id": latent_a, "lead_trim": 1}})
        self.assertEqual(status, 422)
        self.assertEqual(body["code"], "LATENT_CONTRACT_INVALID")

        # lead_trim 新语义：只裁前 N 个传入段的回放（boundary_frames(累计槽)）。
        # 三个 crop-me 首段源（T=42 槽，141 帧）→ 7+5+5 三段前缀扫参 N=0/1/2/3。
        sources = []
        for _ in range(3):
            job_s = uuid.uuid4().hex
            status, _ = failing("/generate", {**good, "job_id": job_s, "prompt": "crop-me",
                                              "extra": {"lead_trim": 0}})
            self.assertEqual(status, 202)
            sources.append(call(f"/{job_s}")["extra"]["latent_id"])
        segs = [{"latent_id": sources[0], "latent_range": [0, 7]},
                {"latent_id": sources[1], "latent_range": [7, 12]},
                {"latent_id": sources[2], "latent_range": [12, 17]}]
        # N → (引擎目标s, 裁切帧, 交付帧或None=短内容, content_slot_offset)
        sweep = {0: (5, 0, 141, 0), 1: (6, 22, 119, 7), 2: (7, 39, 102, 12), 3: (8, 56, None, 17)}
        for n, (target, trim, delivered, offset) in sweep.items():
            job_n = uuid.uuid4().hex
            status, _ = failing("/generate", {**good, "job_id": job_n, "prompt": "crop-me",
                                              "extra": {"segments": segs, "lead_trim": n}})
            self.assertEqual(status, 202, f"N={n}")
            self.assertEqual(submissions[-1]["target"]["duration_seconds"], target, f"N={n}")
            dln = call(f"/{job_n}")["extra"]["delivery"]
            self.assertEqual(dln["lead_trim"], n, f"N={n}")
            self.assertEqual(dln["trim_start_frame"], trim, f"N={n}")
            self.assertEqual(dln["content_slot_offset"], offset, f"N={n}")
            if delivered is None:
                # mock 固定 141 帧：141−56=85<96 → 短内容标注（真实引擎按 8s 目标产出 ≥176）
                self.assertEqual(dln["status"], "uncropped-short-content", f"N={n}")
            else:
                self.assertEqual(dln["status"], "applied", f"N={n}")
                self.assertEqual(dln["delivered_frames"], delivered, f"N={n}")
        # 缺省=全裁：不带 lead_trim 的续接 → N 解析为段布局总数（旧 crop_delivery 语义）。
        job_g = uuid.uuid4().hex
        status, _ = failing("/generate", {**good, "job_id": job_g, "prompt": "crop-me",
                                          "extra": {"latent_id": sources[0]}})
        self.assertEqual(status, 202)
        self.assertEqual(submissions[-1]["target"]["duration_seconds"], 6)
        dlg = call(f"/{job_g}")["extra"]["delivery"]
        self.assertEqual(dlg["lead_trim"], 1)
        self.assertEqual(dlg["status"], "applied")
        self.assertEqual(dlg["trim_start_frame"], 22)
        self.assertEqual(dlg["content_slot_offset"], 7)
        self.assertEqual(dlg["delivered_frames"], 119)
        job_h = uuid.uuid4().hex
        status, _ = failing("/generate", {**good, "job_id": job_h, "prompt": "crop-me",
                                          "extra": {"segments": segs}})
        self.assertEqual(status, 202)
        self.assertEqual(submissions[-1]["target"]["duration_seconds"], 8)
        dlh = call(f"/{job_h}")["extra"]["delivery"]
        self.assertEqual(dlh["lead_trim"], 3)
        self.assertEqual(dlh["trim_start_frame"], 56)
        self.assertEqual(dlh["content_slot_offset"], 17)
        self.assertEqual(dlh["status"], "uncropped-short-content")
        # 并发首取:两线程同时取同一待裁作业,唯一临时名互不踩踏,双方 applied 且无残留。
        job_i = uuid.uuid4().hex
        status, _ = failing("/generate", {**good, "job_id": job_i, "prompt": "crop-me",
                                          "extra": {"latent_id": sources[0], "lead_trim": 1}})
        self.assertEqual(status, 202)
        outcomes = []

        def concurrent_fetch():
            outcomes.append(call(f"/{job_i}"))

        workers = [threading.Thread(target=concurrent_fetch) for _ in range(2)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        self.assertEqual(len(outcomes), 2)
        for outcome in outcomes:
            self.assertEqual(outcome["extra"]["delivery"]["status"], "applied")
            self.assertEqual(outcome["extra"]["delivery"]["delivered_frames"], 119)
        delivery_i = Path(self.store.root) / "delivery" / job_i
        self.assertEqual(probe_video(delivery_i / "delivered.mp4"), (119, "24/1"))
        self.assertFalse(list(delivery_i.glob("*.part.mp4")))
        # prefix-* 布局损坏回退:manifest sources 槽数求和≠档位 → 回退单段整档布局。
        prefix_records = sorted((Path(self.store.root) / "objects").glob("prefix-*.record.json"))
        prefix_id = prefix_records[0].name.removesuffix(".record.json")
        anchor_j = json.loads(prefix_records[0].read_text())["anchor_latent_frames"]
        manifest_path = Path(self.store.root) / "objects" / f"{prefix_id}.manifest.json"
        manifest_json = json.loads(manifest_path.read_text())
        manifest_json.setdefault("experiment", {}).setdefault("sources", [{}])[0]["latent_slots"] = 9
        manifest_path.write_text(json.dumps(manifest_json))
        job_j = uuid.uuid4().hex
        status, _ = failing("/generate", {**good, "job_id": job_j, "prompt": "crop-me",
                                          "extra": {"latent_id": prefix_id, "lead_trim": 0}})
        self.assertEqual(status, 202)
        self.assertEqual(submissions[-1]["h3_continuation"]["anchor_latent_frames"], anchor_j)
        dlj = call(f"/{job_j}")["extra"]["delivery"]
        self.assertEqual(dlj["status"], "applied")
        self.assertEqual(dlj["trim_start_frame"], 0)
        # 负例：类型/首段非0 → 422 loc；N 超段数 → 422 LATENT_CONTRACT_INVALID
        for mutate in ({"lead_trim": -1}, {"lead_trim": 1.5}, {"lead_trim": "2"}, {"lead_trim": 1}):
            status, body = failing("/generate", {**good, "extra": mutate})
            self.assertEqual(status, 422, f"{mutate}")
            self.assertIn(["extra", "lead_trim"], [e["loc"] for e in body["errors"]])
        # 裸请求（无 extra）→ 首段缺省 lead_trim=0，正常受理。
        status, body = failing("/generate", dict(good))
        self.assertEqual(status, 202)
        self.assertEqual(body["status"], "pending")
        status, body = failing("/generate", {**good, "extra": {"segments": segs, "lead_trim": 4}})
        self.assertEqual(status, 422)
        self.assertEqual(body["code"], "LATENT_CONTRACT_INVALID")

        job_c = uuid.uuid4().hex
        status, _ = failing("/generate", {**good, "job_id": job_c, "prompt": "hold",
                                          "extra": {"lead_trim": 0}})
        self.assertEqual(status, 202)
        hold["name"] = next(jid for jid, job in engine_jobs.items()
                            if job["request"]["prompt"] == "hold")
        # DELETE 未终态作业 → cancelled；已完成作业 → 409。
        status, body = failing(f"/{job_c}", method="DELETE")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "cancelled")
        self.assertEqual(call(f"/{job_c}/status")["status"], "cancelled")
        status, _ = failing(f"/{job_c}")
        self.assertEqual(status, 410)
        status, _ = failing(f"/{job_a}", method="DELETE")
        self.assertEqual(status, 409)

        listing = call("/jobs?status=cancelled")
        self.assertEqual([item["job_id"] for item in listing["jobs"]], [job_c])
        self.assertGreaterEqual(call("/jobs")["count"], 3)

    def test_wrap_assembly_survives_cluster_strip(self):
        """回归：wrap_create_app 装配序（include media → install_cluster_routes）。
        FastAPI 0.162 的 include_router 产生带 original_router 的整体对象，
        install_cluster_routes 的 legacy 容器剥离（issubset 判定）曾把同样提供
        /generate、/{job_id}、/{job_id}/status 的 media 路由表整个误删。"""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from sglang_h3_media_api import routes as cluster_routes

        module = _restart_facade({
            "H3_LATENT_TOKEN": TOKEN,
            "H3_LATENT_ROOT": str(self.store.root),
            "H3_LATENT_INTERNAL_URL": "http://127.0.0.1:1",
            "H3_MEDIA_PUBLIC_URL": None, "H3_MEDIA_ENGINE_URL": None,
            "MEDIA_API_KEY": None,
        })
        app = FastAPI()
        module.register_exception_handlers(app)
        app.include_router(module.media_router)
        cluster_routes.install_cluster_routes(app)
        client = TestClient(app)
        self.assertEqual(client.get("/healthz").status_code, 200)
        body = client.get("/health").json()
        self.assertEqual(body["api"], "media")
        self.assertEqual(body["status"], "ok")
        # media 路由表必须存活且先于 cluster 路由匹配。
        routers = [getattr(r, "original_router", None) for r in app.router.routes]
        self.assertIn(None, routers)
        media_mounts = [r for r in routers if r is not None
                        and getattr(r, "is_media_v1_router", False)]
        self.assertEqual(len(media_mounts), 1)

    def test_dual_contract_dispatch_and_cluster_key(self):
        """分发合同：cluster 形状体/uuid 作业路由到 cluster 门面（进程内委派），
        并在分发路径上强制 MEDIA_API_KEY（middleware 豁免由处理器内鉴权补偿）。"""
        from unittest import mock

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from sglang_h3_media_api import routes as cluster_routes

        module = _restart_facade({
            "H3_LATENT_TOKEN": TOKEN,
            "H3_LATENT_ROOT": str(self.store.root),
            "H3_LATENT_INTERNAL_URL": "http://127.0.0.1:1",
            "H3_MEDIA_PUBLIC_URL": None, "H3_MEDIA_ENGINE_URL": None,
            "MEDIA_API_KEY": ENGINE_KEY,
        })
        app = FastAPI()
        module.register_exception_handlers(app)
        app.include_router(module.media_router)

        calls = []

        async def fake_status(job_id, request):
            calls.append(job_id)
            return {"job_id": job_id, "status": "completed", "created_at": 1.0}

        async def fake_generate_core(body, request):
            calls.append(("generate", sorted(body)))
            from fastapi.responses import JSONResponse
            return JSONResponse({"ok": True, "job_id": str(uuid.uuid4())}, status_code=202)

        with mock.patch.object(cluster_routes, "cluster_job_status", fake_status), \
                mock.patch.object(cluster_routes, "cluster_generate_core", fake_generate_core):
            client = TestClient(app)
            # cluster 形状体 → cluster_generate_core（带 key）。
            response = client.post("/generate", json={"task": "ref2va", "target": {},
                                                      "conditions": []},
                                   headers={"Authorization": f"Bearer {ENGINE_KEY}"})
            self.assertEqual(response.status_code, 202)
            self.assertTrue(response.json()["ok"])
            # 无 key → 处理器内 401（对齐 middleware 信封）。
            response = client.post("/generate", json={"task": "ref2va"})
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.json()["error"]["type"], "user_error")
            # uuid 作业 → cluster_job_status 委派；hex32 → media 作业（404 未登记）。
            response = client.get("/123e4567-e89b-12d3-a456-426614174000/status",
                                  headers={"Authorization": f"Bearer {ENGINE_KEY}"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(calls, [("generate", ["conditions", "target", "task"]),
                                     "123e4567-e89b-12d3-a456-426614174000"])
            hex32 = "a" * 32
            response = client.get(f"/{hex32}/status")
            self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
