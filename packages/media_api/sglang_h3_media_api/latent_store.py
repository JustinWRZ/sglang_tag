"""GPU 本地 H3 产物归档与配方执行（核心层，纯 stdlib）。

自 business-runtime/runtime/scripts/h3_latent.py 迁入（合并 30119 前置层进
引擎端口方案）：保留 Store/张量校验/原子写/清扫全部逻辑，去除
BaseHTTPRequestHandler 服务层与 argparse 入口——HTTP 合同由
media_v1_routes（ASGI）承载。模块保持零第三方依赖，可独立单测。
"""

import hashlib
import hmac  # noqa: F401  (鉴权层引用)
import json
import logging
import math
import os
import re
import shutil  # noqa: F401  (路由层引用)
import struct
import threading
import time
from pathlib import Path

PROTOCOL = "h3-native-av-state/v1"
DAY = 86400
MAX_AGE = 30 * DAY
MAX_JSON = 1024 * 1024
MAX_STATE = 128 * MAX_JSON
PREFIX_FRAMES = {7: 22, 12: 39, 17: 56}
JOB_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
ARTIFACT_ID = re.compile(r"(source|prefix)-[0-9a-f]{64}\Z")


class LatentError(Exception):
    def __init__(self, status, code, detail):
        super().__init__(detail)
        self.status = status
        self.code = code


def require(condition, detail, code="LATENT_CONTRACT_INVALID", status=422):
    if not condition:
        raise LatentError(status, code, detail)


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_limited(path, limit):
    with path.open("rb") as file:
        data = file.read(limit + 1)
    require(len(data) <= limit, "产物超过大小限制")
    return data


def atomic_write(path, data, mtime=None):
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        with temporary.open("wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        if mtime is not None:
            os.utime(temporary, (mtime, mtime))
        temporary.replace(path)
        if hasattr(os, "O_DIRECTORY"):
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def tensors(raw):
    require(len(raw) >= 8, "safetensors 头部缺失")
    header_size = struct.unpack_from("<Q", raw)[0]
    require(2 <= header_size <= min(MAX_JSON, len(raw) - 8), "safetensors 头部长度无效")
    header = json.loads(raw[8:8 + header_size])
    require(isinstance(header, dict), "safetensors 头部无效")
    payload = memoryview(raw)[8 + header_size:]
    output = {}
    ranges = []
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        require(name in {"video.latent", "audio.latent"} and isinstance(spec, dict), "张量名称无效")
        shape, offsets = spec.get("shape"), spec.get("data_offsets")
        require(
            spec.get("dtype") == "F32"
            and isinstance(shape, list) and 1 <= len(shape) <= 5
            and all(type(n) is int and n > 0 for n in shape)
            and isinstance(offsets, list) and len(offsets) == 2
            and all(type(n) is int for n in offsets),
            "张量类型、形状或偏移无效",
        )
        start, end = offsets
        require(0 <= start < end <= len(payload) and end - start == 4 * math.prod(shape), "张量数据长度无效")
        ranges.append((start, end))
        output[name] = (shape, payload[start:end])
    require(set(output) == {"video.latent", "audio.latent"}, "缺少 H3 音视频张量")
    first, second = sorted(ranges)
    require(first[0] == 0 and first[1] == second[0] and second[1] == len(payload), "张量数据区间不连续")
    return output


def checked_bundle(raw, manifest):
    require(isinstance(manifest, dict) and manifest.get("protocol") == PROTOCOL, "manifest 协议不匹配")
    bundle = tensors(raw)
    spec = manifest.get("tensor_spec")
    require(isinstance(spec, dict), "manifest 缺少 tensor_spec")
    for name, (shape, _) in bundle.items():
        entry = spec.get(name)
        require(isinstance(entry, dict) and entry.get("shape") == shape and entry.get("dtype") == "torch.float32",
                "manifest 张量合同不匹配")
    video, audio = bundle["video.latent"][0], bundle["audio.latent"][0]
    require(len(video) == 5 and video[:2] == [1, 24] and video[3:] in ([48, 84], [84, 48]),
            "不支持的 H3 视频形状")
    require(len(audio) == 3 and audio[:2] == [2, 32], "不支持的 H3 音频形状")
    slots = video[2]
    require(slots >= 2 and (slots - 2) % 5 == 0, "H3 原生时间槽不符合 5n+2")
    for key in ("geometry", "video_timeline", "audio_timeline", "sampling", "validity"):
        require(isinstance(manifest.get(key), dict), f"manifest 缺少 {key}")
    timeline = manifest["video_timeline"]
    require(timeline.get("fps") == 24 and timeline.get("video_latent_t") == slots
            and timeline.get("frame_count") == (slots - 2) // 5 * 17 + 5,
            "manifest 原生帧数或帧率不匹配")
    return bundle


def make_bundle(video_shape, video, audio_shape):
    audio = bytes(4 * math.prod(audio_shape))
    head = encode({
        "audio.latent": {"dtype": "F32", "shape": audio_shape, "data_offsets": [0, len(audio)]},
        "video.latent": {"dtype": "F32", "shape": video_shape, "data_offsets": [len(audio), len(audio) + len(video)]},
    })
    head += b" " * (-len(head) % 8)
    return struct.pack("<Q", len(head)) + head + audio + video


class Store:
    def __init__(self, root, internal_url, retention=MAX_AGE, prefix_retention=DAY):
        require(0 < retention <= MAX_AGE and 0 < prefix_retention <= MAX_AGE, "保留期超出 30 天")
        self.root = Path(root).resolve()
        self.exports = self.root / "exports"
        self.objects = self.root / "objects"
        self.exports.mkdir(parents=True, exist_ok=True)
        self.objects.mkdir(exist_ok=True)
        self.internal_url = internal_url.rstrip("/")
        self.retention = retention
        self.prefix_retention = prefix_retention
        self.lock = threading.RLock()

    def paths(self, artifact):
        require(isinstance(artifact, str) and ARTIFACT_ID.fullmatch(artifact), "产物 ID 无效")
        return tuple(self.objects / (artifact + suffix) for suffix in (
            ".safetensors", ".manifest.json", ".record.json",
        ))

    def publish(self, artifact, raw, manifest, **record):
        tensor, metadata, receipt = self.paths(artifact)
        require(time.time() < record["expires_at"], "latent 已过期", "LATENT_EXPIRED", 410)
        # 未登记就掉电时，也按原产物到期时间回收孤立文件。
        orphan_mtime = record["expires_at"] - self.retention
        atomic_write(tensor, raw, orphan_mtime)
        atomic_write(metadata, encode(manifest), orphan_mtime)
        atomic_write(receipt, encode({
            "artifact_id": artifact, "status": "stored", "protocol": PROTOCOL,
            "sha256": sha(raw), "bytes": len(raw),
            "shape": manifest["tensor_spec"]["video.latent"]["shape"], **record,
        }))
        return self.describe(artifact)

    def describe(self, artifact):
        tensor, manifest, receipt = self.paths(artifact)
        require(receipt.is_file(), "产物尚未归档", "LATENT_NOT_READY", 404)
        try:
            record = json.loads(read_limited(receipt, MAX_JSON))
            expires = record["expires_at"]
            require(type(expires) in (int, float) and math.isfinite(expires), "产物到期时间无效", "LATENT_CORRUPT", 409)
        except (ValueError, KeyError, TypeError) as error:
            raise LatentError(409, "LATENT_CORRUPT", "产物登记损坏") from error
        require(time.time() < expires, "latent 已过期", "LATENT_EXPIRED", 410)
        require(tensor.is_file() and manifest.is_file(), "已登记产物文件缺失", "LATENT_CORRUPT", 409)
        require(record.get("bytes") == tensor.stat().st_size, "已归档来源校验失败", "LATENT_CORRUPT", 409)
        record["manifest"] = json.loads(read_limited(manifest, MAX_JSON))
        if artifact.startswith("prefix-"):
            base = f"{self.internal_url}/v1/prefix-files/{artifact}"
            record.update(url=f"{base}/state", manifest_url=f"{base}/manifest")
        return record

    def archive(self, job_id):
        require(isinstance(job_id, str) and JOB_ID.fullmatch(job_id), "H3 任务 ID 无效")
        artifact = "source-" + sha(job_id.encode())
        if self.paths(artifact)[2].is_file():
            return self.describe(artifact)
        directory = self.exports / job_id
        require(not directory.is_symlink(), "H3 导出目录无效")
        manifests = sorted(directory.glob("*.state.manifest.json"))
        require(manifests, "H3 尚未写出状态 manifest", "LATENT_NOT_READY", 404)
        require(len(manifests) == 1, "一个作业必须对应一份原生状态")
        manifest_path = manifests[0]
        state_path = manifest_path.with_suffix("").with_suffix(".safetensors")
        require(state_path.is_file(), "H3 尚未写出状态张量", "LATENT_NOT_READY", 404)
        require(not manifest_path.is_symlink() and not state_path.is_symlink(), "H3 导出文件无效")
        manifest = json.loads(read_limited(manifest_path, MAX_JSON))
        require(isinstance(manifest, dict), "H3 manifest 无效")
        created = manifest.get("created_at_unix")
        require(type(created) in (int, float) and math.isfinite(created) and 0 < created <= time.time() + 5,
                "H3 产出时间无效")
        created = min(created, state_path.stat().st_mtime, manifest_path.stat().st_mtime, time.time())
        expires = created + self.retention
        require(time.time() < expires, "H3 原生状态已过期", "LATENT_EXPIRED", 410)
        raw = read_limited(state_path, MAX_STATE)
        checked_bundle(raw, manifest)
        require(manifest.get("artifact_kind") == "h3-native-av-state"
                and manifest["validity"].get("final_denoised_pre_decode") is True,
                "归档来源必须是 H3 完整原生状态")
        # 文件路径属于 worker，本地登记及对外证据都无需携带它。
        manifest["delivery"] = {}
        return self.publish(artifact, raw, manifest, job_id=job_id, created_at=created, expires_at=expires)

    def compose(self, recipe, sources):
        require(isinstance(recipe, dict) and isinstance(sources, dict), "配方或来源映射无效")
        body = {key: value for key, value in recipe.items() if key not in {"recipe_sha256", "_llm_usage"}}
        digest = sha(encode(body))
        require(recipe.get("recipe_sha256") == digest
                and recipe.get("status") == "requires_materialization"
                and recipe.get("assembly") == "temporal_concat"
                and recipe.get("audio_policy") == "do_not_copy_source_audio", "Drama 配方摘要或执行合同不匹配")
        slots = recipe.get("anchor_latent_frames")
        require(type(slots) is int and slots in PREFIX_FRAMES and recipe.get("prefix_frames") == PREFIX_FRAMES[slots],
                "前缀槽数和帧数不匹配")
        segments = recipe.get("segments")
        require(isinstance(segments, list) and 1 <= len(segments) <= slots, "配方区间数量无效")
        windows, records = [], []
        previous = (-1, -1)
        for segment in segments:
            require(isinstance(segment, dict), "配方区间无效")
            shot = segment.get("source_shot_id")
            require(isinstance(shot, str), "来源镜头 ID 无效")
            artifact = sources.get(shot)
            require(isinstance(artifact, str) and artifact.startswith("source-"), "缺少原生状态来源")
            record = self.describe(artifact)
            require(record["sha256"] == segment.get("state_sha256"), "来源 SHA 不匹配")
            point = (segment.get("source_story_index"), segment.get("observed_frame"))
            authority = segment.get("state_authority")
            require(all(type(n) is int and n >= 0 for n in point) and point >= previous
                    and isinstance(authority, str) and authority.strip(), "来源顺序或状态权限无效")
            previous = point
            window = segment.get("latent_range")
            require(isinstance(window, list) and len(window) == 2 and all(type(n) is int for n in window),
                    "来源槽区间无效")
            start, end = window
            require(0 <= start < end <= record["shape"][2] and end - start == segment.get("latent_slots"),
                    "来源槽区间越界")
            if records:
                first = records[0]
                require(record["shape"][3:] == first["shape"][3:]
                        and record["manifest"]["sampling"] == first["manifest"]["sampling"]
                        and all(record["manifest"]["tensor_spec"][name].get("space")
                                == first["manifest"]["tensor_spec"][name].get("space")
                                for name in ("video.latent", "audio.latent")),
                        "来源横竖屏几何、张量归一化或采样合同不一致")
            records.append(record)
            windows.append((artifact, start, end, record["shape"][2]))
        require(sum(end - start for _, start, end, _ in windows) == slots, "前缀槽数和配方区间不一致")
        artifact = "prefix-" + sha(encode([digest, [item["artifact_id"] for item in records]]))
        if self.paths(artifact)[2].is_file():
            try:
                return self.describe(artifact)
            except LatentError as error:
                if error.code != "LATENT_EXPIRED":
                    raise
                self.remove_bytes(artifact)
        height, width = records[0]["shape"][3:]
        plane = height * width * 4
        video = bytearray(24 * slots * plane)
        cursor = 0
        windows_by_source = {}
        for key, start, end, source_slots in windows:
            windows_by_source.setdefault(key, []).append((start, end, source_slots, cursor))
            cursor += end - start
        for record in {item["artifact_id"]: item for item in records}.values():
            key = record["artifact_id"]
            raw = read_limited(self.paths(key)[0], MAX_STATE)
            require(len(raw) == record["bytes"] and sha(raw) == record["sha256"], "已归档来源校验失败",
                    "LATENT_CORRUPT", 409)
            source = checked_bundle(raw, record["manifest"])["video.latent"][1]
            for start, end, source_slots, target_slot in windows_by_source[key]:
                for channel in range(24):
                    offset = channel * source_slots
                    target = (channel * slots + target_slot) * plane
                    video[target:target + (end - start) * plane] = source[(offset + start) * plane:(offset + end) * plane]
        frames = PREFIX_FRAMES[slots]
        audio_slots = (frames * 40 + 23) // 24
        video_shape, audio_shape = [1, 24, slots, height, width], [2, 32, audio_slots]
        manifest = records[-1]["manifest"]
        manifest["artifact_kind"] = "h3-composed-temporal-prefix"
        manifest["tensor_spec"]["video.latent"]["shape"] = video_shape
        manifest["tensor_spec"]["audio.latent"]["shape"] = audio_shape
        manifest["geometry"].update(latent_t=slots, audio_t=audio_slots)
        manifest["video_timeline"].update(frame_count=frames, video_latent_t=slots)
        manifest["audio_timeline"].update(audio_latent_t=audio_slots)
        manifest["created_at_unix"] = time.time()
        manifest["continuation"] = None
        manifest["validity"] = {"final_denoised_pre_decode": False, "terminal_sigma": 0.0}
        manifest["experiment"] = {
            "recipe_sha256": digest, "sources": segments, "assembly": "temporal_concat",
            "audio_policy": "do_not_copy_source_audio",
        }
        now = time.time()
        return self.publish(
            artifact, make_bundle(video_shape, video, audio_shape), manifest,
            created_at=now, expires_at=min(now + self.prefix_retention, *(item["expires_at"] for item in records)),
            recipe_sha256=digest, anchor_latent_frames=slots, prefix_frames=frames,
        )

    def remove_bytes(self, artifact):
        for path in self.paths(artifact)[:2]:
            path.unlink(missing_ok=True)

    def sweep(self):
        now = time.time()
        for receipt in self.objects.glob("*.record.json"):
            artifact = receipt.name.removesuffix(".record.json")
            if not ARTIFACT_ID.fullmatch(artifact):
                continue
            try:
                record = json.loads(read_limited(receipt, MAX_JSON))
                expires = record["expires_at"]
                require(type(expires) in (int, float) and math.isfinite(expires), "登记到期时间无效")
            except (ValueError, TypeError, KeyError, LatentError):
                logging.error("latent 登记损坏: %s", artifact)
                expires = receipt.stat().st_mtime + self.retention
            if now >= expires:
                self.remove_bytes(artifact)
        # 没有登记的文件可能来自上次掉电。保留近期文件供同一请求重试。
        for path in self.objects.iterdir():
            artifact = path.name.split(".", 1)[0]
            if (ARTIFACT_ID.fullmatch(artifact) and now >= path.stat().st_mtime + self.retention
                    and (path.name.endswith(".part") or not self.paths(artifact)[2].exists())):
                path.unlink(missing_ok=True)
        for directory in self.exports.iterdir():
            if directory.is_symlink() or not directory.is_dir() or not JOB_ID.fullmatch(directory.name):
                continue
            exports = {}
            for path in directory.iterdir():
                if path.is_symlink() or not path.is_file():
                    continue
                suffix = next((suffix for suffix in (".state.safetensors", ".state.manifest.json")
                               if path.name.endswith(suffix)), None)
                if suffix:
                    exports.setdefault(path.name.removesuffix(suffix), {})[suffix] = path
            for paths in exports.values():
                timestamp = min(path.stat().st_mtime for path in paths.values())
                manifest = paths.get(".state.manifest.json")
                if manifest:
                    try:
                        created = json.loads(read_limited(manifest, MAX_JSON)).get("created_at_unix")
                        if type(created) in (int, float) and math.isfinite(created) and created > 0:
                            timestamp = min(timestamp, created)
                    except (ValueError, AttributeError, LatentError):
                        pass
                if now >= timestamp + self.retention:
                    _, _, receipt = self.paths("source-" + sha(directory.name.encode()))
                    if not receipt.is_file():
                        atomic_write(receipt, encode({"job_id": directory.name, "expires_at": timestamp + self.retention}))
                    for path in paths.values():
                        path.unlink(missing_ok=True)
