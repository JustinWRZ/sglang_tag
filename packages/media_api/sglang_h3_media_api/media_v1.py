"""media v1 对外合同核心层（B.1-B.7）：对外完整协议，内部经引擎门面调用。

自 business-runtime/runtime/scripts/h3_media_v1.py 迁入（合并 30119 前置层进
引擎端口方案）：保留校验/提交/状态/结果/交付裁切/latent 归档全部逻辑，去除
BaseHTTPRequestHandler 路由层（由 media_v1_routes 以 ASGI 承载）。

拓扑：下游(CDN) ──media v1──► 本插件(引擎端口) ──cluster 门面(自回环 HTTP)──►
sglang 原生 /v1/videos。latent 以 ID 引用：结果信封 extra.latent_id；续接请求
extra.latent_id（source-* 自动按尾 7 槽物化前缀，prefix-* 直接使用）。
"""

import hmac
import json
import logging
import math
import random
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from .latent_store import (
    ARTIFACT_ID, MAX_JSON, MAX_STATE, PREFIX_FRAMES,
    LatentError, atomic_write, checked_bundle, encode, read_limited, require, sha,
)

SERVICE = "minimax_h3"
API_NAME = "media"
API_VERSION = "1"
MODEL = "minimax_h3"
MODALITIES = ["video"]
MODES = "sync+background"

MEDIA_JOB = re.compile(r"[0-9a-fA-F]{32}\Z")
ASSET_TYPES = {"image", "video", "audio"}
RATIOS = {"16:9", "9:16", "1:1", "4:3", "3:4"}
OUTPUT_FIELDS = {"ratio", "short_edge", "duration"}
TOP_FIELDS = {"model", "prompt", "negative_prompt", "assets", "seed", "batch", "n",
              "output", "background", "job_id", "extra"}
WAIT_MAX = 60
SYNC_WAIT = 60
POLL_INTERVAL = 2.0
SEED_MAX = 2147483647
ANCHOR_SLOTS = 7
EXTRA_FIELDS = {"latent_id", "latent_range", "segments", "anchor_latent_frames", "lead_trim"}


def boundary_frames(slots):
    """槽位 → 交付帧边界(组对齐精确换算)。

    s=0 → 0;s<2 的极小累计按 ceil(5s/2) 量化(首 2 槽=5 帧特殊组内无整边界);
    s≥2 → (s−2)//5×17+5(5 槽=17 帧的解码组合同)。"""
    if slots <= 0:
        return 0
    if slots < 2:
        return math.ceil(5 * slots / 2)
    return (slots - 2) // 5 * 17 + 5


DELIVERY_MIN_FRAMES = 96
ENGINE_FPS = 24
ENGINE_DURATION_MAX = 15


def probe_video(path):
    """ffprobe 解码级计数（本地路径）：返回 (帧数, 帧率)。

    注意 mp4 走 HTTP 源时 moov 定位依赖 Range,简单 HTTP 服务下 nb_read_frames
    会读到 0——必须先落本地临时文件再探测。"""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,r_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=180, check=True)
    stream = json.loads(result.stdout)["streams"][0]
    return int(stream.get("nb_read_frames") or 0), stream.get("r_frame_rate", "")


def ffmpeg_crop(source, output, start, count):
    """掐头不裁尾的交付重编码（移植 Business_rust crop_delivery 的 v3 命令）。"""
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-i", str(source),
        "-vf", f"trim=start_frame={start}:end_frame={start + count},setpts=PTS-STARTPTS",
        "-af", f"atrim=start={start / ENGINE_FPS}:end={(start + count) / ENGINE_FPS},asetpts=PTS-STARTPTS",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-movflags", "+faststart", str(output),
    ], capture_output=True, timeout=180, check=True)


def slice_bounds(value):
    """半开槽区间 [start,end)：形状与类型检查（对来源的总槽数界检在取源后做）。"""
    if (isinstance(value, list) and len(value) == 2
            and all(type(n) is int for n in value) and 0 <= value[0] < value[1]):
        return value[0], value[1]
    return None


def validation(errors):
    """B.6 校验错误结构。errors: [(loc, msg)]。"""
    return LatentError(422, "validation_error", encode({
        "error": "validation_error",
        "message": "请求未通过 media v1 合同校验" if errors else "请求无效",
        "errors": [{"loc": list(loc), "msg": message, "type": "value_error"} for loc, message in errors],
    }).decode())


def media_error(status, error, message):
    return LatentError(status, error, json.dumps({"error": error, "message": message},
                                                 ensure_ascii=False))


class EngineClient:
    """引擎门面客户端——本进程 cluster 门面（自回环 HTTP，与插件 /v1/videos
    自调用同模式）。base 指向自身监听端口；key 为 MEDIA_API_KEY（集群门面鉴权）。"""

    def __init__(self, base, key=""):
        self.base = base.rstrip("/")
        self.key = key

    def call(self, method, path, body=None, timeout=60):
        request = urllib.request.Request(
            self.base + path, data=encode(body) if body is not None else None,
            headers={"Content-Type": "application/json", **(
                {"Authorization": f"Bearer {self.key}"} if self.key else {})},
            method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as error:
            return error.code, dict(error.headers), error.read()

    def submit(self, payload):
        status, _, body = self.call("POST", "/generate", payload, timeout=120)
        if status != 202:
            raise media_error(502, "upstream_api_error",
                              f"引擎拒绝提交(HTTP {status}): {body[:400].decode(errors='replace')}")
        engine_id = json.loads(body).get("job_id")
        require(isinstance(engine_id, str) and engine_id, "引擎未返回作业 ID",
                "H3_PROTOCOL_INVALID", 502)
        return engine_id

    def status(self, engine_id):
        status, _, body = self.call("GET", f"/{engine_id}/status", timeout=15)
        if status == 404:
            return {"status": "failed", "lost": True}
        require(status == 200, f"引擎状态查询失败(HTTP {status})",
                "upstream_api_error", 502)
        return json.loads(body)

    def failure_detail(self, engine_id):
        status, _, body = self.call("GET", f"/{engine_id}", timeout=15)
        try:
            detail = json.loads(body).get("detail") or body[:200].decode(errors="replace")
        except ValueError:
            detail = body[:200].decode(errors="replace")
        return str(detail)

    def fetch_file(self, engine_id, name, timeout=300):
        status, headers, body = self.call("GET", f"/files/{engine_id}/{name}", timeout=timeout)
        require(status == 200, f"引擎产物 {name} 不可用(HTTP {status})",
                "upstream_api_error", 502 if status >= 500 else 410)
        return headers, body

    def open_stream(self, engine_id, name, timeout=300):
        request = urllib.request.Request(f"{self.base}/files/{engine_id}/{name}")
        if self.key:
            request.add_header("Authorization", f"Bearer {self.key}")
        return urllib.request.urlopen(request, timeout=timeout)


class Media:
    def __init__(self, store, engine, public_url, token, lock=None):
        self.store = store
        self.engine = engine
        self.public_url = public_url.rstrip("/")
        self.internal_url = store.internal_url.rstrip("/")
        self.token = token
        self.jobs = Path(store.root) / "media"
        self.jobs.mkdir(parents=True, exist_ok=True)
        self.lock = lock if lock is not None else threading.RLock()

    # ── 签名（视频制品 / latent 取件） ──

    def sign(self, message):
        return hmac.new(self.token.encode(), message.encode(), "sha256").hexdigest()

    def video_url(self, job_id):
        return f"{self.public_url}/media-files/{job_id}/video.mp4/{self.sign(f'video/{job_id}')}"

    def state_urls(self, artifact):
        key = self.sign(f"state/{artifact}")
        base = f"{self.internal_url}/media-state/{artifact}"
        return (f"{base}/state.safetensors?sig={key}",
                f"{base}/state.manifest.json?sig={key}")

    # ── 登记簿 ──

    def receipt_path(self, job_id):
        return self.jobs / f"{job_id}.json"

    def load(self, job_id):
        require(isinstance(job_id, str) and MEDIA_JOB.fullmatch(job_id), "作业 ID 无效")
        path = self.receipt_path(job_id)
        require(path.is_file(), "作业不存在", "NOT_FOUND", 404)
        try:
            return json.loads(read_limited(path, MAX_JSON))
        except ValueError as error:
            raise media_error(500, "internal_error", "作业登记损坏") from error

    def save(self, record):
        atomic_write(self.receipt_path(record["job_id"]), encode(record))

    # ── 请求校验（B.2 + 本服务白名单） ──

    def validate(self, payload):
        errors = []
        require(isinstance(payload, dict), "请求体必须是对象")
        for key in payload:
            if key not in TOP_FIELDS:
                errors.append(([key], "未知字段"))
        model = payload.get("model", MODEL)
        if model != MODEL:
            errors.append((["model"], f"模型须为 {MODEL}"))
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not (1 <= len(prompt) <= 32000):
            errors.append((["prompt"], "必填，1-32000 字符"))
        if "negative_prompt" in payload:
            errors.append((["negative_prompt"], "本服务不支持（CFG 蒸馏检查点）"))
        if "n" in payload:
            errors.append((["n"], "已弃用别名，请使用 batch"))
        if payload.get("batch", 1) != 1:
            errors.append((["batch"], "本服务单请求仅产出 1 个视频"))
        assets = payload.get("assets")
        if not isinstance(assets, list) or not assets:
            errors.append((["assets"], "本服务要求至少 1 个参考资产（ref2va，无 t2va 分区）"))
        else:
            for index, asset in enumerate(assets):
                if not isinstance(asset, dict):
                    errors.append((["assets", str(index)], "必须是对象"))
                    continue
                for key in asset:
                    if key not in {"type", "url", "role"}:
                        errors.append((["assets", str(index), key], "未知字段"))
                if asset.get("type") not in ASSET_TYPES:
                    errors.append((["assets", str(index), "type"], "须为 image/video/audio"))
                url = asset.get("url")
                if not isinstance(url, str) or not re.match(r"^https?://", url):
                    errors.append((["assets", str(index), "url"], "须为 http(s) URL"))
                if asset.get("role", "reference") == "mask":
                    errors.append((["assets", str(index), "role"], "本服务不支持 mask"))
        seed = payload.get("seed")
        if seed is not None and not (isinstance(seed, int) and 0 <= seed <= SEED_MAX):
            errors.append((["seed"], "须为 0-2147483647 整数"))
        output = payload.get("output", {})
        if not isinstance(output, dict):
            errors.append((["output"], "必须是对象"))
        else:
            for key in output:
                if key not in OUTPUT_FIELDS:
                    errors.append((["output", key], "本服务白名单外的输出字段"))
            if "ratio" in output and output["ratio"] not in RATIOS:
                errors.append((["output", "ratio"], f"须为 {'/'.join(sorted(RATIOS))}"))
            if "short_edge" in output and output["short_edge"] != 768:
                errors.append((["output", "short_edge"], "本服务仅支持 768"))
            duration = output.get("duration")
            if duration is not None and not (isinstance(duration, int) and 4 <= duration <= 15):
                errors.append((["output", "duration"], "须为 4-15 秒整数"))
        extra = payload.get("extra", {})
        if not isinstance(extra, dict):
            errors.append((["extra"], "必须是对象"))
        else:
            for key in extra:
                if key not in EXTRA_FIELDS:
                    errors.append((["extra", key], "未知字段"))
            if "latent_id" in extra and not (
                    isinstance(extra["latent_id"], str) and ARTIFACT_ID.fullmatch(extra["latent_id"])):
                errors.append((["extra", "latent_id"], "须为 (source|prefix)-<sha256> 产物 ID"))
            if "latent_range" in extra:
                if slice_bounds(extra["latent_range"]) is None:
                    errors.append((["extra", "latent_range"], "须为 [start,end) 半开整数区间"))
                elif "latent_id" not in extra:
                    errors.append((["extra", "latent_range"], "须与 latent_id 同现"))
            segments = extra.get("segments")
            if segments is not None:
                if {"latent_id", "latent_range"} & set(extra):
                    errors.append((["extra", "segments"], "与 latent_id/latent_range 互斥"))
                if not isinstance(segments, list) or not segments:
                    errors.append((["extra", "segments"], "须为非空数组"))
                else:
                    for index, segment in enumerate(segments):
                        if not isinstance(segment, dict):
                            errors.append((["extra", "segments", str(index)], "必须是对象"))
                            continue
                        for key in segment:
                            if key not in {"latent_id", "latent_range"}:
                                errors.append((["extra", "segments", str(index), key], "未知字段"))
                        if not (isinstance(segment.get("latent_id"), str)
                                and ARTIFACT_ID.fullmatch(segment["latent_id"])):
                            errors.append((["extra", "segments", str(index), "latent_id"],
                                           "须为 (source|prefix)-<sha256> 产物 ID"))
                        if slice_bounds(segment.get("latent_range")) is None:
                            errors.append((["extra", "segments", str(index), "latent_range"],
                                           "须为 [start,end) 半开整数区间"))
            anchor = extra.get("anchor_latent_frames")
            if anchor is not None and anchor not in PREFIX_FRAMES:
                errors.append((["extra", "anchor_latent_frames"], "须为 7/12/17"))
            if "lead_trim" in extra and (type(extra["lead_trim"]) is not int
                                         or extra["lead_trim"] < 0):
                errors.append((["extra", "lead_trim"],
                               "须为非负整数；缺省=全裁(裁掉全部传入段回放)"))
        job_id = payload.get("job_id")
        if job_id is not None and not (isinstance(job_id, str) and MEDIA_JOB.fullmatch(job_id)):
            errors.append((["job_id"], "预分配作业 ID 须为 32 位十六进制"))
        if errors:
            raise validation(errors)
        continuation = None
        if segments is not None and isinstance(segments, list) and segments \
                and all(isinstance(item, dict) and slice_bounds(item.get("latent_range"))
                        and ARTIFACT_ID.fullmatch(str(item.get("latent_id", ""))) for item in segments):
            continuation = {"anchor": anchor, "segments": [
                {"latent_id": item["latent_id"], "range": tuple(item["latent_range"])}
                for item in segments]}
        elif isinstance(extra, dict) and extra.get("latent_id") and not segments:
            continuation = {"anchor": anchor, "segments": [
                {"latent_id": extra["latent_id"],
                 "range": slice_bounds(extra.get("latent_range"))}]}
        if not continuation and extra.get("lead_trim") not in (None, 0):
            raise validation([(["extra", "lead_trim"], "首段(无续接段可裁)必须为 0 或缺省")])
        return {
            "prompt": prompt,
            "assets": [{"type": a["type"], "url": a["url"], "role": a.get("role", "reference")}
                       for a in assets],
            "seed": seed if seed is not None else random.SystemRandom().randint(0, SEED_MAX),
            "ratio": output.get("ratio", "16:9"),
            "duration": output.get("duration", 5),
            "background": payload.get("background", True),
            "job_id": job_id or uuid.uuid4().hex,
            "continuation": continuation,
            "lead_trim": extra.get("lead_trim"),
        }

    # ── extra（ID + 切片）→ 前缀 ──
    # 三形态：仅 ID → 尾 7 槽；ID+latent_range → 单切片；segments → 多来源多段拼接
    # （数组序即剧情序，由远及近，紧前尾段放最后；张量切割复用 Store.compose，
    # 合同与 Business_rust h3_prefix::materialize 一致：半开区间、档位 7/12/17、
    # prefix_frames=(slots-2)//5*17+5、audio 置零、几何/采样一致）。

    @staticmethod
    def frame_at(end):
        """槽边界→帧序的确定性单调推导（仅作 recipe 排序键）。"""
        frames = (end - 2) // 5 * 17 + 5 if end >= 2 else (end * 5 + 1) // 2
        return max(frames - 1, 0)

    def build_continuation(self, spec):
        """返回 (前缀产物记录, 段槽位布局[按传入序])。

        段布局供 lead_trim 语义使用:只裁前 N 段的回放(boundary_frames(累计槽))。
        prefix-* 整用时从其 manifest 的 experiment.sources 还原布局。"""
        with self.lock:
            described = []
            for position, segment in enumerate(spec["segments"]):
                artifact = segment["latent_id"]
                record = self.store.describe(artifact)
                total = record["shape"][2]
                bounds = segment["range"]
                if bounds is None:
                    require(len(spec["segments"]) == 1, "多段拼接时每段必须显式 latent_range",
                            "LATENT_CONTRACT_INVALID", 422)
                    if artifact.startswith("prefix-"):
                        sources = ((record.get("manifest") or {}).get("experiment")
                                   or {}).get("sources") or []
                        layout = [item["latent_slots"] for item in sources
                                  if isinstance(item, dict) and type(item.get("latent_slots")) is int]
                        anchor_slots = record["anchor_latent_frames"]
                        # 布局求和必须等于档位:外部/损坏 manifest 不符时回退单段整档
                        # 布局,否则作业生成后取结果才被"禁止盲裁"闸 422(GPU 白跑)。
                        if not layout or sum(layout) != anchor_slots:
                            layout = [anchor_slots]
                        return record, layout
                    require(total >= ANCHOR_SLOTS, "来源槽数不足以前缀锚定",
                            "LATENT_CONTRACT_INVALID", 422)
                    start, end = total - ANCHOR_SLOTS, total
                else:
                    require(artifact.startswith("source-"), "切片来源必须是 source-* 产物",
                            "LATENT_CONTRACT_INVALID", 422)
                    start, end = bounds
                    require(end <= total, "latent_range 越界（超出来源槽数）",
                            "LATENT_CONTRACT_INVALID", 422)
                described.append((position, artifact, record, start, end))
            slots = sum(end - start for _, _, _, start, end in described)
            anchor = spec.get("anchor")
            if anchor is None:
                anchor = slots if slots in PREFIX_FRAMES else None
            require(anchor is not None and slots == anchor,
                    f"切片总槽数须为 7/12/17 且与锚定档位一致（当前 {slots}）",
                    "LATENT_CONTRACT_INVALID", 422)
            segments, sources = [], {}
            for position, artifact, record, start, end in described:
                segments.append({
                    "source_shot_id": str(position), "source_story_index": position,
                    "observed_frame": self.frame_at(end),
                    "state_sha256": record["sha256"], "state_authority": "media-auto",
                    "latent_range": [start, end], "latent_slots": end - start,
                })
                sources[str(position)] = artifact
            recipe = {
                "status": "requires_materialization", "assembly": "temporal_concat",
                "audio_policy": "do_not_copy_source_audio",
                "anchor_latent_frames": anchor, "prefix_frames": PREFIX_FRAMES[anchor],
                "segments": segments,
            }
            recipe["recipe_sha256"] = sha(encode(recipe))
            return self.store.compose(recipe, sources), [end - start for _, _, _, start, end in described]

    # ── 提交 ──

    def submit(self, payload):
        parsed = self.validate(payload)
        job_id = parsed["job_id"]
        digest = sha(encode(payload))
        path = self.receipt_path(job_id)
        with self.lock:
            if path.is_file():
                record = self.load(job_id)
                require(record.get("digest") == digest, "同一作业 ID 的请求已变化",
                        "H3_JOB_CONFLICT", 409)
                return {"job_id": job_id, "sync": record.get("background") is False}
            engine_payload = {
                "prompt": parsed["prompt"],
                "target": {"short_edge": 768, "aspect_ratio": parsed["ratio"],
                           "duration_seconds": parsed["duration"]},
                "conditions": [{"type": a["type"], "uri": a["url"], "role": a["role"]}
                               for a in parsed["assets"]],
                "seed": parsed["seed"],
                "export_state": True,
            }
            engine_duration = parsed["duration"]
            anchor = None
            segment_slots = None
            trim = 0
            if parsed["continuation"]:
                prefix, segment_slots = self.build_continuation(parsed["continuation"])
                anchor = prefix["anchor_latent_frames"]
                state_url, manifest_url = self.state_urls(prefix["artifact_id"])
                engine_payload["h3_continuation"] = {
                    "state_url": state_url, "state_manifest_url": manifest_url,
                    "state_sha256": prefix["sha256"],
                    "anchor_latent_frames": anchor,
                }
            # lead_trim 语义：只裁前 N 个传入段的回放（保留后段回放作衔接桥）。
            # 缺省（不传）= 全裁：N 解析为段布局总数——必须在 build_continuation
            # 之后做（prefix-* 整用时段布局来自 manifest，段数 ≠ 请求段数）。
            # duration = 交付实收时长（保留回放 + 新内容）；引擎补偿量 = 裁切量本身，
            # N=0（全保留）不补偿，引擎目标 = duration。整秒上取，尾部不裁。
            lead = parsed["lead_trim"]
            if lead is None:
                lead = len(segment_slots) if segment_slots is not None else 0
            if parsed["continuation"]:
                require(lead <= len(segment_slots),
                        f"lead_trim 超出段数（前缀共 {len(segment_slots)} 段）",
                        "LATENT_CONTRACT_INVALID", 422)
                trim = boundary_frames(sum(segment_slots[:lead]))
            engine_duration = math.ceil(
                (parsed["duration"] * ENGINE_FPS + trim) / ENGINE_FPS)
            overhead = math.ceil(trim / ENGINE_FPS)
            require(engine_duration <= ENGINE_DURATION_MAX,
                    f"该请求（档位 {anchor or 0} 槽 + lead_trim={lead}）的最大时长为 "
                    f"{ENGINE_DURATION_MAX - overhead} 秒（引擎时长封顶 {ENGINE_DURATION_MAX}s）",
                    "LATENT_CONTRACT_INVALID", 422)
            engine_payload["target"]["duration_seconds"] = engine_duration
            engine_id = self.engine.submit(engine_payload)
            self.save({
                "job_id": job_id, "digest": digest, "status": "pending",
                "engine_job_id": engine_id, "created_at": time.time(),
                "background": parsed["background"], "model": MODEL,
                "seed": parsed["seed"], "prompt": parsed["prompt"],
                "assets": parsed["assets"], "ratio": parsed["ratio"],
                "duration": parsed["duration"], "latent_id": None,
                "anchor": anchor, "lead_trim": lead,
                "segment_slots": segment_slots,
                "request": payload,
            })
        return {"job_id": job_id, "sync": parsed["background"] is False}

    # ── 状态（B.4） ──

    def refresh(self, record):
        if record["status"] in {"completed", "failed", "cancelled"}:
            return record
        engine = self.engine.status(record["engine_job_id"])
        if engine.get("lost"):
            record["status"] = "failed"
            record["error"] = {"type": "internal_error",
                               "message": "引擎作业记录丢失（引擎重启），请重试作业"}
        elif engine["status"] == "failed":
            record["status"] = "failed"
            record["error"] = {"type": "upstream_api_error",
                               "message": self.engine.failure_detail(record["engine_job_id"])}
        elif engine["status"] == "completed":
            record["status"] = "completed"
            record["completed_at"] = time.time()
            record["elapsed_s"] = round(record["completed_at"] - record["created_at"], 3)
        else:
            record["status"] = "pending" if engine["status"] == "pending" else "running"
        with self.lock:
            self.save(record)
        return record

    def wait(self, record, budget):
        deadline = time.monotonic() + max(0, min(budget, WAIT_MAX))
        while True:
            record = self.refresh(record)
            if record["status"] not in {"pending", "running"} or time.monotonic() >= deadline:
                return record
            time.sleep(POLL_INTERVAL)

    def status_body(self, record):
        stage = {"pending": "queued", "running": "generating",
                 "completed": "done"}.get(record["status"])
        body = {
            "job_id": record["job_id"], "status": record["status"], "model": MODEL,
            "background": record.get("background", True),
            "created_at": record["created_at"], "started_at": None,
            "completed_at": record.get("completed_at"), "elapsed_s": record.get("elapsed_s"),
            "stage": stage, "progress": None,
        }
        if record["status"] == "failed":
            body["error"] = record.get("error") or {"type": "internal_error", "message": "未知失败"}
        return body

    # ── 结果（B.5 + extra.latent_id） ──

    def archive(self, record):
        if record.get("latent_id"):
            return record["latent_id"]
        engine_id = record["engine_job_id"]
        _, manifest_raw = self.engine.fetch_file(engine_id, "state.manifest.json")
        _, state_raw = self.engine.fetch_file(engine_id, "state.safetensors")
        require(len(state_raw) <= MAX_STATE, "引擎状态张量超限", "upstream_api_error", 502)
        manifest = json.loads(manifest_raw)
        checked_bundle(state_raw, manifest)
        created = manifest.get("created_at_unix")
        require(type(created) in (int, float) and 0 < created <= time.time() + 5, "H3 产出时间无效")
        created = min(created, time.time())
        manifest["delivery"] = {}
        with self.lock:
            artifact = "source-" + sha(record["job_id"].encode())
            self.store.publish(artifact, state_raw, manifest,
                               job_id=record["job_id"], created_at=created,
                               expires_at=created + self.store.retention)
            record["latent_id"] = artifact
            self.save(record)
        return artifact

    def delivery_dir(self, job_id):
        path = Path(self.store.root) / "delivery" / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def ensure_delivery(self, record, manifest):
        """交付裁切（移植 Business_rust crop_delivery，v3 原生裁点）。

        只掐头部前缀回放帧，尾部全保留；四道闸：引擎回执档位、manifest fps=24、
        解码帧数与 manifest 对账、新内容 ≥96 帧。原片从引擎直接读流、即取即弃，
        本服务只落盘裁切后的交付版。裁不了的情形降级为引擎流式直出并标注。"""
        job = record["job_id"]
        receipt_path = self.delivery_dir(job) / "receipt.json"
        if receipt_path.is_file():
            try:
                return json.loads(read_limited(receipt_path, MAX_JSON))
            except (ValueError, OSError):
                pass
        timeline = manifest.get("video_timeline") or {}
        resolved = (manifest.get("continuation") or {}).get("resolved_anchor_latent_frames")
        has_continuation = record.get("anchor") is not None or resolved in PREFIX_FRAMES
        if timeline.get("fps") != ENGINE_FPS or (has_continuation and resolved not in PREFIX_FRAMES):
            return {"status": "anchor-mismatch", "resolved_anchor_latent_frames": resolved}

        def finalize(status, **fields):
            receipt = {"status": status, "executor": "business-runtime", **fields}
            atomic_write(receipt_path, encode(receipt))
            return receipt

        # lead_trim 语义：只裁前 N 个传入段的回放（boundary_frames(累计槽)）。
        # 段布局取自登记；旧回执（无段布局）一律按"全裁"兼容。引擎回执档位
        # 必须等于段槽总和（禁止盲裁）。
        lead = record.get("lead_trim") or 0
        segment_slots = record.get("segment_slots")
        if has_continuation:
            if not segment_slots:
                cum = resolved
            else:
                require(sum(segment_slots) == resolved,
                        "引擎回执档位与前缀段槽总和不一致，禁止盲裁",
                        "LATENT_CONTRACT_INVALID", 422)
                require(lead <= len(segment_slots), "lead_trim 超出段数",
                        "LATENT_CONTRACT_INVALID", 422)
                cum = sum(segment_slots[:lead])
            trim_start = boundary_frames(cum)
        else:
            cum, trim_start = 0, 0
        raw_frames = int(timeline.get("frame_count") or 0)
        if trim_start == 0:
            # N=0（或无回放可裁）：不裁不编码，原片直出，仅落回执供对账。
            return finalize("applied", lead_trim=lead, trim_start_frame=0,
                            content_slot_offset=0, raw_frame_count=raw_frames,
                            delivered_frames=raw_frames,
                            duration_s=round(raw_frames / ENGINE_FPS, 3))
        if raw_frames - trim_start < DELIVERY_MIN_FRAMES:
            return finalize("uncropped-short-content", trim_start_frame=trim_start,
                            raw_frame_count=raw_frames, lead_trim=lead,
                            content_slot_offset=cum)
        try:
            # 原片中转:拉到临时文件供 ffprobe/ffmpeg 精确解码,裁完即删(不持久化)。
            # 文件名唯一化:并发首取同一作业时各自独立中转,不互踩临时文件;
            # 最终 rename 到 delivered.mp4 是原子替换,后写者内容相同无副作用。
            tag = uuid.uuid4().hex
            raw_part = self.delivery_dir(job) / f"raw.{tag}.part.mp4"
            _, body = self.engine.fetch_file(record["engine_job_id"], "video.mp4")
            atomic_write(raw_part, body)
            try:
                frames, rate = probe_video(raw_part)
                if frames != raw_frames or rate != f"{ENGINE_FPS}/1":
                    return finalize("anchor-mismatch", trim_start_frame=trim_start,
                                    raw_frame_count=raw_frames, probed_frames=frames)
                count = raw_frames - trim_start
                part = self.delivery_dir(job) / f"delivered.{tag}.part.mp4"
                ffmpeg_crop(raw_part, part, trim_start, count)
                delivered, _ = probe_video(part)
                if delivered != count:
                    part.unlink(missing_ok=True)
                    return finalize("crop-failed", expected_frames=count, delivered_frames=delivered)
                part.replace(self.delivery_dir(job) / "delivered.mp4")
            finally:
                raw_part.unlink(missing_ok=True)
            return finalize("applied", trim_start_frame=trim_start, raw_frame_count=raw_frames,
                            delivered_frames=count, duration_s=round(count / ENGINE_FPS, 3),
                            lead_trim=lead, content_slot_offset=cum,
                            raw_new_frame_range=[trim_start, raw_frames],
                            timing_validation="manifest_and_decoded_frame_count")
        except (subprocess.SubprocessError, OSError, ValueError, IndexError) as error:
            # 瞬态（引擎不可达/ffmpeg 失败）不落回执，下次取结果重试。
            logging.warning("交付裁切失败 job=%s: %s", job, error)
            return {"status": "crop-failed", "detail": str(error)[:200]}

    def result_body(self, record):
        latent_id, manifest = None, {}
        try:
            latent_id = self.archive(record)
            manifest = self.store.describe(latent_id)["manifest"]
        except (LatentError, urllib.error.URLError, ValueError, OSError) as error:
            logging.warning("latent 归档失败 job=%s: %s", record["job_id"], error)
        job_id = record["job_id"]
        delivery = None
        # anchor 优先取登记；存量回执(裁切功能之前)从归档 manifest 的引擎回执推导；
        # lead_trim 单独设置时（首段跳过开头单元）也需触发交付裁切。
        resolved_backfill = (manifest.get("continuation") or {}).get("resolved_anchor_latent_frames")
        if record.get("anchor") or record.get("lead_trim") or resolved_backfill in PREFIX_FRAMES:
            delivery = self.ensure_delivery(record, manifest)
        artifact = {"type": "video", "url": self.video_url(job_id),
                    "mime_type": "video/mp4", "seed": record.get("seed")}
        delivered = Path(self.store.root) / "delivery" / job_id / "delivered.mp4"
        if delivered.is_file():
            artifact["size_bytes"] = delivered.stat().st_size
        extra = ({"latent_id": latent_id,
                  "latent_expires_at": self.store.describe(latent_id)["expires_at"]}
                 if latent_id else {"latent_status": "unavailable"})
        if delivery:
            extra["delivery"] = delivery
        return {
            "job_id": job_id, "status": "completed", "model": MODEL, "batch": 1,
            "artifacts": [artifact],
            "created_at": record["created_at"], "completed_at": record["completed_at"],
            "elapsed_s": record.get("elapsed_s"),
            "extra": extra,
        }
