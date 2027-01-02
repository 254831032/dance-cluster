"""本地 Web / 桌面界面：左侧菜单 + 三个页面 + 左下角设置。

页面：
  1. 原视频库 —— 添加/移除文件夹，扫描并分组，看视频清单
  2. 音频分组 —— 音乐组列表，组名可改（默认取组内一个视频的文件名）
  3. 动作分组 —— 同上
设置（左下角）：
  缓存目录（必填）。不设置时禁止其它操作。

后端是个 Flask 进程，桌面模式（pywebview）和浏览器模式共用同一套。
"""

from __future__ import annotations

import gzip
import io
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file

from . import config, db, ffmpeg, flow, fs_manager, funscript, music_id, osr, pipeline, pose, scriptgen, scripts, shrink, task_manager, trim
from .config import AppConfig
from .db import Store, _now

app = Flask(__name__)

_lock = threading.Lock()
_ui = {"desktop": False, "window": None}
_app_state: dict = {"cache_dir": ""}
_video_path_cache: dict[int, tuple[str, str]] = {}
_video_path_cache_guard = threading.Lock()


def _direct_url(path: str | Path | None) -> str:
    """将本地文件路径转为 WebView2 零拷贝虚拟域名 URL（仅桌面模式已挂载时返回，否则空串）。"""
    fn = _ui.get("to_virtual_url")
    if not fn or not path:
        return ""
    try:
        return str(fn(path) or "")
    except Exception:
        return ""


def _existing_thumb_names() -> tuple[Path, set[str]]:
    """一次性扫描 thumbs 目录已有文件名（~1ms），避免对千余个视频逐一 stat。"""
    tdir = _thumb_dir()
    names: set[str] = set()
    try:
        with os.scandir(tdir) as it:
            for entry in it:
                if entry.is_file():
                    names.add(entry.name)
    except OSError:
        pass
    return tdir, names


def _invalidate_video_cache(ids=None) -> None:
    with _video_path_cache_guard:
        if ids is None:
            _video_path_cache.clear()
        else:
            for vid in ids:
                _video_path_cache.pop(int(vid), None)


def _get_video_paths(video_id: int) -> tuple[str, str] | None:
    """热路径缓存：video_id -> (path, cache_dir)，避免每个视频流/动图 Range 请求都反复开关 SQLite。"""
    vid = int(video_id)
    with _video_path_cache_guard:
        cached = _video_path_cache.get(vid)
    if cached is not None:
        return cached
    row = _get_row(vid)
    if row is None:
        return None
    pair = (str(row["path"] or ""), str(row["cache_dir"] or ""))
    with _video_path_cache_guard:
        if len(_video_path_cache) > 8192:
            _video_path_cache.clear()
        _video_path_cache[vid] = pair
    return pair


# 静态大文本（HTML / vendor JS）预压缩 gzip 缓存 + funscript 解析结果 LRU 缓存
_GZIP_STATIC_LOCK = threading.Lock()
_GZIP_STATIC_CACHE: dict[str, tuple[float, int, bytes, bytes]] = {}  # key -> (mtime, size, raw_or_empty, gz_bytes)
_INDEX_HTML_GZ: bytes | None = None

_FUNSCRIPT_CACHE_LOCK = threading.Lock()
_FUNSCRIPT_CACHE: dict[int, tuple[tuple, dict]] = {}  # vid -> (files_sig, payload_dict)
_FUNSCRIPT_CACHE_MAX = 64


def _invalidate_funscript_cache(video_id: int | None = None) -> None:
    with _FUNSCRIPT_CACHE_LOCK:
        if video_id is None:
            _FUNSCRIPT_CACHE.clear()
        else:
            _FUNSCRIPT_CACHE.pop(int(video_id), None)


def _serve_cached_text_file(path: Path, mimetype: str, max_age: int = 0) -> Response:
    """带 mtime 校验的静态文本/JS 文件服务：命中 Accept-Encoding: gzip 时直接返回预压缩字节。"""
    st = path.stat()
    key = str(path)
    want_gz = "gzip" in (request.headers.get("Accept-Encoding") or "").lower()
    with _GZIP_STATIC_LOCK:
        ent = _GZIP_STATIC_CACHE.get(key)
        if ent is None or ent[0] != st.st_mtime or ent[1] != st.st_size:
            raw = path.read_bytes()
            gz = gzip.compress(raw, compresslevel=6) if len(raw) >= 2048 else b""
            # 仅对 <= 512KB 文件保留 raw，超大 vendor JS 不在内存重复存一份未压缩 8MB
            keep_raw = raw if len(raw) <= 524288 else b""
            ent = (st.st_mtime, st.st_size, keep_raw, gz)
            _GZIP_STATIC_CACHE[key] = ent
    _, size, keep_raw, gz = ent
    if want_gz and gz:
        resp = Response(gz, mimetype=mimetype)
        resp.headers["Content-Encoding"] = "gzip"
        resp.headers["Content-Length"] = str(len(gz))
        resp.headers["Vary"] = "Accept-Encoding"
        if max_age > 0:
            resp.headers["Cache-Control"] = f"public, max-age={max_age}"
        else:
            resp.headers["Cache-Control"] = "no-cache"
        return resp
    if keep_raw:
        resp = Response(keep_raw, mimetype=mimetype)
        resp.headers["Content-Length"] = str(len(keep_raw))
        resp.headers["Cache-Control"] = f"public, max-age={max_age}" if max_age > 0 else "no-cache"
        return resp
    return send_file(path, mimetype=mimetype, max_age=max_age)


@app.after_request
def _compress_json_response(resp: Response):
    """对较大的 JSON / HTML / JS / CSS 响应启用 gzip 压缩（跳过流式/SSE/已编码响应）。"""
    try:
        if (
            resp.direct_passthrough
            or resp.status_code < 200
            or resp.status_code >= 300
            or "Content-Encoding" in resp.headers
            or "gzip" not in (request.headers.get("Accept-Encoding") or "").lower()
        ):
            return resp
        ctype = (resp.content_type or "").lower()
        if not any(t in ctype for t in ("application/json", "text/html", "javascript", "text/css")):
            return resp
        data = resp.get_data()
        if len(data) < 2048:
            return resp
        compressed = gzip.compress(data, compresslevel=5)
        if len(compressed) >= len(data):
            return resp
        resp.set_data(compressed)
        resp.headers["Content-Encoding"] = "gzip"
        resp.headers["Content-Length"] = str(len(compressed))
        vary = resp.headers.get("Vary")
        if not vary:
            resp.headers["Vary"] = "Accept-Encoding"
        elif "accept-encoding" not in vary.lower():
            resp.headers["Vary"] = f"{vary}, Accept-Encoding"
    except Exception:
        pass
    return resp


class _Cancelled(Exception):
    pass


# ---------- 基础设施 ----------
def _current_cache_dir() -> str:
    cd = _app_state.get("cache_dir")
    if cd:
        return cd
    return config.load_settings().get("cache_dir", "") or ""


def _cfg() -> AppConfig:
    cfg = AppConfig()
    cfg.cache_dir = _current_cache_dir()
    s = config.load_settings()
    m = s.get("model", "heavy")
    cfg.pose.model = m if m in config.MODEL_FILES else "heavy"
    return cfg


def _writable_default_cache() -> str:
    """依次尝试几个候选位置，返回第一个真正可写的目录。

    这样「使用默认目录」按钮永远给出能用的路径：
      正常环境 → ~/DanceCluster/cache
      开发沙箱 → 项目目录/cache 或系统临时目录
    """
    import tempfile

    candidates = [
        Path.home() / "DanceCluster" / "cache",
        config.PROJECT_ROOT / "cache",
        Path(tempfile.gettempdir()) / "DanceCluster" / "cache",
    ]
    for c in candidates:
        try:
            c.mkdir(parents=True, exist_ok=True)
            probe = c / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return str(c)
        except Exception:
            continue
    return str(Path.home() / "DanceCluster" / "cache")


def _store() -> Store:
    cd = _current_cache_dir()
    if not cd:
        raise RuntimeError("尚未设置缓存目录")
    Path(cd).mkdir(parents=True, exist_ok=True)
    return Store(pipeline.db_path(_cfg()))


_ensure_locks: dict = {}
_ensure_locks_guard = threading.Lock()


def _ensure_cache(row, need_pose: bool = True, need_clip: bool = True) -> bool:
    """预览前确保该视频的中间文件存在；缺失则从源视频按需重建。

    带 per-video 锁，避免并发预览触发重复提取。源视频缺失时返回 False。
    need_pose=False, need_clip=False 时只保证音频文件，绝不顺带裁剪 clip.mp4。
    """
    vid = int(row["id"])
    with _ensure_locks_guard:
        lock = _ensure_locks.setdefault(vid, threading.Lock())
    with lock:
        cdir = Path(row["cache_dir"])
        if need_pose:
            needed = (cdir / "clip.mp4", cdir / "pose.npz", cdir / "audio.m4a")
        elif need_clip:
            needed = (cdir / "clip.mp4", cdir / "audio.m4a")
        else:
            needed = (cdir / "audio.m4a",)
        if all(p.exists() for p in needed):
            return True
        try:
            pipeline.ensure_video_cache(row, _cfg(), with_pose=need_pose, with_clip=need_clip)
        except Exception:
            return False
    return True


# ---------- 缩略图：原子生成 + 后台预热 ----------
def _thumb_dir() -> Path:
    return Path(_current_cache_dir()) / "thumbs"


_THUMB_FILES = {
    "thumb": "{id}.jpg",
    "gif": "{id}.gif",
    "thumb_mp4": "{id}_thumb.mp4",
    "skel": "{id}_skel.png",
    "skel_gif": "{id}_skel.gif",
    "preview": "{id}_preview.mp4",
}


def _thumb_path(video_id: int, kind: str) -> Path:
    return _thumb_dir() / _THUMB_FILES[kind].format(id=video_id)


def _get_row(video_id: int):
    try:
        store = _store()
    except RuntimeError:
        return None
    try:
        return store.get_meta_by_id(video_id)
    finally:
        store.close()


def _atomic_generate(generate_fn, out: Path) -> bool:
    """生成到临时文件，成功后原子替换；失败清理，保证下次可重试。

    临时名保留原扩展名（.jpg/.gif/.mp4），否则 ffmpeg 无法按扩展名判断格式。
    """
    out = Path(out)
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    try:
        generate_fn(tmp)
        if not tmp.exists():
            return False
        os.replace(tmp, out)
        return True
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        return False


def _generate_thumb(video_id: int, kind: str, row: dict, out: Path) -> None:
    cdir = Path(row["cache_dir"])
    aspect = (row["width"] / row["height"]) if (row["width"] and row["height"]) else 0.75
    if kind == "thumb":
        ffmpeg.extract_thumbnail(row["path"], out, at=1.0)
    elif kind == "gif":
        dur = max(2.0, min(float(row["duration"] or 8.0), 6.0))
        ffmpeg.extract_gif(row["path"], out, at=0.0, duration=dur, fps=3, width=160)
    elif kind == "thumb_mp4":
        cfg = _cfg()
        clip = cdir / "clip.mp4"
        # 先确保 720p 代理存在（4K 只解这一次），缩略图和骨架预览共用，避免各自解 4K
        if not clip.exists():
            ffmpeg.cut_clip(row["path"], clip, cfg.clip.start, cfg.clip.duration,
                            cfg.clip.reencode, max_height=cfg.clip.max_height)
        dur = max(2.0, min(float(row["duration"] or 20.0), float(cfg.clip.duration or 20.0)))
        ffmpeg.extract_mp4_thumb(str(clip), out, at=0.0, duration=dur, fps=6, width=220)
    elif kind == "skel":
        pose_npz = cdir / "pose.npz"
        if pose_npz.exists():
            pose.render_skeleton_frame(pose_npz, out, width=320, aspect=aspect)
    elif kind == "skel_gif":
        pose_npz = cdir / "pose.npz"
        if pose_npz.exists():
            clip_sec = min(float(row["duration"] or 8.0), 20.0)
            pose.render_skeleton_gif(pose_npz, out, fps=6,
                                     max_seconds=max(2, int(min(clip_sec, 12.0))),
                                     width=320, aspect=aspect)
    elif kind == "preview":
        pose_npz = cdir / "pose.npz"
        audio = cdir / "audio.m4a"
        if not audio.exists():
            audio = cdir / "audio.wav"
        if pose_npz.exists() and audio.exists():
            pose.render_preview_video(pose_npz, audio, out, fps=6, width=320, aspect=aspect)


_thumb_locks: dict = {}
_thumb_locks_guard = threading.Lock()


def _thumb_lock(key) -> threading.Lock:
    with _thumb_locks_guard:
        return _thumb_locks.setdefault(key, threading.Lock())


def _generate_thumb_sync(video_id: int, kind: str) -> Path | None:
    """按需同步生成缩略图（带 per-key 锁，避免并发重复生成）。

    成功返回路径；失败返回 None（不落盘残缺文件，下次请求自动重试）。
    """
    out = _thumb_path(video_id, kind)
    if out.exists():
        return out
    row = _get_row(video_id)
    if row is None:
        return None
    key = (video_id, kind)
    with _thumb_lock(key):
        if out.exists():
            return out
        if _atomic_generate(lambda tmp: _generate_thumb(video_id, kind, row, tmp), out):
            return out
        return None


def pre_generate_thumbs(ids) -> None:
    """提取完成后后台预热「静态缩略图」（便宜）。动画缩略图按需生成，
    避免后台为了动画图白白解码 4K（生成 720p clip）。"""
    def _worker():
        for vid in ids:
            try:
                _generate_thumb_sync(vid, "thumb")
            except Exception:
                pass
    threading.Thread(target=_worker, daemon=True).start()


def _task_summary(t: dict, include_detail: bool = False) -> dict:
    return task_manager.task_summary(t, include_detail=include_detail)


def _is_running() -> bool:
    return _task_mgr.is_running()


def _snapshot(store=None) -> dict:
    return _task_mgr.snapshot(store=store)


def submit_task(kind: str, payload: dict, title: str = "") -> tuple[int, str | None]:
    return _task_mgr.submit(kind, payload, title=title)


def _counts() -> dict:
    """统计各状态视频数（单条 SQL 聚合，避免全表扫描）。"""
    store = _store()
    try:
        return store.video_counts()
    finally:
        store.close()


def _run_music_task(ctx: task_manager.TaskContext, payload: dict) -> None:
    cfg = _cfg()
    cfg.clip.start = float(payload.get("start", 0.0))
    cfg.clip.duration = float(payload.get("duration", 15.0))
    cfg.match.music_threshold = float(payload.get("music", 0.55))
    cfg.match.dance_threshold = float(payload.get("dance", 0.35))
    cfg.match.mirror_invariant = bool(payload.get("mirror", True))

    store = _store()
    try:
        store.reset_stale_extracting()
        if payload.get("recluster_only"):
            dropped = store.clear_pair_cache("music")
            ctx.log(f"已清空旧版音乐相似度缓存（{dropped} 条），将按新版双向偏移 + 双验证算法重算（不重抽音频，保留全部已识别歌名）…")
    finally:
        store.close()

    scan = payload.get("scan")
    st_scan: dict | None = None
    if scan:
        ctx.set_phase("scanning", "正在扫描文件…")
        folder = scan.get("folder")
        paths = scan.get("paths")
        if folder:
            ctx.log(f"扫描文件夹：{folder}")
            st_scan = pipeline.register_folder(folder, cfg, progress=ctx.progress)
        elif paths:
            ctx.log(f"扫描指定视频（{len(paths)} 个）…")
            st_scan = pipeline.register_videos(paths, cfg, progress=ctx.progress)
        if st_scan is not None:
            dup_cnt = int(st_scan.get("duplicate", 0))
            dup_part = f"，跨目录重复跳过 {dup_cnt} 个" if dup_cnt else ""
            ctx.log(
                f"扫描完成：共发现 {st_scan['scanned']} 个视频，新增登记 {st_scan['added']} 个，"
                f"同路径已存在跳过 {st_scan['already']} 个{dup_part}"
            )
            dup_items = st_scan.get("duplicate_items") or []
            for item in dup_items[:10]:
                ctx.log(f"  ↳ 跳过重复：{item['name']}（与 {item['existing']} 内容完全一致）")
            if dup_cnt > 10:
                ctx.log(f"  ↳ 其余 {dup_cnt - 10} 个重复文件已一并跳过")

    ctx.check_cancel()
    only_ids = payload.get("ids")
    before = _counts()
    store = _store()
    try:
        need_extract = (
            len(only_ids)
            if only_ids
            else store.count_need_extract(pipeline.FEATURE_VERSION)
        )
        # 收集本次实际待提取的视频 id，后续仅对增量视频预热缩略图
        if only_ids:
            thumb_target_ids = [int(x) for x in only_ids]
        else:
            meta_before = store.list_videos_meta()
            thumb_target_ids = [
                int(r["id"]) for r in meta_before
                if r["status"] in ("pending", "error")
                or (r["status"] in ("ok", "no_pose") and int(r.get("feature_version") or 0) < pipeline.FEATURE_VERSION)
            ]
    finally:
        store.close()

    # 导入扫描全部为已存在/重复文件，且库内无待处理视频 → 直接秒跳过提取与分组
    if scan and not only_ids and need_extract == 0:
        ctx.set_phase("finalizing", "无新增视频，跳过提取与分组")
        ctx.set_detail({
            "summary": {
                "total": before["total"],
                "done": before["done"],
                "pending": before["pending"],
                "error": before["error"],
            },
            "videos": [],
        })
        ctx.log(
            f"全部视频均已存在于库中（无新增、无待处理），已直接跳过提取与分组。"
            f"当前库共 {before['total']} 个视频。"
        )
        return

    ctx.set_phase("extracting", "准备提取音频特征…", total=need_extract)
    ctx.log(f"开始提取（待处理 {need_extract} 个，已完成 {before['done']} 个将跳过）…")
    records = pipeline.process_pending(
        cfg, progress=ctx.progress, only_ids=only_ids, with_pose=False
    )

    ctx.check_cancel()
    recluster_only = bool(payload.get("recluster_only"))
    if recluster_only:
        ctx.set_phase("grouping", f"准备全量重算音频分组（共 {len(records)} 个视频）…", total=len(records))
        ctx.log(f"正在按新版算法全量重算 {len(records)} 个视频的音频分组…")
    else:
        ctx.set_phase("grouping", "正在增量归组新增视频（保留已有分组与手动调整）…", total=len(records))
        ctx.log("提取完成，正在为新增/未分组视频增量分配音频分组（已有分组与手动拆分保持不变）…")
    pipeline.group(records, cfg, progress=ctx.progress, incremental=not recluster_only)

    ctx.check_cancel()
    ctx.set_phase("finalizing", "正在保存任务详情与预热缩略图…")
    if thumb_target_ids:
        pre_generate_thumbs(thumb_target_ids)
    after = _counts()

    # 详情：本任务范围内的每视频状态
    store = _store()
    try:
        rows = store.list_videos_meta()
        scope = payload.get("ids")
        if scope:
            sset = set(int(x) for x in scope)
            rows = [r for r in rows if r["id"] in sset]
        detail = {
            "summary": {
                "total": len(rows),
                "done": sum(1 for r in rows if r["status"] in ("ok", "no_pose")),
                "pending": sum(1 for r in rows if r["status"] in ("pending", "extracting")),
                "error": sum(1 for r in rows if r["status"] == "error"),
            },
            "videos": [{"id": r["id"], "name": r["name"], "status": r["status"]} for r in rows],
        }
        ctx.set_detail(detail)
    finally:
        store.close()

    ctx.log(
        f"完成：共 {after['total']} 个视频，"
        f"已完成 {after['done']} 个（本次新增 {max(after['done'] - before['done'], 0)} 个，"
        f"跳过 {before['done']} 个已完成），失败 {after['error']} 个，待处理 {after['pending']} 个"
    )


def _run_dance_task(ctx: task_manager.TaskContext, payload: dict) -> None:
    ids = [int(x) for x in payload.get("ids", [])]
    ctx.set_phase("extracting", f"准备提取骨架（{len(ids)} 个视频）…", total=len(ids))
    ctx.log(f"开始动作分组：共 {len(ids)} 个视频")
    res = pipeline.submit_dance_group(ids, _cfg(), progress=ctx.progress)
    ctx.set_phase("finalizing", "正在保存动作分组结果…")
    if not res.get("ok"):
        ctx.log(f"动作分组失败：{res.get('error')}")
    else:
        ctx.log(f"动作分组完成：{res.get('grouped')}/{res.get('total')} 个有骨架")
    ctx.set_detail({
        "grouped": res.get("grouped", 0), "total": res.get("total", 0),
    })


def _parse_bake_params(body: dict | None) -> scriptgen.BakeParams:
    b = body or {}
    preset = str(b.get("preset") or "dance").strip().lower()
    overrides: dict = {}
    if isinstance(b.get("axes"), list) and b["axes"]:
        overrides["axes"] = [str(x).upper() for x in b["axes"] if str(x).upper() in scriptgen.STD_AXES]
    for fkey in ("sensitivity", "secondary_gain", "low_hz", "high_hz", "beat_snap", "min_prominence", "dp_epsilon", "max_speed", "tcn_blend"):
        if b.get(fkey) is not None:
            try:
                overrides[fkey] = float(b[fkey])
            except (TypeError, ValueError):
                pass
    for ikey in ("beat_window_ms", "min_dt_ms"):
        if b.get(ikey) is not None:
            try:
                overrides[ikey] = int(b[ikey])
            except (TypeError, ValueError):
                pass
    if b.get("invert_l0") is not None:
        overrides["invert_l0"] = bool(b["invert_l0"])
    if b.get("use_tcn") is not None:
        overrides["use_tcn"] = bool(b["use_tcn"])
    if isinstance(b.get("axis_gains"), dict):
        ag = {}
        for k, v in b["axis_gains"].items():
            ku = str(k).upper()
            if ku in scriptgen.STD_AXES:
                try:
                    ag[ku] = max(0.0, min(2.0, float(v)))
                except (TypeError, ValueError):
                    pass
        if ag:
            overrides["axis_gains"] = ag
    return scriptgen.BakeParams.from_preset(preset, **overrides)


def _run_scriptgen_task(ctx: task_manager.TaskContext, payload: dict) -> None:
    cd = _current_cache_dir()
    if not cd:
        raise RuntimeError("尚未设置缓存目录")
    ids = [int(x) for x in (payload.get("ids") or [])]
    if not ids and payload.get("video_id") is not None:
        ids = [int(payload["video_id"])]
    if not ids:
        raise RuntimeError("缺少目标视频 ID")

    params = _parse_bake_params(payload.get("params") or payload)
    quality = str(payload.get("quality") or "fast").strip().lower()
    force_recompute = bool(payload.get("force_recompute", False))
    writeback = bool(payload.get("writeback", False))
    skip_existing = bool(payload.get("skip_existing", False))
    analysis_fps = float(payload.get("analysis_fps") or 30.0)

    total = len(ids)
    done_cnt = 0
    skip_cnt = 0
    err_cnt = 0
    video_items: list[dict] = []

    for idx, vid in enumerate(ids, 1):
        ctx.check_cancel()
        row = _get_row(vid)
        if row is None:
            err_cnt += 1
            video_items.append({"id": vid, "name": f"#{vid}", "status": "error", "error": "视频不存在"})
            continue

        vname = row["name"]
        vpath = row["path"]
        vcache = row["cache_dir"]
        if skip_existing and int(row.get("funscript_count") or 0) > 0:
            skip_cnt += 1
            ctx.log(f"[{idx}/{total}] 跳过已有脚本：{vname}")
            video_items.append({"id": vid, "name": vname, "status": "skipped"})
            continue

        try:
            ctx.log(f"[{idx}/{total}] 开始生成多轴脚本：{vname}（模式={params.preset}，画质={quality}）")
            res = scriptgen.generate_for_video(
                vpath,
                cache_dir=vcache,
                params=params,
                analysis_fps=analysis_fps,
                quality=quality,
                force_recompute=force_recompute,
                ctx=ctx if total == 1 else None,
            )
            axes_summary = {ax: len(acts) for ax, acts in res["tracks"].items() if acts}
            if writeback:
                files = scriptgen.tracks_to_funscript_files(Path(vpath).stem, res["tracks"])
                if not files:
                    raise RuntimeError("未生成有效动作点")
                scripts.writeback(
                    cd, vid, vpath, files,
                    note=f"AI 多轴生成 ({params.preset}/{quality})",
                )
                _sync_video_funscript_db(vid, vpath)
            done_cnt += 1
            ctx.log(
                f"[{idx}/{total}] 完成：{vname}（{len(axes_summary)} 轴，{res['num_shots']} 镜头，"
                f"BPM={res['tempo_bpm']:.1f}，耗时 {res['elapsed_sec']:.1f}s）"
            )
            video_items.append({
                "id": vid,
                "name": vname,
                "status": "ok",
                "axes": axes_summary,
                "num_shots": res["num_shots"],
                "tempo_bpm": res["tempo_bpm"],
                "elapsed_sec": res["elapsed_sec"],
            })
        except task_manager.TaskCancelled:
            raise
        except Exception as exc:
            err_cnt += 1
            ctx.log(f"[{idx}/{total}] 失败：{vname} — {exc}")
            video_items.append({"id": vid, "name": vname, "status": "error", "error": str(exc)})

        if total > 1:
            ctx.progress(idx, total, f"批量生成脚本 [{idx}/{total}] {vname}", "extracting")

    ctx.set_phase("finalizing", "整理生成结果…")
    ctx.set_detail({
        "summary": {"total": total, "done": done_cnt, "skipped": skip_cnt, "error": err_cnt, "pending": 0},
        "videos": video_items,
    })


def _run_pelvis_task(ctx: task_manager.TaskContext, payload: dict) -> None:
    cd = _current_cache_dir()
    if not cd:
        raise RuntimeError("尚未设置缓存目录")
    vid = int(payload["video_id"])
    row = _get_row(vid)
    if row is None:
        raise RuntimeError("视频不存在")
    force = bool(payload.get("force_recompute", False))
    data = scriptgen.pelvis_tracker.extract_pelvis_signals(
        row["path"],
        cache_dir=row["cache_dir"],
        analysis_fps=30.0,
        force_recompute=force,
        ctx=ctx,
    )
    ctx.set_phase("finalizing", "完成骨盆随动信号落盘")
    n_frames = int(len(data["frame_times_ms"]))
    n_shots = int(len(data["shot_bounds"]))
    ctx.set_detail({
        "summary": {"total": 1, "done": 1, "error": 0, "pending": 0},
        "videos": [{"id": vid, "name": row["name"], "status": "ok", "frames": n_frames, "num_shots": n_shots}],
    })


def _run_music_id_task(ctx: task_manager.TaskContext, payload: dict) -> None:
    """按需联网识别音频分组歌名（每组仅抽 1 个代表视频 12 秒，不扫描全库）。

    默认 auto_rename=False：只产出候选识别结果供用户在「音频分组」确认写回。
    """
    gkeys = [int(k) for k in (payload.get("group_keys") or [])]
    auto_rename = bool(payload.get("auto_rename", False))
    force_rename = bool(payload.get("force_rename", False))
    proxy = str(payload.get("proxy") or "").strip() or None
    engine = str(payload.get("engine") or "").strip() or None
    total = len(gkeys)
    if total == 0:
        ctx.set_phase("finalizing", "没有需要识别的音频分组")
        ctx.set_detail({
            "summary": {"total": 0, "done": 0, "skipped": 0, "error": 0, "pending": 0},
            "videos": [],
            "candidates": [],
        })
        return

    eff_engine = engine or music_id.load_acr_config()["engine"]
    ctx.set_phase("extracting", f"准备联网识曲（{eff_engine} · 共 {total} 个分组）", total=total)
    matched_cnt = 0
    missed_cnt = 0
    err_cnt = 0
    items = []
    candidates = []
    store = _store()
    try:
        cur_names = {int(g["key"]): g["name"] for g in store.groups_overview("music")}

        def _flush_detail() -> None:
            ctx.set_detail({
                "summary": {
                    "total": total,
                    "done": matched_cnt,
                    "skipped": missed_cnt,
                    "error": err_cnt,
                    "pending": max(0, total - matched_cnt - missed_cnt - err_cnt),
                },
                "videos": items,
                "candidates": candidates,
            })

        for idx, gk in enumerate(gkeys, start=1):
            ctx.check_cancel()
            cur_name = cur_names.get(gk, f"音乐组 {gk}")
            ctx.progress(idx - 1, total, f"正在识别音频分组 #{gk} ({cur_name}) [{idx}/{total}]", "extracting")
            try:
                res = music_id.recognize_music_group(
                    store,
                    gk,
                    auto_rename=auto_rename,
                    force_rename=force_rename,
                    proxy=proxy,
                    cancel_check=ctx.check_cancel,
                    engine=eff_engine,
                    on_log=lambda m: ctx.log("  " + m),
                )
                if res.get("matched"):
                    matched_cnt += 1
                    title_only = (res.get("title") or res.get("display_name") or "").strip()
                    artist_txt = (res.get("artist") or "").strip()
                    rt = f" [{res['route']}]" if res.get("route") else ""
                    ar_log = f"（歌手：{artist_txt}）" if artist_txt else ""
                    ctx.log(f"✓ 组 #{gk} ({cur_name}) → {title_only}{ar_log}{rt}")
                    items.append({
                        "id": int(res.get("rep_video_id") or 0),
                        "name": f"组 #{gk} → {title_only}",
                        "status": "ok",
                    })
                    candidates.append({
                        "group_key": gk,
                        "current_name": cur_name,
                        "matched": True,
                        "display_name": title_only,
                        "title": title_only,
                        "artist": artist_txt,
                        "genre": res.get("genre") or "",
                        "album": res.get("album") or "",
                        "label": res.get("label") or "",
                        "release_date": res.get("release_date") or "",
                        "cover_url": res.get("cover_url") or "",
                        "shazam_url": res.get("shazam_url") or "",
                        "music_info": music_id.extract_music_info(res),
                        "provider": res.get("provider") or "",
                        "route": res.get("route") or "",
                        "decision": res.get("decision") or "",
                        "votes_detail": res.get("votes_detail") or [],
                        "alt_candidates": res.get("alt_candidates") or [],
                        "trace": res.get("trace") or [],
                        "score": res.get("score"),
                        "rep_video_id": int(res.get("rep_video_id") or 0),
                        "rep_video_name": res.get("rep_video_name") or "",
                        "sample_sec": float(res.get("sample_sec") or 0.0),
                        "applied": bool(res.get("renamed")),
                    })
                else:
                    missed_cnt += 1
                    ctx.log(f"○ 组 #{gk} ({cur_name}) 未识别到曲目")
                    items.append({
                        "id": int(res.get("rep_video_id") or 0),
                        "name": f"组 #{gk} ({cur_name}) 未命中",
                        "status": "skipped",
                    })
            except task_manager.TaskCancelled:
                _flush_detail()
                raise
            except Exception as exc:
                err_cnt += 1
                ctx.log(f"✗ 组 #{gk} ({cur_name}) 识别失败：{exc}")
                items.append({
                    "id": 0,
                    "name": f"组 #{gk} ({cur_name})",
                    "status": "error",
                    "error": str(exc),
                })

            _flush_detail()
            ctx.progress(idx, total, f"已处理 {idx}/{total}（命中 {matched_cnt} · 未命中 {missed_cnt}）", "extracting")
            # 纯 ACRCloud 商业接口只需短间隔 0.5s；多权重融合间隔 1.0s；纯 Shazam 保持 2.5s 礼貌间隔
            if idx < total:
                chunks = 2 if eff_engine == "acrcloud" else (4 if eff_engine == "multi_weight" else 10)
                for _ in range(chunks):
                    ctx.check_cancel()
                    time.sleep(0.25)
    finally:
        store.close()

    ctx.set_phase("finalizing", f"识曲完成：命中 {matched_cnt} / {total}（待确认写回）")
    ctx.set_detail({
        "summary": {
            "total": total,
            "done": matched_cnt,
            "skipped": missed_cnt,
            "error": err_cnt,
            "pending": 0,
        },
        "videos": items,
        "candidates": candidates,
    })


_shrink_live_lock = threading.Lock()
_shrink_live: dict = {
    "task_id": None,
    "running": False,
    "encoder_label": "",
    "preset": "medium",
    "total_files": 0,
    "done_files": 0,
    "ok_count": 0,
    "skip_count": 0,
    "fail_count": 0,
    "total_src_bytes": 0,
    "total_out_bytes": 0,
    "items": {},  # path -> {state, percent, speed, out_bytes, out_path, ratio, seconds, error, replaced, warning}
}


def _shrink_live_update(path: str, **fields) -> None:
    with _shrink_live_lock:
        cur = _shrink_live["items"].get(path) or {}
        cur.update(fields)
        _shrink_live["items"][path] = cur


def _run_shrink_task(ctx: task_manager.TaskContext, payload: dict) -> None:
    raw_items = list(payload.get("items") or [])
    if not raw_items:
        ctx.log("没有待压缩的视频文件。")
        return

    preset_key = str(payload.get("preset") or "medium")
    want_encoder = str(payload.get("encoder") or "auto")
    container = "mkv" if str(payload.get("container") or "mp4").lower() == "mkv" else "mp4"
    out_dir = str(payload.get("out_dir") or "").strip() or None
    preserve_tracks = bool(payload.get("preserve_tracks", True))
    faststart = bool(payload.get("faststart", True))
    embed_cover = bool(payload.get("embed_cover", True))
    cap_to_source = bool(payload.get("cap_to_source", True))
    skip_if_small = bool(payload.get("skip_if_small", False))
    replace_source = bool(payload.get("replace_source", False))

    ctx.set_phase("scanning", "正在探测硬件编码器与视频参数…", total=len(raw_items))
    caps = shrink.detect_encoders(force=False)
    enc = shrink.pick_encoder(caps, want_encoder)
    if enc is None:
        raise RuntimeError(f"未找到可用视频编码器（请求：{want_encoder}）")

    ctx.log(
        f"编码器：{enc['label']} · 画质：{preset_key} · 容器：{container.upper()}"
        + (f" · GPU：{caps['gpu_name']}" if caps.get("gpu_name") else "")
        + (" · 替换原文件（旧文件移入回收站）" if replace_source else "")
    )

    # 初始化实时状态快照
    init_items: dict[str, dict] = {}
    for it in raw_items:
        p = str(it.get("path") or "")
        if p:
            init_items[p] = {
                "path": p,
                "name": Path(p).name,
                "video_id": it.get("video_id"),
                "state": "queued",
                "percent": 0,
                "speed": 0.0,
                "src_bytes": int(it.get("size_bytes") or 0),
                "out_bytes": 0,
                "out_path": "",
                "ratio": 0.0,
                "seconds": 0.0,
                "error": "",
                "replaced": False,
                "warning": "",
            }
    with _shrink_live_lock:
        _shrink_live.update({
            "task_id": ctx.task_id,
            "running": True,
            "encoder_label": enc["label"],
            "preset": preset_key,
            "total_files": len(raw_items),
            "done_files": 0,
            "ok_count": 0,
            "skip_count": 0,
            "fail_count": 0,
            "total_src_bytes": sum(int(x.get("size_bytes") or 0) for x in raw_items),
            "total_out_bytes": 0,
            "items": init_items,
        })

    total = len(raw_items)
    ok_cnt = 0
    skip_cnt = 0
    fail_cnt = 0
    total_src = 0
    total_out = 0
    detail_rows: list[dict] = []

    try:
        ctx.set_phase("extracting", f"开始压缩 0/{total}…", total=total * 100)
        for idx, it in enumerate(raw_items):
            ctx.check_cancel()
            p = str(it.get("path") or "")
            vid = it.get("video_id")
            fname = Path(p).name
            _shrink_live_update(p, state="running", percent=0, speed=0.0, error="")
            ctx.log(f"[{idx + 1}/{total}] 开始处理：{fname}")

            try:
                info = shrink.probe_video(p)
            except Exception as exc:
                fail_cnt += 1
                _shrink_live_update(p, state="failed", error=f"探测失败：{exc}")
                detail_rows.append({"id": vid or 0, "name": fname, "status": f"探测失败: {exc}"})
                ctx.log(f"  ✗ 探测失败：{exc}")
                with _shrink_live_lock:
                    _shrink_live["done_files"] = idx + 1
                    _shrink_live["fail_count"] = fail_cnt
                continue

            total_src += int(info["size_bytes"])
            _shrink_live_update(p, src_bytes=int(info["size_bytes"]))

            def _on_prog(pa: dict, _idx=idx, _p=p, _fn=fname) -> None:
                pct = int(pa.get("percent") or 0)
                spd = float(pa.get("speed") or 0.0)
                ob = int(pa.get("out_bytes") or 0)
                _shrink_live_update(_p, percent=pct, speed=spd, out_bytes=ob)
                spd_txt = f" ({spd:.1f}x)" if spd > 0 else ""
                ctx.progress(
                    _idx * 100 + pct,
                    total * 100,
                    f"[{_idx + 1}/{total}] {_fn} {pct}%{spd_txt}",
                    "extracting",
                )

            res = shrink.shrink_one(
                info,
                encoder_id=enc["id"],
                preset_key=preset_key,
                container=container,
                out_dir=out_dir,
                preserve_tracks=preserve_tracks,
                faststart=faststart,
                embed_cover=embed_cover,
                cap_to_source=cap_to_source,
                skip_if_small=skip_if_small,
                replace_source=replace_source,
                on_progress=_on_prog,
                cancel_event=ctx.cancel_event,
            )

            if res.get("cancelled") or ctx.cancel_event.is_set():
                _shrink_live_update(p, state="canceled", error="已取消")
                raise task_manager.TaskCancelled()

            if res.get("skipped"):
                skip_cnt += 1
                total_out += int(res["out_bytes"])
                _shrink_live_update(
                    p, state="skipped", percent=100, out_bytes=int(res["out_bytes"]),
                    out_path=res["out_path"], ratio=1.0, seconds=0.0, warning=res.get("reason", ""),
                )
                detail_rows.append({"id": vid or 0, "name": fname, "status": "已跳过（源已足够小）"})
                ctx.log(f"  ○ 已跳过：{res.get('reason')}")
            elif res.get("ok"):
                ok_cnt += 1
                ob = int(res["out_bytes"])
                sb = int(res["src_bytes"])
                total_out += ob
                pct_ratio = round(ob * 100.0 / max(1, sb), 1)

                # 若选择了「替换原文件」且该文件在媒体库中，同步更新库内路径/大小/指纹
                if res.get("replaced") and _current_cache_dir():
                    try:
                        new_p = str(res["out_path"])
                        fp_info = pipeline.file_fingerprint(new_p)
                        store = _store()
                        try:
                            target_vid = int(vid) if vid is not None else None
                            if target_vid is None:
                                existing = store.get_by_path(str(res["src_path"]))
                                if existing:
                                    target_vid = int(existing["id"])
                            if target_vid is not None:
                                fsz = fp_info[0] if fp_info else ob
                                fhash = fp_info[1] if fp_info else ""
                                store.conn.execute(
                                    "UPDATE videos SET path = ?, name = ?, file_size = ?, file_hash = ?, updated_at = ? WHERE id = ?",
                                    (new_p, Path(new_p).name, int(fsz), fhash, _now(), target_vid),
                                )
                                store.conn.commit()
                                _invalidate_video_cache([target_vid])
                        finally:
                            store.close()
                    except Exception as db_exc:
                        ctx.log(f"  ⚠ 更新媒体库记录提示：{db_exc}")

                _shrink_live_update(
                    p, state="done", percent=100, out_bytes=ob,
                    out_path=res["out_path"], ratio=res.get("ratio", 0.0),
                    seconds=res.get("seconds", 0.0), replaced=bool(res.get("replaced")),
                    warning=res.get("warning", ""),
                )
                detail_rows.append({
                    "id": vid or 0,
                    "name": fname,
                    "status": f"{sb / 1048576:.1f}MB → {ob / 1048576:.1f}MB ({pct_ratio}%) · {res['seconds']}s",
                })
                rep_tag = " [已替换原文件]" if res.get("replaced") else ""
                ctx.log(
                    f"  ✓ 完成：{sb / 1048576:.1f} MB → {ob / 1048576:.1f} MB ({pct_ratio}%)，"
                    f"耗时 {res['seconds']}s{rep_tag}"
                )
                if res.get("warning"):
                    ctx.log(f"  ⚠ {res['warning']}")
            else:
                fail_cnt += 1
                err_msg = str(res.get("error") or "压缩失败")
                _shrink_live_update(p, state="failed", error=err_msg, seconds=res.get("seconds", 0.0))
                detail_rows.append({"id": vid or 0, "name": fname, "status": f"失败: {err_msg.splitlines()[0]}"})
                ctx.log(f"  ✗ 失败：{err_msg}")

            with _shrink_live_lock:
                _shrink_live["done_files"] = idx + 1
                _shrink_live["ok_count"] = ok_cnt
                _shrink_live["skip_count"] = skip_cnt
                _shrink_live["fail_count"] = fail_cnt
                _shrink_live["total_out_bytes"] = total_out
            ctx.progress((idx + 1) * 100, total * 100, f"已完成 {idx + 1}/{total}", "extracting")

        ctx.set_phase("finalizing", "汇总压缩结果…")
        saved_mb = max(0.0, (total_src - total_out) / 1048576.0)
        ratio_all = (total_out * 100.0 / total_src) if total_src > 0 else 100.0
        ctx.log(
            f"全部完成：成功 {ok_cnt}、跳过 {skip_cnt}、失败 {fail_cnt}；"
            f"总体积 {total_src / 1048576:.1f} MB → {total_out / 1048576:.1f} MB ({ratio_all:.1f}%)，共节省 {saved_mb:.1f} MB。"
        )
        ctx.set_detail({
            "summary": {
                "total": total,
                "done": ok_cnt,
                "skipped": skip_cnt,
                "error": fail_cnt,
                "src_mb": round(total_src / 1048576.0, 1),
                "out_mb": round(total_out / 1048576.0, 1),
                "saved_mb": round(saved_mb, 1),
            },
            "videos": detail_rows,
        })
    finally:
        with _shrink_live_lock:
            _shrink_live["running"] = False


_trim_live_lock = threading.Lock()
_trim_live: dict = {
    "task_id": None,
    "running": False,
    "total_files": 0,
    "done_files": 0,
    "ok_count": 0,
    "fail_count": 0,
    "items": {},
}


def _trim_live_update(path: str, **fields) -> None:
    with _trim_live_lock:
        cur = _trim_live["items"].get(path) or {}
        cur.update(fields)
        _trim_live["items"][path] = cur


def _sync_trimmed_video_db(video_path: str, video_id: int | None, new_duration: float | None, new_size_bytes: int | None) -> int | None:
    """视频裁剪或 .bak 还原后，同步更新媒体库时长/大小/指纹，并清理过期缩略图与动图缓存。"""
    if not _current_cache_dir():
        return None
    try:
        fp_info = pipeline.file_fingerprint(video_path)
    except Exception:
        fp_info = None
    store = _store()
    target_vid: int | None = None
    try:
        row = None
        if video_id is not None:
            row = store.get_meta_by_id(int(video_id))
        if row is None:
            row = store.get_by_path(str(video_path))
        if row is None:
            return None
        target_vid = int(row["id"])
        fsz = int(fp_info[0]) if fp_info else int(new_size_bytes or 0)
        fhash = fp_info[1] if fp_info else str(row.get("file_hash") or "")
        dur_val = float(new_duration) if (new_duration is not None and new_duration > 0) else float(row.get("duration") or 0.0)
        store.conn.execute(
            "UPDATE videos SET duration = ?, file_size = ?, file_hash = ?, updated_at = ? WHERE id = ?",
            (round(dur_val, 3), fsz, fhash, _now(), target_vid),
        )
        store.conn.commit()
        # 删除过期的缩略图与动图预览，下次查看自动按裁剪后新片重新生成
        try:
            th = _thumb_dir() / f"{target_vid}.jpg"
            if th.is_file():
                th.unlink()
        except OSError:
            pass
        try:
            cdir = _current_cache_dir()
            if cdir:
                vdir = pipeline.video_cache_dir(Path(cdir), Path(video_path))
                pv = vdir / "preview.mp4"
                if pv.is_file():
                    pv.unlink()
        except OSError:
            pass
        _invalidate_video_cache([target_vid])
    finally:
        store.close()
    return target_vid


def _run_trim_task(ctx: task_manager.TaskContext, payload: dict) -> None:
    """后台视频裁剪任务（支持批量切片头 N 秒、单视频头尾可视化选点裁剪、关联 Funscript 同步平移）。"""
    raw_items = list(payload.get("items") or [])
    if not raw_items:
        raise RuntimeError("没有待裁剪的视频文件")

    mode = str(payload.get("mode") or "smart").lower()
    if mode not in trim.TRIM_MODES:
        mode = "smart"
    preset_key = str(payload.get("preset") or "balanced").lower()
    if preset_key not in trim.TRIM_PRESETS:
        preset_key = "balanced"
    keep_bak = bool(payload.get("keep_bak", True))
    sync_scripts = bool(payload.get("sync_scripts", True))
    output_mode = "overwrite" if str(payload.get("output_mode") or "clip").lower() == "overwrite" else "clip"
    out_dir = str(payload.get("out_dir") or "").strip() or None
    global_start = max(0.0, float(payload.get("trim_start") or 0.0))
    global_end = max(0.0, float(payload.get("trim_end") or 0.0))

    mode_lbl = {"smart": "智能（关键帧流拷贝/精准重编码）", "reencode": "精准帧级重编码", "copy": "强制无损流拷贝"}.get(mode, mode)
    out_lbl = "导出独立片段（不改动原片）" if output_mode == "clip" else ("覆盖原片" + ("（保留 .bak）" if keep_bak else "（不留 .bak）"))
    ctx.set_phase("scanning", f"准备裁剪 {len(raw_items)} 个视频…", total=len(raw_items) * 100)
    ctx.log(
        f"输出：{out_lbl} · 引擎：{mode_lbl} · 档位：{trim.TRIM_PRESETS[preset_key]['label']} · "
        f"同步 Funscript：{'是' if sync_scripts else '否'}"
    )

    init_items: dict[str, dict] = {}
    for it in raw_items:
        p = str(it.get("path") or "")
        if p:
            init_items[p] = {
                "path": p,
                "name": Path(p).name,
                "video_id": it.get("video_id"),
                "state": "pending",
                "percent": 0,
                "speed": 0.0,
                "method": "",
                "encoder_label": "",
                "src_duration": 0.0,
                "out_duration": 0.0,
                "actual_start": 0.0,
                "out_bytes": 0,
                "has_bak": trim.bak_path_for(p).is_file(),
                "scripts_shifted": 0,
                "seconds": 0.0,
                "error": "",
                "warning": "",
            }
    with _trim_live_lock:
        _trim_live.update({
            "task_id": ctx.task_id,
            "running": True,
            "total_files": len(raw_items),
            "done_files": 0,
            "ok_count": 0,
            "fail_count": 0,
            "items": init_items,
        })

    total = len(raw_items)
    ok_cnt = 0
    fail_cnt = 0
    detail_rows: list[dict] = []

    try:
        ctx.set_phase("extracting", f"开始裁剪 0/{total}…", total=total * 100)
        for idx, it in enumerate(raw_items):
            ctx.check_cancel()
            p = str(it.get("path") or "")
            vid = it.get("video_id")
            fname = Path(p).name
            ts = max(0.0, float(it["trim_start"])) if it.get("trim_start") is not None else global_start
            te = max(0.0, float(it["trim_end"])) if it.get("trim_end") is not None else global_end

            _trim_live_update(p, state="running", percent=0, speed=0.0, error="", warning="")
            ctx.log(f"[{idx + 1}/{total}] 开始裁剪：{fname}（切头 {ts:.2f}s" + (f" / 切尾 {te:.2f}s" if te > 0 else "") + "）")

            def _on_prog(pa: dict, _idx=idx, _p=p, _fn=fname) -> None:
                pct = int(pa.get("percent") or 0)
                spd = float(pa.get("speed") or 0.0)
                _trim_live_update(_p, percent=pct, speed=spd)
                spd_txt = f" ({spd:.1f}x)" if spd > 0 else ""
                ctx.progress(
                    _idx * 100 + pct,
                    total * 100,
                    f"[{_idx + 1}/{total}] {_fn} {pct}%{spd_txt}",
                    "extracting",
                )

            extra_scripts = [str(x).strip() for x in (it.get("extra_scripts") or []) if str(x).strip()]
            res = trim.trim_one(
                p,
                trim_start=ts,
                trim_end=te,
                mode=mode,
                preset_key=preset_key,
                output_mode=output_mode,
                out_dir=out_dir,
                keep_bak=keep_bak,
                sync_scripts=sync_scripts,
                extra_scripts=extra_scripts or None,
                on_progress=_on_prog,
                cancel_event=ctx.cancel_event,
            )

            if res.get("cancelled") or ctx.cancel_event.is_set():
                _trim_live_update(p, state="canceled", error="已取消")
                raise task_manager.TaskCancelled()

            if res.get("ok"):
                ok_cnt += 1
                if output_mode == "overwrite":
                    _sync_trimmed_video_db(p, vid, res.get("out_duration"), res.get("out_bytes"))
                out_p = str(res.get("out_path") or p)
                sc_files = list(res.get("script_files") or [])
                _trim_live_update(
                    p,
                    state="done",
                    percent=100,
                    output_mode=output_mode,
                    out_path=out_p,
                    out_name=Path(out_p).name,
                    method=res.get("method", ""),
                    encoder_label=res.get("encoder_label", ""),
                    src_duration=res.get("src_duration", 0.0),
                    out_duration=res.get("out_duration", 0.0),
                    actual_start=res.get("actual_start", ts),
                    out_bytes=int(res.get("out_bytes") or 0),
                    has_bak=bool(res.get("bak_kept")) if output_mode == "overwrite" else trim.bak_path_for(p).is_file(),
                    scripts_shifted=int(res.get("scripts_shifted") or 0),
                    script_files=sc_files,
                    seconds=float(res.get("seconds") or 0.0),
                    warning=str(res.get("warning") or ""),
                )
                sc_kind = "外部脚本" if extra_scripts else "脚本"
                sc_tag = f" · 同步 {res['scripts_shifted']} 个{sc_kind}" if res.get("scripts_shifted") else ""
                bak_tag = " [独立片段]" if output_mode == "clip" else (" [基于 .bak]" if res.get("used_bak") else "")
                detail_rows.append({
                    "id": vid or 0,
                    "name": Path(out_p).name if output_mode == "clip" else fname,
                    "status": f"{res['src_duration']:.1f}s → {res['out_duration']:.1f}s · {res['encoder_label']}{sc_tag} · {res['seconds']}s",
                })
                ctx.log(
                    f"  ✓ 完成：{res['src_duration']:.2f}s → {res['out_duration']:.2f}s"
                    f"（{res['encoder_label']}，实际切头 {res['actual_start']:.2f}s，耗时 {res['seconds']}s{sc_tag}{bak_tag}）"
                    + (f" → {Path(out_p).name}" if output_mode == "clip" else "")
                    + (f" | 产出脚本：{', '.join(sc_files)}" if sc_files else "")
                )
                if res.get("warning"):
                    ctx.log(f"  ⚠ {res['warning']}")
            else:
                fail_cnt += 1
                err_msg = str(res.get("error") or "裁剪失败")
                _trim_live_update(p, state="failed", error=err_msg, has_bak=trim.bak_path_for(p).is_file())
                detail_rows.append({"id": vid or 0, "name": fname, "status": f"失败: {err_msg.splitlines()[0]}"})
                ctx.log(f"  ✗ 失败：{err_msg}")

            with _trim_live_lock:
                _trim_live["done_files"] = idx + 1
                _trim_live["ok_count"] = ok_cnt
                _trim_live["fail_count"] = fail_cnt
            ctx.progress((idx + 1) * 100, total * 100, f"已完成 {idx + 1}/{total}", "extracting")

        ctx.set_phase("finalizing", "汇总裁剪结果…")
        ctx.log(f"全部完成：成功 {ok_cnt}、失败 {fail_cnt}。")
        ctx.set_detail({
            "summary": {"total": total, "done": ok_cnt, "error": fail_cnt},
            "videos": detail_rows,
        })
    finally:
        with _trim_live_lock:
            _trim_live["running"] = False


def _run_constellation_task(ctx: task_manager.TaskContext, payload: dict) -> None:
    """后台构建星座指纹并检测全库或指定视频的多曲 BGM 分段标注（不修改现有分组）。"""
    ids = [int(x) for x in (payload.get("ids") or [])] or None
    detect_multi = bool(payload.get("detect_multi", True))
    ctx.set_phase("extracting", "准备提取星座指纹…")
    ctx.log("开始星座指纹构建与多曲合集检测（按需加载紧凑 CSR 倒排索引，任务结束自动释放内存）")

    def on_prog(done: int, total: int, stage: str = "", phase: str = "extracting"):
        ctx.check_cancel()
        ctx.progress(done, total, stage, phase)

    res = pipeline.backfill_constellation(
        _cfg(),
        only_ids=ids,
        detect_multi=detect_multi,
        progress=on_prog,
    )
    st_info = res.get("stats") or {}
    ctx.log(
        f"完成：新提取 {res.get('extracted', 0)} 个（失败 {res.get('failed', 0)}），"
        f"检测 {res.get('scanned', 0)} 个视频，发现多曲合集 {res.get('multi_bgm_found', 0)} 个"
        + (f"（索引峰值 {res.get('index_mb', 0)} MB，已释放）" if res.get("index_mb") else "")
    )
    ctx.set_detail({
        "summary": {
            "total": int(st_info.get("eligible", 0)),
            "done": int(res.get("extracted", 0)) + int(res.get("scanned", 0)),
            "error": int(res.get("failed", 0)),
            "pending": int(st_info.get("missing", 0)),
            "multi_bgm": int(st_info.get("multi_bgm", 0)),
        },
        "constellation": res,
    })


_task_mgr = task_manager.TaskManager(
    store_factory=_store,
    runners={
        "music": _run_music_task,
        "dance": _run_dance_task,
        "scriptgen": _run_scriptgen_task,
        "pelvis": _run_pelvis_task,
        "music_id": _run_music_id_task,
        "shrink": _run_shrink_task,
        "trim": _run_trim_task,
        "constellation": _run_constellation_task,
    },
)


@app.post("/api/dance/submit")
def dance_submit():
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in body.get("ids", [])]
    if not ids:
        return jsonify({"ok": False, "error": "请选择视频"}), 400
    store = _store()
    try:
        meta_map = store.get_meta_by_ids(ids)
        bad = [i for i in ids if (i not in meta_map) or meta_map[i]["status"] not in ("ok", "no_pose")]
    finally:
        store.close()
    if bad:
        return jsonify({"ok": False,
                        "error": f"{len(bad)} 个视频尚未完成主流程，不能提交动作分组"}), 400
    _, err = submit_task("dance", {"ids": ids})
    if err:
        return jsonify({"ok": False, "error": err}), 409
    return jsonify({"ok": True})


# ---------- 页面 ----------
@app.get("/vendor/<path:name>")
def vendor_file(name):
    base = (Path(__file__).parent / "vendor").resolve()
    p = (base / name).resolve()
    try:
        p.relative_to(base)
    except Exception:
        return ("", 404)
    if not p.is_file():
        return ("", 404)
    suf = p.suffix.lower()
    if suf in (".js", ".mjs", ".css", ".json", ".svg"):
        mime = "application/javascript" if suf in (".js", ".mjs") else (
            "text/css" if suf == ".css" else ("application/json" if suf == ".json" else "image/svg+xml")
        )
        return _serve_cached_text_file(p, mime, max_age=86400 * 7)
    return send_file(p, max_age=86400 * 7)


@app.get("/")
def index():
    global _INDEX_HTML_GZ
    if "gzip" in (request.headers.get("Accept-Encoding") or "").lower():
        if _INDEX_HTML_GZ is None:
            _INDEX_HTML_GZ = gzip.compress(INDEX_HTML.encode("utf-8"), compresslevel=6)
        resp = Response(_INDEX_HTML_GZ, mimetype="text/html; charset=utf-8")
        resp.headers["Content-Encoding"] = "gzip"
        resp.headers["Content-Length"] = str(len(_INDEX_HTML_GZ))
        resp.headers["Vary"] = "Accept-Encoding"
        resp.headers["Cache-Control"] = "no-cache"
        return resp
    return INDEX_HTML


# ---------- 设置 ----------
@app.get("/api/config")
def get_config():
    s = config.load_settings()
    cache_dir = _current_cache_dir() or s.get("cache_dir", "")
    return jsonify({
        "cache_dir": cache_dir,
        "configured": bool(cache_dir),
        "suggested": _writable_default_cache(),
        "model": s.get("model", "heavy"),
        "models": [{"value": k, "label": v} for k, v in config.MODEL_LABELS.items()],
        "acr": music_id.load_acr_config(),
    })


@app.post("/api/config/set")
def set_config():
    body = request.get_json(force=True, silent=True) or {}
    cache_dir = str(body.get("cache_dir", "")).strip()
    if not cache_dir:
        return jsonify({"ok": False, "error": "缓存目录不能为空"}), 400
    p = Path(cache_dir)
    try:
        p.mkdir(parents=True, exist_ok=True)
        if not p.is_dir():
            return jsonify({"ok": False, "error": "该路径不是目录"}), 400
        probe = p / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except Exception as exc:
        return jsonify({"ok": False, "error": f"目录不可写：{resolved if 'resolved' in dir() else cache_dir}（{exc}）。请换一个有写入权限的目录。"}), 400

    if config.is_protected_source_dir(p):
        return jsonify({"ok": False, "error": "该目录包含程序源码/脚本（或位于项目目录之上），不能设为缓存目录，否则「清除所有数据」会误删源码；请选择独立文件夹。"}), 400

    resolved = str(p.resolve())
    s = config.load_settings()
    s["cache_dir"] = resolved
    m = str(body.get("model", s.get("model", "heavy")))
    if m in config.MODEL_FILES:
        s["model"] = m
    config.save_settings(s)
    _app_state["cache_dir"] = resolved
    _invalidate_video_cache()
    ref_vh = _ui.get("refresh_virtual_hosts")
    if ref_vh:
        try:
            ref_vh(resolved)
        except Exception:
            pass
    # 立刻初始化数据库，让后续操作有表可用
    try:
        Store(pipeline.db_path(_cfg())).close()
    except Exception:
        pass
    return jsonify({"ok": True, "cache_dir": resolved})


# ---------- 原视频库 ----------
@app.get("/api/library")
def library():
    try:
        store = _store()
    except RuntimeError:
        return jsonify({"folders": [], "videos": [], "categories": [], "configured": False})
    try:
        folders = store.list_folders()
        cat_map = store.video_categories()
        music_names = store.group_names("music")
        dance_names = store.group_names("dance")
        use_vh = bool(_ui.get("virtual_hosts_ready"))
        tdir, thumb_names = _existing_thumb_names() if use_vh else (Path(), set())
        videos = []
        for r in store.list_videos_meta():
            vid = int(r["id"])
            item = {
                "id": vid,
                "name": r["name"],
                "duration": round(float(r["duration"] or 0), 1),
                "width": int(r["width"] or 0),
                "height": int(r["height"] or 0),
                "fps": round(float(r.get("fps") or 0), 2),
                "file_size": int(r.get("file_size") or 0),
                "status": r["status"],
                "tempo": round(float(r["tempo"] or 0), 1),
                "music_group": r["music_group"],
                "dance_group": r["dance_group"],
                "confidence": round(float(r["confidence"]), 2) if r["confidence"] is not None else None,
                "cats": cat_map.get(vid, []),
                "music_name": music_names.get(r["music_group"], f"M{r['music_group']}") if r["music_group"] is not None else None,
                "dance_name": dance_names.get(r["dance_group"], f"D{r['dance_group']}") if r["dance_group"] is not None else None,
                "funscript_count": int(r["funscript_count"] or 0),
                "funscript_axes": json.loads(r["funscript_axes"]) if r["funscript_axes"] else [],
                "dance_grouped": int(r["dance_grouped"] or 0),
                "music_state": int(r["music_state"] or 0),
                "dance_state": int(r["dance_state"] or 0),
                "is_multi_bgm": bool(r.get("is_multi_bgm")),
                "bgm_segments": json.loads(r["bgm_segments"]) if r.get("bgm_segments") else [],
                "created_at": r.get("created_at") or r.get("updated_at") or "",
                "updated_at": r.get("updated_at") or "",
            }
            if use_vh:
                dv = _direct_url(r.get("path"))
                if dv:
                    item["direct_video"] = dv
                tname = f"{vid}.jpg"
                if tname in thumb_names:
                    dt = _direct_url(tdir / tname)
                    if dt:
                        item["direct_thumb"] = dt
                cd = r.get("cache_dir") or ""
                if cd:
                    pp = os.path.join(cd, "preview.mp4")
                    if os.path.isfile(pp):
                        dp = _direct_url(pp)
                        if dp:
                            item["direct_preview"] = dp
            videos.append(item)
        return jsonify({
            "folders": folders,
            "videos": videos,
            "categories": store.list_categories(),
            "configured": True,
        })
    finally:
        store.close()


@app.post("/api/library/add")
def library_add():
    body = request.get_json(force=True, silent=True) or {}
    path = str(body.get("path", "")).strip()
    if not path or not Path(path).is_dir():
        return jsonify({"ok": False, "error": "目录不存在"}), 400
    if not _current_cache_dir():
        return jsonify({"ok": False, "error": "请先设置缓存目录"}), 400
    stats = pipeline.register_folder(path, _cfg())
    return jsonify({"ok": True, **stats})


@app.post("/api/library/add_videos")
def library_add_videos():
    body = request.get_json(force=True, silent=True) or {}
    paths = [str(x) for x in body.get("paths", [])]
    if not paths:
        return jsonify({"ok": False, "error": "未选择视频"}), 400
    if not _current_cache_dir():
        return jsonify({"ok": False, "error": "请先设置缓存目录"}), 400
    stats = pipeline.register_videos(paths, _cfg())
    return jsonify({"ok": True, **stats})


@app.post("/api/library/remove")
def library_remove():
    body = request.get_json(force=True, silent=True) or {}
    path = str(body.get("path", ""))
    try:
        store = _store()
    except RuntimeError:
        return jsonify({"ok": False, "error": "请先设置缓存目录"}), 400
    try:
        store.remove_folder(path)
        return jsonify({"ok": True, "folders": store.list_folders()})
    finally:
        store.close()


@app.post("/api/run")
def run():
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in body.get("ids", [])]
    if not ids:
        # 无选择 = 只处理待提取（pending/error）；已完成的不重提
        store = _store()
        try:
            has_pending = store.has_pending_or_error()
        finally:
            store.close()
        if not has_pending:
            return jsonify({"ok": True, "message": "没有待处理的视频"})
    _, err = submit_task("music", {"ids": ids} if ids else {})
    if err:
        return jsonify({"ok": False, "error": err}), 409
    return jsonify({"ok": True})


@app.post("/api/import")
def import_videos():
    body = request.get_json(force=True, silent=True) or {}
    folder = str(body.get("folder", "")).strip()
    paths = [str(x) for x in body.get("paths", [])]
    if not folder and not paths:
        return jsonify({"ok": False, "error": "请选择文件夹或视频"}), 400
    scan = {"folder": folder} if folder else {"paths": paths}
    _, err = submit_task("music", {"scan": scan})
    if err:
        return jsonify({"ok": False, "error": err}), 409
    return jsonify({"ok": True})


# ---------- 视频详情 ----------
@app.get("/api/video_detail/<int:video_id>")
def video_detail(video_id):
    try:
        store = _store()
    except RuntimeError:
        return jsonify({"ok": False, "error": "请先设置缓存目录"}), 400
    try:
        row = store.get_meta_by_id(video_id)
        if row is None:
            return jsonify({"ok": False, "error": "视频不存在"}), 404
        music_names = store.group_names("music")
        dance_names = store.group_names("dance")
        cats = store.list_categories()
        my_cat_ids = set(store.video_categories_for(int(video_id)))
        my_cats = [c["id"] for c in cats if c["id"] in my_cat_ids]
    finally:
        store.close()

    # funscript 详情
    fs_axes = []
    try:
        scan_info = funscript.scan(row["path"])
        for f in scan_info["files"]:
            for ax in f["axes"]:
                fs_axes.append({
                    "axis": ax,
                    "path": f["path"],
                    "count": f["count"],
                    "duration_ms": f["duration_ms"],
                    "speed": f["speed"],
                })
    except Exception:
        pass

    mg = row["music_group"]
    dg = row["dance_group"]
    return jsonify({
        "ok": True,
        "id": int(row["id"]),
        "name": row["name"],
        "path": row["path"],
        "duration": round(float(row["duration"] or 0), 2),
        "width": int(row["width"] or 0),
        "height": int(row["height"] or 0),
        "fps": round(float(row["fps"] or 0), 2),
        "status": row["status"],
        "music_state": int(row["music_state"] or 0),
        "dance_state": int(row["dance_state"] or 0),
        "tempo": round(float(row["tempo"] or 0), 1),
        "confidence": round(float(row["confidence"]), 3) if row["confidence"] is not None else None,
        "present_ratio": round(float(row["present_ratio"] or 0), 3),
        "music_name": music_names.get(mg, f"M{mg}") if mg is not None else None,
        "dance_name": dance_names.get(dg, f"D{dg}") if dg is not None else None,
        "categories": [c["name"] for c in cats if c["id"] in my_cats],
        "funscript_count": len(fs_axes),
        "funscript_axes": fs_axes,
        "is_multi_bgm": bool(row.get("is_multi_bgm")),
        "bgm_segments": json.loads(row["bgm_segments"]) if row.get("bgm_segments") else [],
        "music_group": int(mg) if mg is not None else None,
        "direct_video": _direct_url(row["path"]),
    })


@app.get("/api/constellation/status")
def constellation_status():
    try:
        store = _store()
    except RuntimeError:
        return jsonify({"ok": False, "configured": False})
    try:
        return jsonify({"ok": True, "configured": True, **store.constellation_stats()})
    finally:
        store.close()


@app.post("/api/constellation/scan")
def constellation_scan():
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in (body.get("ids") or []) if str(x).isdigit()]
    detect_multi = bool(body.get("detect_multi", True))
    tid, err = submit_task("constellation", {"ids": ids, "detect_multi": detect_multi})
    if err:
        return jsonify({"ok": False, "error": err}), 409
    return jsonify({"ok": True, "task_id": tid})


@app.post("/api/video/<int:video_id>/detect_bgm_segments")
def video_detect_bgm_segments(video_id):
    if not _current_cache_dir():
        return jsonify({"ok": False, "error": "请先设置缓存目录"}), 400
    res = pipeline.detect_single_video_bgm_segments(_cfg(), int(video_id))
    return jsonify(res), (200 if res.get("ok") else 400)


# ---------- funscript ----------
@app.post("/api/funscripts/scan")
def funscripts_scan():
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in body.get("ids", [])]
    if not ids:
        try:
            store = _store()
        except RuntimeError:
            return jsonify({"ok": False, "error": "请先设置缓存目录"}), 400
        try:
            ids = store.all_video_ids()
        finally:
            store.close()
    stats = pipeline.scan_funscripts(ids, _cfg())
    return jsonify({"ok": True, **stats})


@app.get("/api/funscript/<int:video_id>")
def funscript_detail(video_id):
    pair = _get_video_paths(video_id)
    if pair is None or not pair[0]:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    vpath = Path(pair[0])
    parent_dir = vpath.parent
    try:
        dir_mtime_ns = parent_dir.stat().st_mtime_ns
    except OSError:
        dir_mtime_ns = -1

    vid_int = int(video_id)
    with _FUNSCRIPT_CACHE_LOCK:
        cached = _FUNSCRIPT_CACHE.get(vid_int)
    if cached is not None and cached[0] == dir_mtime_ns:
        # 目录未增删文件：只校验已缓存的几条脚本文件 mtime/size，免去 1800+ 文件目录扫描
        files_sig = cached[1]
        still_valid = True
        for _, fpath_str, mtime_ns, fsize in files_sig:
            try:
                st_f = os.stat(fpath_str)
                if st_f.st_mtime_ns != mtime_ns or st_f.st_size != fsize:
                    still_valid = False
                    break
            except OSError:
                still_valid = False
                break
        if still_valid:
            with _FUNSCRIPT_CACHE_LOCK:
                _FUNSCRIPT_CACHE.pop(vid_int, None)
                _FUNSCRIPT_CACHE[vid_int] = cached
            return jsonify(cached[2])

    try:
        files = funscript.find_for(vpath)
    except Exception:
        files = []
    sig_items = []
    for axis, path in files:
        try:
            st_f = path.stat()
            sig_items.append((axis, str(path), st_f.st_mtime_ns, st_f.st_size))
        except OSError:
            continue
    files_sig = tuple(sig_items)

    axes_by_key: dict[str, dict] = {}
    # 先加载主文件（含单文件内嵌多轴），再用独立轴文件覆盖同轴，避免混合形态下同轴重复
    for axis, path in files:
        if axis == "main":
            tracks = funscript.parse_tracks(path)
            for ax, acts in tracks.items():
                st = funscript._stats(acts)
                axes_by_key[ax] = {
                    "axis": ax,
                    "path": str(path),
                    "count": st["count"],
                    "duration_ms": st["duration_ms"],
                    "speed": st["speed"],
                    "actions": acts,
                }
    for axis, path in files:
        if axis and axis != "main":
            tracks = funscript.parse_tracks(path)
            acts = tracks.get("L0")
            if acts is None and tracks:
                acts = next(iter(tracks.values()))
            if acts:
                st = funscript._stats(acts)
                std_ax = funscript._axis_name(axis).upper()
                axes_by_key[std_ax] = {
                    "axis": std_ax,
                    "path": str(path),
                    "count": st["count"],
                    "duration_ms": st["duration_ms"],
                    "speed": st["speed"],
                    "actions": acts,
                }
    ax_order = {"L0": 0, "L1": 1, "L2": 2, "R0": 3, "R1": 4, "R2": 5}
    axes = [v for _, v in sorted(axes_by_key.items(), key=lambda kv: (ax_order.get(kv[0], 99), kv[0]))]
    payload = {"ok": True, "count": len(axes), "axes": axes}
    with _FUNSCRIPT_CACHE_LOCK:
        _FUNSCRIPT_CACHE.pop(vid_int, None)
        _FUNSCRIPT_CACHE[vid_int] = (dir_mtime_ns, files_sig, payload)
        while len(_FUNSCRIPT_CACHE) > _FUNSCRIPT_CACHE_MAX:
            _FUNSCRIPT_CACHE.pop(next(iter(_FUNSCRIPT_CACHE)))
    return jsonify(payload)


@app.get("/api/funscript/<int:video_id>/files")
def funscript_raw_files(video_id):
    """返回视频关联的原始 funscript 文件内容列表（供脚本编辑器原样加载）。"""
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    files = []
    try:
        for axis, path in funscript.find_for(row["path"]):
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            files.append({
                "axis": axis,
                "filename": path.name,
                "path": str(path),
                "text": text,
            })
    except Exception:
        pass
    p = Path(row["path"])
    return jsonify({
        "ok": True,
        "video_name": row["name"],
        "video_stem": p.stem,
        "video_dir": str(p.parent),
        "direct_video": _direct_url(row["path"]),
        "files": files,
    })


# ---------- 脚本管理 ----------
@app.get("/api/scripts/<int:video_id>")
def scripts_status(video_id):
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    store = _store()
    try:
        linked = store.linked_sources(video_id)
        src_ids = store.source_videos()
        need_ids = set(src_ids) | {int(s["source_video_id"]) for s in linked}
        meta_map = store.get_meta_by_ids(list(need_ids))
        pool = []
        for svid in src_ids:
            srow = meta_map.get(int(svid))
            if not srow:
                continue
            pool.append({
                "id": int(srow["id"]),
                "name": srow["name"],
                "music_group": int(srow["music_group"]) if srow["music_group"] is not None else None,
                "dance_group": int(srow["dance_group"]) if srow["dance_group"] is not None else None,
                "funscript_count": int(srow["funscript_count"] or 0),
                "funscript_axes": json.loads(srow["funscript_axes"]) if srow["funscript_axes"] else [],
                "status": srow["status"],
            })
    finally:
        store.close()
    active = next((s["source_video_id"] for s in linked if s["active"]), None)
    linked_out = []
    for s in linked:
        srow = meta_map.get(int(s["source_video_id"]))
        linked_out.append({
            "source_video_id": s["source_video_id"],
            "active": s["active"],
            "is_own": s["is_own"],
            "name": srow["name"] if srow else f"#{s['source_video_id']}",
        })
    return jsonify({
        "ok": True,
        "active_source": active,
        "own_source": scripts.has_source(row["path"]),
        "linked": linked_out,
        "pool": pool,
        "music_group": int(row["music_group"]) if row["music_group"] is not None else None,
        "dance_group": int(row["dance_group"]) if row["dance_group"] is not None else None,
    })


@app.post("/api/scripts/activate")
def scripts_activate():
    body = request.get_json(force=True, silent=True) or {}
    vid = int(body.get("video_id", 0) or 0)
    src = int(body.get("source_video_id", 0) or 0)
    if not vid or not src:
        return jsonify({"ok": False, "error": "参数缺失"}), 400
    row = _get_row(vid)
    srow = _get_row(src)
    if row is None or srow is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    try:
        scripts.activate(row["path"], srow["path"])
    except Exception as e:
        return jsonify({"ok": False, "error": f"激活失败：{e}"}), 500
    store = _store()
    try:
        store.set_active_script(vid, src)
        info = funscript.scan(Path(row["path"]))
        store.set_funscript(vid, info["count"], info["axes"])
    finally:
        store.close()
    return jsonify({"ok": True})


@app.post("/api/scripts/import_source")
def scripts_import_source():
    body = request.get_json(force=True, silent=True) or {}
    vid = int(body.get("video_id", 0) or 0)
    path = (body.get("path") or "").strip()
    if not vid or not path:
        return jsonify({"ok": False, "error": "参数缺失"}), 400
    row = _get_row(vid)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    try:
        scripts.import_source(row["path"], path)
        scripts.activate(row["path"], row["path"])
    except Exception as e:
        return jsonify({"ok": False, "error": f"导入失败：{e}"}), 500
    store = _store()
    try:
        store.set_active_script(vid, vid)
        info = funscript.scan(Path(row["path"]))
        store.set_funscript(vid, info["count"], info["axes"])
    finally:
        store.close()
    return jsonify({"ok": True})


@app.post("/api/scripts/rescan")
def scripts_rescan():
    store = _store()
    try:
        rows = store.list_videos_meta()
    finally:
        store.close()
    stats = {"scanned": 0, "backed_up": 0}
    for r in rows:
        try:
            info = funscript.scan(Path(r["path"]))
            made = scripts.ensure_source_backup(r["path"])
        except Exception:
            continue
        try:
            store = _store()
            try:
                store.set_funscript(int(r["id"]), info["count"], info["axes"])
                if info["count"] > 0 and not store.linked_sources(int(r["id"])):
                    store.set_active_script(int(r["id"]), int(r["id"]))
            finally:
                store.close()
        except Exception:
            continue
        stats["scanned"] += 1
        if made:
            stats["backed_up"] += 1
    return jsonify({"ok": True, **stats})


@app.post("/api/scripts/validate")
def scripts_validate():
    """校验视频关联脚本是否正确（JSON/越界/时间戳）。"""
    body = request.get_json(force=True, silent=True) or {}
    vid = int(body.get("video_id", 0) or 0)
    if not vid:
        return jsonify({"ok": False, "error": "参数缺失"}), 400
    row = _get_row(vid)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    files = funscript.find_for(row["path"])
    if not files:
        return jsonify({"ok": True, "all_ok": False, "files": [], "message": "没有关联脚本"})
    results = []
    all_ok = True
    for axis, fp in files:
        v = funscript.validate(fp)
        if not v["ok"]:
            all_ok = False
        axes_out = v["axes"]
        if axis and axis != "main":
            axes_out = [funscript._axis_name(axis)]
        results.append({
            "axis": axis, "path": str(fp),
            "ok": v["ok"], "errors": v["errors"], "warnings": v["warnings"],
            "count": v["count"], "axes": axes_out,
        })
    return jsonify({"ok": True, "all_ok": all_ok, "files": results})


@app.post("/api/scripts/export")
def scripts_export():
    """脚本输出：把多轴脚本合并成单个多轴 funscript。"""
    body = request.get_json(force=True, silent=True) or {}
    vid = int(body.get("video_id", 0) or 0)
    out = (body.get("out") or "").strip()
    if not vid:
        return jsonify({"ok": False, "error": "参数缺失"}), 400
    row = _get_row(vid)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    if not out:
        out = str(Path(row["path"]).with_suffix("")) + ".merged.funscript"
    try:
        r = funscript.merge(row["path"], out)
    except Exception as e:
        return jsonify({"ok": False, "error": f"导出失败：{e}"}), 500
    code = 200 if r.get("ok") else 403
    return jsonify(r), code


# ---------- 分组 ----------
@app.get("/api/groups")
def groups():
    gtype = request.args.get("type", "music")
    if gtype not in ("music", "dance"):
        return jsonify({"ok": False, "error": "type 必须是 music 或 dance"}), 400
    try:
        store = _store()
    except RuntimeError:
        return jsonify({"groups": [], "configured": False})
    try:
        groups_list = store.groups_overview(gtype)
        if _ui.get("virtual_hosts_ready") and groups_list:
            tdir, thumb_names = _existing_thumb_names()
            cdir_map = {
                int(r["id"]): (r["path"] or "", r["cache_dir"] or "")
                for r in store.conn.execute("SELECT id, path, cache_dir FROM videos").fetchall()
            }
            for g in groups_list:
                for m in g.get("members") or []:
                    vid = int(m["id"])
                    vp, cd = cdir_map.get(vid, ("", ""))
                    if vp:
                        dv = _direct_url(vp)
                        if dv:
                            m["direct_video"] = dv
                    tname = f"{vid}.jpg"
                    if tname in thumb_names:
                        dt = _direct_url(tdir / tname)
                        if dt:
                            m["direct_thumb"] = dt
                    if cd:
                        pp = os.path.join(cd, "preview.mp4")
                        if os.path.isfile(pp):
                            dp = _direct_url(pp)
                            if dp:
                                m["direct_preview"] = dp
        return jsonify({"groups": groups_list, "configured": True})
    finally:
        store.close()


@app.get("/api/groups/music_similar_order")
def groups_music_similar_order():
    """按音乐和声、BPM 与音频指纹相似度计算音频分组的相近排序链。"""
    try:
        store = _store()
    except RuntimeError:
        return jsonify({"ok": False, "order": [], "sim_prev": {}}), 400
    try:
        res = store.music_similarity_order()
        return jsonify({"ok": True, **res})
    finally:
        store.close()


@app.post("/api/groups/rename")
def groups_rename():
    body = request.get_json(force=True, silent=True) or {}
    gtype = str(body.get("type", "music"))
    key = int(body.get("key", -1))
    name = str(body.get("name", "")).strip()
    raw_mi = body.get("music_info")
    music_info = raw_mi if isinstance(raw_mi, dict) else None
    if gtype not in ("music", "dance") or key < 0 or not name:
        return jsonify({"ok": False, "error": "参数不完整"}), 400
    store = _store()
    try:
        store.rename_group(gtype, key, name, music_info=music_info)
        return jsonify({"ok": True})
    finally:
        store.close()


@app.post("/api/groups/music_info")
def groups_set_music_info():
    """单独更新或清空分组绑定的结构化音乐元数据（歌手/专辑/流派/厂牌/发行日等）。"""
    body = request.get_json(force=True, silent=True) or {}
    gtype = str(body.get("type", "music"))
    try:
        key = int(body.get("key", -1))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "无效的分组 key"}), 400
    if gtype not in ("music", "dance") or key < 0:
        return jsonify({"ok": False, "error": "参数不完整"}), 400
    raw_mi = body.get("music_info")
    mi = raw_mi if isinstance(raw_mi, dict) else None
    store = _store()
    try:
        saved = store.set_group_music_info(gtype, key, mi)
        return jsonify({"ok": True, "music_info": saved})
    finally:
        store.close()


@app.post("/api/groups/merge")
def groups_merge():
    """将 src_key 分组的所有视频合并到 dst_key，并保留已命名歌名。"""
    body = request.get_json(force=True, silent=True) or {}
    gtype = str(body.get("type", "music"))
    if gtype not in ("music", "dance"):
        return jsonify({"ok": False, "error": "type 必须是 music 或 dance"}), 400
    try:
        src_key = int(body.get("src_key"))
        dst_key = int(body.get("dst_key"))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "缺少 src_key 或 dst_key"}), 400
    store = _store()
    try:
        res = store.merge_groups(gtype, src_key, dst_key)
        return jsonify({"ok": True, **res})
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    finally:
        store.close()


@app.post("/api/groups/split")
def groups_split():
    """将分组内选中的视频拆出为 1 个新分组或各自独立成组。"""
    body = request.get_json(force=True, silent=True) or {}
    gtype = str(body.get("type", "music"))
    if gtype not in ("music", "dance"):
        return jsonify({"ok": False, "error": "type 必须是 music 或 dance"}), 400
    raw_ids = body.get("video_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        return jsonify({"ok": False, "error": "请选择要拆出的视频"}), 400
    try:
        vids = [int(x) for x in raw_ids]
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "video_ids 格式无效"}), 400
    new_name = str(body.get("name") or "").strip() or None
    separate = bool(body.get("separate", False))
    store = _store()
    try:
        res = store.split_group_videos(gtype, vids, new_name=new_name, separate=separate)
        return jsonify({"ok": True, **res})
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    finally:
        store.close()


@app.post("/api/groups/merge_same_name")
def groups_merge_same_name():
    """一键合并指定名称的同名分组（name 为空时合并全部已命名同名分组）。"""
    body = request.get_json(force=True, silent=True) or {}
    gtype = str(body.get("type", "music"))
    if gtype not in ("music", "dance"):
        return jsonify({"ok": False, "error": "type 必须是 music 或 dance"}), 400
    raw_name = body.get("name")
    name = str(raw_name).strip() if raw_name is not None and str(raw_name).strip() else None
    store = _store()
    try:
        res = store.merge_same_name_groups(gtype, name=name)
        return jsonify({"ok": True, **res})
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    finally:
        store.close()


@app.post("/api/music/recluster")
def music_recluster():
    """按新版评分算法重算全库音频分组（复用已有音频特征，不重抽音频，自动保留所有已识别歌名）。"""
    tid = _task_mgr.submit(
        "music",
        {"recluster_only": True},
        title="按新版算法重算音频分组（保留已识别歌名）",
    )
    return jsonify({"ok": True, "task_id": tid})


@app.post("/api/music/acr_config")
def music_acr_config():
    """保存 ACRCloud 凭据与默认联网识曲引擎配置。"""
    body = request.get_json(force=True, silent=True) or {}
    s = config.load_settings()
    if "host" in body:
        host = str(body.get("host") or "").strip()
        if host.startswith("http://") or host.startswith("https://"):
            host = host.split("://", 1)[1].split("/", 1)[0].strip()
        s["acr_host"] = host or music_id.DEFAULT_ACR_HOST
    if "access_key" in body:
        s["acr_access_key"] = str(body.get("access_key") or "").strip()
    if "access_secret" in body:
        s["acr_access_secret"] = str(body.get("access_secret") or "").strip()
    if "engine" in body:
        eng = str(body.get("engine") or "").strip()
        if eng in music_id.VALID_ENGINES:
            s["music_id_engine"] = eng
    config.save_settings(s)
    return jsonify({"ok": True, "acr": music_id.load_acr_config()})


@app.post("/api/music/acr_test")
def music_acr_test():
    """即时校验 ACRCloud Host / Access Key / Access Secret 鉴权是否有效。"""
    body = request.get_json(force=True, silent=True) or {}
    cfg = music_id.load_acr_config(body)
    proxy = str(body.get("proxy") or "").strip() or None
    res = music_id.test_acrcloud_connection(
        host=cfg["host"],
        access_key=cfg["access_key"],
        access_secret=cfg["access_secret"],
        proxy=proxy,
    )
    return jsonify(res), (200 if res.get("ok") else 400)


@app.post("/api/music/recognize_group")
def music_recognize_group():
    """单组按需联网识曲：仅从该音乐分组挑 1 个代表视频抽 12s 临时片段识别歌名。"""
    body = request.get_json(force=True, silent=True) or {}
    if "group_key" not in body:
        return jsonify({"ok": False, "error": "缺少 group_key"}), 400
    gkey = int(body.get("group_key"))
    auto_rename = bool(body.get("auto_rename", True))
    force_rename = bool(body.get("force_rename", True))
    proxy = str(body.get("proxy") or "").strip() or None
    engine = str(body.get("engine") or "").strip() or None
    store = _store()
    try:
        res = music_id.recognize_music_group(
            store,
            gkey,
            auto_rename=auto_rename,
            force_rename=force_rename,
            proxy=proxy,
            engine=engine,
        )
        return jsonify({"ok": True, **res})
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 404
    except FileNotFoundError as e:
        return jsonify({"ok": False, "error": str(e)}), 404
    except Exception as e:
        return jsonify({"ok": False, "error": str(e), "trace": list(getattr(e, "music_id_trace", []) or [])}), 500
    finally:
        store.close()


@app.post("/api/music/recognize_batch")
def music_recognize_batch():
    """批量联网识曲：仅针对未命名（或指定）音频分组，每组抽 1 个代表视频提交后台任务。

    默认 auto_rename=False，识别完成后在「音频分组」页待确认列表供用户勾选写回。
    """
    body = request.get_json(force=True, silent=True) or {}
    only_unrenamed = bool(body.get("only_unrenamed", True))
    auto_rename = bool(body.get("auto_rename", False))
    force_rename = bool(body.get("force_rename", not only_unrenamed))
    limit = int(body.get("limit", 20) or 0)
    proxy = str(body.get("proxy") or "").strip()
    engine = str(body.get("engine") or "").strip() or music_id.load_acr_config()["engine"]
    explicit_keys = body.get("group_keys")

    if engine == "acrcloud" and not music_id.load_acr_config()["configured"]:
        return jsonify({"ok": False, "error": "尚未配置 ACRCloud 凭据，请先到「设置」中填写 Host、Access Key 和 Access Secret"}), 400

    store = _store()
    try:
        groups_list = store.groups_overview("music")
    finally:
        store.close()

    if explicit_keys is not None:
        valid = {int(g["key"]) for g in groups_list}
        target_keys = [int(k) for k in explicit_keys if int(k) in valid]
    else:
        target_keys = [
            int(g["key"]) for g in groups_list
            if (not only_unrenamed) or (not g.get("renamed"))
        ]
        if limit > 0:
            target_keys = target_keys[:limit]

    if not target_keys:
        return jsonify({"ok": False, "error": "没有符合条件的未命名音频分组"}), 400

    eng_label = {
        "multi_weight": "多权重融合",
        "acrcloud": "ACRCloud",
        "shazam": "Shazam",
        "shazam_then_acr": "Shazam→ACR",
        "acr_then_shazam": "ACR→Shazam",
    }.get(engine, engine)
    tid = _task_mgr.submit(
        "music_id",
        {
            "group_keys": target_keys,
            "auto_rename": auto_rename,
            "force_rename": force_rename,
            "proxy": proxy,
            "engine": engine,
        },
        title=f"批量联网识曲·{eng_label}（{len(target_keys)} 个音频分组）",
    )
    return jsonify({"ok": True, "task_id": tid, "total": len(target_keys)})


@app.post("/api/music/apply_renames")
def music_apply_renames():
    """批量确认写回音频分组名称及绑定的音乐元数据。"""
    body = request.get_json(force=True, silent=True) or {}
    raw_items = body.get("items") or []
    if not isinstance(raw_items, list) or not raw_items:
        return jsonify({"ok": False, "error": "没有需要写回的分组"}), 400
    store = _store()
    applied = []
    try:
        for it in raw_items:
            if not isinstance(it, dict):
                continue
            try:
                gk = int(it.get("group_key"))
            except (TypeError, ValueError):
                continue
            name = str(it.get("name") or "").strip()
            if not name:
                continue
            raw_mi = it.get("music_info")
            mi = raw_mi if isinstance(raw_mi, dict) else None
            store.rename_group("music", gk, name, music_info=mi)
            applied.append({"group_key": gk, "name": name, "music_info": mi})
        return jsonify({"ok": True, "applied": len(applied), "items": applied})
    finally:
        store.close()


@app.get("/api/music/last_id_candidates")
def music_last_id_candidates():
    """读取最近一次批量联网识曲的候选结果，结合当前组名标记是否已写回。"""
    try:
        store = _store()
    except RuntimeError:
        return jsonify({"ok": True, "task_id": None, "candidates": [], "summary": None})
    try:
        row = store.conn.execute(
            "SELECT id, state, detail FROM tasks WHERE kind = 'music_id' "
            "AND state IN ('done', 'canceled', 'failed') ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None or not row["detail"]:
            return jsonify({"ok": True, "task_id": None, "candidates": [], "summary": None})
        detail = json.loads(row["detail"])
        raw_cands = detail.get("candidates") or []
        cur_groups = {int(g["key"]): g for g in store.groups_overview("music")}
        out = []
        for c in raw_cands:
            gk = int(c.get("group_key", -1))
            if gk not in cur_groups:
                continue
            cg = cur_groups[gk]
            disp = str(c.get("display_name") or "").strip()
            already_same = bool(cg.get("renamed")) and (cg.get("name") == disp)
            out.append({
                **c,
                "current_name": cg.get("name") or c.get("current_name") or "",
                "group_renamed": bool(cg.get("renamed")),
                "applied": bool(c.get("applied")) or already_same,
            })
        return jsonify({
            "ok": True,
            "task_id": int(row["id"]),
            "task_state": row["state"],
            "candidates": out,
            "summary": detail.get("summary"),
        })
    finally:
        store.close()


@app.post("/api/videos/move_group")
def videos_move_group():
    """手动把某个视频移入指定分组（target_group=None 表示新建分组）。"""
    body = request.get_json(force=True, silent=True) or {}
    video_id = int(body.get("video_id", 0))
    gtype = str(body.get("group_type", "music"))
    target = body.get("target_group")
    if not video_id:
        return jsonify({"ok": False, "error": "缺少视频 id"}), 400
    if gtype not in ("music", "dance"):
        return jsonify({"ok": False, "error": "分组类型错误"}), 400
    store = _store()
    try:
        target = int(target) if target is not None else None
        res = store.move_video_group(video_id, gtype, target)
        return jsonify({"ok": True, **res})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    finally:
        store.close()


@app.get("/api/thumb_gif/<int:video_id>")
def thumb_gif(video_id):
    out = _generate_thumb_sync(video_id, "gif")
    if out is None:
        return ("", 404)
    return send_file(out, mimetype="image/gif", max_age=3600)


@app.get("/api/pose/<int:video_id>")
def pose_data(video_id):
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    if not _ensure_cache(row):
        return jsonify({"ok": False, "error": "缓存缺失"}), 404
    npz = Path(row["cache_dir"]) / "pose.npz"
    if not npz.exists():
        return jsonify({"ok": False, "error": "无骨架数据"}), 404
    import numpy as np

    with np.load(npz) as d:
        l2d = d["landmarks2d"]
        vis = d["visibility"] if "visibility" in d else np.zeros(l2d.shape[:2], np.float32)
        fps = float(d["fps"]) if d["fps"] is not None and d["fps"].size else 15.0
    F = int(l2d.shape[0])
    step = max(1, F // 900)
    l2d = l2d[::step]
    vis = vis[::step]
    frames = [[[round(float(x), 3), round(float(y), 3)] for x, y in fr] for fr in l2d]
    vis_out = [[round(float(v), 2) for v in fr] for fr in vis]
    return jsonify({
        "ok": True,
        "fps": (fps / step) if step > 1 else fps,
        "frames": len(frames),
        "landmarks": frames,
        "visibility": vis_out,
        "aspect": (row["width"] / row["height"]) if (row["width"] and row["height"]) else 0.75,
    })


@app.get("/api/pose3d/<int:video_id>")
def pose3d_data(video_id):
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    if not _ensure_cache(row):
        return jsonify({"ok": False, "error": "缓存缺失"}), 404
    npz = Path(row["cache_dir"]) / "pose.npz"
    if not npz.exists():
        return jsonify({"ok": False, "error": "无骨架数据"}), 404
    import numpy as np

    with np.load(npz) as d:
        w = d["world"]
        vis = d["visibility"] if "visibility" in d else np.zeros(w.shape[:2], np.float32)
        fps = float(d["fps"]) if d["fps"] is not None and d["fps"].size else 15.0
    F = int(w.shape[0])
    step = max(1, F // 900)
    w = w[::step]
    vis = vis[::step]
    frames = [[[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for x, y, z in fr] for fr in w]
    vis_out = [[round(float(v), 2) for v in fr] for fr in vis]
    return jsonify({
        "ok": True,
        "fps": (fps / step) if step > 1 else fps,
        "frames": len(frames),
        "world": frames,
        "visibility": vis_out,
    })


@app.get("/api/flow/<int:video_id>")
def flow_data(video_id):
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    src = row["path"]
    if not src or not Path(src).exists():
        return jsonify({"ok": False, "error": "源视频缺失"}), 404
    cdir = Path(row["cache_dir"])
    npz = cdir / "flow.npz"
    if not npz.exists():
        try:
            cfg = _cfg()
            seq = flow.extract_flow(src, cfg.pose.model_file(),
                                    max_seconds=float(row["duration"] or 0) or None)
            seq.save(npz)
        except Exception as e:
            return jsonify({"ok": False, "error": f"光流提取失败：{e}"}), 500
    import numpy as np
    with np.load(npz) as d:
        pos = d["pos"]
        fps = float(d["fps"]) if d["fps"] is not None and d["fps"].size else 15.0
    F = int(pos.shape[0])
    step = max(1, F // 900)
    pos = pos[::step]
    return jsonify({
        "ok": True,
        "fps": (fps / step) if step > 1 else fps,
        "frames": int(pos.shape[0]),
        "pos": [[round(float(x), 2), round(float(y), 2)] for x, y in pos],
    })


@app.get("/api/thumb_mp4/<int:video_id>")
def thumb_mp4(video_id):
    out = _generate_thumb_sync(video_id, "thumb_mp4")
    if out is None:
        return ("", 404)
    return send_file(out, conditional=True, mimetype="video/mp4", max_age=3600)


@app.get("/api/preview/<int:video_id>")
def preview_video(video_id):
    row = _get_row(video_id)
    if row is None:
        return ("", 404)
    if not _ensure_cache(row):
        return ("", 404)
    out = _thumb_path(video_id, "preview")
    if not out.exists():
        if not _atomic_generate(lambda tmp: _generate_thumb(video_id, "preview", row, tmp), out):
            return ("", 404)
    return send_file(out, conditional=True, mimetype="video/mp4")


@app.get("/api/skeleton_gif/<int:video_id>")
def skeleton_gif(video_id):
    row = _get_row(video_id)
    if row is None:
        return ("", 404)
    if not _ensure_cache(row):
        return ("", 404)
    out = _thumb_path(video_id, "skel_gif")
    if not out.exists():
        if not _atomic_generate(lambda tmp: _generate_thumb(video_id, "skel_gif", row, tmp), out):
            return ("", 404)
    return send_file(out, mimetype="image/gif")


@app.get("/api/skeleton/<int:video_id>")
def skeleton_frame(video_id):
    row = _get_row(video_id)
    if row is None:
        return ("", 404)
    if not _ensure_cache(row):
        return ("", 404)
    out = _thumb_path(video_id, "skel")
    if not out.exists():
        if not _atomic_generate(lambda tmp: _generate_thumb(video_id, "skel", row, tmp), out):
            return ("", 404)
    return send_file(out, mimetype="image/png")


# ---------- 预览流式 ----------
def _stream(path: Path, max_age: int | None = None):
    if not path.exists():
        return ("", 404)
    if max_age is not None:
        return send_file(path, conditional=True, max_age=max_age)
    return send_file(path, conditional=True)


@app.get("/api/video/<int:video_id>")
def video_stream(video_id):
    pair = _get_video_paths(video_id)
    return _stream(Path(pair[0])) if pair and pair[0] else ("", 404)


@app.get("/api/clip/<int:video_id>")
def clip_stream(video_id):
    pair = _get_video_paths(video_id)
    if not pair:
        return ("", 404)
    clip_p = Path(pair[1]) / "clip.mp4" if pair[1] else None
    if clip_p and clip_p.exists():
        return _stream(clip_p, max_age=3600)
    row = _get_row(video_id)
    if not row or not _ensure_cache(row, need_pose=False, need_clip=True):
        return ("", 404)
    return _stream(Path(row["cache_dir"]) / "clip.mp4", max_age=3600)


_preview_sem = threading.Semaphore(2)


@app.get("/api/preview_video/<int:video_id>")
def preview_video_stream(video_id):
    pair = _get_video_paths(video_id)
    if not pair or not pair[1]:
        return ("", 404)
    src, cache_dir = pair
    p = Path(cache_dir) / "preview.mp4"
    if not p.exists():
        with _thumb_lock((int(video_id), "preview_mp4")):
            if not p.exists():
                with _preview_sem:
                    if not p.exists():
                        p.parent.mkdir(parents=True, exist_ok=True)
                        ok = _atomic_generate(
                            lambda tmp: ffmpeg.extract_preview_video(src, tmp, duration=_cfg().clip.duration),
                            p,
                        )
                        if not ok:
                            return ("", 404)
    return _stream(p, max_age=3600)


@app.get("/api/audio/<int:video_id>")
def audio_stream(video_id):
    pair = _get_video_paths(video_id)
    if not pair:
        return ("", 404)
    if pair[1]:
        cdir = Path(pair[1])
        m4a = cdir / "audio.m4a"
        if m4a.exists():
            return _stream(m4a, max_age=3600)
        wav = cdir / "audio.wav"
        if wav.exists():
            return _stream(wav, max_age=3600)
    row = _get_row(video_id)
    if not row or not _ensure_cache(row, need_pose=False, need_clip=False):
        return ("", 404)
    cdir = Path(row["cache_dir"])
    m4a = cdir / "audio.m4a"
    if m4a.exists():
        return _stream(m4a, max_age=3600)
    return _stream(cdir / "audio.wav", max_age=3600)


def _extract_audio_peaks_u8(src_media: Path, out: Path, step_ms: int = 20) -> None:
    """用 ffmpeg 解码为 8kHz 单声道 PCM 并按 20ms 计算归一化 RMS 波峰，存为极小 Uint8 缓存文件。"""
    import subprocess
    import numpy as np

    sr = 8000
    chunk = max(1, int(sr * step_ms / 1000))
    proc = subprocess.run(
        [
            ffmpeg.ffmpeg(), "-hide_banner", "-loglevel", "error",
            "-i", str(src_media), "-vn", "-ac", "1", "-ar", str(sr),
            "-f", "s16le", "pipe:1",
        ],
        capture_output=True,
        timeout=120,
        creationflags=ffmpeg._NO_WINDOW,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError("音频波峰提取失败")
    pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    n = pcm.size
    if n == 0:
        raise RuntimeError("空音频")
    pad = (-n) % chunk
    if pad:
        pcm = np.pad(pcm, (0, pad))
    frames = pcm.reshape(-1, chunk)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    mx = float(rms.max()) if rms.size else 0.0
    if mx > 1e-6:
        rms = rms / mx
    u8 = np.clip(np.round(rms * 255.0), 0, 255).astype(np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(u8.tobytes())


@app.get("/api/audio_peaks/<int:video_id>")
def audio_peaks_stream(video_id):
    """返回 20ms 步长的归一化音频波峰（Uint8 原始字节，5 分钟仅 ~15KB），免去前端全量解码。"""
    pair = _get_video_paths(video_id)
    if not pair or not pair[1]:
        return ("", 404)
    src, cache_dir = pair
    cdir = Path(cache_dir)
    out = cdir / "audio_peaks_20ms.u8"
    if not out.exists():
        with _thumb_lock((int(video_id), "audio_peaks")):
            if not out.exists():
                # 优先用原视频全长音频（完整对齐整个视频时长），缺失再退回缓存音频
                media_in = Path(src) if src and Path(src).exists() else (cdir / "audio.m4a")
                if not media_in.exists():
                    media_in = cdir / "audio.wav"
                if not media_in.exists():
                    return ("", 404)
                if not _atomic_generate(lambda tmp: _extract_audio_peaks_u8(media_in, tmp, 20), out):
                    return ("", 404)
    return send_file(out, mimetype="application/octet-stream", max_age=86400)


@app.get("/tool/funscript")
def funscript_tool_page():
    """独立的 Funscript 脚本编辑器（iframe 嵌入主界面）。"""
    p = Path(__file__).resolve().parent / "static" / "funscript_tool.html"
    if not p.exists():
        return ("工具页缺失", 404)
    return _serve_cached_text_file(p, "text/html; charset=utf-8", max_age=0)


# ---------- 缩略图 ----------
@app.get("/api/thumb/<int:video_id>")
def thumb(video_id):
    out = _generate_thumb_sync(video_id, "thumb")
    if out is None:
        return ("", 404)
    return send_file(out, mimetype="image/jpeg", max_age=86400)


# ---------- 视频操作（删除 / 重新提取 / 归类） ----------
@app.post("/api/videos/delete")
def videos_delete():
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in body.get("ids", [])]
    if not ids:
        return jsonify({"ok": False, "error": "未选择视频"}), 400
    import shutil

    store = _store()
    try:
        meta_map = store.get_meta_by_ids(ids)
        rows = [meta_map[i] for i in ids if i in meta_map]
        cache_dirs = [r["cache_dir"] for r in rows]
        paths = [r["path"] for r in rows]
        store.delete_videos(ids)
    finally:
        store.close()
    _invalidate_video_cache(ids)
    # 脚本处理：非源视频的同级脚本移到 待回收/<文件名>/；源备份保留不动
    recycled: list[str] = []
    for video_path in paths:
        try:
            if scripts.has_source(video_path):
                continue  # 有源备份：master 保留
            recycled.extend(str(x) for x in scripts.recycle_sibling_scripts(video_path))
        except Exception:
            pass
    # 同步清理磁盘：只删缓存目录内的子目录，越界路径一律跳过（绝不碰缓存外的源码）
    cache_root = Path(_current_cache_dir()).resolve()
    for cd in cache_dirs:
        if not cd:
            continue
        try:
            Path(cd).resolve().relative_to(cache_root)  # 不在缓存目录内会抛 ValueError
            shutil.rmtree(cd, ignore_errors=True)
        except Exception:
            pass
    base = Path(_current_cache_dir())
    for i in ids:
        for f in (base / "thumbs").glob(f"{i}_*") if (base / "thumbs").exists() else []:
            try:
                f.unlink(missing_ok=True)
            except Exception:
                pass
        try:
            hdir = scripts.history_dir_for(base, i)
            if hdir.is_dir():
                shutil.rmtree(hdir, ignore_errors=True)
        except Exception:
            pass
    return jsonify({"ok": True, "recycled": recycled})


@app.post("/api/videos/reextract")
def videos_reextract():
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in body.get("ids", [])]
    if not ids:
        return jsonify({"ok": False, "error": "未选择视频"}), 400
    store = _store()
    try:
        for vid in ids:
            store.reset_video(vid)
        _invalidate_video_cache(ids)
        return jsonify({"ok": True, "count": len(ids)})
    finally:
        store.close()


def _moov_offset(path: Path) -> int:
    """返回 mp4 moov atom 的偏移；-1 找不到，-2 是 64 位 box 无法判断。"""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            pos = 0
            while pos < size:
                f.seek(pos)
                h = f.read(8)
                if len(h) < 8:
                    break
                sz = int.from_bytes(h[:4], "big")
                typ = h[4:8].decode("latin1", "ignore")
                if typ == "moov":
                    return pos
                if sz < 8:
                    break
                if sz == 1:
                    return -2
                pos += sz
        return -1
    except OSError:
        return -1


@app.post("/api/videos/faststart")
def videos_faststart():
    """把选中视频原地优化为 faststart（moov 移到文件头），播放器秒开。

    无损（只重封装、不重编码，画质不变）；已是 faststart 的自动跳过。
    """
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in body.get("ids", [])]
    if not ids:
        return jsonify({"ok": False, "error": "未选择视频"}), 400
    results = []
    store = _store()
    try:
        for vid in ids:
            row = store.get_by_id(vid)
            if not row:
                results.append({"id": vid, "status": "missing"})
                continue
            src = Path(row["path"])
            try:
                if not src.exists():
                    results.append({"id": vid, "status": "missing"})
                    continue
                size = src.stat().st_size
                off = _moov_offset(src)
                if off >= 0 and off < size * 0.5:
                    results.append({"id": vid, "status": "already"})
                    continue
                if off < 0:
                    results.append({"id": vid, "status": "unknown"})
                    continue
                tmp = src.with_name(src.stem + "_faststart" + src.suffix)
                try:
                    if tmp.exists():
                        tmp.unlink()
                    ffmpeg.faststart(src, tmp)
                    if _moov_offset(tmp) > tmp.stat().st_size * 0.5:
                        raise RuntimeError("faststart 未生效")
                    tmp.replace(src)
                    results.append({"id": vid, "status": "ok"})
                finally:
                    if tmp.exists():
                        try:
                            tmp.unlink()
                        except OSError:
                            pass
            except Exception as exc:
                results.append({"id": vid, "status": "error", "error": str(exc)})
        return jsonify({"ok": True, "results": results})
    finally:
        store.close()


@app.post("/api/videos/assign")
def videos_assign():
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in body.get("ids", [])]
    cat_id = int(body.get("category_id", 0))
    if not ids or not cat_id:
        return jsonify({"ok": False, "error": "参数不完整"}), 400
    store = _store()
    try:
        cat_map = store.video_categories()
        for vid in ids:
            cur = set(cat_map.get(vid, []))
            cur.add(cat_id)
            store.set_video_categories(vid, sorted(cur))
        return jsonify({"ok": True})
    finally:
        store.close()


@app.post("/api/videos/unassign")
def videos_unassign():
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in body.get("ids", [])]
    cat_id = int(body.get("category_id", 0))
    if not ids or not cat_id:
        return jsonify({"ok": False, "error": "参数不完整"}), 400
    store = _store()
    try:
        cat_map = store.video_categories()
        for vid in ids:
            cur = set(cat_map.get(vid, []))
            cur.discard(cat_id)
            store.set_video_categories(vid, sorted(cur))
        return jsonify({"ok": True})
    finally:
        store.close()


# ---------- 分类 ----------
@app.get("/api/categories")
def categories_list():
    try:
        store = _store()
    except RuntimeError:
        return jsonify({"categories": []})
    try:
        return jsonify({"categories": store.list_categories()})
    finally:
        store.close()


@app.post("/api/categories/create")
def categories_create():
    body = request.get_json(force=True, silent=True) or {}
    name = str(body.get("name", "")).strip()
    store = _store()
    try:
        cid = store.create_category(name)
        if cid is None:
            return jsonify({"ok": False, "error": "名称不能为空"}), 400
        return jsonify({"ok": True, "id": cid})
    finally:
        store.close()


@app.post("/api/categories/rename")
def categories_rename():
    body = request.get_json(force=True, silent=True) or {}
    cid = int(body.get("id", 0))
    name = str(body.get("name", "")).strip()
    if not cid or not name:
        return jsonify({"ok": False, "error": "参数不完整"}), 400
    store = _store()
    try:
        store.rename_category(cid, name)
        return jsonify({"ok": True})
    finally:
        store.close()


@app.post("/api/categories/delete")
def categories_delete():
    body = request.get_json(force=True, silent=True) or {}
    cid = int(body.get("id", 0))
    if not cid:
        return jsonify({"ok": False, "error": "参数不完整"}), 400
    store = _store()
    try:
        store.delete_category(cid)
        return jsonify({"ok": True})
    finally:
        store.close()


@app.post("/api/clear")
def clear_all():
    cd = _current_cache_dir()
    if not cd:
        return jsonify({"ok": False, "error": "尚未设置缓存目录"}), 400
    if _is_running():
        return jsonify({"ok": False, "error": "有任务正在运行或排队中，请先取消"}), 409
    cfg = _cfg()
    try:
        pipeline.clear_all(cfg)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    _invalidate_video_cache()
    return jsonify({"ok": True})


# ---------- 视频压缩（集成修复版 VideoShrink） ----------
@app.get("/api/shrink/caps")
def shrink_caps():
    force = request.args.get("force") in ("1", "true", "yes")
    try:
        caps = shrink.detect_encoders(force=force)
        return jsonify({"ok": True, **caps})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.post("/api/shrink/probe")
def shrink_probe():
    """探测外部路径/文件夹或媒体库视频 ID，返回分辨率/码率/预估体积。"""
    body = request.get_json(force=True, silent=True) or {}
    raw_paths = list(body.get("paths") or [])
    video_ids = [int(x) for x in (body.get("video_ids") or []) if str(x).isdigit()]
    preset_key = str(body.get("preset") or "medium")
    cap_to_source = bool(body.get("cap_to_source", True))
    preserve_tracks = bool(body.get("preserve_tracks", True))

    targets: list[tuple[str, int | None]] = []
    seen: set[str] = set()

    if video_ids and _current_cache_dir():
        store = _store()
        try:
            meta = store.get_meta_by_ids(video_ids)
            for vid in video_ids:
                row = meta.get(vid)
                if not row or not row.get("path"):
                    continue
                p = str(Path(row["path"]).resolve())
                key = os.path.normcase(p)
                if key not in seen and os.path.isfile(p):
                    seen.add(key)
                    targets.append((p, vid))
        finally:
            store.close()

    for fp in shrink.collect_video_files(raw_paths, exclude_compressed=True):
        key = os.path.normcase(fp)
        if key not in seen:
            seen.add(key)
            targets.append((fp, None))

    items: list[dict] = []
    errors: list[dict] = []
    for fp, vid in targets:
        try:
            info = shrink.probe_video(fp)
            plan = shrink.compute_target_plan(
                info, preset_key, cap_to_source=cap_to_source, preserve_tracks=preserve_tracks
            )
            info["video_id"] = vid
            info["plan"] = plan
            items.append(info)
        except Exception as exc:
            errors.append({"path": fp, "name": Path(fp).name, "error": str(exc)})
    return jsonify({"ok": True, "items": items, "errors": errors})


@app.post("/api/shrink/submit")
def shrink_submit():
    body = request.get_json(force=True, silent=True) or {}
    items = list(body.get("items") or [])
    if not items:
        return jsonify({"ok": False, "error": "待压缩列表为空，请先添加视频"}), 400
    valid_items = []
    for it in items:
        p = str(it.get("path") or "").strip()
        if p and os.path.isfile(p):
            valid_items.append({
                "path": p,
                "video_id": it.get("video_id"),
                "size_bytes": int(it.get("size_bytes") or os.path.getsize(p)),
            })
    if not valid_items:
        return jsonify({"ok": False, "error": "列表中没有有效的本地视频文件"}), 400

    payload = {
        "items": valid_items,
        "preset": str(body.get("preset") or "medium"),
        "encoder": str(body.get("encoder") or "auto"),
        "container": "mkv" if str(body.get("container") or "mp4").lower() == "mkv" else "mp4",
        "out_dir": str(body.get("out_dir") or "").strip(),
        "preserve_tracks": bool(body.get("preserve_tracks", True)),
        "faststart": bool(body.get("faststart", True)),
        "embed_cover": bool(body.get("embed_cover", True)),
        "cap_to_source": bool(body.get("cap_to_source", True)),
        "skip_if_small": bool(body.get("skip_if_small", False)),
        "replace_source": bool(body.get("replace_source", False)),
    }
    tid = _task_mgr.submit("shrink", payload)
    return jsonify({"ok": True, "task_id": tid, "count": len(valid_items)})


@app.get("/api/shrink/status")
def shrink_status():
    with _shrink_live_lock:
        snap = dict(_shrink_live)
        snap["items"] = {k: dict(v) for k, v in _shrink_live["items"].items()}
    return jsonify({"ok": True, **snap})


@app.get("/api/shrink/library_sizes")
def shrink_library_sizes():
    """实时读取媒体库全部视频的当前磁盘体积并顺带修正数据库中过期的 file_size（约几十毫秒）。"""
    if not _current_cache_dir():
        return jsonify({"ok": True, "sizes": {}, "updated": 0})
    store = _store()
    try:
        rows = store.conn.execute("SELECT id, path, file_size FROM videos").fetchall()
        sizes: dict[str, int] = {}
        updates: list[tuple[int, int]] = []
        for r in rows:
            vid = int(r["id"])
            p = r["path"] or ""
            old_sz = int(r["file_size"] or 0)
            try:
                disk_sz = os.path.getsize(p) if p else 0
            except OSError:
                disk_sz = 0
            sizes[str(vid)] = disk_sz
            if disk_sz > 0 and disk_sz != old_sz:
                updates.append((disk_sz, vid))
        if updates:
            store.conn.executemany("UPDATE videos SET file_size = ? WHERE id = ?", updates)
            store.conn.commit()
        return jsonify({"ok": True, "sizes": sizes, "updated": len(updates)})
    finally:
        store.close()


@app.post("/api/shrink/open_file")
def shrink_open_file():
    """用系统默认播放器预览视频或在资源管理器中定位，便于替换前人工对比画质。"""
    body = request.get_json(force=True, silent=True) or {}
    raw_path = str(body.get("path") or "").strip()
    mode = str(body.get("mode") or "play").strip().lower()
    if not raw_path or not os.path.isfile(raw_path):
        return jsonify({"ok": False, "error": "文件不存在"}), 404
    p = str(Path(raw_path).resolve())
    try:
        if mode == "reveal":
            import subprocess
            subprocess.Popen(["explorer", "/select,", p])
        else:
            os.startfile(p)
        return jsonify({"ok": True})
    except Exception as exc:
        return jsonify({"ok": False, "error": f"打开失败：{exc}"}), 500


@app.post("/api/shrink/replace")
def shrink_replace():
    """两段式安全替换：对已压缩文件执行 5 项自动验片 → 老文件进 Windows 回收站 → 新文件接管原名并同步媒体库。"""
    body = request.get_json(force=True, silent=True) or {}
    raw_items = list(body.get("items") or [])
    if not raw_items:
        return jsonify({"ok": False, "error": "没有待替换的文件"}), 400
    preserve_tracks = bool(body.get("preserve_tracks", True))

    results: list[dict] = []
    replaced_cnt = 0
    failed_cnt = 0
    saved_total = 0

    for it in raw_items:
        src_p = str(it.get("src_path") or "").strip()
        out_p = str(it.get("out_path") or "").strip()
        vid = it.get("video_id")
        try:
            res = shrink.replace_original_with_compressed(
                src_p, out_p, preserve_tracks=preserve_tracks, require_smaller=True
            )
            final_p = str(res["final_path"])
            out_bytes = int(res["out_bytes"])
            saved_bytes = int(res["saved_bytes"])

            # 若该视频在媒体库中，同步更新路径/文件名/大小/指纹，保留分组、分类与脚本关联
            if _current_cache_dir():
                try:
                    fp_info = pipeline.file_fingerprint(final_p)
                    fsz = fp_info[0] if fp_info else out_bytes
                    fhash = fp_info[1] if fp_info else ""
                    store = _store()
                    try:
                        target_vid = int(vid) if vid is not None else None
                        if target_vid is None:
                            row = store.get_by_path(str(res["src_path"]))
                            if row:
                                target_vid = int(row["id"])
                        # 若用户曾不小心把 .compressed 文件或目标扩展名文件（如 .mkv→.mp4 时已有同名 .mp4）扫进媒体库，
                        # 清理冲突的重复记录，避免 UPDATE path 时触发 UNIQUE 约束导致旧 .mkv 幽灵记录残留
                        dup_ids: list[int] = []
                        for check_p in (str(res["compressed_path"]), final_p):
                            dup_row = store.get_by_path(check_p)
                            if dup_row and (target_vid is None or int(dup_row["id"]) != target_vid):
                                dup_ids.append(int(dup_row["id"]))
                        if dup_ids:
                            store.delete_videos(dup_ids)
                            _invalidate_video_cache(dup_ids)
                        if target_vid is not None:
                            store.conn.execute(
                                "UPDATE videos SET path = ?, name = ?, file_size = ?, file_hash = ?, updated_at = ? WHERE id = ?",
                                (final_p, Path(final_p).name, int(fsz), fhash, _now(), target_vid),
                            )
                            store.conn.commit()
                            _invalidate_video_cache([target_vid])
                    finally:
                        store.close()
                except Exception:
                    pass

            _shrink_live_update(
                src_p,
                replaced=True,
                out_path=final_p,
                out_bytes=out_bytes,
                warning="已通过 5 项校验并替换原文件（旧文件在回收站）",
            )
            replaced_cnt += 1
            saved_total += saved_bytes
            results.append({"ok": True, "src_path": src_p, "final_path": final_p, "saved_bytes": saved_bytes})
        except Exception as exc:
            failed_cnt += 1
            err_msg = str(exc)
            _shrink_live_update(src_p, warning=f"替换未执行：{err_msg}")
            results.append({"ok": False, "src_path": src_p, "error": err_msg})

    return jsonify({
        "ok": failed_cnt == 0 or replaced_cnt > 0,
        "replaced_count": replaced_cnt,
        "failed_count": failed_cnt,
        "saved_bytes": saved_total,
        "results": results,
    })


# ---------- 原生视频裁剪（替代升级 E:\VideoDiff\VideoTrim.ps1） ----------
@app.post("/api/trim/probe")
def trim_probe():
    """探测待裁剪视频（支持媒体库 video_ids 与任意磁盘 paths），返回直读预览地址、.bak 备份与脚本信息。"""
    body = request.get_json(force=True, silent=True) or {}
    video_ids = [int(x) for x in (body.get("video_ids") or []) if str(x).isdigit()]
    raw_paths = [str(x).strip() for x in (body.get("paths") or []) if str(x).strip()]

    targets: list[tuple[str, int | None]] = []
    seen: set[str] = set()
    script_paths: list[str] = []
    seen_sc: set[str] = set()
    if video_ids and _current_cache_dir():
        store = _store()
        try:
            for vid in video_ids:
                row = store.get_meta_by_id(vid)
                if row and row.get("path"):
                    p = str(row["path"])
                    norm = os.path.normcase(os.path.abspath(p))
                    if norm not in seen:
                        seen.add(norm)
                        targets.append((p, vid))
        finally:
            store.close()
    for p in raw_paths:
        if os.path.isfile(p):
            norm = os.path.normcase(os.path.abspath(p))
            if Path(p).suffix.lower() == ".funscript":
                if norm not in seen_sc:
                    seen_sc.add(norm)
                    script_paths.append(os.path.abspath(p))
                continue
            if norm not in seen:
                seen.add(norm)
                targets.append((p, None))

    # 若磁盘文件恰好也在媒体库中，关联其 video_id 方便同步 DB 与刷新缩略图
    if _current_cache_dir() and any(vid is None for _, vid in targets):
        store = _store()
        try:
            resolved: list[tuple[str, int | None]] = []
            for p, vid in targets:
                if vid is None:
                    row = store.get_by_path(p)
                    if row:
                        vid = int(row["id"])
                resolved.append((p, vid))
            targets = resolved
        finally:
            store.close()

    # 若有媒体库记录，附带多曲 BGM 分段建议供裁剪时间轴直接标出
    bgm_map: dict[int, tuple[bool, list[dict]]] = {}
    vid_list = [vid for _, vid in targets if vid is not None]
    if vid_list and _current_cache_dir():
        store = _store()
        try:
            for vid, row in store.get_meta_by_ids(vid_list).items():
                segs = json.loads(row["bgm_segments"]) if row.get("bgm_segments") else []
                bgm_map[vid] = (bool(row.get("is_multi_bgm")), segs)
        finally:
            store.close()

    items: list[dict] = []
    errors: list[dict] = []
    for p, vid in targets:
        try:
            info = trim.probe_trim_target(p)
            info["video_id"] = vid
            if vid is not None and vid in bgm_map:
                info["is_multi_bgm"], info["bgm_segments"] = bgm_map[vid]
            else:
                info["is_multi_bgm"], info["bgm_segments"] = False, []
            dv = _direct_url(p)
            if dv:
                info["direct_video"] = dv
            items.append(info)
        except Exception as exc:
            errors.append({"path": p, "error": str(exc)})
    return jsonify({"ok": True, "items": items, "script_paths": script_paths, "errors": errors})


@app.post("/api/trim/submit")
def trim_submit():
    body = request.get_json(force=True, silent=True) or {}
    items = list(body.get("items") or [])
    if not items:
        return jsonify({"ok": False, "error": "请先添加至少一个待裁剪的视频"}), 400

    valid_items: list[dict] = []
    for it in items:
        p = str(it.get("path") or "").strip()
        if p and os.path.isfile(p):
            entry = {
                "path": p,
                "video_id": it.get("video_id"),
            }
            if it.get("trim_start") is not None:
                entry["trim_start"] = max(0.0, float(it["trim_start"]))
            if it.get("trim_end") is not None:
                entry["trim_end"] = max(0.0, float(it["trim_end"]))
            raw_es = [
                str(sp).strip() for sp in (it.get("extra_scripts") or [])
                if str(sp).strip() and os.path.isfile(str(sp).strip())
                and Path(str(sp).strip()).suffix.lower() == ".funscript"
            ]
            if raw_es:
                entry["extra_scripts"] = raw_es
            valid_items.append(entry)
    if not valid_items:
        return jsonify({"ok": False, "error": "列表中的视频文件均不存在"}), 400

    trim_start = max(0.0, float(body.get("trim_start") or 0.0))
    trim_end = max(0.0, float(body.get("trim_end") or 0.0))
    # 校验至少有一个裁剪秒数 > 0
    has_any_cut = (trim_start > 0 or trim_end > 0) or any(
        (x.get("trim_start") or 0) > 0 or (x.get("trim_end") or 0) > 0 for x in valid_items
    )
    if not has_any_cut:
        return jsonify({"ok": False, "error": "请设置大于 0 的片头或片尾裁剪秒数"}), 400

    mode = str(body.get("mode") or "smart").lower()
    preset = str(body.get("preset") or "balanced").lower()
    output_mode = "overwrite" if str(body.get("output_mode") or "clip").lower() == "overwrite" else "clip"
    out_dir = str(body.get("out_dir") or "").strip()
    payload = {
        "items": valid_items,
        "trim_start": trim_start,
        "trim_end": trim_end,
        "mode": mode,
        "preset": preset,
        "output_mode": output_mode,
        "out_dir": out_dir,
        "keep_bak": bool(body.get("keep_bak", True)),
        "sync_scripts": bool(body.get("sync_scripts", True)),
    }
    mode_tag = "导出片段" if output_mode == "clip" else "覆盖裁剪"
    title = f"视频裁剪·{mode_tag}（{len(valid_items)} 个）"
    tid = _task_mgr.submit("trim", payload, title=title)
    return jsonify({"ok": True, "task_id": tid, "total": len(valid_items)})


@app.get("/api/trim/status")
def trim_status():
    with _trim_live_lock:
        snap = dict(_trim_live)
        snap["items"] = {k: dict(v) for k, v in _trim_live["items"].items()}
    return jsonify({"ok": True, **snap})


@app.post("/api/trim/restore")
def trim_restore():
    """用 <原名>.bak<后缀> 一键还原原片，并可选同步还原关联 Funscript 与媒体库记录。"""
    body = request.get_json(force=True, silent=True) or {}
    items = list(body.get("items") or [])
    if not items:
        return jsonify({"ok": False, "error": "没有指定需要还原的视频"}), 400
    restore_scripts = bool(body.get("restore_scripts", True))
    with _trim_live_lock:
        if _trim_live.get("running"):
            return jsonify({"ok": False, "error": "裁剪任务正在运行，请等待完成或取消后再还原"}), 409

    ok_cnt = 0
    fail_cnt = 0
    results: list[dict] = []
    for it in items:
        p = str(it.get("path") or "").strip()
        vid = it.get("video_id")
        if not p:
            continue
        r = trim.restore_from_bak(p, restore_scripts=restore_scripts)
        if r.get("ok"):
            ok_cnt += 1
            _sync_trimmed_video_db(p, vid, r.get("duration"), r.get("size_bytes"))
            _trim_live_update(
                p,
                state="restored",
                percent=0,
                has_bak=False,
                out_duration=r.get("duration") or 0.0,
                out_bytes=int(r.get("size_bytes") or 0),
                error="",
                warning=f"已用 .bak 还原原片" + (f"（并恢复 {r['scripts_restored']} 个脚本）" if r.get("scripts_restored") else ""),
            )
            results.append(r)
        else:
            fail_cnt += 1
            results.append({"ok": False, "path": p, "error": r.get("error", "还原失败")})

    return jsonify({
        "ok": ok_cnt > 0 or fail_cnt == 0,
        "restored_count": ok_cnt,
        "failed_count": fail_cnt,
        "results": results,
    })


@app.get("/api/trim/stream")
def trim_stream():
    """裁剪页预览兜底流（浏览器模式或非库内磁盘文件回退；桌面模式优先走 WebView2 虚拟域名零拷贝直读）。"""
    p = str(request.args.get("path") or "").strip()
    if not p or not os.path.isfile(p):
        return ("文件不存在", 404)
    if Path(p).suffix.lower() not in shrink.VIDEO_EXTS:
        return ("不支持的视频格式", 403)
    return send_file(p, conditional=True)


@app.get("/api/trim/filmstrip")
def trim_filmstrip():
    """生成视频时间轴水平缩略图拼图（16 帧并发关键帧快抽，~0.5s，带服务端缓存）。"""
    p = str(request.args.get("path") or "").strip()
    if not p or not os.path.isfile(p):
        return ("文件不存在", 404)
    if Path(p).suffix.lower() not in shrink.VIDEO_EXTS:
        return ("不支持的视频格式", 403)
    count = max(8, min(28, int(request.args.get("count") or 16)))
    try:
        data = trim.generate_filmstrip(p, count=count)
    except Exception as exc:
        return (f"生成缩略图条失败：{exc}", 500)
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "private, max-age=300"})


@app.get("/api/trim/keyframes")
def trim_keyframes():
    """快速读取视频关键帧时间点（用于时间轴无损切点刻度与吸附）。"""
    p = str(request.args.get("path") or "").strip()
    if not p or not os.path.isfile(p):
        return jsonify({"ok": False, "keyframes": []}), 404
    kfs = trim.list_keyframes(p)
    return jsonify({"ok": True, "keyframes": kfs})


@app.post("/api/trim/script_curves")
def trim_script_curves():
    """返回视频同级或外挂 Funscript 的多轴动作曲线，供裁剪时间轴 1:1 同步展示。"""
    body = request.get_json(force=True, silent=True) or {}
    vp = str(body.get("path") or "").strip() or None
    extra = [str(x).strip() for x in (body.get("extra_scripts") or []) if str(x).strip()]
    curves = trim.load_script_curves(video_path=vp, extra_scripts=extra or None)
    return jsonify({"ok": True, "curves": curves, "is_external": bool(extra)})


# ---------- 通用 ----------
@app.post("/api/pick_folder")
def pick_folder():
    win = _ui.get("window")
    if not win:
        return jsonify({"ok": False, "error": "浏览器模式不支持系统文件夹选择，请手动填写路径"}), 400
    try:
        import webview

        kind = getattr(webview, "FileDialog", None)
        dialog = kind.FOLDER if kind is not None else webview.FOLDER_DIALOG
        result = win.create_file_dialog(dialog)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"打开选择框失败：{exc}"}), 500
    if not result:
        return jsonify({"ok": False, "error": "已取消"}), 400
    path = result[0] if isinstance(result, (list, tuple)) else result
    return jsonify({"ok": True, "path": str(path)})


@app.post("/api/pick_files")
def pick_files():
    win = _ui.get("window")
    if not win:
        return jsonify({"ok": False, "error": "浏览器模式不支持系统文件选择"}), 400
    body = request.get_json(force=True, silent=True) or {}
    pick_kind = str(body.get("kind") or "").strip().lower()
    kwargs: dict = {"allow_multiple": True}
    if pick_kind == "funscript":
        kwargs["file_types"] = ("Funscript (*.funscript)", "All files (*.*)")
    elif pick_kind == "video":
        kwargs["file_types"] = (
            "视频文件 (*.mp4;*.mkv;*.mov;*.avi;*.wmv;*.m4v;*.webm;*.ts;*.flv)",
            "All files (*.*)",
        )
    elif pick_kind == "video_and_script":
        kwargs["file_types"] = (
            "视频与脚本 (*.mp4;*.mkv;*.mov;*.avi;*.wmv;*.m4v;*.webm;*.ts;*.flv;*.funscript)",
            "视频文件 (*.mp4;*.mkv;*.mov;*.avi;*.wmv;*.m4v;*.webm;*.ts;*.flv)",
            "Funscript (*.funscript)",
            "All files (*.*)",
        )
    try:
        import webview

        kind = getattr(webview, "FileDialog", None)
        dialog = kind.OPEN if kind is not None else webview.OPEN_DIALOG
        result = win.create_file_dialog(dialog, **kwargs)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"打开选择框失败：{exc}"}), 500
    if not result:
        return jsonify({"ok": False, "error": "已取消"}), 400
    paths = list(result) if isinstance(result, (list, tuple)) else [result]
    return jsonify({"ok": True, "paths": [str(x) for x in paths]})


# ---------- 外部播放（纯磁盘轻量播放列表：不入库、不提取、支持移入当前目录回收站/直接删除） ----------
_EXT_RECYCLE_NAMES = {"回收站", "_recycle", "$recycle.bin", "recycle"}


def _parse_funscript_payload_for_path(vpath: str | Path) -> dict:
    """读取任意磁盘视频同级关联的 Funscript 并输出标准多轴结构（不依赖数据库）。"""
    try:
        files = funscript.find_for(vpath)
    except Exception:
        files = []
    axes_by_key: dict[str, dict] = {}
    for axis, path in files:
        if axis == "main":
            tracks = funscript.parse_tracks(path)
            for ax, acts in tracks.items():
                st = funscript._stats(acts)
                axes_by_key[ax] = {
                    "axis": ax,
                    "path": str(path),
                    "count": st["count"],
                    "duration_ms": st["duration_ms"],
                    "speed": st["speed"],
                    "actions": acts,
                }
    for axis, path in files:
        if axis and axis != "main":
            tracks = funscript.parse_tracks(path)
            acts = tracks.get("L0")
            if acts is None and tracks:
                acts = next(iter(tracks.values()))
            if acts:
                st = funscript._stats(acts)
                std_ax = funscript._axis_name(axis).upper()
                axes_by_key[std_ax] = {
                    "axis": std_ax,
                    "path": str(path),
                    "count": st["count"],
                    "duration_ms": st["duration_ms"],
                    "speed": st["speed"],
                    "actions": acts,
                }
    ax_order = {"L0": 0, "L1": 1, "L2": 2, "R0": 3, "R1": 4, "R2": 5}
    axes = [v for _, v in sorted(axes_by_key.items(), key=lambda kv: (ax_order.get(kv[0], 99), kv[0]))]
    return {"ok": True, "count": len(axes), "axes": axes}


def _ext_player_item_meta(fp: Path) -> dict | None:
    try:
        st_f = fp.stat()
    except OSError:
        return None
    try:
        fs_files = funscript.find_for(fp)
    except Exception:
        fs_files = []
    axes_set: list[str] = []
    script_paths: list[str] = []
    for axis, sp in fs_files:
        script_paths.append(str(sp))
        ax_name = "L0" if axis == "main" else funscript._axis_name(axis).upper()
        if ax_name not in axes_set:
            axes_set.append(ax_name)
    return {
        "path": str(fp),
        "name": fp.name,
        "dir": str(fp.parent),
        "dir_name": fp.parent.name or str(fp.parent),
        "size": int(st_f.st_size),
        "mtime": float(st_f.st_mtime),
        "direct_video": _direct_url(fp),
        "funscript_count": len(script_paths),
        "funscript_axes": axes_set,
        "script_files": script_paths,
    }


@app.post("/api/ext_player/scan")
def ext_player_scan():
    """扫描用户选择的文件夹或视频文件，返回轻量播放列表条目（绝不入库、绝不做任何额外提取）。"""
    body = request.get_json(force=True, silent=True) or {}
    raw_paths = body.get("paths") or []
    if isinstance(raw_paths, str):
        raw_paths = [raw_paths]
    recursive = bool(body.get("recursive", True))
    seen: set[str] = set()
    items: list[dict] = []

    def _add_file(fp: Path) -> None:
        if fp.suffix.lower() not in shrink.VIDEO_EXTS:
            return
        key = os.path.normcase(os.path.normpath(str(fp)))
        if key in seen:
            return
        seen.add(key)
        meta = _ext_player_item_meta(fp)
        if meta:
            items.append(meta)

    for raw in raw_paths:
        s = str(raw or "").strip()
        if not s:
            continue
        p = Path(s)
        if p.is_file():
            _add_file(p)
        elif p.is_dir():
            if recursive:
                for root, dirs, files in os.walk(p):
                    dirs[:] = sorted(
                        d for d in dirs if d.strip().lower() not in _EXT_RECYCLE_NAMES
                    )
                    for fn in sorted(files):
                        _add_file(Path(root) / fn)
            else:
                try:
                    entries = sorted(p.iterdir(), key=lambda x: x.name.lower())
                except OSError:
                    entries = []
                for entry in entries:
                    if entry.is_file():
                        _add_file(entry)

    return jsonify({"ok": True, "count": len(items), "items": items})


@app.get("/api/ext_player/stream")
def ext_player_stream():
    """外部播放视频流兜底接口（支持 HTTP Range 拖拽；桌面模式优先走 WebView2 虚拟域名直读）。"""
    p = str(request.args.get("path") or "").strip()
    if not p or not os.path.isfile(p):
        return ("文件不存在", 404)
    if Path(p).suffix.lower() not in shrink.VIDEO_EXTS:
        return ("不支持的视频格式", 403)
    return send_file(p, conditional=True)


@app.post("/api/ext_player/funscript")
def ext_player_funscript():
    """读取外部视频同级关联的 Funscript 轴数据（仅用于外部播放，不写数据库）。"""
    body = request.get_json(force=True, silent=True) or {}
    p = str(body.get("path") or "").strip()
    if not p or not os.path.isfile(p):
        return jsonify({"ok": False, "error": "视频文件不存在", "axes": []}), 404
    return jsonify(_parse_funscript_payload_for_path(p))


@app.post("/api/ext_player/reveal")
def ext_player_reveal():
    """在系统文件管理器中定位外部视频文件。"""
    body = request.get_json(force=True, silent=True) or {}
    p = str(body.get("path") or "").strip()
    if not p or not os.path.exists(p):
        return jsonify({"ok": False, "error": "文件不存在"}), 404
    try:
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(p)])
        else:
            subprocess.Popen(["xdg-open", str(Path(p).parent)])
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    return jsonify({"ok": True})


def _unique_dest_path(dst_dir: Path, name: str) -> Path:
    cand = dst_dir / name
    if not cand.exists():
        return cand
    p = Path(name)
    stem, suffix = p.stem, p.suffix
    idx = 1
    while True:
        cand = dst_dir / f"{stem} ({idx}){suffix}"
        if not cand.exists():
            return cand
        idx += 1


def _retry_file_op(fn, retries: int = 10, delay_s: float = 0.12):
    last_exc = None
    for attempt in range(retries):
        try:
            return fn()
        except PermissionError as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(delay_s)
    if last_exc is not None:
        raise last_exc


@app.post("/api/ext_player/delete")
def ext_player_delete():
    """外部播放删除原文件：支持移入当前目录的「回收站」文件夹，或直接永久删除（同步处理伴生脚本）。"""
    body = request.get_json(force=True, silent=True) or {}
    p = str(body.get("path") or "").strip()
    mode = str(body.get("mode") or "recycle").strip().lower()
    include_scripts = bool(body.get("include_scripts", True))
    if mode not in ("recycle", "delete"):
        return jsonify({"ok": False, "error": f"不支持的删除模式：{mode}"}), 400
    if not p:
        return jsonify({"ok": False, "error": "缺少文件路径"}), 400
    vp = Path(p)
    if not vp.is_file():
        return jsonify({"ok": False, "error": "原视频文件不存在"}), 404
    if vp.suffix.lower() not in shrink.VIDEO_EXTS:
        return jsonify({"ok": False, "error": "仅允许操作视频文件"}), 403

    targets: list[Path] = [vp]
    if include_scripts:
        try:
            seen_t = {os.path.normcase(os.path.normpath(str(vp)))}
            for _, sp in funscript.find_for(vp):
                if sp.is_file():
                    sk = os.path.normcase(os.path.normpath(str(sp)))
                    if sk not in seen_t:
                        seen_t.add(sk)
                        targets.append(sp)
        except Exception:
            pass

    if mode == "recycle":
        recycle_dir = vp.parent / "回收站"
        try:
            recycle_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            return jsonify({"ok": False, "error": f"创建回收文件夹失败：{exc}"}), 500
        moved: list[dict] = []
        try:
            for src_f in targets:
                if not src_f.is_file():
                    continue
                dst_f = _unique_dest_path(recycle_dir, src_f.name)
                _retry_file_op(lambda s=src_f, d=dst_f: shutil.move(str(s), str(d)))
                moved.append({"from": str(src_f), "to": str(dst_f)})
        except Exception as exc:
            return jsonify({"ok": False, "error": f"移入回收文件夹失败（文件可能仍被占用）：{exc}", "moved": moved}), 500
        return jsonify({"ok": True, "mode": "recycle", "recycle_dir": str(recycle_dir), "moved": moved, "count": len(moved)})

    deleted: list[str] = []
    try:
        for src_f in targets:
            if not src_f.is_file():
                continue
            _retry_file_op(lambda s=src_f: os.remove(str(s)))
            deleted.append(str(src_f))
    except Exception as exc:
        return jsonify({"ok": False, "error": f"直接删除失败（文件可能仍被占用）：{exc}", "deleted": deleted}), 500
    return jsonify({"ok": True, "mode": "delete", "deleted": deleted, "count": len(deleted)})


@app.post("/api/funscript/save")
def funscript_save():
    """用系统「另存为」对话框保存 funscript 文本（前端导出用，可自定义文件名与位置）。"""
    body = request.get_json(force=True, silent=True) or {}
    text = body.get("text")
    filename = str(body.get("filename") or "output").strip() or "output"
    if not filename.lower().endswith(".funscript"):
        filename += ".funscript"
    directory = str(body.get("directory") or "").strip()
    if text is None:
        return jsonify({"ok": False, "error": "没有数据"}), 400
    win = _ui.get("window")
    if not win:
        return jsonify({"ok": False, "error": "浏览器模式不支持系统保存框"}), 400
    try:
        import webview

        kind = getattr(webview, "FileDialog", None)
        dialog = kind.SAVE if kind is not None else getattr(webview, "SAVE_DIALOG", None)
        kwargs = {"save_filename": filename, "file_types": ("Funscript (*.funscript)", "All files (*.*)")}
        if directory and Path(directory).is_dir():
            kwargs["directory"] = directory
        result = win.create_file_dialog(dialog, **kwargs)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"打开保存框失败：{exc}"}), 500
    if not result:
        return jsonify({"ok": False, "error": "已取消"}), 400
    path = result[0] if isinstance(result, (list, tuple)) else result
    try:
        p = Path(str(path))
        if not p.name.lower().endswith(".funscript"):
            p = p.with_name(p.name + ".funscript")
        p.write_text(str(text), encoding="utf-8")
    except Exception as exc:
        return jsonify({"ok": False, "error": f"写入失败：{exc}"}), 500
    return jsonify({"ok": True, "path": str(p)})


@app.post("/api/funscript/save_folder")
def funscript_save_folder():
    """多文件导出：选一个目录，把多个 funscript 写进去（保持原文件名、不加时间后缀）。"""
    body = request.get_json(force=True, silent=True) or {}
    files = body.get("files") or []
    directory = str(body.get("directory") or "").strip()
    if not files:
        return jsonify({"ok": False, "error": "没有数据"}), 400
    win = _ui.get("window")
    if not win:
        return jsonify({"ok": False, "error": "浏览器模式不支持系统保存框"}), 400
    try:
        import webview

        kind = getattr(webview, "FileDialog", None)
        dialog = kind.FOLDER if kind is not None else webview.FOLDER_DIALOG
        kwargs = {}
        if directory and Path(directory).is_dir():
            kwargs["directory"] = directory
        result = win.create_file_dialog(dialog, **kwargs)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"打开选择框失败：{exc}"}), 500
    if not result:
        return jsonify({"ok": False, "error": "已取消"}), 400
    folder = Path(str(result[0] if isinstance(result, (list, tuple)) else result))
    saved = []
    try:
        for f in files:
            name = str(f.get("filename") or "output").strip() or "output"
            if not name.lower().endswith(".funscript"):
                name += ".funscript"
            (folder / name).write_text(str(f.get("text") or ""), encoding="utf-8")
            saved.append(name)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"写入失败：{exc}"}), 500
    return jsonify({"ok": True, "folder": str(folder), "files": saved})


def _sync_video_funscript_db(video_id: int, video_path: str | Path) -> dict:
    """写回/回滚后重扫磁盘脚本并同步回数据库。"""
    _invalidate_funscript_cache(video_id)
    info = funscript.scan(Path(video_path))
    store = _store()
    try:
        store.set_funscript(int(video_id), info["count"], info["axes"])
        if info["count"] > 0 and not store.linked_sources(int(video_id)):
            store.set_active_script(int(video_id), int(video_id))
    finally:
        store.close()
    return info


@app.post("/api/funscript/<int:video_id>/writeback")
def funscript_writeback(video_id):
    """把脚本编辑器修改后的脚本直接写回视频同级目录，自动备份旧脚本并记录历史。"""
    cd = _current_cache_dir()
    if not cd:
        return jsonify({"ok": False, "error": "尚未设置缓存目录"}), 400
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    body = request.get_json(force=True, silent=True) or {}
    files = body.get("files") or []
    note = str(body.get("note") or "").strip()
    if not files:
        return jsonify({"ok": False, "error": "没有可写回的脚本数据"}), 400
    try:
        res = scripts.writeback(cd, video_id, row["path"], files, note=note)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except PermissionError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 403
    except FileNotFoundError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"ok": False, "error": f"写回失败：{exc}"}), 500
    info = _sync_video_funscript_db(video_id, row["path"])
    return jsonify({
        "ok": True,
        **res,
        "funscript_count": info["count"],
        "funscript_axes": info["axes"],
    })


@app.get("/api/funscript/<int:video_id>/history")
def funscript_history(video_id):
    """查询某视频的脚本写回历史与原始备份。"""
    cd = _current_cache_dir()
    if not cd:
        return jsonify({"ok": False, "error": "尚未设置缓存目录"}), 400
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    hist = scripts.list_history(cd, video_id, row["path"])
    return jsonify({
        "ok": True,
        "video_id": int(video_id),
        "video_name": row["name"],
        **hist,
    })


# ---------- AI 视频多轴脚本生成（CUDA + 毫秒级重烘焙） ----------
@app.get("/api/scriptgen/status")
def scriptgen_status():
    """查询 CUDA/ONNX 硬件就绪状态与单视频信号缓存状态。"""
    hw = scriptgen.hardware_status()
    vid = request.args.get("video_id", type=int)
    cache_info = {"has_cache": False, "has_3d": False}
    if vid is not None:
        row = _get_row(vid)
        if row is not None and scriptgen.has_valid_cache(row["cache_dir"], row["path"]):
            cache_info["has_cache"] = True
            try:
                import numpy as np
                sigs = scriptgen.baker.load_cached_signals(scriptgen.signals_cache_path(row["cache_dir"]))
                cache_info["has_3d"] = float(np.max(sigs.get("pose3d_conf", np.zeros(1)))) > 0.05
                cache_info["tempo_bpm"] = float(np.atleast_1d(sigs.get("tempo_bpm", 0))[0])
                cache_info["num_shots"] = int(len(sigs.get("shot_bounds", [])))
            except Exception:
                pass
    return jsonify({"ok": True, "hardware": hw, **cache_info})


@app.post("/api/scriptgen/analyze/<int:video_id>")
def scriptgen_analyze(video_id):
    """分析单视频并生成多轴脚本：命中信号缓存时秒回，否则投递后台任务队列。"""
    cd = _current_cache_dir()
    if not cd:
        return jsonify({"ok": False, "error": "尚未设置缓存目录"}), 400
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    body = request.get_json(force=True, silent=True) or {}
    params = _parse_bake_params(body)
    quality = str(body.get("quality") or "fast").strip().lower()
    use_3d = quality in ("accurate", "3d", "high")
    force_recompute = bool(body.get("force_recompute", False))

    if not force_recompute and scriptgen.has_valid_cache(row["cache_dir"], row["path"]):
        try:
            import numpy as np
            sigs = scriptgen.baker.load_cached_signals(scriptgen.signals_cache_path(row["cache_dir"]))
            has_3d = float(np.max(sigs.get("pose3d_conf", np.zeros(1)))) > 0.05
            if (not use_3d) or has_3d:
                t0 = time.perf_counter()
                tracks = scriptgen.bake_signals(sigs, params=params)
                bake_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                files = scriptgen.tracks_to_funscript_files(Path(row["path"]).stem, tracks)
                return jsonify({
                    "ok": True,
                    "cached": True,
                    "video_id": int(video_id),
                    "files": files,
                    "tracks": tracks,
                    "bake_ms": bake_ms,
                    "shot_cuts_ms": [int(x) for x in np.asarray(sigs.get("shot_cuts_ms", [])).tolist()],
                    "num_shots": int(len(sigs.get("shot_bounds", []))),
                    "tempo_bpm": float(np.atleast_1d(sigs.get("tempo_bpm", 0))[0]),
                })
        except Exception:
            pass

    payload = {
        "video_id": int(video_id),
        "ids": [int(video_id)],
        "quality": quality,
        "force_recompute": force_recompute,
        "writeback": bool(body.get("writeback", False)),
        "params": body,
    }
    tid, err = submit_task("scriptgen", payload, title=f"生成脚本 · {row['name']}")
    if err:
        return jsonify({"ok": False, "error": err}), 409
    return jsonify({"ok": True, "cached": False, "task_id": tid})


@app.post("/api/scriptgen/bake/<int:video_id>")
def scriptgen_bake(video_id):
    """基于已落盘的 scriptgen_signals.npz 信号缓存进行毫秒级重烘焙。"""
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    cp = scriptgen.signals_cache_path(row["cache_dir"])
    if not cp.is_file():
        return jsonify({"ok": False, "error": "该视频尚未提取运动信号缓存，请先点击「分析视频并生成」"}), 404
    body = request.get_json(force=True, silent=True) or {}
    params = _parse_bake_params(body)
    try:
        import numpy as np
        t0 = time.perf_counter()
        sigs = scriptgen.baker.load_cached_signals(cp)
        tracks = scriptgen.bake_signals(sigs, params=params)
        bake_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        files = scriptgen.tracks_to_funscript_files(Path(row["path"]).stem, tracks)
        return jsonify({
            "ok": True,
            "video_id": int(video_id),
            "files": files,
            "tracks": tracks,
            "bake_ms": bake_ms,
            "shot_cuts_ms": [int(x) for x in np.asarray(sigs.get("shot_cuts_ms", [])).tolist()],
            "num_shots": int(len(sigs.get("shot_bounds", []))),
            "tempo_bpm": float(np.atleast_1d(sigs.get("tempo_bpm", 0))[0]),
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": f"重烘焙失败：{exc}"}), 500


@app.post("/api/scriptgen/batch")
def scriptgen_batch():
    """批量提交多个视频的 AI 多轴脚本生成任务（自动安全备份原脚本并写回）。"""
    cd = _current_cache_dir()
    if not cd:
        return jsonify({"ok": False, "error": "尚未设置缓存目录"}), 400
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in (body.get("ids") or [])]
    if not ids:
        return jsonify({"ok": False, "error": "请先勾选至少一个视频"}), 400
    preset = str(body.get("preset") or "dance").strip().lower()
    quality = str(body.get("quality") or "fast").strip().lower()
    payload = {
        "ids": ids,
        "quality": quality,
        "writeback": True,
        "skip_existing": bool(body.get("skip_existing", True)),
        "force_recompute": bool(body.get("force_recompute", False)),
        "params": body,
    }
    tid, err = submit_task("scriptgen", payload, title=f"批量生成脚本（{len(ids)} 个 · {preset}）")
    if err:
        return jsonify({"ok": False, "error": err}), 409
    return jsonify({"ok": True, "task_id": tid, "count": len(ids)})


# ---------- 独立菜单：骨盆随动（SR6 + PELVIS 混合引擎） ----------
@app.get("/api/pelvis/status/<int:video_id>")
def pelvis_status(video_id):
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    cached = scriptgen.pelvis_tracker.has_valid_pelvis_cache(row["cache_dir"], row["path"])
    return jsonify({
        "ok": True,
        "video_id": int(video_id),
        "video_name": row["name"],
        "has_cache": cached,
    })


@app.post("/api/pelvis/analyze/<int:video_id>")
def pelvis_analyze(video_id):
    """提取骨盆随动多源信号：命中缓存秒级解算返回，否则投递后台任务队列。"""
    cd = _current_cache_dir()
    if not cd:
        return jsonify({"ok": False, "error": "尚未设置缓存目录"}), 400
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    body = request.get_json(force=True, silent=True) or {}
    force = bool(body.get("force_recompute", False))
    params = scriptgen.pelvis_tracker.PelvisSolveParams.from_dict(body)

    if not force and scriptgen.pelvis_tracker.has_valid_pelvis_cache(row["cache_dir"], row["path"]):
        cp = scriptgen.pelvis_tracker.pelvis_cache_path(row["cache_dir"])
        try:
            data = scriptgen.pelvis_tracker.load_pelvis_cache(cp)
        except Exception:
            data = None
        if data is not None:
            try:
                solved = scriptgen.pelvis_tracker.solve_pelvis_6dof(data, params=params, include_static=True)
                counts = {ax: len(acts) for ax, acts in solved["tracks"].items()}
                return jsonify({
                    "ok": True,
                    "cached": True,
                    "video_id": int(video_id),
                    "video_name": row["name"],
                    "bake_ms": solved["bake_ms"],
                    "tracks_count": counts,
                    "tracks": solved["tracks"],
                    "preview": solved["preview"],
                })
            except Exception as exc:
                return jsonify({"ok": False, "error": f"已命中缓存但骨盆解算异常：{exc}"}), 500

    payload = {
        "video_id": int(video_id),
        "force_recompute": force,
    }
    tid, err = submit_task("pelvis", payload, title=f"骨盆随动提取 · {row['name']}")
    if err:
        return jsonify({"ok": False, "error": err}), 409
    return jsonify({"ok": True, "cached": False, "task_id": tid})


@app.post("/api/pelvis/solve/<int:video_id>")
def pelvis_solve(video_id):
    """基于已落盘的 pelvis_follow.npz 毫秒级重解算六轴随动轨迹。"""
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    cp = scriptgen.pelvis_tracker.pelvis_cache_path(row["cache_dir"])
    if not cp.is_file():
        return jsonify({"ok": False, "error": "该视频尚未提取骨盆随动数据，请先点击「开始骨盆追踪提取」"}), 404
    body = request.get_json(force=True, silent=True) or {}
    params = scriptgen.pelvis_tracker.PelvisSolveParams.from_dict(body)
    include_static = bool(body.get("include_static", True))
    try:
        data = scriptgen.pelvis_tracker.load_pelvis_cache(cp)
        solved = scriptgen.pelvis_tracker.solve_pelvis_6dof(data, params=params, include_static=include_static)
        counts = {ax: len(acts) for ax, acts in solved["tracks"].items()}
        return jsonify({
            "ok": True,
            "video_id": int(video_id),
            "bake_ms": solved["bake_ms"],
            "tracks_count": counts,
            "tracks": solved["tracks"],
            "preview": solved["preview"],
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": f"骨盆解算失败：{exc}"}), 500


@app.get("/api/window/state")
def api_window_state():
    """查询桌面无边框窗口状态（desktop/frameless/maximized/fullscreen）。"""
    fn = _ui.get("window_state")
    if callable(fn):
        try:
            return jsonify({"ok": True, **fn()})
        except Exception:
            pass
    return jsonify({"ok": True, "desktop": bool(_ui.get("desktop")), "frameless": bool(_ui.get("frameless")), "maximized": False, "fullscreen": False})


@app.post("/api/window/control")
def api_window_control():
    """桌面无边框窗口统一控制接口（minimize/maximize/fullscreen/close）。"""
    if not _ui.get("desktop"):
        return jsonify({"ok": True, "desktop": False})
    body = request.get_json(force=True, silent=True) or {}
    act = str(body.get("action") or "").lower()
    val = body.get("value")
    try:
        if act == "minimize":
            fn = _ui.get("minimize")
            if callable(fn):
                fn()
        elif act == "maximize":
            fn = _ui.get("set_maximized")
            if callable(fn):
                target = None if (val is None or val == "toggle") else bool(val)
                fn(target)
        elif act == "fullscreen":
            fn = _ui.get("set_fullscreen")
            if callable(fn):
                target = None if (val is None or val == "toggle") else bool(val)
                fn(target)
        elif act == "close":
            fn = _ui.get("close_window")
            if callable(fn):
                fn()
        elif act == "drag":
            fn = _ui.get("start_drag")
            if callable(fn):
                fn()
        elif act == "resize":
            fn = _ui.get("start_resize")
            if callable(fn):
                fn(str(val or ""))
        st_fn = _ui.get("window_state")
        st_d = st_fn() if callable(st_fn) else {"desktop": True}
        return jsonify({"ok": True, **st_d})
    except Exception as exc:
        return jsonify({"ok": False, "desktop": True, "error": str(exc)}), 500


@app.route("/api/window/fullscreen", methods=["GET", "POST"])
def api_window_fullscreen():
    """桌面原生窗口真全屏查询与切换（支持 F11 与 HTML5 视频全屏同步）。"""
    desktop = bool(_ui.get("desktop"))
    if request.method == "GET":
        fn_is = _ui.get("is_fullscreen")
        return jsonify({"ok": True, "desktop": desktop, "fullscreen": bool(fn_is()) if callable(fn_is) else False})
    fn_set = _ui.get("set_fullscreen")
    if not callable(fn_set):
        return jsonify({"ok": True, "desktop": False, "fullscreen": False})
    body = request.get_json(force=True, silent=True) or {}
    val = body.get("fullscreen", "toggle")
    target = None if (val == "toggle" or val is None) else bool(val)
    try:
        fs = bool(fn_set(target))
        st_fn = _ui.get("window_state")
        st_d = st_fn() if callable(st_fn) else {}
        return jsonify({"ok": True, "desktop": True, "fullscreen": fs, "maximized": bool(st_d.get("maximized", False))})
    except Exception as exc:
        return jsonify({"ok": False, "desktop": True, "error": str(exc)}), 500


@app.post("/api/pelvis/writeback/<int:video_id>")
def pelvis_writeback(video_id):
    """将骨盆随动解算生成的 6 轴 Funscript 安全写回原视频目录（自动备份旧脚本）。"""
    cd = _current_cache_dir()
    if not cd:
        return jsonify({"ok": False, "error": "尚未设置缓存目录"}), 400
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    cp = scriptgen.pelvis_tracker.pelvis_cache_path(row["cache_dir"])
    if not cp.is_file():
        return jsonify({"ok": False, "error": "尚未提取骨盆随动数据"}), 404
    body = request.get_json(force=True, silent=True) or {}
    params = scriptgen.pelvis_tracker.PelvisSolveParams.from_dict(body)
    try:
        data = scriptgen.pelvis_tracker.load_pelvis_cache(cp)
        solved = scriptgen.pelvis_tracker.solve_pelvis_6dof(data, params=params)
        files = scriptgen.tracks_to_funscript_files(Path(row["path"]).stem, solved["tracks"])
        if not files:
            return jsonify({"ok": False, "error": "未生成有效动作轨"}), 400
        res = scripts.writeback(cd, video_id, row["path"], files, note="骨盆随动 (SR6+PELVIS)")
        info = _sync_video_funscript_db(video_id, row["path"])
        return jsonify({
            "ok": True,
            **res,
            "funscript_count": info["count"],
            "funscript_axes": info["axes"],
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": f"写回失败：{exc}"}), 500


@app.post("/api/funscript/<int:video_id>/rollback")
def funscript_rollback(video_id):
    """将视频脚本回滚到指定历史版本（或 __source__ 原始源脚本备份）。"""
    cd = _current_cache_dir()
    if not cd:
        return jsonify({"ok": False, "error": "尚未设置缓存目录"}), 400
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    body = request.get_json(force=True, silent=True) or {}
    rev_id = str(body.get("revision_id") or "").strip()
    if not rev_id:
        return jsonify({"ok": False, "error": "缺少目标版本 ID"}), 400
    try:
        res = scripts.rollback(cd, video_id, row["path"], rev_id)
    except PermissionError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 403
    except FileNotFoundError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"ok": False, "error": f"回滚失败：{exc}"}), 500
    info = _sync_video_funscript_db(video_id, row["path"])
    return jsonify({
        "ok": True,
        **res,
        "funscript_count": info["count"],
        "funscript_axes": info["axes"],
    })


# ---------- 文件系统管理（虚拟目录树 + 直连真实文件与伴生资产操作） ----------
@app.get("/api/fs/overview")
def fs_overview():
    cd = _current_cache_dir()
    if not cd:
        return jsonify({"ok": False, "error": "尚未设置缓存目录"}), 400
    store = _store()
    try:
        data = fs_manager.build_overview(store, Path(cd))
    finally:
        store.close()
    return jsonify(data)


@app.get("/api/fs/item/<int:video_id>")
def fs_item_detail(video_id):
    cd = _current_cache_dir()
    if not cd:
        return jsonify({"ok": False, "error": "尚未设置缓存目录"}), 400
    store = _store()
    try:
        data = fs_manager.inspect_video_assets(store, Path(cd), video_id)
    finally:
        store.close()
    if data is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    return jsonify(data)


@app.post("/api/fs/vfolder/create")
def fs_vfolder_create():
    body = request.get_json(force=True, silent=True) or {}
    name = str(body.get("name") or "")
    parent_id = body.get("parent_id")
    if parent_id in ("", None):
        parent_id = None
    store = _store()
    try:
        folder = store.create_virtual_folder(name, parent_id=parent_id)
        return jsonify({"ok": True, "folder": folder})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    finally:
        store.close()


@app.post("/api/fs/vfolder/rename")
def fs_vfolder_rename():
    body = request.get_json(force=True, silent=True) or {}
    fid = body.get("id")
    name = str(body.get("name") or "")
    if fid is None:
        return jsonify({"ok": False, "error": "缺少目录 ID"}), 400
    store = _store()
    try:
        store.rename_virtual_folder(int(fid), name)
        return jsonify({"ok": True})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    finally:
        store.close()


@app.post("/api/fs/vfolder/move")
def fs_vfolder_move():
    body = request.get_json(force=True, silent=True) or {}
    fid = body.get("id")
    new_parent = body.get("parent_id")
    if new_parent in ("", None):
        new_parent = None
    if fid is None:
        return jsonify({"ok": False, "error": "缺少目录 ID"}), 400
    store = _store()
    try:
        store.move_virtual_folder(int(fid), new_parent)
        return jsonify({"ok": True})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    finally:
        store.close()


@app.post("/api/fs/vfolder/delete")
def fs_vfolder_delete():
    body = request.get_json(force=True, silent=True) or {}
    fid = body.get("id")
    if fid is None:
        return jsonify({"ok": False, "error": "缺少目录 ID"}), 400
    store = _store()
    try:
        deleted = store.delete_virtual_folder(int(fid))
        return jsonify({"ok": True, "deleted": deleted})
    finally:
        store.close()


@app.post("/api/fs/vfolder/assign")
def fs_vfolder_assign():
    body = request.get_json(force=True, silent=True) or {}
    store = _store()
    try:
        if "video_id" in body and "folder_ids" in body:
            vid = int(body["video_id"])
            fids = [int(x) for x in (body.get("folder_ids") or [])]
            store.set_video_virtual_folders(vid, fids)
            return jsonify({"ok": True, "video_id": vid, "folder_ids": fids})
        ids = [int(x) for x in (body.get("video_ids") or [])]
        fid = body.get("folder_id")
        replace = bool(body.get("replace", False))
        if not ids or fid is None:
            return jsonify({"ok": False, "error": "缺少视频或目标虚拟目录"}), 400
        n = store.assign_videos_to_vfolder(ids, int(fid), replace=replace)
        return jsonify({"ok": True, "count": n})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    finally:
        store.close()


@app.post("/api/fs/vfolder/unassign")
def fs_vfolder_unassign():
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in (body.get("video_ids") or [])]
    fid = body.get("folder_id")
    if fid in ("", None):
        fid = None
    if not ids:
        return jsonify({"ok": False, "error": "未选择视频"}), 400
    store = _store()
    try:
        n = store.remove_videos_from_vfolder(ids, int(fid) if fid is not None else None)
        return jsonify({"ok": True, "count": n})
    finally:
        store.close()


@app.post("/api/fs/disk/mkdir")
def fs_disk_mkdir():
    body = request.get_json(force=True, silent=True) or {}
    parent = str(body.get("parent_dir") or "").strip()
    name = str(body.get("name") or "").strip()
    if not parent or not name:
        return jsonify({"ok": False, "error": "缺少父目录或新文件夹名"}), 400
    try:
        created = fs_manager.create_real_subfolder(parent, name)
        return jsonify({"ok": True, "path": created})
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except OSError as exc:
        return jsonify({"ok": False, "error": f"创建目录失败：{exc}"}), 500


@app.post("/api/fs/disk/reveal")
def fs_disk_reveal():
    body = request.get_json(force=True, silent=True) or {}
    target = str(body.get("path") or "").strip()
    if not target:
        return jsonify({"ok": False, "error": "缺少目标路径"}), 400
    try:
        ok = fs_manager.reveal_in_explorer(target)
        if not ok:
            return jsonify({"ok": False, "error": f"路径不存在：{target}"}), 404
        return jsonify({"ok": True})
    except Exception as exc:
        return jsonify({"ok": False, "error": f"打开资源管理器失败：{exc}"}), 500


@app.post("/api/fs/disk/rename")
def fs_disk_rename():
    body = request.get_json(force=True, silent=True) or {}
    vid = body.get("video_id")
    new_stem = str(body.get("new_stem") or "")
    if vid is None:
        return jsonify({"ok": False, "error": "缺少视频 ID"}), 400
    store = _store()
    try:
        res = fs_manager.rename_video_and_companions(store, int(vid), new_stem)
        _invalidate_video_cache([int(vid)])
        return jsonify({"ok": True, **res})
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except OSError as exc:
        return jsonify({"ok": False, "error": f"重命名失败（请确认视频未被占用）：{exc}"}), 500
    finally:
        store.close()


@app.post("/api/fs/disk/move")
def fs_disk_move():
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in (body.get("video_ids") or [])]
    dest_dir = str(body.get("dest_dir") or "").strip()
    if not ids or not dest_dir:
        return jsonify({"ok": False, "error": "缺少视频或目标目录"}), 400
    store = _store()
    try:
        res = fs_manager.move_videos_and_companions(store, ids, dest_dir)
        _invalidate_video_cache(ids)
        return jsonify({"ok": True, **res})
    except (ValueError, FileNotFoundError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except OSError as exc:
        return jsonify({"ok": False, "error": f"移动失败：{exc}"}), 500
    finally:
        store.close()


@app.post("/api/fs/disk/delete")
def fs_disk_delete():
    cd = _current_cache_dir()
    if not cd:
        return jsonify({"ok": False, "error": "尚未设置缓存目录"}), 400
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in (body.get("video_ids") or [])]
    mode = str(body.get("mode") or "library_only")
    if mode not in {"library_only", "recycle"}:
        return jsonify({"ok": False, "error": "无效的删除模式"}), 400
    if not ids:
        return jsonify({"ok": False, "error": "未选择视频"}), 400
    store = _store()
    try:
        res = fs_manager.delete_videos_with_mode(store, Path(cd), ids, mode=mode)
        _invalidate_video_cache(ids)
        return jsonify({"ok": True, **res})
    except OSError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    finally:
        store.close()


@app.post("/api/fs/disk/relink")
def fs_disk_relink():
    body = request.get_json(force=True, silent=True) or {}
    vid = body.get("video_id")
    new_path = str(body.get("new_path") or "").strip()
    if vid is None or not new_path:
        return jsonify({"ok": False, "error": "缺少视频 ID 或新文件路径"}), 400
    store = _store()
    try:
        res = fs_manager.relink_missing_video(store, int(vid), new_path)
        _invalidate_video_cache([int(vid)])
        return jsonify({"ok": True, **res})
    except (ValueError, FileNotFoundError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    finally:
        store.close()


@app.post("/api/fs/script/delete")
def fs_script_delete():
    body = request.get_json(force=True, silent=True) or {}
    vid = body.get("video_id")
    sp = str(body.get("script_path") or "").strip()
    if vid is None or not sp:
        return jsonify({"ok": False, "error": "缺少视频 ID 或脚本路径"}), 400
    store = _store()
    try:
        res = fs_manager.delete_companion_script(store, int(vid), sp)
        return jsonify({"ok": True, **res})
    except (ValueError, FileNotFoundError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except OSError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    finally:
        store.close()


@app.post("/api/fs/script/import")
def fs_script_import():
    body = request.get_json(force=True, silent=True) or {}
    vid = body.get("video_id")
    paths = [str(x) for x in (body.get("paths") or []) if str(x).strip()]
    if vid is None or not paths:
        return jsonify({"ok": False, "error": "缺少视频 ID 或脚本路径"}), 400
    store = _store()
    try:
        res = fs_manager.import_companion_scripts(store, int(vid), paths)
        return jsonify({"ok": True, **res})
    except (ValueError, FileNotFoundError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except OSError as exc:
        return jsonify({"ok": False, "error": f"导入脚本失败：{exc}"}), 500
    finally:
        store.close()


@app.post("/api/fs/cache/clean")
def fs_cache_clean():
    cd = _current_cache_dir()
    if not cd:
        return jsonify({"ok": False, "error": "尚未设置缓存目录"}), 400
    body = request.get_json(force=True, silent=True) or {}
    ids = [int(x) for x in (body.get("video_ids") or [])]
    scopes = [str(x) for x in (body.get("scopes") or [])]
    if not ids or not scopes:
        return jsonify({"ok": False, "error": "请选择要清理的视频与缓存类型"}), 400
    store = _store()
    try:
        meta_map = store.get_meta_by_ids(ids)
        rows = [meta_map[i] for i in ids if i in meta_map]
    finally:
        store.close()
    res = fs_manager.clean_video_caches(Path(cd), rows, scopes)
    return jsonify({"ok": True, **res})


@app.get("/api/mode")
def mode():
    return jsonify({"desktop": bool(_ui["desktop"])})


@app.get("/api/status")
def status():
    return jsonify(_snapshot())


@app.get("/api/tasks")
def tasks():
    snap = _snapshot()
    return jsonify({
        "tasks": snap["tasks"],
        "active": snap.get("active"),
        "queued_count": snap.get("queued_count", 0),
    })


@app.get("/api/tasks/<int:task_id>")
def task_detail(task_id):
    store = _store()
    try:
        _task_mgr.ensure_recovered(store)
        t = store.get_task(task_id)
    finally:
        store.close()
    if not t:
        return jsonify({"ok": False, "error": "任务不存在"}), 404
    return jsonify({"task": _task_summary(t, include_detail=True), "log": json.loads(t["log"] or "[]")})


@app.post("/api/tasks/<int:task_id>/cancel")
def cancel_specific_task(task_id):
    ok, msg = _task_mgr.cancel(task_id)
    return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)


@app.post("/api/tasks/<int:task_id>/retry")
def retry_task(task_id):
    tid, err = _task_mgr.retry(task_id)
    if err:
        return jsonify({"ok": False, "error": err}), 400
    return jsonify({"ok": True, "task_id": tid})


@app.post("/api/tasks/clear")
def clear_task_history():
    try:
        removed = _task_mgr.clear_history()
    except RuntimeError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "removed": removed})


@app.get("/api/events")
def events():
    """SSE：事件驱动实时推送状态/进度/日志变化，空闲时零 SQL 零轮询，运行中每秒同步耗时与心跳。"""
    def gen():
        last_sig = None
        last_ver = -1
        last_running = False
        try:
            store = _store()
        except RuntimeError:
            store = None
        try:
            while True:
                cur_ver = db.tasks_version()
                if last_sig is None or cur_ver != last_ver or last_running:
                    last_ver = cur_ver
                    snap = _snapshot(store)
                    act = snap.get("active") or {}
                    last_running = bool(snap["running"])
                    sig = (
                        snap["running"], snap["progress"], snap["total"],
                        snap["stage"], snap["name"], snap["error"], len(snap["log"]),
                        snap.get("queued_count", 0),
                        act.get("phase", ""), act.get("cancelling", False),
                        int(act.get("elapsed_sec", 0)) if last_running else 0,
                        snap["tasks"][0]["id"] if snap["tasks"] else 0,
                        snap["tasks"][0]["state"] if snap["tasks"] else "",
                    )
                    if sig != last_sig:
                        last_sig = sig
                        yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
                _task_mgr.wait_change(last_ver, timeout=1.0 if last_running else 15.0)
        finally:
            if store is not None:
                store.close()
    return Response(gen(), mimetype="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })


@app.post("/api/cancel")
def cancel():
    body = request.get_json(force=True, silent=True) or {}
    tid = body.get("task_id")
    ok, msg = _task_mgr.cancel(int(tid) if tid is not None else None)
    return jsonify({"ok": ok, "message": msg})


@app.post("/api/open")
def open_folder():
    body = request.get_json(force=True, silent=True) or {}
    path = body.get("path") or _current_cache_dir()
    if path and Path(path).exists():
        if sys.platform == "darwin":
            import subprocess
            subprocess.Popen(["open", path])
        elif sys.platform.startswith("win"):
            import os as _os
            _os.startfile(path)  # type: ignore[attr-defined]
        else:
            import subprocess
            subprocess.Popen(["xdg-open", path])
        return jsonify({"ok": True})
    return jsonify({"ok": False, "error": "目录不存在"}), 404


@app.post("/api/videos/reveal")
def videos_reveal():
    """在资源管理器中定位某个视频的源文件（跳转到所在文件夹并选中）。"""
    import subprocess

    body = request.get_json(force=True, silent=True) or {}
    video_id = int(body.get("video_id", 0))
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    path = row["path"]
    if not path or not Path(path).exists():
        return jsonify({"ok": False, "error": "源文件不存在"}), 404
    if sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    elif os.name == "nt":
        subprocess.Popen(["explorer", "/select,", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(Path(path).parent)])
    return jsonify({"ok": True})


# ---------- OSR / SR6 硬件连接与运动控制 ----------
@app.get("/api/osr/status")
def osr_status():
    return jsonify(osr.get_manager().status())


@app.post("/api/osr/config")
def osr_config():
    body = request.get_json(force=True, silent=True) or {}
    return jsonify(osr.get_manager().update_config(body))


@app.post("/api/osr/connect")
def osr_connect():
    body = request.get_json(force=True, silent=True) or {}
    res = osr.get_manager().connect(body if body else None)
    return jsonify(res), (200 if res.get("ok") else 400)


@app.post("/api/osr/disconnect")
def osr_disconnect():
    return jsonify(osr.get_manager().disconnect())


@app.get("/api/osr/scan/serial")
def osr_scan_serial():
    return jsonify({"ok": True, "ports": osr.list_serial_ports()})


@app.post("/api/osr/scan/wifi")
def osr_scan_wifi():
    body = request.get_json(force=True, silent=True) or {}
    timeout_s = float(body.get("timeout", 1.4) or 1.4)
    port = int(body.get("port", osr.DEFAULT_UDP_PORT) or osr.DEFAULT_UDP_PORT)
    return jsonify({"ok": True, "devices": osr.discover_wifi_devices(timeout_s=timeout_s, port=port)})


@app.post("/api/osr/scan/ble")
def osr_scan_ble():
    body = request.get_json(force=True, silent=True) or {}
    timeout_s = float(body.get("timeout", 4.0) or 4.0)
    show_all = bool(body.get("show_all", False))
    try:
        res = osr.scan_ble_devices(timeout_s=timeout_s, show_all=show_all)
        return jsonify({"ok": True, **res})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc), "devices": [], "total_scanned": 0, "filtered_out": 0}), 500


@app.post("/api/osr/probe_http")
def osr_probe_http():
    body = request.get_json(force=True, silent=True) or {}
    host = str(body.get("host") or "").strip()
    http_port = int(body.get("http_port", osr.DEFAULT_HTTP_PORT) or osr.DEFAULT_HTTP_PORT)
    if not host:
        return jsonify({"ok": False, "error": "请输入设备 IP 或主机名"}), 400
    return jsonify(osr.probe_http_device(host, http_port))


@app.post("/api/osr/axes")
def osr_axes():
    body = request.get_json(force=True, silent=True) or {}
    axes = body.get("axes")
    if not isinstance(axes, dict):
        return jsonify({"ok": False, "error": "缺少 axes 字段"}), 400
    source = str(body.get("source") or "manual")
    interval_ms = body.get("interval_ms")
    immediate = bool(body.get("immediate", False))
    return jsonify(osr.get_manager().set_axes(axes, source=source, interval_ms=interval_ms, immediate=immediate))


@app.post("/api/osr/hold")
def osr_hold():
    return jsonify(osr.get_manager().hold())


@app.post("/api/osr/stop")
def osr_stop():
    return jsonify(osr.get_manager().emergency_stop())


@app.post("/api/osr/center")
def osr_center():
    body = request.get_json(force=True, silent=True) or {}
    dur = int(body.get("duration_ms", 600) or 600)
    return jsonify(osr.get_manager().center(duration_ms=dur))


@app.post("/api/osr/pattern")
def osr_pattern():
    body = request.get_json(force=True, silent=True) or {}
    res = osr.get_manager().start_pattern(
        kind=str(body.get("kind") or "sine"),
        axis=str(body.get("axis") or "L0"),
        low=float(body.get("low", 15)),
        high=float(body.get("high", 85)),
        hz=float(body.get("hz", 0.6)),
        seconds=float(body.get("seconds", 8)),
    )
    return jsonify(res), (200 if res.get("ok") else 400)


@app.post("/api/osr/raw")
def osr_raw():
    body = request.get_json(force=True, silent=True) or {}
    res = osr.get_manager().send_raw(str(body.get("command") or ""))
    return jsonify(res), (200 if res.get("ok") else 400)


@app.post("/api/quit")
def quit_app():
    import os as _os
    threading.Timer(0.3, lambda: _os._exit(0)).start()
    return jsonify({"ok": True})


# ---------- 启动 ----------
def _free_port(start: int = 8765) -> int:
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """优先使用 Waitress 生产级多线程 WSGI 服务器（Keep-Alive 复用 + 固定线程池），缺失时回退 Flask 开发服务器。"""
    try:
        from waitress import serve as _waitress_serve

        print(f"WSGI 服务器：Waitress (threads=16) · http://{host}:{port}", flush=True)
        _waitress_serve(
            app,
            host=host,
            port=port,
            threads=16,
            connection_limit=256,
            channel_timeout=120,
            send_bytes=1,
            _quiet=False,
        )
    except ImportError:
        app.run(host=host, port=port, threaded=True, use_reloader=False)


def main(open_browser: bool = True) -> int:
    if not config.acquire_instance_lock():
        print("DanceCluster 已在运行，请勿重复启动。", file=sys.stderr)
        return 0
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    print(f"DanceCluster 已启动：{url}", flush=True)
    if open_browser and os.environ.get("DANCECLUSTER_NO_BROWSER") != "1":
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    serve("127.0.0.1", port)
    return 0


INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>DanceCluster · 舞蹈视频自动分组</title>
<style>
  :root { color-scheme: dark; --bg:#0e1116; --panel:#161a22; --line:#262c38; --text:#e8ebf1; --dim:#8a93a6;
          --accent:#5b8cff; --warn:#ffb454; --bad:#ff6b6b; --ok:#4bd08a; --tb-h:0px; }
  body.is-frameless:not(.win-fullscreen) { --tb-h:34px; }
  * { box-sizing: border-box; scrollbar-width: auto; scrollbar-color: rgba(138,147,166,.36) transparent; }
  *::-webkit-scrollbar { width: 13px; height: 13px; }
  *::-webkit-scrollbar-track { background: transparent; }
  *::-webkit-scrollbar-thumb { background: rgba(138,147,166,.32); border-radius: 999px; border: 2px solid transparent; background-clip: padding-box; }
  *::-webkit-scrollbar-thumb:hover { background: rgba(156,184,255,.58); border: 2px solid transparent; background-clip: padding-box; }
  *::-webkit-scrollbar-thumb:active { background: rgba(91,140,255,.85); border: 2px solid transparent; background-clip: padding-box; }
  *::-webkit-scrollbar-corner { background: transparent; }
  html,body { margin:0; height:100%; overflow:hidden; }
  body { background:var(--bg); color:var(--text); font:14px/1.55 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif; }
  .app { display:flex; height:calc(100vh - var(--tb-h)); margin-top:var(--tb-h); }

  /* 自定义暗黑无边框标题栏（仅桌面无边框模式显示，真全屏自动隐藏） */
  #win-titlebar { position:fixed; top:0; left:0; right:0; height:34px; z-index:9500; display:none; align-items:center;
                  background:#0b0e14; border-bottom:1px solid var(--line); user-select:none; -webkit-user-select:none; }
  body.is-frameless:not(.win-fullscreen) #win-titlebar { display:flex; }
  .wtb-drag { flex:1; height:100%; display:flex; align-items:center; gap:8px; padding-left:12px; min-width:0; cursor:default; }
  .wtb-dot { width:9px; height:9px; border-radius:50%; background:radial-gradient(circle at 35% 35%, #9cb8ff, #5b8cff); box-shadow:0 0 8px rgba(91,140,255,.55); flex-shrink:0; }
  .wtb-title { font-size:12px; font-weight:600; color:#dce3f0; letter-spacing:.02em; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .wtb-sub { font-size:11px; color:var(--dim); white-space:nowrap; }
  .wtb-controls { display:flex; align-items:stretch; height:100%; flex-shrink:0; }
  .wtb-btn { width:44px; height:34px; border:0; background:transparent; color:#9aa5ba; display:flex; align-items:center; justify-content:center; cursor:pointer; padding:0; border-radius:0; transition:background .12s, color .12s; }
  .wtb-btn:hover { background:rgba(255,255,255,.08); color:#fff; }
  .wtb-btn.fs:hover { background:rgba(91,140,255,.22); color:#b8d0ff; }
  .wtb-btn.close:hover { background:#e81123; color:#fff; }
  .wtb-btn svg { width:13px; height:13px; stroke:currentColor; fill:none; stroke-width:1.6; stroke-linecap:round; stroke-linejoin:round; pointer-events:none; }

  /* 真全屏顶部悬停退出浮条（纯鼠标也能一键退出真全屏） */
  #win-fs-hover { position:fixed; top:0; left:0; right:0; height:8px; z-index:9800; display:none; justify-content:center; pointer-events:auto; }
  body.win-fullscreen #win-fs-hover { display:flex; }
  #win-fs-hover:hover { height:46px; }
  .win-fs-pill { margin-top:-42px; height:32px; padding:0 14px; border-radius:0 0 10px 10px; background:rgba(11,14,20,.92); border:1px solid rgba(91,140,255,.45); border-top:0; color:#dce6ff; font-size:12px; display:flex; align-items:center; gap:10px; box-shadow:0 8px 24px rgba(0,0,0,.6); transition:margin-top .16s ease; }
  #win-fs-hover:hover .win-fs-pill { margin-top:0; }
  .win-fs-pill button { padding:3px 10px; font-size:12px; border-radius:6px; background:#232c3d; color:#fff; border:1px solid #394660; cursor:pointer; }
  .win-fs-pill button:hover { background:var(--accent); border-color:var(--accent); }

  /* 无边框四边/四角拖拽缩放热区（最大化与真全屏时自动隐藏） */
  #win-resize-handles { display:none; }
  body.is-frameless:not(.win-fullscreen):not(.win-maximized) #win-resize-handles { display:block; }
  .w-rsz { position:fixed; z-index:9600; background:transparent; }
  .w-rsz-t { top:0; left:10px; right:10px; height:4px; cursor:ns-resize; }
  .w-rsz-b { bottom:0; left:10px; right:10px; height:5px; cursor:ns-resize; }
  .w-rsz-l { left:0; top:10px; bottom:10px; width:5px; cursor:ew-resize; }
  .w-rsz-r { right:0; top:10px; bottom:10px; width:5px; cursor:ew-resize; }
  .w-rsz-tl { top:0; left:0; width:10px; height:10px; cursor:nwse-resize; }
  .w-rsz-tr { top:0; right:0; width:10px; height:10px; cursor:nesw-resize; }
  .w-rsz-bl { bottom:0; left:0; width:10px; height:10px; cursor:nesw-resize; }
  .w-rsz-br { bottom:0; right:0; width:12px; height:12px; cursor:nwse-resize; }
  aside { width:220px; background:var(--panel); border-right:1px solid var(--line); display:flex; flex-direction:column; flex-shrink:0; }
  .brand { padding:20px 18px 14px; font-size:16px; font-weight:600; }
  .brand small { display:block; color:var(--dim); font-weight:400; font-size:12px; margin-top:3px; }
  nav { flex:1; padding:6px 10px; }
  .nav { display:block; width:100%; text-align:left; background:none; border:0; color:var(--dim); padding:11px 12px; border-radius:9px; cursor:pointer; font-size:14px; margin-bottom:4px; }
  .nav:hover { color:var(--text); background:#1c222d; }
  .nav.active { color:#fff; background:var(--accent); }
  .nav:disabled { opacity:.4; cursor:not-allowed; }
  .nav .n { margin-right:9px; opacity:.75; }
  .foot { padding:14px 10px; border-top:1px solid var(--line); }
  #btn-settings { width:100%; text-align:left; background:none; border:0; color:var(--dim); padding:11px 12px; border-radius:9px; cursor:pointer; font-size:14px; }
  #btn-settings:hover { color:var(--text); background:#1c222d; }
  main { flex:1; overflow:auto; padding:24px 26px; }
  .view { display:none; }
  .view.active { display:block; }
  /* 脚本编辑器：固定覆盖层铺满（单行合并顶栏 + iframe 贴齐右侧/底部边缘无黑边） */
  #view-funscript.active { display:flex; flex-direction:column; position:fixed; top:var(--tb-h); left:220px; right:0; bottom:0; z-index:40; padding:0; background:var(--bg); }
  #view-funscript .fs-bar { display:flex; align-items:center; gap:8px; padding:8px 14px; margin-bottom:0; border-bottom:1px solid var(--line); flex-wrap:wrap; flex:0 0 auto; background:var(--bg); }
  #view-funscript .fs-drop { display:inline-flex; align-items:center; gap:5px; padding:3px 9px; border:1px dashed var(--line); border-radius:7px; background:#0c0f15; cursor:pointer; font-size:12px; max-width:250px; min-width:0; transition:border-color .15s, background .15s; user-select:none; }
  #view-funscript .fs-drop:hover, #view-funscript .fs-drop.dragover { border-color:var(--accent); background:rgba(91,140,255,.12); }
  #view-funscript .fs-drop-t { font-weight:600; color:var(--text); white-space:nowrap; flex-shrink:0; }
  #view-funscript .fs-drop-sub { color:var(--dim); font-size:11px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:150px; }
  #view-funscript .fs-osr-pill { display:inline-flex; align-items:center; gap:5px; padding:3px 9px; border-radius:999px; border:1px solid var(--line); background:#141821; font-size:12px; color:var(--dim); cursor:pointer; user-select:none; }
  #view-funscript .fs-osr-pill.connected { border-color:rgba(16,185,129,.55); color:#6ee7b7; background:rgba(16,185,129,.1); }
  #view-funscript .fs-osr-pill.active { border-color:#10b981; background:rgba(16,185,129,.22); color:#a7f3d0; }
  #view-funscript .fs-osr-dot { width:7px; height:7px; border-radius:50%; background:#64748b; }
  #view-funscript .fs-osr-pill.connected .fs-osr-dot { background:#10b981; box-shadow:0 0 6px #10b981; }
  #view-funscript .fs-osr-pill input { margin:0; width:13px; height:13px; accent-color:#10b981; cursor:pointer; }
  #view-funscript .fs-frame { flex:1 1 auto; min-height:0; width:100%; border:0; border-radius:0; background:var(--bg); display:block; }
  h2 { font-size:18px; margin:0 0 4px; }
  .sub { color:var(--dim); margin:0 0 18px; font-size:13px; }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin-bottom:16px; }
  .row { display:flex; gap:9px; align-items:center; flex-wrap:wrap; }
  button { background:var(--accent); border:0; color:#fff; padding:9px 14px; border-radius:8px; cursor:pointer; font-size:13px; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  button.ghost { background:transparent; border:1px solid var(--line); color:var(--text); }
  button.small { padding:5px 10px; font-size:12px; }
  button.toggle { background:#1c222d; border:1px solid var(--line); color:var(--dim); }
  button.toggle.on { color:#fff; background:var(--accent); border-color:var(--accent); }
  button.btn-ok { background:rgba(75,208,138,0.22); border:1px solid var(--ok); color:var(--ok); opacity:1; }
  input[type=text] { background:#0c0f15; border:1px solid var(--line); color:var(--text); border-radius:8px; padding:8px 10px; font-size:13px; }
  input[type=text]:focus { outline:1px solid var(--accent); }
  input[type=checkbox] { accent-color: var(--accent); cursor:pointer; }
  .chip { display:inline-flex; align-items:center; gap:7px; background:#1c222d; border:1px solid var(--line); border-radius:8px; padding:5px 10px; font-size:13px; margin:0 8px 8px 0; cursor:pointer; }
  * { -webkit-user-select: text; user-select: text; }
  .chip.on { border-color:var(--accent); color:#fff; }
  .chip input[type=checkbox] { pointer-events:none; }
  .bar { height:8px; background:#0c0f15; border-radius:99px; overflow:hidden; margin:12px 0 6px; }
  .bar > i { display:block; height:100%; width:0; background:linear-gradient(90deg,#5b8cff,#7aa2ff); transition:width .3s; }
  .status { color:var(--dim); font-size:13px; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th,td { text-align:left; padding:7px 9px; border-bottom:1px solid var(--line); }
  th { color:var(--dim); font-weight:500; }
  tbody tr { cursor:pointer; content-visibility:auto; contain-intrinsic-size:auto 52px; }
  tbody tr.sel td { background:#1b2740; }
  tbody tr.np td { color:var(--bad); }
  .grid { display:grid; gap:14px; grid-template-columns:repeat(auto-fill,minmax(170px,1fr)); }
  .grid.size-s { grid-template-columns:repeat(auto-fill,minmax(110px,1fr)); }
  .grid.size-m { grid-template-columns:repeat(auto-fill,minmax(170px,1fr)); }
  .grid.size-l { grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); }
  .card { position:relative; background:#10141c; border:1px solid var(--line); border-radius:10px; overflow:hidden; cursor:pointer; content-visibility:auto; contain-intrinsic-size:180px 210px; }
  .card.sel { border-color:var(--accent); box-shadow:0 0 0 2px rgba(91,140,255,.4); }
  .card img { width:100%; aspect-ratio:16/9; object-fit:cover; display:block; background:#0a0d12; }
  .card .ck { position:absolute; top:6px; right:6px; z-index:2; width:16px; height:16px; }
  .card .meta { padding:8px 9px; }
  .card .name { font-size:12px; word-break:break-all; }
  .card .badges { margin-top:4px; display:flex; gap:4px; flex-wrap:wrap; }
  .card .grp-badges { margin-top:3px; display:flex; flex-direction:column; gap:2px; }
  .card .grp-badges .badge { display:block; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:100%; }
  #tooltip { position:fixed; display:none; z-index:9999; max-width:360px; background:#0e1116; color:var(--text); border:1px solid var(--line); border-radius:8px; padding:6px 10px; font-size:12px; line-height:1.5; box-shadow:0 8px 24px rgba(0,0,0,.5); pointer-events:none; word-break:break-all; }
  .badge { font-size:11px; border-radius:5px; padding:1px 6px; background:#1c222d; color:var(--dim); }
  .badge.np { color:var(--bad); }
  .badge.fs-none { color:var(--dim); }
  .badge.fs-single { color:#7aa2ff; border:1px solid #2c4166; }
  .badge.fs-multi { color:var(--ok); border:1px solid #2a4a3a; }
  #pv-fs-canvas { width:100%; height:120px; background:#0c0f15; border-radius:8px; display:block; }
  .badge.done { color:var(--ok); }
  .badge.extracting { color:var(--warn); }
  .thumb-sm { width:64px; height:36px; object-fit:cover; border-radius:4px; vertical-align:middle; background:#0a0d12; }
  .group { border:1px solid var(--line); border-radius:12px; padding:14px 16px; margin-bottom:12px; background:var(--panel); content-visibility:auto; contain-intrinsic-size:600px 220px; }
  .group-head { display:flex; align-items:center; gap:10px; }
  .hidden { display:none !important; }
  .group-head .tag { background:var(--accent); color:#fff; border-radius:6px; padding:2px 8px; font-size:12px; }
  .group-head .group-name-text { flex:0 1 320px; font-size:14px; font-weight:600; color:var(--text); padding:5px 2px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .group-head input[type=text] { flex:0 1 320px; }
  .group-head input[type=text].dirty { border-color:var(--warn); box-shadow:0 0 0 2px rgba(240,180,41,.18); }
  .group-rename-edit, .group-rename-ok, .group-rename-cancel { flex-shrink:0; }
  .group-music-meta { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-top:8px; padding:6px 10px; border-radius:8px; background:rgba(91,140,255,.07); border:1px solid rgba(91,140,255,.18); font-size:12px; color:var(--dim); }
  .group-music-meta .gmm-cover { width:26px; height:26px; border-radius:5px; object-fit:cover; flex-shrink:0; background:#0a0d12; border:1px solid rgba(255,255,255,.08); }
  .group-music-meta .gmm-item { display:inline-flex; align-items:center; gap:3px; color:#c8d5ea; }
  .group-music-meta .gmm-item b { font-weight:500; color:var(--dim); }
  .group-music-meta .gmm-tag { font-size:11px; padding:1px 6px; border-radius:999px; background:rgba(255,255,255,.06); color:#9fb4d4; }
  .group-music-meta .gmm-link { font-size:11px; color:#7aa2ff; text-decoration:none; }
  .group-music-meta .gmm-link:hover { text-decoration:underline; }
  .group-music-meta .gmm-edit-btn { margin-left:auto; padding:2px 8px; font-size:11px; }
  .group-music-editor { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-top:8px; padding:8px 10px; border-radius:8px; background:rgba(91,140,255,.09); border:1px solid rgba(91,140,255,.35); font-size:12px; }
  .group-music-editor label { display:inline-flex; align-items:center; gap:4px; color:var(--dim); font-size:11px; }
  .group-music-editor input[type=text] { width:126px; padding:3px 7px; font-size:12px; }
  .group-music-editor input.gme-date { width:104px; }
  .group-music-editor input.gme-genre { width:92px; }
  .group-music-editor .gme-actions { display:inline-flex; align-items:center; gap:5px; margin-left:auto; }
  .members { flex:1; min-width:0; display:flex; flex-wrap:wrap; gap:12px; align-content:flex-start; }
  .member { width:120px; }
  .member img { width:100%; aspect-ratio:16/9; object-fit:cover; border-radius:6px; background:#0a0d12; }
  .member .mname { font-size:11px; color:var(--dim); word-break:break-all; }
  .member .np { color:var(--bad); }
  .group-body { display:flex; gap:16px; align-items:flex-start; margin-top:12px; }
  .group-preview { position:relative; flex:0 0 208px; width:208px; height:144px; border-radius:10px; overflow:hidden; cursor:pointer; background:#0a0d12; border:1px solid var(--line); }
  .group-preview img { width:100%; height:100%; object-fit:cover; display:block; }
  .group-preview:hover { border-color:var(--accent); }
  .group-preview .pv-tag { position:absolute; left:6px; top:6px; font-size:11px; color:#dfe6f5; background:rgba(0,0,0,.55); border-radius:5px; padding:1px 6px; }
  .group-preview .play { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-size:13px; color:#fff; background:rgba(0,0,0,.38); transition:background .15s; }
  .group-preview:hover .play { background:rgba(0,0,0,.6); }
  .empty { color:var(--dim); padding:30px 0; text-align:center; }
  .settings-layout { display:flex; align-items:flex-start; gap:18px; max-width:960px; margin:14px auto 0; }
  .settings-nav { width:190px; flex-shrink:0; position:sticky; top:14px; background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:10px 8px; display:flex; flex-direction:column; gap:4px; }
  .settings-nav-title { font-size:11px; color:var(--dim); padding:4px 10px 6px; letter-spacing:.5px; }
  .settings-tab { display:flex; align-items:center; gap:8px; width:100%; text-align:left; background:transparent; color:var(--dim); border:1px solid transparent; border-radius:8px; padding:9px 12px; font-size:13px; cursor:pointer; transition:background .15s, color .15s, border-color .15s; }
  .settings-tab:hover { background:rgba(255,255,255,.04); color:var(--text); }
  .settings-tab.active { background:rgba(91,140,255,.16); color:#fff; border-color:rgba(91,140,255,.45); font-weight:600; }
  .settings-tab.danger.active { background:rgba(239,68,68,.14); color:#fca5a5; border-color:rgba(239,68,68,.4); }
  .settings-content { flex:1; min-width:0; }
  .settings-pane { display:none; }
  .settings-pane.active { display:block; }
  .settings-pane h2 { margin:0 0 6px; font-size:18px; }
  .settings-card-gap { margin-top:14px; }
  .path-box { flex:1; background:#0c0f15; border:1px solid var(--line); border-radius:8px; padding:8px 10px; font-size:13px; color:var(--dim); word-break:break-all; min-height:38px; }
  .path-box.set { color:var(--text); border-color:#33405a; }
  .modal { position:fixed; top:var(--tb-h); left:0; right:0; bottom:0; background:rgba(0,0,0,.62); display:flex; align-items:center; justify-content:center; z-index:100; }
  .modal-box { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:18px; width:min(760px, 94vw); max-height:90vh; overflow:auto; }
  .modal-head { display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px; }
  .modal-head-right { display:flex; align-items:center; gap:8px; flex-shrink:0; }
  .speed-sel { background:#1c222d; color:var(--text); border:1px solid var(--line); border-radius:6px; padding:3px 7px; font-size:12px; cursor:pointer; }
  .pv { margin-bottom:16px; }
  .pv-title { color:var(--dim); font-size:12px; margin-bottom:5px; }
  .pv video, .pv audio { width:100%; max-height:320px; background:#000; border-radius:8px; }
  pre.log { background:#0c0f15; border:1px solid var(--line); border-radius:8px; padding:10px; height:170px; overflow:auto; font-size:12px; color:#aab3c2; white-space:pre-wrap; }
  .muted { color:var(--dim); font-size:12px; }
  .actions { padding:8px 0; }
  .msel { position:relative; }
  .msel-panel { position:absolute; top:100%; left:0; margin-top:4px; background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:6px; display:none; z-index:60; max-height:260px; overflow:auto; min-width:160px; box-shadow:0 8px 24px rgba(0,0,0,.4); }
  .msel-panel.open { display:block; }
  .msel-panel label { display:flex; gap:7px; align-items:center; padding:4px 8px; cursor:pointer; font-size:13px; border-radius:6px; }
  .msel-panel label:hover { background:#1c222d; }
  .mv-item { display:flex; align-items:center; gap:6px; padding:6px 8px; border-radius:6px; cursor:pointer; font-size:13px; color:var(--text); }
  .mv-item:hover { background:#1c222d; }
  .mv-item.on { background:#2a3346; }
  .mv-item.is-cur { border-left:3px solid var(--ok); padding-left:6px; }
  .mv-item .mv-name { flex:1; min-width:0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .mv-item .mv-cur-badge { flex-shrink:0; font-size:10px; padding:1px 6px; border-radius:999px; background:rgba(75,208,138,.18); color:var(--ok); border:1px solid rgba(75,208,138,.45); font-weight:600; }
  .mv-item .mv-meta { flex-shrink:0; font-size:11px; color:var(--dim); }
  .group-dup-badge { font-size:11px; padding:1px 7px; border-radius:999px; background:rgba(240,180,41,.14); color:var(--warn); border:1px solid rgba(240,180,41,.4); white-space:nowrap; }
  button.group-dup-badge { cursor:pointer; font-weight:500; transition:background .15s, border-color .15s; }
  button.group-dup-badge:hover { background:rgba(240,180,41,.28); border-color:rgba(240,180,41,.7); }
  .group-sim-badge { font-size:11px; padding:1px 7px; border-radius:999px; background:rgba(56,189,248,.14); color:#7dd3fc; border:1px solid rgba(56,189,248,.38); }
  .group-search-bar select { background:#1c222d; color:var(--text); border:1px solid var(--line); border-radius:8px; padding:6px 8px; font-size:12px; }
  #script-select-modal { gap:16px; }
  #script-select-modal .modal-box { margin:0; }
  .ss-preview-panel { width:380px; max-width:30vw; flex-shrink:0; background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:16px; box-shadow:0 12px 40px rgba(0,0,0,.5); max-height:90vh; overflow:auto; display:flex; flex-direction:column; }
  .ss-item { display:flex; flex-direction:column; gap:6px; padding:8px; border:1px solid var(--line); border-radius:10px; cursor:pointer; }
  .ss-item:hover { border-color: var(--ok); }
  .ss-item.active { border-color: var(--accent); background: rgba(91,140,255,0.10); box-shadow: 0 0 0 2px rgba(91,140,255,.40); }
  .ss-item video { width:100%; aspect-ratio:16/10; object-fit:cover; border-radius:6px; background:#0a0d12; }
  .ss-item .ss-info { flex:1; min-width:0; }
  .ss-item .ss-name { font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:12px; }
  .ss-item .ss-actions { display:flex; gap:6px; }
  .cmp-box { width:min(1440px, 95vw); max-width:95vw; max-height:94vh; overflow:auto; }
  .cmp-videos { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  .cmp-videos .panel { margin-bottom:0; }
  .cmp-bottom { display:grid; grid-template-columns:1.15fr 1fr; gap:12px; margin-top:10px; align-items:stretch; }
  .cmp-bottom .panel { margin-bottom:0; display:flex; flex-direction:column; }
  @media (max-width:860px) { .cmp-videos, .cmp-bottom { grid-template-columns:1fr; } }
  #cmp-axes { flex:1; display:flex; flex-direction:column; justify-content:center; gap:10px; margin-top:8px; }
  .cmp-axis { display:flex; align-items:center; gap:10px; margin:0; }
  .cmp-axis .lbl { width:32px; font-size:12px; color:#8a93a6; font-weight:600; }
  .cmp-axis .bar { flex:1; height:16px; background:#141920; border-radius:8px; overflow:hidden; margin:0; }
  .cmp-axis .fill { height:100%; width:50%; border-radius:8px; transition:width .08s; }

  #detail-modal { z-index: 110; }
  #preview-modal { z-index: 120; }
  #script-select-modal { z-index: 125; }
  #compare-modal { z-index: 126; }
  #history-modal { z-index: 127; }
  .hist-item { border:1px solid var(--line); border-radius:10px; padding:10px 12px; margin-bottom:8px; background:#10141c; display:flex; align-items:flex-start; justify-content:space-between; gap:12px; }
  .hist-item.cur { border-color:var(--ok); background:rgba(75,208,138,.08); }
  .hist-meta { flex:1; min-width:0; }
  .hist-files { font-size:12px; color:var(--dim); margin-top:4px; word-break:break-all; }
  .multi-bgm-badge { display:inline-block; font-size:10px; font-weight:600; padding:1px 6px; border-radius:999px; background:rgba(245,158,11,.16); color:#fbbf24; border:1px solid rgba(245,158,11,.42); margin-left:4px; vertical-align:middle; }
  .bgm-seg-list { display:flex; flex-direction:column; gap:6px; margin-top:8px; max-height:190px; overflow:auto; }
  .bgm-seg-row { display:flex; align-items:center; gap:8px; padding:6px 10px; border-radius:8px; background:#141a24; border:1px solid var(--line); font-size:12px; }
  .bgm-seg-time { font-variant-numeric:tabular-nums; color:#8ab4ff; font-weight:600; white-space:nowrap; }
  .bgm-seg-name { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .trim-bgm-bar { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-top:6px; padding:6px 8px; border-radius:8px; background:rgba(245,158,11,.08); border:1px solid rgba(245,158,11,.28); font-size:11px; }
  .trim-bgm-chip { display:inline-flex; align-items:center; gap:4px; padding:3px 8px; border-radius:999px; cursor:pointer; background:#182030; color:#e5ecff; border:1px solid rgba(138,180,255,.35); font-size:11px; transition:all .12s; }
  .trim-bgm-chip:hover { background:rgba(91,140,255,.22); border-color:#8ab4ff; }
  .trim-bgm-chip .t-rng { color:#fbbf24; font-variant-numeric:tabular-nums; font-weight:600; }
  .trim-tl-bgms { position:absolute; left:0; right:0; top:0; height:6px; pointer-events:none; z-index:3; }
  .trim-tl-bgm-mark { position:absolute; top:0; height:6px; border-radius:2px; opacity:.85; }
  .detail-box { width:min(920px, 94vw); }
  .detail-body { display:flex; gap:16px; align-items:flex-start; }
  .vid-hud-wrap { position:relative; width:100%; }
  .vid-hud-wrap > video { display:block; }
  .detail-thumb-wrap { width:320px; flex-shrink:0; }
  .detail-thumb { width:100%; max-height:240px; object-fit:contain; border-radius:10px; background:#000; flex-shrink:0; }
  .vid-time-pill { position:absolute; left:10px; bottom:10px; z-index:6; padding:2px 9px; border-radius:999px; background:rgba(0,0,0,.62); color:#f1f5f9; border:1px solid rgba(255,255,255,.14); font:12px/1.4 ui-monospace,Consolas,monospace; font-variant-numeric:tabular-nums; pointer-events:none; opacity:0; transition:opacity .18s ease; }
  .vid-time-pill.show { opacity:1; }
  .detail-info { flex:1; min-width:0; font-size:13px; display:grid; grid-template-columns:1fr 1fr; gap:0 18px; }
  .di-row { display:flex; gap:8px; padding:5px 0; border-bottom:1px dashed #1e2430; min-width:0; }
  .di-row span { color:var(--dim); flex-shrink:0; }
  .di-row b { font-weight:500; word-break:break-all; min-width:0; }
  .di-row.full { grid-column:1 / -1; }
  #script-panel { margin-top:14px; }
  .script-head { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
  .script-head .muted { font-size:12px; }
  .detail-actions { margin-top:14px; gap:8px; }
  .card .name { cursor:pointer; }
  .card .name:hover { color:#8fb0ff; text-decoration:underline; }
  #play-modal { z-index: 130; }
  .thumb-wrap { position:relative; }
  .thumb-wrap .thumb-media { width:100%; aspect-ratio:16/9; object-fit:cover; display:block; background:#0a0d12; border-radius:6px; }
  .skel-stage { position:relative; background:#000; border-radius:8px; overflow:hidden; margin:0 auto; }
  /* 测试页已移除 */
  .skel-ctrl { display:flex; align-items:center; gap:8px; padding:6px 2px; }
  .skel-stage video { width:100%; height:100%; object-fit:contain; display:block; max-height:none; }
  .skel-stage canvas { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; z-index:1; }
  .list-name { cursor:pointer; }
  .list-name:hover { color:#8fb0ff; text-decoration:underline; }

  /* 右下角任务加载指示器 + hover 浮窗 */
  .nav-badge { margin-left:auto; min-width:18px; height:18px; padding:0 5px; border-radius:999px; background:var(--accent); color:#fff; font-size:11px; font-weight:700; display:inline-flex; align-items:center; justify-content:center; }
  .nav-badge.hidden { display:none; }
  #task-spinner { position:fixed; right:16px; bottom:16px; width:44px; height:44px; z-index:10000; cursor:pointer; }
  #task-spinner.hidden { display:none; }
  .spinner-ring { width:44px; height:44px; border-radius:50%; border:4px solid rgba(91,140,255,0.22); border-top-color:var(--accent); animation:dcspin 0.8s linear infinite; }
  @keyframes dcspin { to { transform:rotate(360deg); } }
  .task-hover { position:absolute; right:56px; bottom:0; width:300px; background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px; box-shadow:0 10px 32px rgba(0,0,0,0.55); opacity:0; visibility:hidden; transform:translateY(6px); transition:opacity .16s, transform .16s, visibility .16s; pointer-events:none; z-index:10001; }
  #task-spinner:hover .task-hover { opacity:1; visibility:visible; transform:translateY(0); }
  .th-title { font-weight:600; margin-bottom:2px; font-size:13px; }
  .th-stage { font-size:12px; color:var(--dim); min-height:16px; word-break:break-all; }
  .th-bar { height:6px; background:var(--line); border-radius:3px; overflow:hidden; margin:8px 0 6px; }
  .th-bar > div { height:100%; background:var(--accent); border-radius:3px; width:0%; transition:width .25s; }
  .th-count { font-size:12px; color:var(--text); }
  .th-meta { font-size:11px; color:var(--dim); margin-top:3px; }

  /* 任务中心页 */
  .tasks-head { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; margin-bottom:6px; }
  .group-search-bar { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin:0 0 10px; }
  .group-search-bar input { flex:1; max-width:420px; min-width:200px; }
  .group-search-bar .hidden { display:none; }
  .music-id-bar { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin:0 0 14px; padding:8px 12px; border-radius:10px; border:1px solid var(--line); background:rgba(255,255,255,.025); }
  .music-id-bar select { background:#1c222d; color:var(--text); border:1px solid var(--line); border-radius:8px; padding:5px 8px; font-size:12px; }
  .music-id-bar input { width:165px; font-size:12px; padding:5px 8px; }
  .group-head-actions { display:flex; align-items:center; gap:6px; margin-left:auto; flex-shrink:0; }
  .group-id-status { font-size:12px; color:var(--dim); max-width:220px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .group-id-status.ok { color:var(--ok); }
  .group-id-status.warn { color:var(--warn); }
  .group-id-status.bad { color:var(--bad); }
  .group-named-dot { width:6px; height:6px; border-radius:50%; background:var(--ok); flex-shrink:0; opacity:.8; }
  .group-id-confirm { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin:8px 0 2px; padding:8px 10px; border-radius:8px; border:1px solid rgba(75,208,138,.4); background:rgba(75,208,138,.08); }
  .group-id-confirm .gic-label { font-size:11px; color:var(--ok); font-weight:600; white-space:nowrap; }
  .group-id-confirm .gic-input { flex:1; min-width:220px; max-width:420px; padding:5px 8px; font-size:13px; border-color:rgba(75,208,138,.45); }
  .group-id-confirm .gic-meta { font-size:11px; color:var(--dim); max-width:240px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .group-id-confirm .gic-apply { background:var(--ok); color:#0b1410; border:none; font-weight:600; }
  .group-id-confirm .gic-apply:hover { filter:brightness(1.08); }
  .group-id-confirm.miss { border-color:rgba(240,180,41,.4); background:rgba(240,180,41,.07); }
  .group-id-confirm.miss .gic-label { color:var(--warn); }
  .group-id-confirm.err { border-color:rgba(239,68,68,.42); background:rgba(239,68,68,.07); }
  .group-id-confirm.err .gic-label { color:var(--bad); }
  .gic-switch-wrap { display:inline-flex; align-items:center; gap:5px; flex-wrap:wrap; }
  .gic-retry-btn { font-size:11px; padding:3px 8px; }
  .music-id-review { margin:0 0 14px; border:1px solid rgba(91,140,255,.42); border-radius:10px; background:linear-gradient(180deg, rgba(91,140,255,.08), rgba(16,20,28,.92)); padding:10px 12px; }
  .music-id-review.hidden { display:none; }
  .mir-head { display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:8px; }
  .mir-title { font-weight:600; font-size:13px; color:#dbeafe; }
  .mir-list { max-height:260px; overflow-y:auto; display:flex; flex-direction:column; gap:6px; padding-right:4px; }
  .mir-row { display:flex; align-items:center; gap:8px; padding:6px 8px; border-radius:8px; background:rgba(255,255,255,.03); border:1px solid var(--line); }
  .mir-orig { font-size:12px; color:var(--dim); width:170px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; flex-shrink:0; }
  .mir-arrow { color:var(--accent); font-size:12px; flex-shrink:0; }
  .mir-name { flex:1; min-width:180px; padding:4px 8px; font-size:12px; }
  .mir-meta { font-size:11px; color:var(--dim); max-width:160px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; flex-shrink:0; }
  .mir-apply-btn { background:var(--ok); color:#0b1410; border:none; font-weight:600; }
  .member.search-hit { border-color:var(--accent); box-shadow:0 0 0 1px rgba(91,140,255,.55); background:rgba(91,140,255,.08); }
  .group.split-mode { border-color:rgba(240,180,41,.55); box-shadow:0 0 0 1px rgba(240,180,41,.25); }
  .group-split-bar { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin:8px 0 2px; padding:8px 10px; border-radius:8px; border:1px solid rgba(240,180,41,.45); background:rgba(240,180,41,.09); }
  .group-split-bar .gsb-label { font-size:12px; color:var(--warn); font-weight:600; white-space:nowrap; }
  .group-split-bar .gsb-input { flex:1; min-width:170px; max-width:280px; padding:4px 8px; font-size:12px; border-color:rgba(240,180,41,.42); }
  .group-split-bar .gsb-primary { background:var(--warn); color:#1a1304; border:none; font-weight:600; }
  .group-split-bar .gsb-primary:hover:not(:disabled) { filter:brightness(1.08); }
  .group-split-bar button:disabled { opacity:.42; cursor:not-allowed; }
  .group.split-mode .member { cursor:pointer; position:relative; border:1px solid rgba(255,255,255,.09); border-radius:8px; padding:4px; transition:border-color .15s, background .15s, box-shadow .15s; }
  .group.split-mode .member:hover { border-color:rgba(240,180,41,.6); background:rgba(240,180,41,.07); }
  .group.split-mode .member::after { content:""; position:absolute; top:8px; right:8px; width:18px; height:18px; border-radius:50%; border:2px solid rgba(255,255,255,.78); background:rgba(12,15,21,.7); box-sizing:border-box; pointer-events:none; }
  .group.split-mode .member.split-sel { border-color:var(--warn); background:rgba(240,180,41,.16); box-shadow:0 0 0 1px rgba(240,180,41,.5); }
  .group.split-mode .member.split-sel::after { content:"✓"; display:flex; align-items:center; justify-content:center; font-size:11px; font-weight:700; color:#1a1304; background:var(--warn); border-color:var(--warn); }
  .group-hit-badge { font-size:11px; padding:2px 7px; border-radius:999px; background:rgba(91,140,255,.18); color:#9bc0ff; border:1px solid rgba(91,140,255,.4); }
  .gic-log, .mir-log { flex-basis:100%; margin:6px 0 0; padding:8px 10px; border-radius:6px; background:#090c11; border:1px solid #1e2736; font:11px/1.55 monospace; color:#9eb0cc; white-space:pre-wrap; word-break:break-word; max-height:200px; overflow:auto; }
  .gic-alts, .mir-alts { flex-basis:100%; display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-top:4px; font-size:11px; color:var(--muted); }
  .gic-alt-chip, .mir-alt-chip { padding:2px 8px; border-radius:999px; border:1px solid rgba(110,168,254,.35); background:rgba(110,168,254,.1); color:#b8d4ff; font-size:11px; cursor:pointer; }
  .gic-alt-chip:hover, .mir-alt-chip:hover { background:rgba(110,168,254,.24); border-color:rgba(110,168,254,.7); }
  .music-id-log-panel { margin:8px 0 12px; padding:10px 12px; border-radius:10px; background:#0b0f16; border:1px solid var(--line); }
  .music-id-log-head { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:6px; font-size:12px; }
  .music-id-log-body { margin:0; padding:8px 10px; border-radius:6px; background:#070a0f; border:1px solid #1a2130; font:11px/1.55 monospace; color:#9eb0cc; white-space:pre-wrap; word-break:break-word; max-height:240px; overflow:auto; }
  .tasks-head h2 { margin:0; }
  .tasks-actions { display:flex; align-items:center; gap:6px; flex-wrap:wrap; }
  .task-filter-group { display:inline-flex; gap:4px; margin-right:6px; }
  .task-active-card { border:1px solid rgba(91,140,255,.45); border-radius:10px; padding:14px 16px; margin-bottom:14px; background:linear-gradient(180deg, rgba(91,140,255,.08), rgba(16,20,28,.9)); }
  .tac-head { display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:10px; }
  .tac-dot { width:9px; height:9px; border-radius:50%; background:var(--ok); box-shadow:0 0 8px rgba(75,208,138,.8); flex-shrink:0; animation:tacpulse 1.6s ease-in-out infinite; }
  .tac-dot.warn { background:var(--warn); box-shadow:0 0 8px rgba(240,180,41,.8); }
  @keyframes tacpulse { 0%,100% { opacity:1; transform:scale(1); } 50% { opacity:.45; transform:scale(.85); } }
  .tac-title { font-weight:600; font-size:14px; flex:1; min-width:160px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .tac-meta { font-size:12px; color:var(--dim); display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  .task-phases { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin:8px 0 10px; }
  .task-phase { font-size:11px; padding:3px 9px; border-radius:999px; border:1px solid var(--line); color:var(--dim); background:#11161f; }
  .task-phase.done { border-color:rgba(75,208,138,.45); color:var(--ok); background:rgba(75,208,138,.08); }
  .task-phase.running { border-color:rgba(91,140,255,.7); color:#fff; background:rgba(91,140,255,.24); font-weight:600; }
  .tac-bar { height:7px; background:#1c2330; border-radius:999px; overflow:hidden; margin:6px 0; }
  .tac-bar > div { height:100%; background:linear-gradient(90deg, var(--accent), #7fb0ff); border-radius:999px; transition:width .2s; }
  .tac-status-line { display:flex; align-items:center; justify-content:space-between; gap:10px; font-size:12px; color:var(--text); }
  .tac-stage-text { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; flex:1; }
  .tac-live-log { margin-top:10px; background:#090c11; border:1px solid #1c222e; border-radius:6px; padding:8px 10px; max-height:140px; overflow:auto; font:11px/1.55 monospace; white-space:pre-wrap; color:#9eb0cc; }
  .task-item { border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin-bottom:10px; background:var(--panel); }
  .task-item.is-running { border-color:rgba(91,140,255,.5); }
  .task-item.is-pending { border-color:rgba(240,180,41,.4); }
  .task-row { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .task-title { font-weight:600; max-width:420px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .task-row .grow { flex:1; min-width:120px; }
  .task-submeta { font-size:12px; color:var(--dim); display:flex; gap:10px; flex-wrap:wrap; margin-top:4px; }
  .badge.running { color:var(--warn); }
  .badge.pending { color:#7fb0ff; }
  .badge.bad { color:var(--bad); }
  .badge.dim { color:var(--dim); }
  .task-detail { margin-top:10px; border-top:1px dashed var(--line); padding-top:10px; }
  .task-detail.hidden { display:none; }
  .task-vid { display:flex; gap:8px; align-items:center; padding:3px 0; font-size:12px; }
  .task-vid .nm { flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .task-log { margin-top:10px; background:#0a0d12; border-radius:6px; padding:8px 10px; max-height:220px; overflow:auto; font:11px/1.5 monospace; white-space:pre-wrap; color:var(--dim); }

  /* OSR 设备控制页与全局状态指示 */
  .osr-dot { display:inline-block; width:8px; height:8px; border-radius:50%; background:#525c70; margin-left:6px; vertical-align:middle; transition:background .2s, box-shadow .2s; }
  .osr-dot.on { background:var(--ok); box-shadow:0 0 8px rgba(75,208,138,.8); }
  .osr-mini { margin:0 10px 8px; padding:7px 9px; border-radius:8px; background:#10141c; border:1px solid var(--line); display:flex; align-items:center; justify-content:space-between; gap:6px; font-size:12px; }
  .osr-mini-txt { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:var(--dim); cursor:pointer; flex:1; }
  .osr-mini-txt.on { color:var(--ok); }
  .btn-danger { background:rgba(255,107,107,.2); border:1px solid var(--bad); color:#ff8a8a; }
  .btn-danger:hover { background:var(--bad); color:#fff; }
  .osr-tabs { display:inline-flex; gap:6px; background:#0c0f15; padding:4px; border-radius:9px; border:1px solid var(--line); margin-bottom:12px; }
  .osr-tab { background:transparent; color:var(--dim); border:0; padding:6px 14px; border-radius:6px; font-size:13px; cursor:pointer; }
  .osr-tab.on { background:var(--accent); color:#fff; }
  .osr-grid { display:grid; grid-template-columns:1.15fr 1fr; gap:14px; }
  @media (max-width:980px) { .osr-grid { grid-template-columns:1fr; } }
  .osr-scan-list { margin-top:10px; display:flex; flex-direction:column; gap:6px; max-height:170px; overflow:auto; }
  .osr-scan-item { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:7px 10px; border-radius:8px; background:#0c0f15; border:1px solid var(--line); font-size:12px; cursor:pointer; }
  .osr-scan-item:hover { border-color:var(--accent); }
  .osr-scan-item.matched { border-color:rgba(75,208,138,.45); }
  .osr-axis-row { display:grid; grid-template-columns:76px 1fr 42px; align-items:center; gap:10px; margin:7px 0; font-size:13px; }
  .osr-axis-row input[type=range] { width:100%; accent-color:var(--accent); }
  .osr-axis-table { width:100%; border-collapse:collapse; font-size:12px; margin-top:8px; }
  .osr-axis-table th, .osr-axis-table td { padding:5px 6px; border-bottom:1px solid var(--line); }
  .osr-axis-table input[type=number] { width:56px; background:#0c0f15; color:var(--text); border:1px solid var(--line); border-radius:6px; padding:3px 5px; font-size:12px; }
  .osr-range-cell { display:flex; align-items:center; gap:4px; }
  .osr-range-bar { position:relative; width:54px; height:6px; border-radius:999px; background:#1c2330; overflow:hidden; flex:0 0 54px; }
  .osr-range-fill { position:absolute; top:0; bottom:0; background:linear-gradient(90deg, #4bd08a, #5b8cff); border-radius:999px; }
  .osr-preset-row { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-bottom:10px; }
  .osr-safety-pill { font-size:11px; padding:2px 8px; border-radius:999px; border:1px solid rgba(75,208,138,.45); background:rgba(75,208,138,.1); color:var(--ok); }
  .osr-safety-pill.warn { border-color:rgba(240,180,41,.5); background:rgba(240,180,41,.12); color:var(--warn); }
  .osr-log-box { background:#0a0d12; border:1px solid var(--line); border-radius:8px; padding:8px 10px; height:160px; overflow:auto; font:11px/1.5 ui-monospace,Consolas,monospace; white-space:pre-wrap; color:#9eb0cc; }
  .osr-sync-lbl { display:inline-flex; align-items:center; gap:5px; font-size:12px; color:var(--dim); background:#1c222d; border:1px solid var(--line); border-radius:6px; padding:3px 8px; cursor:pointer; user-select:none; white-space:nowrap; }
  .osr-sync-lbl.on { color:var(--ok); border-color:rgba(75,208,138,.45); }

  /* 独立播放页 & 外部播放页（共享沉浸式舞台与底部滑入隐藏控制坞） */
  #view-player.active, #view-extplayer.active { display:flex; flex-direction:column; position:fixed; top:var(--tb-h); left:220px; right:0; bottom:0; z-index:35; padding:12px 16px; background:var(--bg); gap:10px; }
  .player-layout { flex:1 1 auto; min-height:0; position:relative; overflow:hidden; }
  .player-main { height:100%; margin-right:364px; min-width:0; min-height:0; display:flex; flex-direction:column; gap:8px; }
  .player-layout.drawer-collapsed .player-main { margin-right:28px; }
  .player-head { display:flex; align-items:center; gap:8px; flex-wrap:wrap; background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:8px 12px; flex:0 0 auto; }
  .player-head-title { flex:1; min-width:120px; font-weight:600; font-size:14px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .drawer-seg { display:inline-flex; gap:2px; background:#0c0f15; padding:2px; border-radius:7px; border:1px solid var(--line); }
  .drawer-seg button { background:transparent; color:var(--dim); border:0; padding:3px 8px; border-radius:5px; font-size:11px; cursor:pointer; white-space:nowrap; }
  .drawer-seg button:hover { color:#fff; background:#1c222d; }
  .drawer-seg button.on { background:var(--accent); color:#fff; }
  .player-stage { flex:1 1 auto; min-height:0; background:#000; border:1px solid var(--line); border-radius:10px; overflow:hidden; position:relative; display:flex; align-items:center; justify-content:center; contain:layout style; }
  .vid-dock-stage { position:relative; overflow:hidden; background:#000; border-radius:8px; }
  .vid-dock-stage > video { display:block; cursor:pointer; }
  .player-stage:fullscreen, .vid-dock-stage:fullscreen { position:fixed !important; inset:0 !important; width:100vw !important; height:100vh !important; max-width:100vw !important; max-height:100vh !important; margin:0 !important; padding:0 !important; border:0 !important; border-radius:0 !important; background:#000 !important; contain:none !important; display:flex !important; align-items:center !important; justify-content:center !important; }
  .player-stage:fullscreen video, .vid-dock-stage:fullscreen > video { width:100% !important; height:100% !important; max-width:100% !important; max-height:100% !important; margin:0 !important; border-radius:0 !important; object-fit:contain !important; object-position:center center !important; }
  .player-stage::backdrop, .vid-dock-stage::backdrop { background:#000; }
  .player-stage .vid-hud-wrap { width:100%; height:100%; display:flex; align-items:center; justify-content:center; }
  .player-stage video { width:100%; height:100%; object-fit:contain; background:#000; display:block; cursor:pointer; }
  .player-empty { color:var(--dim); font-size:13px; text-align:center; padding:24px; position:absolute; inset:0; display:flex; align-items:center; justify-content:center; pointer-events:none; }
  .player-foot { position:absolute; left:10px; right:10px; bottom:10px; z-index:12; display:flex; flex-direction:column; gap:7px; background:rgba(13,17,24,.90); backdrop-filter:blur(10px); border:1px solid rgba(255,255,255,.14); border-radius:10px; padding:9px 12px; opacity:0; transform:translateY(14px); pointer-events:none; transition:opacity .18s ease, transform .18s ease; box-shadow:0 8px 28px rgba(0,0,0,.58); }
  .player-stage.dock-open > .player-foot, .vid-dock-stage.dock-open > .player-foot { opacity:1; transform:translateY(0); pointer-events:auto; }
  .player-foot.compact { left:6px; right:6px; bottom:6px; padding:6px 8px; gap:5px; border-radius:8px; }
  .player-foot.compact .p-time-txt { font-size:11px; min-width:36px; }
  .player-foot.compact .p-vol-slider { width:48px; }
  .detail-thumb-wrap .player-foot.compact .p-vol-slider { display:none; }
  .vid-dock-stage:fullscreen > .player-foot.compact { left:12px; right:12px; bottom:12px; padding:9px 12px; gap:7px; border-radius:10px; }
  .vid-dock-stage:fullscreen > .player-foot.compact .p-vol-slider { display:inline-block; width:74px; }
  .vid-dock-stage:fullscreen > .player-foot.compact .p-time-txt { font-size:12px; min-width:44px; }
  .p-seek-row { display:flex; align-items:center; gap:10px; user-select:none; }
  .p-time-txt { font:12px/1 ui-monospace,Consolas,monospace; color:#d7e0ef; min-width:44px; font-variant-numeric:tabular-nums; }
  .p-time-txt.r { text-align:right; color:var(--dim); }
  .p-seek-track { position:relative; flex:1; height:16px; display:flex; align-items:center; cursor:pointer; }
  .p-seek-rail { position:relative; width:100%; height:5px; border-radius:999px; background:rgba(255,255,255,.18); overflow:visible; transition:height .12s ease; }
  .p-seek-track:hover .p-seek-rail, .p-seek-track.dragging .p-seek-rail { height:7px; }
  .p-seek-fill { position:absolute; left:0; top:0; bottom:0; width:0%; border-radius:999px; background:linear-gradient(90deg, #5b8cff, #76a7ff); pointer-events:none; }
  .p-seek-thumb { position:absolute; top:50%; left:0%; width:13px; height:13px; border-radius:50%; background:#fff; border:2px solid var(--accent); transform:translate(-50%, -50%) scale(0.85); opacity:0; transition:opacity .12s ease, transform .12s ease; pointer-events:none; box-shadow:0 1px 6px rgba(0,0,0,.5); }
  .p-seek-track:hover .p-seek-thumb, .p-seek-track.dragging .p-seek-thumb { opacity:1; transform:translate(-50%, -50%) scale(1); }
  .p-seek-tip { position:absolute; bottom:18px; left:0; transform:translateX(-50%); padding:2px 6px; border-radius:5px; background:rgba(10,13,18,.94); border:1px solid rgba(255,255,255,.16); color:#fff; font:11px/1.3 ui-monospace,Consolas,monospace; pointer-events:none; opacity:0; white-space:nowrap; }
  .p-seek-tip.show { opacity:1; }
  .vid-scrub-hud { position:absolute; top:16px; left:50%; transform:translateX(-50%) translateY(-6px); z-index:20; padding:5px 12px; border-radius:999px; background:rgba(10,14,22,.88); border:1px solid rgba(91,140,255,.45); color:#eef3fb; font:12px/1.3 ui-monospace,Consolas,monospace; pointer-events:none; opacity:0; transition:opacity .12s ease, transform .12s ease; box-shadow:0 4px 16px rgba(0,0,0,.5); white-space:nowrap; font-variant-numeric:tabular-nums; }
  .vid-scrub-hud.show { opacity:1; transform:translateX(-50%) translateY(0); }
  .p-vol-wrap { display:inline-flex; align-items:center; gap:5px; }
  .p-vol-slider { width:68px; accent-color:var(--accent); cursor:pointer; }
  .player-ctrl-row { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .ext-add-bar { display:flex; gap:6px; flex-wrap:wrap; }
  .ext-add-bar button { flex:1; white-space:nowrap; }
  .pl-rm-btn { background:transparent; border:0; color:var(--dim); font-size:14px; line-height:1; padding:4px 6px; border-radius:5px; cursor:pointer; opacity:0; flex-shrink:0; }
  .pl-item:hover .pl-rm-btn { opacity:.85; }
  .pl-rm-btn:hover { color:#ff6b6b; background:rgba(255,107,107,.14); opacity:1; }
  .btn-warn-soft { background:rgba(240,180,41,.14); color:#f6c85f; border:1px solid rgba(240,180,41,.42); }
  .btn-warn-soft:hover { background:rgba(240,180,41,.24); color:#ffe08a; border-color:rgba(240,180,41,.7); }
  /* 播放页 / 外部播放页窗口态独立实时六轴条（紧贴舞台下方，无脚本自动隐藏，全屏态交由底部控制坞接管） */
  .player-win-axes { display:none; grid-template-columns:repeat(6, minmax(0, 1fr)); gap:6px; background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:5px 8px; flex:0 0 auto; contain:layout style; }
  .player-win-axes.has-axes { display:grid; }
  .player-win-axes .p-ax { padding:3px 6px; font-size:11px; }
  .player-win-axes .p-ax-top { margin-bottom:2px; }
  .player-win-axes .p-ax-bar { height:4px; }
  body.stage-fullscreen .player-win-axes { display:none !important; }
  @media (max-width:960px) { .player-win-axes { grid-template-columns:repeat(3, minmax(0, 1fr)); } }
  /* 全屏底部控制坞内的六轴实时进度条仅在全屏播放时显示，非全屏态隐藏 */
  .player-axes-strip { display:none; grid-template-columns:repeat(auto-fit, minmax(115px, 1fr)); gap:8px; }
  .player-stage:fullscreen .player-axes-strip.has-axes, .vid-dock-stage:fullscreen .player-axes-strip.has-axes { display:grid; }
  .p-ax { background:#0e1219; border:1px solid var(--line); border-radius:6px; padding:4px 7px; font-size:11px; contain:layout style; }
  .p-ax-top { display:flex; justify-content:space-between; color:var(--dim); margin-bottom:3px; font-variant-numeric:tabular-nums; }
  .p-ax-bar { height:5px; background:#1c222d; border-radius:3px; overflow:hidden; }
  .p-ax-fill { width:100%; height:100%; background:var(--accent); transform-origin:left center; transform:scaleX(0.5); will-change:transform; }
  .player-drawer { position:absolute; top:0; right:0; bottom:0; z-index:15; display:flex; align-items:stretch; contain:layout style; }
  .player-drawer-handle { width:22px; flex:0 0 22px; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:6px; margin-right:6px; }
  .player-drawer-handle button { width:22px; height:48px; padding:0; border-radius:6px; background:var(--panel); border:1px solid var(--line); color:var(--dim); font-size:11px; line-height:1; display:flex; align-items:center; justify-content:center; cursor:pointer; }
  .player-drawer-handle button:hover:not(:disabled) { background:#1e2636; color:#fff; border-color:var(--accent); }
  .player-drawer-handle button:disabled { opacity:.25; cursor:default; }
  .player-side { width:330px; min-width:0; min-height:0; display:flex; flex-direction:column; background:var(--panel); border:1px solid var(--line); border-radius:10px; overflow:hidden; contain:layout paint style; }
  .player-layout.drawer-wide .player-side { width:clamp(540px, calc((100vw - 260px) * 0.62), 880px); box-shadow:-14px 0 36px rgba(0,0,0,.62); border-color:#323c4e; }
  .player-layout.drawer-collapsed .player-drawer-handle { margin-right:0; }
  .player-layout.drawer-collapsed .player-side { display:none; }
  .player-side-head { padding:10px 10px 8px; border-bottom:1px solid var(--line); display:flex; flex-direction:column; gap:7px; flex:0 0 auto; }
  .player-group-bar { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:6px 8px; border-radius:7px; background:rgba(91,140,255,.14); border:1px solid rgba(91,140,255,.45); font-size:12px; }
  .player-group-lbl { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:#c8d9ff; font-weight:600; }
  .player-side-head input[type=text], .player-side-head select { background:#0c0f15; color:var(--text); border:1px solid var(--line); border-radius:7px; padding:5px 8px; font-size:12px; }
  .player-list { flex:1 1 auto; min-height:0; overflow-y:auto; padding:6px; position:relative; contain:strict; }
  .pl-spacer { position:relative; width:100%; }
  .pl-win { position:absolute; left:0; right:0; top:0; display:grid; gap:6px; will-change:transform; }
  .pl-item { height:54px; box-sizing:border-box; display:flex; align-items:center; gap:8px; padding:6px 7px; border-radius:8px; border:1px solid transparent; cursor:pointer; background:#11151e; overflow:hidden; }
  .pl-item:hover { border-color:#344056; background:#171d29; }
  .pl-item.active { border-color:var(--accent); background:rgba(91,140,255,.15); }
  .pl-idx { width:26px; text-align:right; font-size:11px; color:var(--dim); flex-shrink:0; font-variant-numeric:tabular-nums; }
  .pl-thumb { width:64px; height:36px; border-radius:5px; object-fit:cover; background:#090c11; flex-shrink:0; }
  .pl-info { flex:1; min-width:0; }
  .pl-name { font-size:12px; line-height:1.3; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .pl-meta { font-size:11px; color:var(--dim); margin-top:2px; display:flex; gap:6px; align-items:center; white-space:nowrap; overflow:hidden; }
  .pl-fs { color:var(--ok); }

  /* 独立菜单：骨盆随动（SR6 + PELVIS）可视化舞台 */
  .pelvis-top { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .pelvis-stage { position:relative; width:100%; height:min(68vh, 660px); min-height:420px; background:#071320; border:1px solid #1e334a; border-radius:12px; overflow:hidden; margin-top:10px; }
  .pelvis-stage video { width:100%; height:100%; object-fit:contain; display:block; background:#071320; }
  .pelvis-overlay { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; z-index:4; }
  .pelvis-hud-tl { position:absolute; top:12px; left:16px; z-index:6; font:600 13px/1.2 ui-monospace,Consolas,monospace; color:#c8e6ff; letter-spacing:.08em; text-shadow:0 1px 6px rgba(0,0,0,.85); pointer-events:none; }
  .pelvis-hud-tr { position:absolute; top:12px; right:16px; z-index:6; font:600 13px/1.2 ui-monospace,Consolas,monospace; color:#6ff7d0; letter-spacing:.06em; text-shadow:0 1px 6px rgba(0,0,0,.85); pointer-events:none; }
  .pelvis-sr6-pip { position:absolute; left:18px; bottom:52px; width:236px; height:216px; z-index:7; background:rgba(7,12,20,.92); border:1px solid rgba(99,179,237,.45); border-radius:10px; overflow:hidden; display:flex; flex-direction:column; box-shadow:0 10px 28px rgba(0,0,0,.65); }
  .pelvis-sr6-canvas { flex:1; width:100%; min-height:0; position:relative; }
  .pelvis-sr6-bar { flex:0 0 26px; background:linear-gradient(90deg, rgba(24,78,128,.9), rgba(14,34,58,.92)); border-top:1px solid rgba(99,179,237,.35); padding:0 10px; display:flex; align-items:center; justify-content:space-between; font:600 11px/1 ui-monospace,Consolas,monospace; color:#d8f1ff; }
  .pelvis-axes-strip { display:grid; grid-template-columns:repeat(6, 1fr); gap:8px; margin-top:10px; }
  @media (max-width:960px) { .pelvis-axes-strip { grid-template-columns:repeat(3, 1fr); } }
  .pelvis-param-grid { display:grid; grid-template-columns:repeat(4, minmax(150px, 1fr)); gap:10px; margin-top:10px; }
  @media (max-width:980px) { .pelvis-param-grid { grid-template-columns:repeat(2, 1fr); } }
  .pelvis-field label { display:block; font-size:12px; color:var(--dim); margin-bottom:4px; }
  .pelvis-field input[type=range] { width:100%; accent-color:#38bdf8; }
  .pelvis-prog { display:none; align-items:center; gap:10px; margin-top:10px; font-size:12px; color:#c8e6ff; }
  .pelvis-prog.on { display:flex; }
  .pelvis-prog-bar { flex:1; height:6px; border-radius:999px; background:#1c2536; overflow:hidden; }
  .pelvis-prog-fill { height:100%; width:0%; background:linear-gradient(90deg, #38bdf8, #4bd08a); transition:width .2s; }

  /* 独立菜单：文件管理系统（三栏：虚拟/真实目录树 + 文件工作区 + 资产检查器） */
  #view-files.active { display:flex; flex-direction:column; position:fixed; top:var(--tb-h); left:220px; right:0; bottom:0; z-index:36; background:var(--bg); overflow:hidden; }
  .fm-topbar { flex:0 0 auto; display:flex; align-items:center; gap:8px; flex-wrap:wrap; padding:10px 14px; border-bottom:1px solid var(--line); background:var(--panel); }
  .fm-crumb { font-weight:700; font-size:13px; color:#f1f5f9; white-space:nowrap; max-width:340px; overflow:hidden; text-overflow:ellipsis; }
  .fm-stats { display:inline-flex; gap:6px; align-items:center; flex-wrap:wrap; }
  .fm-stat-pill { font-size:11px; padding:2px 8px; border-radius:999px; background:#0c0f15; border:1px solid var(--line); color:var(--dim); font-variant-numeric:tabular-nums; }
  .fm-stat-pill.warn { color:#fbbf24; border-color:rgba(245,158,11,.45); background:rgba(245,158,11,.10); }
  .fm-stat-pill.bad { color:#f87171; border-color:rgba(239,68,68,.45); background:rgba(239,68,68,.12); }
  .fm-topbar input[type=text], .fm-topbar select { background:#0c0f15; color:var(--text); border:1px solid var(--line); border-radius:7px; padding:5px 9px; font-size:12px; }
  .fm-body { flex:1 1 auto; min-height:0; display:flex; overflow:hidden; }

  /* 左栏：目录树 */
  .fm-tree { width:256px; flex:0 0 256px; border-right:1px solid var(--line); background:#0d1018; overflow-y:auto; padding:10px 8px 18px; display:flex; flex-direction:column; gap:12px; }
  .fm-sec-head { display:flex; align-items:center; justify-content:space-between; padding:0 6px 4px; font-size:11px; font-weight:700; color:var(--dim); letter-spacing:.04em; text-transform:uppercase; }
  .fm-sec-head button { padding:2px 6px; font-size:11px; border-radius:5px; }
  .fm-tree-list { display:flex; flex-direction:column; gap:2px; }
  .fm-node { display:flex; align-items:center; gap:6px; padding:6px 8px; border-radius:7px; cursor:pointer; font-size:12px; color:#cbd5e1; border:1px solid transparent; user-select:none; position:relative; }
  .fm-node:hover { background:#151b28; color:#fff; }
  .fm-node.active { background:rgba(91,140,255,.18); border-color:rgba(91,140,255,.5); color:#fff; font-weight:600; }
  .fm-node.drag-over { background:rgba(75,208,138,.22); border-color:#4bd08a; color:#fff; }
  .fm-node-name { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .fm-node-cnt { font-size:11px; color:var(--dim); font-variant-numeric:tabular-nums; flex-shrink:0; }
  .fm-node-acts { display:none; gap:2px; flex-shrink:0; }
  .fm-node:hover .fm-node-acts { display:inline-flex; }
  .fm-node:hover .fm-node-cnt { display:none; }
  .fm-ico-btn { background:#1b2232; border:1px solid var(--line); color:#cbd5e1; padding:1px 5px; border-radius:4px; font-size:11px; line-height:1.3; cursor:pointer; }
  .fm-ico-btn:hover { background:var(--accent); color:#fff; border-color:var(--accent); }
  .fm-ico-btn.bad:hover { background:#e55353; border-color:#e55353; }

  /* 中栏：文件工作区 */
  .fm-center { flex:1 1 auto; min-width:0; display:flex; flex-direction:column; overflow:hidden; background:var(--bg); }
  .fm-batch { display:none; align-items:center; gap:7px; flex-wrap:wrap; padding:7px 14px; background:rgba(91,140,255,.12); border-bottom:1px solid rgba(91,140,255,.35); font-size:12px; flex:0 0 auto; }
  .fm-batch.show { display:flex; }
  .fm-list-wrap { flex:1 1 auto; min-height:0; overflow-y:auto; padding:10px 12px 24px; }
  .fm-table { width:100%; border-collapse:separate; border-spacing:0 4px; }
  .fm-table th { text-align:left; font-size:11px; font-weight:600; color:var(--dim); padding:4px 8px; border-bottom:1px solid var(--line); position:sticky; top:0; background:var(--bg); z-index:2; }
  .fm-row { background:var(--panel); cursor:pointer; transition:background .12s; }
  .fm-row td { padding:6px 8px; font-size:12px; vertical-align:middle; border-top:1px solid transparent; border-bottom:1px solid transparent; }
  .fm-row td:first-child { border-left:1px solid transparent; border-radius:7px 0 0 7px; }
  .fm-row td:last-child { border-right:1px solid transparent; border-radius:0 7px 7px 0; }
  .fm-row:hover { background:#171d2a; }
  .fm-row.selected td { background:rgba(91,140,255,.14); border-top-color:rgba(91,140,255,.45); border-bottom-color:rgba(91,140,255,.45); }
  .fm-row.selected td:first-child { border-left-color:rgba(91,140,255,.45); }
  .fm-row.selected td:last-child { border-right-color:rgba(91,140,255,.45); }
  .fm-row.missing td { opacity:.78; }
  .fm-thumb { width:56px; height:32px; border-radius:5px; object-fit:cover; background:#090c11; display:block; }
  .fm-fname { font-weight:600; color:#f1f5f9; max-width:300px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .fm-fdir { font-size:11px; color:var(--dim); max-width:280px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; margin-top:2px; }
  .fm-tags { display:inline-flex; gap:4px; flex-wrap:wrap; margin-top:3px; }
  .fm-tag { font-size:10px; padding:1px 5px; border-radius:4px; background:#1c2434; color:#93c5fd; border:1px solid rgba(91,140,255,.32); }
  .fm-tag.ax { background:rgba(75,208,138,.12); color:#6ee7b7; border-color:rgba(75,208,138,.35); font-family:ui-monospace,Consolas,monospace; }
  .fm-tag.miss { background:rgba(239,68,68,.18); color:#fca5a5; border-color:rgba(239,68,68,.45); }
  .fm-tag.cache { background:rgba(245,158,11,.12); color:#fcd34d; border-color:rgba(245,158,11,.35); }
  .fm-quick { display:inline-flex; gap:4px; white-space:nowrap; }
  .fm-quick button { padding:3px 6px; font-size:11px; border-radius:5px; }

  .fm-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(210px, 1fr)); gap:10px; }
  .fm-card { background:var(--panel); border:1px solid var(--line); border-radius:9px; overflow:hidden; cursor:pointer; display:flex; flex-direction:column; transition:border-color .15s, background .15s; }
  .fm-card:hover { border-color:#3a4660; background:#171d2a; }
  .fm-card.selected { border-color:var(--accent); box-shadow:0 0 0 1px rgba(91,140,255,.4); }
  .fm-card-img { position:relative; aspect-ratio:16/9; background:#090c11; overflow:hidden; }
  .fm-card-img img { width:100%; height:100%; object-fit:cover; display:block; }
  .fm-card-chk { position:absolute; top:6px; left:6px; z-index:2; width:15px; height:15px; }
  .fm-card-body { padding:8px 9px; display:flex; flex-direction:column; gap:5px; }

  /* 右栏：单文件资产检查器 */
  .fm-inspector { width:344px; flex:0 0 344px; border-left:1px solid var(--line); background:#0f131c; overflow-y:auto; padding:12px 13px 22px; display:flex; flex-direction:column; gap:12px; }
  .fm-inspector.collapsed { display:none; }
  @media (max-width: 1220px) {
    .fm-tree { width:215px; flex:0 0 215px; }
    .fm-inspector { width:290px; flex:0 0 290px; }
  }
  .fm-prompt-box { width:min(440px, 92vw); background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px 18px; display:flex; flex-direction:column; gap:10px; box-shadow:0 20px 52px rgba(0,0,0,.65); }
  .fm-prompt-box input[type=text] { width:100%; background:#0c0f15; color:var(--text); border:1px solid var(--line); border-radius:8px; padding:8px 10px; font-size:13px; }
  .fm-prompt-box input[type=text]:focus { outline:1px solid var(--accent); border-color:var(--accent); }
  .fm-insp-empty { color:var(--dim); font-size:12px; text-align:center; padding:48px 16px; line-height:1.7; }
  .fm-insp-sec { background:#131824; border:1px solid var(--line); border-radius:9px; padding:10px 11px; display:flex; flex-direction:column; gap:8px; }
  .fm-insp-title { display:flex; align-items:center; justify-content:space-between; font-size:12px; font-weight:700; color:#e2e8f0; }
  .fm-insp-kv { display:grid; grid-template-columns:68px 1fr; gap:4px 8px; font-size:11px; color:var(--dim); }
  .fm-insp-kv b { color:var(--text); font-weight:500; word-break:break-all; }
  .fm-insp-list { display:flex; flex-direction:column; gap:5px; }
  .fm-asset-row { display:flex; align-items:center; justify-content:space-between; gap:6px; padding:5px 7px; border-radius:6px; background:#0c0f15; border:1px solid #1c2230; font-size:11px; }
  .fm-asset-name { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:#e2e8f0; }
  .fm-asset-sz { color:var(--dim); font-variant-numeric:tabular-nums; flex-shrink:0; }
  .fm-vf-checks { display:flex; flex-wrap:wrap; gap:6px; }
  .fm-vf-chip { display:inline-flex; align-items:center; gap:4px; padding:3px 8px; border-radius:999px; font-size:11px; background:#0c0f15; border:1px solid var(--line); color:var(--dim); cursor:pointer; user-select:none; }
  .fm-vf-chip.on { background:rgba(91,140,255,.2); border-color:var(--accent); color:#dbeafe; }

  /* ---- 视频压缩（集成修复版 VideoShrink） ---- */
  .shrink-head { display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; margin-bottom:12px; }
  .shrink-chip { display:inline-flex; align-items:center; gap:6px; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; background:rgba(75,208,138,.14); color:var(--ok); border:1px solid rgba(75,208,138,.38); }
  .shrink-chip.warn { background:rgba(240,180,41,.14); color:var(--warn); border-color:rgba(240,180,41,.4); }
  .shrink-layout { display:grid; grid-template-columns:minmax(0, 1.55fr) minmax(320px, 0.95fr); gap:14px; align-items:start; }
  @media (max-width: 1080px) { .shrink-layout { grid-template-columns:1fr; } }
  .shrink-table-wrap { max-height:calc(100vh - 280px); min-height:280px; overflow:auto; border:1px solid var(--line); border-radius:10px; background:#0d1118; }
  .shrink-table { width:100%; border-collapse:collapse; font-size:12px; }
  .shrink-table th { position:sticky; top:0; background:#141a24; color:var(--dim); font-weight:600; text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); white-space:nowrap; z-index:2; }
  .shrink-table td { padding:8px 10px; border-bottom:1px solid rgba(255,255,255,.04); vertical-align:middle; }
  .shrink-table tr:hover td { background:rgba(255,255,255,.025); }
  .shrink-fname { font-weight:500; color:var(--text); max-width:260px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .shrink-fsub { font-size:11px; color:var(--dim); margin-top:2px; }
  .shrink-tag { display:inline-block; font-size:10px; padding:1px 5px; border-radius:4px; background:rgba(91,140,255,.16); color:#9bc0ff; margin-left:4px; }
  .shrink-tag.hdr { background:rgba(240,180,41,.18); color:var(--warn); }
  .shrink-tag.small-warn { background:rgba(240,180,41,.14); color:var(--warn); }
  .shrink-tag.ok { background:rgba(75,208,138,.16); color:var(--ok); }
  .shrink-tag.bad { background:rgba(239,68,68,.16); color:var(--bad); }
  .shrink-row-acts { display:flex; align-items:center; gap:5px; flex-wrap:wrap; margin-top:5px; }
  .shrink-row-acts button { font-size:11px; padding:2px 7px; }
  .shrink-row-acts .sra-rep { background:rgba(75,208,138,.18); color:var(--ok); border:1px solid rgba(75,208,138,.45); font-weight:600; }
  .shrink-row-acts .sra-rep:hover { background:rgba(75,208,138,.3); }
  .shrink-safe-card { padding:10px 12px; border-radius:9px; background:rgba(75,208,138,.07); border:1px solid rgba(75,208,138,.32); font-size:12px; line-height:1.55; color:#cdeee0; }
  .shrink-safe-card b { color:var(--ok); }
  .shrink-pbar { width:110px; height:6px; border-radius:999px; background:#1c2330; overflow:hidden; margin-top:4px; }
  .shrink-pbar > i { display:block; height:100%; width:0%; background:linear-gradient(90deg, var(--accent), var(--ok)); transition:width .2s; }
  .shrink-opt-group { display:flex; flex-direction:column; gap:10px; }
  .shrink-field { display:flex; flex-direction:column; gap:4px; }
  .shrink-field label { font-size:12px; color:var(--dim); }
  .shrink-field select, .shrink-field input[type="text"] { background:#0c0f15; color:var(--text); border:1px solid var(--line); border-radius:8px; padding:7px 9px; font-size:13px; }
  .shrink-checks { display:flex; flex-direction:column; gap:7px; padding:10px 12px; border-radius:9px; background:#0d1118; border:1px solid var(--line); }
  .shrink-checks label { display:flex; align-items:center; gap:8px; font-size:12px; color:var(--text); cursor:pointer; }
  .shrink-checks label.danger { color:#fca5a5; }
  .shrink-summary { display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; padding:10px 12px; border-radius:10px; background:linear-gradient(180deg, rgba(91,140,255,.08), rgba(16,20,28,.9)); border:1px solid rgba(91,140,255,.32); }
  .shrink-stat-k { font-size:11px; color:var(--dim); }
  .shrink-stat-v { font-size:15px; font-weight:700; color:var(--text); margin-top:2px; font-variant-numeric:tabular-nums; }
  .shrink-stat-v.ok { color:var(--ok); }
  .shrink-lib-list { overflow:auto; flex:1; border:1px solid var(--line); border-radius:8px; background:#0c0f15; }
  .shrink-lib-row { display:flex; align-items:center; gap:10px; padding:7px 10px; border-bottom:1px solid rgba(255,255,255,.04); cursor:pointer; font-size:12px; }
  .shrink-lib-row:hover { background:rgba(91,140,255,.08); }
  .shrink-lib-row .slr-name { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .shrink-lib-row .slr-meta { color:var(--dim); font-size:11px; white-space:nowrap; font-variant-numeric:tabular-nums; }
  /* 视频裁剪页面（全宽可视化缩略图时间轴 + 外置选框手柄 + 顶部独立游标 + 多轴波形同步） */
  .trim-stage { display:flex; flex-direction:column; gap:10px; }
  .trim-player-box { background:#070a0f; border:1px solid var(--line); border-radius:10px; overflow:hidden; position:relative; }
  .trim-player-box video { width:100%; max-height:360px; display:block; background:#000; object-fit:contain; }
  .trim-player-empty { height:210px; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:8px; color:var(--dim); font-size:13px; padding:16px; text-align:center; }
  .trim-tl-outer { background:#0c0f15; border:1px solid var(--line); border-radius:10px; padding:8px 10px 10px; user-select:none; -webkit-user-select:none; }
  .trim-tl-scroll { overflow-x:auto; overflow-y:hidden; position:relative; padding-bottom:4px; }
  .trim-tl-inner { position:relative; min-width:100%; padding:0 18px; }
  .trim-tl-stage-col { position:relative; width:100%; }
  .trim-tl-ruler { position:relative; height:26px; font-size:10px; color:var(--dim); font-variant-numeric:tabular-nums; border-bottom:1px solid rgba(255,255,255,.08); cursor:pointer; }
  .trim-tl-tick { position:absolute; top:4px; bottom:0; border-left:1px solid rgba(255,255,255,.15); padding-left:4px; line-height:20px; pointer-events:none; white-space:nowrap; }
  .trim-tl-tracks-wrap { position:relative; margin-top:4px; }
  .trim-tl-track { position:relative; height:72px; border-radius:6px 6px 0 0; overflow:hidden; background:#111622; cursor:pointer; }
  .trim-tl-strip { position:absolute; inset:0; width:100%; height:100%; object-fit:fill; display:block; pointer-events:none; opacity:.92; }
  .trim-tl-kfs { position:absolute; left:0; right:0; bottom:0; height:10px; pointer-events:none; z-index:2; }
  .trim-tl-kf { position:absolute; bottom:0; width:2px; height:8px; background:rgba(255,196,77,.78); transform:translateX(-1px); border-radius:1px 1px 0 0; }
  /* 同步多轴 Funscript 波形轨道（与缩略图条 1:1 对齐同缩放） */
  .trim-tl-axis-wrap { position:relative; height:68px; background:#090d14; border-top:1px solid rgba(255,255,255,.08); border-radius:0 0 6px 6px; overflow:hidden; cursor:pointer; }
  .trim-tl-axis-wrap.empty { height:24px; display:flex; align-items:center; justify-content:center; color:var(--dim); font-size:11px; }
  .trim-tl-axis-wrap canvas { width:100%; height:100%; display:block; pointer-events:none; }
  .trim-axis-legend { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-top:6px; font-size:11px; }
  .trim-axis-chip { display:inline-flex; align-items:center; gap:5px; padding:2px 8px; border-radius:999px; background:#141a26; border:1px solid var(--line); color:var(--text); cursor:pointer; opacity:.45; transition:opacity .12s, border-color .12s; }
  .trim-axis-chip.on { opacity:1; border-color:rgba(255,255,255,.22); }
  .trim-axis-dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
  /* 遮罩与选区框：左右手柄严格在保留区间外侧，内边界线即为精确切点 */
  .trim-tl-mask { position:absolute; top:0; bottom:0; background:rgba(5,8,14,.74); pointer-events:none; z-index:4; }
  .trim-tl-box { position:absolute; top:0; bottom:0; z-index:6; border:2px solid #4fa3ff; box-shadow:0 0 12px rgba(79,163,255,.24); background:transparent; pointer-events:none; }
  .trim-box-move-bar { position:absolute; top:-2px; left:6px; right:6px; height:12px; background:rgba(79,163,255,.26); border-radius:0 0 4px 4px; cursor:grab; pointer-events:auto; display:flex; align-items:center; justify-content:center; font-size:9px; color:rgba(225,240,255,.88); letter-spacing:1px; transition:background .12s; }
  .trim-box-move-bar:hover { background:rgba(79,163,255,.48); }
  .trim-box-move-bar:active { cursor:grabbing; }
  .trim-tl-handle { position:absolute; top:-2px; bottom:-2px; width:16px; background:#2b79d8; color:#fff; display:flex; align-items:center; justify-content:center; cursor:ew-resize; z-index:9; font-size:11px; font-weight:700; pointer-events:auto; box-shadow:0 0 8px rgba(0,0,0,.6); transition:background .12s; }
  .trim-tl-handle:hover, .trim-tl-handle.dragging { background:#55a6ff; }
  .trim-tl-handle.left { left:-16px; border-radius:6px 0 0 6px; border-right:2px solid #9ad0ff; }
  .trim-tl-handle.right { right:-16px; border-radius:0 6px 6px 0; border-left:2px solid #9ad0ff; }
  .trim-tl-handle.left::after { content:"◂"; font-size:12px; }
  .trim-tl-handle.right::after { content:"▸"; font-size:12px; }
  .trim-tl-tip { position:absolute; top:-26px; transform:translateX(-50%); background:rgba(11,14,20,.96); color:#fff; border:1px solid #5b8cff; border-radius:5px; padding:1px 7px; font-size:11px; font-variant-numeric:tabular-nums; pointer-events:none; z-index:35; white-space:nowrap; display:none; }
  /* 独立红色播放游标：顶部标尺可自由拖拽大帽 + 细虚线贯穿轨道，永不被蓝框手柄遮挡 */
  .trim-tl-head-cap { position:absolute; top:2px; transform:translateX(-50%); width:18px; height:22px; z-index:30; cursor:ew-resize; pointer-events:auto; display:flex; align-items:flex-start; justify-content:center; }
  .trim-tl-head-cap::before { content:""; display:block; width:14px; height:14px; background:#ff5c5c; border:1.5px solid #ffd4d4; border-radius:3px 3px 0 0; clip-path:polygon(0 0, 100% 0, 100% 62%, 50% 100%, 0 62%); box-shadow:0 2px 8px rgba(255,92,92,.65); }
  .trim-tl-head-cap:hover::before, .trim-tl-head-cap.dragging::before { background:#ff7b7b; transform:scale(1.1); }
  .trim-tl-head-line { position:absolute; top:0; bottom:0; width:0; border-left:1.5px dashed rgba(255,107,107,.92); z-index:8; pointer-events:none; transform:translateX(-0.75px); }
  .trim-transport { display:flex; align-items:center; gap:6px; flex-wrap:wrap; font-size:12px; font-variant-numeric:tabular-nums; }
  .trim-range-pill { display:inline-flex; align-items:center; gap:8px; padding:4px 10px; border-radius:8px; background:rgba(91,140,255,.13); border:1px solid rgba(91,140,255,.35); color:#dce8ff; font-size:12px; font-variant-numeric:tabular-nums; }
  .trim-bottom-layout { display:grid; grid-template-columns:1.25fr 1fr; gap:14px; align-items:start; }
  @media (max-width:1180px) { .trim-bottom-layout { grid-template-columns:1fr; } }
  .trim-num-row { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  .trim-num-row input { background:#0c0f15; border:1px solid var(--line); color:var(--text); border-radius:8px; padding:7px 10px; font-size:13px; width:100%; font-family:ui-monospace,Consolas,monospace; font-variant-numeric:tabular-nums; }
  .trim-num-row input:focus { outline:1px solid var(--accent); }
  .trim-outmode { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
  .trim-outmode label { display:flex; flex-direction:column; gap:2px; padding:8px 10px; border-radius:8px; border:1px solid var(--line); background:#0c0f15; cursor:pointer; font-size:12px; transition:border-color .15s, background .15s; }
  .trim-outmode label.on { border-color:var(--accent); background:rgba(91,140,255,.14); }
  .trim-outmode input { display:none; }
  .trim-row-active { background:rgba(91,140,255,.12) !important; }
  .trim-bak-badge { display:inline-block; font-size:10px; padding:1px 6px; border-radius:999px; background:rgba(255,180,84,.15); color:var(--warn); border:1px solid rgba(255,180,84,.35); margin-left:4px; }
  .trim-fs-badge { display:inline-block; font-size:10px; padding:1px 6px; border-radius:999px; background:rgba(91,140,255,.15); color:#8ab4ff; border:1px solid rgba(91,140,255,.35); margin-left:4px; }
</style>
</head>
<body>
<div id="win-titlebar">
  <div class="wtb-drag" id="wtb-drag">
    <span class="wtb-dot"></span>
    <span class="wtb-title">DanceCluster</span>
    <span class="wtb-sub">· 舞蹈视频自动分组 &amp; 6轴骨盆随动</span>
  </div>
  <div class="wtb-controls">
    <button type="button" class="wtb-btn fs" id="wtb-fs" title="真全屏 (F11)">
      <svg viewBox="0 0 16 16"><path d="M2 6V2h4M14 6V2h-4M2 10v4h4M14 10v4h-4"/></svg>
    </button>
    <button type="button" class="wtb-btn" id="wtb-min" title="最小化">
      <svg viewBox="0 0 16 16"><path d="M3 8.5h10"/></svg>
    </button>
    <button type="button" class="wtb-btn" id="wtb-max" title="最大化 / 还原">
      <svg id="wtb-max-ico" viewBox="0 0 16 16"><rect x="3" y="3" width="10" height="10" rx="1"/></svg>
    </button>
    <button type="button" class="wtb-btn close" id="wtb-close" title="最小化到托盘 / 关闭">
      <svg viewBox="0 0 16 16"><path d="M3.5 3.5l9 9M12.5 3.5l-9 9"/></svg>
    </button>
  </div>
</div>
<div id="win-fs-hover">
  <div class="win-fs-pill">
    <span>真全屏模式（按 F11 或 Esc 退出）</span>
    <button type="button" id="wtb-exit-fs">✕ 退出全屏</button>
  </div>
</div>
<div id="win-resize-handles">
  <div class="w-rsz w-rsz-t" data-edge="t"></div>
  <div class="w-rsz w-rsz-b" data-edge="b"></div>
  <div class="w-rsz w-rsz-l" data-edge="l"></div>
  <div class="w-rsz w-rsz-r" data-edge="r"></div>
  <div class="w-rsz w-rsz-tl" data-edge="tl"></div>
  <div class="w-rsz w-rsz-tr" data-edge="tr"></div>
  <div class="w-rsz w-rsz-bl" data-edge="bl"></div>
  <div class="w-rsz w-rsz-br" data-edge="br"></div>
</div>
<div class="app">
  <aside>
    <div class="brand">DanceCluster<small>舞蹈视频自动分组</small></div>
    <nav>
      <button class="nav active" data-view="library"><span class="n">▤</span>原文件</button>
      <button class="nav" data-view="files"><span class="n">📁</span>文件管理</button>
      <button class="nav" data-view="player"><span class="n">▶</span>播放</button>
      <button class="nav" data-view="extplayer"><span class="n">📂</span>外部播放</button>
      <button class="nav" data-view="music"><span class="n">♪</span>音频分组</button>
      <button class="nav" data-view="dance" id="nav-dance" style="display:none"><span class="n">✣</span>动作分组</button>
      <button class="nav" data-view="tasks"><span class="n">📋</span>任务<span class="nav-badge hidden" id="tasks-nav-badge"></span></button>
      <button class="nav" data-view="funscript"><span class="n">✎</span>脚本编辑器</button>
      <button class="nav" data-view="pelvis"><span class="n">🦴</span>骨盆随动</button>
      <button class="nav" data-view="shrink"><span class="n">🗜</span>视频压缩</button>
      <button class="nav" data-view="trim"><span class="n">✂</span>视频裁剪</button>
      <button class="nav" data-view="osr"><span class="n">🔌</span>OSR 设备<span class="osr-dot" id="osr-nav-dot"></span></button>
    </nav>
    <div class="foot">
      <div class="osr-mini" id="osr-mini-bar">
        <span class="osr-mini-txt" id="osr-mini-txt" title="点击进入 OSR 设备控制">OSR：未连接</span>
        <button id="osr-mini-estop" class="btn-danger small" style="display:none;padding:2px 7px;font-size:11px">急停</button>
      </div>
      <div style="padding:0 10px 8px;display:flex;gap:6px">
        <button id="anim-btn" class="ghost small" style="flex:1">缩略图：动图</button>
        <button id="btn-fullscreen" class="ghost small" title="切换窗口真全屏 (F11 / Esc退出)" style="white-space:nowrap">⛶ 全屏</button>
      </div>
      <button id="btn-settings">⚙ 设置</button>
    </div>
  </aside>

  <main>
    <!-- 设置 -->
    <div class="view" id="view-settings">
      <div class="settings-layout">
        <div class="settings-nav" id="settings-nav">
          <div class="settings-nav-title">设置分类</div>
          <button type="button" class="settings-tab active" data-stab="general">📁 缓存目录</button>
          <button type="button" class="settings-tab" data-stab="ui">🎛 界面与菜单</button>
          <button type="button" class="settings-tab" data-stab="music-id">🎵 联网识曲</button>
          <button type="button" class="settings-tab danger" data-stab="danger">⚠️ 数据管理</button>
        </div>
        <div class="settings-content">
          <!-- 分类 1：缓存目录 -->
          <div class="settings-pane panel active" data-spane="general">
            <h2>缓存目录</h2>
            <p class="sub">缓存目录用于存放数据库和中间文件，<b>必须设置</b>。</p>
            <div class="row">
              <div id="cache-dir" class="path-box">未选择缓存目录</div>
              <button id="btn-pick-cache" class="ghost">选择…</button>
              <button id="btn-default-cache" class="ghost">使用默认目录</button>
              <button id="btn-save-cache">保存并启用</button>
            </div>
            <p class="muted" id="cache-hint"></p>
          </div>

          <!-- 分类 2：界面与菜单 -->
          <div class="settings-pane panel" data-spane="ui">
            <h2>界面与菜单</h2>
            <p class="sub">自定义左侧导航栏与页面显示选项。</p>
            <div class="row" style="justify-content:space-between; flex-wrap:wrap; padding:8px 0;">
              <label style="display:inline-flex; align-items:center; gap:8px; cursor:pointer; font-size:13px; color:var(--text);">
                <input type="checkbox" id="opt-show-dance-nav" />
                <span>显示「动作分组」菜单</span>
              </label>
              <span class="muted" style="font-size:12px">默认隐藏；开启后左侧导航栏显示「动作分组」入口</span>
            </div>
          </div>

          <!-- 分类 3：联网识曲 -->
          <div class="settings-pane" data-spane="music-id">
            <div class="panel" id="acr-settings-section">
              <h2 style="font-size:16px">🎵 ACRCloud 凭据</h2>
              <p class="sub" style="margin-bottom:10px">请填写 ACRCloud 控制台「音频及视频识别」项目内的 Host / Access Key / Access Secret。</p>
              <div class="row" style="margin-top:8px">
                <label for="acr-host" style="width:100px; flex-shrink:0; font-size:12px; color:var(--dim)">Host</label>
                <input type="text" id="acr-host" placeholder="例如 identify-cn-north-1.acrcloud.cn" style="flex:1" autocomplete="off">
              </div>
              <div class="row" style="margin-top:8px">
                <label for="acr-ak" style="width:100px; flex-shrink:0; font-size:12px; color:var(--dim)">Access Key</label>
                <input type="text" id="acr-ak" placeholder="项目的 Access Key" style="flex:1" autocomplete="off">
              </div>
              <div class="row" style="margin-top:8px">
                <label for="acr-sk" style="width:100px; flex-shrink:0; font-size:12px; color:var(--dim)">Access Secret</label>
                <input type="password" id="acr-sk" placeholder="项目的 Access Secret" style="flex:1" autocomplete="off">
                <label class="muted" style="font-size:12px; cursor:pointer; white-space:nowrap"><input type="checkbox" id="acr-sk-show"> 显示</label>
              </div>
              <div class="row" style="margin-top:12px">
                <button type="button" id="btn-acr-save" class="small">保存 ACRCloud 配置</button>
                <button type="button" id="btn-acr-test" class="ghost small">🔌 测试连接</button>
                <span class="muted" id="acr-status" style="font-size:12px"></span>
              </div>
            </div>
          </div>

          <!-- 分类 4：数据管理 -->
          <div class="settings-pane panel" data-spane="danger">
            <h2>数据管理</h2>
            <p class="sub">重置本地索引数据库与缓存文件（不会删除你的原始视频文件）。</p>
            <div class="row" style="margin-top:12px">
              <button id="btn-clear" class="ghost" style="color:var(--bad); border-color:rgba(239,68,68,.4)">清除全部数据（重新开始）</button>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- 原文件 -->
    <div class="view active" id="view-library">
      <h2>原文件</h2>
      <p class="sub">导入文件夹或视频后自动识别，按背景音乐与舞蹈动作分组。</p>
      <div class="panel">
        <div class="row">
          <button id="btn-import-folder">导入文件夹</button>
          <button id="btn-import-videos" class="ghost">导入视频</button>
          <button id="btn-cancel" class="ghost" disabled>取消</button>
          <span style="flex:1"></span>
          <button id="btn-new-cat" class="ghost">＋ 新建分类</button>
        </div>
        <div class="bar"><i id="fill"></i></div>
        <div class="status" id="status">就绪</div>
      </div>
      <div class="panel">
        <div class="row">
          <button id="btn-view-list" class="toggle on">☰ 列表</button>
          <button id="btn-view-grid" class="toggle">▦ 图标</button>
          <span id="size-group" style="display:none">
            <button id="size-s" class="toggle small">小</button>
            <button id="size-m" class="toggle small on">中</button>
            <button id="size-l" class="toggle small">大</button>
          </span>
        </div>
        <div class="row" style="margin-top:10px">
          <input type="text" id="search" placeholder="搜索文件名…" style="flex:1;max-width:220px">
          <div class="msel"><button id="msel-music-btn" class="ghost small" data-label="音乐分组">音乐分组 ▾</button><div id="msel-music" class="msel-panel"></div></div>
          <div class="msel"><button id="msel-dance-btn" class="ghost small" data-label="动作分组">动作分组 ▾</button><div id="msel-dance" class="msel-panel"></div></div>
          <select id="status-filter" style="background:#1c222d;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px">
            <option value="all">全部状态</option>
            <option value="pending">待识别</option>
            <option value="extracting">识别中</option>
            <option value="done">识别完成</option>
            <option value="no_pose">无骨架</option>
            <option value="error">出错</option>
          </select>
          <select id="fs-filter" style="background:#1c222d;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px">
            <option value="all">全部脚本状态</option>
            <option value="none">无脚本</option>
            <option value="single">单轴</option>
            <option value="multi">多轴</option>
          </select>
          <button id="btn-reset-filter" class="ghost small">重置</button>
        </div>
        <div id="cat-bar" style="margin-top:8px"></div>
      </div>
      <div class="panel">
        <div class="row actions">
          <label class="muted" style="cursor:pointer"><input type="checkbox" id="check-all"> 全选</label>
          <span class="muted" id="sel-info">未选择</span>
          <button type="button" id="btn-clear-sel" class="ghost small" style="display:none;padding:2px 7px;font-size:11px" title="清空所有已勾选项">✕ 清空</button>
          <span style="flex:1"></span>
          <select id="assign-cat" style="background:#1c222d;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px"></select>
          <button id="btn-assign" class="ghost small">归入分类</button>
          <button id="btn-preview" class="ghost small">预览</button>
          <button id="btn-scan-fs" class="ghost small">扫描脚本</button>
          <button id="btn-faststart" class="ghost small">优化原片</button>
          <button id="btn-shrink-selected" class="ghost small" title="将勾选视频发送到「视频压缩」页面进行 GPU 自适应码率压缩">🗜 压缩</button>
          <button id="btn-trim-selected" class="ghost small" title="将勾选视频发送到「视频裁剪」页面进行片头/片尾裁剪">✂ 裁剪</button>
          <button id="btn-dance-group" class="ghost small">提交动作分组</button>
          <button id="btn-batch-scriptgen" class="ghost small" title="对勾选的视频批量自动生成 6 轴 Funscript（自动备份原脚本）">✨ 批量生成脚本</button>
          <button id="btn-reextract" class="ghost small">重新提取</button>
          <button id="btn-delete" class="ghost small" style="color:var(--bad)">删除</button>
        </div>
        <div id="video-list"></div>
        <div class="empty" id="video-empty">还没有视频，点上方「导入文件夹」或「导入视频」开始。</div>
      </div>
    </div>

    <!-- 音频分组 -->
    <div class="view" id="view-music">
      <h2>音频分组</h2>
      <p class="sub">按背景音乐分组。组名默认取组内一个视频的文件名，可手动改名或点击「识别歌名」联网匹配曲名。</p>
      <div class="group-search-bar">
        <input type="text" id="music-search" placeholder="搜索分组名称或组内文件名…" autocomplete="off">
        <button type="button" id="music-search-clear" class="ghost small hidden">清空</button>
        <select id="music-sort" title="选择音频分组的排列顺序">
          <option value="id">排序：按组号（默认）</option>
          <option value="similar">排序：音乐相似度相近</option>
          <option value="count">排序：视频数（多 → 少）</option>
          <option value="name">排序：按组名（同名相邻）</option>
          <option value="unrenamed">排序：未命名优先</option>
          <option value="multi">排序：多曲合集优先</option>
        </select>
        <label class="muted" style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;font-size:12px;white-space:nowrap" title="仅筛选显示已检出包含多首 BGM 的合集视频分组"><input type="checkbox" id="music-only-multi"> 仅多曲</label>
        <button type="button" id="btn-music-constellation" class="ghost small" title="后台提取紧凑星座指纹并自动检测多曲合集与建议剪辑时间定位（不改动现有分组，平时常驻内存 +0MB）">🔎 多曲检测</button>
        <button type="button" id="btn-music-recluster" class="ghost small" title="按新版双向偏移 + 双验证算法重新计算音频分组（不重抽音频，完整保留所有已识别的歌名）">🔄 重算分组</button>
        <button type="button" id="btn-music-merge-dups" class="ghost small hidden" style="color:var(--warn);border-color:rgba(240,180,41,.42)" title="将所有已识别/已命名的同名分组一键合并为同一组">🔗 合并同名组</button>
        <span class="muted" id="music-search-stat"></span>
      </div>
      <div class="music-id-bar">
        <button type="button" id="btn-music-id-batch" class="small" title="仅对未命名分组按需抽 1 个代表视频（12 秒临时片段）联网识曲，识别后可确认写回，绝不扫描全库">🎵 批量联网识曲</button>
        <select id="music-id-engine" title="选择联网识曲引擎（推荐「多权重融合」：并发 Shazam+ACRCloud，分歧/单引擎失败时自动三段分散仲裁）">
          <option value="multi_weight" selected>引擎：多权重融合（Shazam + ACRCloud 推荐）</option>
          <option value="shazam">引擎：仅 Shazam（免费直连）</option>
          <option value="acrcloud">引擎：仅 ACRCloud（商业曲库）</option>
        </select>
        <select id="music-id-limit" title="单次批量识曲的分组上限">
          <option value="10">前 10 个未命名分组</option>
          <option value="20" selected>前 20 个未命名分组</option>
          <option value="50">前 50 个未命名分组</option>
          <option value="0">全部未命名分组</option>
        </select>
        <input type="text" id="music-id-proxy" placeholder="代理（留空优先直连）" autocomplete="off" title="留空将优先使用本机直连（大幅减少 Shazam 429 限流），受限时自动切换系统代理；也可手动填代理如 http://127.0.0.1:17890">
        <button type="button" id="btn-open-acr-settings" class="ghost small" title="前往「设置」配置或测试 ACRCloud 商用识曲凭据">⚙ 商用识别设置</button>
        <button type="button" id="btn-music-id-review" class="ghost small hidden" title="展开/收起批量识曲待确认列表">📋 待确认</button>
        <button type="button" id="btn-music-id-log" class="ghost small" title="展开/收起联网识曲详细过程日志">🪵 识曲日志</button>
        <span class="muted" id="music-id-hint">每组仅抽 1 个代表视频 12 秒联网识别，确认后再写回组名</span>
      </div>
      <div id="music-id-log-panel" class="music-id-log-panel hidden">
        <div class="music-id-log-head">
          <b>🪵 联网识曲详细日志（最近记录）</b>
          <div class="row" style="gap:6px">
            <button type="button" id="btn-music-id-log-clear" class="ghost small" style="padding:2px 8px;font-size:11px">清空</button>
            <button type="button" id="btn-music-id-log-close" class="ghost small" style="padding:2px 8px;font-size:11px">收起</button>
          </div>
        </div>
        <pre id="music-id-log-body" class="music-id-log-body">暂无单组识曲日志。点击任意分组的「🎵 识别歌名」后，这里会展示完整的并发采样、分支判定与权重汇总详情（批量识曲日志也可在「任务中心」实时查看）。</pre>
      </div>
      <div id="music-id-review" class="music-id-review hidden"></div>
      <div id="music-groups"></div>
    </div>

    <!-- 动作分组 -->
    <div class="view" id="view-dance">
      <h2>动作分组</h2>
      <p class="sub">在每组音乐内按舞蹈动作再分。组名可点击改名。</p>
      <div class="group-search-bar">
        <input type="text" id="dance-search" placeholder="搜索分组名称或组内文件名…" autocomplete="off">
        <button type="button" id="dance-search-clear" class="ghost small hidden">清空</button>
        <span class="muted" id="dance-search-stat"></span>
      </div>
      <div id="dance-groups"></div>
    </div>

    <!-- 任务 -->
    <div class="view" id="view-tasks">
      <div class="tasks-head">
        <h2>任务中心</h2>
        <div class="tasks-actions">
          <div class="task-filter-group" id="tasks-filter">
            <button class="toggle small on" data-tf="all">全部</button>
            <button class="toggle small" data-tf="active">进行中</button>
            <button class="toggle small" data-tf="done">已完成</button>
            <button class="toggle small" data-tf="failed">失败/取消</button>
          </div>
          <button id="btn-tasks-clear" class="ghost small">清空历史</button>
          <button id="btn-tasks-refresh" class="ghost small">刷新</button>
        </div>
      </div>
      <p class="sub">支持多任务顺序排队、分阶段进度/耗时监控、实时日志、单任务取消与失败重试。</p>
      <div id="task-active-host"></div>
      <div id="tasks-list"></div>
    </div>

    <div class="view fs-view" id="view-funscript">
      <div class="fs-bar">
        <button class="ghost small" id="funscript-tool-back" style="display:none">← 返回</button>
        <b>脚本编辑器</b>
        <div id="fs-bar-script-drop" class="fs-drop" title="点击选择或拖拽 .funscript / .json（支持含 axes 多轴或多选）">
          <span class="fs-drop-t">📄 脚本</span>
          <span id="fs-bar-script-info" class="fs-drop-sub">点击/拖拽 .funscript</span>
        </div>
        <div id="fs-bar-media-drop" class="fs-drop" title="点击选择或拖拽本地视频 / 音频（.mp4 / .mp3 / .wav / .m4a）">
          <span class="fs-drop-t">🎬 媒体</span>
          <span id="fs-bar-media-info" class="fs-drop-sub">点击/拖拽音视频</span>
        </div>
        <span class="muted" id="funscript-tool-hint" style="font-size:12px">未选中视频（可手动加载脚本，或从详情页点「脚本编辑器」自动加载）</span>
        <span style="flex:1"></span>
        <label class="fs-osr-pill" id="fs-osr-pill" title="开启后播放或拖动时间轴时实时驱动已连接的 OSR 真机">
          <span class="fs-osr-dot"></span>
          <input type="checkbox" id="fs-osr-sync" />
          <span id="fs-osr-text">OSR 未连接</span>
        </label>
        <button class="ghost small" id="fs-osr-panel-btn">设备连接</button>
        <button class="danger small" id="fs-osr-estop-btn" style="display:none">急停</button>
        <button class="ghost small" id="funscript-tool-clear">新建空白</button>
        <button class="ghost small" id="funscript-tool-reload">重新加载</button>
      </div>
      <iframe id="funscript-tool-frame" class="fs-frame" src="about:blank" allowfullscreen allow="fullscreen"></iframe>
    </div>

    <!-- 独立播放页 -->
    <div class="view" id="view-player">
      <div class="player-layout" id="player-layout">
        <div class="player-main">
          <div class="player-head">
            <span class="badge" id="player-pos-badge">0 / 0</span>
            <span class="player-head-title" id="player-title">未选择视频</span>
            <span class="badge" id="player-script-badge">无脚本</span>
            <label class="osr-sync-lbl" title="默认关闭；勾选后在播放时同步关联脚本到已连接的 OSR 设备"><input type="checkbox" id="player-osr-sync"> 联动 OSR</label>
            <button class="ghost small" id="player-osr-link" title="前往 OSR 设备连接页">设备</button>
            <button class="ghost small" id="player-osr-center" style="display:none" title="OSR 平滑回中">回中</button>
            <button class="btn-danger small" id="player-osr-estop" style="display:none" title="OSR 急停 (DSTOP)">急停</button>
            <select id="player-speed" class="speed-sel" title="播放速度（0.25x ~ 1x）">
              <option value="0.25">0.25x</option>
              <option value="0.5">0.5x</option>
              <option value="0.75">0.75x</option>
              <option value="1" selected>1x</option>
            </select>
            <button class="ghost small" id="player-edit-script" title="在脚本编辑器中打开当前视频">✎ 编辑脚本</button>
            <button class="ghost small" id="player-open-drawer-btn" style="display:none" title="展开右侧播放列表">◀ 播放列表</button>
          </div>
          <div class="player-stage" id="player-stage">
            <video id="player-video" playsinline preload="metadata"></video>
            <div class="player-empty" id="player-empty" style="display:none">暂无可播放的视频，请先在「原文件」中导入视频。</div>
            <div class="player-foot" id="player-foot">
              <div class="p-seek-row">
                <span class="p-time-txt" id="player-time-cur">00:00</span>
                <div class="p-seek-track" id="player-seek-track">
                  <div class="p-seek-rail">
                    <div class="p-seek-fill" id="player-seek-fill"></div>
                    <div class="p-seek-thumb" id="player-seek-thumb"></div>
                  </div>
                  <div class="p-seek-tip" id="player-seek-tip">00:00</div>
                </div>
                <span class="p-time-txt r" id="player-time-dur">00:00</span>
              </div>
              <div class="player-ctrl-row">
                <button class="ghost small" id="player-prev" title="上一个视频 (PageUp)">⏮ 上一个</button>
                <button class="small" id="player-playpause" title="播放 / 暂停 (空格)">▶ 播放</button>
                <button class="ghost small" id="player-next" title="下一个视频 (PageDown)">⏭ 下一个</button>
                <select id="player-mode" class="speed-sel" title="连续播放模式">
                  <option value="seq" selected>列表顺序</option>
                  <option value="loop-one">单曲循环</option>
                  <option value="shuffle">随机播放</option>
                  <option value="stop">播完暂停</option>
                </select>
                <span class="p-vol-wrap">
                  <button class="ghost small" id="player-mute" title="静音/取消静音" style="padding:3px 7px">🔊</button>
                  <input type="range" id="player-vol" class="p-vol-slider" min="0" max="1" step="0.02" value="1" title="音量">
                </span>
                <span class="muted" style="font-size:12px;margin-left:auto">脚本偏移</span>
                <input type="range" id="player-offset" min="-500" max="500" step="10" value="0" style="width:100px;accent-color:var(--accent)">
                <span class="muted" id="player-offset-val" style="font-size:11px;min-width:44px;font-family:monospace">0ms</span>
                <button class="ghost small" id="player-fs-btn" title="播放器全屏 (双击画面也可切换)" style="padding:3px 8px">⛶</button>
              </div>
              <div class="player-axes-strip" id="player-axes-strip"></div>
            </div>
          </div>
          <div class="player-win-axes" id="player-win-axes" title="当前视频实时 6 轴动作进度（全屏时自动切换至底部控制坞内显示）"></div>
        </div>

        <div class="player-drawer" id="player-drawer">
          <div class="player-drawer-handle">
            <button type="button" id="player-drawer-left" title="向左展开播放列表">◀</button>
            <button type="button" id="player-drawer-right" title="向右收起播放列表">▶</button>
          </div>
          <div class="player-side">
            <div class="player-side-head">
              <div class="row" style="justify-content:space-between;gap:6px">
                <b style="font-size:12px">播放列表</b>
                <div class="drawer-seg" id="player-drawer-seg" title="切换右侧播放列表抽屉形态">
                  <button type="button" data-dstate="wide" title="向左展开播放列表">◀ 展开</button>
                  <button type="button" data-dstate="normal" class="on" title="标准侧边列表">标准</button>
                  <button type="button" data-dstate="collapsed" title="向右完全收起">收起 ▶</button>
                </div>
              </div>
              <div id="player-group-bar" class="player-group-bar" style="display:none">
                <span id="player-group-label" class="player-group-lbl"></span>
                <button class="ghost small" id="player-group-clear" style="padding:2px 7px;font-size:11px;flex-shrink:0">退出分组</button>
              </div>
              <input type="text" id="player-search" placeholder="搜索播放列表视频名…">
              <div class="row" style="gap:6px">
                <select id="player-sort" style="flex:1" title="视频排序方式">
                  <option value="import_desc" selected>导入时间倒序</option>
                  <option value="import_asc">导入时间正序</option>
                  <option value="name_asc">名称 A-Z</option>
                </select>
                <select id="player-cat" style="flex:1" title="按分类筛选">
                  <option value="">全部分类</option>
                </select>
              </div>
              <div class="row" style="justify-content:space-between;font-size:12px">
                <label style="display:inline-flex;align-items:center;gap:5px;color:var(--dim);cursor:pointer">
                  <input type="checkbox" id="player-only-fs"> 仅看有脚本
                </label>
                <span class="muted" id="player-list-count">共 0 个</span>
                <button class="ghost small" id="player-locate" style="padding:2px 7px;font-size:11px">定位当前</button>
              </div>
            </div>
            <div class="player-list" id="player-list"></div>
          </div>
        </div>
      </div>
    </div>

    <!-- 外部播放页（纯本地视频 + 脚本播放，不入库、不提取、支持移入当前目录回收站或直接删除原文件） -->
    <div class="view" id="view-extplayer">
      <div class="player-layout" id="extplayer-layout">
        <div class="player-main">
          <div class="player-head">
            <span class="badge" id="extplayer-pos-badge">0 / 0</span>
            <span class="player-head-title" id="extplayer-title">未选择外部视频</span>
            <span class="badge dim" id="extplayer-script-badge">无脚本</span>
            <label class="osr-sync-lbl" title="默认关闭；勾选后在播放时同步关联脚本到已连接的 OSR 设备"><input type="checkbox" id="extplayer-osr-sync"> 联动 OSR</label>
            <button class="ghost small" id="extplayer-osr-link" title="前往 OSR 设备连接页">设备</button>
            <button class="ghost small" id="extplayer-osr-center" style="display:none" title="OSR 平滑回中">回中</button>
            <button class="btn-danger small" id="extplayer-osr-estop" style="display:none" title="OSR 急停 (DSTOP)">急停</button>
            <select id="extplayer-speed" class="speed-sel" title="播放速度（0.25x ~ 1x）">
              <option value="0.25">0.25x</option>
              <option value="0.5">0.5x</option>
              <option value="0.75">0.75x</option>
              <option value="1" selected>1x</option>
            </select>
            <button class="ghost small" id="extplayer-reveal" title="在资源管理器中定位当前视频">📁 定位</button>
            <button class="btn-warn-soft small" id="extplayer-recycle" title="将当前原视频及伴生脚本移入文件当前目录的「回收站」文件夹">♻ 移入回收站</button>
            <button class="btn-danger small" id="extplayer-delete" title="永久删除当前原视频及伴生脚本（不可恢复）">🗑 直接删除</button>
            <button class="ghost small" id="extplayer-open-drawer-btn" style="display:none" title="展开右侧播放列表">◀ 播放列表</button>
          </div>
          <div class="player-stage" id="extplayer-stage">
            <video id="extplayer-video" playsinline preload="metadata"></video>
            <div class="player-empty" id="extplayer-empty">点击右侧「+ 添加文件夹」或「+ 添加文件」加载外部视频与脚本（不入库、不做任何额外处理）</div>
            <div class="player-foot" id="extplayer-foot">
              <div class="p-seek-row">
                <span class="p-time-txt" id="extplayer-time-cur">00:00</span>
                <div class="p-seek-track" id="extplayer-seek-track">
                  <div class="p-seek-rail">
                    <div class="p-seek-fill" id="extplayer-seek-fill"></div>
                    <div class="p-seek-thumb" id="extplayer-seek-thumb"></div>
                  </div>
                  <div class="p-seek-tip" id="extplayer-seek-tip">00:00</div>
                </div>
                <span class="p-time-txt r" id="extplayer-time-dur">00:00</span>
              </div>
              <div class="player-ctrl-row">
                <button class="ghost small" id="extplayer-prev" title="上一个视频 (PageUp)">⏮ 上一个</button>
                <button class="small" id="extplayer-playpause" title="播放 / 暂停 (空格)">▶ 播放</button>
                <button class="ghost small" id="extplayer-next" title="下一个视频 (PageDown)">⏭ 下一个</button>
                <select id="extplayer-mode" class="speed-sel" title="连续播放模式">
                  <option value="seq" selected>列表顺序</option>
                  <option value="loop-one">单曲循环</option>
                  <option value="shuffle">随机播放</option>
                  <option value="stop">播完暂停</option>
                </select>
                <span class="p-vol-wrap">
                  <button class="ghost small" id="extplayer-mute" title="静音/取消静音" style="padding:3px 7px">🔊</button>
                  <input type="range" id="extplayer-vol" class="p-vol-slider" min="0" max="1" step="0.02" value="1" title="音量">
                </span>
                <span class="muted" style="font-size:12px;margin-left:auto">脚本偏移</span>
                <input type="range" id="extplayer-offset" min="-500" max="500" step="10" value="0" style="width:100px;accent-color:var(--accent)">
                <span class="muted" id="extplayer-offset-val" style="font-size:11px;min-width:44px;font-family:monospace">0ms</span>
                <button class="ghost small" id="extplayer-fs-btn" title="播放器全屏 (双击画面也可切换)" style="padding:3px 8px">⛶</button>
              </div>
              <div class="player-axes-strip" id="extplayer-axes-strip"></div>
            </div>
          </div>
          <div class="player-win-axes" id="extplayer-win-axes" title="当前外部视频实时 6 轴动作进度（全屏时自动切换至底部控制坞内显示）"></div>
        </div>

        <div class="player-drawer" id="extplayer-drawer">
          <div class="player-drawer-handle">
            <button type="button" id="extplayer-drawer-left" title="向左展开播放列表">◀</button>
            <button type="button" id="extplayer-drawer-right" title="向右收起播放列表">▶</button>
          </div>
          <div class="player-side">
            <div class="player-side-head">
              <div class="row" style="justify-content:space-between;gap:6px">
                <b style="font-size:12px">外部播放列表</b>
                <div class="drawer-seg" id="extplayer-drawer-seg" title="切换右侧播放列表抽屉形态">
                  <button type="button" data-dstate="wide" title="向左展开播放列表">◀ 展开</button>
                  <button type="button" data-dstate="normal" class="on" title="标准侧边列表">标准</button>
                  <button type="button" data-dstate="collapsed" title="向右完全收起">收起 ▶</button>
                </div>
              </div>
              <div class="ext-add-bar">
                <button class="small" id="extplayer-add-folder" title="选择本地文件夹批量添加到播放列表（不入库）">+ 添加文件夹</button>
                <button class="ghost small" id="extplayer-add-files" title="选择一个或多个本地视频文件添加到播放列表">+ 添加文件</button>
                <button class="ghost small" id="extplayer-clear" style="flex:0 0 auto" title="仅清空播放列表，不删除磁盘文件">清空</button>
              </div>
              <input type="text" id="extplayer-search" placeholder="搜索文件名或所在文件夹…">
              <div class="row" style="gap:6px">
                <select id="extplayer-sort" style="flex:1" title="播放列表排序">
                  <option value="add_order" selected>添加顺序</option>
                  <option value="name_asc">名称 A-Z</option>
                  <option value="mtime_desc">修改时间倒序</option>
                </select>
                <label style="display:inline-flex;align-items:center;gap:4px;font-size:12px;color:var(--dim);cursor:pointer;white-space:nowrap" title="添加文件夹时是否扫描子目录（自动跳过回收站）">
                  <input type="checkbox" id="extplayer-recursive" checked> 含子目录
                </label>
              </div>
              <div class="row" style="justify-content:space-between;font-size:12px">
                <label style="display:inline-flex;align-items:center;gap:5px;color:var(--dim);cursor:pointer">
                  <input type="checkbox" id="extplayer-only-fs"> 仅看有脚本
                </label>
                <span class="muted" id="extplayer-list-count">共 0 个</span>
                <button class="ghost small" id="extplayer-locate" style="padding:2px 7px;font-size:11px">定位当前</button>
              </div>
            </div>
            <div class="player-list" id="extplayer-list"></div>
          </div>
        </div>
      </div>
    </div>

    <!-- OSR 设备连接与运动控制 -->
    <div class="view" id="view-osr">
      <h2>OSR / SR6 设备控制</h2>
      <p class="sub">支持 Wi-Fi（UDP / WebSocket / TCP）、USB 串口与蓝牙 BLE 连接；连接后可在脚本编辑器、视频播放与对比页实时联动真机运动。</p>

      <div class="panel">
        <div class="row" style="justify-content:space-between;margin-bottom:10px">
          <div class="row" style="gap:8px;flex-wrap:wrap">
            <b>连接方式</b>
            <span class="badge" id="osr-status-badge">未连接</span>
            <span class="osr-safety-pill" id="osr-safety-pill" title="当前限速与限位保护摘要">限速保护中</span>
            <span class="muted" id="osr-status-detail"></span>
          </div>
          <div class="row" style="gap:6px">
            <button id="osr-btn-connect">连接设备</button>
            <button id="osr-btn-disconnect" class="ghost" style="display:none">断开连接</button>
            <button id="osr-btn-center" class="ghost small" disabled>平滑归中 50%</button>
            <button id="osr-btn-hold" class="ghost small" disabled>保持暂停</button>
            <button id="osr-btn-estop" class="btn-danger small" disabled>紧急停止 (DSTOP)</button>
          </div>
        </div>

        <div class="osr-tabs" id="osr-conn-tabs">
          <button type="button" class="osr-tab on" data-mode="wifi">Wi-Fi（UDP / WS / TCP）</button>
          <button type="button" class="osr-tab" data-mode="serial">USB 串口 / 蓝牙串口</button>
          <button type="button" class="osr-tab" data-mode="ble">蓝牙 BLE</button>
        </div>

        <!-- Wi-Fi 面板 -->
        <div id="osr-pane-wifi">
          <div class="row">
            <select id="osr-wifi-proto" style="background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:7px 9px">
              <option value="udp">UDP（推荐 · 默认 8000）</option>
              <option value="ws">WebSocket（/ws）</option>
              <option value="tcp">TCP</option>
            </select>
            <input type="text" id="osr-host" placeholder="设备 IP 或 tcode.local，如 192.168.1.100" style="flex:1;min-width:180px">
            <label class="muted">端口 <input type="number" id="osr-port" value="8000" min="1" max="65535" style="width:82px;background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:7px 8px"></label>
            <label class="muted">HTTP <input type="number" id="osr-http-port" value="80" min="1" max="65535" style="width:70px;background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:7px 8px"></label>
            <button type="button" id="osr-scan-wifi" class="ghost small">扫描局域网</button>
            <button type="button" id="osr-probe-http" class="ghost small">探测固件信息</button>
          </div>
          <div class="osr-scan-list" id="osr-wifi-list"></div>
        </div>

        <!-- USB 串口面板 -->
        <div id="osr-pane-serial" style="display:none">
          <div class="row">
            <select id="osr-serial-port" style="flex:1;min-width:220px;background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:7px 9px">
              <option value="">请先点击「扫描串口」…</option>
            </select>
            <label class="muted">波特率
              <select id="osr-baud" style="background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:7px 9px">
                <option value="115200" selected>115200（默认）</option>
                <option value="230400">230400</option>
                <option value="250000">250000</option>
                <option value="57600">57600</option>
              </select>
            </label>
            <button type="button" id="osr-scan-serial" class="ghost small">刷新串口</button>
          </div>
          <p class="muted" style="margin:8px 0 0">提示：支持 USB 直连（ESP32 / CH340 / CP210x）以及已配对的 Windows 蓝牙标准串口（SPP COM 口）。</p>
        </div>

        <!-- 蓝牙 BLE 面板 -->
        <div id="osr-pane-ble" style="display:none">
          <div class="row">
            <input type="text" id="osr-ble-addr" placeholder="已选蓝牙地址（点击扫描选择）" style="flex:1;min-width:180px" readonly>
            <input type="text" id="osr-ble-name" placeholder="设备名称" style="width:180px" readonly>
            <label class="muted"><input type="checkbox" id="osr-ble-all"> 显示全部 BLE 设备</label>
            <button type="button" id="osr-scan-ble" class="ghost small">扫描蓝牙 (4s)</button>
          </div>
          <p class="muted" style="margin:6px 0 0">自动按优先级匹配 Nordic UART (NUS) / FFE0 / 机械纪元 BLE 特征，并按 20 字节安全分片下发 TCode。</p>
          <div class="osr-scan-list" id="osr-ble-list"></div>
        </div>
      </div>

      <div class="osr-grid">
        <!-- 左：手动控制与内置测试动作 -->
        <div class="panel">
          <div class="row" style="justify-content:space-between;margin-bottom:8px">
            <b>六轴手动控制</b>
            <span class="muted" id="osr-live-cmd" style="font-family:monospace"></span>
          </div>
          <div id="osr-manual-wrap">
            <div class="osr-axis-row"><span>L0 上下</span><input type="range" data-osr-slider="L0" min="0" max="100" value="50"><b id="osr-sl-L0">50</b></div>
            <div class="osr-axis-row"><span>L1 前后</span><input type="range" data-osr-slider="L1" min="0" max="100" value="50"><b id="osr-sl-L1">50</b></div>
            <div class="osr-axis-row"><span>L2 左右</span><input type="range" data-osr-slider="L2" min="0" max="100" value="50"><b id="osr-sl-L2">50</b></div>
            <div class="osr-axis-row"><span>R0 扭转</span><input type="range" data-osr-slider="R0" min="0" max="100" value="50"><b id="osr-sl-R0">50</b></div>
            <div class="osr-axis-row"><span>R1 侧倾</span><input type="range" data-osr-slider="R1" min="0" max="100" value="50"><b id="osr-sl-R1">50</b></div>
            <div class="osr-axis-row"><span>R2 俯仰</span><input type="range" data-osr-slider="R2" min="0" max="100" value="50"><b id="osr-sl-R2">50</b></div>
          </div>

          <div style="border-top:1px solid var(--line);margin-top:12px;padding-top:12px">
            <b>内置测试动作</b>
            <div class="row" style="margin-top:8px;gap:8px">
              <select id="osr-pat-kind" style="background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px">
                <option value="sine">正弦平滑</option>
                <option value="stroke">三角往返</option>
                <option value="circle">六轴环绕</option>
              </select>
              <select id="osr-pat-axis" style="background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px">
                <option value="L0">L0</option><option value="L1">L1</option><option value="L2">L2</option>
                <option value="R0">R0</option><option value="R1">R1</option><option value="R2">R2</option>
              </select>
              <label class="muted">范围 <input type="number" id="osr-pat-low" value="15" min="0" max="100" style="width:54px;background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px"> ~ <input type="number" id="osr-pat-high" value="85" min="0" max="100" style="width:54px;background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px"></label>
              <label class="muted">频率 <input type="number" id="osr-pat-hz" value="0.6" min="0.1" max="4" step="0.1" style="width:58px;background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px"> Hz</label>
              <label class="muted">时长 <input type="number" id="osr-pat-sec" value="8" min="1" max="120" style="width:54px;background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px"> s</label>
            </div>
            <div class="row" style="margin-top:8px">
              <button type="button" id="osr-pat-start" class="small" disabled>▶ 运行测试动作</button>
              <button type="button" id="osr-pat-stop" class="ghost small" disabled>■ 停止保持</button>
            </div>
          </div>
        </div>

        <!-- 右：限速与限位保护（机械纪元风格） -->
        <div class="panel">
          <div class="row" style="justify-content:space-between;margin-bottom:8px">
            <div class="row" style="gap:8px">
              <b>限速与限位保护</b>
              <span class="muted" id="osr-cfg-sync-tip" style="font-size:11px">修改自动生效</span>
            </div>
            <button type="button" id="osr-save-cfg" class="ghost small">保存参数</button>
          </div>
          <div class="osr-preset-row">
            <span class="muted" style="font-size:12px">快捷预设：</span>
            <button type="button" class="ghost small" data-osr-preset="gentle" title="L0 20~80、辅轴 25~75、限速 2.0 次/秒">柔和保护</button>
            <button type="button" class="ghost small" data-osr-preset="balanced" title="L0 10~90、辅轴 15~85、限速 4.0 次/秒">标准平衡</button>
            <button type="button" class="ghost small" data-osr-preset="full" title="全轴 0~100、限速 8.0 次/秒">全速释放</button>
            <button type="button" class="ghost small" data-osr-preset="reset" title="恢复出厂默认限位与限速">恢复默认</button>
          </div>
          <div class="row" style="gap:10px;margin-bottom:8px;flex-wrap:wrap">
            <label class="muted">TCode 精度
              <select id="osr-legacy" style="background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 7px">
                <option value="0">4 位 0000~9999（SR6 / TCode v0.3）</option>
                <option value="1">3 位 000~999（旧版 OSR2）</option>
              </select>
            </label>
            <label class="muted">发送周期
              <select id="osr-interval" style="background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 7px">
                <option value="10">10ms (100Hz)</option>
                <option value="15" selected>15ms (66Hz)</option>
                <option value="20">20ms (50Hz)</option>
                <option value="30">30ms (33Hz)</option>
              </select>
            </label>
            <label class="muted">限位模式
              <select id="osr-limit-mode" style="background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 7px" title="区间映射：把 0~100 等比映射到 [下限, 上限] 保留波形细节；硬截断：超出部分直接裁平">
                <option value="map" selected>区间映射（保留峰谷）</option>
                <option value="clamp">硬截断（超限裁平）</option>
              </select>
            </label>
          </div>
          <div class="row" style="gap:10px;margin-bottom:8px;flex-wrap:wrap">
            <label class="muted" style="flex:1;min-width:180px">全局幅度 <input type="range" id="osr-gscale" min="0" max="150" value="100" style="width:110px;vertical-align:middle"> <b id="osr-gscale-v">100%</b></label>
            <label class="muted"><input type="checkbox" id="osr-ratelimit" checked> 全局限速</label>
            <label class="muted" style="display:inline-flex;align-items:center;gap:5px">
              <input type="range" id="osr-maxsps-range" min="0.5" max="10" step="0.1" value="4" style="width:90px">
              <input type="number" id="osr-maxsps" value="4" min="0.1" max="10" step="0.1" style="width:56px;background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:3px 5px">
              <span>次/秒</span>
              <span id="osr-maxsps-pct" style="font-size:11px;color:var(--dim)">(800%/s)</span>
            </label>
          </div>
          <div class="row" style="gap:12px;margin-bottom:8px;flex-wrap:wrap">
            <label class="muted" title="L0 处于顶/底极限区（&lt;25 或 &gt;75）时平滑收束 R1/R2 合成倾角半径（最低 45%），防止大行程叠加大幅俯仰/侧倾撞舵机限位">
              <input type="checkbox" id="osr-workspace-guard" checked> 机械工作空间护栏
            </label>
            <label class="muted" title="起播、切视频或暂停超过 0.35s 恢复时，从当前位置 Smoothstep 平滑渐入目标曲线，防止第一帧猛抽">安全缓启
              <select id="osr-soft-ramp" style="background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 7px">
                <option value="0">关闭</option>
                <option value="0.5">0.5 秒</option>
                <option value="1" selected>1.0 秒（推荐）</option>
                <option value="1.5">1.5 秒</option>
                <option value="2">2.0 秒</option>
              </select>
            </label>
          </div>
          <table class="osr-axis-table">
            <thead>
              <tr>
                <th>轴</th>
                <th>启</th>
                <th>反</th>
                <th>限位区间 [下限 ~ 上限]</th>
                <th>缩放%</th>
                <th title="单轴独立最大速度（%/秒），填 0 表示跟随全局限速">限速%/s</th>
              </tr>
            </thead>
            <tbody id="osr-axis-cfg-body"></tbody>
          </table>
          <p class="muted" style="margin:6px 0 0;font-size:11px">提示：单轴限速填 <b>0</b> 跟随全局限速；如只想限制某个轴（例如扭转 R0=250%/s），可直接填写数值，修改后实时同步到控制器。</p>
        </div>
      </div>

      <!-- 原始 TCode 终端与通信日志 -->
      <div class="panel">
        <div class="row" style="justify-content:space-between;margin-bottom:8px">
          <b>原始 TCode 终端与设备日志</b>
          <div class="row" style="gap:6px">
            <button type="button" class="ghost small" data-osr-quick="D0">D0 查设备</button>
            <button type="button" class="ghost small" data-osr-quick="D1">D1 查版本</button>
            <button type="button" class="ghost small" data-osr-quick="#ME-ZERO-GET">#ME-ZERO-GET 查零位</button>
            <button type="button" class="ghost small" id="osr-refresh-status">刷新状态</button>
          </div>
        </div>
        <div class="row" style="margin-bottom:8px">
          <input type="text" id="osr-raw-input" placeholder="输入原始指令，如 L05000I300 R05000I300 或 D1" style="flex:1">
          <button type="button" id="osr-raw-send" class="small">发送</button>
        </div>
        <div class="osr-log-box" id="osr-log-box">尚未连接设备。</div>
      </div>
    </div>

    <!-- 独立菜单：骨盆随动（SR6 + PELVIS 混合引擎） -->
    <div class="view" id="view-pelvis">
      <h2>骨盆随动 · GVHMR + SMPL + SR6</h2>
      <p class="sub">GVHMR + SMPL 重力对齐 3D 人体网格骨盆刚体动捕 + ViTPose-H 关键点 + OpenCV 双向 LK 光流 + 虚拟根部指向约束；彻底告别 MediaPipe，背身/侧身/下蹲悬停稳健随动。</p>

      <div class="panel">
        <div class="pelvis-top">
          <input type="text" id="pelvis-search" placeholder="筛选视频…" style="width:160px">
          <select id="pelvis-video-sel" style="flex:1;min-width:220px;background:#0c0f15;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:7px 9px"></select>
          <span class="badge" id="pelvis-cache-badge">未选择</span>
          <button type="button" id="pelvis-btn-analyze">▶ 开始骨盆追踪提取</button>
          <button type="button" id="pelvis-btn-reextract" class="ghost small" title="忽略旧缓存重新提取 GVHMR + SMPL-X 3D 骨盆与双向光流">🔄 重新提取</button>
          <button type="button" id="pelvis-btn-writeback" class="ghost small" disabled title="将当前 6 轴骨盆随动脚本写回原视频目录（自动备份旧脚本）">💾 写回 6 轴脚本</button>
          <button type="button" id="pelvis-btn-open-editor" class="ghost small" disabled>✎ 脚本编辑器</button>
          <label class="osr-sync-lbl" title="播放时实时同步骨盆随动 6 轴位置到已连接的 OSR6 真机"><input type="checkbox" id="pelvis-osr-sync"> 联动 OSR6</label>
          <select id="pelvis-speed" class="speed-sel" title="播放速度">
            <option value="0.25">0.25x</option>
            <option value="0.5">0.5x</option>
            <option value="0.75">0.75x</option>
            <option value="1" selected>1x</option>
          </select>
        </div>

        <div class="pelvis-prog" id="pelvis-prog">
          <div class="pelvis-prog-bar"><div class="pelvis-prog-fill" id="pelvis-prog-fill"></div></div>
          <span id="pelvis-prog-text">准备中…</span>
        </div>

        <!-- 演示同款舞台：原视频 + 青色 PELVIS 锚点 + 随动引线 + 左下角 3D SR6 小窗 -->
        <div class="pelvis-stage" id="pelvis-stage">
          <video id="pelvis-video" playsinline preload="metadata"></video>
          <canvas class="pelvis-overlay" id="pelvis-overlay"></canvas>
          <div class="pelvis-hud-tl" id="pelvis-hud-tl">SH001 / SR6 + PELVIS</div>
          <div class="pelvis-hud-tr" id="pelvis-hud-tr">0000 / 0000</div>
          <div class="pelvis-sr6-pip" id="pelvis-sr6-pip">
            <div class="pelvis-sr6-canvas" id="pelvis-sr6-emu"></div>
            <div class="pelvis-sr6-bar">
              <span id="pelvis-sr6-time">SR6 / 0.00 s</span>
              <span>骨盆随动</span>
            </div>
          </div>
        </div>

        <!-- 实时 6 轴指示条 -->
        <div class="pelvis-axes-strip" id="pelvis-axes-strip"></div>
      </div>

      <!-- 多源融合与可视化参数（毫秒级重解算） -->
      <div class="panel">
        <div class="row" style="justify-content:space-between;flex-wrap:wrap;gap:8px">
          <div class="row" style="gap:10px;flex-wrap:wrap">
            <b>多源融合与随动参数（拖动毫秒级重解算）</b>
            <span class="muted" id="pelvis-solve-msg" style="font-size:12px">选择视频并提取后即可实时预览与调参。</span>
          </div>
          <div class="row" style="gap:10px;flex-wrap:wrap;font-size:12px;color:var(--dim)">
            <label><input type="checkbox" id="pelvis-show-ring" checked> 骨盆锚点与引线</label>
            <label><input type="checkbox" id="pelvis-show-axes" checked> 局部坐标轴</label>
            <label><input type="checkbox" id="pelvis-show-skel" checked> 躯干骨架</label>
            <label><input type="checkbox" id="pelvis-show-trail" checked> 轨迹尾迹</label>
            <label><input type="checkbox" id="pelvis-show-pip" checked> 3D SR6 小窗</label>
          </div>
        </div>

        <div class="pelvis-param-grid">
          <div class="pelvis-field">
            <label>骨盆位置直随增益：<b id="plv-pos-v">1.00</b></label>
            <input type="range" id="plv-pos" min="0.3" max="2.0" step="0.05" value="1.0">
          </div>
          <div class="pelvis-field">
            <label>双向 LK 光流高频细节：<b id="plv-flow-v">0.35</b></label>
            <input type="range" id="plv-flow" min="0.0" max="1.0" step="0.05" value="0.35">
          </div>
          <div class="pelvis-field">
            <label>3D 骨盆旋转增益 (R0~R2)：<b id="plv-rot-v">1.05</b></label>
            <input type="range" id="plv-rot" min="0.0" max="1.8" step="0.05" value="1.05">
          </div>
          <div class="pelvis-field">
            <label>副平移轴增益 (L1/L2)：<b id="plv-trans-v">1.00</b></label>
            <input type="range" id="plv-trans" min="0.0" max="1.8" step="0.05" value="1.00">
          </div>
          <div class="pelvis-field">
            <label>时序平滑窗口：<b id="plv-smooth-v">5</b> 帧</label>
            <input type="range" id="plv-smooth" min="1" max="15" step="2" value="5">
          </div>
          <div class="pelvis-field">
            <label title="0.00 = 完全绝对位置随动（下蹲悬停不漂回50）；调高则缓慢回中">低频防漂移截止：<b id="plv-drift-v">0.04</b> Hz</label>
            <input type="range" id="plv-drift" min="0.0" max="0.30" step="0.02" value="0.04">
          </div>
          <div class="pelvis-field">
            <label>机械限速上限：<b id="plv-spd-v">380</b> pos/s</label>
            <input type="range" id="plv-spd" min="150" max="500" step="10" value="380">
          </div>
          <div class="pelvis-field">
            <label title="沿脊柱向下偏移锚点：0=髋关节中点，+0.18~0.28=骨盆底/阴部附近">锚点高度偏移(+向下)：<b id="plv-anchor-v">+0.18</b></label>
            <input type="range" id="plv-anchor" min="-0.20" max="0.40" step="0.02" value="0.18">
          </div>
          <div class="pelvis-field" style="display:flex;align-items:flex-end;gap:10px;padding-bottom:4px">
            <label style="margin:0;cursor:pointer;color:#fbbf24"><input type="checkbox" id="plv-inv-l0"> 反转 L0 上下方向</label>
          </div>
        </div>
      </div>
    </div>

    <!-- 文件系统管理（虚拟目录树 + 直连真实文件与伴生资产操作） -->
    <div class="view" id="view-files">
      <div class="fm-topbar">
        <span class="fm-crumb" id="fm-crumb">📁 全部文件</span>
        <div class="fm-stats" id="fm-stats"></div>
        <span style="flex:1"></span>
        <input type="text" id="fm-search" placeholder="搜索文件名 / 路径 / 轴…" style="width:200px">
        <select id="fm-sort" title="排序方式">
          <option value="name_asc">名称 A-Z</option>
          <option value="mtime_desc" selected>修改时间 倒序</option>
          <option value="size_desc">视频体积 从大到小</option>
          <option value="cache_desc">缓存占用 从大到小</option>
          <option value="dur_desc">时长 从长到短</option>
        </select>
        <div class="drawer-seg" id="fm-view-seg" title="切换列表 / 网格视图">
          <button type="button" data-fmode="list" class="on">☰ 列表</button>
          <button type="button" data-fmode="grid">⊞ 网格</button>
        </div>
        <button type="button" class="ghost small" id="fm-toggle-insp" title="展开 / 收起右侧资产检查器">详情栏</button>
        <button type="button" class="ghost small" id="fm-refresh-btn">🔄 刷新</button>
      </div>

      <div class="fm-body">
        <!-- 左栏：快捷体检 + 虚拟目录树 + 已导入真实目录树 -->
        <div class="fm-tree" id="fm-tree">
          <div>
            <div class="fm-sec-head"><span>快捷视图</span></div>
            <div class="fm-tree-list" id="fm-smart-list"></div>
          </div>
          <div>
            <div class="fm-sec-head">
              <span>📂 虚拟目录</span>
              <button type="button" class="ghost" id="fm-new-vfolder" title="新建根虚拟目录">＋ 新建</button>
            </div>
            <div class="fm-tree-list" id="fm-vfolder-tree"></div>
          </div>
          <div>
            <div class="fm-sec-head">
              <span>💾 已导入目录</span>
              <button type="button" class="ghost" id="fm-add-root" title="添加新的硬盘导入根目录">＋ 添加</button>
            </div>
            <div class="fm-tree-list" id="fm-disk-tree"></div>
          </div>
        </div>

        <!-- 中栏：批量条 + 文件列表/网格 -->
        <div class="fm-center">
          <div class="fm-batch" id="fm-batch">
            <b id="fm-batch-cnt">已选 0 项</b>
            <button type="button" class="ghost small" id="fm-batch-all">全选当前</button>
            <button type="button" class="ghost small" id="fm-batch-vfolder">📂 归入虚拟目录</button>
            <button type="button" class="ghost small" id="fm-batch-unvfolder" style="display:none">✂ 移出此虚拟目录</button>
            <button type="button" class="ghost small" id="fm-batch-move">📦 移动到真实目录</button>
            <button type="button" class="ghost small" id="fm-batch-clean">🧹 清理缓存</button>
            <button type="button" class="ghost small" id="fm-batch-rmlib">🗑 移出库</button>
            <button type="button" class="btn-danger small" id="fm-batch-recycle">♻ 删到回收站</button>
            <button type="button" class="ghost small" id="fm-batch-clear" style="margin-left:auto">取消选择</button>
          </div>
          <div class="fm-list-wrap" id="fm-list-wrap"></div>
        </div>

        <!-- 右栏：单文件完整资产检查器 -->
        <div class="fm-inspector" id="fm-inspector">
          <div class="fm-insp-empty">点击任意视频查看完整关联资产<br><span style="opacity:.7">（支持联动重命名、真实移动、伴生脚本管理、历史备份与缓存精准清理；也可直接拖拽视频到左侧虚拟目录或真实目录）</span></div>
        </div>
      </div>
      <div class="modal" id="fm-prompt-modal" style="display:none;z-index:260">
        <div class="fm-prompt-box">
          <div style="font-weight:700;font-size:14px" id="fm-prompt-title">输入名称</div>
          <div class="muted" id="fm-prompt-desc" style="font-size:12px;white-space:pre-line;display:none"></div>
          <input type="text" id="fm-prompt-input" autocomplete="off">
          <div class="row" style="justify-content:flex-end;gap:8px;margin-top:4px">
            <button type="button" class="ghost small" id="fm-prompt-cancel">取消</button>
            <button type="button" class="small" id="fm-prompt-ok">确定</button>
          </div>
        </div>
      </div>
    </div>

    <!-- 视频压缩（GPU 自适应码率压缩，集成修复版 VideoShrink） -->
    <div class="view" id="view-shrink">
      <div class="shrink-head">
        <div>
          <h2 style="margin:0">视频压缩</h2>
          <p class="sub" style="margin:4px 0 0">按像素率（bpp）自适应计算目标码率，优先使用 NVENC AV1 / HEVC GPU 硬件编码；支持 HDR 元数据透传、防膨胀码率上限与 MP4 封面缩略图。</p>
        </div>
        <div class="row" style="gap:8px">
          <span class="shrink-chip warn" id="shrink-hw-chip">硬件检测中…</span>
          <button type="button" class="ghost small" id="shrink-btn-reprobe" title="重新检测 GPU 与编码器">↻ 重测硬件</button>
        </div>
      </div>

      <div class="shrink-layout">
        <!-- 左：待压缩视频列表 -->
        <div class="panel" style="display:flex;flex-direction:column;gap:10px">
          <div class="row" style="gap:6px;flex-wrap:wrap">
            <button type="button" id="shrink-add-lib" class="small">＋ 从媒体库挑选</button>
            <button type="button" id="shrink-add-files" class="ghost small">＋ 添加外部文件</button>
            <button type="button" id="shrink-add-folder" class="ghost small">＋ 添加文件夹</button>
            <span style="flex:1"></span>
            <button type="button" id="shrink-replace-all" class="small" style="display:none;background:var(--ok);color:#0b1410;border:none;font-weight:600" title="对全部已压好的视频执行 5 项自动验片，通过后将旧大文件安全移入 Windows 回收站并用新文件接管原名">🔄 全部替换原文件</button>
            <button type="button" id="shrink-rm-sel" class="ghost small">移除选中</button>
            <button type="button" id="shrink-clear" class="ghost small">清空列表</button>
          </div>
          <div class="shrink-table-wrap">
            <table class="shrink-table">
              <thead>
                <tr>
                  <th style="width:28px"><input type="checkbox" id="shrink-check-all"></th>
                  <th>视频文件</th>
                  <th>规格</th>
                  <th>源体积 / 码率</th>
                  <th>目标码率 / 预估</th>
                  <th>状态 / 进度</th>
                </tr>
              </thead>
              <tbody id="shrink-tbody">
                <tr><td colspan="6" class="muted" style="text-align:center;padding:42px 12px">暂无待压缩视频。点击上方「从媒体库挑选」或「添加外部文件」，也可在「原文件」勾选后点「🗜 压缩」。</td></tr>
              </tbody>
            </table>
          </div>
          <div class="row" style="justify-content:space-between;font-size:12px">
            <span class="muted" id="shrink-list-stat">共 0 个视频</span>
            <span class="muted" id="shrink-probe-tip"></span>
          </div>
        </div>

        <!-- 右：压缩参数与控制 -->
        <div class="panel shrink-opt-group">
          <div class="shrink-summary">
            <div>
              <div class="shrink-stat-k">源总体积</div>
              <div class="shrink-stat-v" id="shrink-sum-src">0 MB</div>
            </div>
            <div>
              <div class="shrink-stat-k">预估 / 实际输出</div>
              <div class="shrink-stat-v" id="shrink-sum-out">0 MB</div>
            </div>
            <div>
              <div class="shrink-stat-k">预计可节省</div>
              <div class="shrink-stat-v ok" id="shrink-sum-save">0 MB</div>
            </div>
          </div>

          <div class="shrink-field">
            <label for="shrink-preset">画质档位（bpp 跨分辨率一致）</label>
            <select id="shrink-preset">
              <option value="tiny">极小 — 0.016 bpp（VMAF ~94，4K60 约 6 Mbps）</option>
              <option value="small">小 — 0.024 bpp（VMAF ~95，4K60 约 9 Mbps）</option>
              <option value="medium" selected>中 · 推荐 — 0.034 bpp（VMAF ~96-97，肉眼近无损）</option>
              <option value="high">高 — 0.046 bpp（VMAF ~97-98，留足余量）</option>
              <option value="ultra">极高 — 0.062 bpp（VMAF ~98+，接近母版）</option>
            </select>
          </div>

          <div class="row" style="gap:10px">
            <div class="shrink-field" style="flex:1">
              <label for="shrink-encoder">编码器</label>
              <select id="shrink-encoder">
                <option value="auto">自动选择最佳（优先 NVENC AV1）</option>
                <option value="av1">NVENC AV1 (GPU)</option>
                <option value="hevc">NVENC HEVC (GPU)</option>
                <option value="h264">NVENC H.264 (GPU)</option>
                <option value="cpu-av1">SVT-AV1 (CPU)</option>
                <option value="cpu-hevc">x265 (CPU)</option>
                <option value="cpu-h264">x264 (CPU)</option>
              </select>
            </div>
            <div class="shrink-field" style="width:150px">
              <label for="shrink-container">输出容器</label>
              <select id="shrink-container">
                <option value="mp4" selected>MP4（通用+封面）</option>
                <option value="mkv">MKV（全字幕兼容）</option>
              </select>
            </div>
          </div>

          <div class="shrink-field">
            <label style="display:flex;align-items:center;justify-content:space-between">
              <span>输出位置</span>
              <span style="display:inline-flex;align-items:center;gap:5px;color:var(--text);cursor:pointer"><input type="checkbox" id="shrink-same-dir" checked> 与原文件同目录（原名.compressed）</span>
            </label>
            <div class="row" id="shrink-outdir-row" style="gap:6px;display:none">
              <input type="text" id="shrink-outdir" placeholder="选择自定义输出文件夹…" style="flex:1">
              <button type="button" class="ghost small" id="shrink-pick-outdir">选择…</button>
            </div>
          </div>

          <div class="shrink-checks">
            <label><input type="checkbox" id="shrink-preserve" checked> 保留音轨 / 字幕 / 章节（MP4 自动转兼容 AAC 音轨）</label>
            <label><input type="checkbox" id="shrink-faststart" checked> MP4 FastStart 秒开（moov 移至文件头）</label>
            <label><input type="checkbox" id="shrink-cover" checked> MP4 内嵌缩略图封面（无 AV1 解码扩展也能看预览）</label>
            <label><input type="checkbox" id="shrink-cap-src" checked> 防膨胀上限（目标码率不超过源视频 85%）</label>
            <label><input type="checkbox" id="shrink-skip-small"> 自动跳过码率已低于目标档位的视频</label>
          </div>

          <div class="shrink-safe-card">
            <b>🛡 两段式安全替换流程</b><br>
            1. 压缩默认先生成 <code>原名.compressed</code> 副本，原文件一动不动；<br>
            2. 压完后可点「▶ 预览」对比画质，确认满意再点「🔄 替换原文件」；<br>
            3. 替换前自动通过 <b>5 项验片</b>（分辨率 / 时长 / 音轨 / 片尾实解 / 体积更小），旧大文件移入 <b>Windows 回收站</b>，新文件自动接管原名并保留媒体库分组与脚本关联。
          </div>

          <div class="row" style="gap:8px;margin-top:4px">
            <button type="button" id="shrink-start" style="flex:1;padding:10px 14px;font-weight:600">▶ 开始压缩</button>
            <button type="button" id="shrink-cancel" class="ghost" disabled>■ 取消</button>
            <button type="button" id="shrink-open-tasks" class="ghost small" title="查看详细任务日志">📋 日志</button>
          </div>
          <div class="bar" style="margin:2px 0"><i id="shrink-overall-bar"></i></div>
          <div class="muted" id="shrink-status-line" style="font-size:12px">就绪</div>
        </div>
      </div>

      <!-- 从媒体库挑选视频弹窗 -->
      <div class="modal" id="shrink-lib-modal" style="display:none;z-index:250">
        <div class="modal-box" style="width:min(820px,88vw);height:min(78vh,680px);display:flex;flex-direction:column;gap:10px">
          <div class="modal-head">
            <b>从媒体库挑选待压缩视频</b>
            <button type="button" class="ghost small" id="shrink-lib-close">✕ 关闭</button>
          </div>
          <div class="row" style="gap:8px;flex-wrap:wrap">
            <input type="text" id="shrink-lib-search" placeholder="搜索文件名或音乐组…" style="flex:1;min-width:180px">
            <select id="shrink-lib-sort" style="background:#1c222d;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px;font-size:12px">
              <option value="save_desc" selected>按预计可省空间（大 → 小，最值得压）</option>
              <option value="size_desc">按原文件体积（大 → 小）</option>
              <option value="mbps_desc">按当前码率（Mbps 高 → 低）</option>
              <option value="res_desc">按分辨率（4K 优先）</option>
              <option value="dur_desc">按时长（长 → 短）</option>
              <option value="name_asc">按文件名</option>
            </select>
            <label class="muted" style="font-size:12px;cursor:pointer" title="根据当前画质档位 bpp 与视频分辨率/帧率/时长计算，自动隐藏码率已达标或已压过的视频"><input type="checkbox" id="shrink-lib-worth" checked> 仅看值得压缩</label>
            <label class="muted" style="font-size:12px;cursor:pointer"><input type="checkbox" id="shrink-lib-4k"> 仅看 ≥ 2K/4K</label>
            <button type="button" class="ghost small" id="shrink-lib-top20">勾选前 20 个</button>
            <button type="button" class="ghost small" id="shrink-lib-clear">清空勾选</button>
          </div>
          <div class="shrink-lib-list" id="shrink-lib-list"></div>
          <div class="row" style="justify-content:space-between">
            <span class="muted" id="shrink-lib-sel-info" style="font-size:12px">已选 0 个</span>
            <div class="row" style="gap:8px">
              <button type="button" class="ghost small" id="shrink-lib-cancel">取消</button>
              <button type="button" class="small" id="shrink-lib-confirm">＋ 加入压缩列表</button>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- 视频裁剪（可视化缩略图时间框精准剪辑 + 独立片段导出 / 原片覆盖 + Funscript 联动） -->
    <div class="view" id="view-trim">
      <div class="shrink-head">
        <div>
          <h2 style="margin:0">视频裁剪</h2>
          <p class="sub" style="margin:4px 0 0">蓝色外置手柄 <code>◂ ▸</code> 的<b>内侧边线</b>即为精确保留片段（手柄本身不计入片段内），顶部红色 <code>▼</code> 游标可随时自由拖动定位；支持键盘 <code>Space / 小键盘0·5</code> 播放、<code>←/→ / 小键盘4·6</code> ±1秒滑动、<code>Shift+左右 / 小键盘1·3</code> ±5秒、<code>Ctrl+左右 / ,·.</code> 逐帧、<code>I/O / 小键盘7·9</code> 设开头/结束。</p>
        </div>
        <div class="row" style="gap:8px">
          <button type="button" class="ghost small" id="trim-restore-all" style="display:none" title="将列表中所有带 .bak 备份的视频一键还原为原片">↩ 批量用 .bak 还原</button>
          <button type="button" class="ghost small" id="trim-open-tasks" title="查看详细裁剪任务日志">📋 任务日志</button>
        </div>
      </div>

      <!-- 上：全宽视频预览 + 可拖拽缩略图时间框 -->
      <div class="panel trim-stage">
        <div class="trim-player-box">
          <div class="trim-player-empty" id="trim-player-empty">
            <div>先添加视频（点击下方「从媒体库挑选」或「添加外部文件」，或在「原文件」勾选后点「✂ 裁剪」）</div>
            <div style="font-size:11px;opacity:.75">选中任意视频后，此处会加载 0ms 零拷贝画面预览与可拖拽缩略图时间轴</div>
          </div>
          <video id="trim-video" preload="metadata" style="display:none"></video>
        </div>

        <!-- 可视化缩略图时间轴 + 选区框 -->
        <div class="trim-tl-outer" id="trim-tl-outer" style="display:none">
          <div class="row" style="justify-content:space-between;margin-bottom:6px;gap:8px;flex-wrap:wrap">
            <div class="row" style="gap:8px;min-width:0;flex-wrap:wrap">
              <b id="trim-pv-name" style="font-size:13px;max-width:320px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></b>
              <span class="muted" id="trim-pv-clock" style="font-size:12px;font-variant-numeric:tabular-nums">00:00.00 / 00:00.00</span>
              <span id="trim-pv-scripts" style="display:none;font-size:11px;padding:2px 8px;border-radius:999px;background:rgba(75,208,138,.15);color:var(--ok);border:1px solid rgba(75,208,138,.35)"></span>
              <button type="button" class="ghost small" id="trim-pv-add-script" style="padding:2px 8px;font-size:11px" title="为当前视频导入外部 .funscript（支持多轴多选），裁剪时将同步剪辑输出">📎 导入外部脚本</button>
              <button type="button" class="ghost small" id="trim-pv-clear-script" style="display:none;padding:2px 6px;font-size:11px;color:var(--dim)" title="清除当前视频的外挂外部脚本">✕</button>
            </div>
            <div class="trim-range-pill" id="trim-range-pill">保留选区：00:00.00 → 00:00.00 ｜ 片长 0.00s</div>
          </div>

          <div class="trim-tl-scroll" id="trim-tl-scroll">
            <div class="trim-tl-inner" id="trim-tl-inner">
              <div class="trim-tl-stage-col" id="trim-tl-stage-col">
                <div class="trim-tl-ruler" id="trim-tl-ruler" title="点击标尺或拖动红色▼游标跳转预览位置">
                  <div class="trim-tl-head-cap" id="trim-tl-head-cap" style="left:0%" title="拖动红色游标自由定位预览画面（永不被蓝框遮挡）"></div>
                </div>
                <div class="trim-tl-tracks-wrap" id="trim-tl-tracks-wrap">
                  <div class="trim-tl-track" id="trim-tl-track" title="点击任意处定位预览画面">
                    <img class="trim-tl-strip" id="trim-tl-strip" alt="">
                    <div class="trim-tl-bgms" id="trim-tl-bgms"></div>
                    <div class="trim-tl-kfs" id="trim-tl-kfs"></div>
                  </div>
                  <div class="trim-tl-axis-wrap empty" id="trim-tl-axis-wrap" title="点击任意处定位预览画面">
                    <canvas id="trim-tl-axis-cv" style="display:none"></canvas>
                    <span id="trim-tl-axis-empty">暂无脚本轴曲线（可点上方「📎 导入外部脚本」同步展示与剪辑）</span>
                  </div>
                  <div class="trim-tl-mask" id="trim-tl-mask-l" style="left:0;width:0%"></div>
                  <div class="trim-tl-mask" id="trim-tl-mask-r" style="right:0;width:0%"></div>
                  <div class="trim-tl-box" id="trim-tl-box" style="left:0%;width:100%">
                    <div class="trim-box-move-bar" id="trim-box-move" title="按住此处可整体左右平移所选片段区间">↔ 平移选区</div>
                    <div class="trim-tl-handle left" id="trim-h-in" title="外置开头手柄：内侧亮蓝竖线为精确起点（手柄本身不算在片段内）"></div>
                    <div class="trim-tl-handle right" id="trim-h-out" title="外置结束手柄：内侧亮蓝竖线为精确终点（手柄本身不算在片段内）"></div>
                  </div>
                  <div class="trim-tl-head-line" id="trim-tl-head-line" style="left:0%"></div>
                  <div class="trim-tl-tip" id="trim-tl-tip">00:00.00</div>
                </div>
              </div>
            </div>
          </div>

          <div class="trim-axis-legend" id="trim-axis-legend" style="display:none"></div>
          <div class="trim-bgm-bar" id="trim-bgm-bar" style="display:none"></div>

          <div class="trim-transport" style="margin-top:8px">
            <button type="button" class="small" id="trim-btn-play" title="播放 / 暂停 (Space / 小键盘 0·5)">▶ 播放</button>
            <button type="button" class="ghost small" id="trim-btn-loop" title="仅在当前选定的时间框内循环试看，确认剪辑效果">🔁 试看选区</button>
            <span style="width:1px;height:18px;background:var(--line);margin:0 2px"></span>
            <button type="button" class="ghost small" id="trim-step-m5s" title="后退 5 秒 (Shift+← / 小键盘 1)">-5s</button>
            <button type="button" class="ghost small" id="trim-step-m1s" title="后退 1 秒 (← / 小键盘 4)">-1s</button>
            <button type="button" class="ghost small" id="trim-step-m1f" title="后退 1 帧 (Ctrl+← / ,)">-1帧</button>
            <button type="button" class="ghost small" id="trim-step-p1f" title="前进 1 帧 (Ctrl+→ / .)">+1帧</button>
            <button type="button" class="ghost small" id="trim-step-p1s" title="前进 1 秒 (→ / 小键盘 6)">+1s</button>
            <button type="button" class="ghost small" id="trim-step-p5s" title="前进 5 秒 (Shift+→ / 小键盘 3)">+5s</button>
            <span style="width:1px;height:18px;background:var(--line);margin:0 2px"></span>
            <button type="button" class="ghost small" id="trim-mark-start" title="把当前画面位置设为片段开头 (快捷键 I / 小键盘 7)">⏮ 设为开头</button>
            <button type="button" class="ghost small" id="trim-mark-end" title="把当前画面位置设为片段结束 (快捷键 O / 小键盘 9)">⏭ 设为结束</button>
            <button type="button" class="ghost small" id="trim-mark-reset" title="恢复选中整段视频">↺ 全选</button>
            <span style="flex:1"></span>
            <label class="muted" style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;font-size:11px" title="拖动选框手柄靠近金色关键帧刻度时自动吸附，更容易命中无损秒切">
              <input type="checkbox" id="trim-snap-kf"> 🧲 吸附关键帧
            </label>
            <label class="muted" style="display:inline-flex;align-items:center;gap:5px;font-size:11px">
              缩放 <input type="range" id="trim-tl-zoom" min="1" max="10" step="0.5" value="1" style="width:82px;accent-color:var(--accent)"> <span id="trim-tl-zoom-v">1×</span>
            </label>
          </div>
          <div class="muted" style="font-size:11px;margin-top:4px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px">
            <span>💡 蓝色外置手柄 <code>◂ ▸</code> 的<b>内侧竖线</b>之间才是保留片段；顶部红色 <code>▼</code> 为预览游标，点击标尺/缩略图/波形均可自由定位</span>
            <span>快捷键：<code>←/→</code> 或 <code>小键盘 4/6</code> 滑视频(±1s) · <code>小键盘 1/3</code> (±5s) · <code>,/.</code> 逐帧 · <code>I/O</code> 设起止</span>
          </div>
        </div>
      </div>

      <!-- 下：左待裁剪列表 + 右参数与导出 -->
      <div class="trim-bottom-layout">
        <div class="panel" style="display:flex;flex-direction:column;gap:10px">
          <div class="row" style="gap:6px;flex-wrap:wrap">
            <button type="button" id="trim-add-lib" class="small">＋ 从媒体库挑选</button>
            <button type="button" id="trim-add-files" class="ghost small" title="可同时勾选外部视频与 .funscript 脚本文件一起导入">＋ 添加外部文件</button>
            <button type="button" id="trim-add-scripts" class="ghost small" title="为当前视频单独导入外部 .funscript（支持多选多轴），裁剪时同步剪辑">📎 导入外部脚本</button>
            <span style="flex:1"></span>
            <button type="button" id="trim-rm-sel" class="ghost small">移除选中</button>
            <button type="button" id="trim-clear" class="ghost small">清空列表</button>
          </div>
          <div class="shrink-table-wrap" style="max-height:360px">
            <table class="shrink-table">
              <thead>
                <tr>
                  <th style="width:28px"><input type="checkbox" id="trim-check-all"></th>
                  <th>视频文件（点击行载入上方时间轴）</th>
                  <th>时长 / 规格</th>
                  <th>保留选区</th>
                  <th>状态 / 操作</th>
                </tr>
              </thead>
              <tbody id="trim-tbody">
                <tr><td colspan="5" class="muted" style="text-align:center;padding:34px 12px">暂无待裁剪视频。点击上方「从媒体库挑选」或「添加外部文件」，也可在「原文件」勾选后点「✂ 裁剪」。</td></tr>
              </tbody>
            </table>
          </div>
          <div class="row" style="justify-content:space-between;font-size:12px">
            <span class="muted" id="trim-list-stat">共 0 个视频</span>
            <span class="muted" id="trim-probe-tip"></span>
          </div>
        </div>

        <div class="panel shrink-opt-group">
          <div class="shrink-field">
            <label>输出方式</label>
            <div class="trim-outmode" id="trim-outmode-group">
              <label class="on" data-mode="clip">
                <input type="radio" name="trim-outmode" value="clip" checked>
                <b>✂ 导出为独立片段（推荐）</b>
                <span class="muted" style="font-size:11px">生成 <code>原名_clip_起-止.mp4</code>，不动原片，可连续切多段</span>
              </label>
              <label data-mode="overwrite">
                <input type="radio" name="trim-outmode" value="overwrite">
                <b>♻ 覆盖裁剪原片（留 .bak）</b>
                <span class="muted" style="font-size:11px">适合去片头批量清理，自动保留 <code>.bak</code> 可一键还原</span>
              </label>
            </div>
          </div>

          <div class="trim-num-row">
            <div class="shrink-field">
              <label for="trim-in-sec">片段开头（视频定位，如 01:12.40）</label>
              <input type="text" id="trim-in-sec" value="00:00.00" placeholder="00:00.00" title="支持输入 分:秒.百分秒（如 04:18.40）或纯秒数（如 258.4），回车确认">
            </div>
            <div class="shrink-field">
              <label for="trim-out-sec">片段结束（视频定位，如 05:30.00）</label>
              <input type="text" id="trim-out-sec" value="00:00.00" placeholder="00:00.00" title="支持输入 分:秒.百分秒（如 06:47.00）或纯秒数，留空/0 表示到片尾">
            </div>
          </div>

          <div class="row" style="gap:10px">
            <div class="shrink-field" style="flex:1">
              <label for="trim-mode">裁剪引擎</label>
              <select id="trim-mode">
                <option value="smart" selected>智能：关键帧对齐→无损秒切，否则 GPU 精准重编码</option>
                <option value="reencode">精准帧级重编码（GPU 优先，任意小数帧级准确）</option>
                <option value="copy">强制无损流拷贝（按最近关键帧秒切，最快）</option>
              </select>
            </div>
            <div class="shrink-field" style="width:155px">
              <label for="trim-preset">重编码档位</label>
              <select id="trim-preset">
                <option value="balanced" selected>均衡 · 推荐 (p4)</option>
                <option value="fast">最快 (p1)</option>
                <option value="quality">最高画质 (p6)</option>
              </select>
            </div>
          </div>

          <div class="shrink-checks">
            <label id="trim-keep-bak-row" style="display:none"><input type="checkbox" id="trim-keep-bak" checked> 覆盖模式保留 <code>.bak</code> 原片备份（重复微调基于原片不二次损画质）</label>
            <label><input type="checkbox" id="trim-sync-scripts" checked> 同步裁剪关联 Funscript（独立片段自动生成配套脚本，覆盖模式自动留备份）</label>
          </div>

          <div class="row" style="gap:8px;margin-top:4px">
            <button type="button" id="trim-start-btn" style="flex:1;padding:10px 14px;font-weight:600">✂ 导出所选片段</button>
            <button type="button" id="trim-cancel-btn" class="ghost" disabled>■ 取消</button>
          </div>
          <div class="bar" style="margin:2px 0"><i id="trim-overall-bar"></i></div>
          <div class="muted" id="trim-status-line" style="font-size:12px">就绪</div>
        </div>
      </div>

      <!-- 从媒体库挑选待裁剪视频弹窗 -->
      <div class="modal" id="trim-lib-modal" style="display:none;z-index:250">
        <div class="modal-box" style="width:min(780px,88vw);height:min(76vh,640px);display:flex;flex-direction:column;gap:10px">
          <div class="modal-head">
            <b>从媒体库挑选待裁剪视频</b>
            <button type="button" class="ghost small" id="trim-lib-close">✕ 关闭</button>
          </div>
          <div class="row" style="gap:8px;flex-wrap:wrap">
            <input type="text" id="trim-lib-search" placeholder="搜索文件名或音乐组…" style="flex:1;min-width:180px">
            <button type="button" class="ghost small" id="trim-lib-clear">清空勾选</button>
          </div>
          <div class="shrink-lib-list" id="trim-lib-list"></div>
          <div class="row" style="justify-content:space-between">
            <span class="muted" id="trim-lib-sel-info" style="font-size:12px">已选 0 个</span>
            <div class="row" style="gap:8px">
              <button type="button" class="ghost small" id="trim-lib-cancel">取消</button>
              <button type="button" class="small" id="trim-lib-confirm">＋ 加入裁剪列表</button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </main>

  <!-- 右下角任务加载指示器（点击直达任务中心） -->
  <div id="task-spinner" class="hidden" title="点击查看任务中心">
    <div class="spinner-ring"></div>
    <div class="task-hover">
      <div class="th-title" id="task-hover-title">任务处理中</div>
      <div class="th-stage" id="task-hover-stage"></div>
      <div class="th-bar"><div id="task-hover-fill"></div></div>
      <div class="th-count" id="task-hover-count"></div>
      <div class="th-meta" id="task-hover-meta"></div>
    </div>
  </div>
</div>

<div class="modal" id="preview-modal" style="display:none">
  <div class="modal-box">
    <div class="modal-head"><b id="preview-name"></b><button class="ghost small" id="preview-close">✕ 关闭</button></div>
    <div class="modal-body">
      <div class="pv pv-skel2d">
        <div class="pv-title">骨架动作预览（叠加在片段上，带声音）</div>
        <div class="skel-stage">
          <video id="skel-video" playsinline preload="auto"></video>
          <canvas id="skel-canvas"></canvas>
        </div>
      </div>
      <div class="pv pv-other"><div class="pv-title">原视频</div><video id="pv-video" playsinline></video></div>
      <div class="pv pv-other"><div class="pv-title">动作片段（前 20 秒）</div><video id="pv-clip" playsinline></video></div>
      <div class="pv pv-other"><div class="pv-title">提取的音频</div><audio id="pv-audio" controls></audio></div>
      <div class="pv pv-other" id="pv-fs-wrap" style="display:none">
        <div class="pv-title" id="pv-fs-title">Funscript 动作曲线</div>
        <canvas id="pv-fs-canvas" height="120"></canvas>
      </div>
    </div>
  </div>
</div>

<div class="modal" id="detail-modal" style="display:none">
  <div class="modal-box detail-box">
    <div class="modal-head">
      <b id="detail-name"></b>
      <div class="modal-head-right">
        <label class="osr-sync-lbl" title="播放详情视频时同步关联脚本到 OSR 设备"><input type="checkbox" id="detail-osr-sync"> 联动 OSR</label>
        <select id="detail-speed" class="speed-sel" title="播放速度（0.25x ~ 1x）">
          <option value="0.25">0.25x</option>
          <option value="0.5">0.5x</option>
          <option value="0.75">0.75x</option>
          <option value="1" selected>1x</option>
        </select>
        <button class="ghost small" id="detail-close">✕ 关闭</button>
      </div>
    </div>
    <div class="detail-body">
      <video id="detail-video" class="detail-thumb" playsinline preload="metadata"></video>
      <div class="detail-info" id="detail-info"></div>
    </div>
    <div class="panel" id="detail-bgm-panel" style="margin-top:8px">
      <div class="script-head">
        <b>多曲 BGM 识别与建议时间定位</b>
        <span id="detail-bgm-status" class="muted">未检测到多曲</span>
        <button id="detail-detect-bgm-btn" class="ghost small" style="margin-left:auto" title="用本地星座指纹索引即时分析本视频包含的已知曲目及建议起止时间">🔍 检测多曲分段</button>
      </div>
      <div id="detail-bgm-list" class="bgm-seg-list" style="display:none"></div>
    </div>
    <div class="panel" id="script-panel">
      <div class="script-head"><b>脚本管理</b><span id="script-status" class="muted">加载中…</span></div>
      <div class="row" style="gap:8px;margin-top:10px;flex-wrap:wrap">
        <button id="script-select-btn" class="ghost small">切换/关联脚本</button>
        <button id="script-import-btn" class="ghost small">导入源脚本</button>
        <button id="script-validate-btn" class="ghost small">校验脚本</button>
        <button id="script-export-btn" class="ghost small">导出脚本</button>
        <button id="script-history-btn" class="ghost small">历史与回滚</button>
        <button id="detail-funscript" class="small">脚本编辑器</button>
      </div>
    </div>
    <div class="row detail-actions" style="margin-top:6px">
      <label class="muted">移动音乐组</label>
      <div class="msel" style="flex:1">
        <input id="detail-move-search" placeholder="搜索分组名，留空=新建分组" style="width:100%;box-sizing:border-box;background:#1c222d;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px">
        <div id="detail-move-list" class="msel-panel" style="width:100%"></div>
      </div>
      <button id="detail-move-btn" class="ghost small">移入此组</button>
      <button id="detail-split-btn" class="ghost small" title="将该视频从当前音乐组中单独拆出为新分组">✂ 拆出为新组</button>
    </div>
    <div class="row detail-actions">
      <button id="detail-preview">预览</button>
      <button id="detail-reveal" class="ghost">打开文件夹</button>
      <button id="detail-reextract" class="ghost">重新提取</button>
      <button id="detail-delete" class="ghost" style="color:var(--bad)">删除</button>
    </div>
  </div>
</div>

<div class="modal" id="script-select-modal" style="display:none">
  <div class="modal-box" style="width:min(880px,56vw);max-height:90vh;display:flex;flex-direction:column">
    <div class="modal-head"><b>选择源脚本</b><button class="ghost small" id="script-select-close">✕ 关闭</button></div>
    <div class="row" style="gap:8px;flex-wrap:wrap;margin:10px 0">
      <input id="ss-name" placeholder="文件名搜索" style="flex:1;min-width:140px;background:#1c222d;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px">
      <select id="ss-music" style="background:#1c222d;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px"><option value="">全部音乐组</option></select>
      <select id="ss-dance" style="background:#1c222d;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px"><option value="">全部动作组</option></select>
    </div>
    <div id="ss-list" style="overflow:auto;flex:1;display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px;align-content:start"></div>
  </div>
  <div class="ss-preview-panel">
    <b>当前要关联的视频</b>
    <div id="ss-cur-name" class="muted" style="margin:6px 0"></div>
    <video id="ss-cur-video" autoplay loop muted playsinline style="width:100%;border-radius:8px;background:#000;max-height:460px"></video>
    <div id="ss-cur-info" class="muted" style="margin-top:8px;font-size:12px"></div>
  </div>
</div>

<div class="modal" id="compare-modal" style="display:none">
  <div class="modal-box cmp-box">
    <div class="modal-head">
      <b id="compare-name"></b>
      <div class="modal-head-right">
        <label class="osr-sync-lbl" title="对比播放时将源脚本 6 轴实时输出到 OSR 设备"><input type="checkbox" id="cmp-osr-sync"> 联动 OSR</label>
        <select id="cmp-speed" class="speed-sel" title="同步播放速度（0.25x ~ 1x）">
          <option value="0.25">0.25x</option>
          <option value="0.5">0.5x</option>
          <option value="0.75">0.75x</option>
          <option value="1" selected>1x</option>
        </select>
        <button class="ghost small" id="compare-close">✕ 关闭</button>
      </div>
    </div>
    <div class="cmp-videos">
      <div class="panel"><b>当前视频</b><video id="cmp-v1" playsinline preload="metadata" style="width:100%;max-height:360px;background:#000;border-radius:8px"></video></div>
      <div class="panel"><b>源视频</b><video id="cmp-v2" playsinline preload="metadata" style="width:100%;max-height:360px;background:#000;border-radius:8px"></video></div>
    </div>
    <div class="cmp-bottom">
      <div class="panel">
        <b>OSR6 虚拟播放</b>
        <div id="cmp-osr6" style="height:260px;background:#0a0d12;border-radius:8px;overflow:hidden;margin-top:6px"></div>
        <div id="cmp-osr6-status" class="muted" style="margin-top:6px;font-size:12px;font-family:monospace"></div>
      </div>
      <div class="panel">
        <b>六轴实时动态进度</b>
        <div id="cmp-axes"></div>
      </div>
    </div>
    <div class="row" style="margin-top:12px;justify-content:flex-end;gap:8px">
      <button id="cmp-activate">激活此脚本</button>
    </div>
  </div>
</div>

<div class="modal" id="play-modal" style="display:none">
  <div class="modal-box">
    <div class="modal-head">
      <b id="play-name"></b>
      <div class="modal-head-right">
        <label class="osr-sync-lbl" title="播放原片时自动同步关联 funscript 到 OSR 设备"><input type="checkbox" id="play-osr-sync"> 联动 OSR</label>
        <select id="play-speed" class="speed-sel" title="播放速度（0.25x ~ 1x）">
          <option value="0.25">0.25x</option>
          <option value="0.5">0.5x</option>
          <option value="0.75">0.75x</option>
          <option value="1" selected>1x</option>
        </select>
        <button class="ghost small" id="play-close">✕ 关闭</button>
      </div>
    </div>
    <video id="play-video" playsinline style="width:100%;max-height:72vh;background:#000;border-radius:8px"></video>
  </div>
</div>

<div class="modal" id="history-modal" style="display:none">
  <div class="modal-box">
    <div class="modal-head"><b id="history-title">脚本历史与回滚</b><button class="ghost small" id="history-close">✕ 关闭</button></div>
    <p class="muted" style="margin:0 0 10px">每次从详情页直接写回前都会自动保留旧脚本快照，可随时回滚到任意版本或原始源脚本备份。</p>
    <div id="history-list"></div>
  </div>
</div>

<div id="tooltip"></div>
<script>
const $ = s => document.querySelector(s);
const st = { configured:false, view:"list", thumbSize:"m", anim:true, filterCat:null, timer:null, videos:[], videoMap:new Map(), cats:[], sel:new Set(), selFolders:new Set(), search:"", fMusic:new Set(), fDance:new Set(), fStatus:"all", fsLevel:"all", fsAxes:[], fsMaxAt:1, cacheDir:"", detailId:null, running:false, activeView:"library", prevView:"library", scrollByView:{}, _restoringScroll:false, _restoreSeq:0, dirty:{ library:true, music:true, dance:true }, loaded:{ library:false, music:false, dance:false } };
function markDataDirty(...views) {
  const list = views.length ? views : ["library", "music", "dance"];
  list.forEach(k => { if (k in st.dirty) st.dirty[k] = true; });
}

async function api(path, opts) { const r = await fetch(path, opts); return r.json(); }
async function post(path, body) { return api(path, {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body||{})}); }

function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));}
let _dcToastTimer = null;
function toast(msg, kind = "info") {
  let el = document.getElementById("dc-toast");
  if (!el) {
    el = document.createElement("div");
    el.id = "dc-toast";
    el.style.cssText = "position:fixed;left:50%;top:52px;transform:translateX(-50%) translateY(-8px);z-index:99999;padding:8px 16px;border-radius:8px;font-size:13px;line-height:1.4;color:#eef3fb;background:rgba(16,21,30,.95);border:1px solid rgba(91,140,255,.45);box-shadow:0 8px 28px rgba(0,0,0,.55);pointer-events:none;opacity:0;transition:opacity .18s ease,transform .18s ease;max-width:min(560px,88vw);word-break:break-all;";
    document.body.appendChild(el);
  }
  const borders = { ok: "rgba(61,214,140,.65)", warn: "rgba(240,180,41,.68)", err: "rgba(240,96,96,.72)", info: "rgba(91,140,255,.55)" };
  el.style.borderColor = borders[kind] || borders.info;
  el.textContent = String(msg || "");
  el.style.opacity = "1";
  el.style.transform = "translateX(-50%) translateY(0)";
  if (_dcToastTimer) clearTimeout(_dcToastTimer);
  _dcToastTimer = setTimeout(() => {
    el.style.opacity = "0";
    el.style.transform = "translateX(-50%) translateY(-8px)";
  }, 2600);
}
function fmtDateTime(raw, compact = false) {
  if (!raw) return "";
  const s = String(raw).trim();
  const d = new Date(s);
  if (isNaN(d.getTime())) {
    const clean = s.replace("T", " ").replace(/([+-]\d{2}:?\d{2}|Z)$/i, "");
    return compact ? clean.slice(5, 16) : clean;
  }
  const pad = n => String(n).padStart(2, "0");
  const mm = pad(d.getMonth() + 1);
  const dd = pad(d.getDate());
  const hh = pad(d.getHours());
  const mi = pad(d.getMinutes());
  if (compact) return `${mm}-${dd} ${hh}:${mi}`;
  return `${d.getFullYear()}-${mm}-${dd} ${hh}:${mi}:${pad(d.getSeconds())}`;
}
function fmtDurationSec(sec) {
  if (sec == null || !isFinite(sec)) return "";
  const s = Math.max(0, Math.round(sec));
  if (s < 60) return `${s}秒`;
  const m = Math.floor(s / 60), r = s % 60;
  if (m < 60) return r ? `${m}分${String(r).padStart(2, "0")}秒` : `${m}分钟`;
  const h = Math.floor(m / 60), rm = m % 60;
  return `${h}小时${rm}分`;
}
// 按 z-index 从低到高的弹窗层级；打开高层弹窗时自动暂停底层全部动图/视频
const _MODAL_ORDER = ["detail-modal", "preview-modal", "script-select-modal", "compare-modal", "history-modal", "play-modal"];
function _topModalEl() {
  for (let i = _MODAL_ORDER.length - 1; i >= 0; i--) {
    const el = document.getElementById(_MODAL_ORDER[i]);
    if (el && el.style.display && el.style.display !== "none") return el;
  }
  return null;
}
function _thumbAllowedToPlay(v) {
  if (!v || !v.isConnected) return false;
  const fsEl = document.fullscreenElement;
  if (fsEl) return fsEl.contains(v);
  const top = _topModalEl();
  if (top) return top.contains(v);
  const view = v.closest(".view");
  return !view || view.classList.contains("active");
}
function _notifyEditorVisibility(visible) {
  const f = document.getElementById("funscript-tool-frame");
  if (!f || !f.contentWindow) return;
  try { f.contentWindow.postMessage({ type: "editor-visibility", visible: !!visible }, "*"); } catch (e) {}
}
const SCROLL_IDLE_MS = 180;
const OCCLUDED_UNLOAD_DELAY_MS = 10000;
const _inViewThumbs = new Set();
const _playingThumbs = new Set();
let _thumbSyncRaf = null;
let _isScrolling = false;
let _scrollIdleTimer = null;
let _occludedUnloadTimer = null;
function _cancelOccludedUnload() {
  if (_occludedUnloadTimer) { clearTimeout(_occludedUnloadTimer); _occludedUnloadTimer = null; }
}
function _unloadOccludedThumbs() {
  _occludedUnloadTimer = null;
  document.querySelectorAll("video.thumb-media, video.ss-thumb").forEach(m => {
    if (!_thumbAllowedToPlay(m)) _unloadThumb(m);
  });
}
function _onThumbContainerScroll() {
  _isScrolling = true;
  if (_scrollIdleTimer) clearTimeout(_scrollIdleTimer);
  _scrollIdleTimer = setTimeout(() => {
    _scrollIdleTimer = null;
    _isScrolling = false;
    _scheduleThumbSync();
  }, SCROLL_IDLE_MS);
}
function _unloadThumb(v) {
  if (!v) return;
  _playingThumbs.delete(v);
  try { v.pause(); } catch (e) {}
  if (v.getAttribute("src")) {
    try { v.removeAttribute("src"); v.load(); } catch (e) {}
  }
}
function _cleanupThumbsIn(container) {
  if (!container) return;
  container.querySelectorAll("video.thumb-media, video.ss-thumb").forEach(v => {
    try { _thumbObs.unobserve(v); } catch (e) {}
    _inViewThumbs.delete(v);
    _unloadThumb(v);
  });
}
function _flushThumbPlayback() {
  _thumbSyncRaf = null;
  if (_isScrolling) return;
  if (document.fullscreenElement) {
    for (const v of [..._playingThumbs]) _unloadThumb(v);
    return;
  }
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 800;
  const mainEl = document.querySelector("main");
  const ssEl = document.getElementById("ss-list");
  const mainRect = mainEl ? mainEl.getBoundingClientRect() : { top: 0, bottom: vh, left: 0, right: vw };
  const ssRect = (ssEl && ssEl.offsetParent) ? ssEl.getBoundingClientRect() : null;
  const keep = new Set();

  for (const v of _inViewThumbs) {
    if (!v.isConnected) { _inViewThumbs.delete(v); _playingThumbs.delete(v); continue; }
    if (!_thumbAllowedToPlay(v)) continue;
    const r = v.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) continue;
    const box = (ssRect && ssEl.contains(v)) ? ssRect : mainRect;
    const top = Math.max(0, box.top);
    const bottom = Math.min(vh, box.bottom);
    const left = Math.max(0, box.left);
    const right = Math.min(vw, box.right);
    const inFrame = r.bottom > top && r.top < bottom && r.right > left && r.left < right;
    if (inFrame) {
      keep.add(v);
    } else {
      _unloadThumb(v);
    }
  }
  for (const v of [..._playingThumbs]) {
    if (!keep.has(v)) {
      _unloadThumb(v);
    }
  }
  for (const v of keep) {
    if (!v.getAttribute("src") && v.dataset.src) {
      if (v.dataset.fallback && v.dataset.src !== v.dataset.fallback) {
        v.onerror = () => { v.onerror = null; v.src = v.dataset.fallback; v.play().catch(() => {}); };
      }
      v.src = v.dataset.src;
    }
    _playingThumbs.add(v);
    if (v.paused) v.play().catch(() => {});
  }
}
function _scheduleThumbSync() {
  if (_isScrolling) return;
  if (!_thumbSyncRaf) _thumbSyncRaf = requestAnimationFrame(_flushThumbPlayback);
}
const _ssListEl = document.getElementById("ss-list");
if (_ssListEl) _ssListEl.addEventListener("scroll", _onThumbContainerScroll, { passive: true });
function syncMediaPlayback() {
  if (_scrollIdleTimer) { clearTimeout(_scrollIdleTimer); _scrollIdleTimer = null; }
  _isScrolling = false;
  _cancelOccludedUnload();
  const fsEl = document.fullscreenElement || null;
  document.body.classList.toggle("stage-fullscreen", !!fsEl);
  const top = _topModalEl();
  const fsActive = !!document.getElementById("view-funscript")?.classList.contains("active");
  const heavyModal = !!(top && top.id === "compare-modal");
  let hasDeferredThumbs = false;
  // 脚本编辑器被全屏/弹窗遮挡或切到其它主页面时暂停内部视频与波形/3D重绘
  _notifyEditorVisibility(fsActive && !top && !fsEl);
  // 1. 被遮挡区域分级处理：
  //    - 进入任意视频全屏、非当前主页面（含切到脚本编辑器）或重负载对比弹窗：上一屏全部动图立即彻底卸载 src 释放显存/硬解
  //    - 普通弹窗（详情/预览/选择等）：动图先仅 pause() 以便短暂停留秒恢复，超过 10 秒再彻底卸载
  //    - 非当前全屏容器内的其它播放器：立即 pause() 释放解码器并保留播放进度
  document.querySelectorAll("video, audio").forEach(m => {
    const isThumb = !!(m.classList && (m.classList.contains("thumb-media") || m.classList.contains("ss-thumb")));
    if (fsEl) {
      if (fsEl.contains(m)) return;
      if (isThumb) _unloadThumb(m);
      else { try { m.pause(); } catch (e) {} }
      return;
    }
    const view = m.closest(".view");
    const inInactiveView = !!(view && !view.classList.contains("active"));
    const occludedByModal = !!(top && !top.contains(m));
    if (!inInactiveView && !occludedByModal) return;
    if (isThumb) {
      if (inInactiveView || fsActive || heavyModal) {
        _unloadThumb(m);
      } else {
        _playingThumbs.delete(m);
        try { m.pause(); } catch (e) {}
        if (m.getAttribute("src")) hasDeferredThumbs = true;
      }
    } else {
      try { m.pause(); } catch (e) {}
    }
  });
  if (fsEl) return;
  if (hasDeferredThumbs) {
    _occludedUnloadTimer = setTimeout(_unloadOccludedThumbs, OCCLUDED_UNLOAD_DELAY_MS);
  }
  // 2. 恢复当前顶层可见区域内、处于可视框架中的全部动图缩略图
  if (top && top.id === "script-select-modal") {
    const curV = document.getElementById("ss-cur-video");
    if (curV && curV.getAttribute("src")) curV.play().catch(() => {});
  }
  if (top || !fsActive) _scheduleThumbSync();
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    _cancelOccludedUnload();
    document.querySelectorAll("video.thumb-media, video.ss-thumb").forEach(_unloadThumb);
  } else {
    syncMediaPlayback();
  }
});

const _thumbObs = new IntersectionObserver((entries) => {
  let hasEnter = false;
  for (const e of entries) {
    const v = e.target;
    if (e.isIntersecting) {
      v.dataset.inView = "1";
      _inViewThumbs.add(v);
      hasEnter = true;
    } else {
      v.dataset.inView = "0";
      _inViewThumbs.delete(v);
      _unloadThumb(v);
    }
  }
  if (hasEnter && !_isScrolling) _scheduleThumbSync();
}, { rootMargin: "0px" });
function observeThumb(v) { if (v) _thumbObs.observe(v); }
function statusBadge(s) {
  const m = {ok:["done","识别完成"], no_pose:["np","无骨架"], extracting:["extracting","识别中"], pending:["","待识别"], error:["np","出错"]}[s]||["",""];
  return `<span class="badge ${m[0]}">${m[1]||s}</span>`;
}
function stateBadge(label, state) {
  const v = parseInt(state || 0);
  const cls = v >= 2 ? "done" : (v === 1 ? "extracting" : "np");
  const txt = v >= 2 ? "完成" : (v === 1 ? "提取中" : "未提取");
  return `<span class="badge ${cls}">${label}·${txt}</span>`;
}
function confirm2(first, second) {
  if (!confirm(first)) return false;
  return confirm(second);
}
function funscriptBadge(v) {
  const n = v.funscript_count || 0;
  if (n <= 0) return `<span class="badge fs-none">无脚本</span>`;
  if (n === 1) return `<span class="badge fs-single">单轴</span>`;
  return `<span class="badge fs-multi">多轴×${n}</span>`;
}

// ---- 导航与页面滚动位置记忆 ----
const _VIEW_LABELS = { library:"原文件", files:"文件管理", player:"播放", music:"音频分组", dance:"动作分组", tasks:"任务", pelvis:"骨盆随动", shrink:"视频压缩", trim:"视频裁剪", osr:"OSR 设备", settings:"设置" };

// 动作分组侧边栏菜单显隐（默认隐藏，在设置页手动开启）
const _DANCE_NAV_KEY = "dc_show_dance_nav";
function _applyDanceNavVisibility() {
  let show = false;
  try { show = localStorage.getItem(_DANCE_NAV_KEY) === "1"; } catch {}
  const navBtn = document.getElementById("nav-dance");
  const optCb = document.getElementById("opt-show-dance-nav");
  if (navBtn) navBtn.style.display = show ? "" : "none";
  if (optCb) optCb.checked = show;
  if (!show && st.activeView === "dance") switchView("library");
}
document.getElementById("opt-show-dance-nav")?.addEventListener("change", e => {
  try { localStorage.setItem(_DANCE_NAV_KEY, e.target.checked ? "1" : "0"); } catch {}
  _applyDanceNavVisibility();
});
_applyDanceNavVisibility();
const _mainEl = document.querySelector("main");
if (_mainEl) {
  _mainEl.addEventListener("scroll", () => {
    if (st.activeView && st.activeView !== "funscript" && st.activeView !== "player" && !st._restoringScroll) {
      st.scrollByView[st.activeView] = _mainEl.scrollTop;
    }
    if (st.activeView === "library") _vlistScheduleUpdate();
    if (!st._restoringScroll) _onThumbContainerScroll();
  }, { passive: true });
}
window.addEventListener("resize", () => {
  if (st.activeView === "library") _vlistScheduleUpdate(true);
  if (st.activeView === "player" && typeof _playerScheduleWindow === "function") _playerScheduleWindow(true);
  _scheduleThumbSync();
}, { passive: true });
function _saveCurrentScroll() {
  if (_mainEl && st.activeView && st.activeView !== "funscript" && st.activeView !== "player" && !st._restoringScroll) {
    st.scrollByView[st.activeView] = _mainEl.scrollTop;
  }
}
function _restoreViewScroll(name) {
  if (!_mainEl || !name || name === "funscript" || name === "player" || st.activeView !== name) {
    st._restoringScroll = false;
    return;
  }
  const y = Number(st.scrollByView[name] || 0);
  const seq = ++st._restoreSeq;
  st._restoringScroll = true;
  _mainEl.scrollTop = y;
  requestAnimationFrame(() => {
    if (st._restoreSeq !== seq) return;
    if (st.activeView === name) {
      _mainEl.scrollTop = y;
      if (name === "library") _vlistRenderWindow(false);
    }
    requestAnimationFrame(() => {
      if (st._restoreSeq !== seq) return;
      if (st.activeView === name) {
        _mainEl.scrollTop = y;
        if (name === "library") _vlistRenderWindow(false);
      }
      st._restoringScroll = false;
    });
  });
}
function _updateFsBackBtn() {
  const btn = document.getElementById("funscript-tool-back");
  if (!btn) return;
  if (st.prevView && st.prevView !== "funscript") {
    btn.textContent = "← 返回" + (_VIEW_LABELS[st.prevView] || "");
    btn.style.display = "";
  } else {
    btn.style.display = "none";
  }
}
document.querySelectorAll(".nav").forEach(b => b.addEventListener("click", () => switchView(b.dataset.view)));
document.getElementById("btn-settings").addEventListener("click", () => switchView("settings"));
document.getElementById("funscript-tool-back").addEventListener("click", () => {
  switchView(st.prevView && st.prevView !== "funscript" ? st.prevView : "library");
});
document.getElementById("anim-btn").addEventListener("click", () => {
  _saveCurrentScroll();
  st.anim = !st.anim;
  $("#anim-btn").textContent = "缩略图：" + (st.anim ? "动图" : "静态");
  markDataDirty("music", "dance");
  if (document.getElementById("view-library").classList.contains("active")) { renderVideos(); _restoreViewScroll("library"); }
  if (document.getElementById("view-music").classList.contains("active")) loadGroups("music");
  if (document.getElementById("view-dance").classList.contains("active")) loadGroups("dance");
});
async function switchView(name, opts) {
  const oldView = st.activeView;
  if (oldView && oldView !== name) {
    _saveCurrentScroll();
    if (name === "funscript" && oldView !== "funscript") st.prevView = oldView;
  }
  st._restoringScroll = true;
  st.activeView = name;
  document.querySelectorAll(".nav").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.getElementById("view-"+name).classList.add("active");
  _updateFsBackBtn();
  if (_mainEl && name !== "funscript" && name !== "player" && name !== "extplayer" && name !== "files") {
    _mainEl.scrollTop = Number(st.scrollByView[name] || 0);
  }
  try {
    const force = !!(opts && opts.force);
    if (name==="music" && (force || st.dirty.music || !st.loaded.music)) await loadGroups("music");
    if (name==="dance" && (force || st.dirty.dance || !st.loaded.dance)) await loadGroups("dance");
    if (name==="library" && (force || st.dirty.library || !st.loaded.library)) await refreshLibrary();
    if (name==="files") await fmLoadOverview();
    if (name==="player") {
      if (!st.videos.length || st.dirty.library) await refreshLibrary();
      playerEnsureReady(opts || null, oldView === "funscript");
    }
    if (name==="extplayer") {
      await extPlayerEnterView();
    }
    if (name==="settings") await refreshConfig();
    if (name==="tasks") await loadTasks();
    if (name==="osr") await osrRefreshUI(true);
    if (name==="pelvis") {
      if (!st.videos.length || st.dirty.library) await refreshLibrary();
      await pelvisEnterView();
    }
    if (name==="shrink") await shrinkEnterView();
    if (name==="trim") await trimEnterView();
    if (name==="funscript" && !(opts && opts.skipLoad)) {
      const f = document.getElementById("funscript-tool-frame");
      if (f && (!f.getAttribute("src") || f.getAttribute("src") === "about:blank")) {
        loadFunscriptTool(null);
      }
    }
  } finally {
    if (st.activeView === name) {
      if (name !== "funscript" && name !== "player" && name !== "extplayer" && name !== "files") _restoreViewScroll(name);
      else st._restoringScroll = false;
    }
    syncMediaPlayback();
  }
}
function _syncFunscriptBarState(info) {
  const sInfo = document.getElementById("fs-bar-script-info");
  const mInfo = document.getElementById("fs-bar-media-info");
  const hint = document.getElementById("funscript-tool-hint");
  if (info) {
    if (sInfo && info.scriptText) { sInfo.textContent = info.scriptText; sInfo.title = info.scriptText; }
    if (mInfo && info.mediaText) { mInfo.textContent = info.mediaText; mInfo.title = info.mediaText; }
    const hasAny = !!(info.hasScript || info.hasMedia || st.funscriptVideoId != null);
    if (hint) hint.style.display = hasAny ? "none" : "";
    const pill = document.getElementById("fs-osr-pill");
    const chk = document.getElementById("fs-osr-sync");
    const txt = document.getElementById("fs-osr-text");
    const estop = document.getElementById("fs-osr-estop-btn");
    if (chk) chk.checked = !!info.osrChecked;
    if (txt && info.osrLabel) txt.textContent = info.osrLabel;
    if (pill) {
      pill.classList.toggle("connected", !!info.osrConnected);
      pill.classList.toggle("active", !!(info.osrConnected && info.osrChecked));
    }
    if (estop) estop.style.display = info.osrConnected ? "" : "none";
  }
}
function _postToEditor(payload) {
  const f = document.getElementById("funscript-tool-frame");
  if (f && f.contentWindow) {
    try { f.contentWindow.postMessage(payload, "*"); } catch (e) {}
  }
}
function loadFunscriptTool(videoId) {
  const f = document.getElementById("funscript-tool-frame");
  if (!f) return;
  const vid = (videoId != null) ? videoId : null;
  st.funscriptVideoId = vid;
  f.src = "/tool/funscript" + (vid != null ? ("?video_id=" + vid + "&t=" + Date.now()) : "?t=" + Date.now());
  const hint = document.getElementById("funscript-tool-hint");
  const sInfo = document.getElementById("fs-bar-script-info");
  const mInfo = document.getElementById("fs-bar-media-info");
  if (vid != null) {
    const vname = ((st.videos.find(v=>v.id===vid)||{}).name || ("视频 #" + vid));
    if (mInfo) { mInfo.textContent = vname; mInfo.title = vname; }
    if (sInfo) sInfo.textContent = "加载中…";
    if (hint) hint.style.display = "none";
  } else {
    if (sInfo) sInfo.textContent = "点击/拖拽 .funscript";
    if (mInfo) mInfo.textContent = "点击/拖拽音视频";
    if (hint) {
      hint.textContent = "未选中视频（可手动加载脚本，或从详情页点「脚本编辑器」自动加载）";
      hint.style.display = "";
    }
  }
}
(function initFunscriptBarBindings() {
  const bindDrop = (elId, pickType, dropType) => {
    const el = document.getElementById(elId);
    if (!el) return;
    el.addEventListener("click", () => _postToEditor({ type: pickType }));
    el.addEventListener("dragover", e => { e.preventDefault(); el.classList.add("dragover"); });
    el.addEventListener("dragleave", () => el.classList.remove("dragover"));
    el.addEventListener("drop", e => {
      e.preventDefault();
      el.classList.remove("dragover");
      const files = Array.from(e.dataTransfer?.files || []);
      if (files.length) _postToEditor({ type: dropType, files });
    });
  };
  bindDrop("fs-bar-script-drop", "editor-pick-script", "editor-drop-script");
  bindDrop("fs-bar-media-drop", "editor-pick-media", "editor-drop-media");
  document.getElementById("fs-osr-sync")?.addEventListener("change", e => {
    _postToEditor({ type: "editor-osr-sync-set", checked: !!e.target.checked });
  });
  document.getElementById("fs-osr-panel-btn")?.addEventListener("click", () => switchView("osr"));
  document.getElementById("fs-osr-estop-btn")?.addEventListener("click", () => _postToEditor({ type: "editor-osr-estop" }));
})();
document.getElementById("funscript-tool-clear").addEventListener("click", () => loadFunscriptTool(null));
document.getElementById("funscript-tool-reload").addEventListener("click", () => loadFunscriptTool(st.funscriptVideoId));

// ---- 设置 ----
function switchSettingsTab(tabKey) {
  const nav = document.getElementById("settings-nav");
  if (!nav) return;
  nav.querySelectorAll(".settings-tab").forEach(b => {
    b.classList.toggle("active", b.dataset.stab === tabKey);
  });
  document.querySelectorAll("#view-settings .settings-pane").forEach(p => {
    p.classList.toggle("active", p.dataset.spane === tabKey);
  });
}
document.getElementById("settings-nav")?.addEventListener("click", e => {
  const btn = e.target.closest(".settings-tab[data-stab]");
  if (btn) switchSettingsTab(btn.dataset.stab);
});
document.getElementById("btn-save-cache").addEventListener("click", async () => {
  if (!st.cacheDir) { $("#cache-hint").textContent = "请先选择缓存目录"; $("#cache-hint").style.color="var(--bad)"; return; }
  const r = await post("/api/config/set", {cache_dir: st.cacheDir});
  if (!r.ok) { $("#cache-hint").textContent = "✗ " + (r.error||"失败"); $("#cache-hint").style.color="var(--bad)"; return; }
  $("#cache-hint").textContent = "✓ 已启用：" + r.cache_dir; $("#cache-hint").style.color="var(--ok)";
  markDataDirty();
  st.loaded.library = st.loaded.music = st.loaded.dance = false;
  await refreshConfig(); switchView("library", { force: true });
});
document.getElementById("btn-pick-cache").addEventListener("click", async () => {
  const r = await post("/api/pick_folder", {});
  if (r.ok) { st.cacheDir = r.path; $("#cache-dir").textContent = r.path; $("#cache-dir").classList.add("set"); }
  else if (r.error !== "已取消") alert(r.error);
});
document.getElementById("btn-default-cache").addEventListener("click", async () => {
  const c = await api("/api/config");
  if (c.suggested) { st.cacheDir = c.suggested; $("#cache-dir").textContent = c.suggested; $("#cache-dir").classList.add("set"); }
});
document.getElementById("btn-clear").addEventListener("click", async () => {
  if (!confirm("确定清除所有数据吗？将删除数据库、缓存、缩略图（不影响源视频和缓存目录设置）。")) return;
  const r = await post("/api/clear", {});
  if (r.ok) { alert("已清除"); st.sel.clear(); st.selFolders.clear(); st.scrollByView = {}; markDataDirty(); st.loaded.library = st.loaded.music = st.loaded.dance = false; switchView("library", { force: true }); }
  else alert(r.error || "清除失败");
});
async function refreshConfig() {
  const c = await api("/api/config");
  st.configured = c.configured;
  st.cacheDir = c.cache_dir || "";
  $("#cache-dir").textContent = st.cacheDir || "未选择缓存目录";
  $("#cache-dir").classList.toggle("set", !!st.cacheDir);
  if (!c.configured && c.suggested) $("#cache-hint").textContent = "建议：" + c.suggested;
  if (c.acr) {
    const h = document.getElementById("acr-host");
    const ak = document.getElementById("acr-ak");
    const sk = document.getElementById("acr-sk");
    const eng = document.getElementById("music-id-engine");
    if (h) h.value = c.acr.host || "";
    if (ak) ak.value = c.acr.access_key || "";
    if (sk) sk.value = c.acr.access_secret || "";
    if (eng && c.acr.engine) {
      const normEng = (c.acr.engine === "multi_weight" || c.acr.engine === "acrcloud" || c.acr.engine === "shazam")
        ? c.acr.engine
        : "multi_weight";
      eng.value = normEng;
    }
  }
  applyGate();
}
document.getElementById("acr-sk-show")?.addEventListener("change", e => {
  const sk = document.getElementById("acr-sk");
  if (sk) sk.type = e.target.checked ? "text" : "password";
});
document.getElementById("btn-acr-save")?.addEventListener("click", async () => {
  const host = (document.getElementById("acr-host")?.value || "").trim();
  const access_key = (document.getElementById("acr-ak")?.value || "").trim();
  const access_secret = (document.getElementById("acr-sk")?.value || "").trim();
  const engine = document.getElementById("music-id-engine")?.value || undefined;
  const stEl = document.getElementById("acr-status");
  if (stEl) { stEl.style.color = "var(--dim)"; stEl.textContent = "保存中…"; }
  const r = await post("/api/music/acr_config", { host, access_key, access_secret, ...(engine ? { engine } : {}) });
  if (stEl) {
    if (r.ok) { stEl.style.color = "var(--ok)"; stEl.textContent = "✓ 已保存 ACRCloud 配置"; }
    else { stEl.style.color = "var(--bad)"; stEl.textContent = "✗ " + (r.error || "保存失败"); }
  }
});
document.getElementById("btn-acr-test")?.addEventListener("click", async () => {
  const btn = document.getElementById("btn-acr-test");
  const stEl = document.getElementById("acr-status");
  const host = (document.getElementById("acr-host")?.value || "").trim();
  const access_key = (document.getElementById("acr-ak")?.value || "").trim();
  const access_secret = (document.getElementById("acr-sk")?.value || "").trim();
  if (btn) btn.disabled = true;
  if (stEl) { stEl.style.color = "var(--dim)"; stEl.textContent = "正在连接测试…"; }
  try {
    const r = await post("/api/music/acr_test", { host, access_key, access_secret });
    if (stEl) {
      if (r.ok) { stEl.style.color = "var(--ok)"; stEl.textContent = "✓ " + (r.message || "鉴权通过"); }
      else { stEl.style.color = "var(--bad)"; stEl.textContent = "✗ " + (r.error || "鉴权失败"); }
    }
  } finally {
    if (btn) btn.disabled = false;
  }
});
function applyGate() {
  document.querySelectorAll(".nav").forEach(b => { if (b.dataset.view!=="settings" && b.dataset.view!=="osr") b.disabled = !st.configured; });
  applyRunUI(false);
  if (!st.configured) switchView("settings");
}

// ---- 导入 + 识别 + 任务中心 ----
const _STAGE_MAP = {
  scanning: "扫描中",
  extracting: "提取中",
  grouping: "分组中",
  finalizing: "收尾中",
  preparing: "准备中",
  pending: "排队中",
};
function _stageLabel(stage) {
  return _STAGE_MAP[stage] || stage || "处理中";
}
function applyRunUI(running, queuedCount = 0) {
  const disabledImport = !st.configured;
  $("#btn-import-folder").disabled = disabledImport;
  $("#btn-import-videos").disabled = disabledImport;
  $("#btn-cancel").disabled = !(running || queuedCount > 0);
}
let _es = null;
let _taskFilter = "all";
let _lastTasksSig = "";
const _openTaskDetails = new Set();
const _taskDetailCache = new Map();

function beginPolling() {
  if (_es) { poll(); return; }
  poll();
  _es = new EventSource("/api/events");
  _es.onmessage = (e) => {
    try {
      const s = JSON.parse(e.data);
      const wasRunning = st.running;
      applyStatus(s);
      if (wasRunning && !s.running) {
        markDataDirty();
        if (st.activeView === "library") refreshLibrary();
        else if (st.activeView === "music") { loadGroups("music"); loadMusicIdCandidates(true); }
        else if (st.activeView === "dance") loadGroups("dance");
      }
    } catch (_) {}
  };
  _es.onerror = () => {};
}
document.getElementById("btn-import-folder").addEventListener("click", async () => {
  const r = await post("/api/pick_folder", {});
  if (!r.ok) { if (r.error !== "已取消") alert(r.error); return; }
  const wasRun = st.running;
  const a = await post("/api/import", { folder: r.path });
  if (a.ok) {
    beginPolling();
    if (wasRun) $("#status").textContent = "已加入任务队列，当前任务完成后自动执行";
  } else alert(a.error || "启动失败");
});
document.getElementById("btn-import-videos").addEventListener("click", async () => {
  const r = await post("/api/pick_files", {});
  if (!r.ok) { if (r.error !== "已取消") alert(r.error); return; }
  const wasRun = st.running;
  const a = await post("/api/import", { paths: r.paths });
  if (a.ok) {
    beginPolling();
    if (wasRun) $("#status").textContent = "已加入任务队列，当前任务完成后自动执行";
  } else alert(a.error || "启动失败");
});
document.getElementById("btn-cancel").addEventListener("click", async () => {
  $("#btn-cancel").disabled = true;
  await post("/api/cancel", {});
});
document.getElementById("task-spinner").addEventListener("click", () => switchView("tasks"));

function _renderActiveTaskCard(active, queuedCount) {
  const host = $("#task-active-host");
  if (!host) return;
  if (!active) {
    if (host.innerHTML) host.innerHTML = "";
    return;
  }
  const pct = active.total ? Math.min(100, Math.round(100 * active.progress / active.total)) : 0;
  const stageTxt = _stageLabel(active.stage);
  const elapsedTxt = fmtDurationSec(active.elapsed_sec || 0);
  const etaTxt = active.eta_sec != null ? ` · 预计剩余 ${fmtDurationSec(active.eta_sec)}` : "";
  const qTxt = queuedCount > 0 ? ` · 队列等待 ${queuedCount} 个` : "";
  const hbWarn = (active.updated_ago_sec || 0) >= 15;
  const hbTxt = active.cancelling
    ? "正在停止…"
    : (hbWarn ? `后台计算中（${Math.round(active.updated_ago_sec)}秒前更新）` : "运行活跃");

  const phasesHtml = (active.phases || []).map((ph, idx) =>
    `<span class="task-phase ${ph.state}">${idx + 1}. ${esc(ph.label)}</span>`
  ).join("");
  const logsText = (active.log && active.log.length) ? active.log.join("\n") : "任务已启动，等待阶段输出…";

  const existing = host.querySelector(".task-active-card");
  if (existing && Number(existing.dataset.tid) === Number(active.id)) {
    const dot = existing.querySelector(".tac-dot");
    if (dot) dot.className = "tac-dot" + (hbWarn || active.cancelling ? " warn" : "");
    existing.querySelector(".tac-title").textContent = `#${active.id} · ${active.title || active.kind}`;
    existing.querySelector(".tac-meta").textContent = `已用 ${elapsedTxt}${etaTxt}${qTxt} · ${hbTxt}`;
    existing.querySelector(".task-phases").innerHTML = phasesHtml;
    existing.querySelector(".tac-bar > div").style.width = (active.total ? pct : 100) + "%";
    existing.querySelector(".tac-stage-text").textContent =
      `${stageTxt}${active.name ? " · " + active.name : ""}`;
    existing.querySelector(".tac-pct").textContent =
      active.total ? `${active.progress} / ${active.total} (${pct}%)` : "处理中…";
    const cancelBtn = existing.querySelector(".tac-cancel");
    if (cancelBtn) cancelBtn.disabled = !!active.cancelling;
    const logEl = existing.querySelector(".tac-live-log");
    if (logEl && logEl.textContent !== logsText) {
      const atBottom = (logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight) < 28;
      logEl.textContent = logsText;
      if (atBottom) logEl.scrollTop = logEl.scrollHeight;
    }
    return;
  }

  host.innerHTML = `<div class="task-active-card" data-tid="${active.id}">
    <div class="tac-head">
      <span class="tac-dot${hbWarn || active.cancelling ? " warn" : ""}"></span>
      <div class="tac-title" title="${esc(active.title || "")}">#${active.id} · ${esc(active.title || active.kind)}</div>
      <div class="tac-meta">已用 ${esc(elapsedTxt + etaTxt + qTxt)} · ${esc(hbTxt)}</div>
      <button class="ghost small tac-cancel"${active.cancelling ? " disabled" : ""}>取消任务</button>
    </div>
    <div class="task-phases">${phasesHtml}</div>
    <div class="tac-bar"><div style="width:${active.total ? pct : 100}%"></div></div>
    <div class="tac-status-line">
      <span class="tac-stage-text">${esc(stageTxt + (active.name ? " · " + active.name : ""))}</span>
      <span class="tac-pct">${active.total ? `${active.progress} / ${active.total} (${pct}%)` : "处理中…"}</span>
    </div>
    <div class="tac-live-log">${esc(logsText)}</div>
  </div>`;
  const logEl = host.querySelector(".tac-live-log");
  if (logEl) logEl.scrollTop = logEl.scrollHeight;
  const cancelBtn = host.querySelector(".tac-cancel");
  if (cancelBtn) {
    cancelBtn.addEventListener("click", async () => {
      cancelBtn.disabled = true;
      await post("/api/tasks/" + active.id + "/cancel", {});
    });
  }
}

function applyStatus(s) {
  const qCnt = Number(s.queued_count || 0);
  const act = s.active || null;
  st.running = !!s.running;
  st.activeTask = act;
  st.queuedCount = qCnt;
  const pct = s.total ? Math.min(100, Math.round(100 * s.progress / s.total)) : 0;
  $("#fill").style.width = pct + "%";

  const stLbl = _stageLabel(s.stage);
  const qSuffix = qCnt > 0 ? `（队列 +${qCnt}）` : "";
  if (s.running) {
    const countTxt = s.total ? ` [${s.progress}/${s.total}]` : "";
    const elapsedTxt = act && act.elapsed_sec != null ? ` · 已用 ${fmtDurationSec(act.elapsed_sec)}` : "";
    const etaTxt = act && act.eta_sec != null ? ` · 剩余约 ${fmtDurationSec(act.eta_sec)}` : "";
    $("#status").textContent = `${stLbl}${countTxt}${s.name ? " " + s.name : ""}${elapsedTxt}${etaTxt}${qSuffix}`;
  } else {
    $("#status").textContent = (s.stage || "就绪") + qSuffix;
  }
  applyRunUI(s.running, qCnt);

  // 侧边栏任务角标
  const badge = $("#tasks-nav-badge");
  const activeTotal = (s.running ? 1 : 0) + qCnt;
  if (badge) {
    if (activeTotal > 0) {
      badge.textContent = String(activeTotal);
      badge.classList.remove("hidden");
    } else {
      badge.classList.add("hidden");
    }
  }

  // 右下角 spinner + hover 浮窗
  const spin = $("#task-spinner");
  if (s.running || qCnt > 0) {
    spin.classList.remove("hidden");
    const kindFallback = s.kind === "dance" ? "动作分组" : s.kind === "scriptgen" ? "生成多轴脚本" : s.kind === "pelvis" ? "骨盆随动提取" : s.kind === "shrink" ? "视频压缩" : s.kind === "trim" ? "视频裁剪" : s.kind === "music_id" ? "联网识曲" : s.kind === "constellation" ? "星座指纹与多曲检测" : "音乐分组";
    $("#task-hover-title").textContent = (act && act.title) || (kindFallback + "处理中");
    $("#task-hover-stage").textContent = `${stLbl}${s.name ? " · " + s.name : ""}`;
    $("#task-hover-fill").style.width = pct + "%";
    $("#task-hover-count").textContent = s.total ? `${s.progress} / ${s.total} · ${pct}%` : "处理中…";
    const metaParts = [];
    if (act && act.elapsed_sec != null) metaParts.push("已用 " + fmtDurationSec(act.elapsed_sec));
    if (act && act.eta_sec != null) metaParts.push("剩余约 " + fmtDurationSec(act.eta_sec));
    if (qCnt > 0) metaParts.push(`队列等待 ${qCnt} 个`);
    metaParts.push("点击查看任务中心");
    $("#task-hover-meta").textContent = metaParts.join(" · ");
  } else {
    spin.classList.add("hidden");
  }

  if (s.tasks) {
    st.tasks = s.tasks;
    if (document.getElementById("view-tasks").classList.contains("active")) {
      _renderActiveTaskCard(act, qCnt);
      const sig = _tasksSignature(st.tasks) + "|" + _taskFilter;
      if (sig !== _lastTasksSig) {
        _lastTasksSig = sig;
        _saveCurrentScroll();
        st._restoringScroll = true;
        renderTasks(st.tasks);
        _restoreViewScroll("tasks");
      }
    }
  }
}

async function poll() {
  const s = await api("/api/status");
  applyStatus(s);
  return s;
}

// ---- 任务列表 / 详情 ----
function _tasksSignature(tasks) {
  return (tasks || []).map(t => {
    const sm = t.detail && t.detail.summary;
    const smStr = sm ? `${sm.done||0}/${sm.error||0}/${sm.pending||0}` : "";
    return `${t.id}:${t.state}:${t.queue_pos||0}:${smStr}:${t.finished_at||""}`;
  }).join(";");
}

async function loadTasks() {
  if (st.activeView === "tasks") _saveCurrentScroll();
  const r = await api("/api/tasks");
  st.tasks = r.tasks || [];
  st.activeTask = r.active || null;
  st.queuedCount = Number(r.queued_count || 0);
  _renderActiveTaskCard(st.activeTask, st.queuedCount);
  _lastTasksSig = _tasksSignature(st.tasks) + "|" + _taskFilter;
  const keep = st.activeView === "tasks";
  if (keep) st._restoringScroll = true;
  renderTasks(st.tasks);
  if (keep) _restoreViewScroll("tasks");
}

function _filterTasks(tasks) {
  if (_taskFilter === "active") return tasks.filter(t => t.state === "running" || t.state === "pending");
  if (_taskFilter === "done") return tasks.filter(t => t.state === "done");
  if (_taskFilter === "failed") return tasks.filter(t => t.state === "failed" || t.state === "canceled");
  return tasks;
}

function renderTasks(tasks) {
  const el = $("#tasks-list");
  const list = _filterTasks(tasks || []);
  if (!list.length) {
    el.innerHTML = '<div class="empty">暂无符合条件的任务</div>';
    return;
  }
  el.innerHTML = list.map(t => {
    const stateLabel = {pending:"排队中", running:"处理中", done:"完成", failed:"失败", canceled:"已取消"}[t.state] || t.state;
    const stateClass = {done:"done", failed:"bad", running:"running", pending:"pending", canceled:"dim"}[t.state] || "dim";
    const kind = t.kind === "dance" ? "动作分组" : t.kind === "scriptgen" ? "生成多轴脚本" : t.kind === "pelvis" ? "骨盆随动提取" : t.kind === "music_id" ? "联网识曲" : t.kind === "shrink" ? "视频压缩" : t.kind === "trim" ? "视频裁剪" : t.kind === "constellation" ? "星座指纹与多曲检测" : "音乐分组";
    const title = t.title || kind;
    const sm = (t.detail && t.detail.summary);
    const summary = sm ? `完成 ${sm.done||0} · 失败 ${sm.error||0} · 未处理 ${sm.pending||0}` : "";
    const createdTxt = fmtDateTime(t.created_at);
    const durTxt = t.duration_sec != null ? `耗时 ${fmtDurationSec(t.duration_sec)}` : (t.queue_pos ? `队列第 ${t.queue_pos} 位` : "");
    const isActive = t.state === "running" || t.state === "pending";
    const isOpen = _openTaskDetails.has(t.id);
    const itemCls = t.state === "running" ? " is-running" : (t.state === "pending" ? " is-pending" : "");
    return `<div class="task-item${itemCls}" data-id="${t.id}">
      <div class="task-row">
        <span class="badge ${stateClass}">${stateLabel}</span>
        <span class="task-title" title="${esc(title)}">#${t.id} · ${esc(title)}</span>
        <span class="grow"></span>
        ${isActive ? `<button class="ghost small task-cancel-one" data-id="${t.id}">${t.state === "pending" ? "移出队列" : "取消"}</button>` : ""}
        ${t.can_retry ? `<button class="ghost small task-retry" data-id="${t.id}">重试</button>` : ""}
        <button class="ghost small task-toggle" data-id="${t.id}">${isOpen ? "收起" : "详情"}</button>
      </div>
      <div class="task-submeta">
        <span>${esc(kind)}</span>
        ${createdTxt ? `<span>创建于 ${esc(createdTxt)}</span>` : ""}
        ${durTxt ? `<span>${esc(durTxt)}</span>` : ""}
        ${summary ? `<span>${esc(summary)}</span>` : ""}
      </div>
      <div class="task-detail${isOpen ? "" : " hidden"}" id="task-detail-${t.id}">${isOpen && _taskDetailCache.has(t.id) ? _taskDetailCache.get(t.id) : ""}</div>
    </div>`;
  }).join("");

  el.querySelectorAll(".task-toggle").forEach(b => b.addEventListener("click", () => toggleTaskDetail(parseInt(b.dataset.id))));
  el.querySelectorAll(".task-cancel-one").forEach(b => b.addEventListener("click", async () => {
    b.disabled = true;
    const res = await post("/api/tasks/" + b.dataset.id + "/cancel", {});
    if (!res.ok) alert(res.message || "取消失败");
    loadTasks();
  }));
  el.querySelectorAll(".task-retry").forEach(b => b.addEventListener("click", async () => {
    b.disabled = true;
    const res = await post("/api/tasks/" + b.dataset.id + "/retry", {});
    if (!res.ok) { alert(res.error || "重试失败"); b.disabled = false; return; }
    beginPolling();
    loadTasks();
  }));
}

async function toggleTaskDetail(id) {
  const box = $("#task-detail-" + id);
  const btn = document.querySelector(`.task-toggle[data-id="${id}"]`);
  if (!box.classList.contains("hidden")) {
    box.classList.add("hidden");
    _openTaskDetails.delete(id);
    if (btn) btn.textContent = "详情";
    return;
  }
  _openTaskDetails.add(id);
  if (btn) btn.textContent = "收起";
  box.classList.remove("hidden");
  box.innerHTML = '<div class="dim">加载中…</div>';
  const r = await api("/api/tasks/" + id);
  if (!r.task) { box.innerHTML = '<div class="dim">加载失败</div>'; return; }
  const t = r.task;
  const metaLine = [
    t.started_at ? `开始：${fmtDateTime(t.started_at)}` : "",
    t.finished_at ? `结束：${fmtDateTime(t.finished_at)}` : "",
    t.duration_sec != null ? `总耗时：${fmtDurationSec(t.duration_sec)}` : "",
  ].filter(Boolean).join(" · ");
  const metaHtml = metaLine ? `<div class="dim" style="font-size:12px;margin-bottom:8px">${esc(metaLine)}</div>` : "";
  const errHtml = t.error ? `<div class="task-log" style="color:#ff8a8a;border:1px solid rgba(255,107,107,.35);margin-bottom:8px">${esc(t.error)}</div>` : "";
  const vids = (t.detail && t.detail.videos) || [];
  const vStatus = {ok:"完成", no_pose:"完成(无骨架)", extracting:"处理中", pending:"未处理", error:"失败"};
  const vCls = {ok:"done", no_pose:"done", extracting:"running", pending:"dim", error:"bad"};
  const maxShow = 120;
  const vidHtml = vids.length
    ? vids.slice(0, maxShow).map(v => `<div class="task-vid"><span class="badge ${vCls[v.status]||"dim"}">${vStatus[v.status]||v.status}</span><span class="nm" title="${esc(v.name)}">${esc(v.name)}</span></div>`).join("")
      + (vids.length > maxShow ? `<div class="dim" style="font-size:12px;padding-top:4px">仅展示前 ${maxShow} 条（共 ${vids.length} 个视频）</div>` : "")
    : '<div class="dim">（无逐视频详情）</div>';
  const logHtml = (r.log && r.log.length) ? `<div class="task-log">${r.log.map(esc).join("\n")}</div>` : "";
  const html = metaHtml + errHtml + logHtml + vidHtml;
  _taskDetailCache.set(id, html);
  box.innerHTML = html;
}
document.getElementById("btn-tasks-refresh").addEventListener("click", loadTasks);
document.getElementById("btn-tasks-clear").addEventListener("click", async () => {
  if (!confirm("确定清空所有已结束的历史任务记录吗？（不会影响视频库与正在运行的任务）")) return;
  const r = await post("/api/tasks/clear", {});
  if (!r.ok) { alert(r.error || "清空失败"); return; }
  _openTaskDetails.clear();
  _taskDetailCache.clear();
  loadTasks();
});
document.querySelectorAll("#tasks-filter [data-tf]").forEach(b => {
  b.addEventListener("click", () => {
    _taskFilter = b.dataset.tf;
    document.querySelectorAll("#tasks-filter [data-tf]").forEach(x => x.classList.toggle("on", x === b));
    _lastTasksSig = _tasksSignature(st.tasks) + "|" + _taskFilter;
    renderTasks(st.tasks || []);
  });
});

// ---- 原文件：视频浏览（多选）----
document.getElementById("btn-new-cat").addEventListener("click", async () => {
  const name = prompt("分类名称：");
  if (!name) return;
  const r = await post("/api/categories/create", {name});
  if (r.ok) refreshLibrary(); else alert(r.error);
});
document.getElementById("btn-view-list").addEventListener("click", () => { st.view="list"; syncViewBtns(); renderVideos(); });
document.getElementById("btn-view-grid").addEventListener("click", () => { st.view="grid"; syncViewBtns(); renderVideos(); });
document.getElementById("size-s").addEventListener("click", () => { st.thumbSize="s"; syncSizeBtns(); renderVideos(); });
document.getElementById("size-m").addEventListener("click", () => { st.thumbSize="m"; syncSizeBtns(); renderVideos(); });
document.getElementById("size-l").addEventListener("click", () => { st.thumbSize="l"; syncSizeBtns(); renderVideos(); });
function syncViewBtns() {
  $("#btn-view-list").classList.toggle("on", st.view==="list");
  $("#btn-view-grid").classList.toggle("on", st.view==="grid");
  $("#size-group").style.display = st.view==="grid" ? "" : "none";
  syncSizeBtns();
}
function syncSizeBtns() {
  ["s","m","l"].forEach(z => $("#size-"+z).classList.toggle("on", st.thumbSize===z));
}

document.getElementById("btn-reextract").addEventListener("click", async () => {
  if (!st.sel.size) { alert("请先勾选视频"); return; }
  if (st.running) { alert("识别进行中，请先取消再重新提取"); return; }
  const n = st.sel.size;
  if (!confirm2(`重新提取选中的 ${n} 个视频？（会清空它们的提取结果，需要重跑）`,
                "再次确认：确定重新提取？")) return;
  const ids = [...st.sel];
  const r = await post("/api/videos/reextract", {ids});
  if (!r.ok) { alert(r.error || "失败"); return; }
  st.sel.clear();
  const a = await post("/api/run", {ids});
  if (a.ok) { beginPolling(); } else alert(a.error || "启动失败");
});
document.getElementById("btn-delete").addEventListener("click", async () => {
  if (!st.sel.size) { alert("请先勾选视频"); return; }
  if (st.running) { alert("识别进行中，请先取消再删除"); return; }
  if (!confirm2(`从库里删除选中的 ${st.sel.size} 个视频？（不会删除源文件）`,
                "再次确认：确定删除？缓存和缩略图也会一并清理。")) return;
  const r = await post("/api/videos/delete", {ids:[...st.sel]});
  if (r.ok) {
    if (r.recycled && r.recycled.length) alert(`已删除，并把 ${r.recycled.length} 个关联脚本移入「待回收」文件夹`);
    st.sel.clear(); markDataDirty(); refreshLibrary();
  }
});
document.getElementById("btn-faststart").addEventListener("click", async () => {
  if (!st.sel.size) { alert("请先勾选视频"); return; }
  if (st.running) { alert("识别进行中，请先取消再优化"); return; }
  const n = st.sel.size;
  if (!confirm2(`把选中的 ${n} 个视频优化为 faststart（播放器秒开）？`,
                "无损、只重封装不重编码，1GB 视频约 10~40 秒；优化期间别播放这些视频。确定执行？")) return;
  const ids = [...st.sel];
  const btn = $("#btn-faststart");
  btn.disabled = true; const old = btn.textContent; btn.textContent = "优化中…";
  try {
    const r = await post("/api/videos/faststart", {ids});
    if (!r.ok) { alert(r.error || "失败"); return; }
    const okCnt = r.results.filter(x => x.status === "ok").length;
    const already = r.results.filter(x => x.status === "already").length;
    const errs = r.results.filter(x => x.status === "error");
    let msg = `完成：优化 ${okCnt} 个，已是 faststart ${already} 个`;
    if (errs.length) msg += `，失败 ${errs.length} 个（` + errs.map(e => "#" + e.id).join("、") + "）";
    alert(msg);
  } finally {
    btn.disabled = false; btn.textContent = old;
  }
});
document.getElementById("btn-assign").addEventListener("click", async () => {
  if (!st.sel.size) { alert("请先勾选视频"); return; }
  const cat = parseInt($("#assign-cat").value);
  if (!cat) { alert("请先选择分类"); return; }
  const r = await post("/api/videos/assign", {ids:[...st.sel], category_id:cat});
  if (r.ok) { st.sel.clear(); refreshLibrary(); } else alert(r.error);
});
document.getElementById("btn-scan-fs").addEventListener("click", async () => {
  const ids = [...st.sel];
  const r = await post("/api/funscripts/scan", ids.length ? {ids} : {});
  if (!r.ok) { alert(r.error || "扫描失败"); return; }
  alert(`扫描 ${r.scanned} 个视频\n有脚本 ${r.with_script} 个（单轴 ${r.single}、多轴 ${r.multi}）\n无脚本 ${r.none} 个`);
  markDataDirty();
  refreshLibrary();
});
document.getElementById("btn-dance-group").addEventListener("click", async () => {
  const ids = [...st.sel];
  if (!ids.length) { alert("请先勾选视频"); return; }
  const r = await post("/api/dance/submit", { ids });
  if (!r.ok) { alert(r.error || "提交失败"); return; }
  alert("已提交动作分组，后台处理中…");
  beginPolling();
});
document.getElementById("btn-batch-scriptgen").addEventListener("click", async () => {
  const ids = [...st.sel];
  if (!ids.length) { alert("请先勾选需要生成脚本的视频"); return; }
  const presetInput = prompt(
    `将为已勾选的 ${ids.length} 个视频批量生成 6 轴 Funscript（写入原目录前自动备份旧脚本）。\n\n请输入风格预设（默认 dance）：\n- dance：舞蹈节奏（含节拍吸附）\n- ride：骑乘起伏\n- pov：第一人称视角\n- gentle：柔和舒缓`,
    "dance"
  );
  if (presetInput === null) return;
  const preset = (presetInput.trim().toLowerCase() || "dance");
  const skipExisting = confirm("如果视频目录下已经有脚本，是否跳过？\n\n点击「确定」= 仅生成无脚本视频（推荐）\n点击「取消」= 全部重新生成并备份覆盖原脚本");
  const r = await post("/api/scriptgen/batch", { ids, preset, quality: "fast", skip_existing: skipExisting });
  if (!r.ok) { alert(r.error || "提交批量生成失败"); return; }
  alert(`已提交批量生成多轴脚本任务（#${r.task_id}，共 ${ids.length} 个视频，预设：${preset}），可在任务中心查看实时进度。`);
  beginPolling();
});
document.getElementById("btn-preview").addEventListener("click", () => {
  if (st.sel.size !== 1) { alert("请先选中一个视频（单选）进行预览"); return; }
  openPreview([...st.sel][0]);
});
async function openPreview(id, name, mode) {
  const isSkel = (mode === true || mode === "skel");
  let title = name || (st.videos.find(x => x.id === id) || {}).name;
  if (!title) {
    const d = await api("/api/video_detail/" + id);
    title = d && d.ok ? d.name : ("#" + id);
  }
  $("#preview-name").textContent = title;
  document.querySelectorAll("#preview-modal .pv-other").forEach(el => {
    el.style.display = isSkel ? "none" : "";
  });
  $("#preview-modal").style.display = "flex";
  syncMediaPlayback();
  if (isSkel) {
    $("#pv-video").removeAttribute("src"); $("#pv-video").load();
    $("#pv-clip").removeAttribute("src"); $("#pv-clip").load();
    $("#pv-audio").removeAttribute("src"); $("#pv-audio").load();
    $("#pv-fs-wrap").style.display = "none";
  } else {
    setVideoSrc($("#pv-video"), id);
    $("#pv-clip").src = "/api/clip/" + id;
    $("#pv-audio").src = "/api/audio/" + id;
    loadPreviewFunscript(id);
  }
  await loadSkelPlayer(id);
}

// ---- 单视频快速播放 ----
const PLAY_SRC = { orig: "/api/video/", skel: "/api/preview/", clip: "/api/clip/" };
const PLAY_LABEL = { orig: "原片", skel: "骨架视频", clip: "片段视频" };
function playOne(id, kind, name) {
  $("#play-name").textContent = (PLAY_LABEL[kind] || "") + " · " + (name || ("#" + id));
  _releaseVid($("#play-video"));
  if (!kind || kind === "orig") setVideoSrc($("#play-video"), id);
  else $("#play-video").src = (PLAY_SRC[kind] || PLAY_SRC.orig) + id;
  $("#play-modal").style.display = "flex";
  syncMediaPlayback();
  if (typeof _playOsrSync !== "undefined") _playOsrSync.load(kind === "orig" ? id : null);
}
function closePlay() {
  const v = $("#play-video");
  try { v.pause(); v.removeAttribute('src'); v.load(); } catch (e) {}
  if (typeof _playOsrSync !== "undefined") _playOsrSync.stop();
  $("#play-modal").style.display = "none";
  syncMediaPlayback();
}
document.getElementById("play-close").addEventListener("click", closePlay);
document.getElementById("play-modal").addEventListener("click", e => {
  if (e.target.id === "play-modal") closePlay();
});

// ---- 骨架叠加播放器（视频 + 骨架 + 声音）----
const POSE_CONN = [[0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8],[9,10],
  [11,12],[11,13],[13,15],[15,17],[15,19],[15,21],[17,19],
  [12,14],[14,16],[16,18],[16,20],[16,22],[18,20],
  [11,23],[12,24],[23,24],[23,25],[24,26],[25,27],[26,28],
  [27,29],[28,30],[29,31],[30,32],[27,31],[28,32]];
const skel = { data: null, fps: 15, raf: null, lastT: -1 };

async function loadSkelPlayer(id) {
  stopSkel();
  const v = $("#skel-video");
  if (!v) return;
  skel.data = null;
  skel.lastT = -1;
  const d = await api("/api/pose/" + id);
  skel.data = (d.ok && d.landmarks && d.landmarks.length) ? d : null;
  skel.fps = d.fps || 15;
  // 舞台按视频宽高比自适应，避免画面被压成中间一条
  const stage = document.querySelector(".skel-stage");
  if (stage) {
    const asp = d.aspect || 0.75;
    const H = 420;
    stage.style.height = H + "px";
    stage.style.width = Math.round(H * asp) + "px";
  }
  v.poster = "/api/thumb/" + id;
  v.src = "/api/clip/" + id;
  v.load();
  v.onloadedmetadata = () => { try { v.currentTime = 0.05; } catch (e) {} skel.lastT = -1; drawSkelAt(v.currentTime); };
  v.onplay = () => { if (!skel.raf) skel.raf = requestAnimationFrame(skelLoop); };
  v.onpause = () => { if (skel.raf) { cancelAnimationFrame(skel.raf); skel.raf = null; } drawSkelAt(v.currentTime); };
  v.onseeked = () => { skel.lastT = -1; drawSkelAt(v.currentTime); };
  drawSkelAt(0);
}

function drawSkelAt(t) {
  const v = $("#skel-video");
  const cv = $("#skel-canvas");
  const d = skel.data;
  if (!v || !cv || !d) return;
  const W = v.clientWidth || 0;
  const H = v.clientHeight || 0;
  if (!W || !H) return;
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  // object-fit: contain 时视频内容在元素内是 letterbox 的，骨架要映射到这个区域
  const vw = v.videoWidth || 0, vh = v.videoHeight || 0;
  let rx = 0, ry = 0, rw = W, rh = H;
  if (vw && vh) {
    const scale = Math.min(W / vw, H / vh);
    rw = vw * scale; rh = vh * scale;
    rx = (W - rw) / 2; ry = (H - rh) / 2;
  }
  const fps = skel.fps || 15;
  let idx = Math.floor((t || 0) * fps);
  if (idx < 0) idx = 0;
  if (idx >= d.frames) idx = d.frames - 1;
  const fr = d.landmarks[idx] || [];
  ctx.strokeStyle = "#5b8cff"; ctx.lineWidth = 2;
  for (const ab of POSE_CONN) {
    const a = fr[ab[0]], b = fr[ab[1]];
    if (!a || !b) continue;
    ctx.beginPath();
    ctx.moveTo(rx + a[0]*rw, ry + a[1]*rh);
    ctx.lineTo(rx + b[0]*rw, ry + b[1]*rh);
    ctx.stroke();
  }
  ctx.fillStyle = "#ffd166";
  for (const p of fr) {
    if (!p) continue;
    ctx.beginPath(); ctx.arc(rx + p[0]*rw, ry + p[1]*rh, 2.2, 0, Math.PI*2); ctx.fill();
  }
}

function skelLoop() {
  skel.raf = null;
  const v = $("#skel-video");
  if (!v || $("#preview-modal").style.display === "none") return;
  if (v.currentTime !== skel.lastT) {
    skel.lastT = v.currentTime;
    drawSkelAt(v.currentTime);
  }
  if (!v.paused && !v.ended) {
    skel.raf = requestAnimationFrame(skelLoop);
  }
}

function stopSkel() {
  if (skel.raf) { cancelAnimationFrame(skel.raf); skel.raf = null; }
  _releaseVid($("#skel-video"));
}


// ---- 源文件详情 ----
async function showDetail(id) {
  st.detailId = id;
  // 立即弹窗（加载态），数据回来后再填充
  $("#detail-name").textContent = "加载中…";
  _releaseVid($("#detail-video"));
  $("#detail-info").innerHTML = '<div class="dim">加载中…</div>';
  $("#detail-modal").style.display = "flex";
  syncMediaPlayback();
  const d = await api("/api/video_detail/" + id);
  if (!d.ok) { alert(d.error || "获取详情失败"); closeDetail(); return; }
  $("#detail-name").textContent = d.name;
  setVideoSrc($("#detail-video"), id, d.direct_video);
  if (typeof _detailOsrSync !== "undefined") _detailOsrSync.load(id);
  const fsLines = (d.funscript_axes || []).map(a =>
    `<div class="di-row"><span>${esc(a.axis)}</span><b>${a.count} 动作 · ${(a.duration_ms/1000).toFixed(1)}s · 速度 ${a.speed}</b></div>`
  ).join("");
  $("#detail-info").innerHTML = `
    <div class="di-row full"><span>路径</span><b>${esc(d.path)}</b></div>
    <div class="di-row"><span>分辨率</span><b>${d.width}×${d.height} @ ${d.fps}fps</b></div>
    <div class="di-row"><span>时长</span><b>${d.duration}s</b></div>
    <div class="di-row"><span>音乐状态</span><b>${stateBadge("音乐", d.music_state)}</b></div>
    <div class="di-row"><span>动作状态</span><b>${stateBadge("动作", d.dance_state)}</b></div>
    <div class="di-row"><span>音乐组</span><b>${esc(d.music_name || "-")}</b></div>
    <div class="di-row"><span>动作组</span><b>${esc(d.dance_name || "-")}</b></div>
    <div class="di-row"><span>BPM</span><b>${d.tempo || "-"}</b></div>
    <div class="di-row"><span>置信度</span><b>${d.confidence != null ? d.confidence : "-"}</b></div>
    <div class="di-row"><span>分类</span><b>${(d.categories||[]).map(esc).join("、") || "-"}</b></div>
    <div class="di-row"><span>脚本</span><b>${d.funscript_count ? d.funscript_count + " 轴" : "无"}</b></div>
    ${fsLines}`;
  _renderDetailBgmSegments(id, d.is_multi_bgm, d.bgm_segments || []);
  loadScriptStatus(id);
  // 每次打开详情前，若分组可能变更则静默拉取最新音乐分组（不清除 st.dirty.music，以免切回音频分组页跳过重绘）
  let freshMusic = null;
  if (st.dirty.music || st.dirty.library || !_groupStore.music || !_groupStore.music.configured) {
    try {
      const gd = await api("/api/groups?type=music");
      if (gd && gd.configured) {
        freshMusic = gd;
        _syncGroupsIntoVideos("music", gd);
      }
    } catch (_) {}
  }
  populateMoveGroup(d.music_group, freshMusic);
}
function closeDetail() {
  const v = $("#detail-video");
  try { v.pause(); v.removeAttribute('src'); v.load(); } catch (e) {}
  if (typeof _detailOsrSync !== "undefined") _detailOsrSync.stop();
  $("#detail-modal").style.display = "none";
  syncMediaPlayback();
}
document.getElementById("detail-close").addEventListener("click", closeDetail);

function _fmtBgmSec(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  const r = s - m * 60;
  return `${String(m).padStart(2, "0")}:${r < 10 ? "0" : ""}${r.toFixed(1)}`;
}

function _renderDetailBgmSegments(videoId, isMulti, segs) {
  const stEl = $("#detail-bgm-status");
  const listEl = $("#detail-bgm-list");
  if (!stEl || !listEl) return;
  const arr = Array.isArray(segs) ? segs : [];
  if (!arr.length) {
    stEl.innerHTML = isMulti ? '<span class="multi-bgm-badge">多曲合集</span>' : "未检测到多曲（可点右侧即时检测）";
    listEl.style.display = "none";
    listEl.innerHTML = "";
    return;
  }
  stEl.innerHTML = isMulti
    ? `<span class="multi-bgm-badge">🎵 多曲 · ${arr.length} 首</span> <span class="muted">点击可试听或一键带入裁剪时间框</span>`
    : `<span class="muted">识别到 ${arr.length} 段匹配曲目</span>`;
  listEl.style.display = "flex";
  listEl.innerHTML = arr.map((seg, i) => {
    const s0 = Number(seg.start_sec) || 0;
    const s1 = Number(seg.end_sec) || 0;
    const dur = Math.max(0, s1 - s0);
    return `<div class="bgm-seg-row">
      <span class="muted">#${i + 1}</span>
      <span class="bgm-seg-time">${_fmtBgmSec(s0)} ~ ${_fmtBgmSec(s1)}</span>
      <span class="muted">(${dur.toFixed(1)}s)</span>
      <span class="bgm-seg-name" title="${esc(seg.group_name || "")}">${esc(seg.group_name || ("音乐组 #" + seg.group_key))}</span>
      <span class="muted" style="font-size:11px">${seg.votes || 0}票</span>
      <button type="button" class="ghost small detail-bgm-play" data-s="${s0}" style="padding:2px 7px;font-size:11px">▶ 试听</button>
      <button type="button" class="small detail-bgm-trim" data-vid="${videoId}" data-s="${s0}" data-e="${s1}" style="padding:2px 7px;font-size:11px">✂ 剪辑此段</button>
    </div>`;
  }).join("");
  listEl.querySelectorAll(".detail-bgm-play").forEach(btn => {
    btn.addEventListener("click", () => {
      const v = $("#detail-video");
      if (!v) return;
      const t = Number(btn.dataset.s) || 0;
      try { v.currentTime = t; v.play().catch(() => {}); } catch (_) {}
    });
  });
  listEl.querySelectorAll(".detail-bgm-trim").forEach(btn => {
    btn.addEventListener("click", async () => {
      const vid = parseInt(btn.dataset.vid, 10);
      const s0 = Number(btn.dataset.s) || 0;
      const s1 = Number(btn.dataset.e) || 0;
      closeDetail();
      await trimOpenVideoWithRange(vid, s0, s1);
    });
  });
}

document.getElementById("detail-detect-bgm-btn")?.addEventListener("click", async () => {
  const vid = st.detailId;
  if (!vid) return;
  const btn = $("#detail-detect-bgm-btn");
  const stEl = $("#detail-bgm-status");
  if (btn) { btn.disabled = true; btn.textContent = "检测中…"; }
  if (stEl) stEl.textContent = "正在用星座指纹索引分析曲目时间段…";
  try {
    const r = await post(`/api/video/${vid}/detect_bgm_segments`, {});
    if (!r || !r.ok) {
      if (stEl) stEl.textContent = (r && r.error) || "检测失败";
      return;
    }
    if (r.hint && !(r.segments && r.segments.length)) {
      if (stEl) stEl.textContent = r.hint;
      return;
    }
    _renderDetailBgmSegments(vid, !!r.is_multi_bgm, r.segments || []);
    st.dirty.music = true;
    st.dirty.library = true;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "🔍 检测多曲分段"; }
  }
});
let moveGroups = [];      // [[key, name], ...]
let moveCounts = new Map();
let moveDupNames = new Set();
let moveCurrentKey = null; // 当前视频原本所在的组 key
let moveSelected = null;   // 目标组 key；null = 新建分组
function populateMoveGroup(currentKey, freshMusic) {
  const opts = groupOptions(freshMusic);
  moveGroups = opts.m;
  moveCounts = opts.mCounts;
  moveDupNames = opts.mDup;
  moveCurrentKey = currentKey != null ? currentKey : null;
  moveSelected = moveCurrentKey;
  const inp = $("#detail-move-search");
  if (!inp) return;
  const cur = moveGroups.find(([k]) => k === moveSelected);
  if (cur) {
    const cnt = moveCounts.get(cur[0]) || 0;
    inp.value = moveDupNames.has(cur[1]) ? `${cur[1]} (#${cur[0]} · ${cnt}个)` : cur[1];
  } else {
    inp.value = "";
  }
  const splitBtn = $("#detail-split-btn");
  if (splitBtn) {
    const curCnt = moveCurrentKey != null ? (moveCounts.get(moveCurrentKey) || 0) : 0;
    const canSplit = moveCurrentKey != null && curCnt >= 2;
    splitBtn.disabled = !canSplit;
    splitBtn.title = canSplit
      ? `将该视频从当前分组（共 ${curCnt} 个）单独拆出为新分组`
      : "当前分组仅有 1 个视频或尚未分组，无需拆分";
  }
  renderMoveList("");
}
function renderMoveList(q) {
  const list = $("#detail-move-list");
  if (!list) return;
  list.innerHTML = "";
  const ql = (q || "").replace(/\s*\(#\d+\s*·\s*\d+个\)\s*$/, "").trim().toLowerCase();
  const items = moveGroups.filter(([k, name]) =>
    !ql || String(name).toLowerCase().includes(ql) || String(k).includes(ql) || ("#" + k).includes(ql)
  );
  // 命中搜索时把当前分组置顶，方便重名时一眼分辨
  items.sort((a, b) => {
    const ac = a[0] === moveCurrentKey ? 0 : 1;
    const bc = b[0] === moveCurrentKey ? 0 : 1;
    return ac !== bc ? ac - bc : a[0] - b[0];
  });
  const newItem = document.createElement("div");
  newItem.className = "mv-item" + (moveSelected == null ? " on" : "");
  newItem.innerHTML = `<span class="mv-name">＋ 新建分组</span>`;
  newItem.addEventListener("click", () => {
    moveSelected = null;
    $("#detail-move-search").value = "";
    renderMoveList("");
    list.classList.remove("open");
  });
  list.appendChild(newItem);
  items.forEach(([k, name]) => {
    const isCur = moveCurrentKey != null && k === moveCurrentKey;
    const cnt = moveCounts.get(k) || 0;
    const it = document.createElement("div");
    it.className = "mv-item" + (moveSelected === k ? " on" : "") + (isCur ? " is-cur" : "");
    it.title = `${name}（#${k} · ${cnt} 个视频${isCur ? " · 当前分组" : ""}）`;
    it.innerHTML = `<span class="mv-name">${esc(name)}</span>`
      + (isCur ? `<span class="mv-cur-badge">当前分组</span>` : "")
      + `<span class="mv-meta">#${k} · ${cnt}个</span>`;
    it.addEventListener("click", () => {
      moveSelected = k;
      $("#detail-move-search").value = moveDupNames.has(name) ? `${name} (#${k} · ${cnt}个)` : name;
      list.classList.remove("open");
    });
    list.appendChild(it);
  });
}
$("#detail-move-search").addEventListener("input", e => { renderMoveList(e.target.value); $("#detail-move-list").classList.add("open"); });
$("#detail-move-search").addEventListener("focus", () => { renderMoveList($("#detail-move-search").value); $("#detail-move-list").classList.add("open"); });
$("#detail-move-search").addEventListener("click", e => {
  e.stopPropagation();
  renderMoveList(e.target.value);
  $("#detail-move-list").classList.add("open");
});
document.getElementById("detail-move-btn").addEventListener("click", async () => {
  if (st.detailId == null) return;
  if (st.running) { alert("识别进行中，请先取消再移动"); return; }
  const r = await post("/api/videos/move_group", { video_id: st.detailId, group_type: "music", target_group: moveSelected });
  if (!r.ok) { alert(r.error || "移动失败"); return; }
  closeDetail();
  markDataDirty("library", "music");
  if (st.activeView === "library") refreshLibrary();
  else if (st.activeView === "music") loadGroups("music");
});
document.getElementById("detail-split-btn").addEventListener("click", async () => {
  if (st.detailId == null) return;
  if (st.running) { alert("识别进行中，请先取消再拆分"); return; }
  if (!confirm("确定将当前视频从所在音乐组中单独拆出为一个新分组吗？")) return;
  const r = await post("/api/groups/split", { type: "music", video_ids: [st.detailId], separate: false });
  if (!r.ok) { alert(r.error || "拆分失败"); return; }
  closeDetail();
  markDataDirty("library", "music");
  if (st.activeView === "library") refreshLibrary();
  else if (st.activeView === "music") loadGroups("music");
});
document.getElementById("detail-modal").addEventListener("click", e => {
  if (e.target.id === "detail-modal") closeDetail();
});
document.getElementById("detail-preview").addEventListener("click", () => {
  if (st.detailId != null) {
    try { $("#detail-video").pause(); } catch (e) {}
    openPreview(st.detailId, null, true);
  }
});
document.getElementById("detail-funscript").addEventListener("click", () => {
  if (st.detailId == null) return;
  const vid = st.detailId;
  closeDetail();
  switchView("funscript", { skipLoad: true });
  loadFunscriptTool(vid);
});
document.getElementById("detail-reveal").addEventListener("click", async () => {
  if (st.detailId == null) return;
  const r = await post("/api/videos/reveal", { video_id: st.detailId });
  if (!r.ok) alert(r.error || "打开失败");
});
document.getElementById("detail-reextract").addEventListener("click", async () => {
  if (st.detailId == null) return;
  if (st.running) { alert("识别进行中，请先取消再重新提取"); return; }
  if (!confirm2("重新提取这个视频？（会清空它的提取结果）", "再次确认：确定重新提取？")) return;
  const r = await post("/api/videos/reextract", {ids:[st.detailId]});
  if (!r.ok) { alert(r.error||"失败"); return; }
  closeDetail();
  const a = await post("/api/run", {ids:[st.detailId]});
  if (a.ok) { beginPolling(); } else alert(a.error || "启动失败");
});
document.getElementById("detail-delete").addEventListener("click", async () => {
  if (st.detailId == null) return;
  if (st.running) { alert("识别进行中，请先取消再删除"); return; }
  if (!confirm2("删除这个视频（含缓存/缩略图，不影响源文件）？", "再次确认：确定删除？")) return;
  const r = await post("/api/videos/delete", {ids:[st.detailId]});
  if (!r.ok) { alert(r.error||"失败"); return; }
  if (r.recycled && r.recycled.length) alert(`已删除，并把 ${r.recycled.length} 个关联脚本移入「待回收」文件夹`);
  closeDetail();
  st.sel.delete(st.detailId);
  markDataDirty();
  if (st.activeView === "library") refreshLibrary();
  else if (st.activeView === "music") loadGroups("music");
  else if (st.activeView === "dance") loadGroups("dance");
});

async function loadPreviewFunscript(videoId) {
  const wrap = $("#pv-fs-wrap");
  const d = await api("/api/funscript/" + videoId);
  const axes = (d.axes || []).filter(a => a.actions && a.actions.length);
  st.fsAxes = axes;
  if (!axes.length) { wrap.style.display = "none"; return; }
  wrap.style.display = "";
  $("#pv-fs-title").textContent = "Funscript 动作曲线（" + axes.map(a => a.axis).join(" / ") + "）";
  st.fsMaxAt = Math.max(...axes.map(a => a.actions[a.actions.length - 1][0] || 1));
  drawFunscriptCurve(null);
}
function drawFunscriptCurve(t) {
  const cv = $("#pv-fs-canvas");
  if (!cv || !st.fsAxes || !st.fsAxes.length) return;
  const w = cv.clientWidth || 600;
  cv.width = w; cv.height = 120;
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, w, 120);
  const colors = ["#5b8cff", "#4bd08a", "#ffb454", "#ff6b6b", "#b48cff"];
  const maxAt = st.fsMaxAt || 1;
  st.fsAxes.forEach((a, idx) => {
    ctx.strokeStyle = colors[idx % colors.length];
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    a.actions.forEach((pt, i) => {
      const x = (pt[0] / maxAt) * (w - 2) + 1;
      const y = 118 - (pt[1] / 100) * 116;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
  if (t != null && isFinite(t)) {
    const x = Math.max(0, Math.min(w, (t / maxAt) * w));
    ctx.strokeStyle = "rgba(255,255,255,.8)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 120); ctx.stroke();
  }
}
$("#pv-video").addEventListener("timeupdate", e => {
  if (st.fsAxes && st.fsAxes.length) drawFunscriptCurve(e.target.currentTime * 1000);
});
function _releaseVid(v) { if (!v) return; try { v.pause(); v.removeAttribute('src'); v.load(); } catch (e) {} }
function closePreview() {
  $("#preview-modal").style.display = "none";
  stopSkel();
  _releaseVid($("#pv-video")); _releaseVid($("#pv-clip")); _releaseVid($("#pv-audio"));
  syncMediaPlayback();
}
document.getElementById("preview-close").addEventListener("click", closePreview);
document.getElementById("preview-modal").addEventListener("click", e => {
  if (e.target.id === "preview-modal") closePreview();
});
document.getElementById("check-all").addEventListener("change", e => {
  _saveCurrentScroll();
  const list = filteredVideos();
  if (e.target.checked) {
    list.forEach(v => st.sel.add(v.id));
  } else {
    const hadVis = list.some(v => st.sel.has(v.id));
    if (hadVis) list.forEach(v => st.sel.delete(v.id));
    else st.sel.clear();
  }
  st._restoringScroll = true;
  renderVideos();
  _restoreViewScroll("library");
});
document.getElementById("btn-clear-sel")?.addEventListener("click", () => {
  _saveCurrentScroll();
  st.sel.clear();
  st._restoringScroll = true;
  renderVideos();
  _restoreViewScroll("library");
});

// ===== 脚本管理 =====
let cmpEmu = null, cmpAxes = null, cmpSrcId = null;

async function loadScriptStatus(id) {
  const el = $("#script-status");
  const d = await api("/api/scripts/" + id);
  if (!d.ok) { el.textContent = "脚本数据获取失败"; return; }
  st.scripts = d;
  let html = "";
  if (d.active_source != null) {
    const a = d.linked.find(x => x.source_video_id === d.active_source);
    const nm = a ? a.name : ("#" + d.active_source);
    html += `<div class="di-row"><span>当前激活</span><b>${esc(nm)}${a && a.is_own ? "（自己的源）" : ""}</b></div>`;
  } else {
    html += `<div class="di-row"><span>当前激活</span><b>无脚本</b></div>`;
  }
  if (d.linked.length) {
    html += `<div class="di-row"><span>关联源</span><b>${d.linked.map(x => esc(x.name) + (x.active ? " ★" : "")).join("、")}</b></div>`;
  }
  el.innerHTML = html;
  $("#script-select-btn").textContent = (d.active_source != null) ? "切换脚本" : "关联脚本";
  $("#script-import-btn").style.display = d.own_source ? "none" : "";
}

async function openScriptSelect() {
  const d = st.scripts;
  if (!d) return;
  $("#script-select-modal").style.display = "flex";
  syncMediaPlayback();
  const mus = [...new Set(d.pool.filter(p => p.music_group != null).map(p => p.music_group))].sort((a,b)=>a-b);
  const dan = [...new Set(d.pool.filter(p => p.dance_group != null).map(p => p.dance_group))].sort((a,b)=>a-b);
  const gOpts = groupOptions();
  const musMap = new Map(gOpts.m);
  const danMap = new Map(gOpts.d);
  $("#ss-music").innerHTML = `<option value="">全部音乐组</option>` + mus.map(g => {
    const nm = musMap.get(g) || ("音乐组 " + g);
    const curTag = (d.music_group != null && g === d.music_group) ? "（当前分组）" : "";
    const dupTag = gOpts.mDup.has(nm) ? ` [#${g}·${gOpts.mCounts.get(g)||0}个]` : "";
    return `<option value="${g}">${esc(nm + dupTag + curTag)}</option>`;
  }).join("");
  $("#ss-dance").innerHTML = `<option value="">全部动作组</option>` + dan.map(g => {
    const nm = danMap.get(g) || ("动作组 " + g);
    const curTag = (d.dance_group != null && g === d.dance_group) ? "（当前分组）" : "";
    const dupTag = gOpts.dDup.has(nm) ? ` [#${g}·${gOpts.dCounts.get(g)||0}个]` : "";
    return `<option value="${g}">${esc(nm + dupTag + curTag)}</option>`;
  }).join("");
  if (d.music_group != null) $("#ss-music").value = String(d.music_group);
  // 右侧：当前要关联的视频动态预览
  $("#ss-cur-name").textContent = $("#detail-name").textContent || "";
  const v = $("#ss-cur-video");
  v.src = "/api/clip/" + st.detailId;
  v.onerror = () => { v.onerror = null; v.src = "/api/video/" + st.detailId; };
  v.load();
  v.play().catch(() => {});
  $("#ss-cur-info").textContent = "加载脚本信息…";
  api("/api/funscript/" + st.detailId).then(fd => {
    if (fd.ok && fd.axes && fd.axes.length) {
      $("#ss-cur-info").textContent = "当前脚本：" + fd.axes.map(a => a.axis + "(" + a.count + ")").join(" · ");
    } else {
      $("#ss-cur-info").textContent = "当前无关联脚本";
    }
  }).catch(() => { $("#ss-cur-info").textContent = ""; });
  renderScriptList();
}

function renderScriptList() {
  const d = st.scripts;
  if (!d) return;
  const name = ($("#ss-name").value || "").toLowerCase();
  const music = $("#ss-music").value, dance = $("#ss-dance").value;
  const list = d.pool.filter(p => {
    if (name && !p.name.toLowerCase().includes(name)) return false;
    if (music && String(p.music_group) !== music) return false;
    if (dance && String(p.dance_group) !== dance) return false;
    return true;
  });
  const el = $("#ss-list");
  _cleanupThumbsIn(el);
  if (!list.length) { el.innerHTML = `<div class="muted" style="padding:14px">没有匹配的源视频</div>`; return; }
  el.innerHTML = list.map(p => {
    const isActive = d.active_source != null && p.id === d.active_source;
    return `
    <div class="ss-item${isActive ? " active" : ""}">
      <video class="ss-thumb" data-src="/api/thumb_mp4/${p.id}" poster="/api/thumb/${p.id}" loop muted playsinline preload="none" onerror="this.style.visibility='hidden'"></video>
      <div class="ss-info">
        <div class="ss-name">${isActive ? '<span class="badge done">当前</span> ' : ""}${esc(p.name)}</div>
        <div class="muted" style="font-size:11px">${p.funscript_count} 轴 · ${(p.funscript_axes||[]).map(esc).join("/")}</div>
      </div>
      <div class="ss-actions">
        <button class="ghost small" data-cmp="${p.id}">对比</button>
        ${isActive ? '<button class="small btn-ok" disabled>已激活</button>' : `<button class="ghost small" data-act="${p.id}">激活</button>`}
      </div>
    </div>`;
  }).join("");
  el.querySelectorAll("[data-act]").forEach(b => b.addEventListener("click", () => activateScript(+b.dataset.act)));
  el.querySelectorAll("[data-cmp]").forEach(b => b.addEventListener("click", () => openCompare(+b.dataset.cmp)));
  el.querySelectorAll(".ss-thumb").forEach(v => observeThumb(v));
}

function closeScriptSelect() {
  _releaseVid($("#ss-cur-video"));
  _cleanupThumbsIn($("#ss-list"));
  $("#ss-list").innerHTML = "";
  $("#script-select-modal").style.display = "none";
  syncMediaPlayback();
}

async function activateScript(srcId) {
  const ok = await post("/api/scripts/activate", { video_id: st.detailId, source_video_id: srcId });
  if (!ok.ok) { alert(ok.error || "激活失败"); return; }
  closeScriptSelect();
  await loadScriptStatus(st.detailId);
  markDataDirty();
  if (st.activeView === "library") refreshLibrary();
  else if (st.activeView === "music") loadGroups("music");
  else if (st.activeView === "dance") loadGroups("dance");
}

async function importSource() {
  const r = await post("/api/pick_files");
  if (!r.ok) { if (r.error && r.error !== "已取消") alert(r.error); return; }
  const path = r.paths && r.paths[0];
  if (!path) return;
  const ok = await post("/api/scripts/import_source", { video_id: st.detailId, path });
  if (!ok.ok) { alert(ok.error || "导入失败"); return; }
  await loadScriptStatus(st.detailId);
  markDataDirty();
  if (st.activeView === "library") refreshLibrary();
  else if (st.activeView === "music") loadGroups("music");
  else if (st.activeView === "dance") loadGroups("dance");
}

async function validateScript() {
  if (!st.detailId) return;
  const r = await post("/api/scripts/validate", { video_id: st.detailId });
  if (!r.ok) { alert(r.error || "校验失败"); return; }
  if (!r.files || !r.files.length) { alert("没有关联脚本"); return; }
  const lines = r.files.map(f => {
    const tag = f.axis === "main" ? "主轴" : f.axis;
    let line = tag + ": " + (f.ok ? "✓ 正常" : "✗ " + f.errors.join("；"));
    if (f.warnings && f.warnings.length) line += "（" + f.warnings.length + " 个警告）";
    return line + " · " + f.count + " 个动作";
  });
  alert((r.all_ok ? "✅ 全部脚本校验通过\n\n" : "⚠️ 发现问题\n\n") + lines.join("\n"));
}

async function exportScript() {
  if (!st.detailId) return;
  const r = await post("/api/scripts/export", { video_id: st.detailId });
  if (!r.ok) { alert(r.error || "导出失败"); return; }
  alert("已导出 " + r.count + " 个轴到：\n" + r.path + (r.errors && r.errors.length ? "\n\n跳过：" + r.errors.join("；") : ""));
}

let cmpRafId = null;

async function openCompare(srcId) {
  cmpSrcId = srcId;
  const targetId = st.detailId;
  if (cmpRafId) { cancelAnimationFrame(cmpRafId); cmpRafId = null; }
  $("#compare-modal").style.display = "flex";
  syncMediaPlayback();
  $("#compare-name").textContent = "对比：当前视频 vs 源视频";
  const v1 = $("#cmp-v1"), v2 = $("#cmp-v2");
  _releaseVid(v1); _releaseVid(v2);
  setVideoSrc(v1, targetId);
  setVideoSrc(v2, srcId);
  const d = await api("/api/funscript/" + srcId);
  cmpAxes = (d.axes || []).filter(a => a.actions && a.actions.length);
  if (typeof _cmpDock1 !== "undefined" && _cmpDock1) _cmpDock1.setAxes(cmpAxes);
  if (typeof _cmpDock2 !== "undefined" && _cmpDock2) _cmpDock2.setAxes(cmpAxes);
  await initCmpEmu();
  setTimeout(() => { try { window.dispatchEvent(new Event("resize")); } catch (e) {} }, 80);
  // 模拟器自己的时钟：跟随视频播放/暂停，但不逐帧读 currentTime（浏览器更新粗，会跳）
  let simT = 0;
  // 只有时间差超过阈值才同步，避免 v1/v2 互相 seek 造成死循环卡顿
  const sync = (from, to) => {
    try {
      const diff = Math.abs((to.currentTime || 0) - (from.currentTime || 0));
      if (diff > 0.3) to.currentTime = from.currentTime;
      simT = from.currentTime || 0;
    } catch (e) {}
  };
  v1.onplay = () => { sync(v1, v2); v2.play().catch(()=>{}); };
  v2.onplay = () => { sync(v2, v1); v1.play().catch(()=>{}); };
  v1.onpause = () => v2.pause();
  v2.onpause = () => v1.pause();
  v1.onseeked = () => sync(v1, v2);
  v2.onseeked = () => sync(v2, v1);
  function tick(now) {
    if ($("#compare-modal").style.display === "none") { cmpRafId = null; return; }
    const dt = tick._prev ? Math.min((now - tick._prev) / 1000, 0.1) : 0;
    tick._prev = now;
    if (!v1.paused && !v1.ended) simT += dt * (v1.playbackRate || 1);
    const t = simT * 1000;
    try {
      // 模拟器每帧写，动作才平滑
      const vals = sampleCmpAxes(t);
      writeCmpEmu(vals);
      const cmpOsrChk = document.getElementById("cmp-osr-sync");
      if (!v1.paused && !v1.ended && cmpOsrChk && cmpOsrChk.checked && typeof OSR_BRIDGE !== "undefined" && OSR_BRIDGE.connected) {
        OSR_BRIDGE.pushAxes(vals, "compare");
      }
      // 进度条/状态行限流到 ~10fps，减少 DOM 开销
      if (!tick._uiLast || now - tick._uiLast >= 100) {
        tick._uiLast = now;
        drawCmpAxes(vals);
      }
      if (!tick._stLast || now - tick._stLast >= 200) {
        tick._stLast = now;
        const statusEl = $("#cmp-osr6-status");
        if (statusEl) {
          if (!cmpEmu) statusEl.textContent = "模拟器未加载";
          else {
            const ea = cmpEmu.axes || {};
            statusEl.textContent = "t=" + (t / 1000).toFixed(1) + "s · L0=" + (ea.L0 != null ? ea.L0.toFixed(2) : "-")
              + " L1=" + (ea.L1 != null ? ea.L1.toFixed(2) : "-")
              + " L2=" + (ea.L2 != null ? ea.L2.toFixed(2) : "-")
              + " R0=" + (ea.R0 != null ? ea.R0.toFixed(2) : "-")
              + " R1=" + (ea.R1 != null ? ea.R1.toFixed(2) : "-")
              + " R2=" + (ea.R2 != null ? ea.R2.toFixed(2) : "-");
          }
        }
      }
    } catch (err) {
      const statusEl = $("#cmp-osr6-status");
      if (statusEl) statusEl.textContent = "tick 异常：" + (err && err.message ? err.message : err);
    }
    cmpRafId = requestAnimationFrame(tick);
  }
  cmpRafId = requestAnimationFrame(tick);
}

function sampleCmpAxes(t) {
  const vals = { L0: 50, L1: 50, L2: 50, R0: 50, R1: 50, R2: 50 };
  for (const a of (cmpAxes || [])) {
    const ax = (a.axis || "").toUpperCase();
    if (!(ax in vals)) continue;
    const acts = a.actions;
    if (!acts || !acts.length) continue;
    // 二分找到 t 所在的动作区间
    let lo = 0, hi = acts.length - 1, idx = 0;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (acts[m][0] <= t) { idx = m; lo = m + 1; } else hi = m - 1; }
    if (idx >= acts.length - 1) {
      vals[ax] = acts[idx][1];
    } else {
      // funscript 标准：相邻动作间线性插值，避免阶跃卡顿
      const t0 = acts[idx][0], p0 = acts[idx][1];
      const t1 = acts[idx + 1][0], p1 = acts[idx + 1][1];
      const span = t1 - t0;
      const r = span > 0 ? Math.max(0, Math.min(1, (t - t0) / span)) : 0;
      vals[ax] = p0 + (p1 - p0) * r;
    }
  }
  return vals;
}

async function initCmpEmu() {
  const el = $("#cmp-osr6");
  if (cmpEmu) return;
  try {
    const mod = await import("/vendor/osr-emu/osr-emu.dist.module.min.js");
    cmpEmu = new mod.OSREmulator(el, { model: "SR6", scale: { L0: 2 } });
    setTimeout(() => { try { window.dispatchEvent(new Event("resize")); } catch (e) {} }, 80);
  } catch (e) {
    el.innerHTML = `<div class="muted" style="padding:14px">模拟器加载失败</div>`;
    const statusEl = $("#cmp-osr6-status");
    if (statusEl) statusEl.textContent = "加载失败：" + (e && e.message ? e.message : e);
  }
}

function writeCmpEmu(vals) {
  if (!cmpEmu || document.fullscreenElement) return;
  const AXES = ["L0", "L1", "L2", "R0", "R1", "R2"];
  const cmd = AXES.map(a => {
    const n = Math.max(0, Math.min(9999, Math.round((vals[a] || 50) * 99.99)));
    return a + String(n).padStart(4, "0") + "I50";
  }).join(" ") + "\n";
  try { cmpEmu.write(cmd); } catch (e) {}
}

function drawCmpAxes(vals) {
  if (typeof _cmpDock1 !== "undefined" && _cmpDock1) _cmpDock1.updateAxes(vals);
  if (typeof _cmpDock2 !== "undefined" && _cmpDock2) _cmpDock2.updateAxes(vals);
  // 全屏时底部对比页被遮挡，跳过隐藏 DOM 重绘节省 CPU/GPU
  if (document.fullscreenElement) return;
  const colors = { L0: "#5b8cff", L1: "#4bd08a", L2: "#ffb454", R0: "#ff6b6b", R1: "#b48cff", R2: "#e88cff" };
  const el = $("#cmp-axes");
  if (!el.dataset.built) {
    el.innerHTML = Object.keys(colors).map(a => `
      <div class="cmp-axis" data-axis="${a}">
        <div class="lbl">${a}</div>
        <div class="bar"><div class="fill" style="width:0%;background:${colors[a]}"></div></div>
        <div class="lbl val" style="width:34px;text-align:right">0</div>
      </div>`).join("");
    el.dataset.built = "1";
  }
  for (const a of Object.keys(colors)) {
    const row = el.querySelector('[data-axis="' + a + '"]');
    if (!row) continue;
    const v = Math.round(vals[a] || 50);
    row.querySelector(".fill").style.width = v + "%";
    row.querySelector(".val").textContent = v;
  }
}

function closeCompare() {
  if (cmpRafId) { cancelAnimationFrame(cmpRafId); cmpRafId = null; }
  _releaseVid($("#cmp-v1")); _releaseVid($("#cmp-v2"));
  if (typeof OSR_BRIDGE !== "undefined" && OSR_BRIDGE.connected) OSR_BRIDGE.hold();
  $("#compare-modal").style.display = "none";
  syncMediaPlayback();
}

function closeScriptHistory() {
  $("#history-modal").style.display = "none";
  syncMediaPlayback();
}

$("#script-select-btn").addEventListener("click", openScriptSelect);
$("#script-import-btn").addEventListener("click", importSource);
$("#script-validate-btn").addEventListener("click", validateScript);
$("#script-export-btn").addEventListener("click", exportScript);
$("#script-history-btn").addEventListener("click", openScriptHistory);
$("#history-close").addEventListener("click", closeScriptHistory);
$("#history-modal").addEventListener("click", e => { if (e.target.id === "history-modal") closeScriptHistory(); });

async function openScriptHistory() {
  if (st.detailId == null) return;
  const vid = st.detailId;
  $("#history-modal").style.display = "flex";
  syncMediaPlayback();
  $("#history-list").innerHTML = '<div class="muted" style="padding:14px">加载中…</div>';
  const d = await api(`/api/funscript/${vid}/history`);
  if (!d.ok) { $("#history-list").innerHTML = `<div class="muted" style="padding:14px">${esc(d.error || "加载失败")}</div>`; return; }
  $("#history-title").textContent = "脚本历史与回滚 · " + (d.video_name || ("#" + vid));
  const rows = [];
  if (d.source_backup) {
    const sb = d.source_backup;
    const fdesc = (sb.files || []).map(f => `${esc(f.filename)} (${f.actions}点)`).join(" · ");
    rows.push(`<div class="hist-item${sb.is_current ? " cur" : ""}">
      <div class="hist-meta">
        <div><span class="badge fs-single">原始源备份</span> ${sb.is_current ? '<span class="badge done">当前生效</span>' : ""} <b>最初导入的只读源脚本</b></div>
        <div class="hist-files">${fdesc || "-"}</div>
      </div>
      <div>${sb.is_current ? '<button class="small btn-ok" disabled>当前版本</button>' : '<button class="ghost small" data-rb="__source__">恢复原备份</button>'}</div>
    </div>`);
  }
  const kindMap = { backup: ["extracting", "写前旧脚本"], save: ["fs-single", "编辑写回"], rollback: ["fs-multi", "回滚记录"] };
  (d.revisions || []).forEach(r => {
    const km = kindMap[r.kind] || ["", r.kind];
    const fdesc = (r.files || []).map(f => `${esc(f.filename)} (${f.actions}点)`).join(" · ");
    rows.push(`<div class="hist-item${r.is_current ? " cur" : ""}">
      <div class="hist-meta">
        <div><span class="badge ${km[0]}">${km[1]}</span> ${r.is_current ? '<span class="badge done">当前生效</span>' : ""} <b>${esc(r.note || r.id)}</b> <span class="muted">${esc(fmtDateTime(r.created_at))}</span></div>
        <div class="hist-files">${fdesc || "-"}</div>
      </div>
      <div>${r.is_current ? '<button class="small btn-ok" disabled>当前版本</button>' : `<button class="ghost small" data-rb="${esc(r.id)}">回滚到此版</button>`}</div>
    </div>`);
  });
  $("#history-list").innerHTML = rows.length ? rows.join("") : '<div class="empty">暂无历史记录。从详情页进入「脚本编辑器」写回后会自动生成历史快照。</div>';
  $("#history-list").querySelectorAll("[data-rb]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const revId = btn.dataset.rb;
      if (!confirm("确定回滚到该版本？（当前磁盘上的脚本会先自动备份快照，可随时再撤回）")) return;
      btn.disabled = true;
      const r = await post(`/api/funscript/${vid}/rollback`, { revision_id: revId });
      if (!r.ok) { alert(r.error || "回滚失败"); btn.disabled = false; return; }
      alert("已回滚：" + (r.restored || []).join("、") + ((r.removed_old && r.removed_old.length) ? ("\n已清理旧文件：" + r.removed_old.join("、")) : ""));
      await openScriptHistory();
      await showDetail(vid);
      markDataDirty();
      if (st.activeView === "library") refreshLibrary();
      else if (st.activeView === "music") loadGroups("music");
      else if (st.activeView === "dance") loadGroups("dance");
    });
  });
}

window.addEventListener("message", e => {
  const msg = e.data;
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "funscript-updated") {
    markDataDirty();
    if (st.activeView === "library") refreshLibrary();
    else if (st.activeView === "music") loadGroups("music");
    else if (st.activeView === "dance") loadGroups("dance");
  } else if (msg.type === "osr-status-req") {
    OSR_BRIDGE.notifyEditor();
  } else if (msg.type === "osr-estop") {
    OSR_BRIDGE.estop();
  } else if (msg.type === "osr-open-panel") {
    switchView("osr");
  } else if (msg.type === "editor-header-sync") {
    _syncFunscriptBarState(msg);
  }
});
$("#script-select-close").addEventListener("click", closeScriptSelect);
$("#script-select-modal").addEventListener("click", e => { if (e.target.id === "script-select-modal") closeScriptSelect(); });
$("#ss-name").addEventListener("input", renderScriptList);
$("#ss-music").addEventListener("change", renderScriptList);
$("#ss-dance").addEventListener("change", renderScriptList);
$("#compare-close").addEventListener("click", closeCompare);
$("#compare-modal").addEventListener("click", e => { if (e.target.id === "compare-modal") closeCompare(); });
$("#cmp-activate").addEventListener("click", () => {
  if (cmpSrcId) { closeCompare(); activateScript(cmpSrcId); }
});

// ===== 自定义悬浮提示 =====
(function () {
  const tip = document.getElementById("tooltip");
  if (!tip) return;
  let activeEl = null;
  document.addEventListener("mouseover", e => {
    const t = e.target.closest("[data-tip]");
    if (!t || t === activeEl) return;
    activeEl = t;
    tip.textContent = t.getAttribute("data-tip");
    tip.style.display = "block";
    const r = t.getBoundingClientRect();
    let left = Math.min(window.innerWidth - 20 - tip.offsetWidth, r.left);
    if (left < 8) left = 8;
    let top = r.bottom + 6;
    if (top + tip.offsetHeight > window.innerHeight - 8) top = r.top - tip.offsetHeight - 6;
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  });
  document.addEventListener("mouseout", e => {
    if (!activeEl) return;
    if (!e.relatedTarget || !activeEl.contains(e.relatedTarget)) {
      activeEl = null;
      tip.style.display = "none";
    }
  });
})();

async function refreshLibrary() {
  if (st.activeView === "library") _saveCurrentScroll();
  const d = await api("/api/library");
  if (d.configured===false) { st.configured=false; applyGate(); return; }
  st.configured = true; st.videos = d.videos; st.cats = d.categories;
  st.videos.forEach(v => { v._nameLower = (v.name || "").toLowerCase(); });
  st.videoMap = new Map(st.videos.map(v => [v.id, v]));
  // 清理已从库中删除或失效的残留选中 ID，防止列表无勾选却仍显示「已选 N 个」
  for (const id of [...st.sel]) { if (!st.videoMap.has(id)) st.sel.delete(id); }
  st.dirty.library = false; st.loaded.library = true;
  const keep = st.activeView === "library";
  if (keep) st._restoringScroll = true;
  renderCatBar(); renderAssignSelect(); renderGroupFilters(); renderVideos();
  if (keep) _restoreViewScroll("library");
}
function renderCatBar() {
  const el = $("#cat-bar"); el.innerHTML="";
  const all=document.createElement("span"); all.className="chip"+(st.filterCat==null?" on":""); all.innerHTML="<span>全部</span>";
  all.onclick=()=>{st.filterCat=null; renderCatBar(); renderVideos();};
  el.appendChild(all);
  st.cats.forEach(c => {
    const s=document.createElement("span"); s.className="chip"+(st.filterCat===c.id?" on":"");
    s.innerHTML=`<span>${esc(c.name)} (${c.count})</span>`;
    s.onclick=()=>{st.filterCat=c.id; renderCatBar(); renderVideos();};
    el.appendChild(s);
  });
}
function renderAssignSelect() {
  const sel = $("#assign-cat"); sel.innerHTML = '<option value="0">选择分类…</option>';
  st.cats.forEach(c => { const o=document.createElement("option"); o.value=c.id; o.textContent=c.name; sel.appendChild(o); });
}

// ---- 搜索 / 分组过滤 ----
function _syncGroupsIntoVideos(type, d) {
  if (!d || !d.configured || !Array.isArray(d.groups) || !st.videoMap || !st.videoMap.size) return;
  const colKey = type === "music" ? "music_group" : "dance_group";
  const colName = type === "music" ? "music_name" : "dance_name";
  d.groups.forEach(g => {
    const gk = g.key;
    const gn = g.name || ((type === "music" ? "M" : "D") + gk);
    (g.members || []).forEach(m => {
      const v = st.videoMap.get(m.id);
      if (v) {
        v[colKey] = gk;
        v[colName] = gn;
      }
    });
  });
  if (st.loaded.library) renderGroupFilters();
}

function groupOptions(freshMusic) {
  const m = new Map(); const d = new Map();
  const mCounts = new Map(); const dCounts = new Map();
  const gm = (freshMusic && freshMusic.configured && Array.isArray(freshMusic.groups)) ? freshMusic : _groupStore.music;
  const useFreshMusic = !!(gm && gm.configured && Array.isArray(gm.groups) && (freshMusic || !st.dirty.music || st.dirty.library || !st.videos.length));
  if (useFreshMusic) {
    gm.groups.forEach(g => {
      m.set(g.key, g.name || ("M" + g.key));
      mCounts.set(g.key, (g.members || []).length);
    });
  }
  const gd = _groupStore.dance;
  const useFreshDance = !!(gd && gd.configured && Array.isArray(gd.groups) && (!st.dirty.dance || st.dirty.library || !st.videos.length));
  if (useFreshDance) {
    gd.groups.forEach(g => {
      d.set(g.key, g.name || ("D" + g.key));
      dCounts.set(g.key, (g.members || []).length);
    });
  }
  if (!useFreshMusic || !useFreshDance) {
    st.videos.forEach(v => {
      if (!useFreshMusic && v.music_group != null) {
        m.set(v.music_group, v.music_name || ("M"+v.music_group));
        mCounts.set(v.music_group, (mCounts.get(v.music_group) || 0) + 1);
      }
      if (!useFreshDance && v.dance_group != null) {
        d.set(v.dance_group, v.dance_name || ("D"+v.dance_group));
        dCounts.set(v.dance_group, (dCounts.get(v.dance_group) || 0) + 1);
      }
    });
  }
  const _dups = (mp) => {
    const c = new Map();
    for (const nm of mp.values()) c.set(nm, (c.get(nm) || 0) + 1);
    return new Set([...c.entries()].filter(([, n]) => n > 1).map(([nm]) => nm));
  };
  return {
    m: [...m.entries()].sort((a,b)=>a[0]-b[0]),
    d: [...d.entries()].sort((a,b)=>a[0]-b[0]),
    mCounts, dCounts,
    mDup: _dups(m), dDup: _dups(d),
  };
}

function _syncGroupNameLocally(type, gkey, newName, musicInfo = undefined) {
  const key = Number(gkey);
  const name = String(newName || "").trim();
  if (!name || !Number.isFinite(key)) return;
  // 1. 同步分组列表缓存
  const cached = _groupStore[type];
  if (cached && cached.groups) {
    const target = cached.groups.find(g => g.key === key);
    if (target) {
      target.name = name;
      target.renamed = true;
      if (musicInfo !== undefined && musicInfo !== null) {
        target.music_info = musicInfo;
      }
    }
  }
  // 2. 立即同步内存中的 st.videos（原文件列表 / 筛选下拉 / 详情页移动分组 / 关联脚本弹窗均依赖它）
  const colKey = type === "music" ? "music_group" : "dance_group";
  const colName = type === "music" ? "music_name" : "dance_name";
  (st.videos || []).forEach(v => {
    if (v[colKey] === key) v[colName] = name;
  });
  if (st.loaded.library) {
    renderGroupFilters();
    if (st.activeView === "library") renderVideos();
  }
  // 3. 同步播放页当前分组横幅
  if (typeof PLAYER !== "undefined" && PLAYER.groupFilter && PLAYER.groupFilter.type === type && PLAYER.groupFilter.key === key) {
    PLAYER.groupFilter.name = name;
    _playerUpdateGroupBar();
  }
  // 4. 同步音频分组待确认列表中的当前组名
  if (type === "music" && typeof _musicIdReview !== "undefined" && Array.isArray(_musicIdReview.items)) {
    let changed = false;
    _musicIdReview.items.forEach(it => {
      if (it.group_key === key) { it.current_name = name; changed = true; }
    });
    if (changed && _musicIdReview.open) _renderMusicIdReview();
  }
  if (type === "music") _updateMusicIdHint();
  markDataDirty("library");
}
function updateMselLabel(btnId, selected) {
  const b = document.getElementById(btnId);
  b.textContent = selected.size ? b.dataset.label + " (" + selected.size + ") ▾" : b.dataset.label + " ▾";
}
function renderMsel(panelId, btnId, options, selected, counts, dupNames) {
  const panel = document.getElementById(panelId);
  panel.innerHTML = "";
  panel.onclick = e => e.stopPropagation();  // 点面板内部不触发「点外部关闭」
  if (!options.length) { panel.innerHTML = '<div class="muted" style="padding:4px 8px">暂无分组</div>'; return; }
  options.forEach(([key, name]) => {
    const lab = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox"; cb.checked = selected.has(key);
    cb.addEventListener("change", () => {
      cb.checked ? selected.add(key) : selected.delete(key);
      renderVideos();
      updateMselLabel(btnId, selected);
    });
    lab.appendChild(cb);
    const labelTxt = (dupNames && dupNames.has(name))
      ? `${name} (#${key} · ${(counts && counts.get(key)) || 0}个)`
      : name;
    lab.appendChild(document.createTextNode(labelTxt));
    panel.appendChild(lab);
  });
}
function renderGroupFilters() {
  const { m, d, mCounts, dCounts, mDup, dDup } = groupOptions();
  renderMsel("msel-music", "msel-music-btn", m, st.fMusic, mCounts, mDup);
  renderMsel("msel-dance", "msel-dance-btn", d, st.fDance, dCounts, dDup);
  updateMselLabel("msel-music-btn", st.fMusic);
  updateMselLabel("msel-dance-btn", st.fDance);
}
let _searchTimer = null;
document.getElementById("search").addEventListener("input", e => {
  st.search = e.target.value.trim();
  clearTimeout(_searchTimer);
  _searchTimer = setTimeout(() => renderVideos(), 200);
});
document.getElementById("status-filter").addEventListener("change", e => { st.fStatus = e.target.value; renderVideos(); });
document.getElementById("fs-filter").addEventListener("change", e => { st.fsLevel = e.target.value; renderVideos(); });
document.getElementById("btn-reset-filter").addEventListener("click", () => {
  st.search = ""; $("#search").value = "";
  st.fMusic.clear(); st.fDance.clear(); st.filterCat = null;
  st.fStatus = "all"; $("#status-filter").value = "all";
  st.fsLevel = "all"; $("#fs-filter").value = "all";
  renderCatBar(); renderGroupFilters(); renderVideos();
});
document.getElementById("msel-music-btn").addEventListener("click", e => {
  e.stopPropagation();
  const p = document.getElementById("msel-music");
  document.getElementById("msel-dance").classList.remove("open");
  p.classList.toggle("open");
});
document.getElementById("msel-dance-btn").addEventListener("click", e => {
  e.stopPropagation();
  const p = document.getElementById("msel-dance");
  document.getElementById("msel-music").classList.remove("open");
  p.classList.toggle("open");
});
document.addEventListener("click", () => { document.querySelectorAll(".msel-panel").forEach(p => p.classList.remove("open")); });
function filteredVideos() {
  let list = st.videos;
  if (st.filterCat != null) list = list.filter(v => v.cats.includes(st.filterCat));
  if (st.search) { const q = st.search.toLowerCase(); list = list.filter(v => (v._nameLower || "").includes(q)); }
  if (st.fStatus !== "all") {
    list = list.filter(v => st.fStatus === "done" ? v.status === "ok" : v.status === st.fStatus);
  }
  if (st.fMusic.size) list = list.filter(v => v.music_group != null && st.fMusic.has(v.music_group));
  if (st.fDance.size) list = list.filter(v => v.dance_group != null && st.fDance.has(v.dance_group));
  if (st.fsLevel !== "all") {
    list = list.filter(v => {
      const n = v.funscript_count || 0;
      if (st.fsLevel === "none") return n === 0;
      if (st.fsLevel === "single") return n === 1;
      return n >= 2;  // multi
    });
  }
  return list;
}

// ---- 原文件零依赖虚拟渲染（列表/网格通用，>200 条自动启用，滚动时复用已挂载节点）----
const VLIST_THRESHOLD = 200;
const VLIST = {
  active: false,
  mode: "list",
  size: "m",
  list: [],
  cols: 1,
  rowH: 52,
  measured: false,
  startRow: -1,
  endRow: -1,
  mounted: new Map(),
  topEl: null,
  botEl: null,
  bodyEl: null,
  raf: null,
  forceNext: false,
};
function _vlistGridCols(containerW, size) {
  const minW = size === "s" ? 110 : (size === "l" ? 260 : 170);
  const gap = 14;
  const w = containerW || (_mainEl ? Math.max(300, _mainEl.clientWidth - 52) : 960);
  return Math.max(1, Math.floor((w + gap) / (minW + gap)));
}
function _vlistEstRowH(mode, size) {
  if (mode === "list") return 51;
  return size === "s" ? 185 : (size === "l" ? 265 : 220);
}
function _vlistReset() {
  if (VLIST.raf) { cancelAnimationFrame(VLIST.raf); VLIST.raf = null; }
  VLIST.active = false;
  VLIST.list = [];
  VLIST.mounted.clear();
  VLIST.topEl = VLIST.botEl = VLIST.bodyEl = null;
  VLIST.startRow = VLIST.endRow = -1;
  VLIST.measured = false;
}
function _vlistScheduleUpdate(force) {
  if (!VLIST.active) return;
  if (force) VLIST.forceNext = true;
  if (!VLIST.raf) {
    VLIST.raf = requestAnimationFrame(() => {
      VLIST.raf = null;
      const f = VLIST.forceNext;
      VLIST.forceNext = false;
      _vlistRenderWindow(f);
    });
  }
}
function _vlistRenderWindow(force) {
  if (!VLIST.active || !VLIST.bodyEl || !_mainEl) return;
  const el = $("#video-list");
  if (!el) return;
  const list = VLIST.list;
  const n = list.length;
  if (!n) return;
  if (VLIST.mode === "grid") {
    const newCols = _vlistGridCols(el.clientWidth, VLIST.size);
    if (newCols !== VLIST.cols) {
      VLIST.cols = newCols;
      VLIST.measured = false;
      force = true;
    }
  } else {
    VLIST.cols = 1;
  }
  const cols = VLIST.cols;
  const totalRows = Math.ceil(n / cols);
  const rowH = Math.max(32, VLIST.rowH);
  const listTop = el.offsetTop || 0;
  const relTop = Math.max(0, _mainEl.scrollTop - listTop);
  const viewH = _mainEl.clientHeight || window.innerHeight || 800;
  const overscan = VLIST.mode === "grid" ? 3 : 8;
  const startRow = Math.max(0, Math.floor(relTop / rowH) - overscan);
  const endRow = Math.min(totalRows, Math.ceil((relTop + viewH) / rowH) + overscan);
  if (!force && startRow === VLIST.startRow && endRow === VLIST.endRow) return;
  VLIST.startRow = startRow;
  VLIST.endRow = endRow;

  const startIdx = startRow * cols;
  const endIdx = Math.min(n, endRow * cols);
  const nextIds = new Set();
  for (let i = startIdx; i < endIdx; i++) nextIds.add(list[i].id);

  // 卸载离开窗口的节点（释放动图观察器与解码器），保留仍在窗口内的节点不闪烁
  for (const [id, node] of VLIST.mounted) {
    if (!nextIds.has(id)) {
      _cleanupThumbsIn(node);
      node.remove();
      VLIST.mounted.delete(id);
    }
  }

  const topPx = startRow * rowH;
  const botPx = Math.max(0, (totalRows - endRow) * rowH);
  if (VLIST.mode === "list") {
    VLIST.topEl.firstChild.style.height = topPx + "px";
    VLIST.botEl.firstChild.style.height = botPx + "px";
    let cursor = VLIST.topEl.nextSibling;
    for (let i = startIdx; i < endIdx; i++) {
      const v = list[i];
      let tr = VLIST.mounted.get(v.id);
      if (!tr) {
        tr = listRow(v);
        VLIST.mounted.set(v.id, tr);
      }
      if (tr === cursor) cursor = cursor.nextSibling;
      else VLIST.bodyEl.insertBefore(tr, cursor);
    }
    if (!VLIST.measured && endIdx > startIdx) {
      const sample = VLIST.mounted.get(list[startIdx].id);
      if (sample && sample.offsetHeight >= 32) {
        VLIST.rowH = sample.offsetHeight;
        VLIST.measured = true;
        VLIST.topEl.firstChild.style.height = (startRow * VLIST.rowH) + "px";
        VLIST.botEl.firstChild.style.height = Math.max(0, (totalRows - endRow) * VLIST.rowH) + "px";
      }
    }
  } else {
    VLIST.topEl.style.height = topPx + "px";
    VLIST.botEl.style.height = botPx + "px";
    let cursor = VLIST.bodyEl.firstChild;
    for (let i = startIdx; i < endIdx; i++) {
      const v = list[i];
      let card = VLIST.mounted.get(v.id);
      if (!card) {
        card = gridCard(v);
        VLIST.mounted.set(v.id, card);
      }
      if (card === cursor) cursor = cursor.nextSibling;
      else VLIST.bodyEl.insertBefore(card, cursor);
    }
    if (!VLIST.measured && endIdx > startIdx) {
      const sample = VLIST.mounted.get(list[startIdx].id);
      if (sample && sample.offsetHeight >= 80) {
        VLIST.rowH = sample.offsetHeight + 14;
        VLIST.measured = true;
        VLIST.topEl.style.height = (startRow * VLIST.rowH) + "px";
        VLIST.botEl.style.height = Math.max(0, (totalRows - endRow) * VLIST.rowH) + "px";
      }
    }
  }
}

function renderVideos() {
  const list = filteredVideos();
  $("#video-empty").style.display = list.length ? "none" : "";
  const el = $("#video-list");
  _cleanupThumbsIn(el);
  _vlistReset();
  el.innerHTML = "";
  if (list.length > VLIST_THRESHOLD) {
    VLIST.active = true;
    VLIST.mode = st.view;
    VLIST.size = st.thumbSize;
    VLIST.list = list;
    VLIST.rowH = _vlistEstRowH(st.view, st.thumbSize);
    if (st.view === "grid") {
      el.className = "";
      const top = document.createElement("div");
      const win = document.createElement("div");
      win.className = "grid size-" + st.thumbSize;
      const bot = document.createElement("div");
      el.appendChild(top); el.appendChild(win); el.appendChild(bot);
      VLIST.topEl = top; VLIST.bodyEl = win; VLIST.botEl = bot;
    } else {
      el.className = "";
      const t = document.createElement("table");
      const thead = document.createElement("thead");
      thead.innerHTML = `<tr><th style="width:30px"></th><th style="width:76px"></th><th>文件</th><th>时长</th><th>音乐组</th><th>动作组</th><th>脚本</th><th>状态</th></tr>`;
      const tb = document.createElement("tbody");
      const topTr = document.createElement("tr");
      topTr.innerHTML = `<td colspan="8" style="height:0;padding:0;border:0"></td>`;
      const botTr = document.createElement("tr");
      botTr.innerHTML = `<td colspan="8" style="height:0;padding:0;border:0"></td>`;
      tb.appendChild(topTr); tb.appendChild(botTr);
      t.appendChild(thead); t.appendChild(tb);
      el.appendChild(t);
      VLIST.topEl = topTr; VLIST.bodyEl = tb; VLIST.botEl = botTr;
    }
    _vlistRenderWindow(true);
  } else if (st.view === "grid") {
    el.className = "grid size-" + st.thumbSize;
    const frag = document.createDocumentFragment();
    list.forEach(v => frag.appendChild(gridCard(v)));
    el.appendChild(frag);
  } else {
    el.className = "";
    el.appendChild(listTable(list));
  }
  updateSelUI(list);
}
function updateSelUI(cachedList) {
  if (st.videoMap && st.videoMap.size > 0) {
    for (const id of [...st.sel]) { if (!st.videoMap.has(id)) st.sel.delete(id); }
  } else if (st.loaded.library && !st.videos.length) {
    st.sel.clear();
  }
  const list = cachedList || filteredVideos();
  const visSel = list.reduce((n, v) => n + (st.sel.has(v.id) ? 1 : 0), 0);
  const ckAll = $("#check-all");
  if (ckAll) {
    ckAll.checked = list.length > 0 && visSel === list.length;
    ckAll.indeterminate = visSel > 0 && visSel < list.length;
  }
  const info = $("#sel-info");
  if (info) {
    if (!st.sel.size) {
      info.textContent = "未选择";
    } else if (visSel < st.sel.size) {
      info.textContent = `已选 ${st.sel.size} 个（当前筛选 ${visSel} 个）`;
    } else {
      info.textContent = `已选 ${st.sel.size} 个`;
    }
  }
  const clrBtn = $("#btn-clear-sel");
  if (clrBtn) clrBtn.style.display = st.sel.size > 0 ? "" : "none";
}
function toggleSel(id) {
  st.sel.has(id) ? st.sel.delete(id) : st.sel.add(id);
}
document.getElementById("video-list").addEventListener("click", e => {
  const hoverBtn = e.target.closest(".hover-btns button");
  if (hoverBtn) {
    const card = hoverBtn.closest(".card");
    const vid = card ? parseInt(card.dataset.id, 10) : 0;
    const v = st.videoMap.get(vid);
    if (!v) return;
    if (hoverBtn.dataset.kind === "skel") { openPreview(v.id, v.name, true); return; }
    playOne(v.id, hoverBtn.dataset.kind, v.name);
    return;
  }
  const tr = e.target.closest("tbody tr[data-id]");
  if (tr) {
    const id = parseInt(tr.dataset.id, 10);
    if (e.target.dataset.cb === "") {
      toggleSel(id);
      tr.classList.toggle("sel", st.sel.has(id));
      updateSelUI();
      return;
    }
    if (e.target.tagName === "IMG" || e.target.classList.contains("list-name")) {
      showDetail(id);
      return;
    }
    toggleSel(id);
    tr.classList.toggle("sel", st.sel.has(id));
    const cb = tr.querySelector("input[data-cb]");
    if (cb) cb.checked = st.sel.has(id);
    updateSelUI();
    return;
  }
  const card = e.target.closest(".card[data-id]");
  if (card) {
    const id = parseInt(card.dataset.id, 10);
    if (e.target.classList.contains("ck")) {
      toggleSel(id);
      card.classList.toggle("sel", st.sel.has(id));
      e.target.checked = st.sel.has(id);
      updateSelUI();
      return;
    }
    if (e.target.tagName === "IMG" || e.target.tagName === "VIDEO" || e.target.classList.contains("name")) {
      showDetail(id);
      return;
    }
    toggleSel(id);
    card.classList.toggle("sel", st.sel.has(id));
    const cb = card.querySelector(".ck");
    if (cb) cb.checked = st.sel.has(id);
    updateSelUI();
  }
});
function listRow(v) {
  const tr = document.createElement("tr");
  if (st.sel.has(v.id)) tr.className="sel";
  if (v.status==="no_pose") tr.classList.add("np");
  tr.dataset.id = v.id;
  const checked = st.sel.has(v.id) ? "checked":"";
  tr.innerHTML = `<td><input type="checkbox" data-cb ${checked}></td>
    <td><img class="thumb-sm" src="${mediaThumbUrl(v)}" onerror="this.onerror=null;this.src='/api/thumb/${v.id}'" loading="lazy" decoding="async"></td>
    <td><span class="list-name">${esc(v.name)}</span></td><td>${v.duration}s</td>
    <td>${v.music_name||"-"}</td>
    <td>${v.dance_grouped ? (v.dance_name||"已分组") : (["ok","no_pose"].includes(v.status) ? '<span class="muted">未分组</span>' : "-")}</td>
    <td>${funscriptBadge(v)}</td>
    <td>${stateBadge("音乐", v.music_state)} ${stateBadge("动作", v.dance_state)}</td>`;
  return tr;
}
function listTable(list) {
  const t = document.createElement("table");
  const thead = document.createElement("thead");
  thead.innerHTML = `<tr><th style="width:30px"></th><th style="width:76px"></th><th>文件</th><th>时长</th><th>音乐组</th><th>动作组</th><th>脚本</th><th>状态</th></tr>`;
  const tb = document.createElement("tbody");
  const frag = document.createDocumentFragment();
  list.forEach(v => frag.appendChild(listRow(v)));
  tb.appendChild(frag);
  t.appendChild(thead); t.appendChild(tb);
  return t;
}
function gridCard(v) {
  const d = document.createElement("div");
  d.className = "card" + (st.sel.has(v.id) ? " sel":"");
  d.dataset.id = v.id;
  const checked = st.sel.has(v.id) ? "checked":"";
  const media = st.anim
    ? `<video class="thumb-media" loop muted playsinline preload="none" poster="${mediaThumbUrl(v)}" data-src="${mediaPreviewUrl(v)}" data-fallback="/api/preview_video/${v.id}"></video>`
    : `<img class="thumb-media" src="${mediaThumbUrl(v)}" onerror="this.onerror=null;this.src='/api/thumb/${v.id}'" loading="lazy" decoding="async">`;
  d.innerHTML = `<input type="checkbox" class="ck" ${checked}>
    <div class="thumb-wrap">
      ${media}
    </div>
    <div class="meta"><div class="name">${esc(v.name)}</div>
    <div class="badges">${stateBadge("音乐", v.music_state)}${stateBadge("动作", v.dance_state)}${funscriptBadge(v)}</div>${(v.music_name||v.dance_name)?`<div class="grp-badges">${v.music_name?`<span class="badge grp" data-tip="音乐:${esc(v.music_name)}">音乐:${esc(v.music_name)}</span>`:""}${v.dance_name?`<span class="badge grp" data-tip="动作:${esc(v.dance_name)}">动作:${esc(v.dance_name)}</span>`:""}</div>`:""}</div>`;
  observeThumb(d.querySelector("video.thumb-media"));
  return d;
}

// ---- 分组（容器级事件委托 + 本地即时搜索）----
const _groupStore = { music: null, dance: null };
const _groupSearchTimer = { music: null, dance: null };

function _updateGroupSplitBar(grp) {
  const bar = grp ? grp.querySelector(".group-split-bar") : null;
  if (!bar) return;
  const members = [...grp.querySelectorAll(".member[data-vid]")];
  const total = members.length;
  const sel = members.filter(m => m.classList.contains("split-sel"));
  const n = sel.length;
  const lbl = bar.querySelector(".gsb-label");
  if (lbl) lbl.textContent = `✂ 点击下方视频勾选要拆出的成员（已选 ${n} / ${total} 个）`;
  const btnNew = bar.querySelector(".gsb-merge-new");
  if (btnNew) {
    btnNew.disabled = (n === 0 || n >= total);
    btnNew.textContent = n > 0 ? `✂ 拆成 1 个新组 (${n})` : "✂ 拆成 1 个新组";
    btnNew.title = n >= total ? "全部选中时请点击「各自独立成组」，或至少保留 1 个视频在原组" : "把已选视频一起移入 1 个新建分组";
  }
  const btnSep = bar.querySelector(".gsb-separate");
  if (btnSep) {
    btnSep.disabled = (n === 0 || total < 2);
    btnSep.textContent = n > 1 ? `✂ 各自独立成组 (${n})` : "✂ 各自独立成组";
    btnSep.title = "把每个已选视频分别拆成单独的新分组";
  }
  const btnAll = bar.querySelector(".gsb-all");
  if (btnAll) btnAll.textContent = (n >= total && total > 0) ? "清空" : "全选";
}

function _exitGroupSplitMode(grp) {
  if (!grp) return;
  grp.classList.remove("split-mode");
  const bar = grp.querySelector(".group-split-bar");
  if (bar) bar.remove();
  grp.querySelectorAll(".member.split-sel").forEach(m => m.classList.remove("split-sel"));
  const btn = grp.querySelector(".group-split-btn");
  if (btn) btn.textContent = "✂ 拆分";
}

function _toggleGroupSplitMode(grp, type) {
  if (!grp) return;
  if (grp.classList.contains("split-mode")) {
    _exitGroupSplitMode(grp);
    return;
  }
  const members = grp.querySelectorAll(".member[data-vid]");
  if (members.length < 2) return;
  grp.classList.add("split-mode");
  const head = grp.querySelector(".group-head");
  const btn = grp.querySelector(".group-split-btn");
  if (btn) btn.textContent = "✕ 退出拆分";
  const bar = document.createElement("div");
  bar.className = "group-split-bar";
  bar.dataset.gtype = type;
  bar.innerHTML = `<span class="gsb-label"></span>`
    + `<input type="text" class="gsb-input" placeholder="新分组名（留空默认取首个视频名）">`
    + `<button type="button" class="small gsb-primary gsb-merge-new" disabled>✂ 拆成 1 个新组</button>`
    + `<button type="button" class="ghost small gsb-separate" disabled>✂ 各自独立成组</button>`
    + `<button type="button" class="ghost small gsb-all">全选</button>`
    + `<button type="button" class="ghost small gsb-cancel">取消</button>`;
  if (head) head.insertAdjacentElement("afterend", bar);
  _updateGroupSplitBar(grp);
}

function _buildGroupMusicMetaEl(mi) {
  if (!mi || typeof mi !== "object") return null;
  const parts = [];
  if (mi.artist) parts.push(`<span class="gmm-item"><b>歌手</b> ${esc(mi.artist)}</span>`);
  if (mi.album) parts.push(`<span class="gmm-item"><b>专辑</b> ${esc(mi.album)}</span>`);
  if (mi.genre) parts.push(`<span class="gmm-tag">${esc(mi.genre)}</span>`);
  if (mi.label) parts.push(`<span class="gmm-tag">${esc(mi.label)}</span>`);
  if (mi.release_date) parts.push(`<span class="gmm-tag">${esc(mi.release_date)}</span>`);
  if (mi.route) parts.push(`<span class="gmm-tag" title="识曲依据">${esc(mi.route)}</span>`);
  if (mi.shazam_url) parts.push(`<a class="gmm-link" href="${esc(mi.shazam_url)}" target="_blank" rel="noopener">Shazam ↗</a>`);
  if (!parts.length && !mi.cover_url) return null;
  const el = document.createElement("div");
  el.className = "group-music-meta";
  const cover = mi.cover_url
    ? `<img class="gmm-cover" src="${esc(mi.cover_url)}" loading="lazy" onerror="this.remove()">`
    : "";
  el.innerHTML = cover + parts.join("") + `<button type="button" class="ghost small gmm-edit-btn" title="编辑歌手、专辑、流派、厂牌、发行日">✎ 编辑信息</button>`;
  return el;
}

function _renderOrUpdateGroupMusicMeta(grp, mi) {
  if (!grp) return;
  const oldEd = grp.querySelector(".group-music-editor");
  if (oldEd) oldEd.remove();
  const old = grp.querySelector(".group-music-meta");
  const next = _buildGroupMusicMetaEl(mi);
  if (old) {
    if (next) old.replaceWith(next);
    else old.remove();
  } else if (next) {
    const head = grp.querySelector(".group-head");
    if (head) head.insertAdjacentElement("afterend", next);
  }
}

function _openGroupMusicMetaEditor(grp, gkey) {
  if (!grp || !Number.isFinite(gkey)) return;
  const existingEd = grp.querySelector(".group-music-editor");
  if (existingEd) {
    existingEd.querySelector("input")?.focus();
    return;
  }
  const cached = (_groupStore.music && _groupStore.music.groups) ? _groupStore.music.groups.find(x => x.key === gkey) : null;
  const curMi = (cached && cached.music_info && typeof cached.music_info === "object") ? { ...cached.music_info } : {};
  const metaEl = grp.querySelector(".group-music-meta");
  if (metaEl) metaEl.classList.add("hidden");

  const ed = document.createElement("div");
  ed.className = "group-music-editor";
  ed.dataset.gkey = String(gkey);
  ed._baseMi = curMi;
  ed.innerHTML = `
    <label>歌手 <input type="text" class="gme-artist" value="${esc(curMi.artist || "")}" placeholder="如 tamboss"></label>
    <label>专辑 <input type="text" class="gme-album" value="${esc(curMi.album || "")}" placeholder="如 rosy"></label>
    <label>流派 <input type="text" class="gme-genre" value="${esc(curMi.genre || "")}" placeholder="如 Dance"></label>
    <label>厂牌 <input type="text" class="gme-label" value="${esc(curMi.label || "")}" placeholder="厂牌/发行方"></label>
    <label>发行日 <input type="text" class="gme-date" value="${esc(curMi.release_date || "")}" placeholder="YYYY-MM-DD"></label>
    <span class="gme-actions">
      <button type="button" class="small gme-save">确定</button>
      <button type="button" class="ghost small gme-cancel">取消</button>
      ${Object.keys(curMi).length ? `<button type="button" class="ghost small gme-clear" style="color:var(--bad)" title="清空该组绑定的音乐信息">清空</button>` : ""}
    </span>`;
  const head = grp.querySelector(".group-head");
  if (head) head.insertAdjacentElement("afterend", ed);
  const firstInp = ed.querySelector(".gme-artist");
  if (firstInp) { firstInp.focus(); firstInp.select(); }
}

["music", "dance"].forEach(type => {
  const box = document.getElementById(type + "-groups");
  if (box) {
    const _enterMusicRenameEdit = (head) => {
      if (!head) return;
      const textEl = head.querySelector(".group-name-text");
      const inp = head.querySelector("input[data-gkey]");
      const editBtn = head.querySelector(".group-rename-edit");
      const okBtn = head.querySelector(".group-rename-ok");
      const cancelBtn = head.querySelector(".group-rename-cancel");
      const metaAddBtn = head.querySelector(".group-meta-add");
      if (!inp) return;
      inp.value = inp.dataset.origName ?? (textEl ? textEl.textContent : "") ?? "";
      inp.classList.remove("hidden", "dirty");
      if (textEl) textEl.classList.add("hidden");
      if (editBtn) editBtn.classList.add("hidden");
      if (okBtn) { okBtn.classList.remove("hidden"); okBtn.disabled = !inp.value.trim(); }
      if (cancelBtn) cancelBtn.classList.remove("hidden");
      if (metaAddBtn) metaAddBtn.classList.remove("hidden");
      inp.focus();
      inp.select();
    };
    const _exitMusicRenameEdit = (head, savedName = null) => {
      if (!head) return;
      const textEl = head.querySelector(".group-name-text");
      const inp = head.querySelector("input[data-gkey]");
      const editBtn = head.querySelector(".group-rename-edit");
      const okBtn = head.querySelector(".group-rename-ok");
      const cancelBtn = head.querySelector(".group-rename-cancel");
      const metaAddBtn = head.querySelector(".group-meta-add");
      if (savedName !== null) {
        if (textEl) { textEl.textContent = savedName; textEl.title = savedName; }
        if (inp) { inp.value = savedName; inp.dataset.origName = savedName; }
      } else if (inp) {
        inp.value = inp.dataset.origName ?? (textEl ? textEl.textContent : "") ?? "";
      }
      if (inp) { inp.classList.add("hidden"); inp.classList.remove("dirty"); }
      if (okBtn) okBtn.classList.add("hidden");
      if (cancelBtn) cancelBtn.classList.add("hidden");
      if (metaAddBtn) metaAddBtn.classList.add("hidden");
      if (textEl) textEl.classList.remove("hidden");
      if (editBtn) editBtn.classList.remove("hidden");
    };
    if (type === "music") {
      box.addEventListener("input", e => {
        const inp = e.target.closest("input[data-gkey]");
        if (!inp) return;
        const head = inp.closest(".group-head");
        const okBtn = head ? head.querySelector(".group-rename-ok") : null;
        const orig = (inp.dataset.origName ?? "").trim();
        const cur = (inp.value || "").trim();
        inp.classList.toggle("dirty", cur !== orig);
        if (okBtn) okBtn.disabled = !cur;
      });
    } else {
      box.addEventListener("change", async e => {
        const inp = e.target.closest("input[data-gkey]");
        if (!inp) return;
        const gkey = parseInt(inp.dataset.gkey, 10);
        const newName = (inp.value || "").trim();
        if (!newName) return;
        const r = await post("/api/groups/rename", { type, key: gkey, name: newName });
        if (!r || !r.ok) return;
        const head = inp.closest(".group-head");
        const playBtn = head ? head.querySelector(".group-play-btn") : null;
        if (playBtn) playBtn.dataset.gname = newName;
        _syncGroupNameLocally(type, gkey, newName);
      });
    }
    box.addEventListener("keydown", e => {
      if (e.key === "Enter" && e.target.matches("input[data-gkey]") && type === "music") {
        e.preventDefault();
        const head = e.target.closest(".group-head");
        const okBtn = head ? head.querySelector(".group-rename-ok") : null;
        if (okBtn && !okBtn.disabled) okBtn.click();
      } else if (e.key === "Escape" && e.target.matches("input[data-gkey]") && type === "music") {
        e.preventDefault();
        _exitMusicRenameEdit(e.target.closest(".group-head"), null);
      } else if (e.key === "Enter" && e.target.closest(".group-music-editor") && type === "music") {
        e.preventDefault();
        e.target.closest(".group-music-editor")?.querySelector(".gme-save")?.click();
      } else if (e.key === "Escape" && e.target.closest(".group-music-editor") && type === "music") {
        e.preventDefault();
        e.target.closest(".group-music-editor")?.querySelector(".gme-cancel")?.click();
      } else if (e.key === "Enter" && e.target.classList.contains("gic-input")) {
        e.preventDefault();
        const bar = e.target.closest(".group-id-confirm");
        const applyBtn = bar ? bar.querySelector(".gic-apply") : null;
        if (applyBtn) applyBtn.click();
      } else if (e.key === "Escape" && e.target.classList.contains("gic-input")) {
        const bar = e.target.closest(".group-id-confirm");
        if (bar) bar.remove();
      } else if (e.key === "Escape" && e.target.classList.contains("gsb-input")) {
        _exitGroupSplitMode(e.target.closest(".group"));
      }
    });
    box.addEventListener("click", async e => {
      const renEdit = e.target.closest(".group-rename-edit");
      if (renEdit && type === "music") {
        _enterMusicRenameEdit(renEdit.closest(".group-head"));
        return;
      }
      const renOk = e.target.closest(".group-rename-ok");
      if (renOk && type === "music") {
        const head = renOk.closest(".group-head");
        const inp = head ? head.querySelector("input[data-gkey]") : null;
        if (!inp) return;
        const gkey = parseInt(inp.dataset.gkey, 10);
        const origName = (inp.dataset.origName ?? "").trim();
        const newName = (inp.value || "").trim();
        if (!newName) { alert("分组名称不能为空"); return; }
        if (newName === origName) {
          _exitMusicRenameEdit(head, origName);
          return;
        }
        renOk.disabled = true;
        renOk.textContent = "保存中…";
        try {
          const r = await post("/api/groups/rename", { type: "music", key: gkey, name: newName });
          if (!r || !r.ok) {
            alert((r && r.error) || "修改分组名称失败");
            return;
          }
          _exitMusicRenameEdit(head, newName);
          const playBtn = head.querySelector(".group-play-btn");
          if (playBtn) playBtn.dataset.gname = newName;
          if (!head.querySelector(".group-named-dot")) {
            const dot = document.createElement("span");
            dot.className = "group-named-dot";
            dot.title = "已命名 / 已识别";
            head.insertBefore(dot, head.firstChild);
          }
          const stSpan = head.querySelector(".group-id-status");
          if (stSpan) {
            stSpan.className = "group-id-status ok";
            stSpan.textContent = "✓ 已改名";
            stSpan.title = newName;
          }
          _syncGroupNameLocally("music", gkey, newName);
        } finally {
          renOk.disabled = false;
          renOk.textContent = "确定";
        }
        return;
      }
      const renCancel = e.target.closest(".group-rename-cancel");
      if (renCancel && type === "music") {
        _exitMusicRenameEdit(renCancel.closest(".group-head"), null);
        return;
      }
      const metaAddBtn = e.target.closest(".group-meta-add");
      if (metaAddBtn && type === "music") {
        const grp = metaAddBtn.closest(".group");
        const inp = grp ? grp.querySelector(".group-head input[data-gkey]") : null;
        const gkey = inp ? parseInt(inp.dataset.gkey, 10) : NaN;
        if (grp && Number.isFinite(gkey)) _openGroupMusicMetaEditor(grp, gkey);
        return;
      }
      const gmmEditBtn = e.target.closest(".gmm-edit-btn");
      if (gmmEditBtn && type === "music") {
        const grp = gmmEditBtn.closest(".group");
        const inp = grp ? grp.querySelector(".group-head input[data-gkey]") : null;
        const gkey = inp ? parseInt(inp.dataset.gkey, 10) : NaN;
        if (grp && Number.isFinite(gkey)) _openGroupMusicMetaEditor(grp, gkey);
        return;
      }
      const gmeCancel = e.target.closest(".gme-cancel");
      if (gmeCancel && type === "music") {
        const ed = gmeCancel.closest(".group-music-editor");
        const grp = ed ? ed.closest(".group") : null;
        if (ed) ed.remove();
        grp?.querySelector(".group-music-meta")?.classList.remove("hidden");
        return;
      }
      const gmeSave = e.target.closest(".gme-save");
      if (gmeSave && type === "music") {
        const ed = gmeSave.closest(".group-music-editor");
        const grp = ed ? ed.closest(".group") : null;
        const gkey = ed ? parseInt(ed.dataset.gkey, 10) : NaN;
        if (!ed || !grp || !Number.isFinite(gkey)) return;
        const base = (ed._baseMi && typeof ed._baseMi === "object") ? ed._baseMi : {};
        const head = grp.querySelector(".group-head");
        const nameEl = head ? head.querySelector(".group-name-text") : null;
        const nextMi = {
          ...base,
          title: (nameEl ? nameEl.textContent : base.title || "").trim(),
          artist: (ed.querySelector(".gme-artist")?.value || "").trim(),
          album: (ed.querySelector(".gme-album")?.value || "").trim(),
          genre: (ed.querySelector(".gme-genre")?.value || "").trim(),
          label: (ed.querySelector(".gme-label")?.value || "").trim(),
          release_date: (ed.querySelector(".gme-date")?.value || "").trim(),
        };
        const hasAnyField = !!(nextMi.artist || nextMi.album || nextMi.genre || nextMi.label || nextMi.release_date || nextMi.cover_url || nextMi.shazam_url || nextMi.route);
        gmeSave.disabled = true;
        gmeSave.textContent = "保存中…";
        try {
          const r = await post("/api/groups/music_info", { type: "music", key: gkey, music_info: hasAnyField ? nextMi : null });
          if (!r || !r.ok) { alert((r && r.error) || "保存音乐信息失败"); return; }
          const saved = r.music_info || null;
          if (_groupStore.music && _groupStore.music.groups) {
            const target = _groupStore.music.groups.find(x => x.key === gkey);
            if (target) target.music_info = saved;
          }
          _renderOrUpdateGroupMusicMeta(grp, saved);
          const stSpan = head ? head.querySelector(".group-id-status") : null;
          if (stSpan) { stSpan.className = "group-id-status ok"; stSpan.textContent = "✓ 已更新音乐信息"; }
        } finally {
          gmeSave.disabled = false;
          gmeSave.textContent = "确定";
        }
        return;
      }
      const gmeClear = e.target.closest(".gme-clear");
      if (gmeClear && type === "music") {
        const ed = gmeClear.closest(".group-music-editor");
        const grp = ed ? ed.closest(".group") : null;
        const gkey = ed ? parseInt(ed.dataset.gkey, 10) : NaN;
        if (!ed || !grp || !Number.isFinite(gkey)) return;
        gmeClear.disabled = true;
        try {
          const r = await post("/api/groups/music_info", { type: "music", key: gkey, music_info: null });
          if (!r || !r.ok) { alert((r && r.error) || "清空音乐信息失败"); return; }
          if (_groupStore.music && _groupStore.music.groups) {
            const target = _groupStore.music.groups.find(x => x.key === gkey);
            if (target) target.music_info = null;
          }
          _renderOrUpdateGroupMusicMeta(grp, null);
        } finally {
          gmeClear.disabled = false;
        }
        return;
      }
      const splitToggle = e.target.closest(".group-split-btn");
      if (splitToggle) {
        _toggleGroupSplitMode(splitToggle.closest(".group"), type);
        return;
      }
      const gsbCancel = e.target.closest(".gsb-cancel");
      if (gsbCancel) {
        _exitGroupSplitMode(gsbCancel.closest(".group"));
        return;
      }
      const gsbAll = e.target.closest(".gsb-all");
      if (gsbAll) {
        const grp = gsbAll.closest(".group");
        if (grp) {
          const members = [...grp.querySelectorAll(".member[data-vid]")];
          const allSel = members.length > 0 && members.every(m => m.classList.contains("split-sel"));
          members.forEach(m => m.classList.toggle("split-sel", !allSel));
          _updateGroupSplitBar(grp);
        }
        return;
      }
      const gsbAct = e.target.closest(".gsb-merge-new, .gsb-separate");
      if (gsbAct) {
        if (gsbAct.disabled) return;
        if (st.running) { alert("任务进行中，请先等待或取消后再拆分"); return; }
        const grp = gsbAct.closest(".group");
        const bar = gsbAct.closest(".group-split-bar");
        if (!grp || !bar) return;
        const selIds = [...grp.querySelectorAll(".member.split-sel[data-vid]")].map(m => parseInt(m.dataset.vid, 10)).filter(Number.isFinite);
        if (!selIds.length) { alert("请先点击勾选要拆出的视频"); return; }
        const separate = gsbAct.classList.contains("gsb-separate");
        const nameInp = bar.querySelector(".gsb-input");
        const customName = (!separate && nameInp) ? nameInp.value.trim() : "";
        const desc = separate
          ? `确定将已选的 ${selIds.length} 个视频各自拆分为独立的新分组吗？`
          : `确定将已选的 ${selIds.length} 个视频拆出合并为 1 个新分组${customName ? `「${customName}」` : ""}吗？`;
        if (!confirm(desc)) return;
        bar.querySelectorAll("button").forEach(b => { b.disabled = true; });
        try {
          const r = await post("/api/groups/split", {
            type,
            video_ids: selIds,
            name: customName || undefined,
            separate,
          });
          if (!r || !r.ok) {
            alert((r && r.error) || "拆分失败");
            _updateGroupSplitBar(grp);
            const cBtn = bar.querySelector(".gsb-cancel");
            const aBtn = bar.querySelector(".gsb-all");
            if (cBtn) cBtn.disabled = false;
            if (aBtn) aBtn.disabled = false;
            return;
          }
          markDataDirty("library", type);
          await loadGroups(type);
        } catch (err) {
          alert("拆分异常：" + err);
          _exitGroupSplitMode(grp);
        }
        return;
      }
      const gicCancel = e.target.closest(".gic-cancel");
      if (gicCancel && type === "music") {
        const bar = gicCancel.closest(".group-id-confirm");
        const grp = bar ? bar.closest(".group") : null;
        const stSpan = grp ? grp.querySelector(".group-id-status") : null;
        if (bar) bar.remove();
        if (stSpan) { stSpan.className = "group-id-status"; stSpan.textContent = "已忽略"; }
        return;
      }
      const gicApply = e.target.closest(".gic-apply");
      if (gicApply && type === "music") {
        const bar = gicApply.closest(".group-id-confirm");
        const grp = bar ? bar.closest(".group") : null;
        const gkey = parseInt(bar.dataset.gkey, 10);
        const sugInp = bar.querySelector(".gic-input");
        const newName = (sugInp ? sugInp.value : "").trim();
        if (!newName) { alert("组名不能为空"); return; }
        gicApply.disabled = true;
        gicApply.textContent = "写回中…";
        const musicInfoPayload = bar._musicInfo ? { ...bar._musicInfo, title: newName } : null;
        try {
          const wr = await post("/api/groups/rename", { type: "music", key: gkey, name: newName, music_info: musicInfoPayload });
          if (!wr.ok) { alert(wr.error || "写回组名失败"); gicApply.disabled = false; gicApply.textContent = "✓ 确认写回"; return; }
          const head = grp ? grp.querySelector(".group-head") : null;
          const playBtn = head ? head.querySelector(".group-play-btn") : null;
          const stSpan = head ? head.querySelector(".group-id-status") : null;
          _exitMusicRenameEdit(head, newName);
          if (playBtn) playBtn.dataset.gname = newName;
          if (head && !head.querySelector(".group-named-dot")) {
            const dot = document.createElement("span");
            dot.className = "group-named-dot";
            dot.title = "已命名 / 已识别";
            head.insertBefore(dot, head.firstChild);
          }
          if (bar) bar.remove();
          if (musicInfoPayload) _renderOrUpdateGroupMusicMeta(grp, musicInfoPayload);
          if (stSpan) { stSpan.className = "group-id-status ok"; stSpan.textContent = "✓ 已写回并绑定音乐信息"; stSpan.title = newName; }
          _syncGroupNameLocally("music", gkey, newName, musicInfoPayload);
        } catch (err) {
          alert("写回异常：" + err);
          gicApply.disabled = false;
          gicApply.textContent = "✓ 确认写回";
        }
        return;
      }
      const gicRetry = e.target.closest(".gic-retry-btn");
      if (gicRetry && type === "music") {
        if (gicRetry.disabled) return;
        const bar = gicRetry.closest(".group-id-confirm");
        const grp = gicRetry.closest(".group");
        const gkey = parseInt(bar ? bar.dataset.gkey : gicRetry.dataset.gkey, 10);
        const nextEng = gicRetry.dataset.engine;
        if (grp && Number.isFinite(gkey) && nextEng) {
          await _runSingleGroupMusicId(grp, gkey, nextEng);
        }
        return;
      }
      const mergePrevBtn = e.target.closest(".group-merge-prev-btn");
      if (mergePrevBtn && type === "music") {
        if (mergePrevBtn.disabled) return;
        const srcKey = parseInt(mergePrevBtn.dataset.src, 10);
        const dstKey = parseInt(mergePrevBtn.dataset.dst, 10);
        const srcName = mergePrevBtn.dataset.srcname || ("#" + srcKey);
        const dstName = mergePrevBtn.dataset.dstname || ("#" + dstKey);
        const srcCnt = mergePrevBtn.dataset.srccnt || "";
        if (!confirm(`确定将当前分组「#${srcKey} ${srcName}」（${srcCnt} 个视频）合并到上一组「#${dstKey} ${dstName}」吗？`)) {
          return;
        }
        mergePrevBtn.disabled = true;
        try {
          const r = await post("/api/groups/merge", { type: "music", src_key: srcKey, dst_key: dstKey });
          if (!r.ok) { alert(r.error || "合并失败"); return; }
          markDataDirty("library", "music");
          await loadGroups("music");
        } finally {
          mergePrevBtn.disabled = false;
        }
        return;
      }
      const mergeDupBtn = e.target.closest(".group-merge-dup-btn");
      if (mergeDupBtn) {
        if (mergeDupBtn.disabled) return;
        const dupName = (mergeDupBtn.dataset.dupname || "").trim();
        if (!dupName) return;
        const storeData = _groupStore[type];
        const sameList = ((storeData && storeData.groups) || []).filter(x => (x.name || "").trim() === dupName);
        if (sameList.length < 2) return;
        const detail = sameList.map(x => `  · #${x.key}（${x.members.length} 个视频）`).join("\n");
        const totalCnt = sameList.reduce((s, x) => s + x.members.length, 0);
        if (!confirm(`确定将全部 ${sameList.length} 个同名分组「${dupName}」合并为 1 组（共 ${totalCnt} 个视频）吗？\n\n${detail}`)) {
          return;
        }
        mergeDupBtn.disabled = true;
        try {
          const r = await post("/api/groups/merge_same_name", { type, name: dupName });
          if (!r || !r.ok) { alert((r && r.error) || "合并失败"); return; }
          markDataDirty("library", type);
          await loadGroups(type);
        } finally {
          mergeDupBtn.disabled = false;
        }
        return;
      }
      const idBtn = e.target.closest(".group-id-btn");
      if (idBtn && type === "music") {
        if (idBtn.disabled) return;
        const gkey = parseInt(idBtn.dataset.gkey, 10);
        const grp = idBtn.closest(".group");
        const engSel = document.getElementById("music-id-engine");
        const engVal = engSel ? engSel.value : "multi_weight";
        if (grp && Number.isFinite(gkey)) {
          await _runSingleGroupMusicId(grp, gkey, engVal);
        }
        return;
      }
      const playGrpBtn = e.target.closest(".group-play-btn");
      if (playGrpBtn) {
        const gkey = parseInt(playGrpBtn.dataset.gkey, 10);
        const head = playGrpBtn.closest(".group-head");
        const nameInp = head ? head.querySelector("input[data-gkey]") : null;
        const gname = ((nameInp ? (nameInp.dataset.origName || nameInp.value) : "") || playGrpBtn.dataset.gname) || ((type === "music" ? "音乐组 " : "动作组 ") + gkey);
        switchView("player", { groupFilter: { type, key: gkey, name: gname }, autoplay: true });
        return;
      }
      const btn = e.target.closest(".hover-btns button");
      if (btn) {
        const item = btn.closest("[data-vid]");
        if (!item) return;
        const vid = parseInt(item.dataset.vid, 10);
        const name = item.dataset.vname || "";
        if (btn.dataset.kind === "skel") { openPreview(vid, name, true); return; }
        playOne(vid, btn.dataset.kind, name);
        return;
      }
      const item = e.target.closest(".group-preview[data-vid], .member[data-vid]");
      if (item && !e.target.closest("button")) {
        const grp = item.closest(".group");
        if (grp && grp.classList.contains("split-mode") && item.classList.contains("member")) {
          item.classList.toggle("split-sel");
          _updateGroupSplitBar(grp);
          return;
        }
        showDetail(parseInt(item.dataset.vid, 10));
      }
    });
  }

  const sInp = document.getElementById(type + "-search");
  const sClr = document.getElementById(type + "-search-clear");
  if (sInp) {
    sInp.addEventListener("input", () => {
      if (sClr) sClr.classList.toggle("hidden", !sInp.value.trim());
      clearTimeout(_groupSearchTimer[type]);
      _groupSearchTimer[type] = setTimeout(() => renderGroups(type, false), 110);
    });
    sInp.addEventListener("keydown", e => {
      if (e.key === "Escape" && sInp.value) {
        sInp.value = "";
        if (sClr) sClr.classList.add("hidden");
        renderGroups(type, false);
      }
    });
  }
  if (sClr && sInp) {
    sClr.addEventListener("click", () => {
      sInp.value = "";
      sClr.classList.add("hidden");
      sInp.focus();
      renderGroups(type, false);
    });
  }
});

function _matchGroupQuery(g, terms) {
  if (!terms.length) return { matched: true, nameHit: false, hitIds: null };
  const mi = g.music_info || {};
  const gSearch = [g.name, mi.artist, mi.album, mi.genre, mi.label].filter(Boolean).join(" ").toLowerCase();
  const nameHit = terms.every(t => gSearch.includes(t));
  const hitIds = new Set();
  for (const m of (g.members || [])) {
    const mName = (m.name || "").toLowerCase();
    if (terms.every(t => mName.includes(t))) {
      hitIds.add(m.id);
    }
  }
  // 也支持跨字段组合搜索（例如关键词1命中组名/歌手、关键词2命中组内文件名）
  let crossHit = false;
  if (!nameHit && hitIds.size === 0 && terms.length > 1) {
    const allMemberNames = (g.members || []).map(m => (m.name || "").toLowerCase());
    crossHit = terms.every(t => gSearch.includes(t) || allMemberNames.some(mn => mn.includes(t)));
    if (crossHit) {
      for (const m of (g.members || [])) {
        const mn = (m.name || "").toLowerCase();
        if (terms.some(t => mn.includes(t))) hitIds.add(m.id);
      }
    }
  }
  return { matched: nameHit || hitIds.size > 0 || crossHit, nameHit, hitIds };
}

const _MUSIC_ID_ENGINES = [
  { key: "multi_weight", label: "多权重融合" },
  { key: "shazam", label: "Shazam" },
  { key: "acrcloud", label: "ACRCloud" },
];
function _otherEngineButtonsHtml(curEng, gkey, clsName) {
  return _MUSIC_ID_ENGINES
    .filter(e => e.key !== curEng)
    .map(e => `<button type="button" class="ghost small ${clsName}" data-gkey="${gkey}" data-engine="${e.key}" title="改用 ${e.label} 重新识别本组">换 ${e.label}</button>`)
    .join("");
}
const _musicIdLogs = [];
function _appendMusicIdLog(gkey, engLabel, lines) {
  if (!Array.isArray(lines) || !lines.length) return;
  const header = `━━━ 分组 #${gkey}（${engLabel}）━━━`;
  _musicIdLogs.unshift(header + "\n" + lines.join("\n"));
  if (_musicIdLogs.length > 30) _musicIdLogs.length = 30;
  const body = document.getElementById("music-id-log-body");
  if (body) body.textContent = _musicIdLogs.join("\n\n");
  const btn = document.getElementById("btn-music-id-log");
  if (btn) btn.textContent = `🪵 识曲日志 (${_musicIdLogs.length})`;
}

async function _runSingleGroupMusicId(grp, gkey, engVal) {
  const head = grp.querySelector(".group-head");
  const idBtn = head ? head.querySelector(".group-id-btn") : null;
  const stSpan = head ? head.querySelector(".group-id-status") : null;
  const proxyInp = document.getElementById("music-id-proxy");
  const proxyVal = proxyInp ? proxyInp.value.trim() : "";
  const engInfo = _MUSIC_ID_ENGINES.find(x => x.key === engVal) || _MUSIC_ID_ENGINES[0];
  const origTxt = idBtn ? idBtn.textContent : "🎵 识别歌名";
  if (idBtn) { idBtn.disabled = true; idBtn.textContent = "识别中…"; }
  grp.querySelectorAll(".gic-retry-btn").forEach(b => { b.disabled = true; });
  if (stSpan) { stSpan.className = "group-id-status"; stSpan.textContent = `正在用 ${engInfo.label} 识别…`; }
  try {
    const r = await post("/api/music/recognize_group", {
      group_key: gkey,
      auto_rename: false,
      force_rename: false,
      proxy: proxyVal,
      engine: engVal,
    });
    const traceLines = Array.isArray(r.trace) ? r.trace : [];
    if (traceLines.length) _appendMusicIdLog(gkey, engInfo.label, traceLines);
    const logBtnHtml = traceLines.length ? `<button type="button" class="ghost small gic-log-btn" title="展开/收起本次识曲详细步骤日志">🪵 日志</button>` : "";
    const logPreHtml = traceLines.length ? `<pre class="gic-log hidden">${esc(traceLines.join("\n"))}</pre>` : "";
    const oldBar = grp.querySelector(".group-id-confirm");
    if (oldBar) oldBar.remove();
    const otherBtns = _otherEngineButtonsHtml(engVal, gkey, "gic-retry-btn");
    const bar = document.createElement("div");
    bar.dataset.gkey = String(gkey);
    if (!r.ok) {
      const errTxt = r.error || "识别失败";
      if (stSpan) { stSpan.className = "group-id-status bad"; stSpan.textContent = `${engInfo.label} 失败`; stSpan.title = errTxt; }
      bar.className = "group-id-confirm err";
      bar.innerHTML = `<span class="gic-label">✗ ${esc(engInfo.label)} 失败</span>`
        + `<span class="gic-meta" style="max-width:360px;color:var(--text)" title="${esc(errTxt)}">${esc(errTxt)}</span>`
        + `<span class="gic-switch-wrap">${otherBtns}</span>`
        + logBtnHtml
        + `<button type="button" class="ghost small gic-cancel">关闭</button>`
        + logPreHtml;
      head.insertAdjacentElement("afterend", bar);
    } else if (r.matched) {
      const pureTitle = r.title || r.display_name || "";
      if (stSpan) { stSpan.className = "group-id-status ok"; stSpan.textContent = `${engInfo.label} 已识别 · 请确认`; stSpan.title = pureTitle; }
      const metaParts = [];
      if (r.artist) metaParts.push("歌手: " + r.artist);
      if (r.route) metaParts.push(r.route);
      if (r.genre) metaParts.push(r.genre);
      if (r.rep_video_name) metaParts.push("抽样: " + r.rep_video_name);
      const detailTip = Array.isArray(r.votes_detail) && r.votes_detail.length
        ? metaParts.join(" · ") + "\n分段详情：\n" + r.votes_detail.map(v => `  [${v.sample_sec}s] ${v.provider}: ${v.matched ? (v.title + (v.artist ? " / " + v.artist : "") + (v.score != null ? ` (${v.score}分)` : "")) : (v.error || "未命中")}`).join("\n")
        : metaParts.join(" · ");
      bar._musicInfo = {
        title: pureTitle,
        artist: r.artist || "",
        album: r.album || "",
        genre: r.genre || "",
        label: r.label || "",
        release_date: r.release_date || "",
        cover_url: r.cover_url || "",
        shazam_url: r.shazam_url || "",
        provider: r.provider || engVal,
        route: r.route || "",
        score: r.score ?? null,
      };
      const alts = Array.isArray(r.alt_candidates) ? r.alt_candidates.filter(a => a && a.title) : [];
      const altsHtml = alts.length
        ? `<div class="gic-alts"><span>其他高分候选（点击填入）：</span>${alts.map((a, idx) => {
            const tag = a.weight != null ? `权重${Number(a.weight).toFixed(1)} · ${a.hits}/${a.total}段` : (a.score != null ? `${a.score}分` : "");
            const tip = [a.artist ? ("歌手: " + a.artist) : "", tag].filter(Boolean).join(" · ");
            return `<button type="button" class="gic-alt-chip" data-idx="${idx}" data-title="${esc(a.title)}" title="${esc(tip)}">${esc(a.title)}${tag ? ` <span class="muted">(${esc(tag)})</span>` : ""}</button>`;
          }).join("")}</div>`
        : "";
      bar.className = "group-id-confirm";
      bar.innerHTML = `<span class="gic-label">🎵 歌名</span>`
        + `<input type="text" class="gic-input" value="${esc(pureTitle)}" placeholder="纯歌名，可微调后确认写回分组名">`
        + (metaParts.length ? `<span class="gic-meta" title="${esc(detailTip)}">${esc(metaParts.join(" · "))}</span>` : "")
        + `<button type="button" class="small gic-apply">✓ 确认写回</button>`
        + `<span class="gic-switch-wrap">${otherBtns}</span>`
        + logBtnHtml
        + `<button type="button" class="ghost small gic-cancel">忽略</button>`
        + altsHtml
        + logPreHtml;
      head.insertAdjacentElement("afterend", bar);
      const sugInp = bar.querySelector(".gic-input");
      if (sugInp) { sugInp.focus(); sugInp.select(); }
      bar.querySelectorAll(".gic-alt-chip").forEach(chip => {
        chip.addEventListener("click", () => {
          const alt = alts[parseInt(chip.dataset.idx, 10)];
          if (alt && bar._musicInfo) {
            bar._musicInfo = {
              ...bar._musicInfo,
              title: alt.title || "",
              artist: alt.artist || "",
              album: alt.album || "",
              genre: alt.genre || "",
              label: alt.label || "",
              release_date: alt.release_date || "",
              cover_url: alt.cover_url || "",
              shazam_url: alt.shazam_url || "",
              score: alt.score ?? null,
            };
          }
          if (sugInp) {
            sugInp.value = chip.dataset.title || "";
            sugInp.focus();
            sugInp.select();
          }
        });
      });
    } else {
      if (stSpan) { stSpan.className = "group-id-status warn"; stSpan.textContent = `${engInfo.label} 未命中`; stSpan.title = r.rep_video_name ? "已抽样：" + r.rep_video_name : ""; }
      bar.className = "group-id-confirm miss";
      bar.innerHTML = `<span class="gic-label">○ ${esc(engInfo.label)} 未识别到曲目</span>`
        + (r.rep_video_name ? `<span class="gic-meta" title="${esc(r.rep_video_name)}">已抽样：${esc(r.rep_video_name)}</span>` : "")
        + `<span class="gic-switch-wrap">${otherBtns}</span>`
        + logBtnHtml
        + `<button type="button" class="ghost small gic-cancel">关闭</button>`
        + logPreHtml;
      head.insertAdjacentElement("afterend", bar);
    }
    const logBtn = bar.querySelector(".gic-log-btn");
    const logPre = bar.querySelector(".gic-log");
    if (logBtn && logPre) {
      logBtn.addEventListener("click", () => {
        logPre.classList.toggle("hidden");
        logBtn.textContent = logPre.classList.contains("hidden") ? "🪵 日志" : "收起日志";
      });
    }
  } catch (err) {
    if (stSpan) { stSpan.className = "group-id-status bad"; stSpan.textContent = "请求异常"; stSpan.title = String(err); }
  } finally {
    if (idBtn) { idBtn.disabled = false; idBtn.textContent = origTxt; }
  }
}

function _updateMusicIdHint() {
  const hint = document.getElementById("music-id-hint");
  const d = _groupStore.music;
  if (!hint) return;
  if (!d || !d.configured || !(d.groups || []).length) {
    hint.textContent = "每组仅抽 1 个代表视频 12 秒联网识别，用完即删";
    return;
  }
  const all = d.groups;
  const unrenamed = all.filter(g => !g.renamed).length;
  hint.textContent = `未命名 ${unrenamed} / ${all.length} 组 · 每组仅抽 1 个代表视频 12 秒联网识曲，不扫描全库`;
}

let _musicIdReview = { taskId: null, items: [], summary: null, open: false };

function _renderMusicIdReview() {
  const box = document.getElementById("music-id-review");
  const btn = document.getElementById("btn-music-id-review");
  if (!box || !btn) return;
  const pending = (_musicIdReview.items || []).filter(it => !it.applied && !it.skipped);
  if (!pending.length) {
    btn.classList.add("hidden");
    box.classList.add("hidden");
    box.innerHTML = "";
    _musicIdReview.open = false;
    return;
  }
  btn.classList.remove("hidden");
  btn.textContent = `📋 待确认 (${pending.length})`;
  if (!_musicIdReview.open) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  const sm = _musicIdReview.summary || {};
  const extraTxt = sm.total ? `（共检测 ${sm.total} 组 · 命中 ${sm.done || pending.length} · 未命中 ${sm.skipped || 0}）` : "";
  box.innerHTML = `
    <div class="mir-head">
      <span class="mir-title">🎵 批量识曲待确认写回（${pending.length} 条）<span class="muted" style="font-weight:400;margin-left:6px">${esc(extraTxt)}</span></span>
      <span style="flex:1"></span>
      <label class="muted" style="font-size:12px;cursor:pointer"><input type="checkbox" id="mir-check-all" checked> 全选</label>
      <button type="button" class="small mir-apply-btn" id="btn-mir-apply">✓ 确认写回已勾选</button>
      <button type="button" class="ghost small" id="btn-mir-close">收起</button>
    </div>
    <div class="mir-list">
      ${pending.map(it => {
        const pureTitle = it.title || it.display_name || "";
        const meta = [it.artist ? ("歌手: " + it.artist) : "", it.route, it.genre, it.rep_video_name].filter(Boolean).join(" · ");
        const traceArr = Array.isArray(it.trace) ? it.trace : [];
        const alts = Array.isArray(it.alt_candidates) ? it.alt_candidates.filter(a => a && a.title) : [];
        const altsHtml = alts.length
          ? `<div class="mir-alts"><span>备选：</span>${alts.map((a, idx) => {
              const tag = a.weight != null ? `权重${Number(a.weight).toFixed(1)} · ${a.hits}/${a.total}段` : (a.score != null ? `${a.score}分` : "");
              return `<button type="button" class="mir-alt-chip" data-idx="${idx}" data-title="${esc(a.title)}" title="${esc(a.artist || "")}">${esc(a.title)}${tag ? ` (${esc(tag)})` : ""}</button>`;
            }).join("")}</div>`
          : "";
        const vtip = Array.isArray(it.votes_detail) && it.votes_detail.length
          ? meta + "\n分段详情：\n" + it.votes_detail.map(v => `  [${v.sample_sec}s] ${v.provider}: ${v.matched ? (v.title + (v.artist ? " / " + v.artist : "") + (v.score != null ? ` (${v.score}分)` : "")) : (v.error || "未命中")}`).join("\n")
          : meta;
        return `<div class="mir-row" data-gkey="${it.group_key}" style="flex-wrap:wrap">
          <input type="checkbox" class="mir-ck" checked>
          <span class="mir-orig" title="当前组名：${esc(it.current_name)}">${esc(it.current_name)}</span>
          <span class="mir-arrow">→</span>
          <input type="text" class="mir-name" value="${esc(pureTitle)}" title="纯歌名，可编辑后再确认写回">
          ${meta ? `<span class="mir-meta" title="${esc(vtip)}">${esc(meta)}</span>` : ""}
          <button type="button" class="small mir-apply-btn mir-one-apply">写回</button>
          ${_otherEngineButtonsHtml(it.provider || "multi_weight", it.group_key, "mir-retry-btn")}
          ${traceArr.length ? `<button type="button" class="ghost small mir-log-btn" title="展开/收起本组详细识曲日志">🪵 日志</button>` : ""}
          <button type="button" class="ghost small mir-one-skip" title="忽略此条">✕</button>
          ${altsHtml}
          ${traceArr.length ? `<pre class="mir-log hidden">${esc(traceArr.join("\n"))}</pre>` : ""}
        </div>`;
      }).join("")}
    </div>`;

  const ckAll = box.querySelector("#mir-check-all");
  if (ckAll) {
    ckAll.addEventListener("change", () => {
      box.querySelectorAll(".mir-ck").forEach(c => { c.checked = ckAll.checked; });
    });
  }
  const closeBtn = box.querySelector("#btn-mir-close");
  if (closeBtn) {
    closeBtn.addEventListener("click", () => {
      _musicIdReview.open = false;
      try { if (_musicIdReview.taskId) localStorage.setItem("dc_mir_closed_tid", String(_musicIdReview.taskId)); } catch (_) {}
      _renderMusicIdReview();
    });
  }
  const _buildMirMusicInfo = (it, nameOverride) => {
    if (!it) return null;
    const base = (it.music_info && typeof it.music_info === "object") ? it.music_info : {
      title: it.title || it.display_name || "",
      artist: it.artist || "",
      album: it.album || "",
      genre: it.genre || "",
      label: it.label || "",
      release_date: it.release_date || "",
      cover_url: it.cover_url || "",
      shazam_url: it.shazam_url || "",
      provider: it.provider || "",
      route: it.route || "",
      score: it.score ?? null,
    };
    return { ...base, title: nameOverride || base.title || "" };
  };
  const applyBatchBtn = box.querySelector("#btn-mir-apply");
  if (applyBatchBtn) {
    applyBatchBtn.addEventListener("click", async () => {
      const payload = [];
      box.querySelectorAll(".mir-row").forEach(row => {
        const ck = row.querySelector(".mir-ck");
        const inp = row.querySelector(".mir-name");
        if (ck && ck.checked && inp && inp.value.trim()) {
          const gk = parseInt(row.dataset.gkey, 10);
          const nm = inp.value.trim();
          const it = _musicIdReview.items.find(x => x.group_key === gk);
          payload.push({ group_key: gk, name: nm, music_info: _buildMirMusicInfo(it, nm) });
        }
      });
      if (!payload.length) { alert("请至少勾选一条待写回结果"); return; }
      applyBatchBtn.disabled = true;
      applyBatchBtn.textContent = "写回中…";
      try {
        const r = await post("/api/music/apply_renames", { items: payload });
        if (!r.ok) { alert(r.error || "批量写回失败"); return; }
        const doneMap = new Map(payload.map(x => [x.group_key, x]));
        _musicIdReview.items.forEach(it => {
          const d = doneMap.get(it.group_key);
          if (d) { it.applied = true; it.display_name = d.name; }
        });
        payload.forEach(x => _syncGroupNameLocally("music", x.group_key, x.name, x.music_info));
        markDataDirty("library", "music");
        await loadGroups("music");
        _renderMusicIdReview();
        const hint = document.getElementById("music-id-hint");
        if (hint) hint.textContent = `✓ 已确认写回 ${r.applied} 个音频分组名称及音乐信息`;
      } finally {
        applyBatchBtn.disabled = false;
      }
    });
  }
  box.querySelectorAll(".mir-one-apply").forEach(b => {
    b.addEventListener("click", async () => {
      const row = b.closest(".mir-row");
      const gkey = parseInt(row.dataset.gkey, 10);
      const inp = row.querySelector(".mir-name");
      const name = (inp ? inp.value : "").trim();
      if (!name) { alert("组名不能为空"); return; }
      b.disabled = true;
      const target = _musicIdReview.items.find(it => it.group_key === gkey);
      const mi = _buildMirMusicInfo(target, name);
      const r = await post("/api/music/apply_renames", { items: [{ group_key: gkey, name, music_info: mi }] });
      if (!r.ok) { alert(r.error || "写回失败"); b.disabled = false; return; }
      if (target) target.applied = true;
      _syncGroupNameLocally("music", gkey, name, mi);
      markDataDirty("library", "music");
      await loadGroups("music");
      _renderMusicIdReview();
    });
  });
  box.querySelectorAll(".mir-retry-btn").forEach(b => {
    b.addEventListener("click", async () => {
      const row = b.closest(".mir-row");
      const gkey = parseInt(b.dataset.gkey, 10);
      const nextEng = b.dataset.engine;
      const proxyInp = document.getElementById("music-id-proxy");
      const proxyVal = proxyInp ? proxyInp.value.trim() : "";
      const origTxt = b.textContent;
      b.disabled = true;
      b.textContent = "识别中…";
      try {
        const r = await post("/api/music/recognize_group", {
          group_key: gkey,
          auto_rename: false,
          force_rename: false,
          proxy: proxyVal,
          engine: nextEng,
        });
        const target = _musicIdReview.items.find(it => it.group_key === gkey);
        if (!r.ok) {
          alert(r.error || "切换引擎识别失败");
        } else if (r.matched && target) {
          target.title = r.title || r.display_name || target.title || target.display_name;
          target.display_name = target.title;
          target.artist = r.artist || "";
          target.album = r.album || "";
          target.genre = r.genre || "";
          target.label = r.label || "";
          target.release_date = r.release_date || "";
          target.cover_url = r.cover_url || "";
          target.shazam_url = r.shazam_url || "";
          target.score = r.score ?? null;
          target.provider = r.provider || nextEng;
          target.route = r.route || nextEng;
          target.music_info = {
            title: target.title,
            artist: target.artist,
            album: target.album,
            genre: target.genre,
            label: target.label,
            release_date: target.release_date,
            cover_url: target.cover_url,
            shazam_url: target.shazam_url,
            provider: target.provider,
            route: target.route,
            score: target.score,
          };
          target.votes_detail = r.votes_detail || [];
          target.alt_candidates = r.alt_candidates || [];
          target.trace = r.trace || [];
          if (Array.isArray(r.trace) && r.trace.length) _appendMusicIdLog(gkey, origTxt.replace(/^换\s*/, ""), r.trace);
          _renderMusicIdReview();
          return;
        } else {
          alert(`使用 ${origTxt.replace(/^换\s*/, "")} 未识别到曲目`);
        }
      } finally {
        b.disabled = false;
        b.textContent = origTxt;
      }
    });
  });
  box.querySelectorAll(".mir-alt-chip").forEach(chip => {
    chip.addEventListener("click", () => {
      const row = chip.closest(".mir-row");
      const gkey = row ? parseInt(row.dataset.gkey, 10) : NaN;
      const target = _musicIdReview.items.find(it => it.group_key === gkey);
      const alt = target && Array.isArray(target.alt_candidates) ? target.alt_candidates[parseInt(chip.dataset.idx, 10)] : null;
      if (target && alt) {
        target.music_info = {
          ...(target.music_info || {}),
          title: alt.title || "",
          artist: alt.artist || "",
          album: alt.album || "",
          genre: alt.genre || "",
          label: alt.label || "",
          release_date: alt.release_date || "",
          cover_url: "",
          shazam_url: "",
          score: alt.score ?? null,
        };
      }
      const inp = row ? row.querySelector(".mir-name") : null;
      if (inp) {
        inp.value = chip.dataset.title || "";
        inp.focus();
      }
    });
  });
  box.querySelectorAll(".mir-log-btn").forEach(b => {
    b.addEventListener("click", () => {
      const row = b.closest(".mir-row");
      const pre = row ? row.querySelector(".mir-log") : null;
      if (!pre) return;
      pre.classList.toggle("hidden");
      b.textContent = pre.classList.contains("hidden") ? "🪵 日志" : "收起日志";
    });
  });
  box.querySelectorAll(".mir-one-skip").forEach(b => {
    b.addEventListener("click", () => {
      const row = b.closest(".mir-row");
      const gkey = parseInt(row.dataset.gkey, 10);
      const target = _musicIdReview.items.find(it => it.group_key === gkey);
      if (target) target.skipped = true;
      _renderMusicIdReview();
    });
  });
}

async function loadMusicIdCandidates(autoOpenIfNew = false) {
  try {
    const r = await api("/api/music/last_id_candidates");
    if (!r || !r.ok) return;
    const prevTid = _musicIdReview.taskId;
    _musicIdReview.taskId = r.task_id || null;
    _musicIdReview.items = (r.candidates || []).map(c => ({ ...c, skipped: false }));
    _musicIdReview.summary = r.summary || null;
    const pending = _musicIdReview.items.filter(it => !it.applied);
    if (pending.length) {
      let closedTid = "";
      try { closedTid = localStorage.getItem("dc_mir_closed_tid") || ""; } catch (_) {}
      if (autoOpenIfNew || (String(_musicIdReview.taskId) !== closedTid && _musicIdReview.taskId !== prevTid)) {
        _musicIdReview.open = true;
      }
    } else {
      _musicIdReview.open = false;
    }
    _renderMusicIdReview();
  } catch (_) {}
}

(function initMusicIdToolbar() {
  const proxyInp = document.getElementById("music-id-proxy");
  if (proxyInp) {
    try { proxyInp.value = localStorage.getItem("dc_music_id_proxy") || ""; } catch (_) {}
    proxyInp.addEventListener("change", () => {
      try { localStorage.setItem("dc_music_id_proxy", proxyInp.value.trim()); } catch (_) {}
    });
  }
  const revBtn = document.getElementById("btn-music-id-review");
  if (revBtn) {
    revBtn.addEventListener("click", () => {
      _musicIdReview.open = !_musicIdReview.open;
      _renderMusicIdReview();
    });
  }
  const logBtn = document.getElementById("btn-music-id-log");
  const logPanel = document.getElementById("music-id-log-panel");
  if (logBtn && logPanel) {
    logBtn.addEventListener("click", () => logPanel.classList.toggle("hidden"));
  }
  document.getElementById("btn-music-id-log-close")?.addEventListener("click", () => {
    document.getElementById("music-id-log-panel")?.classList.add("hidden");
  });
  document.getElementById("btn-music-id-log-clear")?.addEventListener("click", () => {
    _musicIdLogs.length = 0;
    const body = document.getElementById("music-id-log-body");
    if (body) body.textContent = "已清空识曲日志。";
    if (logBtn) logBtn.textContent = "🪵 识曲日志";
  });
  const onlyMultiCk = document.getElementById("music-only-multi");
  if (onlyMultiCk) {
    onlyMultiCk.addEventListener("change", () => renderGroups("music", false));
  }
  const csBtn = document.getElementById("btn-music-constellation");
  if (csBtn) {
    const refreshCsBtn = async () => {
      try {
        const s = await api("/api/constellation/status");
        if (s && s.ok && s.configured) {
          const mTxt = s.multi_bgm > 0 ? ` · ${s.multi_bgm}多曲` : "";
          const missTxt = s.missing > 0 ? ` (待提${s.missing})` : "";
          csBtn.textContent = `🔎 多曲检测${mTxt}${missTxt}`;
          csBtn.title = `星座指纹已索引 ${s.indexed}/${s.eligible} 个音频，已发现多曲合集 ${s.multi_bgm} 个。点击后台补提缺失指纹并全库刷新多曲标注（不改动现有分组，平时常驻内存 +0MB）`;
        }
      } catch (_) {}
    };
    window._refreshConstellationBtn = refreshCsBtn;
    refreshCsBtn();
    csBtn.addEventListener("click", async () => {
      csBtn.disabled = true;
      try {
        const s = await api("/api/constellation/status");
        const msg = (s && s.ok && s.missing > 0)
          ? `将为缺失星座指纹的 ${s.missing} 个视频后台提取紧凑指纹，并对全库执行多曲 BGM 合集检测与时间定位。\n\n• 绝不改动你现有的音乐分组与手动拆分\n• 运行峰值约 33~80 MB，完成后立刻释放（常驻 +0 MB）\n\n确认开始吗？`
          : `全库星座指纹已齐备（${s ? s.indexed : 0} 个），将立刻重新扫描全库多曲 BGM 分段标注（仅需数秒，不改动现有分组）。确认开始吗？`;
        if (!confirm(msg)) return;
        const r = await post("/api/constellation/scan", { detect_multi: true });
        if (!r || !r.ok) { alert((r && r.error) || "提交多曲检测任务失败"); return; }
        beginPolling();
        if (typeof refreshTasks === "function") refreshTasks();
      } finally {
        csBtn.disabled = false;
      }
    });
  }
  const engSel = document.getElementById("music-id-engine");
  if (engSel) {
    engSel.addEventListener("change", () => {
      post("/api/music/acr_config", { engine: engSel.value }).catch(() => {});
    });
  }
  const openAcrBtn = document.getElementById("btn-open-acr-settings");
  if (openAcrBtn) {
    openAcrBtn.addEventListener("click", async () => {
      await switchView("settings");
      switchSettingsTab("music-id");
      document.getElementById("acr-host")?.focus();
    });
  }
  const batchBtn = document.getElementById("btn-music-id-batch");
  if (batchBtn) {
    batchBtn.addEventListener("click", async () => {
      const limitSel = document.getElementById("music-id-limit");
      const limit = limitSel ? parseInt(limitSel.value, 10) : 20;
      const proxyVal = proxyInp ? proxyInp.value.trim() : "";
      const engVal = engSel ? engSel.value : "multi_weight";
      const d = _groupStore.music;
      const unrenamed = d && d.groups ? d.groups.filter(g => !g.renamed).length : 0;
      if (d && d.groups && unrenamed === 0) {
        alert("当前所有音频分组都已经命名，如需重新识别请直接点具体分组右侧的「🎵 识别歌名」。");
        return;
      }
      const planCnt = limit > 0 ? Math.min(unrenamed || limit, limit) : unrenamed;
      const estSec = Math.max(3, Math.round(planCnt * (engVal === "acrcloud" ? 1.5 : 4)));
      if (!confirm(`将使用【${engSel ? engSel.options[engSel.selectedIndex].text.replace(/^引擎：/, "") : engVal}】对 ${planCnt || (limit || "全部")} 个未命名音频分组联网识曲（每组仅抽 1 个代表视频 12 秒，预计约 ${estSec} 秒，识别完成后将列出结果供你确认后再写回分组名）。继续吗？`)) {
        return;
      }
      batchBtn.disabled = true;
      try {
        const r = await post("/api/music/recognize_batch", {
          only_unrenamed: true,
          auto_rename: false,
          limit: isNaN(limit) ? 20 : limit,
          force_rename: false,
          proxy: proxyVal,
          engine: engVal,
        });
        if (!r.ok) {
          alert(r.error || "提交识曲任务失败");
          return;
        }
        const hint = document.getElementById("music-id-hint");
        if (hint) hint.textContent = `已提交后台任务 #${r.task_id}（共 ${r.total} 组），识别完成后将弹出待确认列表…`;
        beginPolling();
      } finally {
        batchBtn.disabled = false;
      }
    });
  }
})();

const _musicSimOrder = { order: null, rankMap: new Map(), simPrev: {}, loading: false };
async function _ensureMusicSimOrder(force = false) {
  if (_musicSimOrder.loading) return;
  if (!force && _musicSimOrder.order) return;
  _musicSimOrder.loading = true;
  const statEl = document.getElementById("music-search-stat");
  if (statEl) statEl.textContent = "正在计算音乐相似度排序…";
  try {
    const r = await api("/api/groups/music_similar_order");
    if (r && r.ok && Array.isArray(r.order)) {
      _musicSimOrder.order = r.order;
      _musicSimOrder.rankMap = new Map(r.order.map((k, idx) => [Number(k), idx]));
      _musicSimOrder.simPrev = r.sim_prev || {};
    }
  } finally {
    _musicSimOrder.loading = false;
  }
}

(function initMusicSortControl() {
  const sel = document.getElementById("music-sort");
  if (!sel) return;
  try {
    const saved = localStorage.getItem("dc_music_sort");
    if (saved && [...sel.options].some(o => o.value === saved)) sel.value = saved;
  } catch (_) {}
  sel.addEventListener("change", async () => {
    try { localStorage.setItem("dc_music_sort", sel.value); } catch (_) {}
    if (sel.value === "similar") await _ensureMusicSimOrder(false);
    renderGroups("music", false);
  });
  const reBtn = document.getElementById("btn-music-recluster");
  if (reBtn) {
    reBtn.addEventListener("click", async () => {
      if (!confirm("将按新版音频评分算法（±15秒双向偏移 + 指纹/和声双验证）全量重新聚类音频分组。\n\n· 复用现有音频特征，不重抽音频\n· 自动保留所有已识别/已修改的歌名\n· 注意：全量重算会重置之前的手动拆分/合并（平时导入新视频已改为增量归组，不会影响手动拆分）\n\n确认全量重算吗？")) {
        return;
      }
      reBtn.disabled = true;
      try {
        const r = await post("/api/music/recluster", {});
        if (!r.ok) { alert(r.error || "提交重算任务失败"); return; }
        const hint = document.getElementById("music-id-hint");
        if (hint) hint.textContent = `已提交后台任务 #${r.task_id}（按新版算法重算音频分组），完成后自动刷新…`;
        beginPolling();
      } finally {
        reBtn.disabled = false;
      }
    });
  }
  const mdBtn = document.getElementById("btn-music-merge-dups");
  if (mdBtn) {
    mdBtn.addEventListener("click", async () => {
      const storeData = _groupStore.music;
      const allG = (storeData && storeData.groups) || [];
      const byNm = new Map();
      allG.forEach(g => {
        if (!g.renamed) return;
        const nm = (g.name || "").trim();
        if (!nm) return;
        if (!byNm.has(nm)) byNm.set(nm, []);
        byNm.get(nm).push(g);
      });
      const dups = [...byNm.entries()].filter(([, arr]) => arr.length >= 2);
      if (!dups.length) { alert("当前没有已命名的同名音频分组"); return; }
      const preview = dups.map(([nm, arr]) => `  · ${nm}：${arr.map(x => `#${x.key}(${x.members.length}个)`).join(" + ")}`).join("\n");
      if (!confirm(`确定将以下 ${dups.length} 组已命名的同名音频分组分别合并吗？\n\n${preview}`)) return;
      mdBtn.disabled = true;
      try {
        const r = await post("/api/groups/merge_same_name", { type: "music" });
        if (!r || !r.ok) { alert((r && r.error) || "合并同名组失败"); return; }
        markDataDirty("library", "music");
        await loadGroups("music");
      } finally {
        mdBtn.disabled = false;
      }
    });
  }
})();

function renderGroups(type, restoreScroll) {
  const d = _groupStore[type];
  const el = document.getElementById(type + "-groups");
  const statEl = document.getElementById(type + "-search-stat");
  const sInp = document.getElementById(type + "-search");
  if (!el || !d) return;
  _cleanupThumbsIn(el);
  el.innerHTML = "";
  if (!d.configured) {
    if (statEl) statEl.textContent = "";
    el.innerHTML = '<div class="empty">请先设置缓存目录。</div>';
    if (restoreScroll) _restoreViewScroll(type);
    return;
  }
  const allGroups = d.groups || [];
  if (!allGroups.length) {
    if (statEl) statEl.textContent = "";
    el.innerHTML = '<div class="empty">还没有分组结果，去「原文件」导入并识别。</div>';
    if (restoreScroll) _restoreViewScroll(type);
    return;
  }
  const rawQ = (sInp ? sInp.value : "").trim().toLowerCase();
  const terms = rawQ ? rawQ.split(/\s+/).filter(Boolean) : [];
  const onlyMulti = type === "music" && !!document.getElementById("music-only-multi")?.checked;
  const matchedList = [];
  for (const g of allGroups) {
    if (onlyMulti && !g.has_multi_bgm) continue;
    const res = _matchGroupQuery(g, terms);
    if (res.matched) matchedList.push({ g, ...res });
  }
  const sortMode = type === "music" ? (document.getElementById("music-sort")?.value || "id") : "id";
  if (type === "music") {
    if (sortMode === "similar" && _musicSimOrder.order) {
      matchedList.sort((a, b) => {
        const ra = _musicSimOrder.rankMap.has(a.g.key) ? _musicSimOrder.rankMap.get(a.g.key) : 1e9;
        const rb = _musicSimOrder.rankMap.has(b.g.key) ? _musicSimOrder.rankMap.get(b.g.key) : 1e9;
        return ra - rb;
      });
    } else if (sortMode === "count") {
      matchedList.sort((a, b) => (b.g.members.length - a.g.members.length) || (a.g.key - b.g.key));
    } else if (sortMode === "name") {
      matchedList.sort((a, b) => (a.g.name || "").localeCompare(b.g.name || "", "zh-CN") || (a.g.key - b.g.key));
    } else if (sortMode === "unrenamed") {
      matchedList.sort((a, b) => (Number(!!a.g.renamed) - Number(!!b.g.renamed)) || (a.g.key - b.g.key));
    } else if (sortMode === "multi") {
      matchedList.sort((a, b) => (Number(!!b.g.has_multi_bgm) - Number(!!a.g.has_multi_bgm)) || (a.g.key - b.g.key));
    }
  }
  if (statEl) {
    statEl.textContent = terms.length
      ? `匹配 ${matchedList.length} / ${allGroups.length} 组`
      : `共 ${allGroups.length} 组`;
  }
  if (!matchedList.length) {
    el.innerHTML = `<div class="empty">没有找到匹配「${esc(sInp ? sInp.value.trim() : "")}」的分组。</div>`;
    if (restoreScroll) _restoreViewScroll(type);
    return;
  }
  const frag = document.createDocumentFragment();
  const nameFreq = new Map();
  const renamedDupSet = new Set();
  const renamedFreq = new Map();
  allGroups.forEach(g => {
    const nm = (g.name || "").trim();
    if (!nm) return;
    nameFreq.set(nm, (nameFreq.get(nm) || 0) + 1);
    if (g.renamed) {
      const c = (renamedFreq.get(nm) || 0) + 1;
      renamedFreq.set(nm, c);
      if (c >= 2) renamedDupSet.add(nm);
    }
  });
  if (type === "music") {
    const mdBtn = document.getElementById("btn-music-merge-dups");
    if (mdBtn) {
      if (renamedDupSet.size > 0) {
        mdBtn.classList.remove("hidden");
        mdBtn.textContent = `🔗 合并同名组 (${renamedDupSet.size})`;
      } else {
        mdBtn.classList.add("hidden");
      }
    }
  }
  matchedList.forEach(({ g, nameHit, hitIds }, listIdx) => {
    const prevG = listIdx > 0 ? matchedList[listIdx - 1].g : null;
    const div = document.createElement("div"); div.className = "group";
    const head = document.createElement("div"); head.className = "group-head";
    if (type === "music" && g.renamed) {
      const dot = document.createElement("span");
      dot.className = "group-named-dot";
      dot.title = "已命名 / 已识别";
      head.appendChild(dot);
    }
    if (type === "music") {
      const nameText = document.createElement("span");
      nameText.className = "group-name-text";
      nameText.textContent = g.name || "";
      nameText.title = g.name || "";
      head.appendChild(nameText);

      const inp = document.createElement("input");
      inp.type = "text";
      inp.className = "hidden";
      inp.value = g.name || "";
      inp.dataset.gkey = String(g.key);
      inp.dataset.origName = g.name || "";
      head.appendChild(inp);

      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "ghost small group-rename-edit";
      editBtn.textContent = "编辑";
      editBtn.title = "编辑该音乐分组名称";
      head.appendChild(editBtn);

      const okBtn = document.createElement("button");
      okBtn.type = "button";
      okBtn.className = "small group-rename-ok hidden";
      okBtn.textContent = "确定";
      okBtn.title = "确定修改该音乐分组名称";
      head.appendChild(okBtn);

      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "ghost small group-rename-cancel hidden";
      cancelBtn.textContent = "取消";
      cancelBtn.title = "取消编辑并还原原组名";
      head.appendChild(cancelBtn);

      const metaAddBtn = document.createElement("button");
      metaAddBtn.type = "button";
      metaAddBtn.className = "ghost small group-meta-add hidden";
      metaAddBtn.textContent = "✎ 音乐信息";
      metaAddBtn.title = "编辑或补充该分组的歌手、专辑、发行日等音乐信息";
      head.appendChild(metaAddBtn);
    } else {
      const inp = document.createElement("input"); inp.type = "text"; inp.value = g.name; inp.dataset.gkey = String(g.key); inp.dataset.origName = g.name || "";
      head.appendChild(inp);
    }
    const cnt = document.createElement("span"); cnt.className = "muted"; cnt.textContent = `#${g.key} · ${g.members.length} 个`; head.appendChild(cnt);
    const dupFreq = nameFreq.get((g.name || "").trim()) || 0;
    if (dupFreq > 1) {
      const dup = document.createElement("button");
      dup.type = "button";
      dup.className = "group-dup-badge group-merge-dup-btn";
      dup.dataset.dupname = (g.name || "").trim();
      dup.textContent = `🔗 同名(${dupFreq}) · 合并`;
      dup.title = `存在 ${dupFreq} 个同名分组，点击可一键合并为同一组`;
      head.appendChild(dup);
    }
    if (type === "music" && sortMode === "similar" && !terms.length) {
      const sp = Number(_musicSimOrder.simPrev[String(g.key)] || 0);
      if (sp >= 0.85) {
        const simTag = document.createElement("span");
        simTag.className = "group-sim-badge";
        simTag.textContent = `≈ 与上组相似 ${Math.round(sp * 100)}%`;
        simTag.title = "基于音频和声特征、BPM 与声学指纹综合计算的相邻组相似度";
        head.appendChild(simTag);
      }
    }
    if (terms.length) {
      const tag = document.createElement("span");
      tag.className = "group-hit-badge";
      if (hitIds && hitIds.size > 0) {
        tag.textContent = nameHit ? `匹配组名 · 命中 ${hitIds.size} 个文件` : `命中 ${hitIds.size} 个文件`;
      } else {
        tag.textContent = "匹配组名";
      }
      head.appendChild(tag);
    }
    const actions = document.createElement("div");
    actions.className = "group-head-actions";
    if (type === "music") {
      const stSpan = document.createElement("span");
      stSpan.className = "group-id-status";
      actions.appendChild(stSpan);
      if (prevG) {
        const mgBtn = document.createElement("button");
        mgBtn.className = "ghost small group-merge-prev-btn";
        mgBtn.dataset.src = String(g.key);
        mgBtn.dataset.dst = String(prevG.key);
        mgBtn.dataset.srcname = g.name || "";
        mgBtn.dataset.dstname = prevG.name || "";
        mgBtn.dataset.srccnt = String(g.members.length);
        mgBtn.textContent = "⬆ 合并到上组";
        mgBtn.title = `将本组（${g.members.length} 个视频）合并到上一组 #${prevG.key}（${prevG.name}）`;
        actions.appendChild(mgBtn);
      }
      const idBtn = document.createElement("button");
      idBtn.className = "ghost small group-id-btn";
      idBtn.dataset.gkey = String(g.key);
      idBtn.textContent = "🎵 识别歌名";
      idBtn.title = "仅抽本组 1 个代表视频的 12 秒音频联网识别歌名，识别后可编辑并确认写回";
      actions.appendChild(idBtn);
    }
    if (g.members.length >= 2) {
      const spBtn = document.createElement("button");
      spBtn.className = "ghost small group-split-btn";
      spBtn.dataset.gkey = String(g.key);
      spBtn.textContent = "✂ 拆分";
      spBtn.title = "勾选本组内的 1 个或多个视频拆分为新分组";
      actions.appendChild(spBtn);
    }
    const playBtn = document.createElement("button");
    playBtn.className = "ghost small group-play-btn";
    playBtn.dataset.gtype = type;
    playBtn.dataset.gkey = String(g.key);
    playBtn.dataset.gname = g.name || "";
    playBtn.textContent = "▶ 播放当前分组";
    actions.appendChild(playBtn);
    head.appendChild(actions);
    div.appendChild(head);
    if (type === "music" && g.music_info) {
      const metaEl = _buildGroupMusicMetaEl(g.music_info);
      if (metaEl) div.appendChild(metaEl);
    }
    const body = document.createElement("div"); body.className = "group-body";
    const rep = g.members[0];
    if (rep) {
      const pv = document.createElement("div"); pv.className = "group-preview";
      pv.dataset.vid = String(rep.id);
      pv.dataset.vname = rep.name || "";
      pv.title = "点击查看详情：" + rep.name;
      pv.innerHTML = `<img src="${mediaThumbUrl(rep)}" onerror="this.onerror=null;this.src='/api/thumb/${rep.id}'" loading="lazy" decoding="async">`;
      body.appendChild(pv);
    }
    const mem = document.createElement("div"); mem.className = "members";
    g.members.forEach(m => {
      const isHit = !!(hitIds && hitIds.has(m.id));
      const mm = document.createElement("div"); mm.className = "member" + (isHit ? " search-hit" : "");
      mm.dataset.vid = String(m.id);
      mm.dataset.vname = m.name || "";
      const mmedia = st.anim
        ? `<video class="thumb-media" loop muted playsinline preload="none" poster="${mediaThumbUrl(m)}" data-src="${mediaPreviewUrl(m)}" data-fallback="/api/preview_video/${m.id}"></video>`
        : `<img class="thumb-media" src="${mediaThumbUrl(m)}" onerror="this.onerror=null;this.src='/api/thumb/${m.id}'" loading="lazy" decoding="async">`;
      const mMulti = (m.is_multi_bgm && Array.isArray(m.bgm_segments) && m.bgm_segments.length)
        ? `<span class="multi-bgm-badge" title="${esc(m.bgm_segments.map((s, idx) => `#${idx+1} ${_fmtBgmSec(s.start_sec)}-${_fmtBgmSec(s.end_sec)} ${s.group_name}`).join('\n'))}">🎵 多曲·${m.bgm_segments.length}首</span>`
        : "";
      mm.innerHTML = `<div class="thumb-wrap">${mmedia}</div><div class="mname ${m.status==="no_pose"?"np":""}">${esc(m.name)}</div><div style="margin-top:3px">${funscriptBadge(m)}${mMulti}</div>`;
      observeThumb(mm.querySelector("video.thumb-media"));
      mem.appendChild(mm);
    });
    body.appendChild(mem);
    div.appendChild(body); frag.appendChild(div);
  });
  el.appendChild(frag);
  if (type === "music") _updateMusicIdHint();
  if (restoreScroll) _restoreViewScroll(type);
}

async function loadGroups(type) {
  if (st.activeView === type) _saveCurrentScroll();
  const d = await api("/api/groups?type=" + type);
  const keep = st.activeView === type;
  if (keep) st._restoringScroll = true;
  _groupStore[type] = d;
  if (d.configured) {
    st.dirty[type] = false;
    st.loaded[type] = true;
    _syncGroupsIntoVideos(type, d);
  }
  if (type === "music" && d.configured) {
    _musicSimOrder.order = null;
    const sortMode = document.getElementById("music-sort")?.value || "id";
    if (sortMode === "similar") await _ensureMusicSimOrder(true);
  }
  renderGroups(type, keep);
  if (type === "music" && d.configured) {
    loadMusicIdCandidates(false);
    if (typeof window._refreshConstellationBtn === "function") window._refreshConstellationBtn();
  }
}

// ---- 视频控制栏自动隐藏：鼠标离开时隐藏菜单/进度条，仅保留时间角标 ----
function _fmtVidTime(sec) {
  if (!isFinite(sec) || sec < 0) return "00:00";
  const total = Math.floor(sec);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(s).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}
function attachCustomVideoDock(v, opts) {
  if (!v || v.dataset.customDock === "1") return null;
  v.dataset.customDock = "1";
  v.controls = false;
  v.removeAttribute("controls");
  const o = opts || {};

  let stage = o.stageEl || null;
  if (!stage) {
    const parent = v.parentElement;
    if (parent && (parent.classList.contains("skel-stage") || parent.classList.contains("pelvis-stage"))) {
      stage = parent;
    } else {
      stage = document.createElement("div");
      stage.className = "vid-hud-wrap" + (v.classList.contains("detail-thumb") ? " detail-thumb-wrap" : "");
      if (v.id === "cmp-v1" || v.id === "cmp-v2") stage.style.marginTop = "6px";
      v.parentNode.insertBefore(stage, v);
      stage.appendChild(v);
    }
  }
  stage.classList.add("vid-dock-stage");

  const foot = document.createElement("div");
  foot.className = "player-foot" + (o.compact ? " compact" : "");
  foot.innerHTML = `
    <div class="p-seek-row">
      <span class="p-time-txt" data-el="cur">00:00</span>
      <div class="p-seek-track" data-el="track">
        <div class="p-seek-rail">
          <div class="p-seek-fill" data-el="fill"></div>
          <div class="p-seek-thumb" data-el="thumb"></div>
        </div>
        <div class="p-seek-tip" data-el="tip">00:00</div>
      </div>
      <span class="p-time-txt r" data-el="dur">00:00</span>
    </div>
    <div class="player-ctrl-row">
      <button type="button" class="small" data-el="play" title="播放 / 暂停">▶ 播放</button>
      <span class="p-vol-wrap">
        <button type="button" class="ghost small" data-el="mute" title="静音/取消静音" style="padding:3px 7px">🔊</button>
        <input type="range" class="p-vol-slider" data-el="vol" min="0" max="1" step="0.02" value="1" title="音量">
      </span>
      <button type="button" class="ghost small" data-el="fs" title="全屏 (双击画面也可切换)" style="margin-left:auto;padding:3px 8px">⛶</button>
    </div>
    ${o.withAxes ? '<div class="player-axes-strip" data-el="axes"></div>' : ""}`;
  stage.appendChild(foot);

  const track = foot.querySelector('[data-el="track"]');
  const fill = foot.querySelector('[data-el="fill"]');
  const thumb = foot.querySelector('[data-el="thumb"]');
  const tip = foot.querySelector('[data-el="tip"]');
  const curEl = foot.querySelector('[data-el="cur"]');
  const durEl = foot.querySelector('[data-el="dur"]');
  const playBtn = foot.querySelector('[data-el="play"]');
  const muteBtn = foot.querySelector('[data-el="mute"]');
  const volSlider = foot.querySelector('[data-el="vol"]');
  const fsBtn = foot.querySelector('[data-el="fs"]');
  const axesStrip = foot.querySelector('[data-el="axes"]');

  let draggingSeek = false;
  let draggingControl = false;
  let pointerInHotZone = false;
  let _onDockShow = null;
  const setDockOpen = open => {
    const was = stage.classList.contains("dock-open");
    stage.classList.toggle("dock-open", !!open);
    if (open && !was && _onDockShow) _onDockShow();
  };
  const checkInHotZone = (clientY, target) => {
    if (foot.contains(target)) return true;
    const rect = stage.getBoundingClientRect();
    const hotH = Math.min(rect.height * 0.45, Math.max(72, foot.offsetHeight + 24));
    return (rect.bottom - clientY) <= hotH && clientY <= rect.bottom + 4;
  };
  const refreshDockState = () => setDockOpen(pointerInHotZone || draggingSeek || draggingControl);

  stage.addEventListener("mousemove", e => {
    pointerInHotZone = checkInHotZone(e.clientY, e.target);
    refreshDockState();
  });
  stage.addEventListener("mouseleave", () => {
    pointerInHotZone = false;
    refreshDockState();
  });
  foot.addEventListener("mouseenter", () => {
    pointerInHotZone = true;
    refreshDockState();
  });
  foot.addEventListener("pointerdown", e => {
    e.stopPropagation();
    draggingControl = true;
    refreshDockState();
  });
  window.addEventListener("pointerup", () => {
    if (draggingControl) {
      draggingControl = false;
      refreshDockState();
    }
  });

  v.addEventListener("click", () => _toggleVidEl(v));
  v.addEventListener("dblclick", () => {
    if (document.fullscreenElement === stage) document.exitFullscreen?.().catch(() => {});
    else stage.requestFullscreen?.().catch(() => {});
  });
  if (fsBtn) {
    fsBtn.addEventListener("click", () => {
      if (document.fullscreenElement === stage) document.exitFullscreen?.().catch(() => {});
      else stage.requestFullscreen?.().catch(() => {});
    });
  }
  document.addEventListener("fullscreenchange", () => {
    pointerInHotZone = false;
    draggingControl = false;
    refreshDockState();
  });

  const syncPlayBtn = () => {
    if (playBtn) playBtn.textContent = (v.paused || v.ended) ? "▶ 播放" : "⏸ 暂停";
  };
  if (playBtn) playBtn.addEventListener("click", () => _toggleVidEl(v));
  ["play", "pause", "ended", "emptied"].forEach(ev => v.addEventListener(ev, syncPlayBtn));
  syncPlayBtn();

  const renderProgress = overrideSec => {
    const dur = (isFinite(v.duration) && v.duration > 0) ? v.duration : 0;
    const cur = (overrideSec != null) ? overrideSec : (v.currentTime || 0);
    const pct = dur > 0 ? Math.max(0, Math.min(100, (cur / dur) * 100)) : 0;
    if (fill) fill.style.width = pct.toFixed(2) + "%";
    if (thumb) thumb.style.left = pct.toFixed(2) + "%";
    if (curEl) curEl.textContent = _fmtVidTime(cur);
    if (durEl) durEl.textContent = _fmtVidTime(dur);
  };
  const ratioAtClientX = clientX => {
    const r = track.getBoundingClientRect();
    return Math.max(0, Math.min(1, (clientX - r.left) / Math.max(1, r.width)));
  };
  const seekToClientX = (clientX, commit) => {
    const dur = (isFinite(v.duration) && v.duration > 0) ? v.duration : 0;
    const ratio = ratioAtClientX(clientX);
    const sec = ratio * dur;
    if (tip) {
      tip.textContent = _fmtVidTime(sec);
      tip.style.left = (ratio * 100).toFixed(2) + "%";
      tip.classList.add("show");
    }
    if (commit && dur > 0) {
      v.currentTime = sec;
      renderProgress(sec);
    }
  };
  if (track) {
    track.addEventListener("pointerdown", e => {
      e.preventDefault();
      draggingSeek = true;
      track.classList.add("dragging");
      try { track.setPointerCapture(e.pointerId); } catch (err) {}
      seekToClientX(e.clientX, true);
      refreshDockState();
    });
    track.addEventListener("pointermove", e => seekToClientX(e.clientX, draggingSeek));
    const endSeek = e => {
      if (!draggingSeek) return;
      draggingSeek = false;
      track.classList.remove("dragging");
      if (e && e.pointerId != null) { try { track.releasePointerCapture(e.pointerId); } catch (err) {} }
      refreshDockState();
    };
    track.addEventListener("pointerup", endSeek);
    track.addEventListener("pointercancel", endSeek);
    track.addEventListener("mouseleave", () => { if (!draggingSeek && tip) tip.classList.remove("show"); });
  }
  ["loadedmetadata", "durationchange", "timeupdate", "seeked", "emptied", "ended"].forEach(ev => {
    v.addEventListener(ev, () => { if (!draggingSeek) renderProgress(); });
  });

  let lastNonZeroVol = 1;
  const syncVolUI = () => {
    const vol = v.muted ? 0 : (isFinite(v.volume) ? v.volume : 1);
    if (volSlider) volSlider.value = String(vol);
    if (muteBtn) muteBtn.textContent = (vol <= 0.001) ? "🔇" : (vol < 0.5 ? "🔉" : "🔊");
  };
  if (volSlider) {
    volSlider.addEventListener("input", e => {
      const nv = Math.max(0, Math.min(1, parseFloat(e.target.value) || 0));
      v.volume = nv;
      v.muted = (nv <= 0.001);
      if (nv > 0.02) lastNonZeroVol = nv;
      syncVolUI();
    });
  }
  if (muteBtn) {
    muteBtn.addEventListener("click", () => {
      if (v.muted || v.volume <= 0.001) {
        v.muted = false;
        v.volume = lastNonZeroVol > 0.05 ? lastNonZeroVol : 1;
      } else {
        lastNonZeroVol = v.volume;
        v.muted = true;
      }
      syncVolUI();
    });
  }
  v.addEventListener("volumechange", syncVolUI);
  syncVolUI();
  renderProgress();

  // 全屏专属 6 轴实时指示条控制器（仅在 :fullscreen + dock-open 时写入 DOM，隐藏时零消耗）
  let visibleAxes = new Set();
  let lastAxisInt = {};
  let lastVals = null;
  const barBoxes = {}, barFills = {}, barVals = {};
  let axesBuilt = false;
  const ensureAxesDom = () => {
    if (!axesStrip || axesBuilt || typeof OSR_AXES === "undefined") return;
    axesBuilt = true;
    const colors = { L0:"#5b8cff", L1:"#4bd08a", L2:"#ffb454", R0:"#c084fc", R1:"#38bdf8", R2:"#fb7185" };
    axesStrip.innerHTML = OSR_AXES.map(a => `
      <div class="p-ax" data-ax-box="${a}" style="display:none">
        <div class="p-ax-top"><span>${OSR_AXIS_LABELS[a]}</span><span data-ax-v="${a}">50</span></div>
        <div class="p-ax-bar"><div class="p-ax-fill" data-ax-f="${a}" style="background:${colors[a]};transform:scaleX(0.5)"></div></div>
      </div>`).join("");
    OSR_AXES.forEach(a => {
      barBoxes[a] = axesStrip.querySelector(`[data-ax-box="${a}"]`);
      barFills[a] = axesStrip.querySelector(`[data-ax-f="${a}"]`);
      barVals[a] = axesStrip.querySelector(`[data-ax-v="${a}"]`);
    });
  };
  const paintAxes = vals => {
    if (!axesStrip || !visibleAxes.size || !vals) return;
    for (const a of visibleAxes) {
      const nv = Math.max(0, Math.min(100, Number(vals[a] != null ? vals[a] : 50)));
      if (barFills[a]) barFills[a].style.transform = `scaleX(${(nv / 100).toFixed(3)})`;
      const iv = Math.round(nv);
      if (lastAxisInt[a] !== iv) {
        lastAxisInt[a] = iv;
        if (barVals[a]) barVals[a].textContent = iv;
      }
    }
  };
  _onDockShow = () => {
    if (document.fullscreenElement === stage && lastVals) paintAxes(lastVals);
  };
  return {
    stage,
    foot,
    setAxes(axes) {
      if (!axesStrip) return;
      ensureAxesDom();
      const present = new Set((axes || []).map(a => (typeof a === "string" ? a : (a.axis || "")).toUpperCase()).filter(ax => OSR_AXES.includes(ax)));
      visibleAxes = present;
      lastAxisInt = {};
      axesStrip.classList.toggle("has-axes", present.size > 0);
      for (const a of OSR_AXES) {
        if (barBoxes[a]) barBoxes[a].style.display = present.has(a) ? "" : "none";
      }
    },
    updateAxes(vals) {
      lastVals = vals;
      if (!axesStrip || !visibleAxes.size) return;
      if (document.fullscreenElement !== stage || !stage.classList.contains("dock-open")) return;
      paintAxes(vals);
    }
  };
}
const _playDock = attachCustomVideoDock(document.getElementById("play-video"), { withAxes: true });
const _detailDock = attachCustomVideoDock(document.getElementById("detail-video"), { compact: true, withAxes: true });
const _cmpDock1 = attachCustomVideoDock(document.getElementById("cmp-v1"), { compact: true, withAxes: true });
const _cmpDock2 = attachCustomVideoDock(document.getElementById("cmp-v2"), { compact: true, withAxes: true });
const _pelvisDock = attachCustomVideoDock(document.getElementById("pelvis-video"), { stageEl: document.getElementById("pelvis-stage"), withAxes: true });
["pv-video", "pv-clip", "skel-video"].forEach(id => {
  attachCustomVideoDock(document.getElementById(id), { compact: id !== "skel-video" });
});

// ---- 播放速度绑定（0.25x ~ 1x，重载视频时自动保持当前倍速）----
function bindSpeedControl(selectId, videoIds) {
  const sel = document.getElementById(selectId);
  if (!sel) return;
  const apply = () => {
    const r = Math.max(0.25, Math.min(1.0, parseFloat(sel.value) || 1.0));
    videoIds.forEach(id => {
      const v = document.getElementById(id);
      if (v) { try { v.playbackRate = r; } catch (e) {} }
    });
  };
  sel.addEventListener("change", apply);
  videoIds.forEach(id => {
    const v = document.getElementById(id);
    if (v) {
      v.addEventListener("loadedmetadata", apply);
      v.addEventListener("play", apply);
    }
  });
}
bindSpeedControl("play-speed", ["play-video"]);
bindSpeedControl("player-speed", ["player-video"]);
bindSpeedControl("extplayer-speed", ["extplayer-video"]);
bindSpeedControl("detail-speed", ["detail-video"]);
bindSpeedControl("cmp-speed", ["cmp-v1", "cmp-v2"]);

// ---- 空格快捷键（播放/暂停）+ 转发脚本编辑器左右平滑移动 ----
function _isEditableTarget(el) {
  if (!el) return false;
  const tag = el.tagName;
  if (tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable) return true;
  if (tag === "INPUT") {
    const t = (el.type || "text").toLowerCase();
    return !["button", "submit", "reset", "checkbox", "radio", "range"].includes(t);
  }
  return false;
}
function _toggleVidEl(v) {
  if (!v) return false;
  const hasSrc = !!(v.currentSrc || v.getAttribute("src"));
  if (!hasSrc) return false;
  if (v.paused || v.ended) v.play().catch(() => {});
  else v.pause();
  return true;
}
function _scrubDirOf(e) {
  if (e.code === "ArrowLeft" || e.code === "Numpad4" || e.key === "ArrowLeft") return -1;
  if (e.code === "ArrowRight" || e.code === "Numpad6" || e.key === "ArrowRight") return 1;
  return 0;
}

// 全站视频键盘左右键：轻点 ±1 秒，按住平滑连续滑动（2.5x -> 8x 柔和加速，松手恢复原播放态）
const _VID_SCRUB = {
  v: null,
  stage: null,
  hud: null,
  hudTimer: null,
  dir: 0,
  holdTimer: null,
  holdActive: false,
  holdStart: 0,
  rafId: null,
  lastFrame: 0,
  lastCommit: 0,
  virtualTime: 0,
  wasPlaying: false,
  shift: false,
  alt: false,
};
function _activeScrubVideo(top) {
  const fsEl = document.fullscreenElement;
  if (fsEl) {
    const fv = fsEl.tagName === "VIDEO" ? fsEl : fsEl.querySelector("video");
    if (fv && (fv.currentSrc || fv.getAttribute("src"))) return fv;
  }
  let cand = null;
  if (top) {
    if (top.id === "play-modal") cand = $("#play-video");
    else if (top.id === "detail-modal") cand = $("#detail-video");
    else if (top.id === "compare-modal") cand = $("#cmp-v1");
    else if (top.id === "preview-modal") {
      const sv = $("#skel-video");
      cand = (sv && (sv.currentSrc || sv.getAttribute("src"))) ? sv : $("#pv-video");
    }
  } else if (document.getElementById("view-player")?.classList.contains("active")) {
    cand = $("#player-video");
  } else if (document.getElementById("view-extplayer")?.classList.contains("active")) {
    cand = $("#extplayer-video");
  } else if (document.getElementById("view-pelvis")?.classList.contains("active")) {
    cand = $("#pelvis-video");
  }
  return (cand && (cand.currentSrc || cand.getAttribute("src"))) ? cand : null;
}
function _vidScrubShowHud(v, text, autoHideMs) {
  const stage = v && v.closest(".player-stage, .vid-dock-stage");
  if (!stage) return;
  let hud = stage.querySelector(":scope > .vid-scrub-hud");
  if (!hud) {
    hud = document.createElement("div");
    hud.className = "vid-scrub-hud";
    stage.appendChild(hud);
  }
  _VID_SCRUB.hud = hud;
  hud.textContent = text;
  hud.classList.add("show");
  if (_VID_SCRUB.hudTimer) { clearTimeout(_VID_SCRUB.hudTimer); _VID_SCRUB.hudTimer = null; }
  if (autoHideMs > 0) {
    _VID_SCRUB.hudTimer = setTimeout(() => { hud.classList.remove("show"); }, autoHideMs);
  }
}
function _vidScrubCommit(v, sec) {
  const dur = isFinite(v.duration) && v.duration > 0 ? v.duration : 1e9;
  const clamped = Math.max(0, Math.min(dur, sec));
  try { v.currentTime = clamped; } catch (e) {}
  if (v.id === "cmp-v1") {
    const v2 = $("#cmp-v2");
    if (v2 && (v2.currentSrc || v2.getAttribute("src"))) {
      try { v2.currentTime = Math.max(0, Math.min(isFinite(v2.duration) ? v2.duration : 1e9, clamped)); } catch (e) {}
    }
  }
  return clamped;
}
function _vidScrubStart(v, dir, shift, alt) {
  if (_VID_SCRUB.v === v && _VID_SCRUB.dir === dir) {
    _VID_SCRUB.shift = !!shift;
    _VID_SCRUB.alt = !!alt;
    return;
  }
  _vidScrubStop(true);
  _VID_SCRUB.v = v;
  _VID_SCRUB.dir = dir;
  _VID_SCRUB.shift = !!shift;
  _VID_SCRUB.alt = !!alt;
  _VID_SCRUB.holdActive = false;
  _VID_SCRUB.wasPlaying = !v.paused && !v.ended;
  _VID_SCRUB.virtualTime = v.currentTime || 0;

  _VID_SCRUB.holdTimer = setTimeout(() => {
    _VID_SCRUB.holdTimer = null;
    if (!_VID_SCRUB.v || _VID_SCRUB.dir === 0) return;
    _VID_SCRUB.holdActive = true;
    _VID_SCRUB.holdStart = performance.now();
    _VID_SCRUB.lastFrame = _VID_SCRUB.holdStart;
    _VID_SCRUB.lastCommit = 0;
    _VID_SCRUB.virtualTime = _VID_SCRUB.v.currentTime || 0;
    if (_VID_SCRUB.wasPlaying) {
      try { _VID_SCRUB.v.pause(); } catch (e) {}
    }
    const tick = now => {
      if (!_VID_SCRUB.holdActive || !_VID_SCRUB.v) return;
      const dt = Math.min(0.08, Math.max(0, (now - _VID_SCRUB.lastFrame) / 1000));
      _VID_SCRUB.lastFrame = now;
      const heldSec = (now - _VID_SCRUB.holdStart) / 1000;
      const ramp = Math.min(1, heldSec / 1.8);
      let speed = 2.5 + 5.5 * ramp; // 2.5x 平滑加速到 8x
      if (_VID_SCRUB.shift) speed *= 2.0;
      if (_VID_SCRUB.alt) speed = 0.8;
      const dur = isFinite(_VID_SCRUB.v.duration) && _VID_SCRUB.v.duration > 0 ? _VID_SCRUB.v.duration : 1e9;
      _VID_SCRUB.virtualTime = Math.max(0, Math.min(dur, _VID_SCRUB.virtualTime + _VID_SCRUB.dir * speed * dt));

      // 按解码节奏限流更新 currentTime，既顺滑跟帧又不卡死解码器
      const needCommit = (!_VID_SCRUB.v.seeking && (now - _VID_SCRUB.lastCommit) >= 32) || (now - _VID_SCRUB.lastCommit) >= 75;
      if (needCommit) {
        _VID_SCRUB.lastCommit = now;
        _vidScrubCommit(_VID_SCRUB.v, _VID_SCRUB.virtualTime);
      }
      const arrow = _VID_SCRUB.dir > 0 ? "⏩" : "⏪";
      _vidScrubShowHud(_VID_SCRUB.v, `${arrow} ${_fmtVidTime(_VID_SCRUB.virtualTime)} / ${_fmtVidTime(dur)}`, 0);
      _VID_SCRUB.rafId = requestAnimationFrame(tick);
    };
    _VID_SCRUB.rafId = requestAnimationFrame(tick);
  }, 180);
}
function _vidScrubStop(cancelOnly) {
  const v = _VID_SCRUB.v;
  const dir = _VID_SCRUB.dir;
  const wasHold = _VID_SCRUB.holdActive;
  const wasPlaying = _VID_SCRUB.wasPlaying;
  const finalTime = _VID_SCRUB.virtualTime;
  const shift = _VID_SCRUB.shift;
  if (_VID_SCRUB.holdTimer) { clearTimeout(_VID_SCRUB.holdTimer); _VID_SCRUB.holdTimer = null; }
  if (_VID_SCRUB.rafId) { cancelAnimationFrame(_VID_SCRUB.rafId); _VID_SCRUB.rafId = null; }
  _VID_SCRUB.v = null;
  _VID_SCRUB.dir = 0;
  _VID_SCRUB.holdActive = false;
  if (!v) return;

  if (!cancelOnly) {
    const dur = isFinite(v.duration) && v.duration > 0 ? v.duration : 1e9;
    if (!wasHold) {
      // 轻点：精准跳转 1 秒（按住 Shift 跳 5 秒）
      const step = shift ? 5 : 1;
      const nt = _vidScrubCommit(v, (v.currentTime || 0) + dir * step);
      _vidScrubShowHud(v, `${dir > 0 ? "+" : "-"}${step}s · ${_fmtVidTime(nt)} / ${_fmtVidTime(dur)}`, 750);
    } else {
      const nt = _vidScrubCommit(v, finalTime);
      _vidScrubShowHud(v, `${_fmtVidTime(nt)} / ${_fmtVidTime(dur)}`, 650);
      if (wasPlaying) v.play().catch(() => {});
    }
  } else if (_VID_SCRUB.hud) {
    _VID_SCRUB.hud.classList.remove("show");
  }
}
window.addEventListener("blur", () => _vidScrubStop(true));

document.addEventListener("keydown", e => {
  if (_isEditableTarget(document.activeElement)) return;
  const top = _topModalEl();
  // 脚本编辑器激活且无弹窗遮挡时，转发左右键平滑移动视频
  const dir = _scrubDirOf(e);
  if (dir && !e.ctrlKey && !e.metaKey && !top && document.getElementById("view-funscript")?.classList.contains("active")) {
    const f = document.getElementById("funscript-tool-frame");
    if (f && f.contentWindow) {
      e.preventDefault();
      if (!e.repeat) {
        try { f.contentWindow.postMessage({ type: "editor-scrub-start", dir, shift: e.shiftKey, alt: e.altKey }, "*"); } catch (err) {}
      }
      return;
    }
  }
  // 全站视频播放左右键：轻点 ±1s，按住平滑移动（跳过拥有专属剪辑快捷键的视频裁剪页）
  if (dir && !e.ctrlKey && !e.metaKey && !(!top && document.getElementById("view-trim")?.classList.contains("active"))) {
    const sv = _activeScrubVideo(top);
    if (sv) {
      e.preventDefault();
      if (!e.repeat) _vidScrubStart(sv, dir, e.shiftKey, e.altKey);
      else if (_VID_SCRUB.v === sv) { _VID_SCRUB.shift = e.shiftKey; _VID_SCRUB.alt = e.altKey; }
      return;
    }
  }
  // 独立播放页 & 外部播放页：PageUp/PageDown 切上下集
  if (!top && (document.getElementById("view-player")?.classList.contains("active") || document.getElementById("view-extplayer")?.classList.contains("active"))) {
    const isExt = !!document.getElementById("view-extplayer")?.classList.contains("active");
    if ((e.code === "PageUp" || e.code === "PageDown") && !e.ctrlKey && !e.altKey && !e.metaKey) {
      e.preventDefault();
      if (isExt) {
        if (typeof extPlayerStep === "function") extPlayerStep(e.code === "PageDown" ? 1 : -1);
      } else {
        if (typeof playerStep === "function") playerStep(e.code === "PageDown" ? 1 : -1);
      }
      return;
    }
  }
  if ((e.code !== "Space" && e.key !== " ") || e.ctrlKey || e.altKey || e.metaKey) return;
  let handled = false;
  if (top) {
    if (top.id === "play-modal") handled = _toggleVidEl($("#play-video"));
    else if (top.id === "compare-modal") handled = _toggleVidEl($("#cmp-v1")) || _toggleVidEl($("#cmp-v2"));
    else if (top.id === "preview-modal") handled = _toggleVidEl($("#skel-video")) || _toggleVidEl($("#pv-video"));
    else if (top.id === "detail-modal") handled = _toggleVidEl($("#detail-video"));
  } else if (document.getElementById("view-player")?.classList.contains("active")) {
    handled = _toggleVidEl($("#player-video"));
  } else if (document.getElementById("view-extplayer")?.classList.contains("active")) {
    handled = _toggleVidEl($("#extplayer-video"));
  } else if (document.getElementById("view-pelvis")?.classList.contains("active")) {
    handled = _toggleVidEl($("#pelvis-video"));
  } else if (document.getElementById("view-funscript")?.classList.contains("active")) {
    const f = document.getElementById("funscript-tool-frame");
    if (f && f.contentWindow) {
      try { f.contentWindow.postMessage({ type: "editor-toggle-play" }, "*"); handled = true; } catch (err) {}
    }
  }
  if (handled) e.preventDefault();
});
document.addEventListener("keyup", e => {
  const dir = _scrubDirOf(e);
  if (dir && _VID_SCRUB.v && _VID_SCRUB.dir === dir) {
    _vidScrubStop(false);
  }
  if (dir && document.getElementById("view-funscript")?.classList.contains("active")) {
    const f = document.getElementById("funscript-tool-frame");
    if (f && f.contentWindow) {
      try { f.contentWindow.postMessage({ type: "editor-scrub-stop", dir }, "*"); } catch (err) {}
    }
  }
});

// ================= OSR / SR6 硬件连接、设备控制页与全站播放联动 =================
const OSR_AXES = ["L0", "L1", "L2", "R0", "R1", "R2"];
const OSR_AXIS_LABELS = { L0:"L0 上下", L1:"L1 前后", L2:"L2 左右", R0:"R0 扭转", R1:"R1 侧倾", R2:"R2 俯仰" };

const OSR_BRIDGE = {
  connected: false,
  label: "",
  mode: "disconnected",
  inFlight: false,
  pending: null,
  lastSentAt: 0,
  minGapMs: 18,
  applyStatus(s) {
    if (!s) return;
    this.connected = !!s.connected;
    this.label = s.label || "";
    this.mode = s.mode || (this.connected ? "idle" : "disconnected");
    const dot = $("#osr-nav-dot");
    if (dot) dot.classList.toggle("on", this.connected);
    const mt = $("#osr-mini-txt");
    if (mt) {
      mt.textContent = this.connected ? ("OSR：" + (this.label || "已连接")) : "OSR：未连接";
      mt.classList.toggle("on", this.connected);
    }
    const me = $("#osr-mini-estop");
    if (me) me.style.display = this.connected ? "" : "none";
    const pc = $("#player-osr-center");
    if (pc) pc.style.display = this.connected ? "" : "none";
    const pe = $("#player-osr-estop");
    if (pe) pe.style.display = this.connected ? "" : "none";
    const epc = $("#extplayer-osr-center");
    if (epc) epc.style.display = this.connected ? "" : "none";
    const epe = $("#extplayer-osr-estop");
    if (epe) epe.style.display = this.connected ? "" : "none";
    document.querySelectorAll(".osr-sync-lbl").forEach(el => {
      const cb = el.querySelector("input[type=checkbox]");
      el.classList.toggle("on", this.connected && (!cb || cb.checked));
    });
    this._syncHeartbeat();
    this.notifyEditor();
  },
  _syncHeartbeat() {
    if (this.connected) {
      if (!_osrStatusTimer) {
        _osrStatusTimer = setInterval(async () => {
          const s = await this.refresh();
          if (s && st.activeView === "osr") osrRenderStatus(s, false);
        }, 2500);
      }
    } else if (_osrStatusTimer) {
      clearInterval(_osrStatusTimer);
      _osrStatusTimer = null;
    }
  },
  notifyEditor() {
    const f = document.getElementById("funscript-tool-frame");
    if (!f || !f.contentWindow) return;
    try {
      f.contentWindow.postMessage({ type: "osr-status", connected: this.connected, label: this.label }, "*");
    } catch (e) {}
  },
  async refresh() {
    try {
      const s = await api("/api/osr/status");
      this.applyStatus(s);
      return s;
    } catch (e) {
      return null;
    }
  },
  pushAxes(axes, source, immediate) {
    if (!this.connected) return;
    this.pending = { axes, source: source || "sync", immediate: !!immediate };
    this._flush();
  },
  _flush() {
    if (this.inFlight || !this.pending || !this.connected) return;
    const now = performance.now();
    const wait = this.minGapMs - (now - this.lastSentAt);
    if (wait > 2 && !this.pending.immediate) {
      setTimeout(() => this._flush(), wait);
      return;
    }
    const payload = this.pending;
    this.pending = null;
    this.inFlight = true;
    this.lastSentAt = performance.now();
    post("/api/osr/axes", payload).then(r => {
      if (r && r.connected === false) {
        this.connected = false;
        this.refresh();
      }
    }).catch(() => {}).finally(() => {
      this.inFlight = false;
      if (this.pending && this.connected) this._flush();
    });
  },
  hold() {
    this.pending = null;
    if (!this.connected) return;
    post("/api/osr/hold", {}).catch(() => {});
  },
  async estop() {
    this.pending = null;
    const s = await post("/api/osr/stop", {}).catch(() => null);
    if (s) { this.applyStatus(s); if (st.activeView === "osr") osrRenderStatus(s); }
  }
};

function sampleFunscriptAxes(axesList, tMs) {
  const vals = { L0: 50, L1: 50, L2: 50, R0: 50, R1: 50, R2: 50 };
  for (const a of (axesList || [])) {
    const ax = (a.axis || "").toUpperCase();
    if (!(ax in vals)) continue;
    const acts = a.actions;
    if (!acts || !acts.length) continue;
    let lo = 0, hi = acts.length - 1, idx = 0;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (acts[m][0] <= tMs) { idx = m; lo = m + 1; } else hi = m - 1; }
    if (idx >= acts.length - 1) {
      vals[ax] = acts[idx][1];
    } else {
      const t0 = acts[idx][0], p0 = acts[idx][1];
      const t1 = acts[idx + 1][0], p1 = acts[idx + 1][1];
      const span = t1 - t0;
      const r = span > 0 ? Math.max(0, Math.min(1, (tMs - t0) / span)) : 0;
      vals[ax] = p0 + (p1 - p0) * r;
    }
  }
  return vals;
}

function createVideoOsrSync(videoId, checkboxId, sourceName, opts) {
  const v = document.getElementById(videoId);
  const cb = document.getElementById(checkboxId);
  const getOffsetMs = (opts && typeof opts.getOffsetMs === "function") ? opts.getOffsetMs : (() => 0);
  const onSample = (opts && typeof opts.onSample === "function") ? opts.onSample : null;
  const onAxesLoaded = (opts && typeof opts.onAxesLoaded === "function") ? opts.onAxesLoaded : null;
  let axes = [];
  let rafId = null;
  let loadSeq = 0;
  let simT = 0, prevNow = 0;

  function canPush() {
    return !!OSR_BRIDGE.connected && (!cb || cb.checked);
  }
  function needLoop() {
    return !!(v && !v.paused && !v.ended && axes.length && (onSample || canPush()));
  }
  function stopLoop(sendHold) {
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    prevNow = 0;
    if (sendHold && OSR_BRIDGE.connected) OSR_BRIDGE.hold();
  }
  function emitAt(tSec, immediate) {
    if (!axes.length) return;
    const tMs = Math.max(0, tSec * 1000 + (getOffsetMs() || 0));
    const vals = sampleFunscriptAxes(axes, tMs);
    if (onSample) onSample(vals, axes);
    if (canPush()) OSR_BRIDGE.pushAxes(vals, sourceName, !!immediate);
  }
  function tick(now) {
    rafId = null;
    if (!needLoop()) return;
    const dt = prevNow ? Math.min((now - prevNow) / 1000, 0.1) : 0;
    prevNow = now;
    simT += dt * (v.playbackRate || 1);
    const drift = Math.abs(simT - (v.currentTime || 0));
    if (drift > 0.25) simT = v.currentTime || 0;
    emitAt(simT, false);
    rafId = requestAnimationFrame(tick);
  }
  function startLoop() {
    if (!needLoop()) return;
    simT = v.currentTime || 0;
    prevNow = 0;
    if (!rafId) rafId = requestAnimationFrame(tick);
  }
  if (v) {
    v.addEventListener("play", startLoop);
    v.addEventListener("pause", () => stopLoop(true));
    v.addEventListener("ended", () => stopLoop(true));
    v.addEventListener("seeked", () => {
      simT = v.currentTime || 0;
      emitAt(simT, true);
    });
  }
  if (cb) {
    cb.addEventListener("change", () => {
      OSR_BRIDGE.applyStatus({ connected: OSR_BRIDGE.connected, label: OSR_BRIDGE.label, mode: OSR_BRIDGE.mode });
      if (cb.checked) startLoop();
      else {
        if (OSR_BRIDGE.connected) OSR_BRIDGE.hold();
        if (!onSample) stopLoop(false);
      }
    });
  }
  return {
    async load(vid) {
      const seq = ++loadSeq;
      stopLoop(false);
      axes = [];
      if (onAxesLoaded) onAxesLoaded([]);
      if (!vid) return;
      try {
        const d = await api("/api/funscript/" + vid);
        if (seq !== loadSeq) return;
        axes = (d.axes || []).filter(a => a.actions && a.actions.length);
        if (onAxesLoaded) onAxesLoaded(axes);
        if (v && !v.paused && !v.ended) startLoop();
        else if (axes.length && onSample) onSample(sampleFunscriptAxes(axes, 0), axes);
      } catch (e) {}
    },
    async loadByPath(videoPath) {
      const seq = ++loadSeq;
      stopLoop(false);
      axes = [];
      if (onAxesLoaded) onAxesLoaded([]);
      if (!videoPath) return;
      try {
        const d = await post("/api/ext_player/funscript", { path: videoPath });
        if (seq !== loadSeq) return;
        axes = (d.axes || []).filter(a => a.actions && a.actions.length);
        if (onAxesLoaded) onAxesLoaded(axes);
        if (v && !v.paused && !v.ended) startLoop();
        else if (axes.length && onSample) onSample(sampleFunscriptAxes(axes, 0), axes);
      } catch (e) {}
    },
    stop() {
      loadSeq++;
      axes = [];
      if (onAxesLoaded) onAxesLoaded([]);
      stopLoop(true);
    }
  };
}
const _playOsrSync = createVideoOsrSync("play-video", "play-osr-sync", "player", {
  onAxesLoaded: axes => { if (_playDock) _playDock.setAxes(axes); },
  onSample: vals => { if (_playDock) _playDock.updateAxes(vals); },
});
const _detailOsrSync = createVideoOsrSync("detail-video", "detail-osr-sync", "detail", {
  onAxesLoaded: axes => { if (_detailDock) _detailDock.setAxes(axes); },
  onSample: vals => { if (_detailDock) _detailDock.updateAxes(vals); },
});
["cmp-osr-sync"].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("change", () => {
    OSR_BRIDGE.applyStatus({ connected: OSR_BRIDGE.connected, label: OSR_BRIDGE.label, mode: OSR_BRIDGE.mode });
    if (!el.checked && OSR_BRIDGE.connected) OSR_BRIDGE.hold();
  });
});

// ---- 独立播放页（默认按导入时间倒序，默认不自动联动 OSR，虚拟列表+零缩放抽屉）----
const PL_ROW_H = 60;
const PL_OVERSCAN = 4;
const PLAYER = {
  items: [],
  curId: null,
  curIdx: -1,
  offsetMs: 0,
  groupFilter: null,
  drawerState: "normal",
  visibleAxes: new Set(),
  lastAxisInt: {},
  barBoxes: {},
  barFills: {},
  barVals: {},
  winBoxes: {},
  winFills: {},
  winVals: {},
  lastVals: null,
  vStart: -1,
  vEnd: -1,
  vCols: 0,
  vRaf: null,
  vForce: false,
};
(function initPlayerAxisStrip() {
  const colors = { L0:"#5b8cff", L1:"#4bd08a", L2:"#ffb454", R0:"#c084fc", R1:"#38bdf8", R2:"#fb7185" };
  const buildInto = (strip, pfx, boxes, fills, vals) => {
    if (!strip) return;
    strip.innerHTML = OSR_AXES.map(a => `
      <div class="p-ax" id="${pfx}-ax-box-${a}" style="display:none">
        <div class="p-ax-top"><span>${OSR_AXIS_LABELS[a]}</span><span id="${pfx}-ax-v-${a}">50</span></div>
        <div class="p-ax-bar"><div class="p-ax-fill" id="${pfx}-ax-f-${a}" style="background:${colors[a]};transform:scaleX(0.5)"></div></div>
      </div>`).join("");
    OSR_AXES.forEach(a => {
      boxes[a] = $("#" + pfx + "-ax-box-" + a);
      fills[a] = $("#" + pfx + "-ax-f-" + a);
      vals[a] = $("#" + pfx + "-ax-v-" + a);
    });
  };
  buildInto($("#player-axes-strip"), "p", PLAYER.barBoxes, PLAYER.barFills, PLAYER.barVals);
  buildInto($("#player-win-axes"), "pw", PLAYER.winBoxes, PLAYER.winFills, PLAYER.winVals);
})();
function _playerUpdateAxesUI(vals, force) {
  PLAYER.lastVals = vals;
  if (!PLAYER.visibleAxes.size || !vals) return;
  const stage = $("#player-stage");
  const isFs = !!(stage && document.fullscreenElement === stage);
  // 严格按当前可见态单路写入：全屏仅在底部控制坞展开时写全屏条，窗口态仅写窗口条，绝不双倍写 DOM
  if (isFs && !stage.classList.contains("dock-open")) return;
  if (!isFs && document.fullscreenElement) return;
  const fills = isFs ? PLAYER.barFills : PLAYER.winFills;
  const valEls = isFs ? PLAYER.barVals : PLAYER.winVals;
  const cacheKey = isFs ? "fs" : "win";
  if (PLAYER._lastAxisMode !== cacheKey) { PLAYER._lastAxisMode = cacheKey; PLAYER.lastAxisInt = {}; }
  for (const a of PLAYER.visibleAxes) {
    const v = Math.max(0, Math.min(100, Number(vals[a] != null ? vals[a] : 50)));
    if (fills[a]) fills[a].style.transform = `scaleX(${(v / 100).toFixed(3)})`;
    const iv = Math.round(v);
    if (force || PLAYER.lastAxisInt[a] !== iv) {
      PLAYER.lastAxisInt[a] = iv;
      if (valEls[a]) valEls[a].textContent = iv;
    }
  }
}
const _dedicatedPlayerSync = createVideoOsrSync("player-video", "player-osr-sync", "dedicated-player", {
  getOffsetMs: () => PLAYER.offsetMs,
  onSample: vals => _playerUpdateAxesUI(vals),
  onAxesLoaded: axes => {
    const b = $("#player-script-badge");
    const strip = $("#player-axes-strip");
    const winStrip = $("#player-win-axes");
    const present = new Set((axes || []).map(a => (a.axis || "").toUpperCase()).filter(ax => OSR_AXES.includes(ax)));
    PLAYER.visibleAxes = present;
    PLAYER.lastAxisInt = {};
    if (strip) strip.classList.toggle("has-axes", present.size > 0);
    if (winStrip) winStrip.classList.toggle("has-axes", present.size > 0);
    for (const a of OSR_AXES) {
      const disp = present.has(a) ? "" : "none";
      if (PLAYER.barBoxes[a]) PLAYER.barBoxes[a].style.display = disp;
      if (PLAYER.winBoxes[a]) PLAYER.winBoxes[a].style.display = disp;
    }
    if (!b) return;
    if (present.size) {
      b.textContent = `${present.size} 轴脚本`;
      b.className = "badge done";
    } else {
      b.textContent = "无脚本";
      b.className = "badge dim";
    }
  }
});

function _playerSyncCats() {
  const sel = $("#player-cat");
  if (!sel) return;
  const prev = sel.value;
  sel.innerHTML = '<option value="">全部分类</option>' + (st.cats || []).map(c => `<option value="${c.id}">${esc(c.name)}</option>`).join("");
  if (prev && [...sel.options].some(o => o.value === prev)) sel.value = prev;
}

function _playerUpdateGroupBar() {
  const bar = $("#player-group-bar");
  const lbl = $("#player-group-label");
  if (!bar || !lbl) return;
  if (PLAYER.groupFilter) {
    const gf = PLAYER.groupFilter;
    const colKey = gf.type === "music" ? "music_group" : "dance_group";
    const colName = gf.type === "music" ? "music_name" : "dance_name";
    const freshVid = (st.videos || []).find(v => v[colKey] === gf.key && v[colName]);
    if (freshVid && freshVid[colName]) gf.name = freshVid[colName];
    const kind = gf.type === "music" ? "音频分组" : "动作分组";
    const text = `${kind}：${gf.name}`;
    lbl.textContent = text;
    lbl.title = text;
    bar.style.display = "flex";
  } else {
    bar.style.display = "none";
  }
}

function playerRebuildList() {
  _playerSyncCats();
  _playerUpdateGroupBar();
  const q = ($("#player-search")?.value || "").trim().toLowerCase();
  const sortBy = $("#player-sort")?.value || "import_desc";
  const catId = $("#player-cat")?.value ? Number($("#player-cat").value) : null;
  const onlyFs = !!$("#player-only-fs")?.checked;
  const gf = PLAYER.groupFilter;

  let list = (st.videos || []).filter(v => {
    if (gf) {
      const gval = gf.type === "music" ? v.music_group : v.dance_group;
      if (gval !== gf.key) return false;
    }
    if (q && !(v.name || "").toLowerCase().includes(q)) return false;
    if (catId != null && !(v.cats || []).includes(catId)) return false;
    if (onlyFs && !(v.funscript_count > 0)) return false;
    return true;
  });

  if (sortBy === "import_desc") {
    list.sort((a, b) => (b.id - a.id));
  } else if (sortBy === "import_asc") {
    list.sort((a, b) => (a.id - b.id));
  } else if (sortBy === "name_asc") {
    list.sort((a, b) => (a.name || "").localeCompare(b.name || "", "zh-CN"));
  }

  PLAYER.items = list;
  PLAYER.curIdx = PLAYER.curId != null ? list.findIndex(v => v.id === PLAYER.curId) : -1;
  PLAYER.vStart = -1;
  PLAYER.vEnd = -1;
  PLAYER.vCols = 0;

  const cntEl = $("#player-list-count");
  if (cntEl) cntEl.textContent = `共 ${list.length} 个`;
  const box = $("#player-list");
  if (!box) return;
  if (!list.length) {
    box.innerHTML = '<div class="muted" style="padding:18px;text-align:center;font-size:12px">没有符合条件的视频</div>';
    _playerUpdateHeader();
    return;
  }
  box.innerHTML = '<div class="pl-spacer" id="player-list-spacer"><div class="pl-win" id="player-list-win"></div></div>';
  _playerRenderWindow(true);
  _playerUpdateHeader();
}

function _playerCalcCols(box) {
  if (PLAYER.drawerState !== "wide") return 1;
  const w = Math.max(0, (box ? box.clientWidth : 540) - 12);
  return Math.max(2, Math.floor((w + 6) / 256));
}

function _playerRenderWindow(force) {
  const box = $("#player-list");
  if (!box || PLAYER.drawerState === "collapsed" || !PLAYER.items.length) return;
  const spacer = $("#player-list-spacer");
  const win = $("#player-list-win");
  if (!spacer || !win) return;

  const cols = _playerCalcCols(box);
  const totalRows = Math.ceil(PLAYER.items.length / cols);
  spacer.style.height = (totalRows * PL_ROW_H) + "px";

  const viewH = box.clientHeight || 600;
  const scrollTop = box.scrollTop || 0;
  const startRow = Math.max(0, Math.floor(scrollTop / PL_ROW_H) - PL_OVERSCAN);
  const endRow = Math.min(totalRows, Math.ceil((scrollTop + viewH) / PL_ROW_H) + PL_OVERSCAN);
  const startIdx = startRow * cols;
  const endIdx = Math.min(PLAYER.items.length, endRow * cols);

  if (!force && startIdx === PLAYER.vStart && endIdx === PLAYER.vEnd && cols === PLAYER.vCols) return;
  PLAYER.vStart = startIdx;
  PLAYER.vEnd = endIdx;
  PLAYER.vCols = cols;

  win.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
  win.style.transform = `translate3d(0, ${startRow * PL_ROW_H}px, 0)`;

  const parts = [];
  for (let i = startIdx; i < endIdx; i++) {
    const v = PLAYER.items[i];
    const active = v.id === PLAYER.curId ? " active" : "";
    const dur = _fmtVidTime(v.duration || 0);
    const fsTag = v.funscript_count > 0 ? `<span class="pl-fs">${v.funscript_count}轴</span>` : `<span>无脚本</span>`;
    const dt = fmtDateTime(v.created_at, true);
    parts.push(`<div class="pl-item${active}" data-idx="${i}" data-vid="${v.id}">
      <span class="pl-idx">${i + 1}</span>
      <img class="pl-thumb" src="${mediaThumbUrl(v)}" onerror="this.onerror=null;this.src='/api/thumb/${v.id}'" loading="lazy" decoding="async" alt="">
      <div class="pl-info">
        <div class="pl-name" title="${esc(v.name)}">${esc(v.name)}</div>
        <div class="pl-meta"><span>${dur}</span>${fsTag}${dt ? `<span>${esc(dt)}</span>` : ""}</div>
      </div>
    </div>`);
  }
  win.innerHTML = parts.join("");
}

function _playerScheduleWindow(force) {
  if (force) PLAYER.vForce = true;
  if (PLAYER.vRaf) return;
  PLAYER.vRaf = requestAnimationFrame(() => {
    PLAYER.vRaf = null;
    const f = PLAYER.vForce;
    PLAYER.vForce = false;
    _playerRenderWindow(f);
  });
}

function _playerUpdateHeader() {
  const total = PLAYER.items.length;
  const pos = PLAYER.curIdx >= 0 ? (PLAYER.curIdx + 1) : 0;
  const badge = $("#player-pos-badge");
  if (badge) badge.textContent = `${pos} / ${total}`;
  const cur = PLAYER.curIdx >= 0 ? PLAYER.items[PLAYER.curIdx] : (PLAYER.curId != null ? st.videoMap.get(PLAYER.curId) : null);
  const titleEl = $("#player-title");
  if (titleEl) {
    titleEl.textContent = cur ? cur.name : "未选择视频";
    titleEl.title = cur ? cur.name : "";
  }
}

function _playerHighlightCurrent(scrollIntoView) {
  const box = $("#player-list");
  if (!box) return;
  if (scrollIntoView && PLAYER.curIdx >= 0 && PLAYER.drawerState !== "collapsed") {
    const cols = _playerCalcCols(box);
    const row = Math.floor(PLAYER.curIdx / cols);
    const top = row * PL_ROW_H;
    const viewH = box.clientHeight || 600;
    if (top < box.scrollTop || top + PL_ROW_H > box.scrollTop + viewH) {
      box.scrollTop = Math.max(0, top - Math.floor((viewH - PL_ROW_H) / 2));
    }
    _playerRenderWindow(false);
  }
  box.querySelectorAll(".pl-item.active").forEach(el => el.classList.remove("active"));
  if (PLAYER.curId == null) return;
  const item = box.querySelector(`.pl-item[data-vid="${PLAYER.curId}"]`);
  if (item) item.classList.add("active");
}

function playerLoadIndex(idx, autoplay) {
  if (!PLAYER.items.length) {
    PLAYER.curId = null;
    PLAYER.curIdx = -1;
    const v = $("#player-video");
    if (v) { v.pause(); v.removeAttribute("src"); v.load(); }
    if ($("#player-empty")) $("#player-empty").style.display = "";
    _dedicatedPlayerSync.stop();
    _playerUpdateHeader();
    return;
  }
  const safeIdx = ((idx % PLAYER.items.length) + PLAYER.items.length) % PLAYER.items.length;
  const item = PLAYER.items[safeIdx];
  PLAYER.curIdx = safeIdx;
  PLAYER.curId = item.id;
  if ($("#player-empty")) $("#player-empty").style.display = "none";
  const v = $("#player-video");
  if (v) {
    setVideoSrc(v, item);
    const spd = parseFloat($("#player-speed")?.value || "1") || 1;
    try { v.playbackRate = spd; } catch (e) {}
    if (autoplay) v.play().catch(() => {});
  }
  _dedicatedPlayerSync.load(item.id);
  _playerUpdateHeader();
  _playerHighlightCurrent(true);
  // 后台预热下一集脚本到服务端 LRU 缓存，切下一集零等待
  if (PLAYER.items.length > 1) {
    const nextItem = PLAYER.items[(safeIdx + 1) % PLAYER.items.length];
    if (nextItem && nextItem.funscript_count > 0) {
      fetch("/api/funscript/" + nextItem.id).catch(() => {});
    }
  }
}

function playerStep(delta) {
  if (!PLAYER.items.length) return;
  const mode = $("#player-mode")?.value || "seq";
  if (mode === "shuffle" && PLAYER.items.length > 1) {
    let next = Math.floor(Math.random() * PLAYER.items.length);
    if (next === PLAYER.curIdx) next = (next + 1) % PLAYER.items.length;
    playerLoadIndex(next, true);
    return;
  }
  const base = PLAYER.curIdx >= 0 ? PLAYER.curIdx : 0;
  playerLoadIndex(base + delta, true);
}

function playerEnsureReady(opts, reloadScript) {
  const o = opts || {};
  const hasGroup = !!(o.groupFilter && o.groupFilter.type != null && o.groupFilter.key != null);
  if (hasGroup) {
    PLAYER.groupFilter = o.groupFilter;
    if ($("#player-search")) $("#player-search").value = "";
    if ($("#player-cat")) $("#player-cat").value = "";
    if ($("#player-only-fs")) $("#player-only-fs").checked = false;
  }
  playerRebuildList();
  if (hasGroup) {
    playerLoadIndex(0, !!o.autoplay);
    return;
  }
  if (o.videoId != null) {
    const idx = PLAYER.items.findIndex(v => v.id === o.videoId);
    if (idx >= 0) { playerLoadIndex(idx, !!o.autoplay); return; }
  }
  if (PLAYER.curId == null && PLAYER.items.length) {
    playerLoadIndex(0, !!o.autoplay);
  } else if (PLAYER.curId != null) {
    if (reloadScript) _dedicatedPlayerSync.load(PLAYER.curId);
    _playerHighlightCurrent(false);
    if (o.autoplay) { const v = $("#player-video"); if (v) v.play().catch(() => {}); }
  }
}

(function bindPlayerEvents() {
  const v = $("#player-video");
  const playBtn = $("#player-playpause");
  const syncPlayBtn = () => {
    if (!playBtn || !v) return;
    playBtn.textContent = (v.paused || v.ended) ? "▶ 播放" : "⏸ 暂停";
  };
  if (v) {
    v.addEventListener("play", syncPlayBtn);
    v.addEventListener("pause", syncPlayBtn);
    v.addEventListener("ended", () => {
      syncPlayBtn();
      const mode = $("#player-mode")?.value || "seq";
      if (!PLAYER.items.length) return;
      if (mode === "loop-one") {
        v.currentTime = 0;
        v.play().catch(() => {});
      } else if (mode === "seq") {
        playerLoadIndex((PLAYER.curIdx >= 0 ? PLAYER.curIdx : 0) + 1, true);
      } else if (mode === "shuffle") {
        playerStep(1);
      }
    });
  }
  $("#player-playpause")?.addEventListener("click", () => _toggleVidEl($("#player-video")));
  $("#player-prev")?.addEventListener("click", () => playerStep(-1));
  $("#player-next")?.addEventListener("click", () => playerStep(1));
  $("#player-list")?.addEventListener("scroll", () => _playerScheduleWindow(false), { passive: true });
  $("#player-list")?.addEventListener("click", e => {
    const row = e.target.closest(".pl-item");
    if (!row) return;
    const idx = Number(row.dataset.idx);
    if (Number.isFinite(idx)) playerLoadIndex(idx, true);
  });
  let _plSearchTimer = null;
  $("#player-search")?.addEventListener("input", () => {
    if (_plSearchTimer) clearTimeout(_plSearchTimer);
    _plSearchTimer = setTimeout(playerRebuildList, 120);
  });
  $("#player-sort")?.addEventListener("change", playerRebuildList);
  $("#player-cat")?.addEventListener("change", playerRebuildList);
  $("#player-only-fs")?.addEventListener("change", playerRebuildList);
  $("#player-group-clear")?.addEventListener("click", () => {
    PLAYER.groupFilter = null;
    playerRebuildList();
  });
  $("#player-locate")?.addEventListener("click", () => _playerHighlightCurrent(true));
  const _drawerOrder = ["collapsed", "normal", "wide"];
  function setPlayerDrawerState(nextState) {
    const state = _drawerOrder.includes(nextState) ? nextState : "normal";
    PLAYER.drawerState = state;
    const lay = $("#player-layout");
    if (lay) {
      lay.classList.toggle("drawer-wide", state === "wide");
      lay.classList.toggle("drawer-collapsed", state === "collapsed");
    }
    const leftBtn = $("#player-drawer-left");
    const rightBtn = $("#player-drawer-right");
    if (leftBtn) {
      leftBtn.disabled = (state === "wide");
      leftBtn.title = state === "collapsed" ? "打开播放列表（标准）" : (state === "normal" ? "继续向左展开播放列表" : "已展开到最大");
    }
    if (rightBtn) {
      rightBtn.disabled = (state === "collapsed");
      rightBtn.title = state === "wide" ? "还原为标准侧边列表" : (state === "normal" ? "向右完全收起播放列表" : "已收起");
    }
    const openBtn = $("#player-open-drawer-btn");
    if (openBtn) openBtn.style.display = (state === "collapsed") ? "" : "none";
    document.querySelectorAll("#player-drawer-seg button[data-dstate]").forEach(b => {
      b.classList.toggle("on", b.dataset.dstate === state);
    });
    if (state !== "collapsed") {
      _playerScheduleWindow(true);
    }
  }
  $("#player-open-drawer-btn")?.addEventListener("click", () => setPlayerDrawerState("normal"));
  $("#player-drawer-left")?.addEventListener("click", () => {
    const cur = _drawerOrder.indexOf(PLAYER.drawerState || "normal");
    setPlayerDrawerState(_drawerOrder[Math.min(_drawerOrder.length - 1, cur + 1)]);
  });
  $("#player-drawer-right")?.addEventListener("click", () => {
    const cur = _drawerOrder.indexOf(PLAYER.drawerState || "normal");
    setPlayerDrawerState(_drawerOrder[Math.max(0, cur - 1)]);
  });
  $("#player-drawer-seg")?.addEventListener("click", e => {
    const b = e.target.closest("button[data-dstate]");
    if (b) setPlayerDrawerState(b.dataset.dstate);
  });
  setPlayerDrawerState("normal");
  $("#player-offset")?.addEventListener("input", e => {
    PLAYER.offsetMs = parseInt(e.target.value, 10) || 0;
    const el = $("#player-offset-val");
    if (el) el.textContent = (PLAYER.offsetMs >= 0 ? "+" : "") + PLAYER.offsetMs + "ms";
  });
  $("#player-osr-link")?.addEventListener("click", () => switchView("osr"));
  $("#player-osr-center")?.addEventListener("click", async () => {
    const s = await post("/api/osr/center", { duration_ms: 450 }).catch(() => null);
    if (s) OSR_BRIDGE.applyStatus(s);
  });
  $("#player-osr-estop")?.addEventListener("click", () => OSR_BRIDGE.estop());
  $("#player-edit-script")?.addEventListener("click", () => {
    if (PLAYER.curId == null) return;
    loadFunscriptTool(PLAYER.curId);
    switchView("funscript", { skipLoad: true });
  });
})();

// ---- 播放器底部滑入显示 / 移出隐藏控制坞（同时赋能「播放」与「外部播放」） ----
function setupHoverPlayerDock(prefix) {
  const stage = document.getElementById(prefix + "-stage");
  const v = document.getElementById(prefix + "-video");
  const foot = document.getElementById(prefix + "-foot");
  const track = document.getElementById(prefix + "-seek-track");
  const fill = document.getElementById(prefix + "-seek-fill");
  const thumb = document.getElementById(prefix + "-seek-thumb");
  const tip = document.getElementById(prefix + "-seek-tip");
  const curEl = document.getElementById(prefix + "-time-cur");
  const durEl = document.getElementById(prefix + "-time-dur");
  const muteBtn = document.getElementById(prefix + "-mute");
  const volSlider = document.getElementById(prefix + "-vol");
  const fsBtn = document.getElementById(prefix + "-fs-btn");
  if (!stage || !v || !foot) return;

  let draggingSeek = false;
  let draggingControl = false;
  let selectOpen = false;
  let pointerInHotZone = false;

  const setDockOpen = open => {
    const was = stage.classList.contains("dock-open");
    stage.classList.toggle("dock-open", !!open);
    if (open && !was && document.fullscreenElement === stage) {
      if (prefix === "player" && typeof PLAYER !== "undefined" && PLAYER.lastVals) _playerUpdateAxesUI(PLAYER.lastVals, true);
      if (prefix === "extplayer" && typeof EXT_PLAYER !== "undefined" && EXT_PLAYER.lastVals) _extPlayerUpdateAxesUI(EXT_PLAYER.lastVals, true);
    }
  };
  const checkInHotZone = (clientY, target) => {
    if (foot.contains(target)) return true;
    const rect = stage.getBoundingClientRect();
    const footH = Math.max(88, foot.offsetHeight + 28);
    return (rect.bottom - clientY) <= footH && clientY <= rect.bottom + 4;
  };
  const refreshDockState = () => {
    setDockOpen(pointerInHotZone || draggingSeek || draggingControl || selectOpen);
  };

  stage.addEventListener("mousemove", e => {
    pointerInHotZone = checkInHotZone(e.clientY, e.target);
    refreshDockState();
  });
  stage.addEventListener("mouseleave", () => {
    pointerInHotZone = false;
    refreshDockState();
  });
  foot.addEventListener("mouseenter", () => {
    pointerInHotZone = true;
    refreshDockState();
  });
  foot.addEventListener("pointerdown", () => {
    draggingControl = true;
    refreshDockState();
  });
  window.addEventListener("pointerup", () => {
    if (draggingControl) {
      draggingControl = false;
      refreshDockState();
    }
  });
  foot.querySelectorAll("select").forEach(sel => {
    sel.addEventListener("focus", () => { selectOpen = true; refreshDockState(); });
    sel.addEventListener("blur", () => { selectOpen = false; refreshDockState(); });
    sel.addEventListener("change", () => { selectOpen = false; refreshDockState(); });
  });

  // 单击视频画面切换播放/暂停，双击切换全屏
  v.addEventListener("click", () => _toggleVidEl(v));
  v.addEventListener("dblclick", () => {
    if (document.fullscreenElement === stage) document.exitFullscreen?.().catch(() => {});
    else stage.requestFullscreen?.().catch(() => {});
  });
  if (fsBtn) {
    fsBtn.addEventListener("click", () => {
      if (document.fullscreenElement === stage) document.exitFullscreen?.().catch(() => {});
      else stage.requestFullscreen?.().catch(() => {});
    });
  }
  document.addEventListener("fullscreenchange", () => {
    pointerInHotZone = false;
    draggingControl = false;
    refreshDockState();
  });

  // 进度条同步与拖拽
  const renderProgress = (overrideSec) => {
    const dur = (isFinite(v.duration) && v.duration > 0) ? v.duration : 0;
    const cur = (overrideSec != null) ? overrideSec : (v.currentTime || 0);
    const pct = dur > 0 ? Math.max(0, Math.min(100, (cur / dur) * 100)) : 0;
    if (fill) fill.style.width = pct.toFixed(2) + "%";
    if (thumb) thumb.style.left = pct.toFixed(2) + "%";
    if (curEl) curEl.textContent = _fmtVidTime(cur);
    if (durEl) durEl.textContent = _fmtVidTime(dur);
  };
  const ratioAtClientX = clientX => {
    if (!track) return 0;
    const r = track.getBoundingClientRect();
    return Math.max(0, Math.min(1, (clientX - r.left) / Math.max(1, r.width)));
  };
  const seekToClientX = (clientX, commit) => {
    const dur = (isFinite(v.duration) && v.duration > 0) ? v.duration : 0;
    const ratio = ratioAtClientX(clientX);
    const sec = ratio * dur;
    if (tip) {
      tip.textContent = _fmtVidTime(sec);
      tip.style.left = (ratio * 100).toFixed(2) + "%";
      tip.classList.add("show");
    }
    if (commit && dur > 0) {
      v.currentTime = sec;
      renderProgress(sec);
    }
  };
  if (track) {
    track.addEventListener("pointerdown", e => {
      e.preventDefault();
      draggingSeek = true;
      track.classList.add("dragging");
      try { track.setPointerCapture(e.pointerId); } catch (err) {}
      seekToClientX(e.clientX, true);
      refreshDockState();
    });
    track.addEventListener("pointermove", e => {
      seekToClientX(e.clientX, draggingSeek);
    });
    const endSeek = e => {
      if (!draggingSeek) return;
      draggingSeek = false;
      track.classList.remove("dragging");
      if (e && e.pointerId != null) { try { track.releasePointerCapture(e.pointerId); } catch (err) {} }
      refreshDockState();
    };
    track.addEventListener("pointerup", endSeek);
    track.addEventListener("pointercancel", endSeek);
    track.addEventListener("mouseleave", () => {
      if (!draggingSeek && tip) tip.classList.remove("show");
    });
  }
  ["loadedmetadata", "durationchange", "timeupdate", "seeked", "emptied", "ended"].forEach(ev => {
    v.addEventListener(ev, () => { if (!draggingSeek) renderProgress(); });
  });

  // 静音与音量同步
  let lastNonZeroVol = 1;
  const syncVolUI = () => {
    const vol = v.muted ? 0 : (isFinite(v.volume) ? v.volume : 1);
    if (volSlider) volSlider.value = String(vol);
    if (muteBtn) muteBtn.textContent = (vol <= 0.001) ? "🔇" : (vol < 0.5 ? "🔉" : "🔊");
  };
  if (volSlider) {
    volSlider.addEventListener("input", e => {
      const nv = Math.max(0, Math.min(1, parseFloat(e.target.value) || 0));
      v.volume = nv;
      v.muted = (nv <= 0.001);
      if (nv > 0.02) lastNonZeroVol = nv;
      syncVolUI();
    });
  }
  if (muteBtn) {
    muteBtn.addEventListener("click", () => {
      if (v.muted || v.volume <= 0.001) {
        v.muted = false;
        v.volume = lastNonZeroVol > 0.05 ? lastNonZeroVol : 1;
      } else {
        lastNonZeroVol = v.volume;
        v.muted = true;
      }
      syncVolUI();
    });
  }
  v.addEventListener("volumechange", syncVolUI);
  syncVolUI();
  renderProgress();
}
setupHoverPlayerDock("player");
setupHoverPlayerDock("extplayer");

// ---- 外部播放页（纯磁盘轻量播放列表：不入库、不提取、支持移入当前目录回收站/直接删除原文件） ----
const EXT_PL_STORAGE_KEY = "dc_ext_playlist_v1";
const EXT_PLAYER = {
  allItems: [],      // 全部已添加外部条目（按添加顺序）
  items: [],         // 筛选/排序后的展示列表
  curPath: null,     // 当前正在播放的视频规范路径
  curIdx: -1,
  offsetMs: 0,
  drawerState: "normal",
  inited: false,
  busyDelete: false,
  visibleAxes: new Set(),
  lastAxisInt: {},
  barBoxes: {},
  barFills: {},
  barVals: {},
  winBoxes: {},
  winFills: {},
  winVals: {},
  lastVals: null,
};

(function initExtPlayerAxisStrip() {
  const colors = { L0:"#5b8cff", L1:"#4bd08a", L2:"#ffb454", R0:"#c084fc", R1:"#38bdf8", R2:"#fb7185" };
  const buildInto = (strip, pfx, boxes, fills, vals) => {
    if (!strip) return;
    strip.innerHTML = OSR_AXES.map(a => `
      <div class="p-ax" id="${pfx}-ax-box-${a}" style="display:none">
        <div class="p-ax-top"><span>${OSR_AXIS_LABELS[a]}</span><span id="${pfx}-ax-v-${a}">50</span></div>
        <div class="p-ax-bar"><div class="p-ax-fill" id="${pfx}-ax-f-${a}" style="background:${colors[a]};transform:scaleX(0.5)"></div></div>
      </div>`).join("");
    OSR_AXES.forEach(a => {
      boxes[a] = $("#" + pfx + "-ax-box-" + a);
      fills[a] = $("#" + pfx + "-ax-f-" + a);
      vals[a] = $("#" + pfx + "-ax-v-" + a);
    });
  };
  buildInto($("#extplayer-axes-strip"), "ep", EXT_PLAYER.barBoxes, EXT_PLAYER.barFills, EXT_PLAYER.barVals);
  buildInto($("#extplayer-win-axes"), "epw", EXT_PLAYER.winBoxes, EXT_PLAYER.winFills, EXT_PLAYER.winVals);
})();

function _extPlayerUpdateAxesUI(vals, force) {
  EXT_PLAYER.lastVals = vals;
  if (!EXT_PLAYER.visibleAxes.size || !vals) return;
  const stage = $("#extplayer-stage");
  const isFs = !!(stage && document.fullscreenElement === stage);
  // 严格按当前可见态单路写入：全屏仅在底部控制坞展开时写全屏条，窗口态仅写窗口条，绝不双倍写 DOM
  if (isFs && !stage.classList.contains("dock-open")) return;
  if (!isFs && document.fullscreenElement) return;
  const fills = isFs ? EXT_PLAYER.barFills : EXT_PLAYER.winFills;
  const valEls = isFs ? EXT_PLAYER.barVals : EXT_PLAYER.winVals;
  const cacheKey = isFs ? "fs" : "win";
  if (EXT_PLAYER._lastAxisMode !== cacheKey) { EXT_PLAYER._lastAxisMode = cacheKey; EXT_PLAYER.lastAxisInt = {}; }
  for (const a of EXT_PLAYER.visibleAxes) {
    const v = Math.max(0, Math.min(100, Number(vals[a] != null ? vals[a] : 50)));
    if (fills[a]) fills[a].style.transform = `scaleX(${(v / 100).toFixed(3)})`;
    const iv = Math.round(v);
    if (force || EXT_PLAYER.lastAxisInt[a] !== iv) {
      EXT_PLAYER.lastAxisInt[a] = iv;
      if (valEls[a]) valEls[a].textContent = iv;
    }
  }
}

const _extPlayerSync = createVideoOsrSync("extplayer-video", "extplayer-osr-sync", "ext-player", {
  getOffsetMs: () => EXT_PLAYER.offsetMs,
  onSample: vals => _extPlayerUpdateAxesUI(vals),
  onAxesLoaded: axes => {
    const b = $("#extplayer-script-badge");
    const strip = $("#extplayer-axes-strip");
    const winStrip = $("#extplayer-win-axes");
    const present = new Set((axes || []).map(a => (a.axis || "").toUpperCase()).filter(ax => OSR_AXES.includes(ax)));
    EXT_PLAYER.visibleAxes = present;
    EXT_PLAYER.lastAxisInt = {};
    if (strip) strip.classList.toggle("has-axes", present.size > 0);
    if (winStrip) winStrip.classList.toggle("has-axes", present.size > 0);
    for (const a of OSR_AXES) {
      const disp = present.has(a) ? "" : "none";
      if (EXT_PLAYER.barBoxes[a]) EXT_PLAYER.barBoxes[a].style.display = disp;
      if (EXT_PLAYER.winBoxes[a]) EXT_PLAYER.winBoxes[a].style.display = disp;
    }
    if (!b) return;
    if (present.size) {
      b.textContent = `${present.size} 轴脚本`;
      b.className = "badge done";
    } else {
      b.textContent = "无脚本";
      b.className = "badge dim";
    }
  }
});

function _extNormPath(p) {
  return String(p || "").replace(/\//g, "\\").toLowerCase();
}
function _extFmtSize(bytes) {
  const b = Number(bytes || 0);
  if (b >= 1073741824) return (b / 1073741824).toFixed(2) + " GB";
  if (b >= 1048576) return (b / 1048576).toFixed(1) + " MB";
  if (b >= 1024) return (b / 1024).toFixed(0) + " KB";
  return b + " B";
}
function _extSavePaths() {
  try {
    const paths = EXT_PLAYER.allItems.map(x => x.path);
    localStorage.setItem(EXT_PL_STORAGE_KEY, JSON.stringify(paths));
  } catch (e) {}
}
function _extSetVideoSrc(videoEl, item) {
  if (!videoEl || !item) return;
  const fallback = "/api/ext_player/stream?path=" + encodeURIComponent(item.path);
  const url = (window._WV2_DIRECT_OK && item.direct_video) ? item.direct_video : fallback;
  videoEl.onerror = (url !== fallback)
    ? () => { videoEl.onerror = null; videoEl.src = fallback; }
    : null;
  videoEl.src = url;
}

function _extUpdateHeader() {
  const total = EXT_PLAYER.items.length;
  const pos = EXT_PLAYER.curIdx >= 0 ? (EXT_PLAYER.curIdx + 1) : 0;
  const badge = $("#extplayer-pos-badge");
  if (badge) badge.textContent = `${pos} / ${total}`;
  const cur = EXT_PLAYER.curIdx >= 0 ? EXT_PLAYER.items[EXT_PLAYER.curIdx] : null;
  const titleEl = $("#extplayer-title");
  if (titleEl) {
    titleEl.textContent = cur ? cur.name : "未选择外部视频";
    titleEl.title = cur ? cur.path : "";
  }
  const dis = !cur || EXT_PLAYER.busyDelete;
  ["extplayer-reveal", "extplayer-recycle", "extplayer-delete"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.disabled = dis;
  });
}

function extPlayerRebuildList() {
  const q = ($("#extplayer-search")?.value || "").trim().toLowerCase();
  const sortBy = $("#extplayer-sort")?.value || "add_order";
  const onlyFs = !!$("#extplayer-only-fs")?.checked;

  let list = EXT_PLAYER.allItems.filter(v => {
    if (q && !(v.name || "").toLowerCase().includes(q) && !(v.dir || "").toLowerCase().includes(q)) return false;
    if (onlyFs && !(v.funscript_count > 0)) return false;
    return true;
  });

  if (sortBy === "name_asc") {
    list = list.slice().sort((a, b) => (a.name || "").localeCompare(b.name || "", "zh-CN"));
  } else if (sortBy === "mtime_desc") {
    list = list.slice().sort((a, b) => (b.mtime || 0) - (a.mtime || 0));
  }

  EXT_PLAYER.items = list;
  EXT_PLAYER.curIdx = EXT_PLAYER.curPath ? list.findIndex(v => _extNormPath(v.path) === _extNormPath(EXT_PLAYER.curPath)) : -1;

  const cntEl = $("#extplayer-list-count");
  if (cntEl) cntEl.textContent = `共 ${list.length} 个`;
  const box = $("#extplayer-list");
  if (!box) return;
  if (!list.length) {
    box.innerHTML = `<div class="muted" style="padding:18px;text-align:center;font-size:12px">${EXT_PLAYER.allItems.length ? "没有符合筛选条件的视频" : "播放列表为空，请点击上方按钮添加文件夹或视频文件"}</div>`;
    _extUpdateHeader();
    return;
  }
  const cols = EXT_PLAYER.drawerState === "wide" ? Math.max(2, Math.floor((Math.max(540, box.clientWidth) - 12) / 260)) : 1;
  box.innerHTML = `<div style="display:grid;grid-template-columns:repeat(${cols}, minmax(0, 1fr));gap:6px">` + list.map((v, i) => {
    const active = EXT_PLAYER.curPath && _extNormPath(v.path) === _extNormPath(EXT_PLAYER.curPath) ? " active" : "";
    const fsTag = v.funscript_count > 0 ? `<span class="pl-fs">${(v.funscript_axes || []).length || v.funscript_count}轴</span>` : `<span>无脚本</span>`;
    return `<div class="pl-item${active}" data-idx="${i}" data-path="${esc(v.path)}">
      <span class="pl-idx">${i + 1}</span>
      <div class="pl-info">
        <div class="pl-name" title="${esc(v.path)}">${esc(v.name)}</div>
        <div class="pl-meta">${fsTag}<span>${esc(_extFmtSize(v.size))}</span><span title="${esc(v.dir)}">${esc(v.dir_name || "")}</span></div>
      </div>
      <button type="button" class="pl-rm-btn" data-rm="${esc(v.path)}" title="仅从播放列表移除（不删磁盘文件）">×</button>
    </div>`;
  }).join("") + `</div>`;
  _extUpdateHeader();
}

function _extHighlightCurrent(scrollIntoView) {
  const box = $("#extplayer-list");
  if (!box) return;
  box.querySelectorAll(".pl-item.active").forEach(el => el.classList.remove("active"));
  if (EXT_PLAYER.curIdx < 0) return;
  const item = box.querySelector(`.pl-item[data-idx="${EXT_PLAYER.curIdx}"]`);
  if (item) {
    item.classList.add("active");
    if (scrollIntoView && EXT_PLAYER.drawerState !== "collapsed") {
      item.scrollIntoView({ block: "nearest" });
    }
  }
}

function extPlayerLoadIndex(idx, autoplay) {
  const v = $("#extplayer-video");
  if (!EXT_PLAYER.items.length) {
    EXT_PLAYER.curPath = null;
    EXT_PLAYER.curIdx = -1;
    if (v) { v.pause(); v.removeAttribute("src"); v.load(); }
    if ($("#extplayer-empty")) $("#extplayer-empty").style.display = "flex";
    _extPlayerSync.stop();
    _extUpdateHeader();
    return;
  }
  const safeIdx = ((idx % EXT_PLAYER.items.length) + EXT_PLAYER.items.length) % EXT_PLAYER.items.length;
  const item = EXT_PLAYER.items[safeIdx];
  EXT_PLAYER.curIdx = safeIdx;
  EXT_PLAYER.curPath = item.path;
  if ($("#extplayer-empty")) $("#extplayer-empty").style.display = "none";
  if (v) {
    _extSetVideoSrc(v, item);
    const spd = parseFloat($("#extplayer-speed")?.value || "1") || 1;
    try { v.playbackRate = spd; } catch (e) {}
    if (autoplay) v.play().catch(() => {});
  }
  _extPlayerSync.loadByPath(item.path);
  _extUpdateHeader();
  _extHighlightCurrent(true);
}

function extPlayerStep(delta) {
  if (!EXT_PLAYER.items.length) return;
  const mode = $("#extplayer-mode")?.value || "seq";
  if (mode === "shuffle" && EXT_PLAYER.items.length > 1) {
    let next = Math.floor(Math.random() * EXT_PLAYER.items.length);
    if (next === EXT_PLAYER.curIdx) next = (next + 1) % EXT_PLAYER.items.length;
    extPlayerLoadIndex(next, true);
    return;
  }
  const base = EXT_PLAYER.curIdx >= 0 ? EXT_PLAYER.curIdx : 0;
  extPlayerLoadIndex(base + delta, true);
}

async function extPlayerScanAndAdd(paths, opts) {
  const o = opts || {};
  if (!paths || !paths.length) return;
  const recursive = o.recursive != null ? !!o.recursive : !!$("#extplayer-recursive")?.checked;
  try {
    const r = await post("/api/ext_player/scan", { paths, recursive });
    if (!r || !r.ok) {
      if (!o.silent) toast((r && r.error) || "扫描失败", "err");
      return;
    }
    const existing = new Set(EXT_PLAYER.allItems.map(x => _extNormPath(x.path)));
    let added = 0;
    for (const it of (r.items || [])) {
      const k = _extNormPath(it.path);
      if (!existing.has(k)) {
        existing.add(k);
        EXT_PLAYER.allItems.push(it);
        added++;
      }
    }
    _extSavePaths();
    const wasEmpty = !EXT_PLAYER.curPath;
    extPlayerRebuildList();
    if (wasEmpty && EXT_PLAYER.items.length) {
      extPlayerLoadIndex(0, !!o.autoplayIfEmpty);
    }
    if (!o.silent) {
      if (added > 0) toast(`已添加 ${added} 个外部视频到播放列表`, "ok");
      else if ((r.items || []).length > 0) toast("所选视频已在播放列表中", "info");
      else toast("未找到可播放的视频文件", "warn");
    }
  } catch (e) {
    if (!o.silent) toast("添加外部视频失败：" + (e.message || e), "err");
  }
}

async function extPlayerEnterView() {
  if (!EXT_PLAYER.inited) {
    EXT_PLAYER.inited = true;
    try {
      const raw = localStorage.getItem(EXT_PL_STORAGE_KEY);
      const saved = raw ? JSON.parse(raw) : [];
      if (Array.isArray(saved) && saved.length) {
        await extPlayerScanAndAdd(saved, { recursive: false, silent: true, autoplayIfEmpty: false });
      }
    } catch (e) {}
  }
  extPlayerRebuildList();
}

async function extPlayerDeleteCurrent(mode) {
  if (EXT_PLAYER.busyDelete) return;
  const cur = EXT_PLAYER.curIdx >= 0 ? EXT_PLAYER.items[EXT_PLAYER.curIdx] : null;
  if (!cur) return;
  const scriptCount = cur.funscript_count || 0;
  const scriptHint = scriptCount > 0 ? `（含 ${scriptCount} 个伴生脚本文件）` : "";
  if (mode === "delete") {
    const ok = confirm(`确定【永久直接删除】以下原文件吗？此操作不可恢复！\n\n视频：${cur.name}${scriptHint}\n路径：${cur.path}`);
    if (!ok) return;
  }
  EXT_PLAYER.busyDelete = true;
  _extUpdateHeader();

  const v = $("#extplayer-video");
  const wasPlaying = !!(v && !v.paused && !v.ended);
  const oldIdx = EXT_PLAYER.curIdx;
  const targetPath = cur.path;

  // 先停止 OSR 联动并彻底卸载 <video> 释放 Windows 文件占用锁
  _extPlayerSync.stop();
  if (v) {
    try { v.pause(); v.removeAttribute("src"); v.load(); } catch (e) {}
  }
  await new Promise(r => setTimeout(r, 150));

  try {
    const res = await post("/api/ext_player/delete", { path: targetPath, mode, include_scripts: true });
    if (!res || !res.ok) {
      throw new Error((res && res.error) || "操作失败");
    }
    const normT = _extNormPath(targetPath);
    EXT_PLAYER.allItems = EXT_PLAYER.allItems.filter(x => _extNormPath(x.path) !== normT);
    EXT_PLAYER.curPath = null;
    _extSavePaths();
    extPlayerRebuildList();
    if (EXT_PLAYER.items.length) {
      const nextIdx = Math.min(oldIdx, EXT_PLAYER.items.length - 1);
      extPlayerLoadIndex(Math.max(0, nextIdx), wasPlaying);
    } else {
      extPlayerLoadIndex(-1, false);
    }
    if (mode === "recycle") {
      toast(`已移入回收站：${res.recycle_dir}（共 ${res.count || 1} 个文件）`, "ok");
    } else {
      toast(`已直接删除原文件（共 ${res.count || 1} 个文件）`, "ok");
    }
  } catch (e) {
    toast((mode === "recycle" ? "移入回收站失败：" : "直接删除失败：") + (e.message || e), "err");
    // 失败时恢复加载当前视频
    if (EXT_PLAYER.items.length && oldIdx >= 0 && oldIdx < EXT_PLAYER.items.length) {
      extPlayerLoadIndex(oldIdx, false);
    }
  } finally {
    EXT_PLAYER.busyDelete = false;
    _extUpdateHeader();
  }
}

(function bindExtPlayerEvents() {
  const v = $("#extplayer-video");
  const playBtn = $("#extplayer-playpause");
  const syncPlayBtn = () => {
    if (!playBtn || !v) return;
    playBtn.textContent = (v.paused || v.ended) ? "▶ 播放" : "⏸ 暂停";
  };
  if (v) {
    v.addEventListener("play", syncPlayBtn);
    v.addEventListener("pause", syncPlayBtn);
    v.addEventListener("ended", () => {
      syncPlayBtn();
      const mode = $("#extplayer-mode")?.value || "seq";
      if (!EXT_PLAYER.items.length) return;
      if (mode === "loop-one") {
        v.currentTime = 0;
        v.play().catch(() => {});
      } else if (mode === "seq") {
        extPlayerLoadIndex((EXT_PLAYER.curIdx >= 0 ? EXT_PLAYER.curIdx : 0) + 1, true);
      } else if (mode === "shuffle") {
        extPlayerStep(1);
      }
    });
  }
  $("#extplayer-playpause")?.addEventListener("click", () => _toggleVidEl($("#extplayer-video")));
  $("#extplayer-prev")?.addEventListener("click", () => extPlayerStep(-1));
  $("#extplayer-next")?.addEventListener("click", () => extPlayerStep(1));

  $("#extplayer-add-folder")?.addEventListener("click", async () => {
    let picked = null;
    try {
      picked = await post("/api/pick_folder", {});
    } catch (e) {
      toast("打开文件夹选择框失败：" + (e.message || e), "err");
      return;
    }
    if (picked && picked.ok && picked.path) {
      await extPlayerScanAndAdd([picked.path], { autoplayIfEmpty: true });
      return;
    }
    const err = String((picked && picked.error) || "");
    if (!err || err.includes("已取消")) return;
    if (err.includes("浏览器模式")) {
      const manual = prompt("请输入要添加到外部播放列表的文件夹路径：");
      if (manual && manual.trim()) await extPlayerScanAndAdd([manual.trim()], { autoplayIfEmpty: true });
    } else {
      toast(err, "err");
    }
  });
  $("#extplayer-add-files")?.addEventListener("click", async () => {
    let picked = null;
    try {
      picked = await post("/api/pick_files", { kind: "video" });
    } catch (e) {
      toast("打开文件选择框失败：" + (e.message || e), "err");
      return;
    }
    if (picked && picked.ok && picked.paths && picked.paths.length) {
      await extPlayerScanAndAdd(picked.paths, { recursive: false, autoplayIfEmpty: true });
      return;
    }
    const err = String((picked && picked.error) || "");
    if (!err || err.includes("已取消")) return;
    if (err.includes("浏览器模式")) {
      const manual = prompt("请输入视频文件路径（多个路径用分号 ; 分隔）：");
      if (manual && manual.trim()) {
        const list = manual.split(/[;\r\n]+/).map(s => s.trim()).filter(Boolean);
        if (list.length) await extPlayerScanAndAdd(list, { recursive: false, autoplayIfEmpty: true });
      }
    } else {
      toast(err, "err");
    }
  });
  $("#extplayer-clear")?.addEventListener("click", () => {
    if (!EXT_PLAYER.allItems.length) return;
    EXT_PLAYER.allItems = [];
    EXT_PLAYER.items = [];
    EXT_PLAYER.curPath = null;
    EXT_PLAYER.curIdx = -1;
    _extSavePaths();
    extPlayerLoadIndex(-1, false);
    extPlayerRebuildList();
    toast("已清空外部播放列表（未删任何磁盘文件）", "info");
  });

  $("#extplayer-list")?.addEventListener("click", e => {
    const rmBtn = e.target.closest(".pl-rm-btn");
    if (rmBtn) {
      e.stopPropagation();
      const rmPath = rmBtn.dataset.rm || "";
      if (!rmPath) return;
      const normRm = _extNormPath(rmPath);
      const wasCur = EXT_PLAYER.curPath && _extNormPath(EXT_PLAYER.curPath) === normRm;
      const oldIdx = EXT_PLAYER.curIdx;
      EXT_PLAYER.allItems = EXT_PLAYER.allItems.filter(x => _extNormPath(x.path) !== normRm);
      _extSavePaths();
      if (wasCur) EXT_PLAYER.curPath = null;
      extPlayerRebuildList();
      if (wasCur) {
        if (EXT_PLAYER.items.length) extPlayerLoadIndex(Math.min(oldIdx, EXT_PLAYER.items.length - 1), false);
        else extPlayerLoadIndex(-1, false);
      }
      return;
    }
    const row = e.target.closest(".pl-item");
    if (!row) return;
    const idx = Number(row.dataset.idx);
    if (Number.isFinite(idx)) extPlayerLoadIndex(idx, true);
  });

  let _extSearchTimer = null;
  $("#extplayer-search")?.addEventListener("input", () => {
    if (_extSearchTimer) clearTimeout(_extSearchTimer);
    _extSearchTimer = setTimeout(extPlayerRebuildList, 120);
  });
  $("#extplayer-sort")?.addEventListener("change", extPlayerRebuildList);
  $("#extplayer-only-fs")?.addEventListener("change", extPlayerRebuildList);
  $("#extplayer-locate")?.addEventListener("click", () => _extHighlightCurrent(true));

  const _drawerOrder = ["collapsed", "normal", "wide"];
  function setExtDrawerState(nextState) {
    const state = _drawerOrder.includes(nextState) ? nextState : "normal";
    EXT_PLAYER.drawerState = state;
    const lay = $("#extplayer-layout");
    if (lay) {
      lay.classList.toggle("drawer-wide", state === "wide");
      lay.classList.toggle("drawer-collapsed", state === "collapsed");
    }
    const leftBtn = $("#extplayer-drawer-left");
    const rightBtn = $("#extplayer-drawer-right");
    if (leftBtn) leftBtn.disabled = (state === "wide");
    if (rightBtn) rightBtn.disabled = (state === "collapsed");
    const openBtn = $("#extplayer-open-drawer-btn");
    if (openBtn) openBtn.style.display = (state === "collapsed") ? "" : "none";
    document.querySelectorAll("#extplayer-drawer-seg button[data-dstate]").forEach(b => {
      b.classList.toggle("on", b.dataset.dstate === state);
    });
    if (state !== "collapsed") extPlayerRebuildList();
  }
  $("#extplayer-open-drawer-btn")?.addEventListener("click", () => setExtDrawerState("normal"));
  $("#extplayer-drawer-left")?.addEventListener("click", () => {
    const cur = _drawerOrder.indexOf(EXT_PLAYER.drawerState || "normal");
    setExtDrawerState(_drawerOrder[Math.min(_drawerOrder.length - 1, cur + 1)]);
  });
  $("#extplayer-drawer-right")?.addEventListener("click", () => {
    const cur = _drawerOrder.indexOf(EXT_PLAYER.drawerState || "normal");
    setExtDrawerState(_drawerOrder[Math.max(0, cur - 1)]);
  });
  $("#extplayer-drawer-seg")?.addEventListener("click", e => {
    const b = e.target.closest("button[data-dstate]");
    if (b) setExtDrawerState(b.dataset.dstate);
  });
  setExtDrawerState("normal");

  $("#extplayer-offset")?.addEventListener("input", e => {
    EXT_PLAYER.offsetMs = parseInt(e.target.value, 10) || 0;
    const el = $("#extplayer-offset-val");
    if (el) el.textContent = (EXT_PLAYER.offsetMs >= 0 ? "+" : "") + EXT_PLAYER.offsetMs + "ms";
  });
  $("#extplayer-osr-link")?.addEventListener("click", () => switchView("osr"));
  $("#extplayer-osr-center")?.addEventListener("click", async () => {
    const s = await post("/api/osr/center", { duration_ms: 450 }).catch(() => null);
    if (s) OSR_BRIDGE.applyStatus(s);
  });
  $("#extplayer-osr-estop")?.addEventListener("click", () => OSR_BRIDGE.estop());
  $("#extplayer-reveal")?.addEventListener("click", async () => {
    if (!EXT_PLAYER.curPath) return;
    try { await post("/api/ext_player/reveal", { path: EXT_PLAYER.curPath }); } catch (e) { toast("定位失败", "err"); }
  });
  $("#extplayer-recycle")?.addEventListener("click", () => extPlayerDeleteCurrent("recycle"));
  $("#extplayer-delete")?.addEventListener("click", () => extPlayerDeleteCurrent("delete"));
})();

// ---- OSR 设备控制页逻辑 ----
let _osrConnTab = "wifi";
let _osrStatusTimer = null;
let _osrSerialScanned = false;
let _osrAutoSaveTimer = null;

function _osrUpdateRangeBar(tr) {
  if (!tr) return;
  const lo = Math.max(0, Math.min(100, Number(tr.querySelector('[data-f="min"]').value) || 0));
  const hi = Math.max(0, Math.min(100, Number(tr.querySelector('[data-f="max"]').value) || 100));
  const a = Math.min(lo, hi), b = Math.max(lo, hi);
  const fill = tr.querySelector(".osr-range-fill");
  if (fill) {
    fill.style.left = a + "%";
    fill.style.width = Math.max(2, b - a) + "%";
  }
}

function _osrUpdateSafetyPill(cfg) {
  const pill = $("#osr-safety-pill");
  if (!pill) return;
  const c = cfg || _osrReadConfigForm();
  const rl = !!c.rate_limit;
  const sps = Number(c.max_strokes_per_sec) || 4;
  const modeTxt = (c.limit_mode || "map") === "clamp" ? "硬截断" : "区间映射";
  const l0 = (c.axes && c.axes.L0) || { min: 0, max: 100 };
  const rangeTxt = `L0:${Math.round(l0.min)}~${Math.round(l0.max)}`;
  const wg = c.workspace_guard !== false;
  const ramp = Number(c.soft_ramp_sec ?? 1.0);
  const guardParts = [];
  if (wg) guardParts.push("护栏");
  if (ramp > 0.01) guardParts.push(`缓启${Number(ramp.toFixed(1))}s`);
  const extraTxt = guardParts.length ? ` · ${guardParts.join("/")}` : "";
  if (rl) {
    pill.textContent = `限速 ${sps.toFixed(1)}次/s · ${rangeTxt} · ${modeTxt}${extraTxt}`;
    pill.classList.remove("warn");
  } else {
    pill.textContent = `未限速 · ${rangeTxt} · ${modeTxt}${extraTxt}`;
    pill.classList.add("warn");
  }
}

function _osrBuildAxisCfgTable(axesCfg) {
  const tb = $("#osr-axis-cfg-body");
  if (!tb) return;
  tb.innerHTML = OSR_AXES.map(a => {
    const c = (axesCfg && axesCfg[a]) || { enabled:true, invert:false, min:0, max:100, scale:100, max_speed:0 };
    const lo = Math.round(c.min ?? 0), hi = Math.round(c.max ?? 100);
    const ms = Math.round(c.max_speed ?? 0);
    return `<tr data-ax="${a}">
      <td><b>${OSR_AXIS_LABELS[a]}</b></td>
      <td><input type="checkbox" data-f="enabled" ${c.enabled !== false ? "checked" : ""}></td>
      <td><input type="checkbox" data-f="invert" ${c.invert ? "checked" : ""}></td>
      <td>
        <div class="osr-range-cell">
          <input type="number" data-f="min" min="0" max="100" value="${lo}">
          <span>~</span>
          <input type="number" data-f="max" min="0" max="100" value="${hi}">
          <div class="osr-range-bar" title="有效行程范围"><div class="osr-range-fill" style="left:${Math.min(lo,hi)}%;width:${Math.max(2,Math.abs(hi-lo))}%"></div></div>
        </div>
      </td>
      <td><input type="number" data-f="scale" min="0" max="200" value="${Math.round(c.scale ?? 100)}"></td>
      <td><input type="number" data-f="max_speed" min="0" max="2000" step="10" value="${ms}" title="0 表示跟随全局限速"></td>
    </tr>`;
  }).join("");
}

function _osrReadConfigForm() {
  const axes = {};
  document.querySelectorAll("#osr-axis-cfg-body tr[data-ax]").forEach(tr => {
    const a = tr.dataset.ax;
    let lo = Math.max(0, Math.min(100, Number(tr.querySelector('[data-f="min"]').value) || 0));
    let hi = Math.max(0, Math.min(100, Number(tr.querySelector('[data-f="max"]').value) || 100));
    if (lo > hi) { const t = lo; lo = hi; hi = t; }
    axes[a] = {
      enabled: !!tr.querySelector('[data-f="enabled"]').checked,
      invert: !!tr.querySelector('[data-f="invert"]').checked,
      min: lo,
      max: hi,
      scale: Math.max(0, Math.min(200, Number(tr.querySelector('[data-f="scale"]').value) || 100)),
      max_speed: Math.max(0, Math.min(2000, Number(tr.querySelector('[data-f="max_speed"]').value) || 0)),
    };
  });
  let transport = "udp";
  if (_osrConnTab === "wifi") transport = $("#osr-wifi-proto").value || "udp";
  else if (_osrConnTab === "serial") transport = "serial";
  else transport = "ble";
  return {
    transport,
    host: ($("#osr-host").value || "").trim(),
    port: parseInt($("#osr-port").value, 10) || 8000,
    http_port: parseInt($("#osr-http-port").value, 10) || 80,
    serial_port: $("#osr-serial-port").value || "",
    baud: parseInt($("#osr-baud").value, 10) || 115200,
    ble_address: ($("#osr-ble-addr").value || "").trim(),
    ble_name: ($("#osr-ble-name").value || "").trim(),
    legacy: $("#osr-legacy").value === "1",
    interval_ms: parseInt($("#osr-interval").value, 10) || 15,
    global_scale: parseFloat($("#osr-gscale").value) || 100,
    limit_mode: ($("#osr-limit-mode") && $("#osr-limit-mode").value) || "map",
    rate_limit: !!$("#osr-ratelimit").checked,
    max_strokes_per_sec: Math.max(0.1, Math.min(10, parseFloat($("#osr-maxsps").value) || 4)),
    workspace_guard: $("#osr-workspace-guard") ? !!$("#osr-workspace-guard").checked : true,
    soft_ramp_sec: $("#osr-soft-ramp") ? Math.max(0, Math.min(3, parseFloat($("#osr-soft-ramp").value) || 0)) : 1.0,
    axes,
  };
}

function _osrSyncSpeedLabel() {
  const sps = Math.max(0.1, Math.min(10, parseFloat($("#osr-maxsps").value) || 4));
  const pct = $("#osr-maxsps-pct");
  if (pct) pct.textContent = `(${Math.round(sps * 200)}%/s)`;
  const rng = $("#osr-maxsps-range");
  if (rng && Math.abs(parseFloat(rng.value) - sps) > 0.05) rng.value = String(Math.max(0.5, Math.min(10, sps)));
}

function _osrScheduleAutoSave() {
  _osrUpdateSafetyPill();
  const tip = $("#osr-cfg-sync-tip");
  if (tip) tip.textContent = "同步中…";
  if (_osrAutoSaveTimer) clearTimeout(_osrAutoSaveTimer);
  _osrAutoSaveTimer = setTimeout(async () => {
    _osrAutoSaveTimer = null;
    try {
      const r = await post("/api/osr/config", _osrReadConfigForm());
      if (r && r.config) _osrUpdateSafetyPill(r.config);
      if (tip) tip.textContent = "已实时生效";
    } catch (e) {
      if (tip) tip.textContent = "同步失败";
    }
  }, 180);
}

function _osrApplyPreset(name) {
  const presets = {
    gentle: {
      rate_limit: true, max_strokes_per_sec: 2.0, limit_mode: "map", global_scale: 85,
      workspace_guard: true, soft_ramp_sec: 1.5,
      axes: {
        L0: { min: 20, max: 80, scale: 100, max_speed: 0 },
        L1: { min: 25, max: 75, scale: 100, max_speed: 0 },
        L2: { min: 25, max: 75, scale: 100, max_speed: 0 },
        R0: { min: 25, max: 75, scale: 100, max_speed: 260 },
        R1: { min: 25, max: 75, scale: 100, max_speed: 260 },
        R2: { min: 25, max: 75, scale: 100, max_speed: 260 },
      }
    },
    balanced: {
      rate_limit: true, max_strokes_per_sec: 4.0, limit_mode: "map", global_scale: 100,
      workspace_guard: true, soft_ramp_sec: 1.0,
      axes: {
        L0: { min: 10, max: 90, scale: 100, max_speed: 0 },
        L1: { min: 15, max: 85, scale: 100, max_speed: 0 },
        L2: { min: 15, max: 85, scale: 100, max_speed: 0 },
        R0: { min: 15, max: 85, scale: 100, max_speed: 0 },
        R1: { min: 15, max: 85, scale: 100, max_speed: 0 },
        R2: { min: 15, max: 85, scale: 100, max_speed: 0 },
      }
    },
    full: {
      rate_limit: true, max_strokes_per_sec: 8.0, limit_mode: "map", global_scale: 100,
      workspace_guard: true, soft_ramp_sec: 0.5,
      axes: Object.fromEntries(OSR_AXES.map(a => [a, { min: 0, max: 100, scale: 100, max_speed: 0 }]))
    },
    reset: {
      rate_limit: true, max_strokes_per_sec: 4.0, limit_mode: "map", global_scale: 100,
      workspace_guard: true, soft_ramp_sec: 1.0,
      axes: Object.fromEntries(OSR_AXES.map(a => [a, { enabled: true, invert: false, min: 0, max: 100, scale: 100, max_speed: 0 }]))
    }
  };
  const p = presets[name];
  if (!p) return;
  $("#osr-ratelimit").checked = !!p.rate_limit;
  $("#osr-maxsps").value = String(p.max_strokes_per_sec);
  $("#osr-limit-mode").value = p.limit_mode;
  $("#osr-gscale").value = String(p.global_scale);
  $("#osr-gscale-v").textContent = p.global_scale + "%";
  if ($("#osr-workspace-guard")) $("#osr-workspace-guard").checked = p.workspace_guard !== false;
  if ($("#osr-soft-ramp")) $("#osr-soft-ramp").value = String(p.soft_ramp_sec ?? 1);
  _osrSyncSpeedLabel();
  document.querySelectorAll("#osr-axis-cfg-body tr[data-ax]").forEach(tr => {
    const ax = tr.dataset.ax;
    const ap = p.axes[ax];
    if (!ap) return;
    if ("enabled" in ap) tr.querySelector('[data-f="enabled"]').checked = !!ap.enabled;
    if ("invert" in ap) tr.querySelector('[data-f="invert"]').checked = !!ap.invert;
    tr.querySelector('[data-f="min"]').value = String(ap.min);
    tr.querySelector('[data-f="max"]').value = String(ap.max);
    tr.querySelector('[data-f="scale"]').value = String(ap.scale);
    tr.querySelector('[data-f="max_speed"]').value = String(ap.max_speed || 0);
    _osrUpdateRangeBar(tr);
  });
  _osrScheduleAutoSave();
}
function _osrSetTab(mode) {
  _osrConnTab = mode;
  document.querySelectorAll("#osr-conn-tabs .osr-tab").forEach(b => b.classList.toggle("on", b.dataset.mode === mode));
  $("#osr-pane-wifi").style.display = mode === "wifi" ? "" : "none";
  $("#osr-pane-serial").style.display = mode === "serial" ? "" : "none";
  $("#osr-pane-ble").style.display = mode === "ble" ? "" : "none";
  if (mode === "serial" && !_osrSerialScanned) osrScanSerial();
}
function osrRenderStatus(s, fillForm) {
  if (!s) return;
  OSR_BRIDGE.applyStatus(s);
  const on = !!s.connected;
  const badge = $("#osr-status-badge");
  if (badge) {
    badge.textContent = on ? ("已连接 · " + (s.mode || "idle")) : "未连接";
    badge.className = "badge " + (on ? "done" : "");
  }
  const det = $("#osr-status-detail");
  if (det) {
    const info = s.device_info || {};
    const extra = [s.label, info.friendly_name, info.tcode_version].filter(Boolean).join(" · ");
    det.textContent = on ? extra : (s.last_error ? ("最近错误：" + s.last_error) : "");
  }
  $("#osr-btn-connect").style.display = on ? "none" : "";
  $("#osr-btn-disconnect").style.display = on ? "" : "none";
  ["osr-btn-center", "osr-btn-hold", "osr-btn-estop", "osr-pat-start", "osr-pat-stop"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.disabled = !on;
  });
  const lc = $("#osr-live-cmd");
  if (lc) lc.textContent = s.last_cmd ? (`帧#${s.sent_frames} · ${s.last_cmd}`) : "";
  const lb = $("#osr-log-box");
  if (lb && Array.isArray(s.logs)) {
    lb.textContent = s.logs.length ? s.logs.join("\n") : "暂无日志。";
    lb.scrollTop = lb.scrollHeight;
  }
  if (fillForm && s.config) {
    const c = s.config;
    const t = c.transport || "udp";
    if (t === "serial") _osrSetTab("serial");
    else if (t === "ble") _osrSetTab("ble");
    else { _osrSetTab("wifi"); $("#osr-wifi-proto").value = t; }
    $("#osr-host").value = c.host || "192.168.1.1";
    $("#osr-port").value = c.port || 8000;
    $("#osr-http-port").value = c.http_port || 80;
    $("#osr-baud").value = String(c.baud || 115200);
    $("#osr-ble-addr").value = c.ble_address || "";
    $("#osr-ble-name").value = c.ble_name || "";
    $("#osr-legacy").value = c.legacy ? "1" : "0";
    $("#osr-interval").value = String(c.interval_ms || 15);
    $("#osr-gscale").value = String(Math.round(c.global_scale ?? 100));
    $("#osr-gscale-v").textContent = Math.round(c.global_scale ?? 100) + "%";
    if ($("#osr-limit-mode")) $("#osr-limit-mode").value = c.limit_mode || "map";
    $("#osr-ratelimit").checked = c.rate_limit !== false;
    $("#osr-maxsps").value = String(c.max_strokes_per_sec ?? 4);
    if ($("#osr-workspace-guard")) $("#osr-workspace-guard").checked = c.workspace_guard !== false;
    if ($("#osr-soft-ramp")) {
      const srVal = Number(c.soft_ramp_sec ?? 1.0);
      const opts = [0, 0.5, 1, 1.5, 2];
      const nearest = opts.reduce((a, b) => Math.abs(b - srVal) < Math.abs(a - srVal) ? b : a, 1);
      $("#osr-soft-ramp").value = String(nearest);
    }
    _osrSyncSpeedLabel();
    _osrBuildAxisCfgTable(c.axes);
    _osrUpdateSafetyPill(c);
    if (c.serial_port) {
      const sel = $("#osr-serial-port");
      if (![...sel.options].some(o => o.value === c.serial_port)) {
        const o = document.createElement("option");
        o.value = c.serial_port; o.textContent = c.serial_port;
        sel.appendChild(o);
      }
      sel.value = c.serial_port;
    }
  }
}
async function osrRefreshUI(fillForm) {
  const s = await OSR_BRIDGE.refresh();
  if (s) osrRenderStatus(s, !!fillForm);
  if (!_osrSerialScanned) osrScanSerial();
}
async function osrScanSerial() {
  _osrSerialScanned = true;
  const sel = $("#osr-serial-port");
  const prev = sel.value;
  const r = await api("/api/osr/scan/serial");
  const ports = (r && r.ports) || [];
  sel.innerHTML = ports.length
    ? ports.map(p => `<option value="${esc(p.port)}">${p.likely ? "★ " : ""}${esc(p.port)} — ${esc(p.description)}${p.vid ? ` (${p.vid}:${p.pid})` : ""}</option>`).join("")
    : '<option value="">未检测到可用串口</option>';
  if (prev && ports.some(p => p.port === prev)) sel.value = prev;
}

document.querySelectorAll("#osr-conn-tabs .osr-tab").forEach(b => b.addEventListener("click", () => _osrSetTab(b.dataset.mode)));
$("#osr-mini-txt").addEventListener("click", () => switchView("osr"));
$("#osr-mini-estop").addEventListener("click", () => OSR_BRIDGE.estop());
$("#osr-gscale").addEventListener("input", e => {
  $("#osr-gscale-v").textContent = e.target.value + "%";
  _osrScheduleAutoSave();
});
$("#osr-maxsps-range").addEventListener("input", e => {
  $("#osr-maxsps").value = e.target.value;
  _osrSyncSpeedLabel();
  _osrScheduleAutoSave();
});
$("#osr-maxsps").addEventListener("input", () => {
  _osrSyncSpeedLabel();
  _osrScheduleAutoSave();
});
["#osr-ratelimit", "#osr-limit-mode", "#osr-legacy", "#osr-interval", "#osr-workspace-guard", "#osr-soft-ramp"].forEach(sel => {
  const el = $(sel);
  if (el) el.addEventListener("change", _osrScheduleAutoSave);
});
$("#osr-axis-cfg-body").addEventListener("input", e => {
  const tr = e.target.closest("tr[data-ax]");
  if (tr) _osrUpdateRangeBar(tr);
  _osrScheduleAutoSave();
});
$("#osr-axis-cfg-body").addEventListener("change", e => {
  const tr = e.target.closest("tr[data-ax]");
  if (tr) _osrUpdateRangeBar(tr);
  _osrScheduleAutoSave();
});
document.querySelectorAll("[data-osr-preset]").forEach(btn => {
  btn.addEventListener("click", () => _osrApplyPreset(btn.dataset.osrPreset));
});
$("#osr-scan-serial").addEventListener("click", osrScanSerial);
$("#osr-scan-wifi").addEventListener("click", async () => {
  const btn = $("#osr-scan-wifi");
  btn.disabled = true; btn.textContent = "扫描中…";
  $("#osr-wifi-list").innerHTML = '<div class="muted">正在局域网广播探测 + 解析 mDNS…</div>';
  try {
    const r = await post("/api/osr/scan/wifi", { port: parseInt($("#osr-port").value, 10) || 8000 });
    const devs = (r && r.devices) || [];
    if (!devs.length) {
      $("#osr-wifi-list").innerHTML = '<div class="muted">未发现响应设备（SR6 可直接手动输入设备 IP 或 tcode.local，再点「探测固件信息」）。</div>';
      return;
    }
    $("#osr-wifi-list").innerHTML = devs.map(d => `
      <div class="osr-scan-item matched" data-ip="${esc(d.host)}" data-port="${d.udp_port || d.port || 8000}">
        <div><b>${esc(d.host)}:${d.udp_port || d.port || 8000}</b> <span class="muted">${esc(d.friendly_name || d.reply || d.source || "")}</span></div>
        <span class="badge done">选用</span>
      </div>`).join("");
    $("#osr-wifi-list").querySelectorAll(".osr-scan-item").forEach(el => {
      el.addEventListener("click", () => {
        $("#osr-host").value = el.dataset.ip;
        $("#osr-port").value = el.dataset.port;
      });
    });
  } finally {
    btn.disabled = false; btn.textContent = "扫描局域网";
  }
});
$("#osr-probe-http").addEventListener("click", async () => {
  const host = ($("#osr-host").value || "").trim();
  if (!host) { alert("请先输入设备 IP 或主机名"); return; }
  const r = await post("/api/osr/probe_http", { host, http_port: parseInt($("#osr-http-port").value, 10) || 80 });
  if (!r.ok) { alert("HTTP 探测失败：" + (r.info_error || r.settings_error || "无法访问")); return; }
  if (r.udp_port) $("#osr-port").value = r.udp_port;
  const zeros = Object.entries(r.zero || {}).map(([k, v]) => `${k}: ${v}us`).join("\n");
  alert(`探测成功：${r.friendly_name || host}\nTCode版本：${r.tcode_version || "-"}\nUDP端口：${r.udp_port || 8000}` + (zeros ? ("\n\n舵机零位：\n" + zeros) : ""));
});
$("#osr-scan-ble").addEventListener("click", async () => {
  const btn = $("#osr-scan-ble");
  btn.disabled = true; btn.textContent = "扫描中 (4s)…";
  $("#osr-ble-list").innerHTML = '<div class="muted">正在扫描周边蓝牙 BLE 设备…</div>';
  try {
    const r = await post("/api/osr/scan/ble", { timeout: 4.0, show_all: !!$("#osr-ble-all").checked });
    if (!r.ok) { $("#osr-ble-list").innerHTML = `<div class="muted">扫描失败：${esc(r.error || "")}</div>`; return; }
    const devs = r.devices || [];
    const total = r.total_scanned || devs.length;
    const filt = r.filtered_out || 0;
    const summary = `<div class="muted" style="margin-bottom:4px">共扫到 ${total} 个 BLE 信号，已自动过滤 ${filt} 个非目标设备（手机/耳机/键鼠/匿名广播等）</div>`;
    if (!devs.length) {
      $("#osr-ble-list").innerHTML = summary + '<div class="muted">未发现匹配的目标设备（名称含 机械纪元/OSR/SR6/TCode/ESP32 或含串口 GATT UUID）；若设备改过自定义名，可勾选「显示全部 BLE 设备」再扫。</div>';
      return;
    }
    $("#osr-ble-list").innerHTML = summary + devs.map(d => `
      <div class="osr-scan-item ${d.matched ? "matched" : ""}" style="${d.excluded ? "opacity:.55" : ""}" data-addr="${esc(d.address)}" data-name="${esc(d.name)}">
        <div>${d.matched ? `<span class="badge done">${esc(d.reason || "匹配")}</span> ` : (d.excluded ? '<span class="badge">消费电子</span> ' : "")}<b>${esc(d.name)}</b> <span class="muted">${esc(d.address)} · RSSI ${d.rssi > -999 ? d.rssi + "dBm" : "-"}</span></div>
        <span class="badge">选中</span>
      </div>`).join("");
    $("#osr-ble-list").querySelectorAll(".osr-scan-item").forEach(el => {
      el.addEventListener("click", () => {
        $("#osr-ble-addr").value = el.dataset.addr;
        $("#osr-ble-name").value = el.dataset.name;
      });
    });
  } finally {
    btn.disabled = false; btn.textContent = "扫描蓝牙 (4s)";
  }
});
$("#osr-btn-connect").addEventListener("click", async () => {
  const btn = $("#osr-btn-connect");
  const badge = $("#osr-status-badge");
  btn.disabled = true; btn.textContent = "连接中…";
  if (badge) { badge.textContent = "连接中…"; badge.className = "badge pending"; }
  try {
    const r = await post("/api/osr/connect", _osrReadConfigForm());
    osrRenderStatus(r, false);
    if (!r.ok) alert("连接失败：" + (r.error || "未知错误"));
  } catch (e) {
    if (badge) { badge.textContent = "未连接"; badge.className = "badge"; }
    alert("连接请求失败：" + (e && e.message ? e.message : e));
  } finally {
    btn.disabled = false; btn.textContent = "连接设备";
  }
});
$("#osr-btn-disconnect").addEventListener("click", async () => {
  const r = await post("/api/osr/disconnect", {});
  osrRenderStatus(r, false);
});
$("#osr-btn-center").addEventListener("click", async () => {
  document.querySelectorAll("[data-osr-slider]").forEach(sl => {
    sl.value = "50";
    const lbl = document.getElementById("osr-sl-" + sl.dataset.osrSlider);
    if (lbl) lbl.textContent = "50";
  });
  const r = await post("/api/osr/center", { duration_ms: 600 });
  osrRenderStatus(r, false);
});
$("#osr-btn-hold").addEventListener("click", async () => {
  const r = await post("/api/osr/hold", {});
  osrRenderStatus(r, false);
});
$("#osr-btn-estop").addEventListener("click", () => OSR_BRIDGE.estop());
$("#osr-save-cfg").addEventListener("click", async () => {
  const r = await post("/api/osr/config", _osrReadConfigForm());
  osrRenderStatus(r, false);
  alert("OSR 参数已保存");
});
$("#osr-manual-wrap").addEventListener("input", e => {
  const sl = e.target.closest("[data-osr-slider]");
  if (!sl) return;
  const ax = sl.dataset.osrSlider;
  const val = parseFloat(sl.value);
  const lbl = document.getElementById("osr-sl-" + ax);
  if (lbl) lbl.textContent = String(Math.round(val));
  if (OSR_BRIDGE.connected) {
    const axes = {};
    document.querySelectorAll("[data-osr-slider]").forEach(el => { axes[el.dataset.osrSlider] = parseFloat(el.value); });
    OSR_BRIDGE.pushAxes(axes, "manual");
  }
});
$("#osr-pat-start").addEventListener("click", async () => {
  const r = await post("/api/osr/pattern", {
    kind: $("#osr-pat-kind").value,
    axis: $("#osr-pat-axis").value,
    low: parseFloat($("#osr-pat-low").value) || 15,
    high: parseFloat($("#osr-pat-high").value) || 85,
    hz: parseFloat($("#osr-pat-hz").value) || 0.6,
    seconds: parseFloat($("#osr-pat-sec").value) || 8,
  });
  osrRenderStatus(r, false);
  if (!r.ok) alert(r.error || "启动失败");
});
$("#osr-pat-stop").addEventListener("click", async () => {
  const r = await post("/api/osr/hold", {});
  osrRenderStatus(r, false);
});
$("#osr-raw-send").addEventListener("click", async () => {
  const cmd = ($("#osr-raw-input").value || "").trim();
  if (!cmd) return;
  const r = await post("/api/osr/raw", { command: cmd });
  if (!r.ok) alert(r.error || "发送失败");
  await osrRefreshUI(false);
});
$("#osr-raw-input").addEventListener("keydown", e => { if (e.key === "Enter") $("#osr-raw-send").click(); });
document.querySelectorAll("[data-osr-quick]").forEach(btn => {
  btn.addEventListener("click", async () => {
    const r = await post("/api/osr/raw", { command: btn.dataset.osrQuick });
    if (!r.ok) alert(r.error || "发送失败");
    await osrRefreshUI(false);
  });
});
$("#osr-refresh-status").addEventListener("click", () => osrRefreshUI(false));

// ---- 独立菜单：骨盆随动（SR6 + PELVIS）逻辑 ----
const PELVIS = {
  vid: null,
  staticVid: null,
  solveSeq: 0,
  preview: null,
  tracks: null,
  emu: null,
  emuTried: false,
  rafId: null,
  running: false,
  solveTimer: null,
  pollTimer: null,
  lastEmuMs: 0,
  barFills: {},
  barVals: {},
};

(function initPelvisAxesStrip() {
  const strip = $("#pelvis-axes-strip");
  if (!strip) return;
  const colors = { L0:"#38bdf8", L1:"#4bd08a", L2:"#ffb454", R0:"#c084fc", R1:"#60a5fa", R2:"#fb7185" };
  strip.innerHTML = OSR_AXES.map(a => `
    <div class="p-ax">
      <div class="p-ax-top"><span>${OSR_AXIS_LABELS[a]}</span><span id="plv-ax-v-${a}">50</span></div>
      <div class="p-ax-bar"><div class="p-ax-fill" id="plv-ax-f-${a}" style="background:${colors[a]};transform:scaleX(0.5)"></div></div>
    </div>`).join("");
  OSR_AXES.forEach(a => {
    PELVIS.barFills[a] = $("#plv-ax-f-" + a);
    PELVIS.barVals[a] = $("#plv-ax-v-" + a);
  });
})();

async function _pelvisInitEmu() {
  if (PELVIS.emu || PELVIS.emuTried) return;
  PELVIS.emuTried = true;
  const el = document.getElementById("pelvis-sr6-emu");
  if (!el) return;
  try {
    const mod = await import("/vendor/osr-emu/osr-emu.dist.module.min.js");
    PELVIS.emu = new mod.OSREmulator(el, { model: "SR6" });
    PELVIS.emu.write("L05000I100 L15000I100 L25000I100 R05000I100 R15000I100 R25000I100\n");
  } catch (e) {
    console.warn("pelvis osr-emu load failed:", e);
  }
}

function _pelvisNum(sel, def) {
  const el = $(sel);
  const v = el != null ? parseFloat(el.value) : NaN;
  return Number.isFinite(v) ? v : def;
}

function _pelvisReadParams() {
  const sw = parseInt($("#plv-smooth")?.value, 10);
  return {
    position_gain: _pelvisNum("#plv-pos", 1.0),
    flow_detail: _pelvisNum("#plv-flow", 0.35),
    rot_gain: _pelvisNum("#plv-rot", 1.05),
    trans_gain: _pelvisNum("#plv-trans", 1.00),
    smooth_win: Number.isFinite(sw) ? sw : 5,
    drift_hz: _pelvisNum("#plv-drift", 0.04),
    max_speed: _pelvisNum("#plv-spd", 380),
    anchor_offset: _pelvisNum("#plv-anchor", 0.18),
    invert_l0: !!$("#plv-inv-l0")?.checked,
  };
}

function _pelvisSampleTrack(acts, tMs) {
  if (!acts || !acts.length) return 50;
  const n = acts.length;
  if (tMs <= acts[0][0]) return acts[0][1];
  if (tMs >= acts[n - 1][0]) return acts[n - 1][1];
  let lo = 0, hi = n - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (acts[mid][0] <= tMs) lo = mid; else hi = mid;
  }
  const [t0, p0] = acts[lo];
  const [t1, p1] = acts[hi];
  const dt = t1 - t0;
  return dt > 0 ? p0 + (p1 - p0) * ((tMs - t0) / dt) : p0;
}

function _pelvisPopulateVideos() {
  const sel = $("#pelvis-video-sel");
  if (!sel) return;
  const q = ($("#pelvis-search")?.value || "").trim().toLowerCase();
  const prev = sel.value || (PELVIS.vid != null ? String(PELVIS.vid) : "");
  const list = (st.videos || []).filter(v => !q || (v.name || "").toLowerCase().includes(q));
  sel.innerHTML = list.length
    ? list.map(v => `<option value="${v.id}">${esc(v.name)} (${Math.round(v.duration || 0)}s)</option>`).join("")
    : '<option value="">暂无匹配视频</option>';
  if (prev && list.some(v => String(v.id) === prev)) sel.value = prev;
}

async function pelvisEnterView() {
  _pelvisPopulateVideos();
  await _pelvisInitEmu();
  const sel = $("#pelvis-video-sel");
  if (sel && sel.value && Number(sel.value) !== PELVIS.vid) {
    await _pelvisSelectVideo(Number(sel.value));
  } else {
    _pelvisDrawCurrentFrame();
  }
}

async function _pelvisSelectVideo(vid) {
  PELVIS.vid = vid;
  PELVIS.staticVid = null;
  PELVIS.solveSeq++;
  PELVIS.preview = null;
  PELVIS.tracks = null;
  const v = $("#pelvis-video");
  if (v) {
    v.pause();
    setVideoSrc(v, vid);
    v.playbackRate = parseFloat($("#pelvis-speed")?.value || "1") || 1;
  }
  $("#pelvis-btn-writeback").disabled = true;
  $("#pelvis-btn-open-editor").disabled = false;
  const badge = $("#pelvis-cache-badge");
  if (badge) { badge.textContent = "查询中…"; badge.className = "badge"; }
  try {
    const r = await api(`/api/pelvis/status/${vid}`);
    if (r && r.ok && r.has_cache) {
      if (badge) { badge.textContent = "已缓存骨盆数据"; badge.className = "badge done"; }
      await _pelvisSolveNow(false);
    } else {
      if (badge) { badge.textContent = "尚未提取"; badge.className = "badge"; }
      $("#pelvis-solve-msg").textContent = "点击「▶ 开始骨盆追踪提取」运行 GVHMR + SMPL 3D 骨盆动捕（CUDA）+ 双向 LK 光流。";
      _pelvisDrawCurrentFrame();
    }
  } catch (e) {
    if (badge) { badge.textContent = "状态异常"; badge.className = "badge"; }
  }
}

async function _pelvisSolveNow(silent) {
  if (PELVIS.vid == null) return;
  const reqVid = PELVIS.vid;
  const seq = ++PELVIS.solveSeq;
  const needStatic = (PELVIS.staticVid !== reqVid) || !PELVIS.preview || !PELVIS.preview.skel_2d;
  const msg = $("#pelvis-solve-msg");
  try {
    const payload = { ..._pelvisReadParams(), include_static: needStatic };
    const r = await post(`/api/pelvis/solve/${reqVid}`, payload);
    if (seq !== PELVIS.solveSeq || reqVid !== PELVIS.vid) return;
    if (!r || !r.ok) {
      if (!silent && msg) msg.textContent = "解算失败：" + ((r && r.error) || "未知错误");
      return;
    }
    if (needStatic || !PELVIS.preview) {
      PELVIS.preview = r.preview;
      PELVIS.staticVid = reqVid;
    } else {
      PELVIS.preview = { ...PELVIS.preview, ...r.preview };
    }
    PELVIS.tracks = r.tracks || null;
    $("#pelvis-btn-writeback").disabled = false;
    const badge = $("#pelvis-cache-badge");
    if (badge) { badge.textContent = "已缓存 · 随动就绪"; badge.className = "badge done"; }
    if (msg) {
      const cnts = Object.entries(r.tracks_count || {}).map(([k, v]) => `${k}:${v}`).join(" ");
      msg.textContent = `重解算完成 (${r.bake_ms}ms · ${PELVIS.preview.backend || "GVHMR + SMPL-X 3D"} · ${(PELVIS.preview.shot_bounds || []).length} 镜头) · ${cnts}`;
    }
    _pelvisDrawCurrentFrame();
  } catch (e) {
    if (seq !== PELVIS.solveSeq || reqVid !== PELVIS.vid) return;
    if (!silent && msg) msg.textContent = "解算异常：" + e.message;
  }
}

function _pelvisScheduleSolve() {
  if (!PELVIS.preview || PELVIS.running) return;
  if (PELVIS.solveTimer) clearTimeout(PELVIS.solveTimer);
  PELVIS.solveTimer = setTimeout(() => {
    PELVIS.solveTimer = null;
    _pelvisSolveNow(true);
  }, 180);
}

async function _pelvisPollTask(taskId) {
  const prog = $("#pelvis-prog");
  const fill = $("#pelvis-prog-fill");
  const txt = $("#pelvis-prog-text");
  try {
    const d = await api(`/api/tasks/${taskId}`);
    const t = d && d.task;
    if (!t) { PELVIS.running = false; if (prog) prog.classList.remove("on"); return; }
    const pct = Math.max(0, Math.min(100, Math.round(t.percent || 0)));
    if (fill) fill.style.width = pct + "%";
    if (txt) txt.textContent = `${t.stage || t.state} (${pct}%)`;
    if (t.state === "done") {
      PELVIS.running = false;
      if (prog) prog.classList.remove("on");
      $("#pelvis-btn-analyze").disabled = false;
      await _pelvisSolveNow(false);
      return;
    }
    if (t.state === "failed" || t.state === "canceled") {
      PELVIS.running = false;
      if (prog) prog.classList.remove("on");
      $("#pelvis-btn-analyze").disabled = false;
      $("#pelvis-solve-msg").textContent = t.state === "canceled" ? "提取已取消" : ("提取失败：" + (t.error || "请查看任务中心"));
      return;
    }
    PELVIS.pollTimer = setTimeout(() => _pelvisPollTask(taskId), 800);
  } catch (e) {
    PELVIS.pollTimer = setTimeout(() => _pelvisPollTask(taskId), 1500);
  }
}

async function _pelvisStartAnalyze(force) {
  if (PELVIS.vid == null || PELVIS.running) return;
  PELVIS.running = true;
  $("#pelvis-btn-analyze").disabled = true;
  $("#pelvis-solve-msg").textContent = force ? "正在重新运行 GVHMR + SMPL 3D 骨盆动捕与双向 LK 光流…" : "正在分析视频 GVHMR + SMPL 骨盆随动信号…";
  try {
    const r = await post(`/api/pelvis/analyze/${PELVIS.vid}`, { ..._pelvisReadParams(), force_recompute: !!force });
    if (!r || !r.ok) {
      PELVIS.running = false;
      $("#pelvis-btn-analyze").disabled = false;
      $("#pelvis-solve-msg").textContent = "启动失败：" + ((r && r.error) || "未知错误");
      return;
    }
    if (r.cached) {
      PELVIS.running = false;
      $("#pelvis-btn-analyze").disabled = false;
      PELVIS.preview = r.preview;
      PELVIS.tracks = r.tracks || null;
      PELVIS.staticVid = PELVIS.vid;
      $("#pelvis-btn-writeback").disabled = false;
      const badge = $("#pelvis-cache-badge");
      if (badge) { badge.textContent = "已缓存 · 随动就绪"; badge.className = "badge done"; }
      const cnts = Object.entries(r.tracks_count || {}).map(([k, v]) => `${k}:${v}`).join(" ");
      $("#pelvis-solve-msg").textContent = `命中缓存秒级解算 (${r.bake_ms}ms) · ${cnts}`;
      _pelvisDrawCurrentFrame();
      return;
    }
    const prog = $("#pelvis-prog");
    if (prog) prog.classList.add("on");
    $("#pelvis-prog-fill").style.width = "5%";
    $("#pelvis-prog-text").textContent = `已入队任务 #${r.task_id}…`;
    _pelvisPollTask(r.task_id);
  } catch (e) {
    PELVIS.running = false;
    $("#pelvis-btn-analyze").disabled = false;
    $("#pelvis-solve-msg").textContent = "请求异常：" + e.message;
  }
}

function _pelvisVideoRect(video, cw, ch) {
  const vw = video && video.videoWidth ? video.videoWidth : 16;
  const vh = video && video.videoHeight ? video.videoHeight : 9;
  const scale = Math.min(cw / vw, ch / vh);
  const rw = vw * scale, rh = vh * scale;
  return { x: (cw - rw) * 0.5, y: (ch - rh) * 0.5, w: rw, h: rh };
}

function _pelvisDrawCurrentFrame() {
  const stage = $("#pelvis-stage");
  const cv = $("#pelvis-overlay");
  const v = $("#pelvis-video");
  if (!stage || !cv || !v) return;
  const cw = stage.clientWidth || 800;
  const ch = stage.clientHeight || 480;
  if (cv.width !== cw || cv.height !== ch) { cv.width = cw; cv.height = ch; }
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cw, ch);

  const p = PELVIS.preview;
  const curT = Number(v.currentTime || 0);
  const sr6Time = $("#pelvis-sr6-time");
  if (sr6Time) sr6Time.textContent = `SR6 / ${curT.toFixed(2)} s`;

  if (!p || !p.n_frames) {
    $("#pelvis-hud-tl").textContent = "SH001 / SR6 + PELVIS";
    $("#pelvis-hud-tr").textContent = "未提取";
    return;
  }

  const fps = p.fps || 30;
  const idx = Math.max(0, Math.min(p.n_frames - 1, Math.round(curT * fps)));

  // 查找当前所属镜头编号与镜头内帧号
  let shotIdx = 1, shotRel = idx + 1, shotLen = p.n_frames;
  for (let s = 0; s < (p.shot_bounds || []).length; s++) {
    const [a, b] = p.shot_bounds[s];
    if (idx >= a && idx <= b) {
      shotIdx = s + 1;
      shotRel = idx - a + 1;
      shotLen = b - a + 1;
      break;
    }
  }
  const conf = (p.pose_conf && p.pose_conf[idx] != null) ? p.pose_conf[idx] : 0;
  $("#pelvis-hud-tl").textContent = `SH${String(shotIdx * 10).padStart(3, "0")} / SR6 + PELVIS`;
  $("#pelvis-hud-tr").textContent = `${String(shotRel).padStart(3, "0")} / ${String(shotLen).padStart(3, "0")} · 3D:${Math.round(conf * 100)}%`;

  // 直接按最终写回的限速关键帧轨 tracks 做线性插值（所见即所得：3D 预览、指示条、OSR6 真机与写回脚本 100% 一致）
  const vals = {};
  const curMs = curT * 1000;
  const _plvFs = document.fullscreenElement === $("#pelvis-stage");
  for (const ax of OSR_AXES) {
    const acts = PELVIS.tracks && PELVIS.tracks[ax];
    const val = acts && acts.length ? _pelvisSampleTrack(acts, curMs) : 50;
    vals[ax] = val;
    if (!_plvFs && !document.fullscreenElement) {
      if (PELVIS.barFills[ax]) PELVIS.barFills[ax].style.transform = `scaleX(${(val / 100).toFixed(3)})`;
      if (PELVIS.barVals[ax]) PELVIS.barVals[ax].textContent = String(Math.round(val));
    }
  }
  if (typeof _pelvisDock !== "undefined" && _pelvisDock) {
    if (!PELVIS._dockAxesInit) { PELVIS._dockAxesInit = true; _pelvisDock.setAxes(OSR_AXES); }
    _pelvisDock.updateAxes(vals);
  }

  const nowMs = performance.now();
  if (PELVIS.emu && nowMs - PELVIS.lastEmuMs >= 28) {
    PELVIS.lastEmuMs = nowMs;
    const cmd = OSR_AXES.map(a => {
      const n = Math.max(0, Math.min(9999, Math.round((vals[a] / 100) * 9999)));
      return a + String(n).padStart(4, "0") + "I45";
    }).join(" ") + "\n";
    try { PELVIS.emu.write(cmd); } catch (e) {}
  }
  if ($("#pelvis-osr-sync")?.checked && OSR_BRIDGE.connected && !v.paused) {
    OSR_BRIDGE.pushAxes(vals, "pelvis-follow", false);
  }

  // 在视频真实区域内绘制：骨骼 + 尾迹 + 局部坐标轴 + 青色 PELVIS 圆环 + 动态随动引线
  const vr = _pelvisVideoRect(v, cw, ch);
  const toScreen = (nx, ny) => [vr.x + nx * vr.w, vr.y + ny * vr.h];
  const pxy = p.pelvis_xy[idx] || [0.5, 0.5];
  const [px, py] = toScreen(pxy[0], pxy[1]);

  // 1) 轻量躯干/下肢骨架（VIS_KP_INDICES: 0=LSh,1=RSh,2=LHip,3=RHip,4=LKnee,5=RKnee,6=LAnk,7=RAnk）
  if ($("#pelvis-show-skel")?.checked && p.skel_2d && p.skel_2d[idx]) {
    const sk = p.skel_2d[idx];
    const pairs = [[0,1],[0,2],[1,3],[2,3],[2,4],[4,6],[3,5],[5,7]];
    ctx.save();
    ctx.strokeStyle = "rgba(120, 210, 255, 0.55)";
    ctx.lineWidth = 2;
    for (const [i0, i1] of pairs) {
      const a = sk[i0], b = sk[i1];
      if (!a || !b || (a[0] === 0 && a[1] === 0) || (b[0] === 0 && b[1] === 0)) continue;
      const [x0, y0] = toScreen(a[0], a[1]);
      const [x1, y1] = toScreen(b[0], b[1]);
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    }
    ctx.fillStyle = "rgba(180, 235, 255, 0.85)";
    for (const pt of sk) {
      if (!pt || (pt[0] === 0 && pt[1] === 0)) continue;
      const [jx, jy] = toScreen(pt[0], pt[1]);
      ctx.beginPath(); ctx.arc(jx, jy, 3, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
  }

  // 2) 骨盆运动轨迹尾迹（最近 25 帧）
  if ($("#pelvis-show-trail")?.checked) {
    const t0 = Math.max(0, idx - 25);
    ctx.save();
    for (let k = t0 + 1; k <= idx; k++) {
      const a = p.pelvis_xy[k - 1], b = p.pelvis_xy[k];
      if (!a || !b) continue;
      const alpha = ((k - t0) / 25) * 0.75;
      const [x0, y0] = toScreen(a[0], a[1]);
      const [x1, y1] = toScreen(b[0], b[1]);
      ctx.strokeStyle = `rgba(79, 240, 210, ${alpha.toFixed(2)})`;
      ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    }
    ctx.restore();
  }

  // 3) 骨盆局部坐标系正交轴矢量 (e_x 髋轴, e_y 脊柱纵轴)
  if ($("#pelvis-show-axes")?.checked && p.pelvis_axes_2d && p.pelvis_axes_2d[idx]) {
    const [ex, ey] = p.pelvis_axes_2d[idx];
    const len = 34;
    ctx.save();
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = "#f59e0b";
    ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px + ex[0] * len, py + ex[1] * len); ctx.stroke();
    ctx.strokeStyle = "#34d399";
    ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px + ey[0] * len, py + ey[1] * len); ctx.stroke();
    ctx.restore();
  }

  // 4) 青色 PELVIS 追踪圆环 + 演示视频同款动态随动引线连至左下角 3D SR6 小窗
  if ($("#pelvis-show-ring")?.checked) {
    const pip = $("#pelvis-sr6-pip");
    if (pip && pip.style.display !== "none") {
      const sr = stage.getBoundingClientRect();
      const pr = pip.getBoundingClientRect();
      const ax = (pr.right - sr.left);
      const ay = (pr.top - sr.top) + pr.height * 0.48;
      ctx.save();
      ctx.strokeStyle = "rgba(180, 225, 245, 0.72)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(px, py);
      ctx.stroke();
      ctx.restore();
    }
    ctx.save();
    ctx.shadowColor = "rgba(72, 245, 215, 0.9)";
    ctx.shadowBlur = 12;
    ctx.strokeStyle = "#52f7dc";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(px, py, 9, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = "#08202c";
    ctx.beginPath();
    ctx.arc(px, py, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

function _pelvisLoop() {
  PELVIS.rafId = null;
  const v = $("#pelvis-video");
  if (!v || st.activeView !== "pelvis") return;
  _pelvisDrawCurrentFrame();
  if (!v.paused && !v.ended) {
    PELVIS.rafId = requestAnimationFrame(_pelvisLoop);
  }
}

(function bindPelvisEvents() {
  const v = $("#pelvis-video");
  if (v) {
    v.addEventListener("play", () => { if (!PELVIS.rafId) PELVIS.rafId = requestAnimationFrame(_pelvisLoop); });
    v.addEventListener("pause", () => {
      if (PELVIS.rafId) { cancelAnimationFrame(PELVIS.rafId); PELVIS.rafId = null; }
      _pelvisDrawCurrentFrame();
      if ($("#pelvis-osr-sync")?.checked && OSR_BRIDGE.connected) OSR_BRIDGE.hold();
    });
    v.addEventListener("seeked", _pelvisDrawCurrentFrame);
    v.addEventListener("loadedmetadata", _pelvisDrawCurrentFrame);
  }
  $("#pelvis-search")?.addEventListener("input", _pelvisPopulateVideos);
  $("#pelvis-video-sel")?.addEventListener("change", e => {
    if (e.target.value) _pelvisSelectVideo(Number(e.target.value));
  });
  $("#pelvis-btn-analyze")?.addEventListener("click", () => _pelvisStartAnalyze(false));
  $("#pelvis-btn-reextract")?.addEventListener("click", () => _pelvisStartAnalyze(true));
  $("#pelvis-btn-open-editor")?.addEventListener("click", () => {
    if (PELVIS.vid == null) return;
    loadFunscriptTool(PELVIS.vid);
    switchView("funscript", { skipLoad: true });
  });
  $("#pelvis-btn-writeback")?.addEventListener("click", async () => {
    if (PELVIS.vid == null || !PELVIS.preview) return;
    if (!confirm("确定将当前骨盆随动 6 轴脚本写回原视频目录？（已有脚本会自动备份快照）")) return;
    const r = await post(`/api/pelvis/writeback/${PELVIS.vid}`, _pelvisReadParams());
    if (!r || !r.ok) { alert("写回失败：" + ((r && r.error) || "未知错误")); return; }
    alert("已成功写回 6 轴骨盆随动脚本：\n" + (r.written || []).join("、"));
    markDataDirty();
  });
  $("#pelvis-speed")?.addEventListener("change", e => {
    const v = $("#pelvis-video");
    if (v) v.playbackRate = parseFloat(e.target.value) || 1;
  });
  $("#pelvis-show-pip")?.addEventListener("change", e => {
    const pip = $("#pelvis-sr6-pip");
    if (pip) pip.style.display = e.target.checked ? "flex" : "none";
    _pelvisDrawCurrentFrame();
  });
  ["#pelvis-show-ring", "#pelvis-show-axes", "#pelvis-show-skel", "#pelvis-show-trail"].forEach(s => {
    $(s)?.addEventListener("change", _pelvisDrawCurrentFrame);
  });
  const bindPlvRange = (id, vid, d) => {
    const el = $(id), vl = $(vid);
    if (!el) return;
    el.addEventListener("input", () => {
      if (vl) vl.textContent = d > 0 ? Number(el.value).toFixed(d) : String(Math.round(Number(el.value)));
      _pelvisScheduleSolve();
    });
  };
  bindPlvRange("#plv-pos", "#plv-pos-v", 2);
  bindPlvRange("#plv-flow", "#plv-flow-v", 2);
  bindPlvRange("#plv-rot", "#plv-rot-v", 2);
  bindPlvRange("#plv-trans", "#plv-trans-v", 2);
  bindPlvRange("#plv-smooth", "#plv-smooth-v", 0);
  bindPlvRange("#plv-drift", "#plv-drift-v", 2);
  bindPlvRange("#plv-spd", "#plv-spd-v", 0);
  const ancEl = $("#plv-anchor"), ancVl = $("#plv-anchor-v");
  if (ancEl) {
    ancEl.addEventListener("input", () => {
      const val = Number(ancEl.value);
      if (ancVl) ancVl.textContent = (val >= 0 ? "+" : "") + val.toFixed(2);
      _pelvisScheduleSolve();
    });
  }
  $("#plv-inv-l0")?.addEventListener("change", _pelvisScheduleSolve);
})();

// ---- 窗口接管与真全屏控制（无边框自定义标题栏 + 拖拽/缩放/最大化/真全屏/托盘关闭 + 视频全屏联动） ----
const WIN_FS = { active: false, maximized: false, desktop: false, frameless: false, beforeElFs: false };
function _winSyncChrome() {
  document.body.classList.toggle("is-frameless", !!WIN_FS.frameless);
  document.body.classList.toggle("win-fullscreen", !!WIN_FS.active);
  document.body.classList.toggle("win-maximized", !!WIN_FS.maximized);
  const b = $("#btn-fullscreen");
  if (b) b.textContent = WIN_FS.active ? "✕ 退出全屏" : "⛶ 全屏";
  const ico = $("#wtb-max-ico");
  if (ico) {
    ico.innerHTML = WIN_FS.maximized
      ? '<path d="M5 5V3h8v8h-2"/><rect x="3" y="5" width="8" height="8" rx="1"/>'
      : '<rect x="3" y="3" width="10" height="10" rx="1"/>';
  }
}
// WebView2 桌面模式零拷贝直读标志（仅在独立桌面窗口且虚拟域名挂载成功时启用，外部浏览器自动走 HTTP）
window._WV2_DIRECT_OK = false;
function _lookupVideoObj(vOrId) {
  if (vOrId && typeof vOrId === "object") return vOrId;
  const id = Number(vOrId);
  return (st && st.videoMap && Number.isFinite(id)) ? st.videoMap.get(id) : null;
}
function mediaVideoUrl(vOrId, directOverride) {
  const obj = _lookupVideoObj(vOrId);
  const id = (vOrId && typeof vOrId === "object") ? vOrId.id : vOrId;
  const direct = directOverride || (obj && obj.direct_video) || "";
  return (window._WV2_DIRECT_OK && direct) ? direct : ("/api/video/" + id);
}
function mediaPreviewUrl(vOrId) {
  const obj = _lookupVideoObj(vOrId);
  const id = (vOrId && typeof vOrId === "object") ? vOrId.id : vOrId;
  const direct = (vOrId && typeof vOrId === "object" && vOrId.direct_preview) || (obj && obj.direct_preview) || "";
  return (window._WV2_DIRECT_OK && direct) ? direct : ("/api/preview_video/" + id);
}
function mediaThumbUrl(vOrId) {
  const obj = _lookupVideoObj(vOrId);
  const id = (vOrId && typeof vOrId === "object") ? vOrId.id : vOrId;
  const direct = (vOrId && typeof vOrId === "object" && vOrId.direct_thumb) || (obj && obj.direct_thumb) || "";
  return (window._WV2_DIRECT_OK && direct) ? direct : ("/api/thumb/" + id);
}
function setVideoSrc(videoEl, vOrId, directOverride) {
  if (!videoEl) return;
  const id = (vOrId && typeof vOrId === "object") ? vOrId.id : vOrId;
  const fallback = "/api/video/" + id;
  const url = mediaVideoUrl(vOrId, directOverride);
  videoEl.onerror = (url !== fallback)
    ? () => { videoEl.onerror = null; videoEl.src = fallback; }
    : null;
  videoEl.src = url;
}

async function _winInitState() {
  try {
    const r = await api("/api/window/state");
    if (r && r.ok) {
      WIN_FS.desktop = !!r.desktop;
      WIN_FS.frameless = !!r.frameless;
      WIN_FS.active = !!r.fullscreen;
      WIN_FS.maximized = !!r.maximized;
      WIN_FS.virtualHosts = !!r.virtual_hosts;
      // 桌面模式下等待 pywebviewready（通常几毫秒内完成），确保首屏渲染前就启用零拷贝直读
      if (r.desktop && r.virtual_hosts && !window.pywebview) {
        await new Promise(resolve => {
          let done = false;
          const fin = () => { if (!done) { done = true; resolve(); } };
          window.addEventListener("pywebviewready", fin, { once: true });
          setTimeout(fin, 180);
        });
      }
      window._WV2_DIRECT_OK = !!(window.pywebview && r.desktop && r.virtual_hosts);
      _winSyncChrome();
    }
  } catch (e) {}
}
window.addEventListener("pywebviewready", () => {
  if (WIN_FS.desktop && WIN_FS.virtualHosts) window._WV2_DIRECT_OK = true;
});
async function toggleWindowMaximize(target) {
  try {
    const r = await post("/api/window/control", { action: "maximize", value: target === undefined ? "toggle" : target });
    if (r && r.desktop) {
      WIN_FS.desktop = true;
      WIN_FS.active = !!r.fullscreen;
      WIN_FS.maximized = !!r.maximized;
      _winSyncChrome();
    }
  } catch (e) {}
}
async function toggleWindowFullscreen(target) {
  try {
    const r = await post("/api/window/fullscreen", { fullscreen: target === undefined ? "toggle" : target });
    if (r && r.desktop) {
      WIN_FS.desktop = true;
      WIN_FS.active = !!r.fullscreen;
      if (r.maximized !== undefined) WIN_FS.maximized = !!r.maximized;
      _winSyncChrome();
      return;
    }
  } catch (e) {}
  // 浏览器模式兜底 HTML5 全屏
  try {
    const want = target === undefined ? !document.fullscreenElement : !!target;
    if (want && !document.fullscreenElement) await document.documentElement.requestFullscreen();
    else if (!want && document.fullscreenElement) await document.exitFullscreen();
    WIN_FS.active = !!document.fullscreenElement;
    _winSyncChrome();
  } catch (e) {}
}
$("#btn-fullscreen")?.addEventListener("click", () => toggleWindowFullscreen());
$("#wtb-fs")?.addEventListener("click", () => toggleWindowFullscreen());
$("#wtb-exit-fs")?.addEventListener("click", () => toggleWindowFullscreen(false));
$("#wtb-max")?.addEventListener("click", () => toggleWindowMaximize());
$("#wtb-min")?.addEventListener("click", () => {
  if (window.pywebview?.api?.minimize) window.pywebview.api.minimize();
  else post("/api/window/control", { action: "minimize" }).catch(() => {});
});
$("#wtb-close")?.addEventListener("click", () => {
  if (window.pywebview?.api?.close) window.pywebview.api.close();
  else post("/api/window/control", { action: "close" }).catch(() => {});
});
const _wtbDrag = $("#wtb-drag");
if (_wtbDrag) {
  _wtbDrag.addEventListener("mousedown", e => {
    if (e.button !== 0 || e.detail >= 2) return;
    if (WIN_FS.active) return;
    e.preventDefault();
    if (window.pywebview?.api?.start_drag) {
      window.pywebview.api.start_drag();
    } else {
      post("/api/window/control", { action: "drag" }).catch(() => {});
    }
    if (WIN_FS.maximized) {
      const onUp = () => {
        window.removeEventListener("mouseup", onUp);
        setTimeout(_winInitState, 40);
      };
      window.addEventListener("mouseup", onUp);
    }
  });
  _wtbDrag.addEventListener("dblclick", () => toggleWindowMaximize());
}
document.querySelectorAll("#win-resize-handles .w-rsz").forEach(el => {
  el.addEventListener("mousedown", e => {
    if (e.button !== 0) return;
    e.preventDefault();
    const edge = el.dataset.edge;
    if (!edge) return;
    if (window.pywebview?.api?.start_resize) {
      window.pywebview.api.start_resize(edge);
    } else {
      post("/api/window/control", { action: "resize", value: edge }).catch(() => {});
    }
  });
});
window.addEventListener("keydown", e => {
  if (e.key === "F11") {
    e.preventDefault();
    toggleWindowFullscreen();
  } else if (e.key === "Escape" && WIN_FS.desktop && WIN_FS.active && !document.fullscreenElement) {
    const hasModal = !!document.querySelector(".modal.on, .cmp-modal.on");
    if (!hasModal) toggleWindowFullscreen(false);
  }
});
document.addEventListener("fullscreenchange", () => {
  const hasEl = !!document.fullscreenElement;
  // 进出全屏立即回收/恢复上一屏动图、音频、隐藏视图与 6 轴状态
  syncMediaPlayback();
  if (!hasEl) {
    if (typeof PLAYER !== "undefined" && PLAYER.lastVals) _playerUpdateAxesUI(PLAYER.lastVals, true);
    if (typeof EXT_PLAYER !== "undefined" && EXT_PLAYER.lastVals) _extPlayerUpdateAxesUI(EXT_PLAYER.lastVals, true);
  }
  if (hasEl) {
    WIN_FS.beforeElFs = WIN_FS.active;
    post("/api/window/fullscreen", { fullscreen: true }).then(r => {
      if (r && r.desktop) { WIN_FS.desktop = true; WIN_FS.active = !!r.fullscreen; _winSyncChrome(); }
    }).catch(() => {});
  } else {
    if (WIN_FS.desktop && !WIN_FS.beforeElFs) {
      post("/api/window/fullscreen", { fullscreen: false }).then(r => {
        if (r && r.desktop) { WIN_FS.active = !!r.fullscreen; if (r.maximized !== undefined) WIN_FS.maximized = !!r.maximized; _winSyncChrome(); }
      }).catch(() => {});
    } else if (!WIN_FS.desktop) {
      WIN_FS.active = false;
      _winSyncChrome();
    }
  }
});
window.addEventListener("message", ev => {
  const d = ev && ev.data;
  if (!d || d.type !== "dc-fullscreen") return;
  if (d.action === "toggle") toggleWindowFullscreen();
  else if (d.action === "enter") {
    WIN_FS.beforeElFs = WIN_FS.active;
    toggleWindowFullscreen(true);
  } else if (d.action === "exit" && !WIN_FS.beforeElFs) {
    toggleWindowFullscreen(false);
  }
});

// ================= 文件系统管理（虚拟目录树 + 直连真实文件与伴生资产操作） =================
const FM = {
  items: [],
  roots: [],
  diskTree: [],
  vfolders: [],
  summary: null,
  filterType: "smart",     // "smart" | "vfolder" | "disk"
  filterKey: "all",        // smart key | vfolder id | disk dir path
  viewMode: "list",        // "list" | "grid"
  selectedIds: new Set(),
  activeId: null,
  activeDetail: null,
  dragIds: [],
};

function _fmFmtBytes(n) {
  n = Number(n) || 0;
  if (n < 1024) return n + " B";
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
  if (n < 1024 * 1024 * 1024) return (n / (1024 * 1024)).toFixed(1) + " MB";
  return (n / (1024 * 1024 * 1024)).toFixed(2) + " GB";
}
function _fmAxes(it) {
  if (!it || !it.funscript_axes) return [];
  if (Array.isArray(it.funscript_axes)) return it.funscript_axes;
  if (typeof it.funscript_axes === "string") {
    try {
      const p = JSON.parse(it.funscript_axes);
      if (Array.isArray(p)) return p;
    } catch {}
    return it.funscript_axes.split(",").map(s => s.trim()).filter(Boolean);
  }
  return [];
}
function fmPrompt(title, defaultVal = "", desc = "") {
  return new Promise(resolve => {
    const m = $("#fm-prompt-modal");
    const t = $("#fm-prompt-title");
    const d = $("#fm-prompt-desc");
    const inp = $("#fm-prompt-input");
    const okBtn = $("#fm-prompt-ok");
    const cBtn = $("#fm-prompt-cancel");
    if (!m || !inp) { resolve(null); return; }
    t.textContent = title || "输入";
    if (desc) { d.textContent = desc; d.style.display = ""; }
    else { d.textContent = ""; d.style.display = "none"; }
    inp.value = defaultVal || "";
    m.style.display = "flex";
    const done = val => {
      m.style.display = "none";
      okBtn.onclick = null; cBtn.onclick = null; m.onclick = null; inp.onkeydown = null;
      resolve(val);
    };
    okBtn.onclick = () => done(inp.value);
    cBtn.onclick = () => done(null);
    m.onclick = e => { if (e.target === m) done(null); };
    inp.onkeydown = e => {
      if (e.key === "Enter") { e.preventDefault(); done(inp.value); }
      else if (e.key === "Escape") { e.preventDefault(); done(null); }
    };
    setTimeout(() => { inp.focus(); inp.select(); }, 20);
  });
}
function _fmNorm(p) {
  return String(p || "").replace(/\//g, "\\").replace(/\\+$/, "").toLowerCase();
}
function _fmVFolderDescendants(fid) {
  const set = new Set([Number(fid)]);
  let changed = true;
  while (changed) {
    changed = false;
    for (const f of FM.vfolders) {
      if (f.parent_id != null && set.has(Number(f.parent_id)) && !set.has(Number(f.id))) {
        set.add(Number(f.id));
        changed = true;
      }
    }
  }
  return set;
}
function _fmVFolderFullPath(fid) {
  const map = new Map(FM.vfolders.map(f => [Number(f.id), f]));
  const parts = [];
  let cur = map.get(Number(fid));
  let guard = 0;
  while (cur && guard++ < 20) {
    parts.unshift(cur.name);
    cur = cur.parent_id != null ? map.get(Number(cur.parent_id)) : null;
  }
  return parts.join(" / ");
}

async function fmLoadOverview(keepActive = true) {
  const d = await api("/api/fs/overview");
  if (!d || !d.ok) {
    const wrap = $("#fm-list-wrap");
    if (wrap) wrap.innerHTML = `<div class="fm-insp-empty">${esc((d && d.error) || "请先在设置页配置缓存目录")}</div>`;
    return;
  }
  FM.items = d.items || [];
  FM.roots = d.roots || [];
  FM.diskTree = d.disk_tree || [];
  FM.vfolders = d.virtual_folders || [];
  FM.summary = d.summary || {};
  const validIds = new Set(FM.items.map(x => x.id));
  for (const id of [...FM.selectedIds]) if (!validIds.has(id)) FM.selectedIds.delete(id);
  if (!keepActive || !validIds.has(FM.activeId)) {
    FM.activeId = null;
    FM.activeDetail = null;
  }
  fmRenderStats();
  fmRenderTrees();
  fmRenderList();
  if (FM.activeId != null) await fmLoadInspector(FM.activeId);
  else fmRenderInspector();
}

function fmRenderStats() {
  const el = $("#fm-stats");
  if (!el || !FM.summary) return;
  const s = FM.summary;
  el.innerHTML = `
    <span class="fm-stat-pill">视频 ${s.total_videos || 0}</span>
    <span class="fm-stat-pill">总占用 ${_fmFmtBytes(s.total_video_bytes)}</span>
    <span class="fm-stat-pill ${(s.total_cache_bytes || 0) > 200*1024*1024 ? "warn" : ""}">缓存 ${_fmFmtBytes(s.total_cache_bytes)}</span>
    ${(s.missing_count || 0) > 0 ? `<span class="fm-stat-pill bad">⚠ 缺失 ${s.missing_count}</span>` : ""}
  `;
}

function fmRenderTrees() {
  const s = FM.summary || {};
  const unfiled = FM.items.filter(x => !(x.vfolder_ids && x.vfolder_ids.length)).length;
  const smarts = [
    { key: "all", icon: "🗂", name: "全部文件", cnt: s.total_videos || 0 },
    { key: "unfiled", icon: "📥", name: "未归入虚拟目录", cnt: unfiled },
    { key: "with_script", icon: "📜", name: "已有伴生脚本", cnt: s.with_script_count || 0 },
    { key: "no_script", icon: "📄", name: "暂无脚本", cnt: s.without_script_count || 0 },
    { key: "has_cache", icon: "⚡", name: "含 AI / 骨盆缓存", cnt: s.with_ai_or_pelvis || 0 },
    { key: "missing", icon: "⚠", name: "源文件缺失", cnt: s.missing_count || 0 },
  ];
  $("#fm-smart-list").innerHTML = smarts.map(x => `
    <div class="fm-node ${FM.filterType === "smart" && FM.filterKey === x.key ? "active" : ""}" data-fm-smart="${x.key}">
      <span>${x.icon}</span>
      <span class="fm-node-name">${x.name}</span>
      <span class="fm-node-cnt">${x.cnt}</span>
    </div>
  `).join("");

  // 虚拟目录树
  const vfEl = $("#fm-vfolder-tree");
  if (!FM.vfolders.length) {
    vfEl.innerHTML = `<div class="muted" style="font-size:11px;padding:4px 8px">暂无虚拟目录，点右上角「＋ 新建」可自由归类整理（不改动硬盘路径）</div>`;
  } else {
    const byParent = new Map();
    for (const f of FM.vfolders) {
      const pk = f.parent_id == null ? 0 : Number(f.parent_id);
      if (!byParent.has(pk)) byParent.set(pk, []);
      byParent.get(pk).push(f);
    }
    const vfLines = [];
    const walkVf = (pid, depth) => {
      for (const f of (byParent.get(pid) || [])) {
        const desc = _fmVFolderDescendants(f.id);
        const cnt = FM.items.filter(it => (it.vfolder_ids || []).some(v => desc.has(Number(v)))).length;
        const active = FM.filterType === "vfolder" && Number(FM.filterKey) === Number(f.id);
        vfLines.push(`
          <div class="fm-node ${active ? "active" : ""}" style="padding-left:${8 + depth * 14}px" data-fm-vf="${f.id}">
            <span>📁</span>
            <span class="fm-node-name" title="${esc(f.name)}">${esc(f.name)}</span>
            <span class="fm-node-cnt">${cnt}</span>
            <span class="fm-node-acts">
              <button type="button" class="fm-ico-btn" data-vf-add="${f.id}" title="新建子目录">+</button>
              <button type="button" class="fm-ico-btn" data-vf-ren="${f.id}" title="重命名">✎</button>
              <button type="button" class="fm-ico-btn bad" data-vf-del="${f.id}" title="删除虚拟目录（不删视频）">✕</button>
            </span>
          </div>
        `);
        walkVf(Number(f.id), depth + 1);
      }
    };
    walkVf(0, 0);
    vfEl.innerHTML = vfLines.join("");
  }

  // 已导入真实目录树
  const diskEl = $("#fm-disk-tree");
  if (!FM.diskTree.length) {
    diskEl.innerHTML = `<div class="muted" style="font-size:11px;padding:4px 8px">尚未添加导入目录，点右上角「＋ 添加」</div>`;
  } else {
    const dLines = [];
    const walkDisk = (node, depth) => {
      const active = FM.filterType === "disk" && _fmNorm(FM.filterKey) === _fmNorm(node.path);
      const label = node.is_root ? node.path : node.name;
      dLines.push(`
        <div class="fm-node ${active ? "active" : ""}" style="padding-left:${8 + depth * 13}px;${node.exists ? "" : "opacity:.55"}" data-fm-disk="${esc(node.path)}">
          <span>${node.is_root ? "💾" : "📂"}</span>
          <span class="fm-node-name" title="${esc(node.path)}">${esc(label)}</span>
          <span class="fm-node-cnt">${node.total_count}</span>
          <span class="fm-node-acts">
            <button type="button" class="fm-ico-btn" data-dk-mkdir="${esc(node.path)}" title="在此新建真实子文件夹">+</button>
            <button type="button" class="fm-ico-btn" data-dk-open="${esc(node.path)}" title="在资源管理器中打开">↗</button>
            ${node.is_root && !node.inferred ? `<button type="button" class="fm-ico-btn bad" data-dk-rmroot="${esc(node.path)}" title="移除导入根目录（不删硬盘文件）">✕</button>` : ""}
          </span>
        </div>
      `);
      for (const ch of (node.children || [])) walkDisk(ch, depth + 1);
    };
    for (const root of FM.diskTree) walkDisk(root, 0);
    diskEl.innerHTML = dLines.join("");
  }

  // 拖拽目标绑定：拖到虚拟目录 = 归入；拖到真实目录 = 移动真实文件及伴生脚本
  document.querySelectorAll("#fm-vfolder-tree .fm-node[data-fm-vf]").forEach(el => {
    el.addEventListener("dragover", e => { e.preventDefault(); el.classList.add("drag-over"); });
    el.addEventListener("dragleave", () => el.classList.remove("drag-over"));
    el.addEventListener("drop", async e => {
      e.preventDefault(); el.classList.remove("drag-over");
      const fid = Number(el.getAttribute("data-fm-vf"));
      if (!FM.dragIds.length || !fid) return;
      const r = await post("/api/fs/vfolder/assign", { video_ids: FM.dragIds, folder_id: fid });
      if (!r.ok) { alert(r.error || "归入失败"); return; }
      FM.dragIds = [];
      await fmLoadOverview(true);
    });
  });
  document.querySelectorAll("#fm-disk-tree .fm-node[data-fm-disk]").forEach(el => {
    el.addEventListener("dragover", e => { e.preventDefault(); el.classList.add("drag-over"); });
    el.addEventListener("dragleave", () => el.classList.remove("drag-over"));
    el.addEventListener("drop", async e => {
      e.preventDefault(); el.classList.remove("drag-over");
      const dest = el.getAttribute("data-fm-disk");
      const ids = [...FM.dragIds];
      FM.dragIds = [];
      if (!ids.length || !dest) return;
      if (!confirm(`确定将选中的 ${ids.length} 个视频及其同级全部 .funscript 真实移动到：\n${dest}\n\n（数据库路径会自动同步更新）`)) return;
      await fmDoRealMove(ids, dest);
    });
  });
}

function _fmFilteredItems() {
  let list = FM.items;
  if (FM.filterType === "smart") {
    if (FM.filterKey === "unfiled") list = list.filter(x => !(x.vfolder_ids && x.vfolder_ids.length));
    else if (FM.filterKey === "with_script") list = list.filter(x => x.funscript_count > 0);
    else if (FM.filterKey === "no_script") list = list.filter(x => !x.funscript_count);
    else if (FM.filterKey === "has_cache") list = list.filter(x => x.has_ai_cache || x.has_pelvis_cache);
    else if (FM.filterKey === "missing") list = list.filter(x => !x.exists);
  } else if (FM.filterType === "vfolder") {
    const desc = _fmVFolderDescendants(FM.filterKey);
    list = list.filter(x => (x.vfolder_ids || []).some(v => desc.has(Number(v))));
  } else if (FM.filterType === "disk") {
    const base = _fmNorm(FM.filterKey);
    list = list.filter(x => {
      const d = _fmNorm(x.dir);
      return d === base || d.startsWith(base + "\\");
    });
  }
  const q = ($("#fm-search")?.value || "").trim().toLowerCase();
  if (q) {
    list = list.filter(x =>
      x.name.toLowerCase().includes(q) ||
      x.dir.toLowerCase().includes(q) ||
      _fmAxes(x).some(a => String(a).toLowerCase().includes(q))
    );
  }
  const sort = $("#fm-sort")?.value || "mtime_desc";
  const out = [...list];
  if (sort === "name_asc") out.sort((a, b) => a.name.localeCompare(b.name, "zh-CN"));
  else if (sort === "size_desc") out.sort((a, b) => (b.size || 0) - (a.size || 0));
  else if (sort === "cache_desc") out.sort((a, b) => (b.cache_bytes || 0) - (a.cache_bytes || 0));
  else if (sort === "dur_desc") out.sort((a, b) => (b.duration || 0) - (a.duration || 0));
  else out.sort((a, b) => (b.mtime_ts || 0) - (a.mtime_ts || 0));
  return out;
}

function fmUpdateCrumbAndBatch(visibleItems) {
  const crumb = $("#fm-crumb");
  if (crumb) {
    if (FM.filterType === "smart") {
      const map = { all: "🗂 全部文件", unfiled: "📥 未归入虚拟目录", with_script: "📜 已有伴生脚本", no_script: "📄 暂无脚本", has_cache: "⚡ 含 AI / 骨盆缓存", missing: "⚠ 源文件缺失" };
      crumb.textContent = `${map[FM.filterKey] || "文件管理"} (${visibleItems.length})`;
    } else if (FM.filterType === "vfolder") {
      crumb.textContent = `📂 ${_fmVFolderFullPath(FM.filterKey) || "虚拟目录"} (${visibleItems.length})`;
    } else {
      crumb.textContent = `💾 ${FM.filterKey} (${visibleItems.length})`;
    }
  }
  const bar = $("#fm-batch");
  if (bar) {
    bar.classList.toggle("show", FM.selectedIds.size > 0);
    $("#fm-batch-cnt").textContent = `已选 ${FM.selectedIds.size} 项`;
    const unvf = $("#fm-batch-unvfolder");
    if (unvf) unvf.style.display = FM.filterType === "vfolder" ? "" : "none";
  }
}

function fmRenderList() {
  const wrap = $("#fm-list-wrap");
  if (!wrap) return;
  const list = _fmFilteredItems();
  fmUpdateCrumbAndBatch(list);
  if (!list.length) {
    wrap.innerHTML = `<div class="fm-insp-empty">当前视图下没有匹配的视频文件</div>`;
    return;
  }
  const vfMap = new Map(FM.vfolders.map(f => [Number(f.id), f.name]));
  if (FM.viewMode === "grid") {
    wrap.innerHTML = `<div class="fm-grid">${list.map(it => {
      const sel = FM.selectedIds.has(it.id);
      const act = FM.activeId === it.id;
      const axHtml = _fmAxes(it).slice(0, 6).map(a => `<span class="fm-tag ax">${esc(a)}</span>`).join("");
      return `
        <div class="fm-card ${act ? "selected" : ""}" draggable="true" data-fm-id="${it.id}">
          <div class="fm-card-img">
            <input type="checkbox" class="fm-card-chk" data-fm-chk="${it.id}" ${sel ? "checked" : ""}>
            <img loading="lazy" src="${mediaThumbUrl(it.id)}" onerror="this.onerror=null;this.src='/api/thumb/${it.id}'" alt="">
          </div>
          <div class="fm-card-body">
            <div class="fm-fname" title="${esc(it.name)}">${it.exists ? "" : '<span class="fm-tag miss">缺失</span> '}${esc(it.name)}</div>
            <div class="muted" style="font-size:11px;display:flex;justify-content:space-between">
              <span>${_fmFmtBytes(it.size)} · ${fmtDurationSec(it.duration)}</span>
              <span>缓存 ${_fmFmtBytes(it.cache_bytes)}</span>
            </div>
            <div class="fm-tags">${axHtml || '<span class="muted" style="font-size:10px">无脚本</span>'}</div>
          </div>
        </div>
      `;
    }).join("")}</div>`;
  } else {
    wrap.innerHTML = `
      <table class="fm-table">
        <thead>
          <tr>
            <th style="width:28px"><input type="checkbox" id="fm-chk-all" ${list.length && list.every(x => FM.selectedIds.has(x.id)) ? "checked" : ""}></th>
            <th style="width:66px">预览</th>
            <th>文件名 / 路径 / 虚拟归类</th>
            <th style="width:82px">体积</th>
            <th style="width:64px">时长</th>
            <th style="width:150px">伴生脚本</th>
            <th style="width:92px">缓存占用</th>
            <th style="width:138px">直连操作</th>
          </tr>
        </thead>
        <tbody>
          ${list.map(it => {
            const sel = FM.selectedIds.has(it.id);
            const act = FM.activeId === it.id;
            const vfHtml = (it.vfolder_ids || []).map(fid => `<span class="fm-tag">📁 ${esc(vfMap.get(Number(fid)) || fid)}</span>`).join("");
            const axHtml = _fmAxes(it).map(a => `<span class="fm-tag ax">${esc(a)}</span>`).join("");
            const cTags = [it.has_ai_cache ? "AI" : "", it.has_pelvis_cache ? "骨盆" : ""].filter(Boolean).join("/");
            return `
              <tr class="fm-row ${act ? "selected" : ""} ${it.exists ? "" : "missing"}" draggable="true" data-fm-id="${it.id}">
                <td><input type="checkbox" data-fm-chk="${it.id}" ${sel ? "checked" : ""}></td>
                <td><img class="fm-thumb" loading="lazy" src="${mediaThumbUrl(it.id)}" onerror="this.onerror=null;this.src='/api/thumb/${it.id}'" alt=""></td>
                <td>
                  <div class="fm-fname" title="${esc(it.name)}">${it.exists ? "" : '<span class="fm-tag miss">源文件缺失</span> '}${esc(it.name)}</div>
                  <div class="fm-fdir" title="${esc(it.dir)}">${esc(it.dir)}</div>
                  ${vfHtml ? `<div class="fm-tags">${vfHtml}</div>` : ""}
                </td>
                <td style="font-variant-numeric:tabular-nums">${it.exists ? _fmFmtBytes(it.size) : "-"}</td>
                <td style="font-variant-numeric:tabular-nums">${fmtDurationSec(it.duration)}</td>
                <td><div class="fm-tags">${axHtml || '<span class="muted" style="font-size:11px">无</span>'}</div></td>
                <td style="font-variant-numeric:tabular-nums">
                  <span>${_fmFmtBytes(it.cache_bytes)}</span>
                  ${cTags ? `<div><span class="fm-tag cache">${cTags}</span></div>` : ""}
                </td>
                <td>
                  <div class="fm-quick">
                    <button type="button" class="ghost" data-fm-act="play" data-id="${it.id}" title="播放">▶</button>
                    <button type="button" class="ghost" data-fm-act="edit" data-id="${it.id}" title="脚本编辑器">✎</button>
                    <button type="button" class="ghost" data-fm-act="pelvis" data-id="${it.id}" title="骨盆随动">🦴</button>
                    <button type="button" class="ghost" data-fm-act="reveal" data-id="${it.id}" title="在资源管理器中定位">📂</button>
                  </div>
                </td>
              </tr>
            `;
          }).join("")}
        </tbody>
      </table>
    `;
  }

  // 行拖拽开始
  wrap.querySelectorAll("[draggable='true'][data-fm-id]").forEach(el => {
    el.addEventListener("dragstart", e => {
      const id = Number(el.getAttribute("data-fm-id"));
      FM.dragIds = FM.selectedIds.has(id) ? [...FM.selectedIds] : [id];
      e.dataTransfer.effectAllowed = "move";
      try { e.dataTransfer.setData("text/plain", FM.dragIds.join(",")); } catch {}
    });
  });
}

async function fmLoadInspector(videoId) {
  FM.activeId = Number(videoId);
  const insp = $("#fm-inspector");
  if (!insp) return;
  const d = await api("/api/fs/item/" + videoId);
  if (!d || !d.ok) {
    FM.activeDetail = null;
    fmRenderInspector();
    return;
  }
  FM.activeDetail = d;
  fmRenderInspector();
}

function fmRenderInspector() {
  const insp = $("#fm-inspector");
  if (!insp) return;
  const d = FM.activeDetail;
  if (!d) {
    insp.innerHTML = `<div class="fm-insp-empty">点击任意视频查看完整关联资产<br><span style="opacity:.7">（支持联动重命名、真实移动、伴生脚本管理、历史备份与缓存精准清理；也可直接拖拽视频到左侧虚拟目录或真实目录）</span></div>`;
    return;
  }
  const vfSet = new Set((d.vfolder_ids || []).map(Number));
  const c = d.cache || {};
  insp.innerHTML = `
    <div class="fm-insp-sec">
      <div class="fm-insp-title">
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(d.name)}">${esc(d.name)}</span>
        ${d.exists ? "" : '<span class="fm-tag miss">缺失</span>'}
      </div>
      <div style="aspect-ratio:16/9;background:#080a0f;border-radius:7px;overflow:hidden;border:1px solid var(--line)">
        <img src="${mediaThumbUrl(d.id)}" onerror="this.onerror=null;this.src='/api/thumb/${d.id}'" style="width:100%;height:100%;object-fit:contain;display:block">
      </div>
      <div class="row" style="gap:5px;flex-wrap:wrap">
        <button type="button" class="small" id="fm-in-play">▶ 播放</button>
        <button type="button" class="ghost small" id="fm-in-edit">✎ 脚本编辑</button>
        <button type="button" class="ghost small" id="fm-in-pelvis">🦴 骨盆随动</button>
        <button type="button" class="ghost small" id="fm-in-reveal">📂 定位文件</button>
      </div>
      <div class="fm-insp-kv">
        <span>真实路径</span><b>${esc(d.path)}</b>
        <span>文件体积</span><b>${d.exists ? _fmFmtBytes(d.size) : "源文件不存在"}</b>
        <span>画面参数</span><b>${d.width}×${d.height} · ${d.fps ? d.fps.toFixed(1) + " FPS" : "-"} · ${fmtDurationSec(d.duration)}</b>
        <span>修改时间</span><b>${esc(d.mtime || "-")}</b>
      </div>
      <div class="row" style="gap:5px;flex-wrap:wrap;padding-top:4px;border-top:1px solid #1d2332">
        ${d.exists ? `<button type="button" class="ghost small" id="fm-in-rename" title="同步重命名视频本体及全部同级 .funscript">✏ 联动重命名</button>` : ""}
        ${d.exists ? `<button type="button" class="ghost small" id="fm-in-move" title="将视频与全部伴生脚本移动到其他目录">📦 真实移动</button>` : ""}
        ${!d.exists ? `<button type="button" class="small" id="fm-in-relink">🔗 重新定位源文件</button>` : ""}
        <button type="button" class="ghost small" id="fm-in-rmlib">🗑 移出库</button>
        <button type="button" class="btn-danger small" id="fm-in-recycle">♻ 回收站</button>
      </div>
    </div>

    <div class="fm-insp-sec">
      <div class="fm-insp-title">
        <span>📂 虚拟目录归属</span>
        <button type="button" class="ghost small" id="fm-in-newvf" style="padding:2px 6px;font-size:11px">＋ 新建</button>
      </div>
      ${FM.vfolders.length ? `
        <div class="fm-vf-checks">
          ${FM.vfolders.map(f => {
            const on = vfSet.has(Number(f.id));
            return `<label class="fm-vf-chip ${on ? "on" : ""}" data-in-vf="${f.id}">
              <input type="checkbox" ${on ? "checked" : ""} style="display:none">
              <span>${on ? "✓ " : ""}${esc(_fmVFolderFullPath(f.id))}</span>
            </label>`;
          }).join("")}
        </div>
      ` : `<div class="muted" style="font-size:11px">暂无虚拟目录，点击「＋ 新建」创建</div>`}
    </div>

    <div class="fm-insp-sec">
      <div class="fm-insp-title">
        <span>📜 伴生脚本 (${(d.scripts || []).length} 个 · ${_fmFmtBytes(d.script_bytes)})</span>
        <button type="button" class="ghost small" id="fm-in-impscript" style="padding:2px 7px;font-size:11px">＋ 导入脚本</button>
      </div>
      <div class="fm-insp-list">
        ${(d.scripts || []).length ? d.scripts.map(sp => `
          <div class="fm-asset-row">
            <span class="fm-tag ax">${esc(sp.axis)}</span>
            <span class="fm-asset-name" title="${esc(sp.path)}">${esc(sp.name)}</span>
            <span class="fm-asset-sz">${_fmFmtBytes(sp.size)}</span>
            <button type="button" class="fm-ico-btn" data-sp-open="${esc(sp.path)}" title="资源管理器定位">📂</button>
            <button type="button" class="fm-ico-btn bad" data-sp-del="${esc(sp.path)}" title="删除到回收站">✕</button>
          </div>
        `).join("") : `<div class="muted" style="font-size:11px">当前同级目录暂无 .funscript 脚本</div>`}
      </div>
      ${d.source_backup && d.source_backup.exists ? `
        <div class="fm-asset-row" style="margin-top:2px">
          <span class="fm-asset-name" title="${esc(d.source_backup.path)}">🔒 源脚本备份 (${d.source_backup.count} 文件)</span>
          <span class="fm-asset-sz">${_fmFmtBytes(d.source_backup.bytes)}</span>
          <button type="button" class="fm-ico-btn" data-sp-open="${esc(d.source_backup.path)}" title="打开源备份目录">📂</button>
        </div>
      ` : ""}
    </div>

    <div class="fm-insp-sec">
      <div class="fm-insp-title">
        <span>🧹 缓存与历史备份 (${_fmFmtBytes(c.total_cache_bytes)})</span>
        <button type="button" class="ghost small" id="fm-in-clean-all" style="padding:2px 7px;font-size:11px" ${(c.total_cache_bytes || 0) ? "" : "disabled"}>全清缓存</button>
      </div>
      <div class="fm-insp-list">
        <div class="fm-asset-row">
          <span class="fm-asset-name">🎬 预览与缩略图缓存 (${c.media_count || 0})</span>
          <span class="fm-asset-sz">${_fmFmtBytes(c.media_bytes)}</span>
          <button type="button" class="fm-ico-btn" data-cln-scope="media" ${(c.media_bytes || 0) ? "" : "disabled"}>清</button>
        </div>
        <div class="fm-asset-row">
          <span class="fm-asset-name">✨ AI 脚本信号缓存 (${c.ai_count || 0})</span>
          <span class="fm-asset-sz">${_fmFmtBytes(c.ai_bytes)}</span>
          <button type="button" class="fm-ico-btn" data-cln-scope="ai" ${(c.ai_bytes || 0) ? "" : "disabled"}>清</button>
        </div>
        <div class="fm-asset-row">
          <span class="fm-asset-name">🦴 骨盆 GVHMR 缓存 (${c.pelvis_count || 0})</span>
          <span class="fm-asset-sz">${_fmFmtBytes(c.pelvis_bytes)}</span>
          <button type="button" class="fm-ico-btn" data-cln-scope="pelvis" ${(c.pelvis_bytes || 0) ? "" : "disabled"}>清</button>
        </div>
        <div class="fm-asset-row">
          <span class="fm-asset-name">🕘 写回历史版本 (${(d.history && d.history.count) || 0} 版)</span>
          <span class="fm-asset-sz">${_fmFmtBytes(c.history_bytes)}</span>
          <button type="button" class="fm-ico-btn" data-cln-scope="history" ${(c.history_bytes || 0) ? "" : "disabled"}>清</button>
        </div>
      </div>
    </div>
  `;

  // 绑定右侧检查器操作
  $("#fm-in-play")?.addEventListener("click", () => switchView("player", { videoId: d.id, autoplay: true }));
  $("#fm-in-edit")?.addEventListener("click", () => { loadFunscriptTool(d.id); switchView("funscript", { skipLoad: true }); });
  $("#fm-in-pelvis")?.addEventListener("click", async () => { await switchView("pelvis"); await _pelvisSelectVideo(d.id); });
  $("#fm-in-reveal")?.addEventListener("click", () => post("/api/fs/disk/reveal", { path: d.path }));
  $("#fm-in-rename")?.addEventListener("click", async () => {
    const next = await fmPrompt("联动重命名视频与伴生脚本", d.stem, `输入新文件名（不含扩展名 ${d.ext}，同级全部 .funscript 将自动同步改名）`);
    if (!next || next.trim() === d.stem) return;
    const r = await post("/api/fs/disk/rename", { video_id: d.id, new_stem: next.trim() });
    if (!r.ok) { alert(r.error || "重命名失败"); return; }
    markDataDirty();
    await fmLoadOverview(true);
    if (r.renamed_scripts && r.renamed_scripts.length) {
      alert(`已重命名为：${r.name}\n同步重命名脚本 ${r.renamed_scripts.length} 个`);
    }
  });
  $("#fm-in-move")?.addEventListener("click", async () => {
    const picked = await post("/api/pick_folder", {});
    let dest = picked && picked.ok ? picked.path : "";
    if (!dest) {
      if (picked && picked.error === "已取消") return;
      dest = (await fmPrompt("真实移动到目标目录", d.dir, "输入目标文件夹完整路径（同级 .funscript 将一起移动）")) || "";
    }
    if (!dest.trim()) return;
    await fmDoRealMove([d.id], dest.trim());
  });
  $("#fm-in-relink")?.addEventListener("click", async () => {
    const picked = await post("/api/pick_files", {});
    let np = picked && picked.ok && picked.paths && picked.paths[0] ? picked.paths[0] : "";
    if (!np) {
      if (picked && picked.error === "已取消") return;
      np = (await fmPrompt("重新定位源文件", d.path, "输入新的本地视频完整路径")) || "";
    }
    if (!np.trim()) return;
    const r = await post("/api/fs/disk/relink", { video_id: d.id, new_path: np.trim() });
    if (!r.ok) { alert(r.error || "重新关联失败"); return; }
    markDataDirty();
    await fmLoadOverview(true);
  });
  $("#fm-in-rmlib")?.addEventListener("click", () => fmDoDelete([d.id], "library_only"));
  $("#fm-in-recycle")?.addEventListener("click", () => fmDoDelete([d.id], "recycle"));
  $("#fm-in-newvf")?.addEventListener("click", async () => {
    const name = await fmPrompt("新建虚拟目录", "", "创建后会自动将当前视频归入该虚拟目录（不影响硬盘路径）");
    if (!name || !name.trim()) return;
    const r = await post("/api/fs/vfolder/create", { name: name.trim(), parent_id: null });
    if (!r.ok) { alert(r.error || "创建失败"); return; }
    await post("/api/fs/vfolder/assign", { video_ids: [d.id], folder_id: r.folder.id });
    await fmLoadOverview(true);
  });
  insp.querySelectorAll("[data-in-vf]").forEach(lbl => {
    lbl.addEventListener("click", async e => {
      e.preventDefault();
      const fid = Number(lbl.getAttribute("data-in-vf"));
      const next = new Set((d.vfolder_ids || []).map(Number));
      if (next.has(fid)) next.delete(fid); else next.add(fid);
      const r = await post("/api/fs/vfolder/assign", { video_id: d.id, folder_ids: [...next] });
      if (!r.ok) { alert(r.error || "更新失败"); return; }
      await fmLoadOverview(true);
    });
  });
  $("#fm-in-impscript")?.addEventListener("click", async () => {
    const picked = await post("/api/pick_files", {});
    if (!picked || !picked.ok || !picked.paths || !picked.paths.length) return;
    const r = await post("/api/fs/script/import", { video_id: d.id, paths: picked.paths });
    if (!r.ok) { alert(r.error || "导入失败"); return; }
    markDataDirty();
    await fmLoadOverview(true);
    alert(`已导入脚本：${(r.copied || []).join("、") || "无有效 .funscript"}`);
  });
  insp.querySelectorAll("[data-sp-open]").forEach(btn => {
    btn.addEventListener("click", () => post("/api/fs/disk/reveal", { path: btn.getAttribute("data-sp-open") }));
  });
  insp.querySelectorAll("[data-sp-del]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const sp = btn.getAttribute("data-sp-del");
      if (!confirm(`确定将伴生脚本移入 Windows 回收站？\n${sp}`)) return;
      const r = await post("/api/fs/script/delete", { video_id: d.id, script_path: sp });
      if (!r.ok) { alert(r.error || "删除失败"); return; }
      markDataDirty();
      await fmLoadOverview(true);
    });
  });
  insp.querySelectorAll("[data-cln-scope]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const sc = btn.getAttribute("data-cln-scope");
      const r = await post("/api/fs/cache/clean", { video_ids: [d.id], scopes: [sc] });
      if (!r.ok) { alert(r.error || "清理失败"); return; }
      await fmLoadOverview(true);
    });
  });
  $("#fm-in-clean-all")?.addEventListener("click", async () => {
    if (!confirm(`确定清理「${d.name}」的全部缓存与历史备份？（不会影响原视频与当前脚本）`)) return;
    const r = await post("/api/fs/cache/clean", { video_ids: [d.id], scopes: ["ai", "pelvis", "history", "media"] });
    if (!r.ok) { alert(r.error || "清理失败"); return; }
    await fmLoadOverview(true);
    alert(`已释放 ${_fmFmtBytes(r.freed_bytes)}（清理 ${r.deleted_files} 个文件）`);
  });
}

async function fmDoRealMove(ids, destDir) {
  const r = await post("/api/fs/disk/move", { video_ids: ids, dest_dir: destDir });
  if (!r.ok) { alert(r.error || "移动失败"); return; }
  markDataDirty();
  await fmLoadOverview(true);
  const movedN = (r.moved || []).length;
  const errTxt = (r.errors && r.errors.length) ? ("\n\n跳过/失败：\n" + r.errors.join("\n")) : "";
  alert(`已移动 ${movedN} 个视频及全部伴生脚本至：\n${destDir}${errTxt}`);
}

async function fmDoDelete(ids, mode) {
  const msg = mode === "recycle"
    ? `确定将选中的 ${ids.length} 个视频及其同级 .funscript 移入 Windows 回收站，并同步清除库记录与缓存？\n（可在系统回收站恢复）`
    : `确定将选中的 ${ids.length} 个视频移出库并清理应用缓存？\n（硬盘上的原视频文件不会被删除）`;
  if (!confirm(msg)) return;
  const r = await post("/api/fs/disk/delete", { video_ids: ids, mode });
  if (!r.ok) { alert(r.error || "删除失败"); return; }
  ids.forEach(i => FM.selectedIds.delete(i));
  markDataDirty();
  await fmLoadOverview(false);
}

// 顶栏与树交互绑定
(function initFileManagerBindings() {
  $("#fm-refresh-btn")?.addEventListener("click", () => fmLoadOverview(true));
  $("#fm-search")?.addEventListener("input", () => fmRenderList());
  $("#fm-sort")?.addEventListener("change", () => fmRenderList());
  $("#fm-toggle-insp")?.addEventListener("click", () => {
    $("#fm-inspector")?.classList.toggle("collapsed");
  });
  $("#fm-view-seg")?.addEventListener("click", e => {
    const b = e.target.closest("button[data-fmode]");
    if (!b) return;
    FM.viewMode = b.getAttribute("data-fmode");
    $("#fm-view-seg").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
    fmRenderList();
  });

  $("#fm-new-vfolder")?.addEventListener("click", async () => {
    const name = await fmPrompt("新建虚拟目录", "", "虚拟目录仅用于逻辑整理，不改动硬盘真实路径");
    if (!name || !name.trim()) return;
    const r = await post("/api/fs/vfolder/create", { name: name.trim(), parent_id: null });
    if (!r.ok) { alert(r.error || "创建失败"); return; }
    await fmLoadOverview(true);
  });
  $("#fm-add-root")?.addEventListener("click", async () => {
    const picked = await post("/api/pick_folder", {});
    let p = picked && picked.ok ? picked.path : "";
    if (!p) {
      if (picked && picked.error === "已取消") return;
      p = (await fmPrompt("添加导入根目录", "", "输入要导入的本地文件夹路径")) || "";
    }
    if (!p.trim()) return;
    const r = await post("/api/library/add", { path: p.trim() });
    if (!r.ok) { alert(r.error || "添加失败"); return; }
    markDataDirty();
    await fmLoadOverview(true);
  });

  // 左侧树点击委托
  $("#fm-tree")?.addEventListener("click", async e => {
    const btnAddVf = e.target.closest("[data-vf-add]");
    if (btnAddVf) {
      e.stopPropagation();
      const pid = Number(btnAddVf.getAttribute("data-vf-add"));
      const name = await fmPrompt("新建子虚拟目录", "", `上级目录：${_fmVFolderFullPath(pid)}`);
      if (!name || !name.trim()) return;
      const r = await post("/api/fs/vfolder/create", { name: name.trim(), parent_id: pid });
      if (!r.ok) { alert(r.error || "创建失败"); return; }
      await fmLoadOverview(true);
      return;
    }
    const btnRenVf = e.target.closest("[data-vf-ren]");
    if (btnRenVf) {
      e.stopPropagation();
      const fid = Number(btnRenVf.getAttribute("data-vf-ren"));
      const cur = FM.vfolders.find(x => Number(x.id) === fid);
      const name = await fmPrompt("重命名虚拟目录", cur ? cur.name : "");
      if (!name || !name.trim()) return;
      const r = await post("/api/fs/vfolder/rename", { id: fid, name: name.trim() });
      if (!r.ok) { alert(r.error || "重命名失败"); return; }
      await fmLoadOverview(true);
      return;
    }
    const btnDelVf = e.target.closest("[data-vf-del]");
    if (btnDelVf) {
      e.stopPropagation();
      const fid = Number(btnDelVf.getAttribute("data-vf-del"));
      if (!confirm("确定删除此虚拟目录及其子目录？（仅移除归类，绝不删除视频文件）")) return;
      await post("/api/fs/vfolder/delete", { id: fid });
      if (FM.filterType === "vfolder" && Number(FM.filterKey) === fid) {
        FM.filterType = "smart"; FM.filterKey = "all";
      }
      await fmLoadOverview(true);
      return;
    }
    const btnMkdir = e.target.closest("[data-dk-mkdir]");
    if (btnMkdir) {
      e.stopPropagation();
      const pdir = btnMkdir.getAttribute("data-dk-mkdir");
      const name = await fmPrompt("新建真实子文件夹", "", `将直接在硬盘创建子目录于：\n${pdir}`);
      if (!name || !name.trim()) return;
      const r = await post("/api/fs/disk/mkdir", { parent_dir: pdir, name: name.trim() });
      if (!r.ok) { alert(r.error || "创建失败"); return; }
      await fmLoadOverview(true);
      return;
    }
    const btnOpen = e.target.closest("[data-dk-open]");
    if (btnOpen) {
      e.stopPropagation();
      post("/api/fs/disk/reveal", { path: btnOpen.getAttribute("data-dk-open") });
      return;
    }
    const btnRmRoot = e.target.closest("[data-dk-rmroot]");
    if (btnRmRoot) {
      e.stopPropagation();
      const rp = btnRmRoot.getAttribute("data-dk-rmroot");
      if (!confirm(`从导入根目录列表移除：\n${rp}\n（不会删除硬盘文件）`)) return;
      await post("/api/library/remove", { path: rp });
      if (FM.filterType === "disk") { FM.filterType = "smart"; FM.filterKey = "all"; }
      markDataDirty();
      await fmLoadOverview(true);
      return;
    }

    const sm = e.target.closest("[data-fm-smart]");
    if (sm) { FM.filterType = "smart"; FM.filterKey = sm.getAttribute("data-fm-smart"); fmRenderTrees(); fmRenderList(); return; }
    const vf = e.target.closest("[data-fm-vf]");
    if (vf) { FM.filterType = "vfolder"; FM.filterKey = Number(vf.getAttribute("data-fm-vf")); fmRenderTrees(); fmRenderList(); return; }
    const dk = e.target.closest("[data-fm-disk]");
    if (dk) { FM.filterType = "disk"; FM.filterKey = dk.getAttribute("data-fm-disk"); fmRenderTrees(); fmRenderList(); return; }
  });

  // 中栏列表点击与双击委托
  $("#fm-list-wrap")?.addEventListener("click", async e => {
    const chkAll = e.target.closest("#fm-chk-all");
    if (chkAll) {
      const list = _fmFilteredItems();
      if (chkAll.checked) list.forEach(x => FM.selectedIds.add(x.id));
      else list.forEach(x => FM.selectedIds.delete(x.id));
      fmRenderList();
      return;
    }
    const chk = e.target.closest("input[data-fm-chk]");
    if (chk) {
      e.stopPropagation();
      const id = Number(chk.getAttribute("data-fm-chk"));
      if (chk.checked) FM.selectedIds.add(id); else FM.selectedIds.delete(id);
      fmUpdateCrumbAndBatch(_fmFilteredItems());
      return;
    }
    const actBtn = e.target.closest("button[data-fm-act]");
    if (actBtn) {
      e.stopPropagation();
      const act = actBtn.getAttribute("data-fm-act");
      const id = Number(actBtn.getAttribute("data-id"));
      const item = FM.items.find(x => x.id === id);
      if (act === "play") switchView("player", { videoId: id, autoplay: true });
      else if (act === "edit") { loadFunscriptTool(id); switchView("funscript", { skipLoad: true }); }
      else if (act === "pelvis") { await switchView("pelvis"); await _pelvisSelectVideo(id); }
      else if (act === "reveal" && item) post("/api/fs/disk/reveal", { path: item.path });
      return;
    }
    const row = e.target.closest("[data-fm-id]");
    if (row) {
      const id = Number(row.getAttribute("data-fm-id"));
      FM.activeId = id;
      $("#fm-inspector")?.classList.remove("collapsed");
      fmRenderList();
      await fmLoadInspector(id);
    }
  });
  $("#fm-list-wrap")?.addEventListener("dblclick", e => {
    if (e.target.closest("input, button")) return;
    const row = e.target.closest("[data-fm-id]");
    if (row) switchView("player", { videoId: Number(row.getAttribute("data-fm-id")), autoplay: true });
  });

  // 批量操作栏
  $("#fm-batch-all")?.addEventListener("click", () => {
    _fmFilteredItems().forEach(x => FM.selectedIds.add(x.id));
    fmRenderList();
  });
  $("#fm-batch-clear")?.addEventListener("click", () => {
    FM.selectedIds.clear();
    fmRenderList();
  });
  $("#fm-batch-vfolder")?.addEventListener("click", async () => {
    const ids = [...FM.selectedIds];
    if (!ids.length) return;
    if (!FM.vfolders.length) {
      const name = await fmPrompt("新建虚拟目录并归入", "", `当前暂无虚拟目录，输入名称后自动归入已选 ${ids.length} 个视频`);
      if (!name || !name.trim()) return;
      const cr = await post("/api/fs/vfolder/create", { name: name.trim(), parent_id: null });
      if (!cr.ok) { alert(cr.error || "创建失败"); return; }
      await post("/api/fs/vfolder/assign", { video_ids: ids, folder_id: cr.folder.id });
      await fmLoadOverview(true);
      return;
    }
    const menu = FM.vfolders.map((f, i) => `${i + 1}. ${_fmVFolderFullPath(f.id)}`).join("\n");
    const ans = await fmPrompt(`归入虚拟目录（已选 ${ids.length} 项）`, "1", `请输入目标虚拟目录序号：\n${menu}`);
    if (!ans) return;
    const idx = parseInt(ans, 10) - 1;
    if (!FM.vfolders[idx]) { alert("序号无效"); return; }
    const r = await post("/api/fs/vfolder/assign", { video_ids: ids, folder_id: FM.vfolders[idx].id });
    if (!r.ok) { alert(r.error || "归入失败"); return; }
    await fmLoadOverview(true);
  });
  $("#fm-batch-unvfolder")?.addEventListener("click", async () => {
    if (FM.filterType !== "vfolder" || !FM.selectedIds.size) return;
    await post("/api/fs/vfolder/unassign", { video_ids: [...FM.selectedIds], folder_id: Number(FM.filterKey) });
    FM.selectedIds.clear();
    await fmLoadOverview(true);
  });
  $("#fm-batch-move")?.addEventListener("click", async () => {
    const ids = [...FM.selectedIds];
    if (!ids.length) return;
    const picked = await post("/api/pick_folder", {});
    let dest = picked && picked.ok ? picked.path : "";
    if (!dest) {
      if (picked && picked.error === "已取消") return;
      dest = (await fmPrompt("批量真实移动到目标目录", "", "输入目标文件夹完整路径")) || "";
    }
    if (!dest.trim()) return;
    if (!confirm(`确定将选中的 ${ids.length} 个视频及全部伴生 .funscript 真实移动到：\n${dest.trim()}`)) return;
    await fmDoRealMove(ids, dest.trim());
    FM.selectedIds.clear();
  });
  $("#fm-batch-clean")?.addEventListener("click", async () => {
    const ids = [...FM.selectedIds];
    if (!ids.length) return;
    if (!confirm(`确定清理已选 ${ids.length} 个视频的全部缓存（缩略图/预览、AI 信号、骨盆 GVHMR、历史备份）？\n（不会影响原视频与当前生效脚本）`)) return;
    const r = await post("/api/fs/cache/clean", { video_ids: ids, scopes: ["ai", "pelvis", "history", "media"] });
    if (!r.ok) { alert(r.error || "清理失败"); return; }
    await fmLoadOverview(true);
    alert(`已释放 ${_fmFmtBytes(r.freed_bytes)}（清理 ${r.deleted_files} 个文件）`);
  });
  $("#fm-batch-rmlib")?.addEventListener("click", () => fmDoDelete([...FM.selectedIds], "library_only"));
  $("#fm-batch-recycle")?.addEventListener("click", () => fmDoDelete([...FM.selectedIds], "recycle"));
})();

// ---- 视频压缩（GPU 自适应码率压缩，集成修复版 VideoShrink） ----
const SHRINK = {
  caps: null,
  items: [],        // probed video objects
  selected: new Set(),
  live: null,
  pollTimer: null,
  libPicked: new Set(),
  presetsMap: {
    tiny:   { bpp: 0.016, label: "极小" },
    small:  { bpp: 0.024, label: "小" },
    medium: { bpp: 0.034, label: "中" },
    high:   { bpp: 0.046, label: "高" },
    ultra:  { bpp: 0.062, label: "极高" },
  },
};

function _shFmtBytes(b) {
  const n = Number(b) || 0;
  if (n >= 1073741824) return (n / 1073741824).toFixed(2) + " GB";
  if (n >= 1048576) return (n / 1048576).toFixed(1) + " MB";
  if (n >= 1024) return (n / 1024).toFixed(0) + " KB";
  return n + " B";
}

function _shComputePlan(it) {
  const pk = $("#shrink-preset")?.value || "medium";
  const bpp = (SHRINK.presetsMap[pk] || SHRINK.presetsMap.medium).bpp;
  const capSrc = !!$("#shrink-cap-src")?.checked;
  const preserve = !!$("#shrink-preserve")?.checked;
  const w = Math.max(1, Number(it.width) || 0);
  const h = Math.max(1, Number(it.height) || 0);
  const fps = Number(it.fps) || 30;
  const dur = Number(it.duration) || 0;
  const srcV = Number(it.src_video_kbps) || 0;
  const aKbps = preserve ? (Number(it.audio_bitrate_kbps) || 0) : 0;
  const bppKbps = Math.max(400, Math.round(w * h * fps * bpp / 1000));
  const alreadySmall = srcV > 0 && srcV <= Math.round(bppKbps * 1.05);
  const targetKbps = (capSrc && srcV > 0) ? Math.min(bppKbps, Math.max(400, Math.round(srcV * 0.85))) : bppKbps;
  const estBytes = dur > 0 ? Math.round(((targetKbps + aKbps) * 1000 / 8) * dur * 1.02) : (Number(it.size_bytes) || 0);
  const ratio = it.size_bytes > 0 ? (estBytes / it.size_bytes) : 1;
  return { bppKbps, targetKbps, estBytes, ratio, alreadySmall, capped: targetKbps < bppKbps };
}

async function shrinkLoadCaps(force) {
  const chip = $("#shrink-hw-chip");
  if (chip) { chip.textContent = "正在探测硬件编码器…"; chip.className = "shrink-chip warn"; }
  try {
    const r = await api("/api/shrink/caps" + (force ? "?force=1" : ""));
    if (!r || !r.ok) {
      if (chip) { chip.textContent = "探测失败：" + ((r && r.error) || "未知错误"); chip.className = "shrink-chip warn"; }
      return;
    }
    SHRINK.caps = r;
    const gpuPart = r.gpu_name ? `${r.gpu_name} · ` : "";
    if (chip) {
      chip.textContent = `${gpuPart}${r.best_label || "未检测到编码器"}`;
      chip.className = "shrink-chip" + (r.best_encoder ? "" : " warn");
      chip.title = `ffmpeg: ${r.ffmpeg || ""}`;
    }
    const sel = $("#shrink-encoder");
    if (sel && Array.isArray(r.encoders)) {
      const availMap = new Map(r.encoders.map(e => [e.id, e]));
      [...sel.options].forEach(opt => {
        if (opt.value === "auto") {
          opt.textContent = `自动选择最佳（当前：${r.best_label || "无"}）`;
          return;
        }
        const info = availMap.get(opt.value);
        if (info) {
          opt.disabled = !info.available;
          opt.textContent = info.label + (info.available ? "" : " [不可用]");
        }
      });
    }
  } catch (err) {
    if (chip) { chip.textContent = "硬件探测异常"; chip.className = "shrink-chip warn"; }
  }
}

function shrinkRenderTable() {
  const tb = $("#shrink-tbody");
  if (!tb) return;
  const liveItems = (SHRINK.live && SHRINK.live.items) || {};
  const skipSmall = !!$("#shrink-skip-small")?.checked;

  // 清理已移除路径的残留勾选
  const shPathSet = new Set(SHRINK.items.map(x => x.path));
  for (const p of [...SHRINK.selected]) { if (!shPathSet.has(p)) SHRINK.selected.delete(p); }
  let sumSrc = 0, sumEst = 0, sumActual = 0, hasActual = false;
  if (!SHRINK.items.length) {
    SHRINK.selected.clear();
    tb.innerHTML = '<tr><td colspan="6" class="muted" style="text-align:center;padding:42px 12px">暂无待压缩视频。点击上方「从媒体库挑选」或「添加外部文件」，也可在「原文件」勾选后点「🗜 压缩」。</td></tr>';
  } else {
    tb.innerHTML = SHRINK.items.map(it => {
      const plan = _shComputePlan(it);
      const lv = liveItems[it.path];
      sumSrc += Number(it.size_bytes) || 0;
      if (lv && lv.state === "done" && lv.out_bytes > 0) {
        sumActual += lv.out_bytes;
        sumEst += lv.out_bytes;
        hasActual = true;
      } else if (lv && lv.state === "skipped") {
        sumActual += Number(it.size_bytes) || 0;
        sumEst += Number(it.size_bytes) || 0;
      } else {
        sumEst += (skipSmall && plan.alreadySmall) ? (Number(it.size_bytes) || 0) : plan.estBytes;
      }

      const checked = SHRINK.selected.has(it.path) ? "checked" : "";
      const hdrTag = it.is_hdr ? '<span class="shrink-tag hdr">HDR</span>' : "";
      const smallTag = plan.alreadySmall ? '<span class="shrink-tag small-warn" title="源视频码率已低于目标档位">码率已低</span>' : "";
      const spec = `${it.width}×${it.height} · ${Math.round(it.fps || 30)}fps · ${(it.video_codec || "?").toUpperCase()}`;
      const durTxt = it.duration ? `${Math.floor(it.duration / 60)}:${String(Math.floor(it.duration % 60)).padStart(2, "0")}` : "-";
      const srcMbps = it.src_video_kbps ? `${(it.src_video_kbps / 1000).toFixed(1)} Mbps` : "-";
      const tgtMbps = `${(plan.targetKbps / 1000).toFixed(1)} Mbps`;
      const pctEst = Math.round(plan.ratio * 100);

      let stHtml = '<span class="muted">待开始</span>';
      if (lv) {
        if (lv.state === "running") {
          const sp = lv.speed > 0 ? ` · ${lv.speed.toFixed(1)}x` : "";
          stHtml = `<span style="color:var(--accent)">压缩中 ${lv.percent || 0}%${sp}</span><div class="shrink-pbar"><i style="width:${lv.percent || 0}%"></i></div>`;
        } else if (lv.state === "done") {
          const rPct = it.size_bytes > 0 ? Math.round(lv.out_bytes * 100 / it.size_bytes) : 0;
          if (lv.replaced) {
            stHtml = `<span class="shrink-tag ok">已安全替换</span> ${_shFmtBytes(lv.out_bytes)} (${rPct}%) · ${lv.seconds || 0}s`
              + `<div class="shrink-fsub">旧文件已入回收站 · 媒体库已同步</div>`;
          } else {
            const warnLine = lv.warning ? `<div class="shrink-fsub" style="color:var(--warn)" title="${esc(lv.warning)}">${esc(lv.warning)}</div>` : "";
            stHtml = `<span class="shrink-tag ok">已完成</span> ${_shFmtBytes(lv.out_bytes)} (${rPct}%) · ${lv.seconds || 0}s`
              + `<div class="shrink-row-acts">`
              + `<button type="button" class="ghost sra-play" data-path="${esc(lv.out_path || "")}" title="打开压缩后的视频检查画质">▶ 预览新片</button>`
              + `<button type="button" class="ghost sra-play-src" data-path="${esc(it.path)}" title="打开原视频对比画质">原片</button>`
              + `<button type="button" class="ghost sra-reveal" data-path="${esc(lv.out_path || "")}" title="在资源管理器中定位压缩文件">📂</button>`
              + `<button type="button" class="sra-rep" data-src="${esc(it.path)}" data-out="${esc(lv.out_path || "")}" title="5 项验片通过后将原文件移入回收站，新文件接管原名并同步媒体库">🔄 替换原文件</button>`
              + `</div>${warnLine}`;
          }
        } else if (lv.state === "skipped") {
          stHtml = `<span class="shrink-tag small-warn">已跳过</span> <span class="muted">${esc(lv.warning || "源已足够小")}</span>`;
        } else if (lv.state === "failed") {
          stHtml = `<span class="shrink-tag bad" title="${esc(lv.error || "")}">失败</span> <span class="muted" title="${esc(lv.error || "")}">${esc((lv.error || "").split("\n")[0].slice(0, 32))}</span>`;
        } else if (lv.state === "canceled") {
          stHtml = `<span class="muted">已取消</span>`;
        } else if (lv.state === "queued") {
          stHtml = `<span class="muted">排队中</span>`;
        }
      } else if (skipSmall && plan.alreadySmall) {
        stHtml = '<span class="muted">将跳过</span>';
      }

      return `<tr data-spath="${esc(it.path)}">
        <td><input type="checkbox" class="shrink-ck" ${checked}></td>
        <td>
          <div class="shrink-fname" title="${esc(it.path)}">${esc(it.name)}${hdrTag}${smallTag}</div>
          <div class="shrink-fsub">${durTxt}${it.audio_codec ? " · 音频 " + esc(it.audio_codec.toUpperCase()) : " · 无音轨"}</div>
        </td>
        <td style="white-space:nowrap">${esc(spec)}</td>
        <td style="white-space:nowrap">${_shFmtBytes(it.size_bytes)}<div class="shrink-fsub">${srcMbps}</div></td>
        <td style="white-space:nowrap">${tgtMbps}${plan.capped ? ' <span class="shrink-tag" title="已自动限制不超过源码率 85%">防膨胀</span>' : ""}<div class="shrink-fsub">约 ${_shFmtBytes(plan.estBytes)} (${pctEst}%)</div></td>
        <td>${stHtml}</td>
      </tr>`;
    }).join("");
  }

  const saved = Math.max(0, sumSrc - sumEst);
  const savePct = sumSrc > 0 ? Math.round(saved * 100 / sumSrc) : 0;
  $("#shrink-sum-src").textContent = _shFmtBytes(sumSrc);
  $("#shrink-sum-out").textContent = (hasActual ? "" : "≈ ") + _shFmtBytes(sumEst);
  $("#shrink-sum-save").textContent = `${_shFmtBytes(saved)} (${savePct}%)`;
  $("#shrink-list-stat").textContent = `共 ${SHRINK.items.length} 个视频` + (SHRINK.selected.size ? ` · 已勾选 ${SHRINK.selected.size} 个` : "");
  const ckAll = $("#shrink-check-all");
  if (ckAll) ckAll.checked = SHRINK.items.length > 0 && SHRINK.selected.size === SHRINK.items.length;
  // 控制顶部「🔄 全部替换原文件」按钮显隐
  const readyReplace = SHRINK.items.filter(it => {
    const lv = liveItems[it.path];
    return lv && lv.state === "done" && !lv.replaced && lv.out_path;
  });
  const repAllBtn = $("#shrink-replace-all");
  if (repAllBtn) {
    if (readyReplace.length > 0 && !(SHRINK.live && SHRINK.live.running)) {
      repAllBtn.style.display = "";
      repAllBtn.textContent = `🔄 全部替换原文件 (${readyReplace.length})`;
    } else {
      repAllBtn.style.display = "none";
      repAllBtn.textContent = "🔄 全部替换原文件";
    }
  }
}

async function shrinkAddTargets({ paths = [], videoIds = [] }) {
  const tip = $("#shrink-probe-tip");
  if (tip) tip.textContent = "正在探测视频规格与码率…";
  try {
    const r = await post("/api/shrink/probe", {
      paths,
      video_ids: videoIds,
      preset: $("#shrink-preset")?.value || "medium",
      cap_to_source: !!$("#shrink-cap-src")?.checked,
      preserve_tracks: !!$("#shrink-preserve")?.checked,
    });
    if (!r || !r.ok) { alert((r && r.error) || "探测视频失败"); return; }
    const existing = new Set(SHRINK.items.map(x => x.path.toLowerCase()));
    let added = 0;
    (r.items || []).forEach(it => {
      const k = (it.path || "").toLowerCase();
      if (!existing.has(k)) {
        existing.add(k);
        SHRINK.items.push(it);
        added++;
      }
    });
    shrinkRenderTable();
    if (tip) {
      const errCnt = (r.errors || []).length;
      tip.textContent = `新增 ${added} 个视频` + (errCnt ? `（${errCnt} 个无法解析）` : "");
    }
  } finally {
    setTimeout(() => { const t = $("#shrink-probe-tip"); if (t && t.textContent.startsWith("正在")) t.textContent = ""; }, 4000);
  }
}

async function shrinkPollStatus() {
  try {
    const r = await api("/api/shrink/status");
    if (!r || !r.ok) return;
    SHRINK.live = r;
    const running = !!r.running;
    $("#shrink-start").disabled = running;
    $("#shrink-cancel").disabled = !running;
    const total = Number(r.total_files) || 0;
    let avgPct = 0;
    if (total > 0) {
      const vals = Object.values(r.items || {});
      const sumPct = vals.reduce((s, x) => s + (x.state === "done" || x.state === "skipped" ? 100 : (Number(x.percent) || 0)), 0);
      avgPct = Math.round(sumPct / total);
    }
    const bar = $("#shrink-overall-bar");
    if (bar) bar.style.width = (running ? avgPct : (total > 0 && r.done_files >= total ? 100 : 0)) + "%";
    const line = $("#shrink-status-line");
    if (line) {
      if (running) {
        line.textContent = `压缩中（${r.encoder_label || ""}）：已完成 ${r.done_files}/${total} · 成功 ${r.ok_count} · 失败 ${r.fail_count}`;
      } else if (total > 0 && r.done_files > 0) {
        const ratio = r.total_src_bytes > 0 ? Math.round(r.total_out_bytes * 100 / r.total_src_bytes) : 100;
        line.textContent = `上次任务完成：成功 ${r.ok_count}、跳过 ${r.skip_count}、失败 ${r.fail_count} · ${_shFmtBytes(r.total_src_bytes)} → ${_shFmtBytes(r.total_out_bytes)} (${ratio}%)`;
      } else {
        line.textContent = "就绪";
      }
    }
    shrinkRenderTable();
    if (running) {
      if (!SHRINK.pollTimer) SHRINK.pollTimer = setInterval(shrinkPollStatus, 500);
    } else if (SHRINK.pollTimer) {
      clearInterval(SHRINK.pollTimer);
      SHRINK.pollTimer = null;
      markDataDirty("library", "music");
      poll();
    }
  } catch (_) {}
}

async function shrinkEnterView() {
  if (!SHRINK.caps) shrinkLoadCaps(false);
  shrinkRenderTable();
  await shrinkPollStatus();
}

function _shrinkLibEst(v) {
  const pk = $("#shrink-preset")?.value || "medium";
  const bpp = (SHRINK.presetsMap[pk] || SHRINK.presetsMap.medium).bpp;
  const sz = Number(v.file_size) || 0;
  const dur = Number(v.duration) || 0;
  const w = Number(v.width) || 0;
  const h = Number(v.height) || 0;
  const fps = (Number(v.fps) > 1 && Number(v.fps) <= 240) ? Number(v.fps) : 60;
  const mbps = (sz > 0 && dur > 0) ? (sz * 8 / dur / 1e6) : 0;
  if (w <= 0 || h <= 0 || dur <= 0 || sz <= 0) {
    return { mbps, saveBytes: 0, alreadySmall: false };
  }
  const targetKbps = Math.max(400, Math.round(w * h * fps * bpp / 1000));
  // 留 192kbps 音轨 + 2% 封装余量
  const estBytes = Math.round(((targetKbps + 192) * 1000 / 8) * dur * 1.02);
  const saveBytes = Math.max(0, sz - estBytes);
  // 实际体积 <= 目标估算的 1.12 倍（或可省空间 < 15 MB 且压缩比 > 88%）即认为已达标/已压缩
  const alreadySmall = (sz <= estBytes * 1.12) || (saveBytes < 15 * 1048576 && (estBytes / sz) > 0.88);
  return { mbps, saveBytes, alreadySmall };
}

function _shrinkRenderLibModal() {
  const box = $("#shrink-lib-list");
  if (!box) return;
  const q = ($("#shrink-lib-search")?.value || "").trim().toLowerCase();
  const sortMode = $("#shrink-lib-sort")?.value || "save_desc";
  const onlyHiRes = !!$("#shrink-lib-4k")?.checked;
  const onlyWorth = !!$("#shrink-lib-worth")?.checked;

  let list = [];
  (st.videos || []).forEach(v => {
    // 跳过磁盘上已不存在的文件（file_size===0）
    if ((Number(v.file_size) || 0) <= 0) return;
    if (onlyHiRes && Math.max(Number(v.width) || 0, Number(v.height) || 0) < 2000) return;
    if (q) {
      const nm = (v.name || "").toLowerCase();
      const mn = (v.music_name || "").toLowerCase();
      if (!nm.includes(q) && !mn.includes(q)) return;
    }
    const est = _shrinkLibEst(v);
    if (onlyWorth && est.alreadySmall) return;
    list.push({ v, est });
  });

  if (sortMode === "save_desc") list.sort((a, b) => (b.est.saveBytes - a.est.saveBytes) || ((Number(b.v.file_size)||0) - (Number(a.v.file_size)||0)));
  else if (sortMode === "size_desc") list.sort((a, b) => (Number(b.v.file_size) || 0) - (Number(a.v.file_size) || 0));
  else if (sortMode === "mbps_desc") list.sort((a, b) => b.est.mbps - a.est.mbps);
  else if (sortMode === "res_desc") list.sort((a, b) => ((Number(b.v.width)||0)*(Number(b.v.height)||0)) - ((Number(a.v.width)||0)*(Number(a.v.height)||0)));
  else if (sortMode === "dur_desc") list.sort((a, b) => (Number(b.v.duration) || 0) - (Number(a.v.duration) || 0));
  else list.sort((a, b) => (a.v.name || "").localeCompare(b.v.name || "", "zh-CN"));

  SHRINK._libFiltered = list.map(x => x.v);
  if (!list.length) {
    box.innerHTML = '<div class="muted" style="text-align:center;padding:30px">没有匹配的待压缩视频（可取消勾选「仅看值得压缩」查看已达标视频）</div>';
  } else {
    box.innerHTML = list.slice(0, 400).map(({ v, est }) => {
      const ck = SHRINK.libPicked.has(v.id) ? "checked" : "";
      const sz = v.file_size ? _shFmtBytes(v.file_size) : "-";
      const res = (v.width && v.height) ? `${v.width}×${v.height}` : "-";
      const mbpsTxt = est.mbps > 0 ? `${est.mbps.toFixed(1)}Mbps` : "-";
      const saveTag = est.alreadySmall
        ? '<span class="shrink-tag small-warn">已达标</span>'
        : `<span class="shrink-tag ok" title="按当前画质档位预计可节省空间">省 ${_shFmtBytes(est.saveBytes)}</span>`;
      return `<label class="shrink-lib-row" data-vid="${v.id}">
        <input type="checkbox" class="slr-ck" ${ck}>
        <span class="slr-name" title="${esc(v.path || v.name)}">${esc(v.name)}</span>
        <span class="slr-meta">${res} · ${Math.round(v.duration || 0)}s · ${mbpsTxt} · <b>${sz}</b> ${saveTag}</span>
      </label>`;
    }).join("");
  }
  const info = $("#shrink-lib-sel-info");
  if (info) info.textContent = `已选 ${SHRINK.libPicked.size} 个（当前筛选共 ${list.length} 个）`;
}

(function initShrinkUI() {
  $("#shrink-btn-reprobe")?.addEventListener("click", () => shrinkLoadCaps(true));
  ["#shrink-preset", "#shrink-cap-src", "#shrink-preserve", "#shrink-skip-small"].forEach(sel => {
    $(sel)?.addEventListener("change", shrinkRenderTable);
  });
  $("#shrink-container")?.addEventListener("change", () => {
    const isMp4 = $("#shrink-container").value === "mp4";
    $("#shrink-faststart").disabled = !isMp4;
    $("#shrink-cover").disabled = !isMp4;
  });
  $("#shrink-same-dir")?.addEventListener("change", () => {
    const same = !!$("#shrink-same-dir").checked;
    $("#shrink-outdir-row").style.display = same ? "none" : "flex";
  });
  async function _doShrinkReplace(targets) {
    if (!targets.length) return;
    const totalSaved = targets.reduce((s, x) => s + Math.max(0, (x.src_bytes || 0) - (x.out_bytes || 0)), 0);
    const msg = targets.length === 1
      ? `确定用压缩后的新视频替换原文件吗？\n\n· 替换前自动执行 5 项验片（分辨率/时长/音轨/片尾实解/体积更小）\n· 原文件将安全移入 Windows 回收站（可随时还原）\n· 预计释放空间：${_shFmtBytes(totalSaved)}`
      : `确定将全部 ${targets.length} 个已压缩视频依次替换原文件吗？\n\n· 每个文件都会自动执行 5 项验片，任意不通过将跳过并保留原文件\n· 原文件全部安全移入 Windows 回收站（可随时还原）\n· 预计共释放空间：${_shFmtBytes(totalSaved)}`;
    if (!confirm(msg)) return;
    const line = $("#shrink-status-line");
    if (line) line.textContent = `正在执行 5 项验片并安全替换 ${targets.length} 个文件…`;
    const r = await post("/api/shrink/replace", {
      items: targets.map(x => ({ src_path: x.src_path, out_path: x.out_path, video_id: x.video_id ?? null })),
      preserve_tracks: !!$("#shrink-preserve")?.checked,
    });
    await shrinkPollStatus();
    if (!r) { alert("替换请求失败"); return; }
    if (r.replaced_count > 0) markDataDirty("library", "music");
    const fails = (r.results || []).filter(x => !x.ok);
    if (fails.length) {
      const detail = fails.slice(0, 5).map(f => `· ${f.src_path.split(/[\\/]/).pop()}：${f.error}`).join("\n");
      alert(`已成功替换 ${r.replaced_count} 个（释放 ${_shFmtBytes(r.saved_bytes)}），另有 ${fails.length} 个未替换：\n\n${detail}`);
    } else {
      if (line) line.textContent = `已安全替换 ${r.replaced_count} 个原文件（旧文件已移入回收站，共释放 ${_shFmtBytes(r.saved_bytes)}）`;
    }
  }
  $("#shrink-replace-all")?.addEventListener("click", async () => {
    const liveItems = (SHRINK.live && SHRINK.live.items) || {};
    const targets = [];
    SHRINK.items.forEach(it => {
      const lv = liveItems[it.path];
      if (lv && lv.state === "done" && !lv.replaced && lv.out_path) {
        targets.push({ src_path: it.path, out_path: lv.out_path, video_id: it.video_id ?? null, src_bytes: it.size_bytes, out_bytes: lv.out_bytes });
      }
    });
    await _doShrinkReplace(targets);
  });
  $("#shrink-tbody")?.addEventListener("click", async e => {
    const playBtn = e.target.closest(".sra-play, .sra-play-src");
    if (playBtn) {
      const p = playBtn.dataset.path;
      if (p) {
        const r = await post("/api/shrink/open_file", { path: p, mode: "play" });
        if (r && !r.ok) alert(r.error || "打开播放失败");
      }
      return;
    }
    const revBtn = e.target.closest(".sra-reveal");
    if (revBtn) {
      const p = revBtn.dataset.path;
      if (p) await post("/api/shrink/open_file", { path: p, mode: "reveal" });
      return;
    }
    const repBtn = e.target.closest(".sra-rep");
    if (repBtn) {
      if (repBtn.disabled) return;
      const srcP = repBtn.dataset.src;
      const outP = repBtn.dataset.out;
      const it = SHRINK.items.find(x => x.path === srcP);
      const lv = SHRINK.live && SHRINK.live.items && SHRINK.live.items[srcP];
      repBtn.disabled = true;
      try {
        await _doShrinkReplace([{
          src_path: srcP,
          out_path: outP,
          video_id: it ? (it.video_id ?? null) : null,
          src_bytes: it ? it.size_bytes : 0,
          out_bytes: lv ? lv.out_bytes : 0,
        }]);
      } finally {
        repBtn.disabled = false;
      }
    }
  });
  $("#shrink-pick-outdir")?.addEventListener("click", async () => {
    const r = await post("/api/pick_folder", {});
    if (r && r.ok && r.path) $("#shrink-outdir").value = r.path;
  });
  $("#shrink-add-files")?.addEventListener("click", async () => {
    const r = await post("/api/pick_files", {});
    if (r && r.ok && r.paths && r.paths.length) await shrinkAddTargets({ paths: r.paths });
  });
  $("#shrink-add-folder")?.addEventListener("click", async () => {
    const r = await post("/api/pick_folder", {});
    if (r && r.ok && r.path) await shrinkAddTargets({ paths: [r.path] });
  });
  $("#shrink-add-lib")?.addEventListener("click", async () => {
    if (!st.videos.length || st.dirty.library) await refreshLibrary();
    // 实时同步磁盘真实文件大小（防 WebView 缓存并防止替换后残留旧体积）
    try {
      const sr = await api("/api/shrink/library_sizes?_t=" + Date.now());
      if (sr && sr.ok && sr.sizes) {
        (st.videos || []).forEach(v => {
          const realSz = sr.sizes[String(v.id)];
          if (realSz != null) v.file_size = Number(realSz);
        });
      }
    } catch (_) {}
    SHRINK.libPicked.clear();
    $("#shrink-lib-modal").style.display = "flex";
    _shrinkRenderLibModal();
  });
  ["#shrink-lib-close", "#shrink-lib-cancel"].forEach(s => {
    $(s)?.addEventListener("click", () => { $("#shrink-lib-modal").style.display = "none"; });
  });
  $("#shrink-lib-search")?.addEventListener("input", _shrinkRenderLibModal);
  $("#shrink-lib-sort")?.addEventListener("change", _shrinkRenderLibModal);
  $("#shrink-lib-4k")?.addEventListener("change", _shrinkRenderLibModal);
  $("#shrink-lib-worth")?.addEventListener("change", _shrinkRenderLibModal);
  $("#shrink-lib-list")?.addEventListener("change", e => {
    const ck = e.target.closest(".slr-ck");
    if (!ck) return;
    const row = ck.closest(".shrink-lib-row");
    const vid = parseInt(row.dataset.vid, 10);
    if (ck.checked) SHRINK.libPicked.add(vid); else SHRINK.libPicked.delete(vid);
    const info = $("#shrink-lib-sel-info");
    if (info) info.textContent = `已选 ${SHRINK.libPicked.size} 个（当前筛选共 ${(SHRINK._libFiltered || []).length} 个）`;
  });
  $("#shrink-lib-top20")?.addEventListener("click", () => {
    (SHRINK._libFiltered || []).slice(0, 20).forEach(v => SHRINK.libPicked.add(v.id));
    _shrinkRenderLibModal();
  });
  $("#shrink-lib-clear")?.addEventListener("click", () => {
    SHRINK.libPicked.clear();
    _shrinkRenderLibModal();
  });
  $("#shrink-lib-confirm")?.addEventListener("click", async () => {
    const ids = [...SHRINK.libPicked];
    $("#shrink-lib-modal").style.display = "none";
    if (ids.length) await shrinkAddTargets({ videoIds: ids });
  });

  $("#shrink-check-all")?.addEventListener("change", e => {
    SHRINK.selected.clear();
    if (e.target.checked) SHRINK.items.forEach(it => SHRINK.selected.add(it.path));
    shrinkRenderTable();
  });
  $("#shrink-tbody")?.addEventListener("change", e => {
    const ck = e.target.closest(".shrink-ck");
    if (!ck) return;
    const tr = ck.closest("tr[data-spath]");
    if (!tr) return;
    const p = tr.dataset.spath;
    if (ck.checked) SHRINK.selected.add(p); else SHRINK.selected.delete(p);
    shrinkRenderTable();
  });
  $("#shrink-rm-sel")?.addEventListener("click", () => {
    if (!SHRINK.selected.size) return;
    SHRINK.items = SHRINK.items.filter(it => !SHRINK.selected.has(it.path));
    SHRINK.selected.clear();
    shrinkRenderTable();
  });
  $("#shrink-clear")?.addEventListener("click", () => {
    if (SHRINK.live && SHRINK.live.running) { alert("正在压缩中，请先取消后再清空"); return; }
    SHRINK.items = [];
    SHRINK.selected.clear();
    SHRINK.live = null;
    shrinkRenderTable();
    $("#shrink-status-line").textContent = "就绪";
    $("#shrink-overall-bar").style.width = "0%";
  });

  $("#shrink-start")?.addEventListener("click", async () => {
    if (!SHRINK.items.length) { alert("请先添加待压缩的视频"); return; }
    const sameDir = !!$("#shrink-same-dir")?.checked;
    const outDir = sameDir ? "" : ($("#shrink-outdir")?.value || "").trim();
    const r = await post("/api/shrink/submit", {
      items: SHRINK.items.map(it => ({ path: it.path, video_id: it.video_id ?? null, size_bytes: it.size_bytes })),
      preset: $("#shrink-preset").value,
      encoder: $("#shrink-encoder").value,
      container: $("#shrink-container").value,
      out_dir: outDir,
      preserve_tracks: !!$("#shrink-preserve").checked,
      faststart: !!$("#shrink-faststart").checked,
      embed_cover: !!$("#shrink-cover").checked,
      cap_to_source: !!$("#shrink-cap-src").checked,
      skip_if_small: !!$("#shrink-skip-small").checked,
      replace_source: false,
    });
    if (!r || !r.ok) { alert((r && r.error) || "提交压缩任务失败"); return; }
    $("#shrink-start").disabled = true;
    $("#shrink-cancel").disabled = false;
    $("#shrink-status-line").textContent = `已提交压缩任务 #${r.task_id}…`;
    beginPolling();
    await shrinkPollStatus();
    if (!SHRINK.pollTimer) SHRINK.pollTimer = setInterval(shrinkPollStatus, 500);
  });

  $("#shrink-cancel")?.addEventListener("click", async () => {
    const tid = SHRINK.live && SHRINK.live.task_id;
    await post("/api/tasks/cancel", tid ? { task_id: tid } : {});
    $("#shrink-status-line").textContent = "正在取消压缩并清理临时文件…";
  });
  $("#shrink-open-tasks")?.addEventListener("click", () => switchView("tasks"));

  // 原文件页一键「🗜 压缩」「✂ 裁剪」快捷入口
  $("#btn-shrink-selected")?.addEventListener("click", async () => {
    const ids = [...st.sel];
    if (!ids.length) { alert("请先在列表中勾选要压缩的视频"); return; }
    await switchView("shrink");
    await shrinkAddTargets({ videoIds: ids });
  });
  $("#btn-trim-selected")?.addEventListener("click", async () => {
    const ids = [...st.sel];
    if (!ids.length) { alert("请先在列表中勾选要裁剪的视频"); return; }
    await switchView("trim");
    await trimAddTargets({ videoIds: ids });
  });
})();

// =========================================================================
// 视频裁剪（可视化缩略图时间框精准剪辑 + 独立片段导出 / 原片覆盖 + Funscript 联动）
// =========================================================================
const TRIM = {
  items: [],         // [{path, name, video_id, direct_video, size_bytes, duration, width, height, fps, video_codec, has_audio, is_hdr, has_bak, bak_duration, script_count, extra_scripts, in_sec, out_sec}]
  selected: new Set(),
  activePath: null,
  activeDur: 0,
  keyframes: [],
  curves: [],        // [{axis, name, count, actions: [[t_sec, pos], ...]}]
  hiddenAxes: new Set(),
  zoom: 1,
  loopRange: false,
  outputMode: "clip", // "clip" | "overwrite"
  live: null,
  pollTimer: null,
  libPicked: new Set(),
};

const _TRIM_AXIS_COLORS = {
  main: "#5b8cff", l0: "#5b8cff",
  surge: "#4bd08a", l1: "#4bd08a",
  sway: "#ffb454", l2: "#ffb454",
  twist: "#c084fc", r0: "#c084fc",
  roll: "#f472b6", r1: "#f472b6",
  pitch: "#38bdf8", r2: "#38bdf8",
};
const _TRIM_AXIS_FALLBACK_PALETTE = ["#5b8cff", "#4bd08a", "#ffb454", "#c084fc", "#f472b6", "#38bdf8", "#f87171"];

function _trimAxisColor(axis, idx = 0) {
  const k = String(axis || "").toLowerCase();
  return _TRIM_AXIS_COLORS[k] || _TRIM_AXIS_FALLBACK_PALETTE[idx % _TRIM_AXIS_FALLBACK_PALETTE.length];
}

function _trimParseTimecode(raw) {
  const s = String(raw || "").trim().replace(/：/g, ":").replace(/s$/i, "");
  if (!s) return 0;
  if (s.includes(":")) {
    const parts = s.split(":").map(x => parseFloat(x.trim()));
    if (parts.some(x => Number.isNaN(x) || x < 0)) return NaN;
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    return NaN;
  }
  const n = parseFloat(s);
  return Number.isNaN(n) || n < 0 ? NaN : n;
}

function _trimFmtClock(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  const remStr = rem.toFixed(2).padStart(5, "0");
  if (h > 0) return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${remStr}`;
  return `${String(m).padStart(2, "0")}:${remStr}`;
}

function _trimActiveItem() {
  return TRIM.items.find(x => x.path === TRIM.activePath) || null;
}

function _trimGetItemRange(it) {
  const dur = Math.max(0.1, Number(it.duration) || 0);
  const inS = Math.max(0, Math.min(dur - 0.1, it.in_sec != null ? Number(it.in_sec) : 0));
  const outS = Math.max(inS + 0.1, Math.min(dur, it.out_sec != null && it.out_sec > 0 ? Number(it.out_sec) : dur));
  return { dur, inS, outS };
}

function _trimReleaseVideo() {
  const v = $("#trim-video");
  if (!v) return;
  TRIM.loopRange = false;
  const lb = $("#trim-btn-loop");
  if (lb) lb.classList.remove("on");
  try {
    v.pause();
    v.onerror = null;
    v.removeAttribute("src");
    v.load();
  } catch (_) {}
}

function _trimRenderRuler(dur) {
  const ruler = $("#trim-tl-ruler");
  if (!ruler) return;
  // 保留顶部独立的红色游标帽，只刷新刻度节点
  ruler.querySelectorAll(".trim-tl-tick").forEach(el => el.remove());
  if (dur <= 0) return;
  const w = ruler.clientWidth || 800;
  const approxTicks = Math.max(4, Math.min(28, Math.floor(w / 90)));
  const rawStep = dur / approxTicks;
  const niceSteps = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
  const step = niceSteps.find(x => x >= rawStep) || Math.ceil(rawStep / 60) * 60;
  const frag = document.createDocumentFragment();
  for (let t = 0; t <= dur + 0.001; t += step) {
    const pct = Math.min(100, (t / dur) * 100);
    const lbl = t >= 3600
      ? `${Math.floor(t / 3600)}:${String(Math.floor((t % 3600) / 60)).padStart(2, "0")}:${String(Math.floor(t % 60)).padStart(2, "0")}`
      : `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
    const sp = document.createElement("span");
    sp.className = "trim-tl-tick";
    sp.style.left = pct.toFixed(3) + "%";
    sp.textContent = lbl;
    frag.appendChild(sp);
  }
  ruler.appendChild(frag);
}

function _trimRenderAxisCurves() {
  const wrap = $("#trim-tl-axis-wrap");
  const cv = $("#trim-tl-axis-cv");
  const emp = $("#trim-tl-axis-empty");
  const legend = $("#trim-axis-legend");
  if (!wrap || !cv) return;
  const curves = TRIM.curves || [];
  const dur = TRIM.activeDur || 0;
  if (!curves.length || dur <= 0) {
    wrap.classList.add("empty");
    cv.style.display = "none";
    if (emp) emp.style.display = "";
    if (legend) { legend.style.display = "none"; legend.innerHTML = ""; }
    return;
  }
  wrap.classList.remove("empty");
  cv.style.display = "block";
  if (emp) emp.style.display = "none";

  // 轴图例芯片（点击可单独开关某条轴）
  if (legend) {
    legend.style.display = "flex";
    legend.innerHTML = '<span class="muted">同步轴曲线：</span>' + curves.map((c, idx) => {
      const col = _trimAxisColor(c.axis, idx);
      const on = !TRIM.hiddenAxes.has(c.axis);
      return `<span class="trim-axis-chip${on ? " on" : ""}" data-axis="${esc(c.axis)}" title="${esc(c.name)}（共 ${c.count} 个动作点，点击切换显隐）">`
        + `<i class="trim-axis-dot" style="background:${col}"></i>${esc(c.axis)} <span class="muted">${c.count}</span></span>`;
    }).join("");
  }

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = Math.max(200, wrap.clientWidth || 800);
  const cssH = Math.max(48, wrap.clientHeight || 68);
  cv.width = Math.round(cssW * dpr);
  cv.height = Math.round(cssH * dpr);
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  // 背景 50% 中线与 25%/75% 细参考线
  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75].forEach(r => {
    const y = Math.round(cssH * r) + 0.5;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cssW, y); ctx.stroke();
  });

  const padY = 5;
  const drawH = Math.max(10, cssH - padY * 2);
  curves.forEach((c, idx) => {
    if (TRIM.hiddenAxes.has(c.axis)) return;
    const acts = c.actions || [];
    if (!acts.length) return;
    const col = _trimAxisColor(c.axis, idx);
    ctx.strokeStyle = col;
    ctx.lineWidth = c.axis === "main" ? 1.8 : 1.25;
    ctx.globalAlpha = c.axis === "main" ? 0.95 : 0.78;
    ctx.beginPath();
    for (let i = 0; i < acts.length; i++) {
      const x = Math.max(0, Math.min(cssW, (acts[i][0] / dur) * cssW));
      const y = padY + (1 - acts[i][1] / 100) * drawH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });
  ctx.globalAlpha = 1;
}

async function _trimLoadScriptCurves(item) {
  if (!item) { TRIM.curves = []; _trimRenderAxisCurves(); return; }
  const reqPath = item.path;
  try {
    const r = await post("/api/trim/script_curves", {
      path: item.path,
      extra_scripts: Array.isArray(item.extra_scripts) ? item.extra_scripts : [],
    });
    if (TRIM.activePath !== reqPath) return;
    TRIM.curves = (r && r.ok && Array.isArray(r.curves)) ? r.curves : [];
    _trimRenderAxisCurves();
  } catch (_) {
    if (TRIM.activePath !== reqPath) return;
    TRIM.curves = [];
    _trimRenderAxisCurves();
  }
}

function _trimRenderKeyframes(dur) {
  const host = $("#trim-tl-kfs");
  if (!host) return;
  if (!dur || !TRIM.keyframes.length) { host.innerHTML = ""; return; }
  host.innerHTML = TRIM.keyframes
    .filter(t => t >= 0 && t <= dur)
    .map(t => `<i class="trim-tl-kf" style="left:${((t / dur) * 100).toFixed(3)}%"></i>`)
    .join("");
}

function _trimSyncTimelineUI(syncInputs = true) {
  const it = _trimActiveItem();
  if (!it) return;
  const { dur, inS, outS } = _trimGetItemRange(it);
  TRIM.activeDur = dur;
  const pIn = Math.max(0, Math.min(100, (inS / dur) * 100));
  const pOut = Math.max(pIn, Math.min(100, (outS / dur) * 100));
  const box = $("#trim-tl-box");
  const ml = $("#trim-tl-mask-l");
  const mr = $("#trim-tl-mask-r");
  if (box) { box.style.left = pIn.toFixed(4) + "%"; box.style.width = Math.max(0.2, pOut - pIn).toFixed(4) + "%"; }
  if (ml) { ml.style.left = "0%"; ml.style.width = pIn.toFixed(4) + "%"; }
  if (mr) { mr.style.right = "0%"; mr.style.width = Math.max(0, 100 - pOut).toFixed(4) + "%"; }

  const clipLen = Math.max(0, outS - inS);
  const pill = $("#trim-range-pill");
  if (pill) {
    pill.textContent = `保留选区：${_trimFmtClock(inS)} → ${_trimFmtClock(outS)} ｜ 导出片长 ${clipLen.toFixed(2)}s`;
  }
  const pvSc = $("#trim-pv-scripts");
  const pvClr = $("#trim-pv-clear-script");
  const exSc = Array.isArray(it.extra_scripts) ? it.extra_scripts : [];
  if (pvSc) {
    if (exSc.length) {
      const names = exSc.map(p => p.split(/[\\/]/).pop());
      pvSc.style.display = "";
      pvSc.textContent = `📎 外挂脚本×${exSc.length}：${names[0]}${exSc.length > 1 ? ` 等${exSc.length}个` : ""}`;
      pvSc.title = "裁剪时将同步剪辑输出以下外部脚本：\n" + names.join("\n");
      if (pvClr) pvClr.style.display = "";
    } else if (it.script_count > 0) {
      pvSc.style.display = "";
      pvSc.textContent = `同目录脚本×${it.script_count}`;
      pvSc.title = "视频同目录已有配套 Funscript，裁剪时可自动同步";
      if (pvClr) pvClr.style.display = "none";
    } else {
      pvSc.style.display = "none";
      if (pvClr) pvClr.style.display = "none";
    }
  }
  if (syncInputs) {
    const inpIn = $("#trim-in-sec");
    const inpOut = $("#trim-out-sec");
    if (inpIn && document.activeElement !== inpIn) inpIn.value = _trimFmtClock(inS);
    if (inpOut && document.activeElement !== inpOut) inpOut.value = _trimFmtClock(outS);
  }
}

function _trimSyncPlayhead() {
  const v = $("#trim-video");
  const cap = $("#trim-tl-head-cap");
  const line = $("#trim-tl-head-line");
  const cl = $("#trim-pv-clock");
  const it = _trimActiveItem();
  if (!v || !it) return;
  const dur = (Number(v.duration) > 0 ? Number(v.duration) : it.duration) || 0;
  const cur = Number(v.currentTime) || 0;
  if (dur > 0) {
    const pctStr = Math.max(0, Math.min(100, (cur / dur) * 100)).toFixed(4) + "%";
    if (cap) cap.style.left = pctStr;
    if (line) line.style.left = pctStr;
  }
  if (cl) cl.textContent = `${_trimFmtClock(cur)} / ${_trimFmtClock(dur)}`;
  if (TRIM.loopRange && !v.paused) {
    const { inS, outS } = _trimGetItemRange(it);
    if (cur >= outS - 0.03) {
      v.currentTime = inS;
    }
  }
}

function _trimLoadPreview(item, cacheBust = false) {
  const v = $("#trim-video");
  const empty = $("#trim-player-empty");
  const tl = $("#trim-tl-outer");
  if (!item) {
    TRIM.activePath = null;
    TRIM.activeDur = 0;
    TRIM.keyframes = [];
    _trimReleaseVideo();
    if (v) v.style.display = "none";
    if (tl) tl.style.display = "none";
    if (empty) empty.style.display = "";
    return;
  }
  TRIM.activePath = item.path;
  TRIM.activeDur = Number(item.duration) || 0;
  TRIM.keyframes = [];
  TRIM.curves = [];
  TRIM.hiddenAxes.clear();
  TRIM.loopRange = false;
  $("#trim-btn-loop")?.classList.remove("on");
  if (empty) empty.style.display = "none";
  if (v) v.style.display = "";
  if (tl) tl.style.display = "";
  $("#trim-pv-name").textContent = item.name;
  $("#trim-pv-name").title = item.path;

  // 默认选区：整段视频 [0, duration]（若之前用户调过则保留）
  if (item.in_sec == null) item.in_sec = 0;
  if (item.out_sec == null || item.out_sec <= 0) item.out_sec = Number(item.duration) || 0;

  const fallback = item.video_id
    ? (`/api/video/${item.video_id}` + (cacheBust ? `?_t=${Date.now()}` : ""))
    : (`/api/trim/stream?path=${encodeURIComponent(item.path)}` + (cacheBust ? `&_t=${Date.now()}` : ""));
  const direct = (window._WV2_DIRECT_OK && item.direct_video)
    ? (item.direct_video + (cacheBust ? `?_t=${Date.now()}` : ""))
    : "";
  const url = direct || fallback;
  v.onerror = (url !== fallback) ? () => { v.onerror = null; v.src = fallback; } : null;
  v.src = url;

  // 异步加载水平缩略图条与关键帧刻度
  const strip = $("#trim-tl-strip");
  if (strip) {
    strip.style.opacity = "0.25";
    strip.onload = () => { strip.style.opacity = "0.92"; };
    strip.src = `/api/trim/filmstrip?path=${encodeURIComponent(item.path)}&count=18` + (cacheBust ? `&_t=${Date.now()}` : "");
  }
  const reqPath = item.path;
  api(`/api/trim/keyframes?path=${encodeURIComponent(item.path)}`).then(r => {
    if (TRIM.activePath !== reqPath) return;
    TRIM.keyframes = (r && r.ok && Array.isArray(r.keyframes)) ? r.keyframes : [];
    _trimRenderKeyframes(TRIM.activeDur);
  }).catch(() => {});

  _trimApplyZoom(TRIM.zoom);
  _trimRenderRuler(TRIM.activeDur);
  _trimRenderKeyframes(TRIM.activeDur);
  _trimRenderBgmSegments(item);
  _trimRenderAxisCurves();
  _trimLoadScriptCurves(item);
  _trimSyncTimelineUI(true);
  _trimSyncPlayhead();
  trimRenderTable();
}

const _BGM_MARK_COLORS = ["#f59e0b", "#38bdf8", "#34d399", "#f472b6", "#a78bfa", "#fb7185"];
function _trimRenderBgmSegments(item) {
  const bar = $("#trim-bgm-bar");
  const marks = $("#trim-tl-bgms");
  if (marks) marks.innerHTML = "";
  if (!bar) return;
  const segs = (item && Array.isArray(item.bgm_segments)) ? item.bgm_segments : [];
  const dur = (item && Number(item.duration)) || TRIM.activeDur || 0;
  if (!segs.length || dur <= 0) {
    bar.style.display = "none";
    bar.innerHTML = "";
    return;
  }
  bar.style.display = "flex";
  bar.innerHTML = `<span style="color:#fbbf24;font-weight:600">🎵 建议曲目分段（点即框选）：</span>` + segs.map((seg, idx) => {
    const c = _BGM_MARK_COLORS[idx % _BGM_MARK_COLORS.length];
    const s0 = Math.max(0, Math.min(dur, Number(seg.start_sec) || 0));
    const s1 = Math.max(s0, Math.min(dur, Number(seg.end_sec) || dur));
    return `<button type="button" class="trim-bgm-chip" data-s="${s0}" data-e="${s1}" style="border-color:${c}66" title="点击将蓝色选框定位到 ${esc(seg.group_name || "")} (${_fmtBgmSec(s0)} ~ ${_fmtBgmSec(s1)})">
      <i style="width:7px;height:7px;border-radius:50%;background:${c};display:inline-block"></i>
      <span class="t-rng">${_fmtBgmSec(s0)}~${_fmtBgmSec(s1)}</span>
      <span>${esc(seg.group_name || ("#" + seg.group_key))}</span>
    </button>`;
  }).join("");
  if (marks) {
    marks.innerHTML = segs.map((seg, idx) => {
      const c = _BGM_MARK_COLORS[idx % _BGM_MARK_COLORS.length];
      const s0 = Math.max(0, Math.min(dur, Number(seg.start_sec) || 0));
      const s1 = Math.max(s0, Math.min(dur, Number(seg.end_sec) || dur));
      const left = (s0 / dur) * 100;
      const width = Math.max(0.5, ((s1 - s0) / dur) * 100);
      return `<div class="trim-tl-bgm-mark" style="left:${left.toFixed(3)}%;width:${width.toFixed(3)}%;background:${c}" title="${esc(seg.group_name || "")} (${_fmtBgmSec(s0)} ~ ${_fmtBgmSec(s1)})"></div>`;
    }).join("");
  }
  bar.querySelectorAll(".trim-bgm-chip").forEach(btn => {
    btn.addEventListener("click", () => {
      const it = _trimActiveItem();
      if (!it) return;
      const s0 = Number(btn.dataset.s) || 0;
      const s1 = Number(btn.dataset.e) || dur;
      it.in_sec = Math.max(0, Math.min(dur, s0));
      it.out_sec = Math.max(it.in_sec + 0.2, Math.min(dur, s1));
      _trimSyncTimelineUI(false);
      trimRenderTable();
      const v = $("#trim-video");
      if (v) { try { v.currentTime = it.in_sec; _trimSyncPlayhead(); } catch (_) {} }
    });
  });
}

async function trimOpenVideoWithRange(videoId, startSec, endSec) {
  await switchView("trim");
  await trimAddTargets({ videoIds: [videoId] });
  const it = TRIM.items.find(x => Number(x.video_id) === Number(videoId));
  if (!it) return;
  const dur = Number(it.duration) || 0;
  it.in_sec = Math.max(0, Math.min(dur, Number(startSec) || 0));
  it.out_sec = Math.max(it.in_sec + 0.2, Math.min(dur, Number(endSec) || dur));
  _trimLoadPreview(it, false);
  const v = $("#trim-video");
  if (v) {
    const seek = () => { try { v.currentTime = it.in_sec; _trimSyncPlayhead(); } catch (_) {} };
    if (v.readyState >= 1) seek();
    else v.addEventListener("loadedmetadata", seek, { once: true });
  }
}

function _trimApplyZoom(z) {
  TRIM.zoom = Math.max(1, Math.min(10, Number(z) || 1));
  const inner = $("#trim-tl-inner");
  const zv = $("#trim-tl-zoom-v");
  if (inner) inner.style.width = (TRIM.zoom * 100).toFixed(0) + "%";
  if (zv) zv.textContent = `${TRIM.zoom % 1 === 0 ? TRIM.zoom.toFixed(0) : TRIM.zoom.toFixed(1)}×`;
  _trimRenderRuler(TRIM.activeDur);
  _trimRenderAxisCurves();
}

function _trimSnapToKeyframe(sec, dur, trackWidth) {
  if (!$("#trim-snap-kf")?.checked || !TRIM.keyframes.length || dur <= 0 || trackWidth <= 0) return sec;
  const pxPerSec = trackWidth / dur;
  const maxDeltaSec = 10 / Math.max(0.001, pxPerSec);
  let best = sec;
  let bestDist = maxDeltaSec;
  for (const kf of TRIM.keyframes) {
    const d = Math.abs(kf - sec);
    if (d <= bestDist) { bestDist = d; best = kf; }
  }
  return best;
}

function trimRenderTable() {
  const tb = $("#trim-tbody");
  if (!tb) return;
  const liveItems = (TRIM.live && TRIM.live.items) || {};

  const trimPathSet = new Set(TRIM.items.map(x => x.path));
  for (const p of [...TRIM.selected]) { if (!trimPathSet.has(p)) TRIM.selected.delete(p); }
  if (!TRIM.items.length) {
    TRIM.selected.clear();
    tb.innerHTML = '<tr><td colspan="5" class="muted" style="text-align:center;padding:34px 12px">暂无待裁剪视频。点击上方「从媒体库挑选」或「添加外部文件」，也可在「原文件」勾选后点「✂ 裁剪」。</td></tr>';
    $("#trim-list-stat").textContent = "共 0 个视频";
    const ra = $("#trim-restore-all");
    if (ra) ra.style.display = "none";
    const allCk = $("#trim-check-all");
    if (allCk) { allCk.checked = false; allCk.indeterminate = false; }
    return;
  }

  let bakCount = 0;
  let scriptTotal = 0;
  tb.innerHTML = TRIM.items.map((it) => {
    const lv = liveItems[it.path] || null;
    const hasBak = (lv && lv.has_bak !== undefined) ? !!lv.has_bak : !!it.has_bak;
    if (hasBak) bakCount++;
    if (it.script_count > 0) scriptTotal++;

    const { dur, inS, outS } = _trimGetItemRange(it);
    const clipLen = Math.max(0, outS - inS);
    const isTrimmedRange = inS > 0.01 || (dur - outS) > 0.01;
    const rangeHtml = isTrimmedRange
      ? `<div style="color:#8ab4ff;font-weight:600">${_trimFmtClock(inS)} → ${_trimFmtClock(outS)}</div><div class="muted" style="font-size:11px">片长 ${clipLen.toFixed(2)}s</div>`
      : `<div class="muted">全片（请拖动上方选框）</div><div class="muted" style="font-size:11px">${dur.toFixed(1)}s</div>`;

    let stateHtml = '<span class="muted">待剪辑</span>';
    if (lv) {
      if (lv.state === "running") {
        const spd = lv.speed > 0 ? ` · ${lv.speed.toFixed(1)}x` : "";
        stateHtml = `<div style="color:var(--accent);font-weight:600">${lv.percent || 0}%${spd}</div><div class="shrink-mini-bar"><i style="width:${lv.percent || 0}%"></i></div>`;
      } else if (lv.state === "done") {
        const scTxt = lv.scripts_shifted ? ` · 同步${lv.scripts_shifted}脚本` : "";
        const isClipDone = lv.output_mode === "clip" && lv.out_name;
        stateHtml = `<div style="color:var(--ok);font-weight:600">✓ ${isClipDone ? "已导出片段" : `${lv.src_duration}s → ${lv.out_duration}s`} (${lv.out_duration}s)</div>`
          + `<div class="muted" style="font-size:11px">${esc(lv.encoder_label || "")} · ${lv.seconds}s${scTxt}</div>`
          + (isClipDone ? `<div class="muted" style="font-size:11px;max-width:210px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(lv.out_path || "")}">📄 ${esc(lv.out_name)}</div>` : "")
          + (lv.warning ? `<div style="color:var(--warn);font-size:11px">⚠ ${esc(lv.warning)}</div>` : "");
      } else if (lv.state === "restored") {
        stateHtml = `<div style="color:var(--ok)">↩ ${esc(lv.warning || "已还原原片")}</div>`;
      } else if (lv.state === "failed") {
        stateHtml = `<div style="color:var(--bad)" title="${esc(lv.error || "")}">✗ ${esc((lv.error || "失败").split("\n")[0].slice(0, 48))}</div>`;
      } else if (lv.state === "canceled") {
        stateHtml = `<div style="color:var(--warn)">已取消</div>`;
      } else if (lv.state === "pending") {
        stateHtml = `<span class="muted">排队中…</span>`;
      }
    }
    const openOutBtn = (lv && lv.state === "done" && lv.out_path)
      ? `<button type="button" class="ghost small trim-row-open" data-out="${esc(lv.out_path)}" style="padding:2px 7px;font-size:11px">📂 定位</button>`
      : "";
    const actionsHtml = `<div class="row" style="gap:4px;margin-top:4px;flex-wrap:wrap">`
      + `<button type="button" class="ghost small trim-row-pv" data-path="${esc(it.path)}" style="padding:2px 7px;font-size:11px">▶ 载入</button>`
      + `<button type="button" class="ghost small trim-row-script" data-path="${esc(it.path)}" style="padding:2px 7px;font-size:11px" title="为此视频导入外部 .funscript 脚本（支持多轴多选），裁剪时同步剪辑">📎 脚本</button>`
      + openOutBtn
      + (hasBak ? `<button type="button" class="ghost small trim-row-restore" data-path="${esc(it.path)}" style="padding:2px 7px;font-size:11px;color:var(--warn);border-color:rgba(255,180,84,.4)" title="用 .bak 还原原片并恢复关联脚本">↩ 还原</button>` : "")
      + `</div>`;

    const checked = TRIM.selected.has(it.path) ? " checked" : "";
    const activeCls = TRIM.activePath === it.path ? ' class="trim-row-active"' : '';
    const bakBadge = hasBak ? `<span class="trim-bak-badge" title="存在 .bak 原片备份">.bak</span>` : "";
    const exSc = Array.isArray(it.extra_scripts) ? it.extra_scripts : [];
    const exScNames = exSc.map(p => p.split(/[\\/]/).pop());
    const exBadge = exSc.length > 0
      ? `<span class="trim-fs-badge" style="background:rgba(75,208,138,.16);color:var(--ok);border-color:rgba(75,208,138,.4)" title="外挂外部脚本（裁剪时同步剪辑）：\n${esc(exScNames.join("\n"))}">外挂脚本×${exSc.length}</span>`
      : "";
    const fsBadge = (!exSc.length && it.script_count > 0) ? `<span class="trim-fs-badge" title="同目录关联 ${it.script_count} 个 Funscript 文件">脚本×${it.script_count}</span>` : "";
    const hdrBadge = it.is_hdr ? '<span class="shrink-chip warn" style="padding:0 5px;font-size:10px;margin-left:4px">HDR</span>' : "";
    const audioTag = it.has_audio ? "" : ' · <span style="color:var(--warn)">无音轨</span>';
    return `<tr data-path="${esc(it.path)}"${activeCls}>
      <td><input type="checkbox" class="trim-ck" data-path="${esc(it.path)}"${checked}></td>
      <td>
        <div class="shrink-name" title="${esc(it.path)}">${esc(it.name)}${bakBadge}${exBadge}${fsBadge}${hdrBadge}</div>
        <div class="muted" style="font-size:11px;max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(it.path)}</div>
      </td>
      <td style="white-space:nowrap;font-variant-numeric:tabular-nums">
        <div><b>${dur.toFixed(1)}s</b> · ${_shFmtBytes(it.size_bytes)}</div>
        <div class="muted" style="font-size:11px">${it.width}×${it.height} · ${esc((it.video_codec || "").toUpperCase())}${audioTag}</div>
      </td>
      <td style="white-space:nowrap;font-variant-numeric:tabular-nums">${rangeHtml}</td>
      <td>${stateHtml}${actionsHtml}</td>
    </tr>`;
  }).join("");

  $("#trim-list-stat").textContent = `共 ${TRIM.items.length} 个视频`
    + (bakCount ? ` · 含 .bak 备份 ${bakCount} 个` : "")
    + (scriptTotal ? ` · 关联脚本 ${scriptTotal} 个` : "");
  const ra = $("#trim-restore-all");
  if (ra) {
    if (bakCount > 0 && !(TRIM.live && TRIM.live.running)) {
      ra.style.display = "";
      ra.textContent = `↩ 批量用 .bak 还原 (${bakCount})`;
    } else {
      ra.style.display = "none";
    }
  }
  const allCk = $("#trim-check-all");
  if (allCk) allCk.checked = TRIM.items.length > 0 && TRIM.items.every(x => TRIM.selected.has(x.path));
}

function _trimAttachScriptsToItem(item, scriptPaths) {
  if (!item || !scriptPaths || !scriptPaths.length) return 0;
  if (!Array.isArray(item.extra_scripts)) item.extra_scripts = [];
  const seen = new Set(item.extra_scripts.map(x => x.toLowerCase()));
  let n = 0;
  for (const sp of scriptPaths) {
    const s = String(sp || "").trim();
    if (!s || !s.toLowerCase().endsWith(".funscript")) continue;
    if (!seen.has(s.toLowerCase())) {
      seen.add(s.toLowerCase());
      item.extra_scripts.push(s);
      n++;
    }
  }
  return n;
}

async function trimPickExternalScriptsFor(targetItem) {
  const it = targetItem || _trimActiveItem() || (TRIM.items.length === 1 ? TRIM.items[0] : null);
  if (!it) {
    alert("请先添加并选中一个视频，或点「＋ 添加外部文件」同时勾选视频与 .funscript 文件");
    return;
  }
  const r = await post("/api/pick_files", { kind: "funscript" });
  if (!r || !r.ok || !r.paths || !r.paths.length) return;
  const scs = r.paths.filter(p => String(p).toLowerCase().endsWith(".funscript"));
  if (!scs.length) { alert("请选择 .funscript 后缀的脚本文件"); return; }
  const added = _trimAttachScriptsToItem(it, scs);
  const tip = $("#trim-probe-tip");
  if (tip) tip.textContent = `已为「${it.name}」挂载 ${it.extra_scripts.length} 个外部脚本（新增 ${added} 个），裁剪时将同步剪辑`;
  _trimSyncTimelineUI(false);
  if (TRIM.activePath === it.path) _trimLoadScriptCurves(it);
  trimRenderTable();
}

async function trimAddTargets({ videoIds = [], paths = [] }) {
  const tip = $("#trim-probe-tip");
  if (tip) tip.textContent = "正在探测视频规格与 .bak 备份…";
  try {
    const r = await post("/api/trim/probe", { video_ids: videoIds, paths });
    if (!r || !r.ok) { alert((r && r.error) || "探测视频失败"); return; }
    const existing = new Set(TRIM.items.map(x => x.path.toLowerCase()));
    let added = 0;
    let firstAdded = null;
    const batchAdded = [];
    for (const it of (r.items || [])) {
      const k = it.path.toLowerCase();
      if (!existing.has(k)) {
        existing.add(k);
        it.in_sec = 0;
        it.out_sec = Number(it.duration) || 0;
        it.extra_scripts = [];
        TRIM.items.push(it);
        batchAdded.push(it);
        if (!firstAdded) firstAdded = it;
        added++;
      } else {
        const old = TRIM.items.find(x => x.path.toLowerCase() === k);
        if (old) batchAdded.push(old);
      }
    }
    // 若本次同时选中了外部 .funscript，自动绑定到对应视频（按文件名前缀匹配；单视频时全部绑定到该视频）
    const scPaths = Array.isArray(r.script_paths) ? r.script_paths : [];
    let attachedSc = 0;
    if (scPaths.length) {
      const candidates = batchAdded.length ? batchAdded : (_trimActiveItem() ? [_trimActiveItem()] : (TRIM.items.length === 1 ? [TRIM.items[0]] : []));
      if (!candidates.length) {
        alert(`已选 ${scPaths.length} 个脚本文件，但列表中还没有视频；请先添加视频或同时选择视频与脚本。`);
      } else if (candidates.length === 1) {
        attachedSc += _trimAttachScriptsToItem(candidates[0], scPaths);
      } else {
        const stemOf = (p) => String(p).split(/[\\/]/).pop().replace(/\.[^.]+$/, "").toLowerCase();
        for (const sp of scPaths) {
          const sBase = stemOf(sp);
          let matched = candidates.find(v => {
            const vStem = stemOf(v.path);
            return sBase === vStem || sBase.startsWith(vStem + ".");
          });
          if (!matched) matched = candidates[0];
          attachedSc += _trimAttachScriptsToItem(matched, [sp]);
        }
      }
    }
    if (r.errors && r.errors.length) {
      alert(`部分文件探测失败（${r.errors.length} 个）：\n` + r.errors.slice(0, 5).map(e => `${e.path}: ${e.error}`).join("\n"));
    }
    const parts = [];
    if (added > 0) parts.push(`已添加 ${added} 个视频`);
    if (attachedSc > 0) parts.push(`已挂载 ${attachedSc} 个外部脚本（裁剪时同步剪辑）`);
    if (tip) tip.textContent = parts.length ? parts.join(" · ") : "所选文件已在列表中";
    trimRenderTable();
    if (firstAdded) _trimLoadPreview(firstAdded, false);
    else if (attachedSc > 0) { _trimSyncTimelineUI(false); _trimLoadScriptCurves(_trimActiveItem()); }
  } finally {
    setTimeout(() => { const t = $("#trim-probe-tip"); if (t && t.textContent.startsWith("正在")) t.textContent = ""; }, 4000);
  }
}

async function trimPollStatus() {
  try {
    const r = await api("/api/trim/status");
    if (!r || !r.ok) return;
    TRIM.live = r;
    const running = !!r.running;
    $("#trim-start-btn").disabled = running;
    $("#trim-cancel-btn").disabled = !running;
    const total = Number(r.total_files) || 0;
    let avgPct = 0;
    if (total > 0) {
      const vals = Object.values(r.items || {});
      const sumPct = vals.reduce((s, x) => s + (x.state === "done" ? 100 : (Number(x.percent) || 0)), 0);
      avgPct = Math.round(sumPct / total);
    }
    const bar = $("#trim-overall-bar");
    if (bar) bar.style.width = (running ? avgPct : (total > 0 && r.done_files >= total ? 100 : 0)) + "%";
    const line = $("#trim-status-line");
    if (line) {
      if (running) {
        line.textContent = `裁剪中：已完成 ${r.done_files}/${total} · 成功 ${r.ok_count} · 失败 ${r.fail_count}`;
      } else if (total > 0 && r.done_files > 0) {
        line.textContent = `上次裁剪完成：成功 ${r.ok_count}、失败 ${r.fail_count}`;
      } else {
        line.textContent = "就绪";
      }
    }
    for (const it of TRIM.items) {
      const lv = r.items && r.items[it.path];
      if (lv && lv.state === "done" && lv.output_mode === "overwrite") {
        if (lv.out_duration > 0) {
          it.duration = lv.out_duration;
          it.in_sec = 0;
          it.out_sec = lv.out_duration;
        }
        if (lv.out_bytes > 0) it.size_bytes = lv.out_bytes;
        if (lv.has_bak !== undefined) it.has_bak = !!lv.has_bak;
      }
    }
    trimRenderTable();
    if (running) {
      if (!TRIM.pollTimer) TRIM.pollTimer = setInterval(trimPollStatus, 500);
    } else if (TRIM.pollTimer) {
      clearInterval(TRIM.pollTimer);
      TRIM.pollTimer = null;
      markDataDirty("library", "music");
      poll();
    }
  } catch (_) {}
}

async function trimEnterView() {
  trimRenderTable();
  await trimPollStatus();
}

function trimRenderLibModal() {
  const host = $("#trim-lib-list");
  if (!host) return;
  const q = ($("#trim-lib-search")?.value || "").trim().toLowerCase();
  const list = (st.videos || []).filter(v => {
    if (!q) return true;
    return (v.name || "").toLowerCase().includes(q) || (v.music_group_name || "").toLowerCase().includes(q);
  });
  if (!list.length) {
    host.innerHTML = '<div class="muted" style="text-align:center;padding:30px">没有匹配的视频</div>';
    return;
  }
  host.innerHTML = list.map(v => {
    const ck = TRIM.libPicked.has(v.id) ? " checked" : "";
    const meta = `${(Number(v.duration) || 0).toFixed(1)}s · ${_shFmtBytes(v.file_size)}`
      + (v.funscript_count ? ` · 脚本×${v.funscript_count}` : "");
    return `<label class="shrink-lib-row" data-vid="${v.id}">
      <input type="checkbox" class="trim-lib-ck" data-vid="${v.id}"${ck}>
      <span class="slr-name" title="${esc(v.name)}">${esc(v.name)}</span>
      <span class="slr-meta">${meta}</span>
    </label>`;
  }).join("");
  $("#trim-lib-sel-info").textContent = `已选 ${TRIM.libPicked.size} 个（共 ${list.length} 个匹配）`;
}

async function _trimRestorePaths(paths) {
  if (!paths.length) return;
  if (!confirm(`确定用 .bak 备份还原这 ${paths.length} 个视频为原片吗？（若裁剪时同步过 Funscript，也会一并恢复）`)) return;
  _trimReleaseVideo();
  const payloadItems = paths.map(p => {
    const it = TRIM.items.find(x => x.path === p);
    return { path: p, video_id: it ? (it.video_id ?? null) : null };
  });
  const r = await post("/api/trim/restore", { items: payloadItems, restore_scripts: true });
  if (!r || !r.ok) {
    alert((r && r.error) || "还原失败");
    return;
  }
  for (const res of (r.results || [])) {
    if (res.ok) {
      const it = TRIM.items.find(x => x.path === res.path);
      if (it) {
        it.has_bak = false;
        if (res.duration) { it.duration = res.duration; it.in_sec = 0; it.out_sec = res.duration; }
        if (res.size_bytes) it.size_bytes = res.size_bytes;
      }
    }
  }
  markDataDirty("library", "music");
  await trimPollStatus();
  const act = _trimActiveItem();
  if (act) _trimLoadPreview(act, true);
  const failMsgs = (r.results || []).filter(x => !x.ok).map(x => `${x.path}: ${x.error}`);
  let msg = `已还原 ${r.restored_count || 0} 个视频为原片。`;
  if (failMsgs.length) msg += `\n失败 ${failMsgs.length} 个：\n` + failMsgs.join("\n");
  alert(msg);
}

(function initTrimUI() {
  const tv = $("#trim-video");
  const playBtn = $("#trim-btn-play");
  const syncPlayBtn = () => {
    if (!playBtn || !tv) return;
    playBtn.textContent = tv.paused ? "▶ 播放" : "⏸ 暂停";
  };
  tv?.addEventListener("timeupdate", _trimSyncPlayhead);
  tv?.addEventListener("seeked", _trimSyncPlayhead);
  tv?.addEventListener("play", syncPlayBtn);
  tv?.addEventListener("pause", syncPlayBtn);
  tv?.addEventListener("loadedmetadata", () => {
    const it = _trimActiveItem();
    if (it && Number(tv.duration) > 0) {
      const realDur = Number(tv.duration);
      const wasFull = !it.out_sec || Math.abs(it.out_sec - it.duration) < 0.25;
      it.duration = realDur;
      if (wasFull || it.out_sec > realDur) it.out_sec = realDur;
      TRIM.activeDur = realDur;
      _trimRenderRuler(realDur);
      _trimRenderKeyframes(realDur);
      _trimRenderAxisCurves();
      _trimSyncTimelineUI(true);
    }
    _trimSyncPlayhead();
  });
  tv?.addEventListener("click", () => { if (tv.paused) tv.play().catch(() => {}); else tv.pause(); });

  playBtn?.addEventListener("click", () => {
    if (!tv || !TRIM.activePath) return;
    if (tv.paused) tv.play().catch(() => {});
    else tv.pause();
  });
  $("#trim-btn-loop")?.addEventListener("click", () => {
    const it = _trimActiveItem();
    if (!tv || !it) return;
    TRIM.loopRange = !TRIM.loopRange;
    $("#trim-btn-loop").classList.toggle("on", TRIM.loopRange);
    if (TRIM.loopRange) {
      const { inS, outS } = _trimGetItemRange(it);
      if (tv.currentTime < inS || tv.currentTime >= outS - 0.05) tv.currentTime = inS;
      tv.play().catch(() => {});
    }
  });

  const stepBy = (delta) => {
    const it = _trimActiveItem();
    if (!tv || !it) return;
    tv.pause();
    const dur = (Number(tv.duration) > 0 ? Number(tv.duration) : it.duration) || 0;
    tv.currentTime = Math.max(0, Math.min(dur, (Number(tv.currentTime) || 0) + delta));
    _trimSyncPlayhead();
  };
  const frameStep = () => {
    const it = _trimActiveItem();
    const fps = (it && it.fps > 1 && it.fps <= 240) ? it.fps : 30;
    return 1.0 / fps;
  };
  $("#trim-step-m5s")?.addEventListener("click", (e) => { e.currentTarget.blur(); stepBy(-5); });
  $("#trim-step-p5s")?.addEventListener("click", (e) => { e.currentTarget.blur(); stepBy(5); });
  $("#trim-step-m1s")?.addEventListener("click", (e) => { e.currentTarget.blur(); stepBy(-1); });
  $("#trim-step-p1s")?.addEventListener("click", (e) => { e.currentTarget.blur(); stepBy(1); });
  $("#trim-step-m1f")?.addEventListener("click", (e) => { e.currentTarget.blur(); stepBy(-frameStep()); });
  $("#trim-step-p1f")?.addEventListener("click", (e) => { e.currentTarget.blur(); stepBy(frameStep()); });

  // 轴曲线图例点击显隐
  $("#trim-axis-legend")?.addEventListener("click", (e) => {
    const ch = e.target.closest(".trim-axis-chip[data-axis]");
    if (!ch) return;
    const ax = ch.dataset.axis;
    if (TRIM.hiddenAxes.has(ax)) TRIM.hiddenAxes.delete(ax);
    else TRIM.hiddenAxes.add(ax);
    _trimRenderAxisCurves();
  });
  window.addEventListener("resize", () => {
    if (st.activeView === "trim" && TRIM.activePath) {
      _trimRenderRuler(TRIM.activeDur);
      _trimRenderAxisCurves();
    }
  });

  // 时间轴拖拽交互：
  // - 外置左/右手柄（◂ ▸）调片段开头/结束（内侧亮蓝线为精确边界，不遮挡游标）
  // - 顶部「↔ 平移选区」条整体移动选区
  // - 顶部标尺红色 ▼ 游标帽、标尺、缩略图条与轴曲线空白处一律自由拖动预览游标
  const stageCol = $("#trim-tl-stage-col");
  const tracksWrap = $("#trim-tl-tracks-wrap");
  const ruler = $("#trim-tl-ruler");
  const headCap = $("#trim-tl-head-cap");
  const tip = $("#trim-tl-tip");
  let drag = null; // { kind: 'in'|'out'|'move'|'seek', startX, initIn, initOut }

  const secFromClientX = (clientX) => {
    const rect = stageCol.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    return ratio * TRIM.activeDur;
  };
  const showTip = (sec, prefix = "") => {
    if (!tip || !TRIM.activeDur) return;
    const pct = Math.max(4, Math.min(96, (sec / TRIM.activeDur) * 100));
    tip.style.left = pct.toFixed(2) + "%";
    tip.textContent = (prefix ? prefix + " " : "") + _trimFmtClock(sec);
    tip.style.display = "block";
  };
  const hideTip = () => { if (tip) tip.style.display = "none"; };

  const startDrag = (kind, e) => {
    const it = _trimActiveItem();
    if (!it || !TRIM.activeDur) return;
    e.preventDefault();
    e.stopPropagation();
    const { inS, outS } = _trimGetItemRange(it);
    drag = { kind, startX: e.clientX, initIn: inS, initOut: outS };
    if (kind === "in") $("#trim-h-in")?.classList.add("dragging");
    if (kind === "out") $("#trim-h-out")?.classList.add("dragging");
    if (kind === "seek") {
      headCap?.classList.add("dragging");
      if (tv) {
        const t = secFromClientX(e.clientX);
        tv.currentTime = t;
        showTip(t, "预览");
        _trimSyncPlayhead();
      }
    }
  };
  $("#trim-h-in")?.addEventListener("pointerdown", (e) => startDrag("in", e));
  $("#trim-h-out")?.addEventListener("pointerdown", (e) => startDrag("out", e));
  $("#trim-box-move")?.addEventListener("pointerdown", (e) => startDrag("move", e));
  headCap?.addEventListener("pointerdown", (e) => startDrag("seek", e));
  ruler?.addEventListener("pointerdown", (e) => startDrag("seek", e));
  tracksWrap?.addEventListener("pointerdown", (e) => {
    if (e.target.closest(".trim-tl-handle") || e.target.closest("#trim-box-move")) return;
    startDrag("seek", e);
  });

  window.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const it = _trimActiveItem();
    if (!it || !TRIM.activeDur || !stageCol) return;
    const rect = stageCol.getBoundingClientRect();
    const dur = TRIM.activeDur;
    if (drag.kind === "seek") {
      const t = secFromClientX(e.clientX);
      if (tv) tv.currentTime = t;
      showTip(t, "预览");
      _trimSyncPlayhead();
      return;
    }
    if (drag.kind === "in") {
      let t = secFromClientX(e.clientX);
      t = _trimSnapToKeyframe(t, dur, rect.width);
      t = Math.max(0, Math.min(drag.initOut - 0.3, t));
      it.in_sec = Math.round(t * 100) / 100;
      if (tv) { tv.pause(); tv.currentTime = it.in_sec; }
      showTip(it.in_sec, "开头");
      _trimSyncTimelineUI(true);
      _trimSyncPlayhead();
      trimRenderTable();
      return;
    }
    if (drag.kind === "out") {
      let t = secFromClientX(e.clientX);
      t = _trimSnapToKeyframe(t, dur, rect.width);
      t = Math.max(drag.initIn + 0.3, Math.min(dur, t));
      it.out_sec = Math.round(t * 100) / 100;
      if (tv) { tv.pause(); tv.currentTime = it.out_sec; }
      showTip(it.out_sec, "结束");
      _trimSyncTimelineUI(true);
      _trimSyncPlayhead();
      trimRenderTable();
      return;
    }
    if (drag.kind === "move") {
      const span = drag.initOut - drag.initIn;
      const dt = ((e.clientX - drag.startX) / Math.max(1, rect.width)) * dur;
      let nIn = Math.max(0, Math.min(dur - span, drag.initIn + dt));
      nIn = _trimSnapToKeyframe(nIn, dur, rect.width);
      nIn = Math.max(0, Math.min(dur - span, nIn));
      it.in_sec = Math.round(nIn * 100) / 100;
      it.out_sec = Math.round((nIn + span) * 100) / 100;
      if (tv) { tv.pause(); tv.currentTime = it.in_sec; }
      showTip(it.in_sec, "区间");
      _trimSyncTimelineUI(true);
      _trimSyncPlayhead();
      trimRenderTable();
    }
  });
  window.addEventListener("pointerup", () => {
    if (!drag) return;
    $("#trim-h-in")?.classList.remove("dragging");
    $("#trim-h-out")?.classList.remove("dragging");
    headCap?.classList.remove("dragging");
    hideTip();
    drag = null;
  });

  // 键盘快捷键（支持主键盘方向键 + 小键盘 4/6 左右滑动视频，1/3 ±5s，,/. 逐帧，0/5/Space 播放，7/I 设开头，9/O 设结束）
  window.addEventListener("keydown", (e) => {
    if (st.activeView !== "trim" || !TRIM.activePath) return;
    if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
    const code = e.code || "";
    const key = e.key || "";
    const isLeft = key === "ArrowLeft" || code === "ArrowLeft" || code === "Numpad4";
    const isRight = key === "ArrowRight" || code === "ArrowRight" || code === "Numpad6";
    const isPlay = code === "Space" || code === "Numpad0" || code === "Numpad5";
    const isFastBack = code === "Numpad1";
    const isFastFwd = code === "Numpad3";
    const isFrameBack = key === "," || key === "<";
    const isFrameFwd = key === "." || key === ">";
    const isMarkIn = key === "i" || key === "I" || code === "Numpad7";
    const isMarkOut = key === "o" || key === "O" || code === "Numpad9";
    if (!(isLeft || isRight || isPlay || isFastBack || isFastFwd || isFrameBack || isFrameFwd || isMarkIn || isMarkOut)) return;
    if (document.activeElement && document.activeElement.tagName === "BUTTON") {
      try { document.activeElement.blur(); } catch (_) {}
    }
    e.preventDefault();
    if (isPlay) { playBtn?.click(); }
    else if (isLeft) { stepBy(e.ctrlKey ? -frameStep() : (e.shiftKey ? -5 : -1)); }
    else if (isRight) { stepBy(e.ctrlKey ? frameStep() : (e.shiftKey ? 5 : 1)); }
    else if (isFastBack) { stepBy(-5); }
    else if (isFastFwd) { stepBy(5); }
    else if (isFrameBack) { stepBy(-frameStep()); }
    else if (isFrameFwd) { stepBy(frameStep()); }
    else if (isMarkIn) { $("#trim-mark-start")?.click(); }
    else if (isMarkOut) { $("#trim-mark-end")?.click(); }
  });

  $("#trim-tl-zoom")?.addEventListener("input", (e) => _trimApplyZoom(e.target.value));
  $("#trim-tl-scroll")?.addEventListener("wheel", (e) => {
    if (!e.ctrlKey) return;
    e.preventDefault();
    const nz = Math.max(1, Math.min(10, TRIM.zoom + (e.deltaY < 0 ? 0.5 : -0.5)));
    $("#trim-tl-zoom").value = String(nz);
    _trimApplyZoom(nz);
  }, { passive: false });

  $("#trim-mark-start")?.addEventListener("click", () => {
    const it = _trimActiveItem();
    if (!tv || !it) return;
    const { outS } = _trimGetItemRange(it);
    const cur = Math.max(0, Math.min(outS - 0.3, Math.round((Number(tv.currentTime) || 0) * 100) / 100));
    it.in_sec = cur;
    _trimSyncTimelineUI(true);
    trimRenderTable();
  });
  $("#trim-mark-end")?.addEventListener("click", () => {
    const it = _trimActiveItem();
    if (!tv || !it) return;
    const { dur, inS } = _trimGetItemRange(it);
    const cur = Math.max(inS + 0.3, Math.min(dur, Math.round((Number(tv.currentTime) || 0) * 100) / 100));
    it.out_sec = cur;
    _trimSyncTimelineUI(true);
    trimRenderTable();
  });
  $("#trim-mark-reset")?.addEventListener("click", () => {
    const it = _trimActiveItem();
    if (!it) return;
    it.in_sec = 0;
    it.out_sec = Number(it.duration) || 0;
    _trimSyncTimelineUI(true);
    trimRenderTable();
  });

  const applyInTimecode = (reformat) => {
    const it = _trimActiveItem();
    if (!it) return;
    const { outS } = _trimGetItemRange(it);
    const parsed = _trimParseTimecode($("#trim-in-sec").value);
    if (Number.isNaN(parsed)) {
      if (reformat) $("#trim-in-sec").value = _trimFmtClock(it.in_sec || 0);
      return;
    }
    const v = Math.max(0, Math.min(outS - 0.3, parsed));
    it.in_sec = Math.round(v * 100) / 100;
    if (tv) { tv.pause(); tv.currentTime = it.in_sec; }
    if (reformat) $("#trim-in-sec").value = _trimFmtClock(it.in_sec);
    _trimSyncTimelineUI(false);
    _trimSyncPlayhead();
    trimRenderTable();
  };
  const applyOutTimecode = (reformat) => {
    const it = _trimActiveItem();
    if (!it) return;
    const { dur, inS } = _trimGetItemRange(it);
    const rawStr = ($("#trim-out-sec").value || "").trim();
    const parsed = rawStr === "" ? dur : _trimParseTimecode(rawStr);
    if (Number.isNaN(parsed)) {
      if (reformat) $("#trim-out-sec").value = _trimFmtClock(it.out_sec || dur);
      return;
    }
    const v = parsed <= 0 ? dur : Math.max(inS + 0.3, Math.min(dur, parsed));
    it.out_sec = Math.round(v * 100) / 100;
    if (tv) { tv.pause(); tv.currentTime = it.out_sec; }
    if (reformat) $("#trim-out-sec").value = _trimFmtClock(it.out_sec);
    _trimSyncTimelineUI(false);
    _trimSyncPlayhead();
    trimRenderTable();
  };
  $("#trim-in-sec")?.addEventListener("change", () => applyInTimecode(true));
  $("#trim-in-sec")?.addEventListener("blur", () => applyInTimecode(true));
  $("#trim-in-sec")?.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); applyInTimecode(true); e.target.blur(); } });
  $("#trim-out-sec")?.addEventListener("change", () => applyOutTimecode(true));
  $("#trim-out-sec")?.addEventListener("blur", () => applyOutTimecode(true));
  $("#trim-out-sec")?.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); applyOutTimecode(true); e.target.blur(); } });

  // 输出模式切换（导出独立片段 vs 覆盖原片）
  $("#trim-outmode-group")?.addEventListener("click", (e) => {
    const lbl = e.target.closest("label[data-mode]");
    if (!lbl) return;
    TRIM.outputMode = lbl.dataset.mode === "overwrite" ? "overwrite" : "clip";
    document.querySelectorAll("#trim-outmode-group label").forEach(el => {
      const on = el.dataset.mode === TRIM.outputMode;
      el.classList.toggle("on", on);
      const radio = el.querySelector("input[type=radio]");
      if (radio) radio.checked = on;
    });
    const bakRow = $("#trim-keep-bak-row");
    if (bakRow) bakRow.style.display = TRIM.outputMode === "overwrite" ? "" : "none";
    const startBtn = $("#trim-start-btn");
    if (startBtn) startBtn.textContent = TRIM.outputMode === "clip" ? "✂ 导出所选片段" : "✂ 覆盖裁剪原片";
  });

  $("#trim-check-all")?.addEventListener("change", (e) => {
    if (e.target.checked) TRIM.items.forEach(x => TRIM.selected.add(x.path));
    else TRIM.selected.clear();
    trimRenderTable();
  });
  $("#trim-tbody")?.addEventListener("change", (e) => {
    const ck = e.target.closest(".trim-ck");
    if (!ck) return;
    const p = ck.dataset.path;
    if (ck.checked) TRIM.selected.add(p); else TRIM.selected.delete(p);
    trimRenderTable();
  });
  $("#trim-tbody")?.addEventListener("click", async (e) => {
    const ob = e.target.closest(".trim-row-open");
    if (ob) {
      e.stopPropagation();
      await post("/api/shrink/open_file", { path: ob.dataset.out });
      return;
    }
    const rb = e.target.closest(".trim-row-restore");
    if (rb) {
      e.stopPropagation();
      await _trimRestorePaths([rb.dataset.path]);
      return;
    }
    const pb = e.target.closest(".trim-row-pv");
    if (pb) {
      e.stopPropagation();
      const it = TRIM.items.find(x => x.path === pb.dataset.path);
      if (it) _trimLoadPreview(it, true);
      return;
    }
    const scb = e.target.closest(".trim-row-script");
    if (scb) {
      e.stopPropagation();
      const it = TRIM.items.find(x => x.path === scb.dataset.path);
      if (it) await trimPickExternalScriptsFor(it);
      return;
    }
    if (e.target.closest("input,button")) return;
    const tr = e.target.closest("tr[data-path]");
    if (tr) {
      const it = TRIM.items.find(x => x.path === tr.dataset.path);
      if (it) _trimLoadPreview(it, false);
    }
  });

  $("#trim-add-lib")?.addEventListener("click", async () => {
    if (!st.videos.length || st.dirty.library) await refreshLibrary();
    TRIM.libPicked.clear();
    $("#trim-lib-modal").style.display = "flex";
    trimRenderLibModal();
  });
  const closeLib = () => { $("#trim-lib-modal").style.display = "none"; };
  $("#trim-lib-close")?.addEventListener("click", closeLib);
  $("#trim-lib-cancel")?.addEventListener("click", closeLib);
  $("#trim-lib-search")?.addEventListener("input", trimRenderLibModal);
  $("#trim-lib-clear")?.addEventListener("click", () => { TRIM.libPicked.clear(); trimRenderLibModal(); });
  $("#trim-lib-list")?.addEventListener("change", (e) => {
    const ck = e.target.closest(".trim-lib-ck");
    if (!ck) return;
    const vid = parseInt(ck.dataset.vid, 10);
    if (ck.checked) TRIM.libPicked.add(vid); else TRIM.libPicked.delete(vid);
    $("#trim-lib-sel-info").textContent = `已选 ${TRIM.libPicked.size} 个`;
  });
  $("#trim-lib-confirm")?.addEventListener("click", async () => {
    const ids = [...TRIM.libPicked];
    closeLib();
    if (ids.length) await trimAddTargets({ videoIds: ids });
  });

  $("#trim-add-files")?.addEventListener("click", async () => {
    const r = await post("/api/pick_files", { kind: "video_and_script" });
    if (r && r.ok && r.paths && r.paths.length) await trimAddTargets({ paths: r.paths });
  });
  $("#trim-add-scripts")?.addEventListener("click", () => trimPickExternalScriptsFor(null));
  $("#trim-pv-add-script")?.addEventListener("click", () => trimPickExternalScriptsFor(_trimActiveItem()));
  $("#trim-pv-clear-script")?.addEventListener("click", () => {
    const it = _trimActiveItem();
    if (!it) return;
    it.extra_scripts = [];
    _trimSyncTimelineUI(false);
    _trimLoadScriptCurves(it);
    trimRenderTable();
  });

  $("#trim-rm-sel")?.addEventListener("click", () => {
    if (!TRIM.selected.size) return;
    const removingActive = TRIM.activePath && TRIM.selected.has(TRIM.activePath);
    TRIM.items = TRIM.items.filter(x => !TRIM.selected.has(x.path));
    TRIM.selected.clear();
    if (removingActive) _trimLoadPreview(TRIM.items[0] || null, false);
    trimRenderTable();
  });
  $("#trim-clear")?.addEventListener("click", () => {
    if (TRIM.live && TRIM.live.running) { alert("正在裁剪中，请先取消后再清空"); return; }
    TRIM.items = [];
    TRIM.selected.clear();
    TRIM.live = null;
    _trimLoadPreview(null);
    trimRenderTable();
    $("#trim-status-line").textContent = "就绪";
    $("#trim-overall-bar").style.width = "0%";
  });

  $("#trim-restore-all")?.addEventListener("click", async () => {
    const liveItems = (TRIM.live && TRIM.live.items) || {};
    const paths = TRIM.items
      .filter(it => {
        const lv = liveItems[it.path];
        return (lv && lv.has_bak !== undefined) ? !!lv.has_bak : !!it.has_bak;
      })
      .map(it => it.path);
    await _trimRestorePaths(paths);
  });

  $("#trim-start-btn")?.addEventListener("click", async () => {
    if (!TRIM.items.length) { alert("请先添加待裁剪的视频"); return; }
    // 计算每个视频的 trim_start / trim_end（只提交已拖动过选框的视频，若仅 1 个视频未拖动则提示）
    const payloadItems = TRIM.items.map(it => {
      const { dur, inS, outS } = _trimGetItemRange(it);
      const tStart = Math.max(0, Math.round(inS * 100) / 100);
      const tEnd = Math.max(0, Math.round((dur - outS) * 100) / 100);
      const entry = { path: it.path, video_id: it.video_id ?? null, trim_start: tStart, trim_end: tEnd };
      if (Array.isArray(it.extra_scripts) && it.extra_scripts.length) {
        entry.extra_scripts = [...it.extra_scripts];
      }
      return entry;
    }).filter(x => x.trim_start > 0.01 || x.trim_end > 0.01);

    if (!payloadItems.length) {
      alert("请先拖动上方时间轴蓝色选框的左右手柄（或填写开头/结束秒数）选定要剪辑的区间");
      return;
    }
    if (TRIM.outputMode === "overwrite") {
      // 覆盖模式必须先释放预览句柄，避免 Windows 文件锁
      _trimReleaseVideo();
    }
    const r = await post("/api/trim/submit", {
      items: payloadItems,
      trim_start: 0,
      trim_end: 0,
      output_mode: TRIM.outputMode,
      mode: $("#trim-mode").value,
      preset: $("#trim-preset").value,
      keep_bak: !!$("#trim-keep-bak").checked,
      sync_scripts: !!$("#trim-sync-scripts").checked,
    });
    if (!r || !r.ok) { alert((r && r.error) || "提交裁剪任务失败"); return; }
    $("#trim-start-btn").disabled = true;
    $("#trim-cancel-btn").disabled = false;
    $("#trim-status-line").textContent = `已提交裁剪任务 #${r.task_id}…`;
    beginPolling();
    await trimPollStatus();
    if (!TRIM.pollTimer) TRIM.pollTimer = setInterval(trimPollStatus, 500);
  });

  $("#trim-cancel-btn")?.addEventListener("click", async () => {
    const tid = TRIM.live && TRIM.live.task_id;
    await post("/api/tasks/cancel", tid ? { task_id: tid } : {});
    $("#trim-status-line").textContent = "正在取消裁剪并清理临时文件…";
  });
  $("#trim-open-tasks")?.addEventListener("click", () => switchView("tasks"));
})();

// ---- 启动 ----
(async function init(){ await _winInitState(); await refreshConfig(); OSR_BRIDGE.refresh(); if (st.configured) { beginPolling(); switchView("library"); } })();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
