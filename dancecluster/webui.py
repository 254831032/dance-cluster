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
import socket
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file

from . import config, ffmpeg, flow, funscript, pipeline, pose, scripts
from .config import AppConfig
from .db import Store, _now

app = Flask(__name__)

_lock = threading.Lock()
_ui = {"desktop": False, "window": None}
_app_state: dict = {"cache_dir": ""}
_video_path_cache: dict[int, tuple[str, str]] = {}
_video_path_cache_guard = threading.Lock()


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


@app.after_request
def _compress_json_response(resp: Response):
    """对较大的 JSON 响应启用 gzip 压缩（跳过流式/SSE/已编码响应），缩小 /api/library 与 /api/groups 体积。"""
    try:
        if (
            resp.direct_passthrough
            or resp.status_code < 200
            or resp.status_code >= 300
            or "Content-Encoding" in resp.headers
            or "gzip" not in (request.headers.get("Accept-Encoding") or "").lower()
        ):
            return resp
        ctype = resp.content_type or ""
        if "application/json" not in ctype:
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


def _ensure_cache(row, need_pose: bool = True) -> bool:
    """预览前确保该视频的中间文件存在；缺失则从源视频按需重建。

    带 per-video 锁，避免并发预览触发重复提取。源视频缺失时返回 False。
    need_pose=False 时只保证 clip.mp4 + audio，不要求 pose.npz，也不触发骨架提取
    （用于只加载 clip/audio 的预览，避免误跑 MediaPipe 慢提取）。
    """
    vid = int(row["id"])
    with _ensure_locks_guard:
        lock = _ensure_locks.setdefault(vid, threading.Lock())
    with lock:
        cdir = Path(row["cache_dir"])
        needed = (cdir / "clip.mp4", cdir / "pose.npz", cdir / "audio.m4a") if need_pose else (cdir / "clip.mp4", cdir / "audio.m4a")
        if all(p.exists() for p in needed):
            return True
        try:
            pipeline.ensure_video_cache(row, _cfg(), with_pose=need_pose)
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


def _task_summary(t: dict) -> dict:
    return {
        "id": t["id"], "kind": t["kind"], "state": t["state"],
        "progress": t["progress"], "total": t["total"], "stage": t["stage"],
        "name": t["name"],
        "detail": json.loads(t["detail"] or "{}"),
        "error": t["error"],
        "created_at": t["created_at"], "started_at": t["started_at"],
        "finished_at": t["finished_at"],
    }


def _is_running() -> bool:
    try:
        store = _store()
        try:
            return bool(store.task_by_state("running"))
        finally:
            store.close()
    except Exception:
        return False


def _snapshot(store=None) -> dict:
    """从 DB 读当前运行任务 + 最近任务列表。store 可复用（SSE 长连接时传入，避免反复开关连接）。"""
    owns = store is None
    if store is None:
        try:
            store = _store()
        except RuntimeError:
            return {"running": False, "progress": 0, "total": 0, "stage": "",
                    "name": "", "log": [], "error": "", "tasks": []}
    try:
        running = store.task_by_state("running")
        tasks = store.list_tasks(limit=50)
    finally:
        if owns:
            store.close()
    cur = running[0] if running else None
    last = tasks[0] if tasks else None
    src = cur or last
    return {
        "running": bool(cur),
        "kind": (src or {}).get("kind", ""),
        "progress": (src or {}).get("progress", 0),
        "total": (src or {}).get("total", 0),
        "stage": (src or {}).get("stage", ""),
        "name": (src or {}).get("name", ""),
        "log": json.loads((cur or {}).get("log") or "[]") if cur else [],
        "error": (src or {}).get("error", ""),
        "tasks": [_task_summary(t) for t in tasks],
    }


# ---------- 任务队列（持久化 + 单 worker 串行） ----------
_task_queue: queue.Queue = queue.Queue()
_task_thread: threading.Thread | None = None
_task_cancel: dict = {"flag": False}

_KIND_LABEL = {"music": "音乐分组", "dance": "动作分组"}


def _ensure_task_worker() -> None:
    global _task_thread
    if _task_thread is None or not _task_thread.is_alive():
        _task_thread = threading.Thread(target=_task_worker, daemon=True)
        _task_thread.start()


def _task_worker() -> None:
    while True:
        item = _task_queue.get()
        if item is None:
            break
        task_id, kind, payload = item
        try:
            _run_task(task_id, kind, payload)
        except Exception:
            tb = traceback.format_exc()
            store = _store()
            try:
                store.update_task(task_id, state="failed", stage="出错",
                                  error=tb, finished_at=_now())
            finally:
                store.close()
        finally:
            _task_queue.task_done()


def submit_task(kind: str, payload: dict) -> tuple[int, str | None]:
    """提交任务：落库 pending + 入队。返回 (task_id, error)。"""
    store = _store()
    try:
        if store.task_by_state("running"):
            return 0, "有任务正在运行，请稍候或先取消"
        tid = store.create_task(kind)
    finally:
        store.close()
    _task_queue.put((tid, kind, payload))
    _ensure_task_worker()
    return tid, None


def _run_task(task_id: int, kind: str, payload: dict) -> None:
    logs: list[str] = []

    def _log_task(msg: str) -> None:
        logs.append(msg)

    def progress(i: int, total: int, name: str, stage: str) -> None:
        if _task_cancel["flag"]:
            raise _Cancelled()
        store = _store()
        try:
            store.update_task(task_id, progress=int(i), total=int(total), name=name, stage=stage)
        finally:
            store.close()

    _task_cancel["flag"] = False
    store = _store()
    try:
        store.update_task(task_id, state="running", started_at=_now(), stage="准备中")
    finally:
        store.close()

    def _finish(state: str, stage: str, error: str = "") -> None:
        store = _store()
        try:
            store.update_task(task_id, state=state, stage=stage, error=error,
                              finished_at=_now(), log=json.dumps(logs, ensure_ascii=False))
        finally:
            store.close()

    try:
        if kind == "music":
            _run_music_task(task_id, payload, progress, _log_task)
        elif kind == "dance":
            _run_dance_task(task_id, payload, progress, _log_task)
        else:
            raise RuntimeError(f"未知任务类型：{kind}")
        _finish("done", "完成")
    except _Cancelled:
        _finish("canceled", "已取消")
    except Exception:
        tb = traceback.format_exc()
        _log_task(tb)
        _finish("failed", "出错", error=tb)


def _counts() -> dict:
    """统计各状态视频数（单条 SQL 聚合，避免全表扫描）。"""
    store = _store()
    try:
        return store.video_counts()
    finally:
        store.close()


def _run_music_task(task_id: int, payload: dict, progress, log) -> None:
    cfg = _cfg()
    cfg.clip.start = float(payload.get("start", 0.0))
    cfg.clip.duration = float(payload.get("duration", 15.0))
    cfg.match.music_threshold = float(payload.get("music", 0.55))
    cfg.match.dance_threshold = float(payload.get("dance", 0.35))
    cfg.match.mirror_invariant = bool(payload.get("mirror", True))

    store = _store()
    store.reset_stale_extracting()
    store.close()

    scan = payload.get("scan")
    if scan:
        folder = scan.get("folder")
        paths = scan.get("paths")
        if folder:
            log(f"扫描文件夹：{folder}")
            pipeline.register_folder(folder, cfg, progress=progress)
        elif paths:
            log("扫描视频文件…")
            pipeline.register_videos(paths, cfg, progress=progress)

    before = _counts()
    log(f"开始提取（待处理 {before['pending']} 个，已完成 {before['done']} 个将跳过）…")
    records = pipeline.process_pending(cfg, progress=progress, only_ids=payload.get("ids"), with_pose=False)
    log("提取完成，正在分组…")
    pipeline.group(records, cfg)
    pre_generate_thumbs([r.id for r in records])
    after = _counts()

    # 详情：本任务范围内的每视频状态
    store = _store()
    try:
        rows = store.all_videos()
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
        store.update_task(task_id, detail=json.dumps(detail, ensure_ascii=False))
    finally:
        store.close()

    log(
        f"完成：共 {after['total']} 个视频，"
        f"已完成 {after['done']} 个（本次新增 {max(after['done'] - before['done'], 0)} 个，"
        f"跳过 {before['done']} 个已完成），失败 {after['error']} 个，待处理 {after['pending']} 个"
    )


def _run_dance_task(task_id: int, payload: dict, progress, log) -> None:
    ids = [int(x) for x in payload.get("ids", [])]
    res = pipeline.submit_dance_group(ids, _cfg(), progress=progress)
    if not res.get("ok"):
        log(f"动作分组失败：{res.get('error')}")
    else:
        log(f"动作分组完成：{res.get('grouped')}/{res.get('total')} 个有骨架")
    store = _store()
    try:
        store.update_task(task_id, detail=json.dumps({
            "grouped": res.get("grouped", 0), "total": res.get("total", 0),
        }, ensure_ascii=False))
    finally:
        store.close()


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
    return send_file(p, max_age=86400 * 7)


@app.get("/")
def index():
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
        videos = [
            {
                "id": r["id"],
                "name": r["name"],
                "duration": round(float(r["duration"] or 0), 1),
                "width": int(r["width"] or 0),
                "height": int(r["height"] or 0),
                "status": r["status"],
                "tempo": round(float(r["tempo"] or 0), 1),
                "music_group": r["music_group"],
                "dance_group": r["dance_group"],
                "confidence": round(float(r["confidence"]), 2) if r["confidence"] is not None else None,
                "cats": cat_map.get(int(r["id"]), []),
                "music_name": music_names.get(r["music_group"], f"M{r['music_group']}") if r["music_group"] is not None else None,
                "dance_name": dance_names.get(r["dance_group"], f"D{r['dance_group']}") if r["dance_group"] is not None else None,
                "funscript_count": int(r["funscript_count"] or 0),
                "funscript_axes": json.loads(r["funscript_axes"]) if r["funscript_axes"] else [],
                "dance_grouped": int(r["dance_grouped"] or 0),
                "music_state": int(r["music_state"] or 0),
                "dance_state": int(r["dance_state"] or 0),
            }
            for r in store.list_videos_meta()
        ]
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
    })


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
    row = _get_row(video_id)
    if row is None:
        return jsonify({"ok": False, "error": "视频不存在"}), 404
    try:
        files = funscript.find_for(row["path"])
    except Exception:
        files = []
    axes = []
    for axis, path in files:
        tracks = funscript.parse_tracks(path)
        if axis and axis != "main":
            # 带轴后缀的文件：轴名以文件名为准（内容 actions 一律是 L0）
            acts = tracks.get("L0")
            if acts is None and tracks:
                acts = next(iter(tracks.values()))
            if acts:
                st = funscript._stats(acts)
                axes.append({
                    "axis": funscript._axis_name(axis),
                    "path": str(path),
                    "count": st["count"],
                    "duration_ms": st["duration_ms"],
                    "speed": st["speed"],
                    "actions": acts,
                })
        else:
            # 主文件：可能是单文件多轴，按内容
            for ax, acts in tracks.items():
                st = funscript._stats(acts)
                axes.append({
                    "axis": ax,
                    "path": str(path),
                    "count": st["count"],
                    "duration_ms": st["duration_ms"],
                    "speed": st["speed"],
                    "actions": acts,
                })
    return jsonify({"ok": True, "count": len(axes), "axes": axes})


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
        return jsonify({"groups": store.groups_overview(gtype), "configured": True})
    finally:
        store.close()


@app.post("/api/groups/rename")
def groups_rename():
    body = request.get_json(force=True, silent=True) or {}
    gtype = str(body.get("type", "music"))
    key = int(body.get("key", -1))
    name = str(body.get("name", "")).strip()
    if gtype not in ("music", "dance") or key < 0 or not name:
        return jsonify({"ok": False, "error": "参数不完整"}), 400
    store = _store()
    try:
        store.rename_group(gtype, key, name)
        return jsonify({"ok": True})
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
    if not row or not _ensure_cache(row, need_pose=False):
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
    if not row or not _ensure_cache(row, need_pose=False):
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
    return send_file(p, mimetype="text/html")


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
    store = _store()
    try:
        running = bool(store.task_by_state("running"))
    finally:
        store.close()
    if running:
        return jsonify({"ok": False, "error": "有任务正在运行，请先取消"}), 409
    cfg = _cfg()
    try:
        pipeline.clear_all(cfg)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    _invalidate_video_cache()
    return jsonify({"ok": True})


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
    try:
        import webview

        kind = getattr(webview, "FileDialog", None)
        dialog = kind.OPEN if kind is not None else webview.OPEN_DIALOG
        result = win.create_file_dialog(dialog, allow_multiple=True)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"打开选择框失败：{exc}"}), 500
    if not result:
        return jsonify({"ok": False, "error": "已取消"}), 400
    paths = list(result) if isinstance(result, (list, tuple)) else [result]
    return jsonify({"ok": True, "paths": [str(x) for x in paths]})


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


@app.get("/api/mode")
def mode():
    return jsonify({"desktop": bool(_ui["desktop"])})


@app.get("/api/status")
def status():
    return jsonify(_snapshot())


@app.get("/api/tasks")
def tasks():
    store = _store()
    try:
        rows = store.list_tasks(limit=100)
    finally:
        store.close()
    return jsonify({"tasks": [_task_summary(t) for t in rows]})


@app.get("/api/tasks/<int:task_id>")
def task_detail(task_id):
    store = _store()
    try:
        t = store.get_task(task_id)
    finally:
        store.close()
    if not t:
        return jsonify({"ok": False, "error": "任务不存在"}), 404
    return jsonify({"task": _task_summary(t), "log": json.loads(t["log"] or "[]")})


@app.get("/api/events")
def events():
    """SSE：实时推送状态/进度/日志变化，替代前端 700ms 轮询。"""
    def gen():
        last_sig = None
        try:
            store = _store()
        except RuntimeError:
            store = None
        try:
            while True:
                snap = _snapshot(store)
                sig = (
                    snap["running"], snap["progress"], snap["total"],
                    snap["stage"], snap["name"], snap["error"], len(snap["log"]),
                )
                if sig != last_sig:
                    last_sig = sig
                    yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
                time.sleep(0.5)
        finally:
            if store is not None:
                store.close()
    return Response(gen(), mimetype="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })


@app.post("/api/cancel")
def cancel():
    _task_cancel["flag"] = True
    return jsonify({"ok": True})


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
  :root { --bg:#0e1116; --panel:#161a22; --line:#262c38; --text:#e8ebf1; --dim:#8a93a6;
          --accent:#5b8cff; --warn:#ffb454; --bad:#ff6b6b; --ok:#4bd08a; }
  * { box-sizing: border-box; }
  html,body { margin:0; height:100%; }
  body { background:var(--bg); color:var(--text); font:14px/1.55 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif; }
  .app { display:flex; height:100vh; }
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
  /* 脚本编辑器：固定覆盖层铺满（避开 main 高度/滚动带来的错位） */
  #view-funscript.active { display:flex; flex-direction:column; position:fixed; top:0; left:220px; right:0; bottom:0; z-index:40; padding:12px 16px; background:var(--bg); }
  #view-funscript .fs-bar { display:flex; align-items:center; gap:10px; margin-bottom:8px; flex-wrap:wrap; flex:0 0 auto; }
  #view-funscript .fs-frame { flex:1 1 auto; min-height:0; width:100%; border:0; border-radius:8px; background:#0b1120; display:block; }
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
  .group-head .tag { background:var(--accent); color:#fff; border-radius:6px; padding:2px 8px; font-size:12px; }
  .group-head input[type=text] { flex:0 1 320px; }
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
  .settings-box { max-width:560px; margin:30px auto 0; }
  .path-box { flex:1; background:#0c0f15; border:1px solid var(--line); border-radius:8px; padding:8px 10px; font-size:13px; color:var(--dim); word-break:break-all; min-height:38px; }
  .path-box.set { color:var(--text); border-color:#33405a; }
  .modal { position:fixed; inset:0; background:rgba(0,0,0,.62); display:flex; align-items:center; justify-content:center; z-index:100; }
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
  .mv-item { padding:6px 8px; border-radius:6px; cursor:pointer; font-size:13px; color:var(--text); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .mv-item:hover { background:#1c222d; }
  .mv-item.on { background:#2a3346; }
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
  .hover-btns { position:absolute; left:0; right:0; bottom:0; display:flex; gap:4px; padding:6px; background:linear-gradient(transparent, rgba(0,0,0,.75)); opacity:0; transition:opacity .15s; }
  .thumb-wrap:hover .hover-btns, .group-preview:hover .hover-btns { opacity:1; }
  .hover-btns button { padding:3px 9px; font-size:11px; border-radius:6px; background:rgba(30,36,48,.92); color:#fff; border:1px solid rgba(255,255,255,.16); cursor:pointer; line-height:1.4; }
  .hover-btns button:hover { background:var(--accent); border-color:var(--accent); }
  .skel-stage { position:relative; background:#000; border-radius:8px; overflow:hidden; margin:0 auto; }
  .test-grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  @media (max-width:900px) { .test-grid { grid-template-columns:1fr; } }
  .skel3d-stage { position:relative; height:420px; background:#0a0d12; border-radius:8px; overflow:hidden; cursor:grab; }
  .skel3d-stage:active { cursor:grabbing; }
  .skel3d-stage canvas { width:100%; height:100%; display:block; }
  .skel-ctrl { display:flex; align-items:center; gap:8px; padding:6px 2px; }
  .skel-stage video { width:100%; height:100%; object-fit:contain; display:block; max-height:none; }
  .skel-stage canvas { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; z-index:1; }
  .list-name { cursor:pointer; }
  .list-name:hover { color:#8fb0ff; text-decoration:underline; }

  /* 左下角任务加载指示器 + hover 浮窗 */
  #task-spinner { position:fixed; right:16px; bottom:16px; width:44px; height:44px; z-index:10000; }
  #task-spinner.hidden { display:none; }
  .spinner-ring { width:44px; height:44px; border-radius:50%; border:4px solid rgba(91,140,255,0.22); border-top-color:var(--accent); animation:dcspin 0.8s linear infinite; }
  @keyframes dcspin { to { transform:rotate(360deg); } }
  .task-hover { position:absolute; right:56px; bottom:0; width:280px; background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px; box-shadow:0 10px 32px rgba(0,0,0,0.55); opacity:0; visibility:hidden; transform:translateY(6px); transition:opacity .16s, transform .16s, visibility .16s; pointer-events:none; z-index:10001; }
  #task-spinner:hover .task-hover { opacity:1; visibility:visible; transform:translateY(0); }
  .th-title { font-weight:600; margin-bottom:2px; }
  .th-stage { font-size:12px; color:var(--dim); min-height:16px; word-break:break-all; }
  .th-bar { height:6px; background:var(--line); border-radius:3px; overflow:hidden; margin:8px 0 6px; }
  .th-bar > div { height:100%; background:var(--accent); border-radius:3px; width:0%; transition:width .3s; }
  .th-count { font-size:12px; color:var(--dim); }

  /* 任务页 */
  .tasks-head { display:flex; align-items:center; justify-content:space-between; margin-bottom:4px; }
  .tasks-head h2 { margin:0; }
  .task-item { border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin-bottom:10px; background:var(--panel); }
  .task-row { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  .task-row b { margin-left:2px; }
  .task-row .grow { flex:1; }
  .badge.running { color:var(--warn); }
  .badge.bad { color:var(--bad); }
  .badge.dim { color:var(--dim); }
  .task-detail { margin-top:10px; border-top:1px dashed var(--line); padding-top:10px; }
  .task-detail.hidden { display:none; }
  .task-vid { display:flex; gap:8px; align-items:center; padding:3px 0; font-size:12px; }
  .task-vid .nm { flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .task-log { margin-top:10px; background:#0a0d12; border-radius:6px; padding:8px 10px; max-height:220px; overflow:auto; font:11px/1.5 monospace; white-space:pre-wrap; color:var(--dim); }
</style>
</head>
<body>
<div class="app">
  <aside>
    <div class="brand">DanceCluster<small>舞蹈视频自动分组</small></div>
    <nav>
      <button class="nav active" data-view="library"><span class="n">▤</span>原文件</button>
      <button class="nav" data-view="music"><span class="n">♪</span>音频分组</button>
      <button class="nav" data-view="dance"><span class="n">✣</span>动作分组</button>
      <button class="nav" data-view="tasks"><span class="n">📋</span>任务</button>
      <button class="nav" data-view="test"><span class="n">🧪</span>测试</button>
      <button class="nav" data-view="funscript"><span class="n">✎</span>脚本编辑器</button>
    </nav>
    <div class="foot">
      <div style="padding:0 10px 8px"><button id="anim-btn" class="ghost small" style="width:100%">缩略图：动图</button></div>
      <button id="btn-settings">⚙ 设置</button>
    </div>
  </aside>

  <main>
    <!-- 设置 -->
    <div class="view" id="view-settings">
      <div class="settings-box panel">
        <h2>设置</h2>
        <p class="sub">缓存目录用于存放数据库和中间文件，<b>必须设置</b>。</p>
        <div class="row">
          <div id="cache-dir" class="path-box">未选择缓存目录</div>
          <button id="btn-pick-cache" class="ghost">选择…</button>
          <button id="btn-default-cache" class="ghost">使用默认目录</button>
          <button id="btn-save-cache">保存并启用</button>
        </div>
        <p class="muted" id="cache-hint"></p>
        <div class="row" style="margin-top:14px">
          <label for="pose-model" style="margin-right:10px; white-space:nowrap">MediaPipe 模型</label>
          <select id="pose-model" style="flex:1"></select>
        </div>
        <p class="muted">模型决定骨架精度与速度：Heavy 最准但慢、Full 均衡、Lite 最快但精度低。切换只影响之后新提取的视频，已完成的不会重新提取。</p>
        <div class="row" style="margin-top:18px; padding-top:14px; border-top:1px solid var(--line)">
          <button id="btn-clear" class="ghost" style="color:var(--bad)">清除全部数据（重新开始）</button>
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
          <span style="flex:1"></span>
          <select id="assign-cat" style="background:#1c222d;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px"></select>
          <button id="btn-assign" class="ghost small">归入分类</button>
          <button id="btn-preview" class="ghost small">预览</button>
          <button id="btn-scan-fs" class="ghost small">扫描脚本</button>
          <button id="btn-faststart" class="ghost small">优化原片</button>
          <button id="btn-dance-group" class="ghost small">提交动作分组</button>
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
      <p class="sub">按背景音乐分组。组名默认取组内一个视频的文件名，可点击改名。</p>
      <div id="music-groups"></div>
    </div>

    <!-- 动作分组 -->
    <div class="view" id="view-dance">
      <h2>动作分组</h2>
      <p class="sub">在每组音乐内按舞蹈动作再分。组名可点击改名。</p>
      <div id="dance-groups"></div>
    </div>

    <!-- 任务 -->
    <div class="view" id="view-tasks">
      <div class="tasks-head">
        <h2>任务</h2>
        <button id="btn-tasks-refresh" class="ghost small">刷新</button>
      </div>
      <p class="sub">提交的识别任务及每个视频的处理状态（完成 / 未处理 / 成功 / 失败）。</p>
      <div id="tasks-list"></div>
    </div>

    <!-- 测试 -->
        <div class="view" id="view-test">
      <h2>测试</h2>
      <p class="sub">视频骨架 + OSR6 运动同步对比，下方为脚本信号。</p>
      <div class="panel">
        <div class="row">
          <select id="test-video" style="background:#1c222d;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 8px;max-width:320px"></select>
          <button id="test-load" class="ghost small">加载</button>
          <button id="test-play" class="ghost small">▶ 播放</button>
          <input type="range" id="test-seek" min="0" max="100" value="0" style="flex:1;min-width:120px">
          <span id="test-time" class="muted" style="width:48px">0.0s</span>
          <label class="muted" style="white-space:nowrap"><input type="checkbox" id="test-3d-auto" checked> 3D自动旋转</label>
        </div>
      </div>
      <div class="test-grid">
        <div class="panel">
          <b>视频骨架（2D 叠加）</b>
          <div class="skel-stage" id="t2d-stage"><video id="t2d-video" playsinline preload="auto"></video><canvas id="t2d-canvas"></canvas></div>
        </div>
        <div class="panel">
          <b>OSR6 运动（真实模型）</b>
          <div id="osr6-emu" style="width:100%;height:340px;background:#0a0d12;border-radius:8px;overflow:hidden;margin-top:8px"></div>
          <p class="muted" id="osr6-emu-hint" style="margin-top:6px">真实 3D 模型（MIT 许可 · ayvajs）· 拖动旋转</p>
        </div>
      </div>
      <div class="panel">
        <b>手动控制</b>
        <label class="muted" style="display:inline-block;margin-bottom:6px"><input type="checkbox" id="manual-mode"> 手动模式（忽略信号，直接控制杯子）</label>
        <div id="manual-sliders" style="display:none">
          <div class="row" style="gap:8px;flex-wrap:wrap">
            <label class="muted">L0 <input type="range" id="m-l0" min="0" max="100" value="50" style="width:110px;vertical-align:middle"> <span id="m-l0-v">50</span></label>
            <label class="muted">L1 <input type="range" id="m-l1" min="0" max="100" value="50" style="width:110px;vertical-align:middle"> <span id="m-l1-v">50</span></label>
            <label class="muted">L2 <input type="range" id="m-l2" min="0" max="100" value="50" style="width:110px;vertical-align:middle"> <span id="m-l2-v">50</span></label>
            <label class="muted">R0 <input type="range" id="m-r0" min="0" max="100" value="50" style="width:110px;vertical-align:middle"> <span id="m-r0-v">50</span></label>
            <label class="muted">R1 <input type="range" id="m-r1" min="0" max="100" value="50" style="width:110px;vertical-align:middle"> <span id="m-r1-v">50</span></label>
            <label class="muted">R2 <input type="range" id="m-r2" min="0" max="100" value="50" style="width:110px;vertical-align:middle"> <span id="m-r2-v">50</span></label>
          </div>
        </div>
      </div>
      <div class="panel">
        <b>脚本信息</b>
        <p class="muted">六轴映射（以髋骨为准）：L0=上下 · L1=左右 · L2=前后 · R0=骨盆扭转 · R1=骨盆俯仰 · R2=骨盆侧倾（已做断点插值 + 平滑）</p>
        <div class="row" style="margin:6px 0 10px">
          <label class="muted">主行程幅度 <input type="range" id="sig-gain" min="30" max="200" value="100" style="width:110px;vertical-align:middle"></label>
        </div>
        <div class="row" style="margin:4px 0 8px;flex-wrap:wrap">
          <span class="muted">平移信号源：</span>
          <label class="muted"><input type="radio" name="src-mode" id="src-skel" checked> 骨架</label>
          <label class="muted"><input type="radio" name="src-mode" id="src-flow"> 光流(AI分割+Farneback)</label>
        </div>
        <div class="row" style="margin:4px 0 8px;flex-wrap:wrap">
          <span class="muted">启用：</span>
          <label class="muted">L0<input type="checkbox" id="en-l0" checked></label>
          <label class="muted">L1<input type="checkbox" id="en-l1" checked></label>
          <label class="muted">L2<input type="checkbox" id="en-l2" checked></label>
          <label class="muted">R0<input type="checkbox" id="en-r0" checked></label>
          <label class="muted">R1<input type="checkbox" id="en-r1" checked></label>
          <label class="muted">R2<input type="checkbox" id="en-r2" checked></label>
        </div>
        <div class="row" style="margin:4px 0 8px;flex-wrap:wrap">
          <span class="muted">反向：</span>
          <label class="muted">L0<input type="checkbox" id="inv-l0" checked></label>
          <label class="muted">L1<input type="checkbox" id="inv-l1"></label>
          <label class="muted">L2<input type="checkbox" id="inv-l2"></label>
          <label class="muted">R0<input type="checkbox" id="inv-r0"></label>
          <label class="muted">R1<input type="checkbox" id="inv-r1"></label>
          <label class="muted">R2<input type="checkbox" id="inv-r2"></label>
        </div>
        <canvas id="test-curve" height="150" style="width:100%;background:#0a0d12;border-radius:8px;display:block"></canvas>
      </div>
      <div class="panel">
        <b>3D 骨架（调试，可拖动旋转）</b>
        <div class="skel3d-stage"><canvas id="t3d-canvas"></canvas></div>
      </div>
    </div>

    </div>
    <div class="view fs-view" id="view-funscript">
      <div class="fs-bar">
        <button class="ghost small" id="funscript-tool-back" style="display:none">← 返回</button>
        <b>脚本编辑器</b>
        <span class="muted" id="funscript-tool-hint">可手动加载脚本，或从视频详情页点「脚本编辑器」自动加载</span>
        <span style="flex:1"></span>
        <button class="ghost small" id="funscript-tool-clear">新建空白</button>
        <button class="ghost small" id="funscript-tool-reload">重新加载</button>
      </div>
      <iframe id="funscript-tool-frame" class="fs-frame" src="about:blank"></iframe>
    </div>
  </main>

  <!-- 左下角任务加载指示器 -->
  <div id="task-spinner" class="hidden">
    <div class="spinner-ring"></div>
    <div class="task-hover">
      <div class="th-title" id="task-hover-title">任务处理中</div>
      <div class="th-stage" id="task-hover-stage"></div>
      <div class="th-bar"><div id="task-hover-fill"></div></div>
      <div class="th-count" id="task-hover-count"></div>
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
          <video id="skel-video" controls playsinline preload="auto"></video>
          <canvas id="skel-canvas"></canvas>
        </div>
      </div>
      <div class="pv pv-other"><div class="pv-title">原视频</div><video id="pv-video" controls playsinline></video></div>
      <div class="pv pv-other"><div class="pv-title">动作片段（前 20 秒）</div><video id="pv-clip" controls playsinline></video></div>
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
      <video id="detail-video" class="detail-thumb" controls playsinline preload="metadata"></video>
      <div class="detail-info" id="detail-info"></div>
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
      <div class="panel"><b>当前视频</b><video id="cmp-v1" controls playsinline preload="metadata" style="width:100%;max-height:360px;background:#000;border-radius:8px;margin-top:6px"></video></div>
      <div class="panel"><b>源视频</b><video id="cmp-v2" controls playsinline preload="metadata" style="width:100%;max-height:360px;background:#000;border-radius:8px;margin-top:6px"></video></div>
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
        <select id="play-speed" class="speed-sel" title="播放速度（0.25x ~ 1x）">
          <option value="0.25">0.25x</option>
          <option value="0.5">0.5x</option>
          <option value="0.75">0.75x</option>
          <option value="1" selected>1x</option>
        </select>
        <button class="ghost small" id="play-close">✕ 关闭</button>
      </div>
    </div>
    <video id="play-video" controls playsinline style="width:100%;max-height:72vh;background:#000;border-radius:8px"></video>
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
    if (!v.getAttribute("src") && v.dataset.src) v.src = v.dataset.src;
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
  const top = _topModalEl();
  const fsActive = !!document.getElementById("view-funscript")?.classList.contains("active");
  const heavyModal = !!(top && top.id === "compare-modal");
  let hasDeferredThumbs = false;
  // 脚本编辑器被弹窗遮挡或切到其它主页面时暂停内部视频与波形/3D重绘
  _notifyEditorVisibility(fsActive && !top);
  // 1. 被遮挡区域分级处理：
  //    - 非当前主页面（含切到脚本编辑器）或重负载对比弹窗：动图立即彻底卸载 src 释放显存/硬解
  //    - 普通弹窗（详情/预览/选择等）：动图先仅 pause() 以便短暂停留秒恢复，超过 10 秒再彻底卸载
  //    - 普通播放器：仅 pause() 保留播放进度
  document.querySelectorAll("video, audio").forEach(m => {
    const view = m.closest(".view");
    const inInactiveView = !!(view && !view.classList.contains("active"));
    const occludedByModal = !!(top && !top.contains(m));
    if (!inInactiveView && !occludedByModal) return;
    const isThumb = !!(m.classList && (m.classList.contains("thumb-media") || m.classList.contains("ss-thumb")));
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
const _VIEW_LABELS = { library:"原文件", music:"音频分组", dance:"动作分组", tasks:"任务", test:"测试", settings:"设置" };
const _mainEl = document.querySelector("main");
if (_mainEl) {
  _mainEl.addEventListener("scroll", () => {
    if (st.activeView && st.activeView !== "funscript" && !st._restoringScroll) {
      st.scrollByView[st.activeView] = _mainEl.scrollTop;
    }
    if (st.activeView === "library") _vlistScheduleUpdate();
    if (!st._restoringScroll) _onThumbContainerScroll();
  }, { passive: true });
}
window.addEventListener("resize", () => {
  if (st.activeView === "library") _vlistScheduleUpdate(true);
  _scheduleThumbSync();
}, { passive: true });
function _saveCurrentScroll() {
  if (_mainEl && st.activeView && st.activeView !== "funscript" && !st._restoringScroll) {
    st.scrollByView[st.activeView] = _mainEl.scrollTop;
  }
}
function _restoreViewScroll(name) {
  if (!_mainEl || !name || name === "funscript" || st.activeView !== name) {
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
  if (_mainEl && name !== "funscript") {
    _mainEl.scrollTop = Number(st.scrollByView[name] || 0);
  }
  syncTest3dTimer();
  try {
    const force = !!(opts && opts.force);
    if (name==="music" && (force || st.dirty.music || !st.loaded.music)) await loadGroups("music");
    if (name==="dance" && (force || st.dirty.dance || !st.loaded.dance)) await loadGroups("dance");
    if (name==="library" && (force || st.dirty.library || !st.loaded.library)) await refreshLibrary();
    if (name==="settings") await refreshConfig();
    if (name==="tasks") await loadTasks();
    if (name==="test") {
      if (!st.videos.length || st.dirty.library) await refreshLibrary();
      testPopulate();
      if (!TEST.id && st.videos.length) testLoad();
      initOsr6Emu();
    }
    if (name==="funscript" && !(opts && opts.skipLoad)) {
      const f = document.getElementById("funscript-tool-frame");
      if (f && (!f.getAttribute("src") || f.getAttribute("src") === "about:blank")) {
        loadFunscriptTool(null);
      }
    }
  } finally {
    if (st.activeView === name) {
      if (name !== "funscript") _restoreViewScroll(name);
      else st._restoringScroll = false;
    }
    syncMediaPlayback();
  }
}
function loadFunscriptTool(videoId) {
  const f = document.getElementById("funscript-tool-frame");
  if (!f) return;
  const vid = (videoId != null) ? videoId : null;
  st.funscriptVideoId = vid;
  f.src = "/tool/funscript" + (vid != null ? ("?video_id=" + vid + "&t=" + Date.now()) : "?t=" + Date.now());
  const hint = document.getElementById("funscript-tool-hint");
  if (hint) hint.textContent = vid != null ? ("已加载视频 #" + vid + " 的脚本：" + ((st.videos.find(v=>v.id===vid)||{}).name || "")) : "未选中视频（可手动加载脚本，或从详情页点「脚本编辑器」自动加载）";
}
document.getElementById("funscript-tool-clear").addEventListener("click", () => loadFunscriptTool(null));
document.getElementById("funscript-tool-reload").addEventListener("click", () => loadFunscriptTool(st.funscriptVideoId));

// ---- 设置 ----
document.getElementById("btn-save-cache").addEventListener("click", async () => {
  if (!st.cacheDir) { $("#cache-hint").textContent = "请先选择缓存目录"; $("#cache-hint").style.color="var(--bad)"; return; }
  const r = await post("/api/config/set", {cache_dir: st.cacheDir, model: $("#pose-model").value});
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
  const sel = $("#pose-model");
  sel.innerHTML = "";
  (c.models||[]).forEach(m => {
    const o = document.createElement("option");
    o.value = m.value; o.textContent = m.label;
    if (m.value === c.model) o.selected = true;
    sel.appendChild(o);
  });
  if (!c.configured && c.suggested) $("#cache-hint").textContent = "建议：" + c.suggested;
  applyGate();
}
function applyGate() {
  document.querySelectorAll(".nav").forEach(b => { if (b.dataset.view!=="settings") b.disabled = !st.configured; });
  applyRunUI(false);
  if (!st.configured) switchView("settings");
}

// ---- 导入 + 识别 ----
function applyRunUI(running) {
  const run = running || !st.configured;
  $("#btn-import-folder").disabled = run;
  $("#btn-import-videos").disabled = run;
  $("#btn-cancel").disabled = !running;
}
let _es = null;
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
        else if (st.activeView === "music") loadGroups("music");
        else if (st.activeView === "dance") loadGroups("dance");
      }
    } catch (_) {}
  };
  _es.onerror = () => {};
}
document.getElementById("btn-import-folder").addEventListener("click", async () => {
  const r = await post("/api/pick_folder", {});
  if (!r.ok) { if (r.error !== "已取消") alert(r.error); return; }
  const a = await post("/api/import", { folder: r.path });
  if (a.ok) { beginPolling(); }
  else alert(a.error || "启动失败");
});
document.getElementById("btn-import-videos").addEventListener("click", async () => {
  const r = await post("/api/pick_files", {});
  if (!r.ok) { if (r.error !== "已取消") alert(r.error); return; }
  const a = await post("/api/import", { paths: r.paths });
  if (a.ok) { beginPolling(); }
  else alert(a.error || "启动失败");
});
document.getElementById("btn-cancel").addEventListener("click", async () => {
  await post("/api/cancel");
  $("#btn-cancel").disabled = true;
});
function applyStatus(s) {
  st.running = s.running;
  const pct = s.total ? Math.round(100 * s.progress / s.total) : 0;
  $("#fill").style.width = pct + "%";
  if (s.stage === "scanning") {
    $("#status").textContent = `扫描中 ${s.progress}${s.total ? "/" + s.total : ""} · ${s.name}`;
  } else if (s.stage === "extracting") {
    $("#status").textContent = `识别中 [${s.progress}/${s.total}] ${s.name}`;
  } else if (s.running) {
    $("#status").textContent = s.stage + (s.name ? " · " + s.name : "");
  } else {
    $("#status").textContent = s.stage || "就绪";
  }
  applyRunUI(s.running);
  // 左下角 spinner + hover 浮窗
  const spin = $("#task-spinner");
  if (s.running) {
    spin.classList.remove("hidden");
    $("#task-hover-title").textContent = (s.kind === "dance" ? "动作分组" : "音乐分组") + "处理中";
    $("#task-hover-stage").textContent = s.stage + (s.name ? " · " + s.name : "");
    $("#task-hover-fill").style.width = pct + "%";
    $("#task-hover-count").textContent = s.total ? `${s.progress} / ${s.total} · ${pct}%` : "处理中…";
  } else {
    spin.classList.add("hidden");
  }
  if (s.tasks) {
    st.tasks = s.tasks;
    if (document.getElementById("view-tasks").classList.contains("active")) {
      _saveCurrentScroll();
      st._restoringScroll = true;
      renderTasks(st.tasks);
      _restoreViewScroll("tasks");
    }
  }
}

async function poll() {
  const s = await api("/api/status");
  applyStatus(s);
  return s;
}

// ---- 任务列表 / 详情 ----
async function loadTasks() {
  if (st.activeView === "tasks") _saveCurrentScroll();
  const r = await api("/api/tasks");
  st.tasks = r.tasks || [];
  const keep = st.activeView === "tasks";
  if (keep) st._restoringScroll = true;
  renderTasks(st.tasks);
  if (keep) _restoreViewScroll("tasks");
}
function renderTasks(tasks) {
  const el = $("#tasks-list");
  if (!tasks || !tasks.length) { el.innerHTML = '<div class="empty">暂无任务</div>'; return; }
  el.innerHTML = tasks.map(t => {
    const stateLabel = {pending:"待处理", running:"处理中", done:"完成", failed:"失败", canceled:"已取消"}[t.state] || t.state;
    const stateClass = {done:"done", failed:"bad", running:"running", canceled:"dim", pending:"dim"}[t.state] || "dim";
    const kind = t.kind === "dance" ? "动作分组" : "音乐分组";
    const sm = (t.detail && t.detail.summary);
    const summary = sm ? `完成 ${sm.done||0} · 失败 ${sm.error||0} · 未处理 ${sm.pending||0}` : "";
    return `<div class="task-item" data-id="${t.id}">
      <div class="task-row">
        <span class="badge ${stateClass}">${stateLabel}</span>
        <b>${kind}</b>
        <span class="dim grow">#${t.id} · ${t.created_at||""}</span>
        ${summary ? `<span class="dim">${summary}</span>` : ""}
        <button class="ghost small task-toggle" data-id="${t.id}">详情</button>
      </div>
      <div class="task-detail hidden" id="task-detail-${t.id}"></div>
    </div>`;
  }).join("");
  el.querySelectorAll(".task-toggle").forEach(b => b.addEventListener("click", () => toggleTaskDetail(parseInt(b.dataset.id))));
}
async function toggleTaskDetail(id) {
  const box = $("#task-detail-" + id);
  if (!box.classList.contains("hidden")) { box.classList.add("hidden"); return; }
  box.classList.remove("hidden");
  box.innerHTML = '<div class="dim">加载中…</div>';
  const r = await api("/api/tasks/" + id);
  if (!r.task) { box.innerHTML = '<div class="dim">加载失败</div>'; return; }
  const t = r.task;
  const vids = (t.detail && t.detail.videos) || [];
  const vStatus = {ok:"完成", no_pose:"完成(无骨架)", extracting:"处理中", pending:"未处理", error:"失败"};
  const vCls = {ok:"done", no_pose:"done", extracting:"running", pending:"dim", error:"bad"};
  const vidHtml = vids.length
    ? vids.map(v => `<div class="task-vid"><span class="badge ${vCls[v.status]||"dim"}">${vStatus[v.status]||v.status}</span><span class="nm" title="${esc(v.name)}">${esc(v.name)}</span></div>`).join("")
    : '<div class="dim">（无逐视频详情）</div>';
  const logHtml = (r.log && r.log.length) ? `<div class="task-log">${r.log.map(esc).join("\n")}</div>` : "";
  box.innerHTML = vidHtml + logHtml;
}
document.getElementById("btn-tasks-refresh").addEventListener("click", loadTasks);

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
  poll();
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
    $("#pv-video").src = "/api/video/" + id;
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
  const base = PLAY_SRC[kind] || PLAY_SRC.orig;
  $("#play-name").textContent = (PLAY_LABEL[kind] || "") + " · " + (name || ("#" + id));
  _releaseVid($("#play-video"));
  $("#play-video").src = base + id;
  $("#play-modal").style.display = "flex";
  syncMediaPlayback();
}
function closePlay() {
  const v = $("#play-video");
  try { v.pause(); v.removeAttribute('src'); v.load(); } catch (e) {}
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


// ================= 测试栏目 =================
const TEST = { id:null, p2:null, p3:null, fps:15, frame:0, playing:false, t0:0, raf:null,
  yaw:0.6, pitch:0.12, dragging:false, lx:0, ly:0, auto3d:true, signals:null };

function testVal(arr, f) { return (arr && arr[f] != null) ? arr[f] : 50; }

function testPopulate() {
  const sel = document.getElementById("test-video");
  if (!sel) return;
  const cur = TEST.id;
  sel.innerHTML = "";
  st.videos.forEach(v => {
    const o = document.createElement("option");
    o.value = v.id; o.textContent = v.name;
    if (v.id === cur) o.selected = true;
    sel.appendChild(o);
  });
}

async function testLoad(id) {
  id = id || parseInt(document.getElementById("test-video").value);
  if (!id) return;
  TEST.id = id;
  const [d2, d3] = await Promise.all([api("/api/pose/" + id), api("/api/pose3d/" + id)]);
  TEST.p2 = d2.ok ? d2 : null;
  TEST.p3 = d3.ok ? d3 : null;
  TEST.flow = null;
  if (signalSource() === "flow") {
    const df = await api("/api/flow/" + id);
    TEST.flow = df.ok ? df : null;
  }
  TEST.fps = (TEST.p2 && TEST.p2.fps) || (TEST.p3 && TEST.p3.fps) || 15;
  TEST.frame = 0;
  TEST.playing = false;
  document.getElementById("test-play").textContent = "▶ 播放";
  const v = document.getElementById("t2d-video");
  if (v) { _releaseVid(v); v.src = "/api/clip/" + id; }
  TEST.signals = testComputeSignals();
  emuReset();
  testDrawFrame(0);
}

function _slider(id, dflt) {
  const el = document.getElementById(id);
  return el ? parseFloat(el.value) : dflt;
}

function testComputeSignals() {
  const p2 = TEST.p2 ? TEST.p2.landmarks : [];
  const p3 = TEST.p3 ? TEST.p3.world : [];
  const n = Math.max(p2.length, p3.length);

  const fillNaNs = arr => {
    const out = arr.slice();
    let i = 0;
    while (i < out.length) {
      if (!isNaN(out[i])) { i++; continue; }
      let j = i;
      while (j < out.length && isNaN(out[j])) j++;
      const prev = i > 0 ? out[i-1] : (j < out.length ? out[j] : 0);
      const next = j < out.length ? out[j] : prev;
      for (let k = i; k < j; k++) {
        const t = (k - i + 1) / (j - i + 1);
        out[k] = prev + (next - prev) * t;
      }
      i = j;
    }
    return out;
  };
  const smooth = (arr, k) => {
    k = k || 3;
    const out = arr.slice();
    for (let i = 0; i < arr.length; i++) {
      let sum = 0, c = 0;
      for (let j = -k; j <= k; j++) { const t = i + j; if (t >= 0 && t < arr.length) { sum += arr[t]; c++; } }
      out[i] = c ? sum / c : arr[i];
    }
    return out;
  };
  const norm01 = arr => {
    const sorted = [...arr].sort((a, b) => a - b);
    const lo = sorted[Math.floor(sorted.length * 0.02)];
    const hi = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.98))];
    const span = (hi - lo) || 1;
    return arr.map(v => Math.min(1, Math.max(0, (v - lo) / span)));
  };
  const clampJumps01 = (arr, maxD) => {
    const out = arr.slice();
    for (let i = 1; i < out.length; i++) {
      const d = out[i] - out[i-1];
      if (Math.abs(d) > maxD) out[i] = out[i-1] + Math.sign(d) * maxD;
    }
    return out;
  };

  // 髋部 2D（x=左右, y=上下）+ 身体尺寸（前后）
  const wx = [], wy = [], wz = [];
  let sumBx = 0, sumBy = 0, cntB = 0;
  for (let f = 0; f < n; f++) {
    const fr = p2[f] || [];
    const h23 = fr[23], h24 = fr[24];
    if (h23 && h24) { wx.push((h23[0]+h24[0])/2); wy.push((h23[1]+h24[1])/2); }
    else { wx.push(NaN); wy.push(NaN); }
    const s11 = fr[11], s12 = fr[12];
    wz.push((s11 && s12) ? Math.hypot(s12[0]-s11[0], s12[1]-s11[1]) : NaN);
    // 身体轴（肩中心→髋中心，向上）：用于估计相机滚转
    if (s11 && s12 && h23 && h24) {
      const sx = (s11[0]+s12[0])/2, sy = (s11[1]+s12[1])/2;
      const hx = (h23[0]+h24[0])/2, hy = (h23[1]+h24[1])/2;
      sumBx += sx - hx; sumBy += sy - hy; cntB++;
    }
  }

  // ===== 参考坐标系对齐（相机滚转补偿）=====
  let rot = 0;
  if (cntB > 0) {
    const bx = sumBx / cntB, by = sumBy / cntB;
    const len = Math.hypot(bx, by);
    if (len > 1e-6) {
      const dotUp = -by / len;                 // 身体轴与图像「上」的夹角余弦
      if (dotUp > 0.7071) rot = Math.atan2(-bx, -by);   // 接近竖直才修正；坐/躺退回 0
    }
  }
  const cosR = Math.cos(rot), sinR = Math.sin(rot);
  const rot2 = (x, y) => [x * cosR - y * sinR, x * sinR + y * cosR];
  const rot3 = v => { const a = rot2(v[0], v[1]); return [a[0], a[1], v[2]]; };
  const rx = [], ry = [];
  for (let f = 0; f < n; f++) {
    const a = rot2(wx[f], wy[f]);
    rx.push(a[0]); ry.push(a[1]);
  }

  // 3D 旋转：全部以髋（骨盆）为准，先做滚转对齐
  const rawR0 = [], rawR1 = [], rawR2 = [];
  for (let f = 0; f < n; f++) {
    const fw = p3[f] || [];
    let yaw = NaN, pitch = NaN, roll = NaN;
    if (fw.length >= 33 && fw[23] && fw[24]) {
      const h23 = rot3(fw[23]), h24 = rot3(fw[24]);
      const hx = h24[0] - h23[0], hy = h24[1] - h23[1], hz = h24[2] - h23[2];
      if (Math.hypot(hx, hy, hz) > 1e-4) {
        yaw = Math.atan2(hz, hx);    // 骨盆扭转：左右髋前后错开
        roll = Math.atan2(hy, hx);   // 骨盆侧倾：左右髋高低差
        if (yaw > Math.PI/2) yaw -= Math.PI;
        else if (yaw < -Math.PI/2) yaw += Math.PI;
        if (roll > Math.PI/2) roll -= Math.PI;
        else if (roll < -Math.PI/2) roll += Math.PI;
      }
      if (fw[11] && fw[12]) {
        const s11 = rot3(fw[11]), s12 = rot3(fw[12]);
        const sm = [(s11[0]+s12[0])/2, (s11[1]+s12[1])/2, (s11[2]+s12[2])/2];
        const hm = [(h23[0]+h24[0])/2, (h23[1]+h24[1])/2, (h23[2]+h24[2])/2];
        const ux = sm[0]-hm[0], uy = sm[1]-hm[1], uz = sm[2]-hm[2];
        if (Math.hypot(ux, uy, uz) > 1e-4) pitch = Math.atan2(uz, -uy);
      }
    }
    rawR0.push(yaw); rawR1.push(pitch); rawR2.push(roll);
  }

  const smooth01 = arr => {
    let a = smooth(fillNaNs(arr), 4);
    a = norm01(a);
    a = clampJumps01(a, 0.05);
    return smooth(a, 2);
  };

  const gain = _slider("sig-gain", 100) / 100;
  const inv = id => {
    const el = document.getElementById("inv-" + id);
    return el && el.checked ? 1 : 0;
  };
  const flip = (arr, key) => inv(key) ? arr.map(v => 1 - v) : arr;
  const enabled = id => {
    const el = document.getElementById("en-" + id);
    return !el || el.checked;
  };
  const hold = (arr, key) => enabled(key) ? arr : arr.map(() => 0.5);

  let L0, L1;
  if (signalSource() === "flow" && TEST.flow && TEST.flow.pos && TEST.flow.pos.length) {
    const fx = TEST.flow.pos.map(q => q[0]);
    const fy = TEST.flow.pos.map(q => q[1]);
    L0 = hold(flip(smooth01(fy), "l0"), "l0");   // 上下（光流累积，向下为正）
    L1 = hold(flip(smooth01(fx), "l1"), "l1");   // 左右
  } else {
    L0 = hold(flip(smooth01(ry), "l0"), "l0");   // 上下（骨架，向下为正）
    L1 = hold(flip(smooth01(rx), "l1"), "l1");   // 左右
  }
  const L2 = hold(flip(smooth01(wz), "l2"), "l2");   // 前后
  const R0 = hold(flip(smooth01(rawR0), "r0"), "r0");
  const R1 = hold(flip(smooth01(rawR1), "r1"), "r1");
  const R2 = hold(flip(smooth01(rawR2), "r2"), "r2");

  return {
    L0: L0.map(v => 0.5 + (v - 0.5) * gain),
    L1, L2, R0, R1, R2,
  };
}

function testFrameCount() { return Math.max(TEST.p2 ? TEST.p2.frames : 0, TEST.p3 ? TEST.p3.frames : 0); }

function testDrawFrame(idx) {
  testDraw2d(idx);
  testDraw3d(idx);
  testDrawCurves(idx);
  testDrawOsr6(idx);
  const n = testFrameCount();
  const sk = document.getElementById("test-seek");
  if (sk) sk.value = n > 1 ? (idx / (n - 1)) * 100 : 0;
  const tm = document.getElementById("test-time");
  if (tm) tm.textContent = (idx / (TEST.fps || 15)).toFixed(1) + "s";
}

function testDraw2d(idx) {
  const v = document.getElementById("t2d-video");
  const cv = document.getElementById("t2d-canvas");
  const d = TEST.p2;
  if (!v || !cv || !d) return;
  const W = v.clientWidth || 0, H = v.clientHeight || 0;
  if (!W || !H) return;
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  const vw = v.videoWidth || 0, vh = v.videoHeight || 0;
  let rx = 0, ry = 0, rw = W, rh = H;
  if (vw && vh) { const sc = Math.min(W/vw, H/vh); rw = vw*sc; rh = vh*sc; rx = (W-rw)/2; ry = (H-rh)/2; }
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
  for (const p of fr) { if (!p) continue; ctx.beginPath(); ctx.arc(rx + p[0]*rw, ry + p[1]*rh, 2.2, 0, Math.PI*2); ctx.fill(); }
}

function testDraw3d(idx) {
  const cv = document.getElementById("t3d-canvas");
  const d = TEST.p3;
  if (!cv || !d) return;
  const W = cv.clientWidth || 480, H = cv.clientHeight || 420;
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#0a0d12"; ctx.fillRect(0, 0, W, H);
  const scale = Math.min(W, H) * 0.9;
  const fr = d.world[idx] || [];
  const cy = Math.cos(TEST.yaw), sy = Math.sin(TEST.yaw);
  const cp = Math.cos(TEST.pitch), sp = Math.sin(TEST.pitch);
  const proj = p => {
    const x = p[0], y = -p[1], z = -p[2];
    const x1 = x*cy - z*sy, z1 = x*sy + z*cy;
    const y1 = y*cp - z1*sp, z2 = y*sp + z1*cp;
    const persp = 1.8 / (1.8 + z2);
    return [W/2 + x1*scale*persp, H/2 - y1*scale*persp];
  };
  const pts = fr.map(proj);
  ctx.strokeStyle = "#5b8cff"; ctx.lineWidth = 2;
  for (const ab of POSE_CONN) {
    const a = pts[ab[0]], b = pts[ab[1]];
    if (!a || !b) continue;
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
  }
  ctx.fillStyle = "#ffd166";
  for (const p of pts) { ctx.beginPath(); ctx.arc(p[0], p[1], 2.4, 0, Math.PI*2); ctx.fill(); }
}

function testDrawCurves(idx) {
  const cv = document.getElementById("test-curve");
  const s = TEST.signals;
  if (!cv || !s) return;
  const W = cv.clientWidth || 600, H = 150;
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  const axes = [["L0","#5b8cff"],["L1","#4bd08a"],["L2","#ffb454"],["R0","#ff6b6b"],["R1","#b48cff"],["R2","#e88cff"]];
  const n = s.L0.length;
  ctx.lineWidth = 1.4;
  for (const kv of axes) {
    const arr = s[kv[0]];
    if (!arr || !arr.length) continue;
    ctx.strokeStyle = kv[1];
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = (i / Math.max(1, n-1)) * W;
      const y = H - arr[i] * (H - 6) - 3;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  if (n > 1) {
    const px = (idx / (n - 1)) * W;
    ctx.strokeStyle = "rgba(255,255,255,.8)"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, H); ctx.stroke();
  }
  ctx.font = "11px monospace";
  axes.forEach((kv, i) => { ctx.fillStyle = kv[1]; ctx.fillText(kv[0], 8 + i*40, 14); });
}

function roundRect(ctx, x, y, w, h, r) {
  r = Math.min(r, w/2, h/2);
  ctx.beginPath();
  ctx.moveTo(x+r, y);
  ctx.arcTo(x+w, y, x+w, y+h, r);
  ctx.arcTo(x+w, y+h, x, y+h, r);
  ctx.arcTo(x, y+h, x, y, r);
  ctx.arcTo(x, y, x+w, y, r);
  ctx.closePath();
}

let _osr6emu = null;
let _osr6emuTried = false;

async function initOsr6Emu() {
  if (_osr6emu || _osr6emuTried) return;
  _osr6emuTried = true;
  const el = document.getElementById("osr6-emu");
  if (!el) return;
  try {
    const mod = await import("/vendor/osr-emu/osr-emu.dist.module.min.js");
    _osr6emu = new mod.OSREmulator(el, { model: "SR6" });
    const hint = document.getElementById("osr6-emu-hint");
    if (hint) hint.textContent = "模型已加载 · 拖动旋转";
    emuWrite(TEST.frame);
  } catch (e) {
    console.warn("osr-emu 加载失败", e);
    const hint = document.getElementById("osr6-emu-hint");
    if (hint) hint.textContent = "3D 模拟器加载失败：" + (e && e.message ? e.message : e);
  }
}

const manualVals = { L0: 50, L1: 50, L2: 50, R0: 50, R1: 50, R2: 50 };
function manualMode() {
  const el = document.getElementById("manual-mode");
  return !!el && el.checked;
}
function signalSource() {
  const el = document.getElementById("src-flow");
  return (el && el.checked) ? "flow" : "skel";
}

function emuWrite(idx) {
  const hint = document.getElementById("osr6-emu-hint");
  if (!_osr6emu) {
    if (hint) hint.textContent = "模拟器未加载（导入失败？）";
    return;
  }
  if (!manualMode() && !TEST.signals) {
    if (hint) hint.textContent = "信号未就绪";
    return;
  }
  const s = TEST.signals;
  const AXES = ["L0", "L1", "L2", "R0", "R1", "R2"];
  let v;
  if (manualMode()) {
    v = {
      L0: manualVals.L0 * 99.99,
      L1: manualVals.L1 * 99.99,
      L2: manualVals.L2 * 99.99,
      R0: manualVals.R0 * 99.99,
      R1: manualVals.R1 * 99.99,
      R2: manualVals.R2 * 99.99,
    };
  } else {
    v = {
      L0: testVal(s.L0, idx) * 9999,
      L1: testVal(s.L1, idx) * 9999,
      L2: testVal(s.L2, idx) * 9999,
      R0: testVal(s.R0, idx) * 9999,
      R1: testVal(s.R1, idx) * 9999,
      R2: testVal(s.R2, idx) * 9999,
    };
  }
  const cmd = AXES.map(a => {
    const n = Math.max(0, Math.min(9999, Math.round(v[a])));
    return a + String(n).padStart(4, "0") + "I50";
  }).join(" ") + "\n";
  try {
    _osr6emu.write(cmd);
    if (hint) hint.textContent = "L0=" + Math.round(v.L0/99.99) + " L1=" + Math.round(v.L1/99.99) + " L2=" + Math.round(v.L2/99.99) + " R0=" + Math.round(v.R0/99.99) + " R1=" + Math.round(v.R1/99.99) + " R2=" + Math.round(v.R2/99.99);
  } catch (e) {
    if (hint) hint.textContent = "写入错误：" + (e && e.message ? e.message : e);
  }
}

function testDrawOsr6(idx) { emuWrite(idx); }

function testPlayLoop() {
  if (!TEST.playing) return;
  const v = document.getElementById("t2d-video");
  const t = (v && v.duration) ? v.currentTime : (performance.now() - TEST.t0) / 1000;
  let idx = Math.floor(t * (TEST.fps || 15));
  const n = testFrameCount();
  if (idx >= n) { idx = Math.max(0, n - 1); TEST.playing = false; document.getElementById("test-play").textContent = "▶ 播放"; }
  TEST.frame = idx;
  testDrawFrame(idx);
  TEST.raf = requestAnimationFrame(testPlayLoop);
}

function emuReset() {
  if (!_osr6emu) return;
  try {
    _osr6emu.write("L005000I50 L105000I50 L205000I50 R005000I50 R105000I50 R205000I50\n");
  } catch (e) {}
}

function testTogglePlay() {
  const v = document.getElementById("t2d-video");
  if (!v || !TEST.id) return;
  if (TEST.playing) {
    TEST.playing = false; try { v.pause(); } catch(e){}
    document.getElementById("test-play").textContent = "▶ 播放";
    if (TEST.raf) { cancelAnimationFrame(TEST.raf); TEST.raf = null; }
  } else {
    emuReset();                       // 播放前先回正
    TEST.playing = true;
    document.getElementById("test-play").textContent = "⏸ 暂停";
    try { v.play(); } catch(e){}
    TEST.raf = requestAnimationFrame(testPlayLoop);
  }
}

document.getElementById("test-load").addEventListener("click", () => testLoad());
document.getElementById("test-play").addEventListener("click", testTogglePlay);
document.getElementById("test-seek").addEventListener("input", e => {
  const v = document.getElementById("t2d-video");
  const n = testFrameCount();
  const idx = Math.round((parseFloat(e.target.value) / 100) * (n - 1));
  TEST.frame = idx;
  if (v && v.duration) { try { v.currentTime = (idx / (TEST.fps || 15)); } catch(e){} }
  testDrawFrame(idx);
});
document.getElementById("test-3d-auto").addEventListener("change", e => { TEST.auto3d = e.target.checked; syncTest3dTimer(); });
["l0","l1","l2","r0","r1","r2"].forEach(a => {
  const el = document.getElementById("m-" + a);
  if (el) el.addEventListener("input", () => {
    manualVals[a.toUpperCase()] = parseFloat(el.value);
    const lbl = document.getElementById("m-" + a + "-v");
    if (lbl) lbl.textContent = el.value;
    if (manualMode()) testDrawOsr6(TEST.frame);
  });
});
["src-skel", "src-flow"].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("change", async () => {
    if (signalSource() === "flow" && TEST.id && !TEST.flow) {
      const d = await api("/api/flow/" + TEST.id);
      TEST.flow = d.ok ? d : null;
    }
    TEST.signals = testComputeSignals();
    testDrawCurves(TEST.frame);
    testDrawOsr6(TEST.frame);
  });
});
document.getElementById("manual-mode").addEventListener("change", e => {
  document.getElementById("manual-sliders").style.display = e.target.checked ? "" : "none";
  testDrawOsr6(TEST.frame);
});
["l0","l1","l2","r0","r1","r2"].forEach(a => {
  const el = document.getElementById("en-" + a);
  if (el) el.addEventListener("change", () => {
    TEST.signals = testComputeSignals();
    testDrawCurves(TEST.frame);
    testDrawOsr6(TEST.frame);
  });
});
["l0","l1","l2","r0","r1","r2"].forEach(a => {
  const el = document.getElementById("inv-" + a);
  if (el) el.addEventListener("change", () => {
    TEST.signals = testComputeSignals();
    testDrawCurves(TEST.frame);
    testDrawOsr6(TEST.frame);
  });
});
["sig-gain"].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("input", () => {
    TEST.signals = testComputeSignals();
    testDrawCurves(TEST.frame);
    testDrawOsr6(TEST.frame);
  });
});

// 3D 拖动
const _t3d = document.getElementById("t3d-canvas");
_t3d.addEventListener("mousedown", e => { TEST.dragging = true; TEST.lx = e.clientX; TEST.ly = e.clientY; });
window.addEventListener("mousemove", e => {
  if (!TEST.dragging) return;
  TEST.yaw += (e.clientX - TEST.lx) * 0.01;
  TEST.pitch = Math.max(-1.2, Math.min(1.2, TEST.pitch + (e.clientY - TEST.ly) * 0.01));
  TEST.lx = e.clientX; TEST.ly = e.clientY;
  testDraw3d(TEST.frame);
});
window.addEventListener("mouseup", () => { TEST.dragging = false; });

// （OSR6 视角由内置模拟器的轨道控制处理）

// 3D 自动旋转（仅在测试页激活且勾选自动旋转时运行，避免后台常驻定时器）
let _test3dTimer = null;
function syncTest3dTimer() {
  const shouldRun = st.activeView === "test" && TEST.auto3d;
  if (shouldRun && !_test3dTimer) {
    _test3dTimer = setInterval(() => {
      if (st.activeView !== "test" || !TEST.auto3d) { syncTest3dTimer(); return; }
      if (!TEST.dragging && TEST.p3) {
        TEST.yaw += 0.008;
        testDraw3d(TEST.frame);
      }
    }, 40);
  } else if (!shouldRun && _test3dTimer) {
    clearInterval(_test3dTimer);
    _test3dTimer = null;
  }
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
  $("#detail-video").src = "/api/video/" + id;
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
  loadScriptStatus(id);
  populateMoveGroup(d.music_group);
}
function closeDetail() {
  const v = $("#detail-video");
  try { v.pause(); v.removeAttribute('src'); v.load(); } catch (e) {}
  $("#detail-modal").style.display = "none";
  syncMediaPlayback();
}
document.getElementById("detail-close").addEventListener("click", closeDetail);
let moveGroups = [];      // [[key, name], ...]
let moveSelected = null;  // 目标组 key；null = 新建分组
function populateMoveGroup(currentKey) {
  moveGroups = groupOptions().m;
  moveSelected = currentKey != null ? currentKey : null;
  const inp = $("#detail-move-search");
  if (!inp) return;
  const cur = moveGroups.find(([k]) => k === moveSelected);
  inp.value = cur ? cur[1] : "";
  renderMoveList("");
}
function renderMoveList(q) {
  const list = $("#detail-move-list");
  if (!list) return;
  list.innerHTML = "";
  const ql = (q || "").trim().toLowerCase();
  const items = moveGroups.filter(([k, name]) =>
    !ql || String(name).toLowerCase().includes(ql) || String(k).includes(ql)
  );
  const newItem = document.createElement("div");
  newItem.className = "mv-item" + (moveSelected == null ? " on" : "");
  newItem.textContent = "＋ 新建分组";
  newItem.addEventListener("click", () => {
    moveSelected = null;
    $("#detail-move-search").value = "";
    renderMoveList("");
    list.classList.remove("open");
  });
  list.appendChild(newItem);
  items.forEach(([k, name]) => {
    const it = document.createElement("div");
    it.className = "mv-item" + (moveSelected === k ? " on" : "");
    it.textContent = name;
    it.addEventListener("click", () => {
      moveSelected = k;
      $("#detail-move-search").value = name;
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
  if (e.target.checked) list.forEach(v=>st.sel.add(v.id)); else list.forEach(v=>st.sel.delete(v.id));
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
  $("#ss-music").innerHTML = `<option value="">全部音乐组</option>` + mus.map(g => `<option value="${g}">音乐组 ${g}</option>`).join("");
  $("#ss-dance").innerHTML = `<option value="">全部动作组</option>` + dan.map(g => `<option value="${g}">动作组 ${g}</option>`).join("");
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
  v1.src = "/api/video/" + targetId;
  v2.src = "/api/video/" + srcId;
  const d = await api("/api/funscript/" + srcId);
  cmpAxes = (d.axes || []).filter(a => a.actions && a.actions.length);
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
  if (!cmpEmu) return;
  const AXES = ["L0", "L1", "L2", "R0", "R1", "R2"];
  const cmd = AXES.map(a => {
    const n = Math.max(0, Math.min(9999, Math.round((vals[a] || 50) * 99.99)));
    return a + String(n).padStart(4, "0") + "I50";
  }).join(" ") + "\n";
  try { cmpEmu.write(cmd); } catch (e) {}
}

function drawCmpAxes(vals) {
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
        <div><span class="badge ${km[0]}">${km[1]}</span> ${r.is_current ? '<span class="badge done">当前生效</span>' : ""} <b>${esc(r.note || r.id)}</b> <span class="muted">${esc(r.created_at || "")}</span></div>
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
function groupOptions() {
  const m = new Map(); const d = new Map();
  st.videos.forEach(v => {
    if (v.music_group) m.set(v.music_group, v.music_name || ("M"+v.music_group));
    if (v.dance_group) d.set(v.dance_group, v.dance_name || ("D"+v.dance_group));
  });
  return { m: [...m.entries()].sort((a,b)=>a[0]-b[0]), d: [...d.entries()].sort((a,b)=>a[0]-b[0]) };
}
function updateMselLabel(btnId, selected) {
  const b = document.getElementById(btnId);
  b.textContent = selected.size ? b.dataset.label + " (" + selected.size + ") ▾" : b.dataset.label + " ▾";
}
function renderMsel(panelId, btnId, options, selected) {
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
    lab.appendChild(document.createTextNode(name));
    panel.appendChild(lab);
  });
}
function renderGroupFilters() {
  const { m, d } = groupOptions();
  renderMsel("msel-music", "msel-music-btn", m, st.fMusic);
  renderMsel("msel-dance", "msel-dance-btn", d, st.fDance);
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
  const list = cachedList || filteredVideos();
  $("#check-all").checked = list.length>0 && list.every(v=>st.sel.has(v.id));
  $("#sel-info").textContent = st.sel.size ? `已选 ${st.sel.size} 个` : "未选择";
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
    <td><img class="thumb-sm" src="/api/thumb/${v.id}" loading="lazy" decoding="async"></td>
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
    ? `<video class="thumb-media" loop muted playsinline preload="none" poster="/api/thumb/${v.id}" data-src="/api/preview_video/${v.id}"></video>`
    : `<img class="thumb-media" src="/api/thumb/${v.id}" loading="lazy" decoding="async">`;
  d.innerHTML = `<input type="checkbox" class="ck" ${checked}>
    <div class="thumb-wrap">
      ${media}
      <div class="hover-btns"><button data-kind="orig">原片</button><button data-kind="skel">骨架</button><button data-kind="clip">片段</button></div>
    </div>
    <div class="meta"><div class="name">${esc(v.name)}</div>
    <div class="badges">${stateBadge("音乐", v.music_state)}${stateBadge("动作", v.dance_state)}${funscriptBadge(v)}</div>${(v.music_name||v.dance_name)?`<div class="grp-badges">${v.music_name?`<span class="badge grp" data-tip="音乐:${esc(v.music_name)}">音乐:${esc(v.music_name)}</span>`:""}${v.dance_name?`<span class="badge grp" data-tip="动作:${esc(v.dance_name)}">动作:${esc(v.dance_name)}</span>`:""}</div>`:""}</div>`;
  observeThumb(d.querySelector("video.thumb-media"));
  return d;
}

// ---- 分组（容器级事件委托，避免为上千个成员/按钮逐一绑定监听）----
["music", "dance"].forEach(type => {
  const box = document.getElementById(type + "-groups");
  if (!box) return;
  box.addEventListener("change", async e => {
    const inp = e.target.closest("input[data-gkey]");
    if (!inp) return;
    await post("/api/groups/rename", { type, key: parseInt(inp.dataset.gkey, 10), name: inp.value });
    markDataDirty("library");
  });
  box.addEventListener("click", e => {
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
      showDetail(parseInt(item.dataset.vid, 10));
    }
  });
});

async function loadGroups(type) {
  if (st.activeView === type) _saveCurrentScroll();
  const d = await api("/api/groups?type="+type);
  const keep = st.activeView === type;
  if (keep) st._restoringScroll = true;
  const el = document.getElementById(type+"-groups");
  _cleanupThumbsIn(el);
  el.innerHTML="";
  if (!d.configured) { el.innerHTML='<div class="empty">请先设置缓存目录。</div>'; if (keep) _restoreViewScroll(type); return; }
  st.dirty[type] = false; st.loaded[type] = true;
  if (!d.groups.length) { el.innerHTML='<div class="empty">还没有分组结果，去「原文件」导入并识别。</div>'; if (keep) _restoreViewScroll(type); return; }
  const frag = document.createDocumentFragment();
  d.groups.forEach(g => {
    const div=document.createElement("div"); div.className="group";
    const head=document.createElement("div"); head.className="group-head";
    const inp=document.createElement("input"); inp.type="text"; inp.value=g.name; inp.dataset.gkey=String(g.key);
    head.appendChild(inp);
    const cnt=document.createElement("span"); cnt.className="muted"; cnt.textContent=g.members.length+" 个"; head.appendChild(cnt);
    div.appendChild(head);
    const body = document.createElement("div"); body.className = "group-body";
    const rep = g.members[0];
    if (rep) {
      const pv = document.createElement("div"); pv.className = "group-preview";
      pv.dataset.vid = String(rep.id);
      pv.dataset.vname = rep.name || "";
      pv.title = "点击查看详情：" + rep.name;
      pv.innerHTML = `<img src="/api/thumb/${rep.id}" loading="lazy" decoding="async">
        <div class="hover-btns"><button data-kind="orig">原片</button><button data-kind="skel">骨架</button><button data-kind="clip">片段</button></div>`;
      body.appendChild(pv);
    }
    const mem=document.createElement("div"); mem.className="members";
    g.members.forEach(m=>{
      const mm=document.createElement("div"); mm.className="member";
      mm.dataset.vid = String(m.id);
      mm.dataset.vname = m.name || "";
      const mmedia = st.anim
        ? `<video class="thumb-media" loop muted playsinline preload="none" poster="/api/thumb/${m.id}" data-src="/api/preview_video/${m.id}"></video>`
        : `<img class="thumb-media" src="/api/thumb/${m.id}" loading="lazy" decoding="async">`;
      mm.innerHTML=`<div class="thumb-wrap">${mmedia}<div class="hover-btns"><button data-kind="orig">原片</button><button data-kind="skel">骨架</button><button data-kind="clip">片段</button></div></div><div class="mname ${m.status==="no_pose"?"np":""}">${esc(m.name)}</div><div style="margin-top:3px">${funscriptBadge(m)}</div>`;
      observeThumb(mm.querySelector("video.thumb-media"));
      mem.appendChild(mm);
    });
    body.appendChild(mem);
    div.appendChild(body); frag.appendChild(div);
  });
  el.appendChild(frag);
  if (keep) _restoreViewScroll(type);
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
function attachAutoHideVideo(v) {
  if (!v || v.dataset.autoHud === "1") return;
  v.dataset.autoHud = "1";
  let wrap = v.parentElement;
  if (!wrap || !wrap.classList.contains("skel-stage")) {
    wrap = document.createElement("div");
    wrap.className = "vid-hud-wrap" + (v.classList.contains("detail-thumb") ? " detail-thumb-wrap" : "");
    v.parentNode.insertBefore(wrap, v);
    wrap.appendChild(v);
  }
  const pill = document.createElement("div");
  pill.className = "vid-time-pill";
  wrap.appendChild(pill);
  let hovered = false;
  const syncHud = () => {
    const hasSrc = !!(v.currentSrc || v.getAttribute("src"));
    const isFs = document.fullscreenElement === v;
    if (isFs || hovered) {
      v.controls = true;
      pill.classList.remove("show");
    } else {
      v.controls = false;
      if (hasSrc && (isFinite(v.duration) || v.readyState >= 1)) {
        pill.textContent = `${_fmtVidTime(v.currentTime)} / ${_fmtVidTime(v.duration)}`;
        pill.classList.add("show");
      } else {
        pill.classList.remove("show");
      }
    }
  };
  wrap.addEventListener("mouseenter", () => { hovered = true; syncHud(); });
  wrap.addEventListener("mouseleave", () => { hovered = false; syncHud(); });
  document.addEventListener("fullscreenchange", syncHud);
  ["loadedmetadata", "timeupdate", "seeked", "emptied", "play", "pause"].forEach(ev => v.addEventListener(ev, syncHud));
  syncHud();
}
["play-video", "detail-video", "cmp-v1", "cmp-v2", "pv-video", "pv-clip", "skel-video"].forEach(id => {
  attachAutoHideVideo(document.getElementById(id));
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
  if ((e.code !== "Space" && e.key !== " ") || e.ctrlKey || e.altKey || e.metaKey) return;
  let handled = false;
  if (top) {
    if (top.id === "play-modal") handled = _toggleVidEl($("#play-video"));
    else if (top.id === "compare-modal") handled = _toggleVidEl($("#cmp-v1")) || _toggleVidEl($("#cmp-v2"));
    else if (top.id === "preview-modal") handled = _toggleVidEl($("#skel-video")) || _toggleVidEl($("#pv-video"));
    else if (top.id === "detail-modal") handled = _toggleVidEl($("#detail-video"));
  } else if (document.getElementById("view-funscript")?.classList.contains("active")) {
    const f = document.getElementById("funscript-tool-frame");
    if (f && f.contentWindow) {
      try { f.contentWindow.postMessage({ type: "editor-toggle-play" }, "*"); handled = true; } catch (err) {}
    }
  } else if (document.getElementById("view-test")?.classList.contains("active")) {
    if (typeof testTogglePlay === "function") { testTogglePlay(); handled = true; }
  }
  if (handled) e.preventDefault();
});
document.addEventListener("keyup", e => {
  const dir = _scrubDirOf(e);
  if (dir && document.getElementById("view-funscript")?.classList.contains("active")) {
    const f = document.getElementById("funscript-tool-frame");
    if (f && f.contentWindow) {
      try { f.contentWindow.postMessage({ type: "editor-scrub-stop", dir }, "*"); } catch (err) {}
    }
  }
});

// ---- 启动 ----
(async function init(){ await refreshConfig(); if (st.configured) { switchView("library"); } })();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
