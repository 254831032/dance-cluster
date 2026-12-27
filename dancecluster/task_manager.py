"""统一任务管理器：FIFO 队列、独立取消令牌、分阶段进度/耗时/ETA、实时日志与崩溃恢复。"""

from __future__ import annotations

import json
import queue
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from . import db


class TaskCancelled(Exception):
    """任务被用户主动取消。"""


KIND_LABELS: dict[str, str] = {
    "music": "音乐分组",
    "dance": "动作分组",
    "scriptgen": "生成多轴脚本",
    "pelvis": "骨盆随动提取",
    "music_id": "联网识曲",
    "shrink": "视频压缩",
    "trim": "视频裁剪",
    "constellation": "星座指纹与多曲检测",
}

STAGE_LABELS: dict[str, str] = {
    "pending": "排队中",
    "preparing": "准备中",
    "scanning": "扫描中",
    "extracting": "提取特征",
    "grouping": "音频分组",
    "finalizing": "收尾保存",
    "cancelling": "正在取消",
}

PHASE_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "music": [
        ("scanning", "扫描文件"),
        ("extracting", "提取特征"),
        ("grouping", "音频分组"),
        ("finalizing", "保存结果"),
    ],
    "dance": [
        ("extracting", "提取骨架"),
        ("grouping", "动作分组"),
        ("finalizing", "保存结果"),
    ],
    "scriptgen": [
        ("scanning", "解码与切镜"),
        ("extracting", "追踪与姿态"),
        ("grouping", "光流与节拍"),
        ("finalizing", "烘焙与保存"),
    ],
    "pelvis": [
        ("scanning", "转码与切镜"),
        ("extracting", "GVHMR + SMPL 3D"),
        ("grouping", "双向 LK 光流"),
        ("finalizing", "融合与落盘"),
    ],
    "music_id": [
        ("extracting", "联网识曲"),
        ("finalizing", "汇总结果"),
    ],
    "shrink": [
        ("scanning", "探测视频信息"),
        ("extracting", "GPU/CPU 压缩编码"),
        ("finalizing", "校验与汇总"),
    ],
    "trim": [
        ("scanning", "探测关键帧与时长"),
        ("extracting", "裁剪与输出校验"),
        ("finalizing", "同步脚本与汇总"),
    ],
    "constellation": [
        ("extracting", "提取星座指纹"),
        ("grouping", "构建索引与多曲检测"),
        ("finalizing", "写入标注结果"),
    ],
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _now_hms() -> str:
    return datetime.now().strftime("%H:%M:%S")


def build_task_title(kind: str, payload: dict) -> str:
    """根据任务类型与参数生成可读标题。"""
    payload = payload or {}
    if kind == "music":
        scan = payload.get("scan")
        if isinstance(scan, dict):
            folder = str(scan.get("folder") or "").strip()
            if folder:
                return f"导入文件夹：{folder}"
            paths = scan.get("paths") or []
            if len(paths) == 1:
                return f"导入视频：{Path(paths[0]).name}"
            if paths:
                return f"导入 {len(paths)} 个视频"
        ids = payload.get("ids") or []
        if ids:
            return f"音乐识别与分组（{len(ids)} 个视频）"
        return "处理待识别视频并分组"
    if kind == "dance":
        ids = payload.get("ids") or []
        if ids:
            return f"动作分组（{len(ids)} 个视频）"
        return "动作分组"
    if kind == "scriptgen":
        vid = payload.get("video_id")
        vname = str(payload.get("video_name") or "").strip()
        if vid is not None:
            return f"生成多轴脚本：{vname or ('视频 #' + str(vid))}"
        ids = payload.get("ids") or []
        if len(ids) == 1:
            return f"生成多轴脚本（视频 #{ids[0]}）"
        if ids:
            return f"批量生成多轴脚本（{len(ids)} 个视频）"
        return "生成多轴脚本"
    if kind == "music_id":
        gkeys = payload.get("group_keys") or []
        if gkeys:
            return f"批量联网识曲（{len(gkeys)} 个音频分组）"
        return "批量联网识曲"
    if kind == "shrink":
        items = payload.get("items") or []
        preset = str(payload.get("preset") or "medium")
        if len(items) == 1:
            nm = Path(str(items[0].get("path") or "")).name
            return f"视频压缩：{nm} ({preset})"
        if items:
            return f"批量视频压缩（{len(items)} 个 · {preset}）"
        return "视频压缩"
    if kind == "constellation":
        ids = payload.get("ids") or []
        if ids:
            return f"星座指纹与多曲检测（{len(ids)} 个视频）"
        return "全库星座指纹构建与多曲合集检测"
    return KIND_LABELS.get(kind, kind)


def _infer_phase(kind: str, raw_stage: str) -> str:
    s = (raw_stage or "").strip().lower()
    if not s:
        return "extracting"
    if "scan" in s or "扫描" in raw_stage:
        return "scanning"
    if "group" in s or "分组" in raw_stage or "比对" in raw_stage or "聚类" in raw_stage:
        if "骨架" in raw_stage:
            return "extracting"
        return "grouping"
    if "final" in s or "保存" in raw_stage or "收尾" in raw_stage or "完成" in raw_stage:
        return "finalizing"
    return "extracting"


def _compute_duration_sec(started_at: str | None, finished_at: str | None) -> float | None:
    if not started_at or not finished_at:
        return None
    try:
        t0 = datetime.fromisoformat(started_at)
        t1 = datetime.fromisoformat(finished_at)
        return max(0.0, round((t1 - t0).total_seconds(), 1))
    except Exception:
        return None


def task_summary(t: dict, include_detail: bool = False) -> dict:
    """将数据库任务行格式化为前端统一结构。"""
    if include_detail:
        detail = json.loads(t.get("detail") or "{}")
    elif "summary_json" in t:
        sm = t.get("summary_json")
        detail = {"summary": json.loads(sm)} if sm else {}
    else:
        raw = json.loads(t.get("detail") or "{}")
        detail = {"summary": raw["summary"]} if isinstance(raw, dict) and "summary" in raw else {}
    state = t.get("state") or "pending"
    has_payload = bool(t.get("has_payload")) if "has_payload" in t else (
        bool(t.get("payload")) and str(t.get("payload")).strip() not in ("", "{}")
    )
    can_retry = state in ("failed", "canceled") and (has_payload or t.get("kind") == "music")
    return {
        "id": int(t["id"]),
        "kind": t["kind"],
        "title": t.get("title") or KIND_LABELS.get(t["kind"], t["kind"]),
        "state": state,
        "progress": int(t.get("progress") or 0),
        "total": int(t.get("total") or 0),
        "stage": t.get("stage") or "",
        "name": t.get("name") or "",
        "detail": detail,
        "error": t.get("error") or "",
        "created_at": t.get("created_at"),
        "started_at": t.get("started_at"),
        "finished_at": t.get("finished_at"),
        "duration_sec": _compute_duration_sec(t.get("started_at"), t.get("finished_at")),
        "can_retry": can_retry,
    }


class TaskContext:
    """单次任务执行上下文：分阶段进度、ETA、实时日志与独立取消检查。"""

    def __init__(self, manager: "TaskManager", task_id: int, kind: str, title: str, cancel_event: threading.Event):
        self._mgr = manager
        self.task_id = int(task_id)
        self.kind = kind
        self.title = title
        self.cancel_event = cancel_event

        self.started_mono = time.monotonic()
        self.stage_started_mono = self.started_mono
        self.last_heartbeat_mono = self.started_mono
        self._last_db_flush = 0.0

        self.phase = "preparing"
        self.phase_label = "准备中"
        self.stage = "准备中"
        self.name = ""
        self.progress_val = 0
        self.total_val = 0
        self.cancelling = False
        self.logs: list[str] = []

        tpl = PHASE_TEMPLATES.get(kind, [("extracting", "处理中"), ("finalizing", "保存结果")])
        self._phases: list[dict] = [
            {"key": k, "label": lbl, "state": "pending"} for k, lbl in tpl
        ]
        self._lock = threading.Lock()

    def check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise TaskCancelled()

    def set_phase(self, phase_key: str, detail_text: str = "", total: int = 0) -> None:
        """显式切换阶段（扫描 -> 提取 -> 分组 -> 收尾）。"""
        self.check_cancel()
        now = time.monotonic()
        with self._lock:
            changed = (phase_key != self.phase)
            self.phase = phase_key
            if changed:
                self.stage_started_mono = now
            self.last_heartbeat_mono = now
            self.progress_val = 0
            self.total_val = int(total)
            if detail_text:
                self.name = detail_text
            # 更新各阶段状态
            found = False
            lbl = STAGE_LABELS.get(phase_key, phase_key)
            for p in self._phases:
                if p["key"] == phase_key:
                    p["state"] = "running"
                    lbl = p["label"]
                    found = True
                elif not found:
                    p["state"] = "done"
                else:
                    p["state"] = "pending"
            self.phase_label = lbl
            self.stage = phase_key
        self._flush_progress(force=True)

    def mark_all_phases_done(self) -> None:
        with self._lock:
            for p in self._phases:
                p["state"] = "done"
            self.last_heartbeat_mono = time.monotonic()

    def progress(self, i: int, total: int, name: str, stage: str) -> None:
        """兼容旧签名 progress(i, total, name, stage) 的统一进度上报入口。"""
        self.check_cancel()
        now = time.monotonic()
        phase_key = _infer_phase(self.kind, stage)
        with self._lock:
            phase_changed = (phase_key != self.phase)
            stage_changed = (stage != self.stage)
            if phase_changed:
                self.phase = phase_key
                self.stage_started_mono = now
                found = False
                for p in self._phases:
                    if p["key"] == phase_key:
                        p["state"] = "running"
                        self.phase_label = p["label"]
                        found = True
                    elif not found:
                        p["state"] = "done"
                    else:
                        p["state"] = "pending"
            self.progress_val = int(i)
            self.total_val = int(total)
            self.name = str(name or "")
            self.stage = str(stage or phase_key)
            self.last_heartbeat_mono = now
        force = phase_changed or stage_changed or i <= 0 or (total > 0 and i >= total)
        self._flush_progress(force=force)

    def _flush_progress(self, force: bool = False) -> None:
        now = time.monotonic()
        # 无论是否写库，先唤醒 SSE 推送最新内存快照（但节流 SQLite 写入 >= 0.25s）
        if force or (now - self._last_db_flush >= 0.25):
            self._last_db_flush = now
            with self._lock:
                p, t, nm, st = self.progress_val, self.total_val, self.name, self.stage
            store = self._mgr._open_store()
            try:
                store.update_task(self.task_id, progress=p, total=t, name=nm, stage=st)
            finally:
                store.close()
        else:
            db._bump_tasks_version()

    def log(self, msg: str) -> None:
        """追加带时间戳日志并立即落库，确保前端实时可见。"""
        line = str(msg or "").rstrip()
        if not line:
            return
        if not (len(line) >= 10 and line[0] == "[" and line[9] == "]"):
            line = f"[{_now_hms()}] {line}"
        with self._lock:
            self.logs.append(line)
            self.last_heartbeat_mono = time.monotonic()
            snapshot_logs = list(self.logs)
        store = self._mgr._open_store()
        try:
            store.update_task(self.task_id, log=json.dumps(snapshot_logs, ensure_ascii=False))
        finally:
            store.close()

    def set_detail(self, detail: dict) -> None:
        store = self._mgr._open_store()
        try:
            store.update_task(self.task_id, detail=json.dumps(detail, ensure_ascii=False))
        finally:
            store.close()

    def mark_cancelling(self) -> None:
        with self._lock:
            self.cancelling = True
            self.stage = "正在取消…"
            self.last_heartbeat_mono = time.monotonic()
        self.log("收到取消请求，正在安全停止当前阶段…")
        store = self._mgr._open_store()
        try:
            store.update_task(self.task_id, stage="正在取消…")
        finally:
            store.close()

    def live_info(self) -> dict:
        now = time.monotonic()
        with self._lock:
            elapsed = max(0.0, now - self.started_mono)
            stage_elapsed = max(0.0, now - self.stage_started_mono)
            updated_ago = max(0.0, now - self.last_heartbeat_mono)
            p, t = self.progress_val, self.total_val
            eta = None
            if t > 0 and 0 < p < t and stage_elapsed >= 0.8:
                rate = p / stage_elapsed
                if rate > 0:
                    eta = max(0.0, round((t - p) / rate, 1))
            phase_idx = 1
            for idx, ph in enumerate(self._phases):
                if ph["key"] == self.phase:
                    phase_idx = idx + 1
                    break
            return {
                "id": self.task_id,
                "kind": self.kind,
                "title": self.title,
                "stage": self.stage,
                "name": self.name,
                "progress": p,
                "total": t,
                "phase": self.phase,
                "phase_label": self.phase_label,
                "phase_index": phase_idx,
                "phase_total": len(self._phases),
                "phases": [dict(ph) for ph in self._phases],
                "elapsed_sec": round(elapsed, 1),
                "stage_elapsed_sec": round(stage_elapsed, 1),
                "eta_sec": eta,
                "updated_ago_sec": round(updated_ago, 1),
                "cancelling": self.cancelling,
                "log": list(self.logs),
            }


class TaskManager:
    """进程内统一任务调度器：顺序 FIFO 执行 + 独立取消 + 崩溃恢复 + 事件唤醒。"""

    def __init__(
        self,
        store_factory: Callable[[], db.Store],
        runners: dict[str, Callable[[TaskContext, dict], None]],
    ):
        self._store_factory = store_factory
        self._runners = dict(runners)
        self._lock = threading.RLock()
        self._queue: queue.Queue = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._active: TaskContext | None = None
        self._pending_ids: list[int] = []
        self._cancel_tokens: dict[int, threading.Event] = {}
        self._recovered_paths: set[str] = set()

    def _open_store(self) -> db.Store:
        return self._store_factory()

    def ensure_recovered(self, store: db.Store | None = None) -> None:
        """对当前数据库执行一次启动恢复，清理上次意外关闭遗留的僵尸 running/pending 任务。"""
        owns = store is None
        if store is None:
            try:
                store = self._open_store()
            except RuntimeError:
                return
        try:
            key = str(store.path.resolve())
            with self._lock:
                if key in self._recovered_paths:
                    return
                self._recovered_paths.add(key)
            recovered = store.recover_stale_tasks()
            if recovered:
                try:
                    store.reset_stale_extracting()
                except Exception:
                    pass
        finally:
            if owns:
                store.close()

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(
                    target=self._worker_loop, name="DanceCluster-TaskWorker", daemon=True
                )
                self._worker_thread.start()

    def submit(self, kind: str, payload: dict | None = None, title: str = "") -> tuple[int, str | None]:
        """提交任务进入 FIFO 队列（不再因已有任务运行而报错拒绝）。"""
        if kind not in self._runners:
            return 0, f"未知任务类型：{kind}"
        payload = dict(payload or {})
        task_title = (title or "").strip() or build_task_title(kind, payload)
        try:
            store = self._open_store()
        except RuntimeError as exc:
            return 0, str(exc)
        try:
            self.ensure_recovered(store)
            tid = store.create_task(
                kind,
                title=task_title,
                payload=json.dumps(payload, ensure_ascii=False),
            )
        finally:
            store.close()

        ev = threading.Event()
        with self._lock:
            self._cancel_tokens[tid] = ev
            self._pending_ids.append(tid)
        self._queue.put((tid, kind, payload, task_title))
        self._ensure_worker()
        return tid, None

    def cancel(self, task_id: int | None = None) -> tuple[bool, str]:
        """取消指定任务（或当前运行中/队首任务）。"""
        with self._lock:
            if task_id is None:
                if self._active is not None:
                    task_id = self._active.task_id
                elif self._pending_ids:
                    task_id = self._pending_ids[0]
                else:
                    return False, "当前没有运行中或排队中的任务"
            task_id = int(task_id)

            # 1) 取消正在运行的任务
            if self._active is not None and self._active.task_id == task_id:
                self._active.cancel_event.set()
                active_ctx = self._active
            else:
                active_ctx = None

            # 2) 取消排队中的任务
            if active_ctx is None and task_id in self._pending_ids:
                ev = self._cancel_tokens.get(task_id)
                if ev is not None:
                    ev.set()
                self._pending_ids.remove(task_id)
                pending_canceled = True
            else:
                pending_canceled = False

        if active_ctx is not None:
            active_ctx.mark_cancelling()
            return True, "已请求取消当前任务"

        if pending_canceled:
            store = self._open_store()
            try:
                store.update_task(
                    task_id,
                    state="canceled",
                    stage="已取消",
                    finished_at=_now_iso(),
                    log=json.dumps([f"[{_now_hms()}] 任务在排队阶段被用户取消"], ensure_ascii=False),
                )
            finally:
                store.close()
            return True, "已从队列中移除该任务"

        # 兜底：若数据库中存在残留状态，直接标取消
        try:
            store = self._open_store()
            try:
                row = store.get_task(task_id)
                if row and row.get("state") in ("running", "pending"):
                    store.update_task(task_id, state="canceled", stage="已取消", finished_at=_now_iso())
                    return True, "已取消任务"
            finally:
                store.close()
        except Exception:
            pass
        return False, "该任务已结束或不存在"

    def retry(self, task_id: int) -> tuple[int, str | None]:
        """基于历史任务保存的参数重新提交一个新任务。"""
        try:
            store = self._open_store()
        except RuntimeError as exc:
            return 0, str(exc)
        try:
            row = store.get_task(int(task_id))
        finally:
            store.close()
        if not row:
            return 0, "任务不存在"
        if row.get("state") not in ("failed", "canceled"):
            return 0, "仅支持重试失败或已取消的任务"
        try:
            payload = json.loads(row.get("payload") or "{}")
            if not isinstance(payload, dict):
                payload = {}
        except Exception:
            payload = {}
        return self.submit(row["kind"], payload, title=row.get("title") or "")

    def clear_history(self) -> int:
        store = self._open_store()
        try:
            return store.delete_finished_tasks()
        finally:
            store.close()

    def is_running(self) -> bool:
        with self._lock:
            if self._active is not None or self._pending_ids:
                return True
        try:
            store = self._open_store()
            try:
                self.ensure_recovered(store)
                return store.running_task_light() is not None
            finally:
                store.close()
        except Exception:
            return False

    def queued_count(self) -> int:
        with self._lock:
            return len(self._pending_ids)

    def wait_change(self, last_ver: int, timeout: float = 1.0) -> int:
        return db.wait_tasks_change(last_ver, timeout=timeout)

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            tid, kind, payload, title = item
            try:
                with self._lock:
                    if tid in self._pending_ids:
                        self._pending_ids.remove(tid)
                    ev = self._cancel_tokens.get(tid) or threading.Event()
                    if ev.is_set():
                        self._cancel_tokens.pop(tid, None)
                        continue
                    ctx = TaskContext(self, tid, kind, title, ev)
                    self._active = ctx
                self._execute(ctx, payload)
            finally:
                with self._lock:
                    if self._active is not None and self._active.task_id == tid:
                        self._active = None
                    self._cancel_tokens.pop(tid, None)
                db._bump_tasks_version()
                self._queue.task_done()

    def _execute(self, ctx: TaskContext, payload: dict) -> None:
        store = self._open_store()
        try:
            store.update_task(ctx.task_id, state="running", started_at=_now_iso(), stage="准备中")
        finally:
            store.close()
        ctx.log(f"开始任务：{ctx.title}")

        def _finish(state: str, stage: str, error: str = "") -> None:
            with ctx._lock:
                logs_json = json.dumps(ctx.logs, ensure_ascii=False)
                p, t, nm = ctx.progress_val, ctx.total_val, ctx.name
            s = self._open_store()
            try:
                s.update_task(
                    ctx.task_id,
                    state=state,
                    stage=stage,
                    progress=p,
                    total=t,
                    name=nm,
                    error=error,
                    finished_at=_now_iso(),
                    log=logs_json,
                )
            finally:
                s.close()

        runner = self._runners[ctx.kind]
        try:
            runner(ctx, payload)
            ctx.mark_all_phases_done()
            _finish("done", "完成")
        except TaskCancelled:
            ctx.log("任务已安全取消。")
            _finish("canceled", "已取消")
        except Exception:
            tb = traceback.format_exc()
            ctx.log(f"任务异常中断：\n{tb.strip()}")
            _finish("failed", "出错", error=tb)

    def snapshot(self, store: db.Store | None = None) -> dict:
        """构建实时状态快照（向后兼容旧字段 + 扩展 active / queued_count）。"""
        owns = store is None
        if store is None:
            try:
                store = self._open_store()
            except RuntimeError:
                return {
                    "running": False, "kind": "", "progress": 0, "total": 0,
                    "stage": "", "name": "", "log": [], "error": "",
                    "tasks": [], "active": None, "queued_count": 0,
                }
        try:
            self.ensure_recovered(store)
            cur_db = store.running_task_light()
            raw_tasks = store.list_tasks_light(limit=50)
        finally:
            if owns:
                store.close()

        with self._lock:
            active_ctx = self._active
            pending_order = list(self._pending_ids)
        live = active_ctx.live_info() if active_ctx is not None else None

        tasks_out = [task_summary(t, include_detail=False) for t in raw_tasks]
        # 叠加实时内存进度与排队序号
        queue_pos_map = {tid: idx + 1 for idx, tid in enumerate(pending_order)}
        for item in tasks_out:
            if live and item["id"] == live["id"]:
                item["progress"] = live["progress"]
                item["total"] = live["total"]
                item["stage"] = live["stage"]
                item["name"] = live["name"]
                item["elapsed_sec"] = live["elapsed_sec"]
                item["phase_label"] = live["phase_label"]
            elif item["id"] in queue_pos_map:
                item["queue_pos"] = queue_pos_map[item["id"]]

        if live is not None:
            live["queued_count"] = len(pending_order)
            return {
                "running": True,
                "kind": live["kind"],
                "title": live["title"],
                "progress": live["progress"],
                "total": live["total"],
                "stage": live["stage"],
                "name": live["name"],
                "log": live["log"],
                "error": "",
                "active": live,
                "queued_count": len(pending_order),
                "tasks": tasks_out,
            }

        src = cur_db or (raw_tasks[0] if raw_tasks else None)
        return {
            "running": bool(cur_db),
            "kind": (src or {}).get("kind", ""),
            "title": (src or {}).get("title", ""),
            "progress": int((src or {}).get("progress") or 0),
            "total": int((src or {}).get("total") or 0),
            "stage": (src or {}).get("stage", ""),
            "name": (src or {}).get("name", ""),
            "log": json.loads((cur_db or {}).get("log") or "[]") if cur_db else [],
            "error": (src or {}).get("error", ""),
            "active": None,
            "queued_count": len(pending_order),
            "tasks": tasks_out,
        }
