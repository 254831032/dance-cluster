"""SQLite 存储：视频元数据、特征、分组结果，全在一个文件里。

为什么用 SQLite：
- 单文件、零配置、随程序走，不需要用户装数据库；
- 特征数据（chroma / 骨架序列）直接存 BLOB，配合元数据可查询；
- 以后要做「手动合并/拆分分组、改主舞者、重新导出」都能直接在库里改。

表结构：
  videos  每个视频一行：元数据 + 状态 + 分组结果 + 两个特征 BLOB
  runs    每次运行记录（参数、输出目录），用于追溯
"""

from __future__ import annotations

import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    path          TEXT UNIQUE NOT NULL,
    name          TEXT NOT NULL,
    duration      REAL    DEFAULT 0,
    width         INTEGER DEFAULT 0,
    height        INTEGER DEFAULT 0,
    fps           REAL    DEFAULT 0,
    has_audio     INTEGER DEFAULT 0,
    status        TEXT    DEFAULT 'pending',
    error         TEXT    DEFAULT '',
    cache_dir     TEXT    DEFAULT '',
    present_ratio REAL    DEFAULT 0,
    tempo         REAL    DEFAULT 0,
    music_group   INTEGER,
    dance_group   INTEGER,
    confidence    REAL,
    audio_npz     BLOB,
    motion_npz    BLOB,
    feature_version INTEGER DEFAULT 0,
    funscript_count INTEGER DEFAULT 0,
    funscript_axes  TEXT,
    dance_grouped   INTEGER DEFAULT 0,
    music_state     INTEGER DEFAULT 0,
    dance_state     INTEGER DEFAULT 0,
    created_at    TEXT,
    updated_at    TEXT
);

-- 特征 BLOB 单独存表：videos 行保持很小，避免大 BLOB 把行撑大导致后续列落到 overflow 页、
-- 每次列表查询都变慢（实测 list 从 ~320ms 降到几毫秒）。
CREATE TABLE IF NOT EXISTS video_features (
    video_id      INTEGER PRIMARY KEY,
    audio_npz     BLOB,
    motion_npz    BLOB,
    landmark_blob BLOB
);

CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT,
    finished_at TEXT,
    data_dir    TEXT,
    out_dir     TEXT,
    params_json TEXT
);

CREATE TABLE IF NOT EXISTS library_folders (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    path     TEXT UNIQUE NOT NULL,
    added_at TEXT
);

CREATE TABLE IF NOT EXISTS groups (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    group_type TEXT    NOT NULL,
    group_key  INTEGER NOT NULL,
    name       TEXT,
    renamed    INTEGER DEFAULT 0,
    music_info TEXT,
    UNIQUE(group_type, group_key)
);

CREATE TABLE IF NOT EXISTS categories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT UNIQUE NOT NULL,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS video_categories (
    video_id    INTEGER NOT NULL,
    category_id INTEGER NOT NULL,
    PRIMARY KEY (video_id, category_id)
);

CREATE INDEX IF NOT EXISTS idx_videos_status ON videos(status);
CREATE INDEX IF NOT EXISTS idx_videos_groups ON videos(music_group, dance_group);
CREATE INDEX IF NOT EXISTS idx_videos_name ON videos(name);
CREATE INDEX IF NOT EXISTS idx_videos_dance ON videos(dance_group);
CREATE INDEX IF NOT EXISTS idx_vc_category ON video_categories(category_id);

CREATE TABLE IF NOT EXISTS pair_cache (
    a_id  INTEGER NOT NULL,
    b_id  INTEGER NOT NULL,
    kind  TEXT    NOT NULL,
    value REAL    NOT NULL,
    PRIMARY KEY (a_id, b_id, kind)
);

CREATE TABLE IF NOT EXISTS video_scripts (
    video_id        INTEGER NOT NULL,
    source_video_id INTEGER NOT NULL,
    active          INTEGER DEFAULT 0,
    created_at      TEXT,
    PRIMARY KEY (video_id, source_video_id)
);

CREATE TABLE IF NOT EXISTS tasks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT    NOT NULL,
    state       TEXT    NOT NULL DEFAULT 'pending',
    progress    INTEGER NOT NULL DEFAULT 0,
    total       INTEGER NOT NULL DEFAULT 0,
    stage       TEXT    NOT NULL DEFAULT '',
    name        TEXT    NOT NULL DEFAULT '',
    title       TEXT    NOT NULL DEFAULT '',
    payload     TEXT    NOT NULL DEFAULT '{}',
    log         TEXT    NOT NULL DEFAULT '[]',
    detail      TEXT    NOT NULL DEFAULT '{}',
    error       TEXT    NOT NULL DEFAULT '',
    created_at  TEXT,
    started_at  TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_tasks_state ON tasks(state);

-- 虚拟目录树（支持多级嵌套；同一视频可归入多个虚拟目录，不影响真实磁盘路径）
CREATE TABLE IF NOT EXISTS virtual_folders (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT    NOT NULL,
    parent_id  INTEGER DEFAULT NULL,
    sort_order INTEGER DEFAULT 0,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS virtual_folder_videos (
    folder_id INTEGER NOT NULL,
    video_id  INTEGER NOT NULL,
    added_at  TEXT,
    PRIMARY KEY (folder_id, video_id)
);
CREATE INDEX IF NOT EXISTS idx_vf_parent ON virtual_folders(parent_id);
CREATE INDEX IF NOT EXISTS idx_vfv_video ON virtual_folder_videos(video_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def dumps_npz(data: dict) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    return buf.getvalue()


def loads_npz(blob: bytes | None) -> dict:
    if not blob:
        return {}
    with np.load(io.BytesIO(blob)) as f:
        return {k: f[k] for k in f.files}


import threading

_schema_ready_paths: set[str] = set()
_tasks_version = 0
_tasks_cond = threading.Condition()


def tasks_version() -> int:
    return _tasks_version


def _bump_tasks_version() -> None:
    global _tasks_version
    with _tasks_cond:
        _tasks_version += 1
        _tasks_cond.notify_all()


def wait_tasks_change(last_ver: int, timeout: float = 1.0) -> int:
    """事件驱动等待任务版本变化（SSE 零轮询唤醒，超时返回当前版本）。"""
    with _tasks_cond:
        if _tasks_version == last_ver:
            _tasks_cond.wait(timeout=timeout)
        return _tasks_version


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        # 先设忙等待（连接级，每次都设）
        self.conn.execute("PRAGMA busy_timeout=8000")
        # 建表 + 迁移只在进程内首次打开该库时做一次，避免每次连接都重复写盘
        key = str(self.path.resolve())
        if key in _schema_ready_paths:
            return
        _schema_ready_paths.add(key)
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:
            pass  # 锁竞争时退回默认日志模式，不影响使用
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        # 迁移：老库补 feature_version / file_size / file_hash 等列
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(videos)")}
        # 并发打开时可能有竞态：另一连接已加列 -> 忽略 duplicate column
        for col, ddl in (
            ("feature_version", "INTEGER DEFAULT 0"),
            ("funscript_count", "INTEGER DEFAULT 0"),
            ("funscript_axes", "TEXT"),
            ("dance_grouped", "INTEGER DEFAULT 0"),
            ("music_state", "INTEGER DEFAULT 0"),
            ("dance_state", "INTEGER DEFAULT 0"),
            ("created_at", "TEXT"),
            ("file_size", "INTEGER"),
            ("file_hash", "TEXT"),
            ("is_multi_bgm", "INTEGER DEFAULT 0"),
            ("bgm_segments", "TEXT"),
        ):
            if col not in cols:
                try:
                    self.conn.execute(f"ALTER TABLE videos ADD COLUMN {col} {ddl}")
                except sqlite3.OperationalError:
                    pass
        try:
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_videos_file_hash ON videos(file_hash)")
        except sqlite3.OperationalError:
            pass
        # 迁移：video_features 补 landmark_blob 列（星座峰值倒排索引）
        try:
            vf_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(video_features)")}
            if "landmark_blob" not in vf_cols:
                self.conn.execute("ALTER TABLE video_features ADD COLUMN landmark_blob BLOB")
        except sqlite3.OperationalError:
            pass
        # 迁移：groups 表补 renamed / music_info 列（手动改名的组与绑定音乐信息不随重新分组被覆盖）
        try:
            gcols = {r[1] for r in self.conn.execute("PRAGMA table_info(groups)")}
            if "renamed" not in gcols:
                self.conn.execute("ALTER TABLE groups ADD COLUMN renamed INTEGER DEFAULT 0")
            if "music_info" not in gcols:
                self.conn.execute("ALTER TABLE groups ADD COLUMN music_info TEXT")
        except sqlite3.OperationalError:
            pass
        # 迁移：tasks 表补 title / payload 列（支持任务标题与失败/取消重试）
        try:
            tcols = {r[1] for r in self.conn.execute("PRAGMA table_info(tasks)")}
            for col, ddl in (
                ("title", "TEXT NOT NULL DEFAULT ''"),
                ("payload", "TEXT NOT NULL DEFAULT '{}'"),
            ):
                if col not in tcols:
                    try:
                        self.conn.execute(f"ALTER TABLE tasks ADD COLUMN {col} {ddl}")
                    except sqlite3.OperationalError:
                        pass
        except sqlite3.OperationalError:
            pass
        # 老库回填：已有音频+音乐组 → 音乐完成；已有动作组 → 动作完成 + dance_grouped=1
        try:
            self.conn.execute(
                "UPDATE videos SET music_state=2 WHERE music_state=0 "
                "AND audio_npz IS NOT NULL AND music_group IS NOT NULL"
            )
            self.conn.execute(
                "UPDATE videos SET dance_grouped=1 WHERE dance_grouped=0 AND dance_group IS NOT NULL"
            )
            self.conn.execute(
                "UPDATE videos SET dance_state=2 WHERE dance_state=0 AND dance_grouped=1"
            )
        except sqlite3.OperationalError:
            pass
        self.conn.commit()
        # 迁移：把大特征 BLOB 搬到 video_features 表，videos 里只留 1 字节标记
        # （避免大 BLOB 把 videos 行撑大、后续列落到 overflow 页，导致列表/详情查询越用越慢）
        try:
            self.conn.execute(
                "INSERT OR IGNORE INTO video_features(video_id, audio_npz, motion_npz) "
                "SELECT id, audio_npz, motion_npz FROM videos "
                "WHERE (audio_npz IS NOT NULL AND LENGTH(audio_npz) > 1) "
                "   OR (motion_npz IS NOT NULL AND LENGTH(motion_npz) > 1)"
            )
            changed = self.conn.execute(
                "UPDATE videos SET "
                "audio_npz = CASE WHEN audio_npz IS NOT NULL AND LENGTH(audio_npz) > 1 THEN X'01' ELSE audio_npz END, "
                "motion_npz = CASE WHEN motion_npz IS NOT NULL AND LENGTH(motion_npz) > 1 THEN X'01' ELSE motion_npz END "
                "WHERE (audio_npz IS NOT NULL AND LENGTH(audio_npz) > 1) "
                "   OR (motion_npz IS NOT NULL AND LENGTH(motion_npz) > 1)"
            ).rowcount
            self.conn.commit()
            if changed:
                self.conn.execute("VACUUM")  # 回收已搬走的 BLOB 空间并整理碎片
        except sqlite3.OperationalError:
            pass

    # ---------- 任务 ----------
    def create_task(self, kind: str, title: str = "", payload: str = "{}") -> int:
        cur = self.conn.execute(
            "INSERT INTO tasks (kind, title, payload, stage, created_at) VALUES (?, ?, ?, ?, ?)",
            (kind, str(title or ""), str(payload or "{}"), "排队中", _now()),
        )
        self.conn.commit()
        _bump_tasks_version()
        return int(cur.lastrowid)

    def update_task(self, task_id: int, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values())
        self.conn.execute(f"UPDATE tasks SET {cols} WHERE id = ?", (*vals, int(task_id)))
        self.conn.commit()
        _bump_tasks_version()

    def recover_stale_tasks(self, reason: str = "程序重启导致上次任务中断") -> int:
        """启动恢复：将上次进程异常退出残留的 running/pending 任务标记为失败，避免锁死新任务。"""
        cur = self.conn.execute(
            "UPDATE tasks SET state = 'failed', stage = '已中断', error = CASE WHEN error = '' THEN ? ELSE error END, "
            "finished_at = COALESCE(finished_at, ?) WHERE state IN ('running', 'pending')",
            (reason, _now()),
        )
        self.conn.commit()
        if cur.rowcount:
            _bump_tasks_version()
        return int(cur.rowcount or 0)

    def delete_finished_tasks(self) -> int:
        """清空已结束（done/failed/canceled）的历史任务记录，保留运行中与排队中的任务。"""
        cur = self.conn.execute(
            "DELETE FROM tasks WHERE state IN ('done', 'failed', 'canceled')"
        )
        self.conn.commit()
        if cur.rowcount:
            _bump_tasks_version()
        return int(cur.rowcount or 0)

    def get_task(self, task_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM tasks WHERE id = ?", (int(task_id),)).fetchone()
        return dict(row) if row else None

    def list_tasks(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM tasks ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [dict(r) for r in rows]

    def list_tasks_light(self, limit: int = 50) -> list[dict]:
        """轻量任务列表：不加载大体积 log 与 detail.videos，仅在 SQLite 层提取 detail.summary。"""
        try:
            rows = self.conn.execute(
                "SELECT id, kind, state, progress, total, stage, name, title, error, "
                "created_at, started_at, finished_at, "
                "(payload IS NOT NULL AND payload != '' AND payload != '{}') AS has_payload, "
                "json_extract(detail, '$.summary') AS summary_json "
                "FROM tasks ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.OperationalError:
            return self.list_tasks(limit=limit)

    def task_by_state(self, state: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM tasks WHERE state = ? ORDER BY id", (state,)
        ).fetchall()
        return [dict(r) for r in rows]

    def running_task_light(self) -> dict | None:
        """只取当前运行中任务的进度与日志（不读 64KB+ detail.videos）。"""
        row = self.conn.execute(
            "SELECT id, kind, state, progress, total, stage, name, title, log, error, "
            "created_at, started_at, finished_at "
            "FROM tasks WHERE state = 'running' ORDER BY id LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    # ---------- 视频 ----------
    def upsert_video(self, **fields) -> int:
        fields.setdefault("updated_at", _now())
        cur = self.conn.execute(
            "SELECT id FROM videos WHERE path = ?", (fields["path"],)
        )
        row = cur.fetchone()
        if row:
            cols = ", ".join(f"{k} = ?" for k in fields)
            self.conn.execute(
                f"UPDATE videos SET {cols} WHERE id = ?", (*fields.values(), row["id"])
            )
            vid = int(row["id"])
        else:
            fields.setdefault("created_at", fields["updated_at"])
            cols = ", ".join(fields)
            marks = ", ".join("?" for _ in fields)
            cur = self.conn.execute(
                f"INSERT INTO videos ({cols}) VALUES ({marks})", tuple(fields.values())
            )
            vid = int(cur.lastrowid)
        self.conn.commit()
        return vid

    def set_status(self, video_id: int, status: str, error: str = "",
                   feature_version: int | None = None) -> None:
        if feature_version is None:
            self.conn.execute(
                "UPDATE videos SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                (status, error, _now(), video_id),
            )
        else:
            self.conn.execute(
                "UPDATE videos SET status = ?, error = ?, feature_version = ?, updated_at = ? WHERE id = ?",
                (status, error, feature_version, _now(), video_id),
            )
        self.conn.commit()

    def set_audio(self, video_id: int, audio: dict, tempo: float) -> None:
        # 特征 BLOB 写进独立表；videos 只留 1 字节标记（表示「有此特征」）
        self.conn.execute(
            "INSERT INTO video_features(video_id, audio_npz) VALUES(?, ?) "
            "ON CONFLICT(video_id) DO UPDATE SET audio_npz = excluded.audio_npz",
            (int(video_id), dumps_npz(audio)),
        )
        self.conn.execute(
            "UPDATE videos SET audio_npz = X'01', tempo = ?, updated_at = ? WHERE id = ?",
            (float(tempo), _now(), int(video_id)),
        )
        self.conn.commit()

    def set_motion(self, video_id: int, motion: dict, present_ratio: float) -> None:
        self.conn.execute(
            "INSERT INTO video_features(video_id, motion_npz) VALUES(?, ?) "
            "ON CONFLICT(video_id) DO UPDATE SET motion_npz = excluded.motion_npz",
            (int(video_id), dumps_npz(motion)),
        )
        self.conn.execute(
            "UPDATE videos SET motion_npz = X'01', present_ratio = ?, updated_at = ? WHERE id = ?",
            (float(present_ratio), _now(), int(video_id)),
        )
        self.conn.commit()

    def set_active_script(self, video_id: int, source_video_id: int) -> None:
        """记录 video 当前激活的源脚本，并清掉其它 active 标记。"""
        self.conn.execute(
            "UPDATE video_scripts SET active = 0 WHERE video_id = ?", (video_id,)
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO video_scripts (video_id, source_video_id, active, created_at) "
            "VALUES (?, ?, 1, ?)",
            (video_id, source_video_id, _now()),
        )
        self.conn.commit()

    def linked_sources(self, video_id: int) -> list[dict]:
        """返回某视频关联的源列表 [{source_video_id, active, is_own}]。"""
        rows = self.conn.execute(
            "SELECT source_video_id, active FROM video_scripts WHERE video_id = ? "
            "ORDER BY active DESC, source_video_id",
            (video_id,),
        ).fetchall()
        return [
            {
                "source_video_id": int(r["source_video_id"]),
                "active": bool(r["active"]),
                "is_own": int(r["source_video_id"]) == int(video_id),
            }
            for r in rows
        ]

    def source_videos(self) -> list[int]:
        """所有「源视频」的 id（有源脚本备份，且已登记关联关系的）。"""
        rows = self.conn.execute(
            "SELECT DISTINCT source_video_id FROM video_scripts"
        ).fetchall()
        return sorted({int(r["source_video_id"]) for r in rows})

    def clear_scripts(self, video_id: int) -> None:
        self.conn.execute("DELETE FROM video_scripts WHERE video_id = ?", (video_id,))
        self.conn.commit()

    def set_funscript(self, video_id: int, count: int, axes: list) -> None:
        axes_json = json.dumps(list(axes), ensure_ascii=False) if axes else None
        self.conn.execute(
            "UPDATE videos SET funscript_count=?, funscript_axes=?, updated_at=? WHERE id=?",
            (int(count), axes_json, _now(), video_id),
        )
        self.conn.commit()

    def set_music_state(self, video_id: int, state: int) -> None:
        self.conn.execute("UPDATE videos SET music_state = ? WHERE id = ?", (int(state), int(video_id)))
        self.conn.commit()

    def set_music_states(self, states: list[tuple[int, int]]) -> None:
        """批量更新 music_state（单次事务提交，避免 N 次逐条落盘）。"""
        if not states:
            return
        self.conn.executemany(
            "UPDATE videos SET music_state = ? WHERE id = ?",
            [(int(st), int(vid)) for vid, st in states],
        )
        self.conn.commit()

    def set_dance_state(self, video_id: int, state: int) -> None:
        self.conn.execute("UPDATE videos SET dance_state = ? WHERE id = ?", (int(state), int(video_id)))
        self.conn.commit()

    def set_music_groups(self, assignments: list[tuple[int, int]]) -> None:
        """assignments: [(video_id, music_group)]，只改音乐组。"""
        self.conn.executemany(
            "UPDATE videos SET music_group = ?, updated_at = ? WHERE id = ?",
            [(int(m), _now(), int(vid)) for vid, m in assignments],
        )
        self.conn.commit()

    def set_dance_groups(self, assignments: list[tuple[int, int, float, int]]) -> None:
        """assignments: [(video_id, dance_group, confidence, grouped)]。"""
        self.conn.executemany(
            "UPDATE videos SET dance_group = ?, confidence = ?, dance_grouped = ?, updated_at = ? WHERE id = ?",
            [(d, c, int(g), _now(), int(vid)) for vid, d, c, g in assignments],
        )
        self.conn.commit()

    def get_by_id(self, video_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
        return dict(row) if row else None

    def get_by_path(self, path: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM videos WHERE path = ?", (path,)).fetchone()
        return dict(row) if row else None

    def all_videos(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM videos ORDER BY name").fetchall()
        return [dict(r) for r in rows]

    # 列表/统计只需要这些列；audio_npz / motion_npz 是特征 BLOB（全表约 95MB），列表查询必须排除
    _META_COLS = (
        "id", "path", "name", "duration", "width", "height", "fps", "has_audio",
        "status", "error", "cache_dir", "present_ratio", "tempo",
        "music_group", "dance_group", "confidence", "feature_version",
        "funscript_count", "funscript_axes", "dance_grouped", "music_state",
        "dance_state", "file_size", "is_multi_bgm", "bgm_segments",
        "created_at", "updated_at",
    )

    def list_videos_meta(self) -> list[dict]:
        """只取元数据列（排除 audio_npz/motion_npz 特征 BLOB）。

        用于列表/统计/待处理筛选等只读场景，避免每次把 ~95MB 特征读进内存
        （/api/library 从 ~400ms 降到几十毫秒）。
        """
        cols = ", ".join(self._META_COLS)
        rows = self.conn.execute(f"SELECT {cols} FROM videos ORDER BY name").fetchall()
        return [dict(r) for r in rows]

    def get_meta_by_id(self, video_id: int) -> dict | None:
        """按 id 取元数据（不含 BLOB），用于详情/流式等只需元信息的地方。"""
        cols = ", ".join(self._META_COLS)
        row = self.conn.execute(f"SELECT {cols} FROM videos WHERE id = ?", (video_id,)).fetchone()
        return dict(row) if row else None

    def get_meta_by_ids(self, video_ids: list[int]) -> dict[int, dict]:
        """批量按 id 取元数据（不含 BLOB），消除 N+1 查询。"""
        ids = sorted({int(x) for x in video_ids})
        if not ids:
            return {}
        cols = ", ".join(self._META_COLS)
        out: dict[int, dict] = {}
        # 分批防 SQLite 参数上限
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            marks = ",".join("?" for _ in chunk)
            rows = self.conn.execute(f"SELECT {cols} FROM videos WHERE id IN ({marks})", chunk).fetchall()
            for r in rows:
                out[int(r["id"])] = dict(r)
        return out

    def video_counts(self) -> dict:
        row = self.conn.execute(
            "SELECT COUNT(*) total, "
            "SUM(CASE WHEN status IN ('ok','no_pose') THEN 1 ELSE 0 END) done, "
            "SUM(CASE WHEN status IN ('pending','extracting') THEN 1 ELSE 0 END) pending, "
            "SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) error "
            "FROM videos"
        ).fetchone()
        return {
            "total": int(row["total"] or 0),
            "done": int(row["done"] or 0),
            "pending": int(row["pending"] or 0),
            "error": int(row["error"] or 0),
        }

    def has_pending_or_error(self) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM videos WHERE status IN ('pending', 'error') LIMIT 1"
        ).fetchone()
        return row is not None

    def count_need_extract(self, feature_version: int) -> int:
        """统计需要提取特征的视频数量（pending/error 或特征版本过旧）。"""
        row = self.conn.execute(
            "SELECT COUNT(*) FROM videos "
            "WHERE status IN ('pending', 'error') "
            "   OR (status IN ('ok', 'no_pose') AND COALESCE(feature_version, 0) < ?)",
            (int(feature_version),),
        ).fetchone()
        return int(row[0] or 0)

    def existing_video_index(self) -> list[dict]:
        """一次性取出所有视频的 id/path/status/file_size/file_hash，供导入判重使用。"""
        rows = self.conn.execute(
            "SELECT id, path, status, file_size, file_hash FROM videos"
        ).fetchall()
        return [dict(r) for r in rows]

    def set_file_hashes_batch(self, items: list[tuple[int, int, str]]) -> None:
        """批量回填 (video_id, file_size, file_hash)，单次事务提交。"""
        if not items:
            return
        self.conn.executemany(
            "UPDATE videos SET file_size = ?, file_hash = ? WHERE id = ?",
            [(int(sz), str(h), int(vid)) for vid, sz, h in items],
        )
        self.conn.commit()

    def all_video_ids(self) -> list[int]:
        rows = self.conn.execute("SELECT id FROM videos ORDER BY name").fetchall()
        return [int(r["id"]) for r in rows]

    def audio_features(self, row: dict) -> dict:
        vid = row.get("id") if row else None
        if vid is None:
            return loads_npz(row.get("audio_npz") if row else None)
        r = self.conn.execute("SELECT audio_npz FROM video_features WHERE video_id = ?", (int(vid),)).fetchone()
        return loads_npz(r["audio_npz"] if r else None)

    def audio_features_bulk(self, video_ids: list[int]) -> dict[int, dict]:
        """批量读取并解码音频特征，避免逐视频 N 次查询。"""
        ids = sorted({int(x) for x in video_ids})
        if not ids:
            return {}
        out: dict[int, dict] = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            marks = ",".join("?" for _ in chunk)
            rows = self.conn.execute(
                f"SELECT video_id, audio_npz FROM video_features WHERE video_id IN ({marks})",
                chunk,
            ).fetchall()
            for r in rows:
                out[int(r["video_id"])] = loads_npz(r["audio_npz"])
        return out

    def audio_flags_by_path(self) -> dict[str, tuple[int, bool]]:
        """返回 {path: (id, has_audio_npz)}，供分组阶段一次性映射，避免 N 次 get_by_path。"""
        rows = self.conn.execute(
            "SELECT id, path, (audio_npz IS NOT NULL AND length(audio_npz) > 0) AS has_af FROM videos"
        ).fetchall()
        return {r["path"]: (int(r["id"]), bool(r["has_af"])) for r in rows}

    def motion_features(self, row: dict) -> dict:
        vid = row.get("id") if row else None
        if vid is None:
            return loads_npz(row.get("motion_npz") if row else None)
        r = self.conn.execute("SELECT motion_npz FROM video_features WHERE video_id = ?", (int(vid),)).fetchone()
        return loads_npz(r["motion_npz"] if r else None)

    # ---------- 星座指纹 & 多曲合集分段标注 ----------
    def set_landmark(self, video_id: int, blob: bytes | None) -> None:
        self.conn.execute(
            "INSERT INTO video_features(video_id, landmark_blob) VALUES (?, ?) "
            "ON CONFLICT(video_id) DO UPDATE SET landmark_blob = excluded.landmark_blob",
            (int(video_id), blob),
        )
        self.conn.commit()

    def set_landmarks_batch(self, items: list[tuple[int, bytes | None]]) -> None:
        if not items:
            return
        self.conn.executemany(
            "INSERT INTO video_features(video_id, landmark_blob) VALUES (?, ?) "
            "ON CONFLICT(video_id) DO UPDATE SET landmark_blob = excluded.landmark_blob",
            [(int(vid), blob) for vid, blob in items],
        )
        self.conn.commit()

    def get_landmark(self, video_id: int) -> bytes | None:
        r = self.conn.execute(
            "SELECT landmark_blob FROM video_features WHERE video_id = ?", (int(video_id),)
        ).fetchone()
        return r["landmark_blob"] if r and r["landmark_blob"] else None

    def get_landmarks_map(self, video_ids: list[int]) -> dict[int, bytes]:
        ids = sorted({int(x) for x in video_ids})
        if not ids:
            return {}
        out: dict[int, bytes] = {}
        for i in range(0, len(ids), 400):
            chunk = ids[i : i + 400]
            marks = ",".join("?" for _ in chunk)
            rows = self.conn.execute(
                f"SELECT video_id, landmark_blob FROM video_features "
                f"WHERE video_id IN ({marks}) AND landmark_blob IS NOT NULL AND LENGTH(landmark_blob) > 10",
                chunk,
            ).fetchall()
            for r in rows:
                out[int(r["video_id"])] = r["landmark_blob"]
        return out

    def constellation_stats(self) -> dict:
        row = self.conn.execute(
            "SELECT "
            "  COUNT(*) AS total, "
            "  SUM(CASE WHEN v.has_audio = 1 AND v.status IN ('ok', 'no_pose') THEN 1 ELSE 0 END) AS eligible, "
            "  SUM(CASE WHEN vf.landmark_blob IS NOT NULL AND LENGTH(vf.landmark_blob) > 10 THEN 1 ELSE 0 END) AS indexed, "
            "  SUM(CASE WHEN COALESCE(v.is_multi_bgm, 0) = 1 THEN 1 ELSE 0 END) AS multi_bgm "
            "FROM videos v LEFT JOIN video_features vf ON vf.video_id = v.id"
        ).fetchone()
        eligible = int(row["eligible"] or 0)
        indexed = int(row["indexed"] or 0)
        return {
            "total": int(row["total"] or 0),
            "eligible": eligible,
            "indexed": indexed,
            "missing": max(0, eligible - indexed),
            "multi_bgm": int(row["multi_bgm"] or 0),
        }

    def list_ids_missing_landmarks(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT v.id, v.path, v.name, v.duration FROM videos v "
            "LEFT JOIN video_features vf ON vf.video_id = v.id "
            "WHERE v.has_audio = 1 AND v.status IN ('ok', 'no_pose') "
            "  AND (vf.landmark_blob IS NULL OR LENGTH(vf.landmark_blob) <= 10) "
            "ORDER BY v.id"
        ).fetchall()
        return [dict(r) for r in rows]

    def set_bgm_segments_batch(self, items: list[tuple[int, int, list[dict]]]) -> None:
        """items: [(video_id, is_multi_bgm, segments_list)]。"""
        if not items:
            return
        now = _now()
        self.conn.executemany(
            "UPDATE videos SET is_multi_bgm = ?, bgm_segments = ?, updated_at = ? WHERE id = ?",
            [
                (
                    1 if is_multi else 0,
                    json.dumps(segs, ensure_ascii=False) if segs else None,
                    now,
                    int(vid),
                )
                for vid, is_multi, segs in items
            ],
        )
        self.conn.commit()

    # ---------- 相似度缓存 ----------
    def get_pair(self, a: int, b: int, kind: str):
        row = self.conn.execute(
            "SELECT value FROM pair_cache WHERE a_id=? AND b_id=? AND kind=?",
            (min(a, b), max(a, b), kind),
        ).fetchone()
        return float(row["value"]) if row else None

    def get_pairs_all(self, kind: str) -> dict:
        """一次把某类 pair_cache 全读进内存，避免两两循环里的 N 次单查。"""
        rows = self.conn.execute(
            "SELECT a_id, b_id, value FROM pair_cache WHERE kind = ?", (kind,)
        ).fetchall()
        return {(int(r["a_id"]), int(r["b_id"])): float(r["value"]) for r in rows}

    def set_pairs_batch(self, kind: str, pairs: list[tuple[int, int, float]]) -> None:
        """批量写 pair_cache（executemany + 单次 commit）。"""
        if not pairs:
            return
        self.conn.executemany(
            "INSERT OR REPLACE INTO pair_cache (a_id, b_id, kind, value) VALUES (?, ?, ?, ?)",
            [(min(int(a), int(b)), max(int(a), int(b)), kind, float(v)) for a, b, v in pairs],
        )
        self.conn.commit()

    def set_pair(self, a: int, b: int, kind: str, value: float) -> None:
        # 不逐条 commit，由外层 close()/其它 commit 统一落盘
        self.conn.execute(
            "INSERT OR REPLACE INTO pair_cache (a_id, b_id, kind, value) VALUES (?, ?, ?, ?)",
            (min(a, b), max(a, b), kind, float(value)),
        )

    def invalidate_pairs(self, ids) -> None:
        for vid in ids:
            self.conn.execute("DELETE FROM pair_cache WHERE a_id=? OR b_id=?", (vid, vid))
        self.conn.commit()

    def clear_pair_cache(self, kind: str = "music") -> int:
        cur = self.conn.execute("DELETE FROM pair_cache WHERE kind = ?", (kind,))
        self.conn.commit()
        return int(cur.rowcount)

    def set_groups(self, assignments: list[tuple[int, int, int, float]]) -> None:
        """assignments: [(video_id, music_group, dance_group, confidence)]"""
        self.conn.executemany(
            "UPDATE videos SET music_group = ?, dance_group = ?, confidence = ?, updated_at = ? "
            "WHERE id = ?",
            [(m, d, c, _now(), vid) for vid, m, d, c in assignments],
        )
        self.conn.commit()

    def clear_groups(self) -> None:
        self.conn.execute(
            "UPDATE videos SET music_group = NULL, dance_group = NULL, confidence = NULL"
        )
        self.conn.commit()

    # ---------- 运行记录 ----------
    def create_run(self, data_dir: str, out_dir: str, params: dict) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (created_at, data_dir, out_dir, params_json) VALUES (?, ?, ?, ?)",
            (_now(), data_dir, out_dir, json.dumps(params, ensure_ascii=False)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def finish_run(self, run_id: int) -> None:
        self.conn.execute(
            "UPDATE runs SET finished_at = ? WHERE id = ?", (_now(), run_id)
        )
        self.conn.commit()

    def stats(self) -> dict:
        row = self.conn.execute(
            "SELECT COUNT(*) n, SUM(status='ok') ok, SUM(status='no_pose') nop, "
            "SUM(status='error') err, COUNT(DISTINCT music_group) mg, "
            "COUNT(DISTINCT dance_group) dg FROM videos"
        ).fetchone()
        return dict(row)

    # ---------- 视频库文件夹 ----------
    def list_folders(self) -> list[str]:
        rows = self.conn.execute("SELECT path FROM library_folders ORDER BY added_at").fetchall()
        return [r["path"] for r in rows]

    def add_folder(self, path: str) -> bool:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO library_folders (path, added_at) VALUES (?, ?)",
            (path, _now()),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def remove_folder(self, path: str) -> None:
        self.conn.execute("DELETE FROM library_folders WHERE path = ?", (path,))
        self.conn.commit()

    # ---------- 分组命名 ----------
    def _member_stem(self, group_type: str, key: int) -> str:
        col = "music_group" if group_type == "music" else "dance_group"
        row = self.conn.execute(
            f"SELECT name FROM videos WHERE {col} = ? ORDER BY name LIMIT 1", (key,)
        ).fetchone()
        if row:
            return Path(row["name"]).stem
        return f"{'音乐' if group_type == 'music' else '动作'}组 {key}"

    def ensure_groups(self, group_type: str, keys) -> None:
        """聚类后补建/刷新组名（默认用组内一个视频的文件名）。

        已有组若未被用户手动改名（renamed=0），按当前首成员刷新名字；
        避免重新分组后组号对应的人变了、组名还是旧的（串名）。
        """
        for key in keys:
            key = int(key)
            row = self.conn.execute(
                "SELECT renamed FROM groups WHERE group_type = ? AND group_key = ?",
                (group_type, key),
            ).fetchone()
            if row is None:
                self.conn.execute(
                    "INSERT INTO groups (group_type, group_key, name) VALUES (?, ?, ?)",
                    (group_type, key, self._member_stem(group_type, key)),
                )
            elif not row["renamed"]:
                self.conn.execute(
                    "UPDATE groups SET name = ? WHERE group_type = ? AND group_key = ?",
                    (self._member_stem(group_type, key), group_type, key),
                )
        self.conn.commit()

    def group_names(self, group_type: str) -> dict[int, str]:
        rows = self.conn.execute(
            "SELECT group_key, name FROM groups WHERE group_type = ?", (group_type,)
        ).fetchall()
        return {int(r["group_key"]): r["name"] for r in rows if r["name"]}

    @staticmethod
    def _normalize_music_info(music_info: dict | None) -> str | None:
        if not isinstance(music_info, dict):
            return None
        allowed = (
            "title", "artist", "album", "genre", "label", "release_date",
            "cover_url", "shazam_url", "provider", "route", "score",
        )
        cleaned: dict = {}
        for k in allowed:
            v = music_info.get(k)
            if v is None:
                continue
            if k == "score":
                try:
                    cleaned[k] = int(v)
                except (TypeError, ValueError):
                    pass
            else:
                s = str(v).strip()
                if s:
                    cleaned[k] = s
        if not cleaned:
            return None
        return json.dumps(cleaned, ensure_ascii=False)

    def rename_group(self, group_type: str, key: int, name: str, music_info: dict | None = None) -> None:
        name = (name or "").strip()
        mi_json = self._normalize_music_info(music_info) if music_info is not None else None
        if mi_json is not None:
            self.conn.execute(
                "INSERT INTO groups (group_type, group_key, name, renamed, music_info) VALUES (?, ?, ?, 1, ?) "
                "ON CONFLICT(group_type, group_key) DO UPDATE SET name = excluded.name, renamed = 1, music_info = excluded.music_info",
                (group_type, int(key), name, mi_json),
            )
        else:
            self.conn.execute(
                "INSERT INTO groups (group_type, group_key, name, renamed) VALUES (?, ?, ?, 1) "
                "ON CONFLICT(group_type, group_key) DO UPDATE SET name = excluded.name, renamed = 1",
                (group_type, int(key), name),
            )
        self.conn.commit()

    def set_group_music_info(self, group_type: str, key: int, music_info: dict | None) -> dict | None:
        """单独更新或清空分组绑定的音乐元数据（不改动组名与 renamed 状态）。"""
        gk = int(key)
        mi_json = self._normalize_music_info(music_info) if music_info else None
        row = self.conn.execute(
            "SELECT id FROM groups WHERE group_type = ? AND group_key = ?",
            (group_type, gk),
        ).fetchone()
        if row is None:
            self.ensure_groups(group_type, [gk])
        self.conn.execute(
            "UPDATE groups SET music_info = ? WHERE group_type = ? AND group_key = ?",
            (mi_json, group_type, gk),
        )
        self.conn.commit()
        return json.loads(mi_json) if mi_json else None

    def prune_groups(self, group_type: str) -> int:
        """删除该类型下没有成员的组名记录（重新分组后清理空组），返回删除数。"""
        col = "music_group" if group_type == "music" else "dance_group"
        cur = self.conn.execute(
            f"DELETE FROM groups WHERE group_type = ? AND group_key NOT IN "
            f"(SELECT DISTINCT {col} FROM videos WHERE {col} IS NOT NULL)",
            (group_type,),
        )
        self.conn.commit()
        return cur.rowcount

    def move_video_group(self, video_id: int, group_type: str, target_key: int | None) -> dict:
        """手动把视频移入指定分组。target_key=None 表示新建分组。

        返回 {'old_key', 'new_key'}。源分组被移空时清理其组名记录。
        """
        col = "music_group" if group_type == "music" else "dance_group"
        row = self.conn.execute(f"SELECT {col} FROM videos WHERE id = ?", (video_id,)).fetchone()
        if row is None:
            raise ValueError("视频不存在")
        old_key = row[0]
        if target_key is None:
            m = self.conn.execute(f"SELECT COALESCE(MAX({col}), 0) FROM videos").fetchone()[0]
            target_key = int(m or 0) + 1
        target_key = int(target_key)
        self.conn.execute(
            f"UPDATE videos SET {col} = ?, updated_at = ? WHERE id = ?",
            (target_key, _now(), video_id),
        )
        # 源分组被移空 → 删除其组名记录，避免留下空组；否则刷新其名（首成员可能变了）
        refresh = [target_key]
        if old_key is not None and int(old_key) != target_key:
            cnt = self.conn.execute(
                f"SELECT COUNT(*) FROM videos WHERE {col} = ?", (int(old_key),)
            ).fetchone()[0]
            if cnt == 0:
                self.conn.execute(
                    "DELETE FROM groups WHERE group_type = ? AND group_key = ?",
                    (group_type, int(old_key)),
                )
            else:
                refresh.append(int(old_key))
        # 目标组 / 源组名补齐刷新（已存在则保留原名；新建则用移入视频的文件名）
        self.ensure_groups(group_type, refresh)
        return {"old_key": old_key, "new_key": target_key}

    def merge_groups(self, group_type: str, src_key: int, dst_key: int) -> dict:
        """将 src_key 分组的全部视频合并到 dst_key，并智能保留已命名歌名。"""
        src_k = int(src_key)
        dst_k = int(dst_key)
        if src_k == dst_k:
            raise ValueError("源分组与目标分组相同")
        col = "music_group" if group_type == "music" else "dance_group"
        src_cnt = self.conn.execute(f"SELECT COUNT(*) FROM videos WHERE {col} = ?", (src_k,)).fetchone()[0]
        dst_cnt = self.conn.execute(f"SELECT COUNT(*) FROM videos WHERE {col} = ?", (dst_k,)).fetchone()[0]
        if src_cnt == 0:
            raise ValueError(f"源分组 #{src_k} 不存在或为空")
        if dst_cnt == 0:
            raise ValueError(f"目标分组 #{dst_k} 不存在或为空")

        src_g = self.conn.execute(
            "SELECT name, renamed, music_info FROM groups WHERE group_type = ? AND group_key = ?",
            (group_type, src_k),
        ).fetchone()
        dst_g = self.conn.execute(
            "SELECT name, renamed, music_info FROM groups WHERE group_type = ? AND group_key = ?",
            (group_type, dst_k),
        ).fetchone()

        self.conn.execute(
            f"UPDATE videos SET {col} = ?, updated_at = ? WHERE {col} = ?",
            (dst_k, _now(), src_k),
        )
        # 若目标组未手动命名而源组已命名，继承源组歌名（及绑定音乐信息）
        if (not dst_g or not dst_g["renamed"]) and src_g and src_g["renamed"] and src_g["name"]:
            mi_keep = (dst_g["music_info"] if (dst_g and dst_g["music_info"]) else None) or src_g["music_info"]
            self.conn.execute(
                "INSERT INTO groups (group_type, group_key, name, renamed, music_info) VALUES (?, ?, ?, 1, ?) "
                "ON CONFLICT(group_type, group_key) DO UPDATE SET name = excluded.name, renamed = 1, music_info = COALESCE(excluded.music_info, groups.music_info)",
                (group_type, dst_k, src_g["name"], mi_keep),
            )
        elif dst_g and not dst_g["music_info"] and src_g and src_g["music_info"]:
            self.conn.execute(
                "UPDATE groups SET music_info = ? WHERE group_type = ? AND group_key = ?",
                (src_g["music_info"], group_type, dst_k),
            )
        self.conn.execute(
            "DELETE FROM groups WHERE group_type = ? AND group_key = ?",
            (group_type, src_k),
        )
        self.conn.commit()
        self.ensure_groups(group_type, [dst_k])
        final_g = self.conn.execute(
            "SELECT name, renamed FROM groups WHERE group_type = ? AND group_key = ?",
            (group_type, dst_k),
        ).fetchone()
        return {
            "moved": int(src_cnt),
            "src_key": src_k,
            "dst_key": dst_k,
            "dst_name": (final_g["name"] if final_g else self._member_stem(group_type, dst_k)),
            "dst_renamed": bool(final_g["renamed"]) if final_g else False,
        }

    def split_group_videos(
        self,
        group_type: str,
        video_ids: list[int],
        new_name: str | None = None,
        separate: bool = False,
    ) -> dict:
        """将指定视频从当前分组拆分出来。

        - separate=False（默认）：把选中的视频合并拆出为 1 个新分组（可指定 new_name；默认取首个视频文件名）。
        - separate=True：把选中的每个视频各自拆成独立的新分组。
        """
        if group_type not in ("music", "dance"):
            raise ValueError("group_type 必须是 music 或 dance")
        # 保序去重
        vids: list[int] = []
        seen: set[int] = set()
        for raw_id in (video_ids or []):
            vid = int(raw_id)
            if vid not in seen:
                seen.add(vid)
                vids.append(vid)
        if not vids:
            raise ValueError("请至少选择 1 个要拆出的视频")

        col = "music_group" if group_type == "music" else "dance_group"
        marks = ",".join("?" * len(vids))
        rows = self.conn.execute(
            f"SELECT id, {col} AS gkey FROM videos WHERE id IN ({marks})",
            vids,
        ).fetchall()
        found = {int(r["id"]): (int(r["gkey"]) if r["gkey"] is not None else None) for r in rows}
        vids = [v for v in vids if v in found]
        if not vids:
            raise ValueError("所选视频不存在")

        old_keys = sorted({k for k in found.values() if k is not None})
        # 校验：把同一组的全部成员合并拆成 1 个新组没有意义，提示至少保留 1 个或改用「各自独立成组」
        if not separate and len(old_keys) == 1:
            src_total = self.conn.execute(
                f"SELECT COUNT(*) FROM videos WHERE {col} = ?",
                (old_keys[0],),
            ).fetchone()[0]
            if len(vids) >= int(src_total):
                raise ValueError("不能将组内全部视频拆成同一个新组，请至少保留 1 个视频在原组，或选择「各自独立成组」")
        if separate and len(old_keys) == 1 and len(vids) == 1:
            src_total = self.conn.execute(
                f"SELECT COUNT(*) FROM videos WHERE {col} = ?",
                (old_keys[0],),
            ).fetchone()[0]
            if int(src_total) <= 1:
                raise ValueError("该分组仅有 1 个视频，无需拆分")

        # 分配全新分组编号（避开 videos 与 groups 表中已有最大编号）
        max_v = self.conn.execute(f"SELECT COALESCE(MAX({col}), 0) FROM videos").fetchone()[0]
        max_g = self.conn.execute(
            "SELECT COALESCE(MAX(group_key), 0) FROM groups WHERE group_type = ?",
            (group_type,),
        ).fetchone()[0]
        next_key = max(int(max_v or 0), int(max_g or 0)) + 1

        now = _now()
        created_keys: list[int] = []
        clean_name = (new_name or "").strip()

        if separate:
            for vid in vids:
                k = next_key
                next_key += 1
                self.conn.execute(
                    f"UPDATE videos SET {col} = ?, updated_at = ? WHERE id = ?",
                    (k, now, vid),
                )
                created_keys.append(k)
        else:
            k = next_key
            self.conn.executemany(
                f"UPDATE videos SET {col} = ?, updated_at = ? WHERE id = ?",
                [(k, now, vid) for vid in vids],
            )
            created_keys.append(k)

        refresh_keys: list[int] = list(created_keys)
        for ok in old_keys:
            rem = self.conn.execute(
                f"SELECT COUNT(*) FROM videos WHERE {col} = ?", (ok,)
            ).fetchone()[0]
            if int(rem) == 0:
                self.conn.execute(
                    "DELETE FROM groups WHERE group_type = ? AND group_key = ?",
                    (group_type, ok),
                )
            else:
                refresh_keys.append(ok)

        self.conn.commit()
        self.ensure_groups(group_type, refresh_keys)

        if not separate and clean_name and created_keys:
            self.rename_group(group_type, created_keys[0], clean_name)

        created_info = []
        for ck in created_keys:
            grow = self.conn.execute(
                "SELECT name, renamed FROM groups WHERE group_type = ? AND group_key = ?",
                (group_type, ck),
            ).fetchone()
            cnt = self.conn.execute(
                f"SELECT COUNT(*) FROM videos WHERE {col} = ?", (ck,)
            ).fetchone()[0]
            created_info.append({
                "key": ck,
                "name": grow["name"] if grow else self._member_stem(group_type, ck),
                "renamed": bool(grow["renamed"]) if grow else False,
                "count": int(cnt),
            })

        return {
            "moved": len(vids),
            "old_keys": old_keys,
            "created_keys": created_keys,
            "groups": created_info,
        }

    def merge_same_name_groups(self, group_type: str, name: str | None = None) -> dict:
        """一键合并同名分组。

        - name 指定时：将所有名称严格等于 name 的活跃分组并入成员最多的一组；
        - name 为 None 时：扫描并合并所有「已命名（renamed=1）」的同名分组（不误并默认文件名撞车的未命名组）。
        """
        if group_type not in ("music", "dance"):
            raise ValueError("group_type 必须是 music 或 dance")
        col = "music_group" if group_type == "music" else "dance_group"
        rows = self.conn.execute(
            f"""
            SELECT g.group_key, TRIM(g.name) AS gname, g.renamed, COUNT(v.id) AS cnt
            FROM groups g
            JOIN videos v ON v.{col} = g.group_key
            WHERE g.group_type = ? AND TRIM(COALESCE(g.name, '')) != ''
            GROUP BY g.group_key
            """,
            (group_type,),
        ).fetchall()

        by_name: dict[str, list[dict]] = {}
        for r in rows:
            nm = str(r["gname"])
            if name is not None:
                if nm != name.strip():
                    continue
            else:
                if not r["renamed"]:
                    continue
            by_name.setdefault(nm, []).append({
                "key": int(r["group_key"]),
                "name": nm,
                "renamed": int(r["renamed"] or 0),
                "count": int(r["cnt"] or 0),
            })

        merged_names: list[dict] = []
        total_merged_groups = 0
        total_moved_videos = 0
        for nm, items in sorted(by_name.items()):
            if len(items) < 2:
                continue
            # 目标组优先选：已命名 > 视频数多 > 组号小
            items.sort(key=lambda x: (-x["renamed"], -x["count"], x["key"]))
            dst = items[0]
            srcs = items[1:]
            moved_here = 0
            for src in srcs:
                res = self.merge_groups(group_type, src["key"], dst["key"])
                moved_here += int(res["moved"])
                total_merged_groups += 1
            total_moved_videos += moved_here
            merged_names.append({
                "name": nm,
                "dst_key": dst["key"],
                "merged_keys": [s["key"] for s in srcs],
                "moved": moved_here,
            })

        return {
            "merged_names": merged_names,
            "merged_group_count": total_merged_groups,
            "moved_videos": total_moved_videos,
        }

    def snapshot_renamed_video_groups(self, group_type: str) -> dict[int, tuple[int, str, str | None]]:
        """记录重聚类前每个视频所属的「已命名分组」：{video_id: (old_group_key, old_name, music_info_json)}。"""
        col = "music_group" if group_type == "music" else "dance_group"
        renamed = {
            int(r["group_key"]): (str(r["name"]), r["music_info"])
            for r in self.conn.execute(
                "SELECT group_key, name, music_info FROM groups WHERE group_type = ? AND renamed = 1 AND name IS NOT NULL AND name != ''",
                (group_type,),
            )
        }
        if not renamed:
            return {}
        out: dict[int, tuple[int, str, str | None]] = {}
        for r in self.conn.execute(f"SELECT id, {col} AS gkey FROM videos WHERE {col} IS NOT NULL"):
            gk = int(r["gkey"])
            if gk in renamed:
                nm, mi = renamed[gk]
                out[int(r["id"])] = (gk, nm, mi)
        return out

    def restore_renamed_groups(self, group_type: str, old_map: dict[int, tuple], new_assignments: list[tuple[int, int]]) -> int:
        """重聚类落盘后，按新组内成员投票自动把旧的已命名歌名与绑定音乐信息精准迁移到新组号，彻底杜绝串位。"""
        self.conn.execute("DELETE FROM groups WHERE group_type = ?", (group_type,))
        by_new: dict[int, list[int]] = {}
        for vid, new_k in new_assignments:
            by_new.setdefault(int(new_k), []).append(int(vid))

        migrated = 0
        for new_k, vids in by_new.items():
            votes: dict[str, list] = {}  # name -> [count, min_old_key, music_info_json]
            for vid in vids:
                info = old_map.get(vid)
                if not info:
                    continue
                old_k = int(info[0])
                old_name = str(info[1])
                old_mi = info[2] if len(info) >= 3 else None
                if old_name not in votes:
                    votes[old_name] = [0, old_k, old_mi]
                votes[old_name][0] += 1
                if old_k < votes[old_name][1]:
                    votes[old_name][1] = old_k
                if not votes[old_name][2] and old_mi:
                    votes[old_name][2] = old_mi
            if votes:
                best_name, best_meta = sorted(votes.items(), key=lambda kv: (-kv[1][0], kv[1][1]))[0]
                self.conn.execute(
                    "INSERT INTO groups (group_type, group_key, name, renamed, music_info) VALUES (?, ?, ?, 1, ?)",
                    (group_type, new_k, best_name, best_meta[2]),
                )
                migrated += 1
        self.conn.commit()
        self.ensure_groups(group_type, set(by_new.keys()))
        self.prune_groups(group_type)
        return migrated

    def groups_overview(self, group_type: str) -> list[dict]:
        """返回 [{key, name, renamed, music_info, members:[{id,name,status}]}]，name 未命名时用默认。"""
        col = "music_group" if group_type == "music" else "dance_group"
        rows = self.conn.execute(
            f"SELECT id, name, status, funscript_count, funscript_axes, "
            f"COALESCE(is_multi_bgm, 0) AS is_multi_bgm, bgm_segments, {col} AS gkey FROM videos "
            f"WHERE {col} IS NOT NULL ORDER BY {col}, name"
        ).fetchall()
        named: dict[int, str] = {}
        renamed_map: dict[int, bool] = {}
        music_info_map: dict[int, dict | None] = {}
        for r in self.conn.execute(
            "SELECT group_key, name, renamed, music_info FROM groups WHERE group_type = ?", (group_type,)
        ):
            gk = int(r["group_key"])
            if r["name"]:
                named[gk] = r["name"]
            renamed_map[gk] = bool(r["renamed"])
            if r["music_info"]:
                try:
                    music_info_map[gk] = json.loads(r["music_info"])
                except Exception:
                    music_info_map[gk] = None
        grouped: dict[int, dict] = {}
        for r in rows:
            k = int(r["gkey"])
            grouped.setdefault(k, {"key": k, "members": []})
            segs = json.loads(r["bgm_segments"]) if r["bgm_segments"] else []
            grouped[k]["members"].append({
                "id": int(r["id"]), "name": r["name"], "status": r["status"],
                "funscript_count": int(r["funscript_count"] or 0),
                "funscript_axes": json.loads(r["funscript_axes"]) if r["funscript_axes"] else [],
                "is_multi_bgm": bool(r["is_multi_bgm"]),
                "bgm_segments": segs,
            })
        out = []
        for k in sorted(grouped):
            members = grouped[k]["members"]
            out.append({
                "key": k,
                "name": named.get(k) or Path(members[0]["name"]).stem,
                "renamed": renamed_map.get(k, False),
                "music_info": music_info_map.get(k),
                "has_multi_bgm": any(m.get("is_multi_bgm") for m in members),
                "members": members,
            })
        return out

    def music_similarity_order(self) -> dict:
        """基于已有音频特征（和声 chroma 频谱 + BPM + pair_cache 音频相似度）计算分组相近排序链。

        返回 {'order': [group_key, ...], 'sim_prev': {str(group_key): float}}，不触发重新提取。
        """
        groups = self.groups_overview("music")
        n = len(groups)
        if n <= 1:
            return {"order": [g["key"] for g in groups], "sim_prev": {}}

        rep_ids = [g["members"][0]["id"] for g in groups if g["members"]]
        feats = self.audio_features_bulk(rep_ids)

        vid_to_grp = {m["id"]: g["key"] for g in groups for m in g["members"]}
        inter_pc: dict[tuple[int, int], float] = {}
        for r in self.conn.execute(
            "SELECT a_id, b_id, value FROM pair_cache WHERE kind = 'music' AND value > 0.05"
        ):
            ga = vid_to_grp.get(int(r["a_id"]))
            gb = vid_to_grp.get(int(r["b_id"]))
            if ga is None or gb is None or ga == gb:
                continue
            pair = (ga, gb) if ga < gb else (gb, ga)
            val = float(r["value"])
            if val > inter_pc.get(pair, 0.0):
                inter_pc[pair] = val

        tempos = {
            int(r["id"]): float(r["tempo"] or 0.0)
            for r in self.conn.execute("SELECT id, tempo FROM videos WHERE music_group IS NOT NULL")
        }

        g_keys = [g["key"] for g in groups]
        embs = []
        bpms = np.zeros(n, dtype=np.float32)
        for i, g in enumerate(groups):
            vid = g["members"][0]["id"]
            f = feats.get(vid) or {}
            c = f.get("chroma")
            b = tempos.get(vid, 0.0)
            while b > 180.0:
                b /= 2.0
            while 0.0 < b < 60.0:
                b *= 2.0
            bpms[i] = b
            if c is not None and getattr(c, "size", 0) > 0:
                mc = c.mean(axis=1)
                mc = mc - mc.mean()
                mag = np.abs(np.fft.rfft(mc))[1:]
                mag = mag / (np.linalg.norm(mag) + 1e-9)
                sc = c.std(axis=1)
                sc = sc - sc.mean()
                smag = np.abs(np.fft.rfft(sc))[1:]
                smag = smag / (np.linalg.norm(smag) + 1e-9)
                vec = np.concatenate([mag, smag * 0.6]).astype(np.float32)
            else:
                vec = np.zeros(24, dtype=np.float32)
            nrm = float(np.linalg.norm(vec))
            embs.append(vec / nrm if nrm > 1e-9 else vec)

        E = np.vstack(embs).astype(np.float32)
        h_sim = np.clip(E @ E.T, 0.0, 1.0)
        valid_bpm = (bpms > 0).astype(np.float32)
        bpm_diff = np.abs(bpms[:, None] - bpms[None, :])
        b_sim = np.exp(-bpm_diff / 18.0) * (valid_bpm[:, None] * valid_bpm[None, :])
        S = 0.65 * h_sim + 0.35 * b_sim

        idx_of = {k: i for i, k in enumerate(g_keys)}
        for (ga, gb), v in inter_pc.items():
            ia, ib = idx_of.get(ga), idx_of.get(gb)
            if ia is not None and ib is not None:
                boosted = 0.85 + 0.15 * v
                if boosted > S[ia, ib]:
                    S[ia, ib] = S[ib, ia] = boosted

        np.fill_diagonal(S, -1.0)
        visited = [False] * n
        order_idx: list[int] = []
        prev_sims: list[float] = []

        def _best_unvisited_pair() -> int:
            best_v, best_i = -1.0, -1
            for ii in range(n):
                if visited[ii]:
                    continue
                row = S[ii]
                for jj in range(n):
                    if not visited[jj] and row[jj] > best_v:
                        best_v = float(row[jj])
                        best_i = ii
            if best_i < 0:
                for ii in range(n):
                    if not visited[ii]:
                        return ii
            return best_i

        while len(order_idx) < n:
            if not order_idx:
                cur = _best_unvisited_pair()
                prev_sims.append(0.0)
            else:
                last = order_idx[-1]
                best_j, best_v = -1, -1.0
                for jj in range(n):
                    if not visited[jj] and S[last, jj] > best_v:
                        best_v = float(S[last, jj])
                        best_j = jj
                if best_j >= 0 and best_v >= 0.72:
                    cur = best_j
                    prev_sims.append(best_v)
                else:
                    cur = _best_unvisited_pair()
                    prev_sims.append(float(max(0.0, S[last, cur])))
            visited[cur] = True
            order_idx.append(cur)

        ordered_keys = [g_keys[i] for i in order_idx]
        sim_map = {str(g_keys[order_idx[r]]): round(float(prev_sims[r]), 3) for r in range(n)}
        return {"order": ordered_keys, "sim_prev": sim_map}

    # ---------- 状态 / 去重 / 重提取 / 删除 ----------
    def reset_stale_extracting(self) -> None:
        """把上次异常中断残留的 extracting 状态清回 pending。"""
        self.conn.execute("UPDATE videos SET status='pending' WHERE status='extracting'")
        self.conn.commit()

    def reset_video(self, video_id: int) -> None:
        """标记为待处理并清空特征，用于「重新提取」。"""
        self.conn.execute(
            "UPDATE videos SET status='pending', error='', music_group=NULL, dance_group=NULL, "
            "dance_grouped=0, confidence=NULL, audio_npz=NULL, motion_npz=NULL, updated_at=? WHERE id=?",
            (_now(), video_id),
        )
        self.conn.execute("DELETE FROM video_features WHERE video_id=?", (video_id,))
        self.conn.execute("DELETE FROM pair_cache WHERE a_id=? OR b_id=?", (video_id, video_id))
        self.conn.commit()

    def delete_videos(self, ids: list[int]) -> None:
        if not ids:
            return
        marks = ",".join("?" for _ in ids)
        self.conn.execute(f"DELETE FROM video_categories WHERE video_id IN ({marks})", ids)
        self.conn.execute(f"DELETE FROM virtual_folder_videos WHERE video_id IN ({marks})", ids)
        self.conn.execute(f"DELETE FROM video_scripts WHERE video_id IN ({marks}) OR source_video_id IN ({marks})", ids + ids)
        self.conn.execute(f"DELETE FROM video_features WHERE video_id IN ({marks})", ids)
        self.conn.execute(f"DELETE FROM videos WHERE id IN ({marks})", ids)
        for vid in ids:
            self.conn.execute("DELETE FROM pair_cache WHERE a_id=? OR b_id=?", (vid, vid))
        self.conn.commit()

    def update_video_path(self, video_id: int, new_path: str) -> dict:
        """真实文件重命名或移动后同步更新数据库中的 path 与 name。"""
        p = Path(new_path)
        norm = str(p)
        exists = self.conn.execute(
            "SELECT id FROM videos WHERE path = ? AND id != ?", (norm, int(video_id))
        ).fetchone()
        if exists:
            raise ValueError(f"目标路径已在库中存在（视频 #{exists['id']}）：{norm}")
        self.conn.execute(
            "UPDATE videos SET path = ?, name = ?, updated_at = ? WHERE id = ?",
            (norm, p.name, _now(), int(video_id)),
        )
        self.conn.commit()
        return {"id": int(video_id), "path": norm, "name": p.name}

    def video_categories(self) -> dict[int, list[int]]:
        rows = self.conn.execute("SELECT video_id, category_id FROM video_categories").fetchall()
        out: dict[int, list[int]] = {}
        for r in rows:
            out.setdefault(int(r["video_id"]), []).append(int(r["category_id"]))
        return out

    def video_categories_for(self, video_id: int) -> list[int]:
        rows = self.conn.execute(
            "SELECT category_id FROM video_categories WHERE video_id = ?", (int(video_id),)
        ).fetchall()
        return [int(r["category_id"]) for r in rows]

    def set_video_categories(self, video_id: int, category_ids: list[int]) -> None:
        self.conn.execute("DELETE FROM video_categories WHERE video_id = ?", (video_id,))
        self.conn.executemany(
            "INSERT OR IGNORE INTO video_categories (video_id, category_id) VALUES (?, ?)",
            [(video_id, c) for c in category_ids],
        )
        self.conn.commit()

    # ---------- 分类 ----------
    def list_categories(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT c.id, c.name, COUNT(vc.video_id) n "
            "FROM categories c LEFT JOIN video_categories vc ON vc.category_id = c.id "
            "GROUP BY c.id ORDER BY c.name"
        ).fetchall()
        return [{"id": r["id"], "name": r["name"], "count": r["n"]} for r in rows]

    def create_category(self, name: str) -> int | None:
        name = (name or "").strip()
        if not name:
            return None
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO categories (name, created_at) VALUES (?, ?)", (name, _now())
        )
        self.conn.commit()
        if cur.rowcount:
            return int(cur.lastrowid)
        row = self.conn.execute("SELECT id FROM categories WHERE name = ?", (name,)).fetchone()
        return int(row["id"]) if row else None

    def rename_category(self, cat_id: int, name: str) -> None:
        self.conn.execute("UPDATE categories SET name = ? WHERE id = ?", ((name or "").strip(), cat_id))
        self.conn.commit()

    def delete_category(self, cat_id: int) -> None:
        self.conn.execute("DELETE FROM video_categories WHERE category_id = ?", (cat_id,))
        self.conn.execute("DELETE FROM categories WHERE id = ?", (cat_id,))
        self.conn.commit()

    # ---------- 虚拟目录树（文件系统管理） ----------
    def list_virtual_folders(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT f.id, f.name, f.parent_id, f.sort_order, f.created_at, "
            "COUNT(v.video_id) AS direct_count "
            "FROM virtual_folders f "
            "LEFT JOIN virtual_folder_videos v ON v.folder_id = f.id "
            "GROUP BY f.id ORDER BY f.sort_order, f.name"
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "name": r["name"],
                "parent_id": int(r["parent_id"]) if r["parent_id"] is not None else None,
                "sort_order": int(r["sort_order"] or 0),
                "direct_count": int(r["direct_count"] or 0),
                "created_at": r["created_at"] or "",
            }
            for r in rows
        ]

    def _vfolder_sibling_exists(self, parent_id: int | None, name: str, exclude_id: int | None = None) -> bool:
        if parent_id is None:
            sql = "SELECT id FROM virtual_folders WHERE parent_id IS NULL AND LOWER(name) = LOWER(?)"
            args: list = [name]
        else:
            sql = "SELECT id FROM virtual_folders WHERE parent_id = ? AND LOWER(name) = LOWER(?)"
            args = [int(parent_id), name]
        if exclude_id is not None:
            sql += " AND id != ?"
            args.append(int(exclude_id))
        return self.conn.execute(sql, args).fetchone() is not None

    def create_virtual_folder(self, name: str, parent_id: int | None = None) -> dict:
        name = (name or "").strip()
        if not name:
            raise ValueError("文件夹名称不能为空")
        if any(c in name for c in r'\/:*?"<>|'):
            raise ValueError("文件夹名称不能包含非法字符 \\ / : * ? \" < > |")
        if parent_id is not None:
            parent_id = int(parent_id)
            if not self.conn.execute("SELECT id FROM virtual_folders WHERE id = ?", (parent_id,)).fetchone():
                raise ValueError("上级虚拟目录不存在")
        if self._vfolder_sibling_exists(parent_id, name):
            raise ValueError(f"同级已存在名为「{name}」的虚拟目录")
        cur = self.conn.execute(
            "INSERT INTO virtual_folders (name, parent_id, created_at) VALUES (?, ?, ?)",
            (name, parent_id, _now()),
        )
        self.conn.commit()
        return {"id": int(cur.lastrowid), "name": name, "parent_id": parent_id, "direct_count": 0}

    def rename_virtual_folder(self, folder_id: int, name: str) -> None:
        name = (name or "").strip()
        if not name:
            raise ValueError("文件夹名称不能为空")
        if any(c in name for c in r'\/:*?"<>|'):
            raise ValueError("文件夹名称不能包含非法字符")
        row = self.conn.execute("SELECT parent_id FROM virtual_folders WHERE id = ?", (int(folder_id),)).fetchone()
        if not row:
            raise ValueError("虚拟目录不存在")
        pid = int(row["parent_id"]) if row["parent_id"] is not None else None
        if self._vfolder_sibling_exists(pid, name, exclude_id=int(folder_id)):
            raise ValueError(f"同级已存在名为「{name}」的虚拟目录")
        self.conn.execute("UPDATE virtual_folders SET name = ? WHERE id = ?", (name, int(folder_id)))
        self.conn.commit()

    def move_virtual_folder(self, folder_id: int, new_parent_id: int | None) -> None:
        fid = int(folder_id)
        npid = int(new_parent_id) if new_parent_id is not None else None
        if fid == npid:
            raise ValueError("不能将目录移动到自身下")
        row = self.conn.execute("SELECT name FROM virtual_folders WHERE id = ?", (fid,)).fetchone()
        if not row:
            raise ValueError("虚拟目录不存在")
        # 防止循环嵌套
        cur_p = npid
        while cur_p is not None:
            if cur_p == fid:
                raise ValueError("不能将目录移动到自己的子目录中")
            pr = self.conn.execute("SELECT parent_id FROM virtual_folders WHERE id = ?", (cur_p,)).fetchone()
            if not pr:
                raise ValueError("目标上级目录不存在")
            cur_p = int(pr["parent_id"]) if pr["parent_id"] is not None else None
        if self._vfolder_sibling_exists(npid, row["name"], exclude_id=fid):
            raise ValueError(f"目标目录下已存在同名虚拟目录「{row['name']}」")
        self.conn.execute("UPDATE virtual_folders SET parent_id = ? WHERE id = ?", (npid, fid))
        self.conn.commit()

    def delete_virtual_folder(self, folder_id: int) -> list[int]:
        """级联删除虚拟目录及其所有子目录（仅移除归类关系，绝不删视频文件）。"""
        fid = int(folder_id)
        all_rows = self.conn.execute("SELECT id, parent_id FROM virtual_folders").fetchall()
        children: dict[int | None, list[int]] = {}
        for r in all_rows:
            p = int(r["parent_id"]) if r["parent_id"] is not None else None
            children.setdefault(p, []).append(int(r["id"]))
        to_del: list[int] = []
        stack = [fid]
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            to_del.append(cur)
            stack.extend(children.get(cur, []))
        marks = ",".join("?" for _ in to_del)
        self.conn.execute(f"DELETE FROM virtual_folder_videos WHERE folder_id IN ({marks})", to_del)
        self.conn.execute(f"DELETE FROM virtual_folders WHERE id IN ({marks})", to_del)
        self.conn.commit()
        return to_del

    def video_virtual_folders(self) -> dict[int, list[int]]:
        rows = self.conn.execute("SELECT folder_id, video_id FROM virtual_folder_videos").fetchall()
        out: dict[int, list[int]] = {}
        for r in rows:
            out.setdefault(int(r["video_id"]), []).append(int(r["folder_id"]))
        return out

    def video_virtual_folders_for(self, video_id: int) -> list[int]:
        rows = self.conn.execute(
            "SELECT folder_id FROM virtual_folder_videos WHERE video_id = ?", (int(video_id),)
        ).fetchall()
        return [int(r["folder_id"]) for r in rows]

    def set_video_virtual_folders(self, video_id: int, folder_ids: list[int]) -> None:
        vid = int(video_id)
        self.conn.execute("DELETE FROM virtual_folder_videos WHERE video_id = ?", (vid,))
        now = _now()
        self.conn.executemany(
            "INSERT OR IGNORE INTO virtual_folder_videos (folder_id, video_id, added_at) VALUES (?, ?, ?)",
            [(int(fid), vid, now) for fid in folder_ids],
        )
        self.conn.commit()

    def assign_videos_to_vfolder(self, video_ids: list[int], folder_id: int, replace: bool = False) -> int:
        fid = int(folder_id)
        if not self.conn.execute("SELECT id FROM virtual_folders WHERE id = ?", (fid,)).fetchone():
            raise ValueError("目标虚拟目录不存在")
        vids = [int(x) for x in video_ids]
        if not vids:
            return 0
        if replace:
            marks = ",".join("?" for _ in vids)
            self.conn.execute(f"DELETE FROM virtual_folder_videos WHERE video_id IN ({marks})", vids)
        now = _now()
        self.conn.executemany(
            "INSERT OR IGNORE INTO virtual_folder_videos (folder_id, video_id, added_at) VALUES (?, ?, ?)",
            [(fid, vid, now) for vid in vids],
        )
        self.conn.commit()
        return len(vids)

    def remove_videos_from_vfolder(self, video_ids: list[int], folder_id: int | None = None) -> int:
        vids = [int(x) for x in video_ids]
        if not vids:
            return 0
        marks = ",".join("?" for _ in vids)
        if folder_id is None:
            self.conn.execute(f"DELETE FROM virtual_folder_videos WHERE video_id IN ({marks})", vids)
        else:
            self.conn.execute(
                f"DELETE FROM virtual_folder_videos WHERE folder_id = ? AND video_id IN ({marks})",
                [int(folder_id)] + vids,
            )
        self.conn.commit()
        return len(vids)
