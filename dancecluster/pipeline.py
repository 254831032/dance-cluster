"""端到端流水线：索引 → 音乐分组 → 动作分组 → 报告/导出。

数据全部落在一个 SQLite 文件里（<cache>/dancecluster.db）：
  * 断点续跑：已提取的视频直接复用
  * 分组结果写回库，方便以后做「手动合并/拆分、重新导出」
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio, clustering, constellation, dtw, features, ffmpeg, funscript, pose, scripts
from .config import AppConfig, assert_safe_cache_dir
from .db import Store

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

# 特征算法版本：改动特征计算后 +1，老缓存会自动被标记重提取
# v3：补上 chromaprint 指纹（此前 fpcalc 未打包，指纹为空导致音频匹配退化为纯 chroma）
# v5：chroma 12bin -> 24bin CQT + BPM 门 8% -> 3% + chroma 阈值 0.92 -> 0.94
FEATURE_VERSION = 5


def _is_current_version(v) -> bool:
    """特征版本是否当前。兼容旧的 2，以及曾把模型编码进版本的 20/21/22。"""
    v = int(v or 0)
    return v == FEATURE_VERSION or v // 10 == FEATURE_VERSION


@dataclass
class Record:
    path: str
    name: str
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    has_audio: bool = False
    status: str = "pending"      # ok / no_pose / no_audio / error
    error: str = ""
    cache: str = ""
    id: int = 0


@dataclass
class Result:
    records: list[Record]
    music_sim: np.ndarray
    music_labels: np.ndarray
    dance_dist: np.ndarray
    dance_labels: np.ndarray
    tempo: np.ndarray
    confidence: np.ndarray
    db_path: str = ""


def list_videos(root: str | Path) -> list[Path]:
    root = Path(root)
    files = [p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTS and p.is_file()]
    return sorted(files, key=lambda p: p.name.lower())


def db_path(cfg: AppConfig) -> Path:
    return Path(cfg.cache_dir) / "dancecluster.db"


def _cache_dir(cfg: AppConfig, path: str | Path) -> Path:
    """按「完整路径」派生唯一缓存目录。

    关键修复：不能用文件名(path.stem)做目录名——不同文件夹的同名文件会共用一个缓存，
    clip/pose/audio 特征互相污染，导致分组看起来「有关联错误」。
    现在用完整路径的哈希 + 文件名，保证不同路径一定落到不同目录。
    """
    p = Path(path)
    canon = os.path.normcase(str(p.resolve()))
    key = hashlib.sha1(canon.encode("utf-8")).hexdigest()[:10]
    d = Path(cfg.cache_dir) / f"{_safe(p.stem)}__{key}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe(name: str) -> str:
    keep = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
    return keep[:80] or "video"


def _record_from_row(row: dict) -> Record:
    return Record(
        id=int(row["id"]),
        path=row["path"],
        name=row["name"],
        duration=float(row["duration"] or 0),
        width=int(row["width"] or 0),
        height=int(row["height"] or 0),
        fps=float(row["fps"] or 0),
        has_audio=bool(row["has_audio"]),
        status=row["status"] or "pending",
        error=row["error"] or "",
        cache=row["cache_dir"] or "",
    )


def index_video(
    path: Path,
    cfg: AppConfig,
    store: Store,
    landmarker=None,
    ts_offset_ms: float = 0.0,
    with_pose: bool = True,
    row_id: int | None = None,
) -> Record:
    cdir = _cache_dir(cfg, path)
    # 先校验文件存在性与 probe，单文件缺失/损坏仅标记该条为 error，绝不抛异常拖死整个 worker 批次
    if not path.is_file():
        err_msg = f"文件不存在（可能已删除或移动）：{path}"
        vid = row_id
        if vid is None:
            existing = store.get_by_path(str(path))
            if existing:
                vid = int(existing["id"])
        if vid is not None:
            try:
                store.set_music_state(vid, 0)
            except Exception:
                pass
            store.set_status(vid, "error", err_msg, feature_version=FEATURE_VERSION)
        return Record(
            id=int(vid or 0), path=str(path), name=path.name, duration=0.0,
            width=0, height=0, fps=0.0, has_audio=False, cache=str(cdir),
            status="error", error=err_msg,
        )

    try:
        info = ffmpeg.probe(path)
    except Exception as exc:
        err_msg = f"视频探测失败（{type(exc).__name__}）：{exc}"
        vid = row_id
        if vid is None:
            existing = store.get_by_path(str(path))
            if existing:
                vid = int(existing["id"])
        if vid is not None:
            try:
                store.set_music_state(vid, 0)
            except Exception:
                pass
            store.set_status(vid, "error", err_msg, feature_version=FEATURE_VERSION)
        return Record(
            id=int(vid or 0), path=str(path), name=path.name, duration=0.0,
            width=0, height=0, fps=0.0, has_audio=False, cache=str(cdir),
            status="error", error=err_msg,
        )

    vid = store.upsert_video(
        path=str(path), name=path.name, duration=info["duration"],
        width=info["width"], height=info["height"], fps=info["fps"],
        has_audio=int(bool(info["has_audio"])), cache_dir=str(cdir), status="extracting",
    )
    rec = Record(
        id=vid, path=str(path), name=path.name, duration=info["duration"],
        width=info["width"], height=info["height"], fps=info["fps"],
        has_audio=bool(info["has_audio"]), cache=str(cdir),
    )
    try:
        store.set_music_state(vid, 1)
    except Exception:
        pass

    try:
        # 1) 切片段：仅当需要骨架（with_pose）时才切。音频分组用不到，预览/测试时按需生成，
        #    避免主流程白白解码+编码视频（4K 源尤其慢）。
        clip = cdir / "clip.mp4"
        if with_pose and not clip.exists():
            ffmpeg.cut_clip(path, clip, cfg.clip.start, cfg.clip.duration, cfg.clip.reencode, max_height=cfg.clip.max_height)

        # 1.5) 静音预览片段（网格卡片快速预览用，导入时一次性生成）
        preview = cdir / "preview.mp4"
        if not preview.exists():
            try:
                ffmpeg.extract_preview_video(path, preview, duration=cfg.clip.duration)
            except Exception:
                pass

        # 2) 音频（从原视频抽，长度独立于骨架片段）。无音轨则跳过。
        if info["has_audio"]:
            wav = cdir / "audio.wav"
            if not wav.exists():
                adur = cfg.clip.audio_duration if cfg.clip.audio_duration > 0 else None
                ffmpeg.extract_audio(path, wav, start=0.0, duration=adur, sample_rate=cfg.audio.sample_rate)
            afeat = audio.feature_from_audio(
                str(wav), sr=cfg.audio.sample_rate, hop_length=cfg.audio.hop_length,
                match_fps=cfg.audio.match_fps, max_lag_sec=cfg.audio.max_lag_sec,
            )
            fp = audio.fingerprint(str(wav))
            # 音频特征已入库，wav 只留给预览 → 压成 AAC 省空间
            m4a = cdir / "audio.m4a"
            # 0 字节的 m4a 说明上次 to_aac 失败/被中断，也按缺失处理，下次重试
            if not m4a.exists() or m4a.stat().st_size == 0:
                try:
                    ffmpeg.to_aac(wav, m4a, bitrate="96k")
                    if m4a.stat().st_size > 0:
                        wav.unlink(missing_ok=True)
                except Exception:
                    pass
            store.set_audio(
                vid,
                {
                    "chroma": afeat["chroma"],
                    "chroma_full": afeat["chroma_full"],
                    "tempo": np.array(afeat["tempo"]),
                    "duration": np.array(afeat["duration"]),
                    "fps": np.array(afeat["fps"]),
                    "max_lag": np.array(afeat["max_lag"]),
                    "fingerprint": fp if fp is not None else np.zeros((0, 32), dtype=np.uint8),
                },
                tempo=afeat["tempo"],
            )
            # 顺手提取紧凑星座指纹（约 120ms，失败不影响主流程）
            try:
                lm_blob = constellation.extract_video_landmarks(path)
                if lm_blob:
                    store.set_landmark(vid, lm_blob)
            except Exception:
                pass

        # 3) 骨架特征（可选；主流程只做音频时跳过，动作分组时再补）
        if with_pose:
            # 3) 骨架特征
            seq = pose.extract_pose(
                str(clip), cfg.pose.model_file(),
                num_poses=cfg.pose.num_poses,
                analysis_fps=max(cfg.pose.target_fps, 10.0),
                min_detection_confidence=cfg.pose.min_detection_confidence,
                min_presence_confidence=cfg.pose.min_presence_confidence,
                min_tracking_confidence=cfg.pose.min_tracking_confidence,
                smooth_window=cfg.pose.smooth_window,
                landmarker=landmarker,
                ts_offset_ms=ts_offset_ms,
            )
            seq.save(cdir / "pose.npz")
            feat, feat_mirror = features.prepare_features(
                seq.world, seq.visibility, seq.present, seq.fps,
                target_fps=cfg.pose.target_fps, min_visibility=cfg.pose.min_visibility,
            )
            present_ratio = float(seq.present.mean())
            # 要求「大部分时间都有人」，否则宁可不比，避免把零星误检当成动作
            if present_ratio < 0.35 or feat.shape[0] < 30:
                rec.status = "no_pose"
                rec.error = f"人体检测不稳定（present={present_ratio:.0%}, frames={feat.shape[0]}）"
            else:
                store.set_motion(
                    vid,
                    {
                        "feat": feat,
                        "feat_mirror": feat_mirror,
                        "fps": np.array(cfg.pose.target_fps),
                        "present_ratio": np.array(present_ratio),
                        "shots": np.array(seq.shots, dtype=np.float32).reshape(-1, 2),
                    },
                    present_ratio=present_ratio,
                )
                rec.status = "ok"
        else:
            rec.status = "ok"   # 主流程完成（切片+音频），骨架待动作分组时提取
    except Exception as exc:  # 单个失败不拖垮整批
        rec.status = "error"
        rec.error = f"{type(exc).__name__}: {exc}"

    if rec.status == "error":
        try:
            store.set_music_state(vid, 0)
        except Exception:
            pass
    store.set_status(vid, rec.status, rec.error, feature_version=FEATURE_VERSION)
    return rec


def ensure_video_cache(
    row: dict, cfg: AppConfig, with_pose: bool = True, with_clip: bool = True
) -> Path:
    """按需补建某个视频的中间文件（clip / pose / audio），供预览与骨架渲染用。

    不写数据库特征、不改变分组结果，只补磁盘文件；缺失才重建，存在则跳过。
    with_pose=False 时跳过骨架提取；with_clip=False 时跳过 20s 片段裁剪（仅补音频用）。
    源视频不存在时抛 FileNotFoundError。
    """
    src = Path(row["path"])
    if not src.exists():
        raise FileNotFoundError(f"源视频不存在：{src}")
    cdir = Path(row["cache_dir"])
    cdir.mkdir(parents=True, exist_ok=True)

    clip = cdir / "clip.mp4"
    if (with_clip or with_pose) and not clip.exists():
        ffmpeg.cut_clip(
            src, clip, cfg.clip.start, cfg.clip.duration,
            cfg.clip.reencode, max_height=cfg.clip.max_height,
        )

    m4a = cdir / "audio.m4a"
    wav = cdir / "audio.wav"
    if row.get("has_audio") and not m4a.exists() and not wav.exists():
        adur = cfg.clip.audio_duration if cfg.clip.audio_duration > 0 else None
        ffmpeg.extract_audio(src, wav, start=0.0, duration=adur, sample_rate=cfg.audio.sample_rate)
    if (not m4a.exists() or m4a.stat().st_size == 0) and wav.exists():
        try:
            ffmpeg.to_aac(wav, m4a, bitrate="96k")
            if m4a.exists() and m4a.stat().st_size > 0:
                wav.unlink(missing_ok=True)
        except Exception:
            pass

    if with_pose:
        pose_npz = cdir / "pose.npz"
        if not pose_npz.exists():
            # 显式创建 landmarker 并后台关闭，避免 extract_pose 内部 close() 阻塞 ~60s 遥测
            lm = pose.create_landmarker(
                cfg.pose.model_file(),
                num_poses=cfg.pose.num_poses,
                min_detection_confidence=cfg.pose.min_detection_confidence,
                min_presence_confidence=cfg.pose.min_presence_confidence,
                min_tracking_confidence=cfg.pose.min_tracking_confidence,
            )
            try:
                seq = pose.extract_pose(
                    str(clip), cfg.pose.model_file(),
                    num_poses=cfg.pose.num_poses,
                    analysis_fps=max(cfg.pose.target_fps, 10.0),
                    min_detection_confidence=cfg.pose.min_detection_confidence,
                    min_presence_confidence=cfg.pose.min_presence_confidence,
                    min_tracking_confidence=cfg.pose.min_tracking_confidence,
                    smooth_window=cfg.pose.smooth_window,
                    landmarker=lm,
                )
                seq.save(pose_npz)
            finally:
                _close_async(lm)
    return cdir


def _close_async(landmarker) -> None:
    """MediaPipe 的 close() 会等遥测上传（约 60s），放后台线程里，不阻塞流程。"""
    import threading

    def _run():
        try:
            landmarker.close()
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


def _funscript_fields(video_path) -> dict:
    """扫描视频同目录的 funscript，返回要写库的字段。带脚本的顺手做源备份。"""
    try:
        info = funscript.scan(video_path)
    except Exception:
        info = {"count": 0, "axes": []}
    axes = info.get("axes") or []
    if int(info.get("count", 0)) > 0:
        try:
            scripts.ensure_source_backup(video_path)
        except Exception:
            pass
    return {
        "funscript_count": int(info.get("count", 0)),
        "funscript_axes": json.dumps(axes, ensure_ascii=False) if axes else None,
    }


def _ensure_own_active(store, vid: int, has_script: bool) -> None:
    """登记后：带脚本的视频，默认激活自己的源（若还没有激活）。"""
    if not has_script:
        return
    if not store.linked_sources(int(vid)):
        store.set_active_script(int(vid), int(vid))


def scan_funscripts(ids: list[int], cfg: AppConfig) -> dict:
    """手动批量扫描：为指定视频重新关联 funscript。"""
    store = Store(db_path(cfg))
    stats = {"scanned": 0, "with_script": 0, "single": 0, "multi": 0, "none": 0}
    try:
        for vid in ids:
            row = store.get_by_id(int(vid))
            if not row:
                continue
            try:
                info = funscript.scan(Path(row["path"]))
            except Exception:
                info = {"count": 0, "axes": []}
            store.set_funscript(int(vid), info["count"], info["axes"])
            if info["count"] > 0:
                try:
                    scripts.ensure_source_backup(row["path"])
                except Exception:
                    pass
                if not store.linked_sources(int(vid)):
                    store.set_active_script(int(vid), int(vid))
            stats["scanned"] += 1
            if info["count"] <= 0:
                stats["none"] += 1
            elif info["count"] == 1:
                stats["single"] += 1
                stats["with_script"] += 1
            else:
                stats["multi"] += 1
                stats["with_script"] += 1
        return stats
    finally:
        store.close()


_FP_CHUNK = 65536  # 首/中/尾各采样 64KB，单文件仅读 192KB 即可精准判重


def _norm_path_key(p: str | Path) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def file_fingerprint(path: str | Path) -> tuple[int, str] | None:
    """快速文件内容指纹：(file_size, 'size:sha256')。

    读取文件大小 + 首/中/尾各 64KB（小文件全读），几百 MB 视频仅需约 1ms，
    既能精准拦截跨目录完全相同的副本，又不会误杀同名但不同内容/清晰度的视频。
    """
    import hashlib

    try:
        p = Path(path)
        size = p.stat().st_size
        h = hashlib.sha256()
        h.update(str(size).encode("ascii"))
        h.update(b":")
        with p.open("rb") as f:
            if size <= _FP_CHUNK * 3:
                h.update(f.read())
            else:
                h.update(f.read(_FP_CHUNK))
                f.seek((size - _FP_CHUNK) // 2)
                h.update(f.read(_FP_CHUNK))
                f.seek(size - _FP_CHUNK)
                h.update(f.read(_FP_CHUNK))
        return int(size), f"{size}:{h.hexdigest()}"
    except OSError:
        return None


def _backfill_missing_hashes(existing: list[dict], store: Store, progress=None) -> None:
    """首次启用跨目录去重时，一次性为库里已有但缺少 file_hash 的视频补算快速指纹。"""
    import time
    from concurrent.futures import ThreadPoolExecutor

    missing = [r for r in existing if not r.get("file_hash")]
    if not missing:
        return
    total = len(missing)
    if progress:
        progress(0, total, f"建立去重指纹库（首次，共 {total} 个）…", "scanning")

    def _calc(r):
        return r, file_fingerprint(r["path"])

    updates: list[tuple[int, int, str]] = []
    last_rep = time.monotonic()
    n_jobs = min(8, max(1, total))
    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        for i, (r, fp) in enumerate(ex.map(_calc, missing), 1):
            if fp is not None:
                sz, fh = fp
                r["file_size"] = sz
                r["file_hash"] = fh
                updates.append((int(r["id"]), sz, fh))
            now = time.monotonic()
            if progress and (i >= total or now - last_rep >= 0.25):
                last_rep = now
                progress(i, total, f"建立去重指纹库 {i}/{total}", "scanning")
    if updates:
        store.set_file_hashes_batch(updates)


def _probe_and_register(
    new_items: list[tuple[Path, int | None, str | None]],
    cfg: AppConfig,
    store: Store,
    progress=None,
    total: int = 0,
) -> list[int]:
    """并行 ffmpeg.probe + 脚本扫描，串行写库。返回新增视频 id 列表。"""
    from concurrent.futures import ThreadPoolExecutor

    if not new_items:
        return []

    def _probe(item):
        p, sz, fh = item
        try:
            return p, sz, fh, ffmpeg.probe(p), _funscript_fields(p), None
        except Exception as e:
            return p, sz, fh, None, None, e

    n_jobs = min(8, max(1, len(new_items)))
    added_ids: list[int] = []
    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        for i, (p, sz, fh, info, fs, err) in enumerate(ex.map(_probe, new_items)):
            if progress:
                progress(i + 1, total, p.name, "scanning")
            if err is not None or info is None or fs is None:
                continue
            extra = dict(fs)
            if sz is not None:
                extra["file_size"] = sz
            if fh is not None:
                extra["file_hash"] = fh
            vid = store.upsert_video(
                path=str(p), name=p.name, duration=info["duration"],
                width=info["width"], height=info["height"], fps=info["fps"],
                has_audio=int(bool(info["has_audio"])),
                cache_dir=str(_cache_dir(cfg, p)), status="pending",
                **extra,
            )
            _ensure_own_active(store, vid, int(fs["funscript_count"]) > 0)
            added_ids.append(int(vid))
    return added_ids


def _filter_and_register(all_paths: list[Path], cfg: AppConfig, store: Store, progress=None) -> dict:
    """统一扫描判重与登记：
    1) 同文件夹同名（同路径，Windows 大小写不敏感）已存在 → 跳过；
    2) 允许不同路径或不同文件名的同内容视频重复导入，保留各自独立脚本与元数据；
    3) 其余新视频并行计算指纹 + probe 并登记为 pending。
    """
    from concurrent.futures import ThreadPoolExecutor

    stats: dict = {
        "scanned": 0,
        "added": 0,
        "added_ids": [],
        "already": 0,
        "duplicate": 0,
        "duplicate_items": [],
    }
    existing = store.existing_video_index()
    by_path = {_norm_path_key(r["path"]): r for r in existing}

    candidates: list[Path] = []
    seen_norm: set[str] = set()
    for p in all_paths:
        stats["scanned"] += 1
        nk = _norm_path_key(p)
        if nk in seen_norm:
            stats["already"] += 1
            continue
        seen_norm.add(nk)
        if nk in by_path:
            stats["already"] += 1
            continue
        candidates.append(p)

    if not candidates:
        return stats

    if progress:
        progress(0, len(candidates), f"读取新视频指纹（{len(candidates)} 个）…", "scanning")

    def _fp_item(p: Path):
        return p, file_fingerprint(p)

    to_register: list[tuple[Path, int | None, str | None]] = []
    n_jobs = min(8, max(1, len(candidates)))
    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        for p, fp in ex.map(_fp_item, candidates):
            sz, fh = (fp if fp is not None else (None, None))
            to_register.append((p, sz, fh))

    added_ids = _probe_and_register(to_register, cfg, store, progress, len(to_register))
    stats["added"] = len(added_ids)
    stats["added_ids"] = added_ids
    return stats


def _discover(folders: list, cfg: AppConfig, store: Store, progress=None) -> dict:
    """把文件夹里的视频登记为 pending（只登记，不提取）。返回统计。

    progress(i, total, name, stage) 可选：大文件夹扫描时上报进度，避免界面卡死无反馈。
    仅跳过同文件夹同名的已存在文件；允许跨目录或不同文件名的同内容视频重复导入。
    """
    if progress:
        progress(0, 0, "正在遍历文件夹…", "scanning")
    all_paths: list[Path] = []
    for folder in folders:
        all_paths.extend(list_videos(folder))
    return _filter_and_register(all_paths, cfg, store, progress=progress)


def register_folder(folder: str | Path, cfg: AppConfig, progress=None) -> dict:
    """扫描文件夹、把视频登记为待提取任务（不保存文件夹本身）。"""
    store = Store(db_path(cfg))
    try:
        return _discover([str(Path(folder).resolve())], cfg, store, progress=progress)
    finally:
        store.close()


def register_videos(paths: list, cfg: AppConfig, progress=None) -> dict:
    store = Store(db_path(cfg))
    try:
        if progress:
            progress(0, 0, "正在检查文件…", "scanning")
        valid = [Path(p) for p in paths if Path(p).suffix.lower() in VIDEO_EXTS]
        return _filter_and_register(valid, cfg, store, progress=progress)
    finally:
        store.close()


def _worker_count(n: int) -> int:
    """并行度：默认 CPU 一半、最多 8；可用环境变量 DANCECLUSTER_WORKERS 覆盖。

    NVENC 把重编码搬到 GPU 后，CPU 只做解码/音频特征，能支撑更多并行 worker 提速。
    20 核机器默认 8 路。想更省资源或更快，用 DANCECLUSTER_WORKERS 调。
    """
    env = os.environ.get("DANCECLUSTER_WORKERS")
    if env:
        try:
            return max(1, min(int(env), max(1, n)))
        except ValueError:
            pass
    try:
        cpu = os.cpu_count() or 4
    except Exception:
        cpu = 4
    return max(1, min(8, cpu // 2, n))


def process_pending(cfg: AppConfig, progress=None, only_ids: list | None = None, with_pose: bool = True) -> list[Record]:
    """处理待提取（pending/error）的视频；only_ids 指定只处理选中的。

    多个视频时用线程池并行（每个 worker 独立 SQLite 连接 + 独立 PoseLandmarker），
    实测 3 个视频在 10 核上约 1.8x 加速。
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    store = Store(db_path(cfg))
    try:
        store.reset_stale_extracting()
        pending = [
            r for r in store.all_videos()
            if r["status"] in ("pending", "error")
            or (r["status"] in ("ok", "no_pose") and not _is_current_version(r["feature_version"]))
        ]
        if only_ids is not None:
            idset = set(int(x) for x in only_ids)
            pending = [r for r in pending if int(r["id"]) in idset]
    finally:
        store.close()

    total = len(pending)
    records: list[Record] = []
    if total == 0:
        store = Store(db_path(cfg))
        try:
            return [_record_from_row(r) for r in store.all_videos()
                    if r["status"] in ("ok", "no_pose")]
        finally:
            store.close()

    lock = threading.Lock()
    stop = threading.Event()
    done = {"n": 0}

    def _run_chunk(chunk):
        s = Store(db_path(cfg))
        lm = None
        ts = 0.0
        try:
            if with_pose:
                lm = pose.create_landmarker(
                    cfg.pose.model_file(),
                    num_poses=cfg.pose.num_poses,
                    min_detection_confidence=cfg.pose.min_detection_confidence,
                    min_presence_confidence=cfg.pose.min_presence_confidence,
                    min_tracking_confidence=cfg.pose.min_tracking_confidence,
                )
            for row in chunk:
                if stop.is_set():
                    break
                video = Path(row["path"])
                row_id = int(row["id"])
                try:
                    rec = index_video(video, cfg, s, landmarker=lm, ts_offset_ms=ts, with_pose=with_pose, row_id=row_id)
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    try:
                        s.set_music_state(row_id, 0)
                        s.set_status(row_id, "error", err_msg, feature_version=FEATURE_VERSION)
                    except Exception:
                        pass
                    rec = Record(
                        id=row_id, path=str(video), name=video.name, duration=0.0,
                        width=0, height=0, fps=0.0, has_audio=False, cache=str(_cache_dir(cfg, video)),
                        status="error", error=err_msg,
                    )
                ts += (rec.duration + 1.0) * 1000.0
                with lock:
                    records.append(rec)
                    done["n"] += 1
                    n = done["n"]
                try:
                    if progress:
                        progress(n, total, video.name, "extracting")
                except BaseException:
                    stop.set()
                    break
        except Exception:
            pass
        finally:
            if lm is not None:
                _close_async(lm)
            s.close()

    # 并行前一次性预热 NVENC，串行触发驱动级 CUDA 初始化，避免多进程同时冷启动竞争
    ffmpeg.nvenc_warmup()

    workers = _worker_count(total)
    if workers <= 1:
        _run_chunk(pending)
    else:
        chunks = [pending[i::workers] for i in range(workers)]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_run_chunk, [c for c in chunks if c]))

    store = Store(db_path(cfg))
    try:
        done_ids = {r.id for r in records}
        for r in store.all_videos():
            if r["id"] not in done_ids and r["status"] in ("ok", "no_pose"):
                records.append(_record_from_row(r))
    finally:
        store.close()
    records.sort(key=lambda r: r.name.lower())
    return records


def index_all(data_dir: str | Path | list, cfg: AppConfig, progress=None) -> list[Record]:
    """命令行用：扫描文件夹 → 登记 → 处理待提取。"""
    folders = [data_dir] if isinstance(data_dir, (str, Path)) else list(data_dir)
    store = Store(db_path(cfg))
    try:
        store.reset_stale_extracting()
        _discover(folders, cfg, store)
    finally:
        store.close()
    return process_pending(cfg, progress)


# 清空缓存时的额外保险：这些名字/后缀的文件绝不删除（防止误把源码/脚本清掉）
_SOURCE_NAMES = {".git", ".github", ".gitignore", "README.md", "requirements.txt", "dance-cluster.spec"}
_SOURCE_SUFFIXES = {".py", ".pyc", ".pyo", ".ps1", ".bat", ".cmd", ".sh", ".spec"}


def _is_source_item(p: Path) -> bool:
    """看起来是源码/脚本的缓存条目，清空时一律跳过。"""
    return p.name in _SOURCE_NAMES or p.suffix.lower() in _SOURCE_SUFFIXES


def clear_all(cfg: AppConfig) -> None:
    """清空缓存目录下所有数据（数据库 + 每个视频的中间文件 + 缩略图）。保留缓存目录本身。

    安全保护：
      * cache_dir 若指向受保护目录（项目根、其上级，或明显含源码的目录），直接抛
        ValueError 拒绝清空；
      * 即使缓存目录里混入源码/脚本，也按名字/后缀跳过，绝不删除。
    """
    import shutil

    base = assert_safe_cache_dir(cfg.cache_dir)
    if base.exists():
        for item in base.iterdir():
            if _is_source_item(item):
                continue
            try:
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)
            except Exception:
                pass


def all_records(cfg: AppConfig) -> list[Record]:
    """从库里取出全部已索引视频（不限于某个文件夹）。"""
    store = Store(db_path(cfg))
    try:
        return [_record_from_row(r) for r in store.all_videos()]
    finally:
        store.close()


def fold_tempo(t: float) -> float:
    """把 BPM 折到 [70, 140)，消除倍频（60/120）误判。"""
    if t <= 0:
        return 0.0
    while t < 70:
        t *= 2
    while t >= 140:
        t /= 2
    return t


def _tempo_conflict(ta: float, tb: float, tol: float = 0.06) -> bool:
    """BPM 相差超过 tol 视为「加速/减速版」，不参与同组。"""
    fa, fb = fold_tempo(ta), fold_tempo(tb)
    if fa <= 0 or fb <= 0:
        return False
    return abs(fa - fb) / ((fa + fb) / 2) > tol


def _bridge_strong_music_clusters(
    labels: np.ndarray,
    music_sim: np.ndarray,
    audios: list[dict | None],
) -> np.ndarray:
    """在层次聚类后，用高置信度同曲边（Union-Find）合并被平均连接拆开的同曲子簇。"""
    n = len(labels)
    if n < 2:
        return labels
    parent = {int(l): int(l) for l in np.unique(labels)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # 仅检查跨簇且相似度 >= 0.74 的候选边，开销极低（全库仅百余对）
    cand_i, cand_j = np.where(np.triu(music_sim, k=1) >= 0.74)
    for idx in range(len(cand_i)):
        i, j = int(cand_i[idx]), int(cand_j[idx])
        li, lj = find(int(labels[i])), find(int(labels[j]))
        if li == lj:
            continue
        ai, aj = audios[i], audios[j]
        if ai is None or aj is None:
            continue
        if audio.is_strong_bridge(ai, aj):
            union(li, lj)

    # 重排为紧凑的 1..K 标签
    remap: dict[int, int] = {}
    out = np.empty(n, dtype=labels.dtype)
    nxt = 1
    for i in range(n):
        r = find(int(labels[i]))
        if r not in remap:
            remap[r] = nxt
            nxt += 1
        out[i] = remap[r]
    return out


def _compute_music_pairs_for_indices(
    audios: list[dict | None],
    ids: list[int],
    target_indices: list[int],
    store: Store,
    n_jobs: int | None = None,
    progress=None,
) -> dict[tuple[int, int], float]:
    """仅计算涉及 target_indices 的缺失音频对相似度（增量分组用），并批量写入 pair_cache。"""
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    n = len(audios)
    cache = store.get_pairs_all("music")
    tset = set(target_indices)
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for i in target_indices:
        if audios[i] is None:
            continue
        for j in range(n):
            if i == j or audios[j] is None:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            key = (min(ids[a], ids[b]), max(ids[a], ids[b]))
            if key not in cache:
                pairs.append((a, b))

    if pairs:
        total_pairs = len(pairs)
        if progress:
            progress(0, total_pairs, f"比对新增音频 0/{total_pairs}", "grouping")
        workers = n_jobs or min(8, os.cpu_count() or 4)
        chunk_size = max(64, min(512, total_pairs // max(workers * 4, 1) or 1))
        chunks = [pairs[k:k + chunk_size] for k in range(0, total_pairs, chunk_size)]

        def _run_chunk(chunk):
            return [(i, j, audio.music_similarity(audios[i], audios[j])) for i, j in chunk]

        new_pairs: list[tuple[int, int, float]] = []
        done_pairs = 0
        last_report = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_run_chunk, ch) for ch in chunks]
            try:
                for fut in as_completed(futures):
                    res = fut.result()
                    for i, j, v in res:
                        k = (min(ids[i], ids[j]), max(ids[i], ids[j]))
                        cache[k] = v
                        new_pairs.append((ids[i], ids[j], v))
                    done_pairs += len(res)
                    now = time.monotonic()
                    if progress and (done_pairs >= total_pairs or now - last_report >= 0.25):
                        last_report = now
                        progress(done_pairs, total_pairs, f"比对新增音频 {done_pairs}/{total_pairs}", "grouping")
            except BaseException:
                for f in futures:
                    f.cancel()
                raise

        if progress:
            progress(total_pairs, total_pairs, "正在写入相似度缓存…", "grouping")
        store.set_pairs_batch("music", new_pairs)
    return cache


def _group_incremental(
    records: list[Record],
    audios: list[dict | None],
    tempos: np.ndarray,
    cfg: AppConfig,
    store: Store,
    existing_map: dict[int, int],
    progress=None,
) -> Result:
    """增量音频分组：完整保留已有视频的分组（含手动拆分/移动/合并与歌名），仅为新增/未分组视频归组或建新组。"""
    n = len(records)
    ids = [r.id for r in records]
    existing_idx: list[int] = []
    new_idx: list[int] = []
    for i, r in enumerate(records):
        if r.id in existing_map:
            existing_idx.append(i)
        else:
            new_idx.append(i)

    music_labels = np.array([existing_map.get(r.id, 0) for r in records], dtype=np.int32)
    if not new_idx:
        if progress:
            progress(n, n, "已有分组无需变动", "grouping")
        return Result(
            records=records,
            music_sim=np.zeros((0, 0), np.float32),
            music_labels=music_labels,
            dance_dist=np.zeros((0, 0), np.float32),
            dance_labels=np.zeros(n, np.int32),
            tempo=tempos,
            confidence=np.zeros(n, np.float32),
            db_path=str(db_path(cfg)),
        )

    cache = _compute_music_pairs_for_indices(audios, ids, new_idx, store, progress=progress)
    if progress:
        progress(n, n, f"正在为 {len(new_idx)} 个新视频分配音乐分组…", "grouping")

    def _pair_sim(i: int, j: int) -> float:
        if i == j:
            return 1.0
        k = (min(ids[i], ids[j]), max(ids[i], ids[j]))
        return float(cache.get(k, 0.0))

    # 现有分组的成员索引
    groups_existing: dict[int, list[int]] = {}
    for idx in existing_idx:
        gk = existing_map[records[idx].id]
        groups_existing.setdefault(gk, []).append(idx)

    # 轻量星座指纹辅助（仅按组代表建紧凑 CSR 索引，峰值 ~30MB，函数结束立刻释放）：
    # 1) 多曲合集自动拦截（避免把多首不同曲目串烧合并）；
    # 2) Chromaprint 漏检的超长偏移(>30s)/循环重播/强配音同曲补救。
    cs_index = None
    cs_doc_groups: dict[int, int] = {}
    cs_group_names: dict[int, str] = {}
    new_landmarks: dict[int, bytes] = {}
    multi_bgm_updates: list[tuple[int, int, list[dict]]] = []
    multi_bgm_new_idx: set[int] = set()
    try:
        new_ids_audio = [records[i].id for i in new_idx if audios[i] is not None]
        if new_ids_audio and existing_idx:
            new_landmarks = store.get_landmarks_map(new_ids_audio)
            if new_landmarks:
                meta_all = store.list_videos_meta()
                ex_rows = [
                    r for r in meta_all
                    if r["id"] in existing_map and not r.get("is_multi_bgm")
                ]
                rep_rows = constellation.pick_group_representatives(ex_rows, max_per_group=3)
                rep_ids = [int(r["id"]) for r in rep_rows]
                rep_lms = store.get_landmarks_map(rep_ids)
                if rep_lms:
                    cs_index = constellation.CSRIndex.build(rep_lms.items())
                    cs_doc_groups = {int(r["id"]): int(r["music_group"]) for r in rep_rows if int(r["id"]) in rep_lms}
                    cs_group_names = store.group_names("music")
    except Exception:
        cs_index = None

    threshold = float(cfg.match.music_threshold)
    new_assignments: dict[int, int] = {}
    unmatched_audio_idx: list[int] = []
    unmatched_no_audio_idx: list[int] = []

    for i in new_idx:
        ai = audios[i]
        if ai is None:
            unmatched_no_audio_idx.append(i)
            continue
        # 若有星座指纹索引，先做多曲合集检测（同时拿到高置信单曲候选）
        cs_res = None
        if cs_index is not None and records[i].id in new_landmarks:
            qh, qt = constellation.unpack_landmarks(new_landmarks[records[i].id])
            if qh.size >= 16:
                cs_res = constellation.detect_bgm_segments(
                    qh, qt, cs_index, cs_doc_groups, cs_group_names,
                    duration=float(records[i].duration or 0.0),
                    exclude_video_id=records[i].id,
                )
                if cs_res["is_multi_bgm"]:
                    multi_bgm_new_idx.add(i)
                    multi_bgm_updates.append((records[i].id, 1, cs_res["segments"]))
                    unmatched_audio_idx.append(i)
                    continue
        best_choice: tuple[int, float, float, int] | None = None
        best_gkey: int | None = None
        for gkey, members in groups_existing.items():
            sims: list[float] = []
            max_s = 0.0
            has_strong = False
            for j in members:
                if audios[j] is None:
                    continue
                s = _pair_sim(i, j)
                sims.append(s)
                if s > max_s:
                    max_s = s
                if not has_strong and s >= 0.74 and audio.is_strong_bridge(ai, audios[j]):
                    has_strong = True
            if not sims or max_s <= 0.0:
                continue
            avg_s = float(sum(sims) / len(sims))
            if has_strong or avg_s >= threshold:
                cand = (1 if has_strong else 0, avg_s, max_s, -gkey)
                if best_choice is None or cand > best_choice:
                    best_choice = cand
                    best_gkey = gkey
        # Chromaprint 未命中时，用星座指纹高置信兜底（救回 >30s 片头偏移、重播、强配音）
        if best_gkey is None and cs_res is not None and not cs_res["is_multi_bgm"]:
            bv = cs_res["best_votes"]
            sv = max(1, cs_res["second_votes"])
            if (
                cs_res["best_group_key"] is not None
                and bv >= constellation.SINGLE_MATCH_MIN_VOTES
                and (bv / sv) >= constellation.SINGLE_MATCH_MIN_RATIO
            ):
                best_gkey = int(cs_res["best_group_key"])
        if best_gkey is not None:
            new_assignments[i] = best_gkey
        else:
            unmatched_audio_idx.append(i)

    # 立刻释放临时 CSR 索引，保证任务外常驻内存零增长
    cs_index = None
    new_landmarks.clear()

    # 二轮同批强桥接：刚归入旧组的新视频（例如片头过渡版本）反过来桥接同批剩下的未匹配新视频，
    # 避免同批导入中「A 连旧组、B 连 A 但未直连旧组」时 B 被拆成单组。（多曲合集禁止桥接）
    if unmatched_audio_idx and new_assignments:
        changed = True
        while changed and unmatched_audio_idx:
            changed = False
            still_unmatched: list[int] = []
            assigned_items = list(new_assignments.items())
            for i in unmatched_audio_idx:
                if i in multi_bgm_new_idx:
                    still_unmatched.append(i)
                    continue
                ai = audios[i]
                best_s = 0.0
                best_gkey: int | None = None
                for j, gk in assigned_items:
                    aj = audios[j]
                    if aj is None:
                        continue
                    s = _pair_sim(i, j)
                    if s >= 0.74 and s > best_s and audio.is_strong_bridge(ai, aj):
                        best_s = s
                        best_gkey = gk
                if best_gkey is not None:
                    new_assignments[i] = best_gkey
                    changed = True
                else:
                    still_unmatched.append(i)
            unmatched_audio_idx = still_unmatched

    # 分配全新组号（避开 videos 与 groups 表中已有最大组号）
    max_v = store.conn.execute("SELECT COALESCE(MAX(music_group), 0) FROM videos").fetchone()[0]
    max_g = store.conn.execute(
        "SELECT COALESCE(MAX(group_key), 0) FROM groups WHERE group_type = 'music'"
    ).fetchone()[0]
    next_key = max(int(max_v or 0), int(max_g or 0)) + 1

    # 多曲合集各自独立成组，不参与未匹配池互相合并
    if multi_bgm_new_idx:
        normal_unmatched = [i for i in unmatched_audio_idx if i not in multi_bgm_new_idx]
        for i in unmatched_audio_idx:
            if i in multi_bgm_new_idx:
                new_assignments[i] = next_key
                next_key += 1
        unmatched_audio_idx = normal_unmatched

    # 未匹配到现有分组的新视频之间自行聚类，避免同批导入多首同一新歌被拆散
    if len(unmatched_audio_idx) == 1:
        new_assignments[unmatched_audio_idx[0]] = next_key
        next_key += 1
    elif len(unmatched_audio_idx) > 1:
        m = len(unmatched_audio_idx)
        sub_sim = np.eye(m, dtype=np.float32)
        for a_pos in range(m):
            ia = unmatched_audio_idx[a_pos]
            for b_pos in range(a_pos + 1, m):
                ib = unmatched_audio_idx[b_pos]
                sub_sim[a_pos, b_pos] = sub_sim[b_pos, a_pos] = _pair_sim(ia, ib)
        sub_audios = [audios[idx] for idx in unmatched_audio_idx]
        sub_labels = clustering.cluster_from_distances(
            1.0 - sub_sim, threshold=1.0 - threshold
        )
        sub_labels = _bridge_strong_music_clusters(sub_labels, sub_sim, sub_audios)
        remap: dict[int, int] = {}
        for pos, idx in enumerate(unmatched_audio_idx):
            lab = int(sub_labels[pos])
            if lab not in remap:
                remap[lab] = next_key
                next_key += 1
            new_assignments[idx] = remap[lab]

    for idx in unmatched_no_audio_idx:
        new_assignments[idx] = next_key
        next_key += 1

    # 仅写入新增/未分组视频，完全不改动已有视频的分组和组名
    assign_rows = [(records[i].id, gk) for i, gk in new_assignments.items()]
    state_rows = [(records[i].id, 2 if audios[i] is not None else 0) for i in new_idx]
    store.set_music_groups(assign_rows)
    store.set_music_states(state_rows)
    store.ensure_groups("music", sorted(set(new_assignments.values())))
    if multi_bgm_updates:
        store.set_bgm_segments_batch(multi_bgm_updates)

    for i, gk in new_assignments.items():
        music_labels[i] = gk

    return Result(
        records=records,
        music_sim=np.zeros((0, 0), np.float32),
        music_labels=music_labels,
        dance_dist=np.zeros((0, 0), np.float32),
        dance_labels=np.zeros(n, np.int32),
        tempo=tempos,
        confidence=np.zeros(n, np.float32),
        db_path=str(db_path(cfg)),
    )


def group(
    records: list[Record],
    cfg: AppConfig,
    progress=None,
    incremental: bool = False,
) -> Result:
    store = Store(db_path(cfg))
    try:
        if progress:
            progress(0, len(records), f"读取音频特征（{len(records)} 个）…", "grouping")
        flags_by_path = store.audio_flags_by_path()
        need_ids: list[int] = []
        rec_info: list[tuple[int, bool] | None] = []
        for r in records:
            info = flags_by_path.get(r.path)
            rec_info.append(info)
            if info and info[1]:
                need_ids.append(info[0])
        af_map = store.audio_features_bulk(need_ids)
        audios = [
            af_map.get(info[0], {}) if (info and info[1]) else None
            for info in rec_info
        ]

        # 老缓存没有指纹 → 从 audio.wav 现场补算
        for i, r in enumerate(records):
            a = audios[i]
            if a is None:
                continue
            fp = a.get("fingerprint")
            if fp is None or (hasattr(fp, "shape") and fp.shape[0] == 0):
                wav = Path(r.cache) / "audio.wav"
                if wav.exists():
                    a["fingerprint"] = audio.fingerprint(str(wav))
        tempos = np.array(
            [float(a["tempo"]) if a else 0.0 for a in audios], dtype=np.float32
        )

        # 增量模式：若库中已有已分组视频，则只对未分组的新视频归组，绝不打乱/覆盖已有分组与手动拆分
        if incremental:
            existing_map = {
                int(r["id"]): int(r["music_group"])
                for r in store.conn.execute(
                    "SELECT id, music_group FROM videos WHERE music_group IS NOT NULL"
                ).fetchall()
            }
            if existing_map:
                return _group_incremental(
                    records, audios, tempos, cfg, store, existing_map, progress=progress
                )

        ids = [r.id for r in records]
        music_sim = _music_matrix(audios, ids, store, progress=progress)
        if progress:
            progress(len(records), len(records), "正在聚类并保存分组结果…", "grouping")
        # 重聚类前先快照「视频 -> 已命名旧组名」，防止新组号重新编号导致歌名串位
        old_renamed_map = store.snapshot_renamed_video_groups("music")
        music_labels = clustering.cluster_from_distances(
            1.0 - music_sim, threshold=1.0 - cfg.match.music_threshold
        )
        music_labels = _bridge_strong_music_clusters(music_labels, music_sim, audios)
        assignments = [(records[i].id, int(music_labels[i])) for i in range(len(records))]
        store.set_music_groups(assignments)
        store.set_music_states([(records[i].id, 2 if audios[i] is not None else 0) for i in range(len(records))])
        store.restore_renamed_groups("music", old_renamed_map, assignments)
        return Result(
            records=records,
            music_sim=music_sim,
            music_labels=music_labels,
            dance_dist=np.zeros((0, 0), np.float32),
            dance_labels=np.zeros(len(records), np.int32),
            tempo=tempos,
            confidence=np.zeros(len(records), np.float32),
            db_path=str(db_path(cfg)),
        )
    finally:
        store.close()


def _ensure_pose_and_motion(row: dict, cfg: AppConfig, store: Store) -> bool:
    """确保某个视频的骨架 + 动作特征都存在（动作分组前调用）。"""
    vid = int(row["id"])
    cdir = Path(row["cache_dir"])
    pose_npz = cdir / "pose.npz"
    if not pose_npz.exists():
        ensure_video_cache(row, cfg)
    fresh = store.get_by_id(vid)
    if fresh is None:
        return False
    if fresh.get("motion_npz"):
        return True
    if not pose_npz.exists():
        return False
    seq = pose.PoseSequence.load(pose_npz)
    feat, feat_mirror = features.prepare_features(
        seq.world, seq.visibility, seq.present, seq.fps,
        target_fps=cfg.pose.target_fps, min_visibility=cfg.pose.min_visibility,
    )
    present_ratio = float(seq.present.mean())
    if present_ratio < 0.35 or feat.shape[0] < 30:
        store.set_status(vid, "no_pose", f"人体检测不稳定（present={present_ratio:.0%}）")
        return False
    store.set_motion(
        vid,
        {
            "feat": feat,
            "feat_mirror": feat_mirror,
            "fps": np.array(cfg.pose.target_fps),
            "present_ratio": np.array(present_ratio),
            "shots": np.array(seq.shots, dtype=np.float32).reshape(-1, 2),
        },
        present_ratio=present_ratio,
    )
    return True


def submit_dance_group(ids: list[int], cfg: AppConfig, progress=None) -> dict:
    """手动提交动作分组：提骨架 → 与「已有动作组」比对 → 归组/新建组。"""
    store = Store(db_path(cfg))
    try:
        submitted = []
        for vid in ids:
            row = store.get_by_id(int(vid))
            if row and row["status"] in ("ok", "no_pose"):
                submitted.append(row)
        if not submitted:
            return {"ok": False, "error": "没有主流程已完成的视频"}
        sub_ids = {int(r["id"]) for r in submitted}

        # 1) 确保骨架
        total = len(submitted)
        for i, row in enumerate(submitted):
            if progress:
                progress(i, total, row["name"], "动作分组·提取骨架")
            try:
                store.set_dance_state(int(row["id"]), 1)
            except Exception:
                pass
            try:
                _ensure_pose_and_motion(row, cfg, store)
            except Exception:
                try:
                    store.set_dance_state(int(row["id"]), 0)
                except Exception:
                    pass

        sub_rows = [store.get_by_id(int(r["id"])) for r in submitted]
        sub_rows = [r for r in sub_rows if r]
        if not sub_rows:
            return {"ok": False, "error": "没有可处理的视频"}
        sub_motions = [store.motion_features(r) if r.get("motion_npz") else {} for r in sub_rows]
        sub_music = [int(r["music_group"]) if r["music_group"] is not None else 0 for r in sub_rows]
        sub_tempos = [float(r["tempo"] or 0) for r in sub_rows]

        # 2) 已有动作组（参考集）：已分组 + 有动作特征 + 不在本次提交里
        all_rows = store.all_videos()
        # 参考集：所有已分组的（含本次提交里已分组的，使其能匹配回自己的组）
        ref = [r for r in all_rows
               if int(r["dance_grouped"] or 0) == 1
               and r.get("motion_npz")]
        ref_motions = [store.motion_features(r) for r in ref]
        ref_music = [int(r["music_group"]) if r["music_group"] is not None else 0 for r in ref]
        ref_tempos = [float(r["tempo"] or 0) for r in ref]
        ref_groups = [int(r["dance_group"]) for r in ref]

        threshold = float(cfg.match.dance_threshold)
        assigned: list[int | None] = [None] * len(sub_rows)

        # 3) 与已有组比对（同音乐组 + BPM 不冲突）
        if progress:
            progress(total, total, "", "动作分组·比对已有组")
        for i, m in enumerate(sub_motions):
            if "feat" not in m:
                continue
            best_d, best_g = float("inf"), None
            for j, rm in enumerate(ref_motions):
                if "feat" not in rm or ref_music[j] != sub_music[i]:
                    continue
                if _tempo_conflict(sub_tempos[i], ref_tempos[j]):
                    continue
                cached = store.get_pair(int(sub_rows[i]["id"]), int(ref[j]["id"]), "dance")
                if cached is not None:
                    d = cached
                else:
                    d = dtw.distance(
                        m["feat"], rm["feat"], rm["feat_mirror"],
                        window_ratio=cfg.match.dtw_window_ratio,
                        mirror_invariant=cfg.match.mirror_invariant,
                    )
                    store.set_pair(int(sub_rows[i]["id"]), int(ref[j]["id"]), "dance", float(d))
                if d < best_d:
                    best_d, best_g = d, ref_groups[j]
            if best_g is not None and best_d <= threshold:
                assigned[i] = best_g

        # 4) 没匹配上的：在提交集合内（同音乐组）聚类，分配新组号
        max_group = max((int(r["dance_group"]) for r in all_rows if r["dance_group"] is not None), default=0)
        unmatched = [i for i in range(len(sub_rows))
                     if assigned[i] is None and "feat" in sub_motions[i]]
        if unmatched:
            u_motions = [sub_motions[i] for i in unmatched]
            u_music = np.array([sub_music[i] for i in unmatched], dtype=np.int32)
            u_ids = [int(sub_rows[i]["id"]) for i in unmatched]
            u_tempos = np.array([sub_tempos[i] for i in unmatched], dtype=np.float32)
            D = _dance_matrix(u_motions, u_tempos, u_music, u_ids, cfg, store)
            labels = _cluster_per_group(D, u_music, threshold)
            remap: dict[int, int] = {}
            next_g = max_group + 1
            for k, i in enumerate(unmatched):
                lab = int(labels[k])
                if lab <= 0:
                    continue
                if lab not in remap:
                    remap[lab] = next_g
                    next_g += 1
                assigned[i] = remap[lab]

        # 5) 写回
        assignments = []
        for i, row in enumerate(sub_rows):
            g = assigned[i]
            assignments.append((int(row["id"]), g, 1.0 if g is not None else 0.0, 1 if g is not None else 0))
        store.set_dance_groups(assignments)
        for i, row in enumerate(sub_rows):
            try:
                store.set_dance_state(int(row["id"]), 2 if assigned[i] is not None else 0)
            except Exception:
                pass
        store.ensure_groups("dance", set(int(a[1]) for a in assignments if a[1] is not None))
        store.prune_groups("dance")
        grouped = sum(1 for a in assigned if a is not None)
        return {"ok": True, "total": len(sub_rows), "grouped": grouped,
                "matched": sum(1 for i in range(len(assigned)) if assigned[i] is not None and i not in unmatched)}
    finally:
        store.close()


def _music_matrix(
    audios: list[dict | None],
    ids: list[int],
    store: Store,
    n_jobs: int | None = None,
    progress=None,
) -> np.ndarray:
    """音乐相似度矩阵：带 pair_cache 缓存 + 分块线程并行 + 实时进度/取消支持。"""
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    n = len(audios)
    sim = np.eye(n, dtype=np.float32)
    cache = store.get_pairs_all("music")  # 一次读全部，避免 N^2 次单查
    pairs = []
    for i in range(n):
        if audios[i] is None:
            continue
        for j in range(i + 1, n):
            if audios[j] is None:
                continue
            key = (min(ids[i], ids[j]), max(ids[i], ids[j]))
            if key in cache:
                sim[i, j] = sim[j, i] = cache[key]
            else:
                pairs.append((i, j))

    if pairs:
        total_pairs = len(pairs)
        if progress:
            progress(0, total_pairs, f"比对音频 0/{total_pairs}", "grouping")

        workers = n_jobs or min(8, os.cpu_count() or 4)
        # 按块派发，减少线程池调度开销并便于平滑上报进度和响应取消
        chunk_size = max(128, min(1024, total_pairs // max(workers * 4, 1) or 1))
        chunks = [pairs[k:k + chunk_size] for k in range(0, total_pairs, chunk_size)]

        def _run_chunk(chunk):
            return [(i, j, audio.music_similarity(audios[i], audios[j])) for i, j in chunk]

        new_pairs: list[tuple[int, int, float]] = []
        done_pairs = 0
        last_report = time.monotonic()

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_run_chunk, ch) for ch in chunks]
            try:
                for fut in as_completed(futures):
                    res = fut.result()
                    for i, j, v in res:
                        sim[i, j] = sim[j, i] = v
                        new_pairs.append((ids[i], ids[j], v))
                    done_pairs += len(res)
                    now = time.monotonic()
                    if progress and (done_pairs >= total_pairs or now - last_report >= 0.25):
                        last_report = now
                        progress(done_pairs, total_pairs, f"比对音频 {done_pairs}/{total_pairs}", "grouping")
            except BaseException:
                for f in futures:
                    f.cancel()
                raise

        if progress:
            progress(total_pairs, total_pairs, "正在写入相似度缓存…", "grouping")
        store.set_pairs_batch("music", new_pairs)  # 批量写
    return sim


def _dance_matrix(
    motions: list[dict],
    tempos: np.ndarray,
    music_labels: np.ndarray,
    ids: list[int],
    cfg: AppConfig,
    store: Store,
    n_jobs: int | None = None,
) -> np.ndarray:
    """动作 DTW 距离矩阵：带 pair_cache 缓存 + joblib 线程并行。"""
    from joblib import Parallel, delayed

    n = len(motions)
    D = np.full((n, n), np.inf, dtype=np.float32)
    np.fill_diagonal(D, 0.0)
    pairs = []
    for i in range(n):
        if "feat" not in motions[i]:
            continue
        for j in range(i + 1, n):
            if music_labels[i] != music_labels[j]:
                continue  # 只在同一首 BGM 内比动作
            if "feat" not in motions[j]:
                continue
            if _tempo_conflict(tempos[i], tempos[j]):
                continue
            v = store.get_pair(ids[i], ids[j], "dance")
            if v is not None:
                D[i, j] = D[j, i] = v
            else:
                pairs.append((i, j))

    if pairs:
        def _c(ij):
            i, j = ij
            d = dtw.distance(
                motions[i]["feat"], motions[j]["feat"], motions[j]["feat_mirror"],
                window_ratio=cfg.match.dtw_window_ratio,
                mirror_invariant=cfg.match.mirror_invariant,
            )
            return i, j, d

        results = Parallel(n_jobs=n_jobs or min(4, os.cpu_count() or 4), prefer="threads")(
            delayed(_c)(p) for p in pairs
        )
        for i, j, d in results:
            D[i, j] = D[j, i] = d
            store.set_pair(ids[i], ids[j], "dance", float(d))
    return D


def _cluster_per_group(D: np.ndarray, music_labels: np.ndarray, threshold: float) -> np.ndarray:
    labels = np.zeros(len(D), dtype=int)
    next_id = 1
    for grp in clustering.order_groups(music_labels):
        idx = np.array(grp)
        sub = D[np.ix_(idx, idx)]
        # 缺失（inf）的对先当作“最远”，让层次聚类能跑
        sub = np.where(np.isfinite(sub), sub, 1e3)
        local = clustering.cluster_from_distances(sub, threshold=threshold)
        labels[idx] = local + next_id - 1
        next_id += int(local.max())
    return labels


def _confidence(D: np.ndarray, dance_labels: np.ndarray) -> np.ndarray:
    """组内距离越近、离最近的外组越远，置信度越高。"""
    Df = np.where(np.isfinite(D), D, 1e3)
    return clustering.confidence(Df, dance_labels)


def export(result: Result, out_dir: str | Path, copy_files: bool = False) -> Path:
    """输出 CSV + 按分组建目录（默认硬链接，跨盘自动退化为复制）。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    lines = ["文件,音乐组,动作组,置信度,BPM,状态"]
    for i, r in enumerate(result.records):
        lines.append(
            f'"{r.name}",M{result.music_labels[i]},D{result.dance_labels[i]},'
            f'{result.confidence[i]:.2f},{result.tempo[i]:.1f},{r.status}'
        )
    (out / "分组结果.csv").write_text("\n".join(lines), encoding="utf-8")

    # 把 SQLite 数据库也拷一份到输出目录，数据和结果一起走
    if result.db_path and Path(result.db_path).exists():
        shutil.copy2(result.db_path, out / "分组数据.db")

    for i, r in enumerate(result.records):
        target = out / f"M{result.music_labels[i]}" / f"D{result.dance_labels[i]}"
        target.mkdir(parents=True, exist_ok=True)
        src, dst = Path(r.path), target / r.name
        if dst.exists():
            continue
        if copy_files:
            shutil.copy2(src, dst)
        else:
            try:
                dst.hardlink_to(src)
            except OSError:
                shutil.copy2(src, dst)
    return out


def backfill_constellation(
    cfg: AppConfig,
    only_ids: list[int] | None = None,
    detect_multi: bool = True,
    progress=None,
) -> dict:
    """后台补提星座指纹并执行全库/指定视频多曲合集检测（不改动任何现有音乐分组）。"""
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    store = Store(db_path(cfg))
    try:
        if only_ids:
            meta_map = store.get_meta_by_ids(only_ids)
            existing_lms = store.get_landmarks_map(list(meta_map.keys()))
            missing = [
                r for vid, r in meta_map.items()
                if r.get("has_audio") and vid not in existing_lms
            ]
        else:
            missing = store.list_ids_missing_landmarks()

        extracted = 0
        failed = 0
        total_ext = len(missing)
        if total_ext > 0:
            if progress:
                progress(0, total_ext, f"提取星座指纹 0/{total_ext}", "extracting")
            workers = min(8, max(2, (os.cpu_count() or 4) // 2))
            batch: list[tuple[int, bytes | None]] = []
            last_report = time.monotonic()

            def _extract_one(row: dict) -> tuple[int, bytes | None]:
                p = Path(row["path"])
                if not p.is_file():
                    return int(row["id"]), None
                return int(row["id"]), constellation.extract_video_landmarks(p)

            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_extract_one, r): r for r in missing}
                done = 0
                try:
                    for fut in as_completed(futs):
                        vid, blob = fut.result()
                        done += 1
                        if blob:
                            batch.append((vid, blob))
                            extracted += 1
                        else:
                            failed += 1
                        if len(batch) >= 32:
                            store.set_landmarks_batch(batch)
                            batch.clear()
                        now = time.monotonic()
                        if progress and (done >= total_ext or now - last_report >= 0.25):
                            last_report = now
                            progress(done, total_ext, f"提取星座指纹 {done}/{total_ext}", "extracting")
                except BaseException:
                    for f in futs:
                        f.cancel()
                    if batch:
                        store.set_landmarks_batch(batch)
                    raise
            if batch:
                store.set_landmarks_batch(batch)

        multi_count = 0
        scanned = 0
        index_mb = 0.0
        if detect_multi:
            all_meta = store.list_videos_meta()
            # 用各组代表构建轻量 CSR 索引（排除已知超长多曲合集，按每组最多 3 个代表 ≈ 33MB 峰值）
            rep_candidates = [
                r for r in all_meta
                if r.get("music_group") is not None
                and r.get("has_audio")
                and r.get("status") in ("ok", "no_pose")
                and not r.get("is_multi_bgm")
            ]
            rep_rows = constellation.pick_group_representatives(rep_candidates, max_per_group=3)
            rep_ids = [int(r["id"]) for r in rep_rows]
            rep_lms = store.get_landmarks_map(rep_ids)
            if rep_lms:
                if progress:
                    progress(0, 1, f"构建紧凑倒排索引（{len(rep_lms)} 个组代表）…", "grouping")
                cs_index = constellation.CSRIndex.build(rep_lms.items())
                index_mb = round(cs_index.memory_mb, 1)
                doc_groups = {int(r["id"]): int(r["music_group"]) for r in rep_rows if int(r["id"]) in rep_lms}
                group_names = store.group_names("music")

                if only_ids:
                    targets = [r for r in all_meta if int(r["id"]) in set(only_ids)]
                else:
                    targets = [
                        r for r in all_meta
                        if r.get("has_audio") and r.get("status") in ("ok", "no_pose")
                    ]
                total_t = len(targets)
                updates: list[tuple[int, int, list[dict]]] = []
                last_report = time.monotonic()
                # 分批读 landmark_blob，保持内存极低
                for s0 in range(0, total_t, 64):
                    chunk = targets[s0 : s0 + 64]
                    c_lms = store.get_landmarks_map([int(r["id"]) for r in chunk])
                    for r in chunk:
                        vid = int(r["id"])
                        blob = c_lms.get(vid)
                        scanned += 1
                        if not blob:
                            continue
                        qh, qt = constellation.unpack_landmarks(blob)
                        if qh.size < 16:
                            continue
                        res = constellation.detect_bgm_segments(
                            qh, qt, cs_index, doc_groups, group_names,
                            duration=float(r.get("duration") or 0.0),
                            exclude_video_id=vid,
                        )
                        is_m = 1 if res["is_multi_bgm"] else 0
                        segs = res["segments"] if is_m else []
                        if is_m:
                            multi_count += 1
                        # 仅在状态发生变化或明确重扫指定视频时写库
                        prev_m = int(r.get("is_multi_bgm") or 0)
                        prev_s = r.get("bgm_segments") or ""
                        new_s = json.dumps(segs, ensure_ascii=False) if segs else ""
                        if only_ids or is_m != prev_m or new_s != prev_s:
                            updates.append((vid, is_m, segs))
                    now = time.monotonic()
                    if progress and (scanned >= total_t or now - last_report >= 0.25):
                        last_report = now
                        progress(scanned, total_t, f"检测多曲合集 {scanned}/{total_t}（发现 {multi_count} 个）", "grouping")
                if progress:
                    progress(total_t, total_t, f"写入 {len(updates)} 条多曲标注…", "finalizing")
                if updates:
                    store.set_bgm_segments_batch(updates)
                # 显式释放索引
                del cs_index

        stats = store.constellation_stats()
        return {
            "extracted": extracted,
            "failed": failed,
            "scanned": scanned,
            "multi_bgm_found": multi_count,
            "index_mb": index_mb,
            "stats": stats,
        }
    finally:
        store.close()


def detect_single_video_bgm_segments(cfg: AppConfig, video_id: int) -> dict:
    """即时检测单个视频的多曲分段（按需构建组代表 CSR 索引，约 150ms，用完即释放）。"""
    store = Store(db_path(cfg))
    try:
        row = store.get_meta_by_id(int(video_id))
        if not row:
            return {"ok": False, "error": "视频不存在"}
        blob = store.get_landmark(int(video_id))
        if not blob:
            p = Path(row["path"])
            if not p.is_file():
                return {"ok": False, "error": "视频文件不存在"}
            blob = constellation.extract_video_landmarks(p)
            if not blob:
                return {"ok": False, "error": "无法提取音频星座指纹（可能无音轨）"}
            store.set_landmark(int(video_id), blob)

        all_meta = store.list_videos_meta()
        rep_candidates = [
            r for r in all_meta
            if r.get("music_group") is not None
            and int(r["id"]) != int(video_id)
            and r.get("has_audio")
            and r.get("status") in ("ok", "no_pose")
            and not r.get("is_multi_bgm")
        ]
        rep_rows = constellation.pick_group_representatives(rep_candidates, max_per_group=3)
        rep_lms = store.get_landmarks_map([int(r["id"]) for r in rep_rows])
        if not rep_lms:
            return {
                "ok": True,
                "video_id": int(video_id),
                "is_multi_bgm": False,
                "segments": [],
                "hint": "曲库尚未构建星座指纹，请先运行「星座索引 / 多曲检测」",
            }
        cs_index = constellation.CSRIndex.build(rep_lms.items())
        doc_groups = {int(r["id"]): int(r["music_group"]) for r in rep_rows if int(r["id"]) in rep_lms}
        group_names = store.group_names("music")
        qh, qt = constellation.unpack_landmarks(blob)
        res = constellation.detect_bgm_segments(
            qh, qt, cs_index, doc_groups, group_names,
            duration=float(row.get("duration") or 0.0),
            exclude_video_id=int(video_id),
        )
        del cs_index
        is_m = 1 if res["is_multi_bgm"] else 0
        segs = res["segments"]
        store.set_bgm_segments_batch([(int(video_id), is_m, segs if is_m else [])])
        return {
            "ok": True,
            "video_id": int(video_id),
            "is_multi_bgm": bool(is_m),
            "segments": segs,
            "indexed_groups": len(set(doc_groups.values())),
        }
    finally:
        store.close()
