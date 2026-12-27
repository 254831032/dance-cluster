"""本地 Shazam 式频谱星座峰值倒排索引（Constellation Peak Landmark Hashing）。

设计目标：
- 纯 NumPy + SciPy + 现有 ffmpeg，零额外模型/外部依赖、打包体积 +0 MB；
- 生产级 CSR 紧凑倒排表（uint16 doc_idx + uint16 time = 4 字节/条），
  平时常驻内存 +0 MB，仅在分组/多曲检测任务运行期间按需构建（~33~83 MB 峰值），用完即释放；
- 彻底无视任意片头/中间剪辑偏移与局部重播，强抗人声/配音叠加；
- 原生支持「多首 BGM 合集」检测，并输出每首命中曲目的精确建议时间范围 [start_sec, end_sec]。
"""

from __future__ import annotations

import os
import struct
import subprocess
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.ndimage import maximum_filter

from . import ffmpeg as dc_ffmpeg

try:
    from numba import njit as _njit
except Exception:
    _njit = None

SR = 11025
N_FFT = 1024
HOP = 256
FPS = SR / HOP  # ~43.06640625 帧/秒
F_MIN = 10      # ~108 Hz（避开低频轰鸣）
F_MAX = 266     # ~2864 Hz（256 bins = 8 bits，覆盖鼓点/贝斯/主旋律/人声）
PEAKS_PER_SEC = 15
FANOUT = 4
DT_MIN = 3      # ~0.07s
DT_MAX = 65     # ~1.51s
DF_MAX = 63     # ±63 bins ≈ ±678 Hz
HASH_BITS = 22
HASH_SPACE = 1 << HASH_BITS  # 4,194,304 哈希桶
MAX_AUDIO_SEC = 1500.0       # uint16 帧索引上限 65535 / 43.066 ≈ 1521s（覆盖 25 分钟合集）

# 匹配判定阈值（全库 315 样本/194 组实测：同曲中位数 ~900+ 票，不同曲噪音 ≤ 10~15 票）
SINGLE_MATCH_MIN_VOTES = 50
SINGLE_MATCH_MIN_RATIO = 2.5   # 最高组票数须明显高于次高组，防止模糊误并
MULTI_SEG_MIN_VOTES = 100      # 合集内单段曲目最低对齐票数（滤掉结尾 8~12s 通用音效 40~75 票误判）
MULTI_SEG_MIN_SPAN_SEC = 18.0  # 单段有效跨度至少 18 秒（彻底避开结尾短音效/片尾语音）
MULTI_SEG_MIN_SNR = 3.0        # 对齐峰值相对背景散落票数的信噪比
MULTI_DOMINANT_MAX_RATIO = 0.82  # 若主歌单段已覆盖全片 >= 82%，视为带片头/片尾的单曲而非多曲合集

_MAGIC = b"DCLM01"
_NO_WIN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_HANN = np.hanning(N_FFT).astype(np.float32)


def decode_pcm(path: str | Path, max_sec: float = MAX_AUDIO_SEC) -> np.ndarray | None:
    """用 ffmpeg 解码 11025Hz 单声道 float32 PCM（~100ms/视频）。"""
    exe = dc_ffmpeg.find_binary("ffmpeg") if hasattr(dc_ffmpeg, "find_binary") else "ffmpeg"
    cmd = [str(exe), "-v", "error"]
    if max_sec and max_sec > 0:
        cmd += ["-t", f"{min(float(max_sec), MAX_AUDIO_SEC):.2f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=90, creationflags=_NO_WIN)
        if out.returncode != 0 or len(out.stdout) < SR * 2:
            return None
        return np.frombuffer(out.stdout, dtype=np.int16).astype(np.float32) * (1.0 / 32768.0)
    except Exception:
        return None


if _njit is not None:
    @_njit(cache=True)
    def _pair_peaks_numba(pt: np.ndarray, pf: np.ndarray, fanout: int, dt_min: int, dt_max: int, df_max: int):
        n_p = pt.size
        cap = n_p * fanout
        out_h = np.empty(cap, dtype=np.uint32)
        out_t = np.empty(cap, dtype=np.uint16)
        cnt = 0
        for i in range(n_p):
            t1 = int(pt[i])
            if t1 > 65535:
                break
            f1 = int(pf[i])
            paired = 0
            for j in range(i + 1, n_p):
                dt = int(pt[j]) - t1
                if dt < dt_min:
                    continue
                if dt > dt_max:
                    break
                df = int(pf[j]) - f1
                if -df_max <= df <= df_max:
                    h = ((f1 & 0xFF) << 14) | (((df + 64) & 0x7F) << 7) | (dt & 0x7F)
                    out_h[cnt] = np.uint32(h)
                    out_t[cnt] = np.uint16(t1)
                    cnt += 1
                    paired += 1
                    if paired >= fanout:
                        break
        return out_h[:cnt], out_t[:cnt]
else:
    _pair_peaks_numba = None


def extract_landmarks(y: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """从 11025Hz 单声道音频提取星座哈希对 (hashes: uint32[K], times: uint16[K])。"""
    if y is None or y.size < N_FFT * 4:
        return np.empty(0, np.uint32), np.empty(0, np.uint16)
    n_frames = 1 + (y.size - N_FFT) // HOP
    if n_frames < 16:
        return np.empty(0, np.uint32), np.empty(0, np.uint16)
    if n_frames > 65535:
        n_frames = 65535

    # 分块做 STFT 降低长视频瞬时内存（每块 ~4096 帧 ≈ 95 秒，仅 ~16MB）
    chunk_frames = 4096
    spec_chunks = []
    for s0 in range(0, n_frames, chunk_frames):
        s1 = min(n_frames, s0 + chunk_frames)
        cnt = s1 - s0
        sub = y[s0 * HOP : s0 * HOP + (cnt - 1) * HOP + N_FFT]
        strides = (sub.strides[0] * HOP, sub.strides[0])
        frames = np.lib.stride_tricks.as_strided(sub, shape=(cnt, N_FFT), strides=strides)
        sp = np.abs(np.fft.rfft(frames * _HANN, axis=1))[:, F_MIN:F_MAX]
        spec_chunks.append(np.log1p(sp * 100.0).astype(np.float32))
    log_s = np.concatenate(spec_chunks, axis=0) if len(spec_chunks) > 1 else spec_chunks[0]

    frame_max = log_s.max(axis=1)
    global_med = float(np.median(frame_max))
    min_amp = max(0.8, global_med * 0.45)

    local_max = maximum_filter(log_s, size=(17, 17), mode="constant")
    is_peak = (log_s == local_max) & (log_s > min_amp)

    ts, fs = np.nonzero(is_peak)
    if ts.size < 8:
        return np.empty(0, np.uint32), np.empty(0, np.uint16)
    amps = log_s[ts, fs]

    # 每秒最多保留 PEAKS_PER_SEC 个最强峰值，保证稀疏均匀且抗静音干扰
    sec_bin = ts // int(round(FPS))
    order = np.lexsort((-amps, sec_bin))
    sb_s = sec_bin[order]
    _, start_idx, counts = np.unique(sb_s, return_index=True, return_counts=True)
    kept_parts = [order[st : st + min(PEAKS_PER_SEC, int(cnt))] for st, cnt in zip(start_idx, counts)]
    kept = np.concatenate(kept_parts)

    t_ord = np.lexsort((fs[kept], ts[kept]))
    pt = ts[kept][t_ord].astype(np.int32)
    pf = fs[kept][t_ord].astype(np.int32)

    if _pair_peaks_numba is not None:
        return _pair_peaks_numba(pt, pf, FANOUT, DT_MIN, DT_MAX, DF_MAX)

    n_p = pt.size
    h_list: list[int] = []
    t_list: list[int] = []
    for i in range(n_p):
        t1 = int(pt[i])
        if t1 > 65535:
            break
        f1 = int(pf[i])
        paired = 0
        for j in range(i + 1, n_p):
            dt = int(pt[j]) - t1
            if dt < DT_MIN:
                continue
            if dt > DT_MAX:
                break
            df = int(pf[j]) - f1
            if -DF_MAX <= df <= DF_MAX:
                h_list.append(((f1 & 0xFF) << 14) | (((df + 64) & 0x7F) << 7) | (dt & 0x7F))
                t_list.append(t1)
                paired += 1
                if paired >= FANOUT:
                    break
    if not h_list:
        return np.empty(0, np.uint32), np.empty(0, np.uint16)
    return np.array(h_list, dtype=np.uint32), np.array(t_list, dtype=np.uint16)


def extract_video_landmarks(path: str | Path, max_sec: float = MAX_AUDIO_SEC) -> bytes | None:
    """一步从视频提取并压缩星座指纹 BLOB。失败或无音轨返回 None。"""
    y = decode_pcm(path, max_sec=max_sec)
    if y is None:
        return None
    h, t = extract_landmarks(y)
    if h.size < 16:
        return None
    return pack_landmarks(h, t)


def pack_landmarks(hashes: np.ndarray, times: np.ndarray) -> bytes:
    """紧凑 zlib 压缩打包：(magic + count + uint32[K] + uint16[K])，约 35~45KB/视频。"""
    h = np.ascontiguousarray(hashes, dtype=np.uint32)
    t = np.ascontiguousarray(times, dtype=np.uint16)
    n = int(min(h.size, t.size))
    header = _MAGIC + struct.pack("<I", n)
    raw = h[:n].tobytes() + t[:n].tobytes()
    return header + zlib.compress(raw, level=1)


def unpack_landmarks(blob: bytes | None) -> tuple[np.ndarray, np.ndarray]:
    """解包星座指纹 BLOB -> (hashes: uint32[K], times: uint16[K])。"""
    if not blob or len(blob) < 12 or not blob[:6] == _MAGIC:
        return np.empty(0, np.uint32), np.empty(0, np.uint16)
    (n,) = struct.unpack("<I", blob[6:10])
    if n <= 0:
        return np.empty(0, np.uint32), np.empty(0, np.uint16)
    try:
        raw = zlib.decompress(blob[10:])
        split = n * 4
        if len(raw) < split + n * 2:
            return np.empty(0, np.uint32), np.empty(0, np.uint16)
        h = np.frombuffer(raw, dtype=np.uint32, count=n, offset=0).copy()
        t = np.frombuffer(raw, dtype=np.uint16, count=n, offset=split).copy()
        return h, t
    except Exception:
        return np.empty(0, np.uint32), np.empty(0, np.uint16)


if _njit is not None:
    @_njit(cache=True)
    def _collect_hits_numba(
        qh: np.ndarray,
        qt: np.ndarray,
        offsets: np.ndarray,
        doc_idx: np.ndarray,
        doc_times: np.ndarray,
        exclude_idx: int,
        max_posting: int,
    ):
        """遍历查询哈希，在紧凑 CSR 表中收集所有命中 (doc, delta_bin, tq)。"""
        # 第一遍统计总命中数，精确分配紧凑数组，零 Python 对象开销
        total = 0
        nq = qh.size
        for i in range(nq):
            hv = int(qh[i])
            s = int(offsets[hv])
            e = int(offsets[hv + 1])
            cnt = e - s
            if 0 < cnt <= max_posting:
                total += cnt
        out_doc = np.empty(total, dtype=np.uint16)
        out_bin = np.empty(total, dtype=np.int32)
        out_tq = np.empty(total, dtype=np.uint16)
        pos = 0
        for i in range(nq):
            hv = int(qh[i])
            s = int(offsets[hv])
            e = int(offsets[hv + 1])
            cnt = e - s
            if cnt <= 0 or cnt > max_posting:
                continue
            tq = int(qt[i])
            for k in range(s, e):
                d = int(doc_idx[k])
                if d == exclude_idx:
                    continue
                td = int(doc_times[k])
                out_doc[pos] = np.uint16(d)
                out_bin[pos] = (td - tq) >> 1
                out_tq[pos] = np.uint16(tq)
                pos += 1
        return out_doc[:pos], out_bin[:pos], out_tq[:pos]
else:
    _collect_hits_numba = None


class CSRIndex:
    """紧凑型 NumPy CSR 倒排索引（4 字节/posting + 16.8 MB 桶偏移表）。"""

    def __init__(
        self,
        doc_ids: list[int],
        offsets: np.ndarray,
        doc_idx: np.ndarray,
        doc_times: np.ndarray,
    ):
        self.doc_ids = doc_ids
        self.id_to_idx = {vid: i for i, vid in enumerate(doc_ids)}
        self.offsets = offsets
        self.doc_idx = doc_idx
        self.doc_times = doc_times

    @property
    def n_docs(self) -> int:
        return len(self.doc_ids)

    @property
    def n_postings(self) -> int:
        return int(self.doc_idx.size)

    @property
    def memory_mb(self) -> float:
        return (self.offsets.nbytes + self.doc_idx.nbytes + self.doc_times.nbytes) / (1024 * 1024)

    @classmethod
    def build(cls, items: Iterable[tuple[int, bytes]]) -> "CSRIndex":
        """从 (video_id, landmark_blob) 迭代构建 CSR 倒排表。"""
        doc_ids: list[int] = []
        counts = np.zeros(HASH_SPACE, dtype=np.uint32)
        decoded: list[tuple[np.ndarray, np.ndarray]] = []
        for vid, blob in items:
            if len(doc_ids) >= 65534:
                break
            h, t = unpack_landmarks(blob)
            if h.size < 16:
                continue
            doc_ids.append(int(vid))
            decoded.append((h, t))
            np.add.at(counts, h, 1)

        offsets = np.zeros(HASH_SPACE + 1, dtype=np.uint32)
        np.cumsum(counts, out=offsets[1:])
        total = int(offsets[-1])
        doc_idx = np.empty(total, dtype=np.uint16)
        doc_times = np.empty(total, dtype=np.uint16)
        if total > 0:
            cursor = offsets[:-1].copy()
            for i, (h, t) in enumerate(decoded):
                # 同一视频内可能有重复哈希，需保证安全写入：用 argsort 或逐项回填
                # 按 h 排序后可用切片/顺序游标（若 Numba 可用直接循环极快）
                if _fill_csr_numba is not None:
                    _fill_csr_numba(h, t, np.uint16(i), cursor, doc_idx, doc_times)
                else:
                    for hv, tv in zip(h.tolist(), t.tolist()):
                        p = int(cursor[hv])
                        doc_idx[p] = i
                        doc_times[p] = tv
                        cursor[hv] = p + 1
        decoded.clear()
        return cls(doc_ids, offsets, doc_idx, doc_times)

    def query(
        self,
        qh: np.ndarray,
        qt: np.ndarray,
        exclude_video_id: int = -1,
        max_posting: int = 80,
        top_k: int = 12,
        min_votes: int = 20,
    ) -> list[dict]:
        """查询与 (qh, qt) 最匹配的文档，返回精确票数、时间偏移和匹配时间区间。"""
        if qh.size == 0 or self.n_docs == 0 or self.n_postings == 0:
            return []
        ex_idx = self.id_to_idx.get(exclude_video_id, -1)

        if _collect_hits_numba is not None:
            hit_doc, hit_bin, hit_tq = _collect_hits_numba(
                qh, qt, self.offsets, self.doc_idx, self.doc_times, ex_idx, max_posting
            )
        else:
            d_parts, b_parts, t_parts = [], [], []
            for hv, tq in zip(qh.tolist(), qt.tolist()):
                s = int(self.offsets[hv])
                e = int(self.offsets[hv + 1])
                if e <= s or (e - s) > max_posting:
                    continue
                ds = self.doc_idx[s:e]
                ts = self.doc_times[s:e]
                if ex_idx >= 0:
                    m = ds != ex_idx
                    ds, ts = ds[m], ts[m]
                if ds.size:
                    d_parts.append(ds)
                    b_parts.append((ts.astype(np.int32) - tq) >> 1)
                    t_parts.append(np.full(ds.size, tq, dtype=np.uint16))
            if not d_parts:
                return []
            hit_doc = np.concatenate(d_parts)
            hit_bin = np.concatenate(b_parts)
            hit_tq = np.concatenate(t_parts)

        if hit_doc.size == 0:
            return []

        # 按 (doc, delta_bin) 联合排序（delta_bin 加 0x80000000 偏置以保持有符号升序），
        # 一次性统计所有文档的直方图主峰
        keys = (hit_doc.astype(np.int64) << 32) | ((hit_bin.astype(np.int64) + 0x80000000) & 0xFFFFFFFF)
        order = np.argsort(keys, kind="mergesort")
        s_doc = hit_doc[order]
        s_bin = hit_bin[order]
        s_tq = hit_tq[order]

        # 先按文档切分
        doc_edges = np.flatnonzero(np.diff(s_doc)) + 1
        starts = np.concatenate(([0], doc_edges))
        ends = np.concatenate((doc_edges, [s_doc.size]))

        results: list[dict] = []
        for ds0, ds1 in zip(starts, ends):
            n_hits = int(ds1 - ds0)
            if n_hits < min_votes:
                continue
            d_id = self.doc_ids[int(s_doc[ds0])]
            bins = s_bin[ds0:ds1]
            tqs = s_tq[ds0:ds1]
            # 统计 bin 频次（bins 已经升序）
            uniq_b, b_idx, b_cnt = np.unique(bins, return_index=True, return_counts=True)
            best_pos = int(np.argmax(b_cnt))
            best_b = int(uniq_b[best_pos])
            peak_v = int(b_cnt[best_pos])

            # 合并相邻 ±1 bin（±46ms 容差，总宽 ~140ms）
            lo_b = best_b - 1
            hi_b = best_b + 1
            # 利用 bins 有序快速定位 [lo_b, hi_b]
            i0 = int(np.searchsorted(bins, lo_b, side="left"))
            i1 = int(np.searchsorted(bins, hi_b, side="right"))
            aligned_v = i1 - i0
            if aligned_v < min_votes:
                continue

            # 信噪比：主峰票数 vs 非峰值散落均值（或次高非相邻峰）
            bg_hits = max(1, n_hits - aligned_v)
            bg_bins = max(1, int(uniq_b.size) - 3)
            bg_mean = bg_hits / bg_bins
            snr = float(aligned_v / max(bg_mean, 1.0))

            # 从对齐命中的 query 时间戳提取紧凑主段 [start_sec, end_sec]
            span_start, span_end = _dense_time_span(tqs[i0:i1])
            offset_sec = float((best_b * 2) / FPS)

            results.append({
                "video_id": d_id,
                "votes": int(aligned_v),
                "peak": int(peak_v),
                "snr": round(snr, 2),
                "offset_sec": round(offset_sec, 2),
                "start_sec": round(span_start, 2),
                "end_sec": round(span_end, 2),
            })

        results.sort(key=lambda r: (r["votes"], r["snr"]), reverse=True)
        return results[:top_k]


if _njit is not None:
    @_njit(cache=True)
    def _fill_csr_numba(
        h: np.ndarray,
        t: np.ndarray,
        d_idx: np.uint16,
        cursor: np.ndarray,
        doc_idx: np.ndarray,
        doc_times: np.ndarray,
    ):
        for i in range(h.size):
            hv = int(h[i])
            p = int(cursor[hv])
            doc_idx[p] = d_idx
            doc_times[p] = t[i]
            cursor[hv] = np.uint32(p + 1)
else:
    _fill_csr_numba = None


def _dense_time_span(tq_frames: np.ndarray, max_gap_sec: float = 8.0) -> tuple[float, float]:
    """从对齐命中的帧时间里提取最密集连续时间段 [start_sec, end_sec]，过滤零星杂散误撞点。"""
    if tq_frames.size == 0:
        return 0.0, 0.0
    secs = np.sort(tq_frames.astype(np.float32) / FPS)
    if secs.size < 4:
        return float(secs[0]), float(secs[-1])

    # 按 max_gap_sec 切分成连续活跃片段，取命中点最多的一段（避免远处 1~2 个杂点拉长范围）
    gaps = np.flatnonzero(np.diff(secs) > max_gap_sec) + 1
    seg_starts = np.concatenate(([0], gaps))
    seg_ends = np.concatenate((gaps, [secs.size]))
    best_seg = int(np.argmax(seg_ends - seg_starts))
    main = secs[seg_starts[best_seg] : seg_ends[best_seg]]
    if main.size < 4:
        return float(main[0]), float(main[-1])
    t_lo = float(np.percentile(main, 1))
    t_hi = float(np.percentile(main, 99))
    return max(0.0, t_lo), max(t_lo, t_hi)


def _overlap_ratio(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    shorter = max(1e-6, min(a1 - a0, b1 - b0))
    return inter / shorter


def detect_bgm_segments(
    qh: np.ndarray,
    qt: np.ndarray,
    index: CSRIndex,
    doc_groups: dict[int, int],
    group_names: dict[int, str],
    duration: float = 0.0,
    exclude_video_id: int = -1,
    min_votes: int = MULTI_SEG_MIN_VOTES,
) -> dict:
    """分析单条视频命中的所有曲目分组与建议时间区间，并判定是否为多曲合集。

    返回：
      {
        "is_multi_bgm": bool,
        "segments": [
          {"group_key": int, "group_name": str, "start_sec": float, "end_sec": float,
           "votes": int, "offset_sec": float, "ref_video_id": int}, ...
        ],
        "best_group_key": int | None,
        "best_votes": int,
        "second_votes": int,
      }
    """
    hits = index.query(
        qh, qt,
        exclude_video_id=exclude_video_id,
        top_k=40,
        min_votes=max(20, min_votes // 2),
    )
    if not hits:
        return {
            "is_multi_bgm": False,
            "segments": [],
            "best_group_key": None,
            "best_votes": 0,
            "second_votes": 0,
        }

    # 按 group_key 聚合，每组取票数最高的代表命中
    by_group: dict[int, dict] = {}
    for h in hits:
        gk = doc_groups.get(h["video_id"])
        if gk is None:
            continue
        prev = by_group.get(gk)
        if prev is None or h["votes"] > prev["votes"]:
            by_group[gk] = h

    if not by_group:
        return {
            "is_multi_bgm": False,
            "segments": [],
            "best_group_key": None,
            "best_votes": 0,
            "second_votes": 0,
        }

    ranked_groups = sorted(by_group.items(), key=lambda kv: (kv[1]["votes"], kv[1]["snr"]), reverse=True)
    best_gk, best_h = ranked_groups[0]
    second_v = ranked_groups[1][1]["votes"] if len(ranked_groups) > 1 else 0

    # 筛选高质量、互不重叠的曲目区间（用于多曲合集检测与剪辑定位建议）
    accepted: list[dict] = []
    for gk, h in ranked_groups:
        if h["votes"] < min_votes or h["snr"] < MULTI_SEG_MIN_SNR:
            continue
        s0 = float(h["start_sec"])
        s1 = float(h["end_sec"])
        if duration > 0:
            s0 = max(0.0, min(s0, duration))
            s1 = max(s0, min(s1, duration))
        if (s1 - s0) < MULTI_SEG_MIN_SPAN_SEC:
            continue
        # 与已采纳的高票段重叠 < 40% 才算独立曲目段（防同曲双组或局部和声重叠误判多曲）
        if any(_overlap_ratio(s0, s1, x["start_sec"], x["end_sec"]) >= 0.40 for x in accepted):
            continue
        accepted.append({
            "group_key": int(gk),
            "group_name": str(group_names.get(gk) or f"音乐组 #{gk}"),
            "start_sec": round(s0, 1),
            "end_sec": round(s1, 1),
            "votes": int(h["votes"]),
            "offset_sec": round(float(h["offset_sec"]), 2),
            "ref_video_id": int(h["video_id"]),
        })

    accepted.sort(key=lambda x: x["start_sec"])
    max_span = max((x["end_sec"] - x["start_sec"] for x in accepted), default=0.0)
    is_single_with_outro = duration > 0 and (max_span / duration) >= MULTI_DOMINANT_MAX_RATIO
    is_multi = len(accepted) >= 2 and not is_single_with_outro
    return {
        "is_multi_bgm": is_multi,
        "segments": accepted if is_multi else [],
        "best_group_key": int(best_gk),
        "best_votes": int(best_h["votes"]),
        "second_votes": int(second_v),
    }


def pick_group_representatives(
    rows: list[dict],
    max_per_group: int = 3,
) -> list[dict]:
    """每个非多曲音乐分组挑选最多 max_per_group 个代表视频（短/中/长覆盖）构建轻量 CSR 索引。"""
    by_g: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        gk = r.get("music_group")
        if gk is None or r.get("is_multi_bgm"):
            continue
        by_g[int(gk)].append(r)
    picked: list[dict] = []
    for gk, ms in by_g.items():
        ms_s = sorted(ms, key=lambda x: float(x.get("duration") or 0.0))
        if len(ms_s) <= max_per_group:
            picked.extend(ms_s)
        else:
            # 取最长、中位、较短（跳过过短 <30s 片段），覆盖完整曲目与不同剪辑起点
            valid = [m for m in ms_s if float(m.get("duration") or 0.0) >= 30.0] or ms_s
            idxs = sorted({0, len(valid) // 2, len(valid) - 1})
            for idx in idxs[:max_per_group]:
                picked.append(valid[idx])
    return picked
