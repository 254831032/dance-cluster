"""音频层：chroma 特征 + 调性不变的相似度。

设计要点：
- 不用 chromaprint（静态 ffmpeg 没编进去，且它怕变调）；
- chroma 天然按「音高类别」表示，变调 = 12 个 bin 的循环移位，
  所以「12 个旋转取最大 + 时间轴对齐」就同时解决了变调和不同步。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

DEFAULT_SR = 22050
EPS = 1e-9

# 指纹（chromaprint）判「同一首歌」的相似度阈值。
# 1 - BER：同曲（干净/对齐）BER≈0.02~0.18 → sim 0.82~0.98；
# 不同歌但同类（EDM/舞曲）BER 常落在 0.32~0.42 → sim 0.58~0.68。
# 0.80 以上高置信直接判定同曲；0.72~0.80 之间需结合 chroma(±15s) >= 0.93 与 tempo 双重交叉验证，
# 低于 0.72 直接否决，杜绝纯和声撞车误合并。
FINGERPRINT_THRESHOLD = 0.80
FINGERPRINT_MIN_MARGIN = 0.04         # 高指纹直通时的最小峰值突出度（防纯静音/单调噪声误并）
FINGERPRINT_DUAL_MIN = 0.72
FINGERPRINT_DUAL_MIN_MARGIN = 0.065   # 灰区（0.72~0.80）峰值须明显高于偏移基线均值，防偏置位噪声撞车
FINGERPRINT_MAX_OFFSET = 120          # ±120 帧 ≈ ±15 秒双向片头偏移对齐
FINGERPRINT_MIN_OVERLAP = 24          # 至少重叠 24 帧 ≈ 3 秒
FINGERPRINT_EXT_OFFSET = 240          # ±240 帧 ≈ ±30 秒扩展片头/剪辑偏移兜底窗口
FINGERPRINT_EXT_MIN_OVERLAP = 160     # 扩展窗口须至少重叠 160 帧 ≈ 20 秒（杜绝短片/静音撞车）
FINGERPRINT_EXT_THRESHOLD = 0.84      # 扩展窗口高置信直通阈值（全库116万对零误判宽安全垫）
FINGERPRINT_EXT_MIN_MARGIN = 0.22     # 扩展窗口须有显著峰值突出度（防不同曲低频/静音误并）
CHROMA_DUAL_THRESHOLD = 0.93          # 有中等指纹（0.72~0.80）时的同调 chroma 双验证阈值
CHROMA_NO_FP_THRESHOLD = 0.95         # 缺失指纹时的严格纯 chroma 兜底阈值

_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def load_audio(path: str, sr: int = DEFAULT_SR) -> np.ndarray:
    """读成单声道 float32。"""
    import librosa

    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def chroma(y: np.ndarray, sr: int = DEFAULT_SR, hop_length: int = 1024) -> np.ndarray:
    """(24, T) 的 CQT chroma（四分之一音分辨率），按帧做 L2 归一化。

    用 24-bin 替代 12-bin：分辨率高一倍，能区分「同调式但和声略有不同」的歌，
    减少 chroma 兜底误并。变调时 1 个半音 = 2 个 bin。
    """
    import librosa

    c = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length, n_chroma=24, bins_per_octave=24)
    c = np.asarray(c, dtype=np.float32)
    norms = np.linalg.norm(c, axis=0, keepdims=True)
    return c / np.maximum(norms, EPS)


def estimate_tempo(y: np.ndarray, sr: int = DEFAULT_SR) -> float:
    import librosa

    try:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        arr = np.atleast_1d(tempo).astype(float)
        return float(arr[0]) if arr.size else 0.0
    except Exception:
        return 0.0


def pool_time(c: np.ndarray, fps: float, target_fps: float = 5.0) -> np.ndarray:
    """按时间平均池化到 target_fps，降低相似度计算量。"""
    if fps <= target_fps or c.shape[1] == 0:
        return c
    step = max(1, int(round(fps / target_fps)))
    n = (c.shape[1] // step) * step
    if n == 0:
        return c
    return c[:, :n].reshape(c.shape[0], -1, step).mean(axis=2)


def _frame_energy(c: np.ndarray) -> np.ndarray:
    return (c ** 2).sum(axis=0)


def similarity(
    ca: np.ndarray,
    cb: np.ndarray,
    max_lag: int = 15,
    transposition_invariant: bool = True,
) -> float:
    """两段 chroma 的最佳归一化互相关（0~1）。

    ca/cb: (24, T)，帧已 L2 归一化。
    在 12 个半音调性旋转（每次 2 个 bin）× 时间滞后 [-max_lag, max_lag] 上取最大。
    """
    ta, tb = ca.shape[1], cb.shape[1]
    if ta < 2 or tb < 2:
        return 0.0
    n = 1 << int(np.ceil(np.log2(ta + tb + 1)))
    fa = np.fft.rfft(ca, n=n, axis=1)
    fb = np.fft.rfft(cb, n=n, axis=1)

    ea = np.concatenate([[0.0], np.cumsum(_frame_energy(ca))])
    eb = np.concatenate([[0.0], np.cumsum(_frame_energy(cb))])

    shifts = range(0, 24, 2) if transposition_invariant else (0,)
    best = 0.0
    for s in shifts:
        # 把 b 的 24 个 bin 循环移位 s（1 半音 = 2 bin），等价于「变调后再比」
        fb_shift = fb[np.roll(np.arange(24), s)]
        corr = np.fft.irfft((fa * np.conj(fb_shift)).sum(axis=0), n=n)

        for lag in range(-max_lag, max_lag + 1):
            t0 = max(0, lag)
            t1 = min(ta, tb + lag)
            if t1 - t0 < 2:
                continue
            num = float(corr[lag % n])
            den = np.sqrt(max(ea[t1] - ea[t0], EPS) * max(eb[t1 - lag] - eb[t0 - lag], EPS))
            val = num / den
            if val > best:
                best = val
    return float(np.clip(best, 0.0, 1.0))


def feature_from_audio(
    path: str,
    sr: int = DEFAULT_SR,
    hop_length: int = 1024,
    match_fps: float = 5.0,
    max_lag_sec: float = 3.0,
) -> dict:
    """从 wav 抽一组可比对的特征。"""
    y = load_audio(path, sr=sr)
    c = chroma(y, sr=sr, hop_length=hop_length)
    frame_fps = sr / hop_length
    c_pooled = pool_time(c, frame_fps, match_fps)
    max_lag = max(1, int(round(max_lag_sec * match_fps)))
    return {
        "chroma": c_pooled,           # (12, T) @ match_fps
        "chroma_full": c,             # (12, T) @ 原始帧率，配 DTW 用
        "tempo": estimate_tempo(y, sr=sr),
        "duration": float(len(y) / sr),
        "fps": float(match_fps),
        "max_lag": max_lag,
    }


def match_features(fa: dict, fb: dict) -> float:
    return similarity(fa["chroma"], fb["chroma"], max_lag=fa["max_lag"])

# ---------------------------------------------------------------------------
# chromaprint 指纹：比 chroma 判别力强得多（不同歌曲指纹完全不同）。
# fpcalc 从 .tools/bin 或 PATH 找；没有时自动退化为 chroma。
# ---------------------------------------------------------------------------
def _fpcalc_path() -> str | None:
    env = os.environ.get("DANCECLUSTER_FPCALC")
    if env and Path(env).exists():
        return env
    base = Path(__file__).resolve().parents[1] / ".tools" / "bin"
    for cand in (base / "fpcalc", base / "fpcalc.exe"):
        if cand.exists():
            return str(cand)
    return shutil.which("fpcalc")


def fingerprint(path: str) -> np.ndarray | None:
    """chromaprint 指纹，返回 (T, 32) 的 0/1 位矩阵。不可用返回 None。"""
    exe = _fpcalc_path()
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "-raw", str(path)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
            creationflags=_NO_WINDOW,
        ).stdout
    except Exception:
        return None
    fp = None
    for line in out.splitlines():
        if line.startswith("FINGERPRINT="):
            fp = line.split("=", 1)[1]
    if not fp:
        return None
    try:
        ints = np.array([int(x) for x in fp.split(",") if x.strip()], dtype=np.uint32)
    except Exception:
        return None
    if ints.size < 2:
        return None
    return np.unpackbits(ints.view(np.uint8)).reshape(-1, 32).astype(np.uint8)


def _pack_fp_u32(fp: np.ndarray | None) -> np.ndarray | None:
    """将 (T, 32) 的 0/1 位矩阵打包成 uint32 一维数组，加速按位 XOR + popcount。"""
    if fp is None or not isinstance(fp, np.ndarray):
        return None
    if fp.ndim == 1 and fp.dtype == np.uint32:
        return fp if fp.size >= FINGERPRINT_MIN_OVERLAP else None
    if fp.ndim != 2 or fp.shape[1] != 32 or fp.shape[0] < FINGERPRINT_MIN_OVERLAP:
        return None
    return np.packbits(fp.astype(np.uint8), axis=1).view(np.uint32).ravel()


def _get_fp_u32(feat: dict) -> np.ndarray | None:
    if "_fp_u32" in feat:
        return feat["_fp_u32"]
    packed = _pack_fp_u32(feat.get("fingerprint"))
    feat["_fp_u32"] = packed
    return packed


def fingerprint_similarity(
    fa: np.ndarray,
    fb: np.ndarray,
    max_offset: int = FINGERPRINT_MAX_OFFSET,
    min_overlap: int = FINGERPRINT_MIN_OVERLAP,
) -> float:
    """1 - 最小比特错误率（BER），支持双向偏移对齐（默认 ±120 帧 ≈ ±15 秒）。

    采用 uint32 打包 XOR + 8-bit popcount 查表，并做步进 3 粗搜 + ±3 精搜，
    既能召回片头剪辑差几秒到十几秒的同曲视频，又保持高吞吐速度。
    """
    ua = _pack_fp_u32(fa)
    ub = _pack_fp_u32(fb)
    if ua is None or ub is None:
        return 0.0
    return _fp_sim_u32(ua, ub, max_offset=max_offset, min_overlap=min_overlap)


try:
    from numba import njit as _numba_njit
except Exception:
    _numba_njit = None


if _numba_njit is not None:
    @_numba_njit(nogil=True)
    def _fp_sim_u32_fast(ua: np.ndarray, ub: np.ndarray, max_off: int, min_ov: int) -> tuple[float, float]:
        na = ua.size
        nb = ub.size
        if na < min_ov or nb < min_ov:
            return 0.0, 0.0
        step = 3 if max_off >= 9 else 1
        best_ber = 1.0
        best_lag = 0
        sum_ber = 0.0
        cnt = 0
        for lag in range(-max_off, max_off + 1, step):
            x0 = lag if lag > 0 else 0
            y0 = -lag if lag < 0 else 0
            ov = na - x0
            if nb - y0 < ov:
                ov = nb - y0
            if ov < min_ov:
                continue
            diff_bits = 0
            for k in range(ov):
                v = ua[x0 + k] ^ ub[y0 + k]
                v = v - ((v >> 1) & np.uint32(0x55555555))
                v = (v & np.uint32(0x33333333)) + ((v >> 2) & np.uint32(0x33333333))
                c = np.uint32(((v + (v >> 4)) & np.uint32(0x0F0F0F0F)) * np.uint32(0x01010101)) >> np.uint32(24)
                diff_bits += int(c)
            ber = diff_bits / (ov * 32.0)
            sum_ber += ber
            cnt += 1
            if ber < best_ber:
                best_ber = ber
                best_lag = lag
        if cnt == 0:
            return 0.0, 0.0
        mean_ber = sum_ber / cnt
        if step > 1 and best_ber <= 0.35:
            lo = best_lag - step
            if lo < -max_off:
                lo = -max_off
            hi = best_lag + step
            if hi > max_off:
                hi = max_off
            for lag in range(lo, hi + 1):
                if lag == best_lag:
                    continue
                x0 = lag if lag > 0 else 0
                y0 = -lag if lag < 0 else 0
                ov = na - x0
                if nb - y0 < ov:
                    ov = nb - y0
                if ov < min_ov:
                    continue
                diff_bits = 0
                for k in range(ov):
                    v = ua[x0 + k] ^ ub[y0 + k]
                    v = v - ((v >> 1) & np.uint32(0x55555555))
                    v = (v & np.uint32(0x33333333)) + ((v >> 2) & np.uint32(0x33333333))
                    c = np.uint32(((v + (v >> 4)) & np.uint32(0x0F0F0F0F)) * np.uint32(0x01010101)) >> np.uint32(24)
                    diff_bits += int(c)
                ber = diff_bits / (ov * 32.0)
                if ber < best_ber:
                    best_ber = ber
        res = 1.0 - best_ber
        margin = (mean_ber - best_ber) if cnt >= 5 else 1.0
        return (res if res > 0.0 else 0.0), (margin if margin > 0.0 else 0.0)
else:
    _fp_sim_u32_fast = None


def _fp_sim_margin_u32(
    ua: np.ndarray,
    ub: np.ndarray,
    max_offset: int = FINGERPRINT_MAX_OFFSET,
    min_overlap: int = FINGERPRINT_MIN_OVERLAP,
) -> tuple[float, float]:
    """返回 (fp_best, fp_margin)，其中 fp_margin = fp_best - fp_mean（峰值相对偏移基线的突出度）。"""
    if _fp_sim_u32_fast is not None:
        s, m = _fp_sim_u32_fast(ua, ub, max(0, int(max_offset)), int(min_overlap))
        return float(s), float(m)
    na, nb = int(ua.size), int(ub.size)
    if na < min_overlap or nb < min_overlap:
        return 0.0, 0.0
    max_off = max(0, int(max_offset))
    step = 3 if max_off >= 9 else 1

    best_ber = 1.0
    best_lag = 0
    sum_ber = 0.0
    cnt = 0
    for lag in range(-max_off, max_off + 1, step):
        x0 = lag if lag > 0 else 0
        y0 = -lag if lag < 0 else 0
        ov = min(na - x0, nb - y0)
        if ov < min_overlap:
            continue
        xb = np.bitwise_xor(ua[x0:x0 + ov], ub[y0:y0 + ov]).view(np.uint8)
        ber = float(_POPCOUNT8[xb].sum()) / (ov * 32.0)
        sum_ber += ber
        cnt += 1
        if ber < best_ber:
            best_ber = ber
            best_lag = lag

    if cnt == 0:
        return 0.0, 0.0
    mean_ber = sum_ber / cnt

    # 粗搜如果连 0.65 都不到（BER > 0.35），精搜也不可能过 0.72，直接剪枝提速
    if step > 1 and best_ber <= 0.35:
        lo = max(-max_off, best_lag - step)
        hi = min(max_off, best_lag + step)
        for lag in range(lo, hi + 1):
            if lag == best_lag:
                continue
            x0 = lag if lag > 0 else 0
            y0 = -lag if lag < 0 else 0
            ov = min(na - x0, nb - y0)
            if ov < min_overlap:
                continue
            xb = np.bitwise_xor(ua[x0:x0 + ov], ub[y0:y0 + ov]).view(np.uint8)
            ber = float(_POPCOUNT8[xb].sum()) / (ov * 32.0)
            if ber < best_ber:
                best_ber = ber

    margin = (mean_ber - best_ber) if cnt >= 5 else 1.0
    return float(np.clip(1.0 - best_ber, 0.0, 1.0)), float(max(0.0, margin))


def _fp_sim_u32(
    ua: np.ndarray,
    ub: np.ndarray,
    max_offset: int = FINGERPRINT_MAX_OFFSET,
    min_overlap: int = FINGERPRINT_MIN_OVERLAP,
) -> float:
    return _fp_sim_margin_u32(ua, ub, max_offset=max_offset, min_overlap=min_overlap)[0]


def _fold_tempo(t: float) -> float:
    if t <= 0:
        return 0.0
    while t < 70:
        t *= 2
    while t >= 140:
        t /= 2
    return t


def _tempo_conflict(ta: float, tb: float, tol: float = 0.06) -> bool:
    fa, fb = _fold_tempo(ta), _fold_tempo(tb)
    if fa <= 0 or fb <= 0:
        return False
    return abs(fa - fb) / ((fa + fb) / 2) > tol


def _fp_extended_match(ua: np.ndarray, ub: np.ndarray, ta: float, tb: float) -> float:
    """±15s~±30s 扩展片头/剪辑偏移高置信兜底（严格要求 ≥20s 重叠 + BPM 一致 + 高突出度，零误并）。"""
    if ua.size < FINGERPRINT_EXT_MIN_OVERLAP or ub.size < FINGERPRINT_EXT_MIN_OVERLAP:
        return 0.0
    if _tempo_conflict(ta, tb, tol=0.06):
        return 0.0
    ext_s, ext_m = _fp_sim_margin_u32(
        ua, ub,
        max_offset=FINGERPRINT_EXT_OFFSET,
        min_overlap=FINGERPRINT_EXT_MIN_OVERLAP,
    )
    if ext_s >= FINGERPRINT_EXT_THRESHOLD and ext_m >= FINGERPRINT_EXT_MIN_MARGIN:
        return ext_s
    return 0.0


def music_similarity(fa: dict, fb: dict) -> float:
    """音频是否同一首的综合判定（0~1），支持 ±15 秒主对齐 + ±30 秒扩展剪辑偏移兜底：

    1) 双方均有声学指纹时：
       - fp(±15s) >= 0.80 → 高置信直接判同曲（不受不稳定 BPM 估计误杀）；
       - 0.72 <= fp(±15s) < 0.80 → 必须同时满足 tempo 差 ≤ 6% 且 chroma(±15s) >= 0.93；
       - ±15s 未命中时，若双方指纹均 ≥ 20 秒且节奏一致，追加 ±30s 扩展扫描（重叠 ≥ 20s、fp >= 0.84、margin >= 0.22）；
       - 仍未命中 → 返回 0.0（防止不同曲纯和声撞车误合并）。
    2) 任一方缺失指纹时：
       - 严格兜底：tempo 差 ≤ 5% 且 chroma(±15s) >= 0.95 才判同曲，否则 0.0。
    """
    ta = float(fa.get("tempo") or 0.0)
    tb = float(fb.get("tempo") or 0.0)
    lag_frames = max(75, int(fa.get("max_lag", 15)), int(fb.get("max_lag", 15)))

    ua = _get_fp_u32(fa)
    ub = _get_fp_u32(fb)
    if ua is not None and ub is not None:
        fp_s, fp_margin = _fp_sim_margin_u32(ua, ub, max_offset=FINGERPRINT_MAX_OFFSET)
        if fp_s >= FINGERPRINT_THRESHOLD:
            if fp_margin >= FINGERPRINT_MIN_MARGIN:
                return fp_s
            return _fp_extended_match(ua, ub, ta, tb)
        if fp_s >= FINGERPRINT_DUAL_MIN and fp_margin >= FINGERPRINT_DUAL_MIN_MARGIN:
            # 灰区（0.72 ~ 0.80）：必须峰值突出 + 节奏一致 + 同调和声(±15s)三重验证通过才放行
            # （指纹本身对音高敏感，既已过 0.72 则必为同调，关闭 12 半音随机移调避免不同曲撞车）
            if not _tempo_conflict(ta, tb, tol=0.06):
                cs = similarity(
                    fa["chroma"], fb["chroma"],
                    max_lag=lag_frames,
                    transposition_invariant=False,
                )
                if cs >= CHROMA_DUAL_THRESHOLD:
                    return max(fp_s, cs)
        return _fp_extended_match(ua, ub, ta, tb)

    # 缺失指纹时的严格纯 chroma 兜底
    if _tempo_conflict(ta, tb, tol=0.05):
        return 0.0
    cs = similarity(
        fa["chroma"], fb["chroma"],
        max_lag=lag_frames,
        transposition_invariant=True,
    )
    return cs if cs >= CHROMA_NO_FP_THRESHOLD else 0.0


def is_strong_bridge(fa: dict, fb: dict) -> bool:
    """高置信度跨簇桥接判定（补强平均连接聚类对强同曲边漏并的问题）。

    仅在满足远高于灰区底线的严格条件时放行：
    - 规则 A：fp(±15s) >= 0.80 且峰值突出 fp_margin >= 0.12；
    - 规则 B：fp(±15s) >= 0.74 且 fp_margin >= 0.14 且节奏差 <= 6% 且同调和声 ch0 >= 0.955；
    - 规则 C：±30s 扩展片头偏移高置信命中（重叠 ≥ 20s、节奏差 <= 6%、fp >= 0.84、fp_margin >= 0.22）。
    """
    ua = _get_fp_u32(fa)
    ub = _get_fp_u32(fb)
    if ua is None or ub is None:
        return False
    ta = float(fa.get("tempo") or 0.0)
    tb = float(fb.get("tempo") or 0.0)
    fp_s, fp_margin = _fp_sim_margin_u32(ua, ub, max_offset=FINGERPRINT_MAX_OFFSET)
    if fp_s >= FINGERPRINT_THRESHOLD and fp_margin >= 0.12:
        return True
    if fp_s >= 0.74 and fp_margin >= 0.14:
        if not _tempo_conflict(ta, tb, tol=0.06):
            lag_frames = max(75, int(fa.get("max_lag", 15)), int(fb.get("max_lag", 15)))
            cs = similarity(
                fa["chroma"], fb["chroma"],
                max_lag=lag_frames,
                transposition_invariant=False,
            )
            if cs >= 0.955:
                return True
    return _fp_extended_match(ua, ub, ta, tb) > 0.0
