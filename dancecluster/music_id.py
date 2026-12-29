"""联网听歌识曲模块（基于 Shazam / shazamio）。

设计原则：
- 按需识别：只在「音频分组」触发单组或批量（每组仅抽 1 个代表视频）识别，
  绝不对全库视频做全量音频抽取或额外落盘缓存；
- 优先直接复用已有缓存音频（audio.m4a），否则从原视频用 ffmpeg 临时切 12 秒
  16kHz 单声道 MP3 到内存，用完即删；
- 智能双点采样：先取约 30% 处（避开前奏），未命中且时长足够时自动再试 60% 处，
  大幅提高 DJ Remix / 短视频舞曲命中率；
- 抗 429 限流双通道策略：
  1. 默认**直连优先**（`trust_env=False` 绕开共享代理出口 IP —— Apple/Shazam 在国内
     可直连，且家庭宽带独立 IP 几乎不触发 429）；
  2. 若直连遇网络异常或 429，自动冷却该通道并**无缝切换至系统代理**（反之亦然）；
  3. 线程安全全局按通道节流（单通道间隔 >= 3.0s），杜绝连点或批量任务打爆限流；
  4. 声学指纹只在本地算一次，切换通道重试不重复编码。
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import unicodedata
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from . import config as dc_config
from . import ffmpeg as dc_ffmpeg

DEFAULT_ACR_HOST = "identify-cn-north-1.acrcloud.cn"
VALID_ENGINES = (
    "multi_weight",
    "shazam",
    "acrcloud",
    "shazam_then_acr",
    "acr_then_shazam",
)

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# 按通道（"direct" 或 proxy URL）维护独立节流与 429 冷却时间
_RATE_LOCK = threading.Lock()
_ROUTE_LAST_TS: dict[str, float] = {}
_ROUTE_COOLDOWN_UNTIL: dict[str, float] = {}
_MIN_ROUTE_GAP_SEC = 2.0
_DEFAULT_429_COOLDOWN_SEC = 45.0

_NOISE_PAREN_RE = re.compile(
    r"[\(\[（【]\s*(?:feat\.?|ft\.?|featuring|explicit|clean|radio\s+edit|"
    r"original\s+mix|single\s+version|album\s+version|official\s+[^)\]）】]*|"
    r"remaster(?:ed)?[^)\]）】]*|audio|video|lyrics?)\b[^)\]）】]*[\)\]）】]",
    re.IGNORECASE,
)
# 用于跨引擎判等的版本/混音后缀（如 "(CASTLE. Remix)", "(Extended Mix)", "(Korean Ver.)", "(VIP)"）
_VERSION_PAREN_RE = re.compile(
    r"[\(\[（【][^)\]）】]*\b(?:remix|mix|edit|ver\.?|version|vip|bootleg|flip|"
    r"rework|cover|slowed|sped\s*up|speed\s*up|nightcore|instrumental|acoustic|"
    r"live|club|extended|dub|mashup|remake)\b[^)\]）】]*[\)\]）】]",
    re.IGNORECASE,
)
_NON_WORD_RE = re.compile(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", re.UNICODE)


def clean_song_title(raw_title: str) -> str:
    """规范化纯歌名：仅保留歌名本身（不拼接歌手），清理 feat./Explicit 等杂项与多余空白。"""
    t = re.sub(r"\s+", " ", str(raw_title or "")).strip()
    if not t:
        return ""
    stripped = re.sub(r"\s+", " ", _NOISE_PAREN_RE.sub(" ", t)).strip()
    return stripped if len(stripped) >= 2 else t


def normalize_title_key(title: str) -> str:
    """生成用于跨引擎/跨分段判等的归一化歌名键（忽略大小写、重音、标点及 feat/Explicit/Remix 等版本后缀）。"""
    s = clean_song_title(title)
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s_no_ver = _VERSION_PAREN_RE.sub(" ", s)
    core = _NON_WORD_RE.sub("", s_no_ver).lower()
    if len(core) >= 2:
        return core
    return _NON_WORD_RE.sub("", s).lower()


def titles_match(title_a: str, title_b: str) -> bool:
    """判断两份识别结果是否指向同一首歌名。"""
    ka = normalize_title_key(title_a)
    kb = normalize_title_key(title_b)
    if not ka or not kb:
        return False
    return ka == kb


class _RateLimitError(RuntimeError):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


def _detect_system_proxy() -> str | None:
    """读取环境变量或 Windows 系统代理，作为直连受限时的备用出口通道。"""
    for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        v = (os.environ.get(k) or "").strip()
        if v:
            return v
    try:
        proxies = urllib.request.getproxies()
        for k in ("https", "http"):
            v = (proxies.get(k) or "").strip()
            if v:
                if "://" not in v:
                    v = "http://" + v
                return v
    except Exception:
        pass
    return None


def _sleep_interruptible(sec: float, cancel_check: Callable[[], None] | None = None) -> None:
    end = time.monotonic() + max(0.0, float(sec))
    while True:
        if cancel_check is not None:
            cancel_check()
        rem = end - time.monotonic()
        if rem <= 0:
            break
        time.sleep(min(0.25, rem))


def _extract_snippet_mp3(src: Path, start_sec: float, dur_sec: float = 12.0) -> bytes:
    """用内置 ffmpeg 从视频或音频抽取一小段临时 MP3 字节（不留缓存文件）。"""
    ff = dc_ffmpeg.ffmpeg()
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        cmd = [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{max(0.0, float(start_sec)):.2f}",
            "-t", f"{max(4.0, float(dur_sec)):.2f}",
            "-i", str(src),
            "-vn", "-ac", "1", "-ar", "16000", "-b:a", "96k",
            str(tmp),
        ]
        subprocess.run(
            cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            creationflags=_NO_WINDOW,
        )
        raw = tmp.read_bytes()
        if len(raw) < 2048:
            raise RuntimeError("抽取的音频片段过短或静音")
        return raw
    finally:
        tmp.unlink(missing_ok=True)


def _sample_offsets(duration: float) -> list[float]:
    """根据视频时长生成最多 2 个采样起点（避开前奏）。"""
    dur = float(duration or 0.0)
    if dur <= 16.0:
        return [0.0]
    first = max(6.0, min(dur - 13.0, dur * 0.30))
    offsets = [round(first, 1)]
    if dur >= 34.0:
        second = max(first + 12.0, min(dur - 13.0, dur * 0.60))
        if second - first >= 8.0:
            offsets.append(round(second, 1))
    return offsets


def _parse_shazam_track(raw: dict | None, sample_sec: float, route_label: str = "") -> dict:
    tr = raw.get("track") if isinstance(raw, dict) else None
    if not isinstance(tr, dict) or not tr.get("title"):
        return {
            "matched": False,
            "provider": "shazam",
            "sample_sec": sample_sec,
            "route": route_label,
        }

    title = clean_song_title(tr.get("title") or "")
    artist = str(tr.get("subtitle") or "").strip()
    display = title
    genre = ""
    if isinstance(tr.get("genres"), dict):
        genre = str(tr["genres"].get("primary") or "").strip()
    cover = ""
    if isinstance(tr.get("images"), dict):
        cover = str(tr["images"].get("coverart") or tr["images"].get("background") or "").strip()
    album = ""
    for sec in (tr.get("sections") or []):
        if isinstance(sec, dict) and sec.get("type") == "SONG":
            for md in (sec.get("metadata") or []):
                if isinstance(md, dict) and str(md.get("title") or "").lower() in ("album", "专辑"):
                    album = str(md.get("text") or "").strip()
                    break
    return {
        "matched": True,
        "provider": "shazam",
        "title": title,
        "artist": artist,
        "display_name": display,
        "album": album,
        "genre": genre,
        "cover_url": cover,
        "shazam_url": str(tr.get("url") or "").strip(),
        "sample_sec": sample_sec,
        "route": route_label,
    }


def _build_routes(proxy: str | None) -> list[tuple[str, str | None]]:
    """构造候选网络通道列表：(route_key, proxy_url_or_None)。

    - 用户显式填了代理：先走自定义代理，受限时自动回落直连；
    - 留空（推荐默认）：**直连优先**（绕开易触发 429 的共享代理节点），受限或不通时自动切换系统代理。
    """
    custom = (proxy or "").strip()
    if custom:
        if "://" not in custom:
            custom = "http://" + custom
        return [(f"proxy:{custom}", custom), ("direct", None)]

    routes: list[tuple[str, str | None]] = [("direct", None)]
    sys_px = _detect_system_proxy()
    if sys_px:
        routes.append((f"proxy:{sys_px}", sys_px))
    return routes


def _route_display(route_key: str) -> str:
    return "直连" if route_key == "direct" else "代理"


def _acquire_route_slot(route_key: str, cancel_check: Callable[[], None] | None = None) -> None:
    """线程安全地确保同一通道的两次请求至少间隔 _MIN_ROUTE_GAP_SEC。"""
    while True:
        with _RATE_LOCK:
            now = time.monotonic()
            last = _ROUTE_LAST_TS.get(route_key, 0.0)
            wait = _MIN_ROUTE_GAP_SEC - (now - last)
            if wait <= 0.0:
                _ROUTE_LAST_TS[route_key] = now
                return
        _sleep_interruptible(wait, cancel_check=cancel_check)


def _mark_route_429(route_key: str, retry_after: float | None = None) -> float:
    cd = float(retry_after) if (retry_after and retry_after > 0) else _DEFAULT_429_COOLDOWN_SEC
    cd = max(15.0, min(cd, 120.0))
    with _RATE_LOCK:
        _ROUTE_COOLDOWN_UNTIL[route_key] = time.monotonic() + cd
    return cd


def _route_cooldown_left(route_key: str) -> float:
    with _RATE_LOCK:
        until = _ROUTE_COOLDOWN_UNTIL.get(route_key, 0.0)
    return max(0.0, until - time.monotonic())


async def _fingerprint_and_post(
    audio_bytes: bytes,
    routes: list[tuple[str, str | None]],
    timeout_sec: float = 14.0,
) -> tuple[dict, str]:
    """本地提取一次 Shazam 声学指纹，再按路由策略发送 HTTP 请求。"""
    import aiohttp
    from shazamio import Shazam
    from shazamio.api import Device, ShazamUrl
    from shazamio.converter import Converter

    sh = Shazam(language="zh-CN", endpoint_country="CN")
    try:
        sig = await sh.core_recognizer.recognize_bytes(value=audio_bytes)
        headers = sh.headers()
    finally:
        try:
            await sh.close()
        except Exception:
            pass

    data = Converter.data_search(
        sig.timezone,
        sig.signature.uri,
        sig.signature.samples,
        sig.timestamp,
    )

    last_err: Exception | None = None
    for route_key, proxy_url in routes:
        url = ShazamUrl.SEARCH_FROM_FILE.format(
            language="zh-CN",
            device=Device.IPHONE.value,
            endpoint_country="CN",
            uuid_1=str(uuid.uuid4()).upper(),
            uuid_2=str(uuid.uuid4()).upper(),
        )
        with _RATE_LOCK:
            _ROUTE_LAST_TS[route_key] = time.monotonic()
        # trust_env=False 确保 direct 通道绝不被环境变量/系统代理劫持
        async with aiohttp.ClientSession(
            trust_env=False,
            timeout=aiohttp.ClientTimeout(total=timeout_sec),
        ) as sess:
            try:
                async with sess.post(url, json=data, headers=headers, proxy=proxy_url) as resp:
                    if resp.status == 429:
                        ra_raw = resp.headers.get("Retry-After")
                        ra_val: float | None = None
                        if ra_raw:
                            try:
                                ra_val = float(ra_raw)
                            except ValueError:
                                ra_val = None
                        _mark_route_429(route_key, ra_val)
                        last_err = _RateLimitError(
                            f"Shazam 通道（{_route_display(route_key)}）触发 429 限流",
                            retry_after=ra_val,
                        )
                        continue
                    if resp.status >= 400:
                        last_err = RuntimeError(f"Shazam HTTP {resp.status}")
                        continue
                    payload = await resp.json(content_type=None)
                    if not isinstance(payload, dict):
                        payload = {}
                    return payload, _route_display(route_key)
            except _RateLimitError:
                raise
            except Exception as exc:
                last_err = exc
                continue

    if isinstance(last_err, _RateLimitError):
        raise last_err
    raise RuntimeError(f"联网识曲请求失败：{last_err}") from last_err


def _run_coro(coro):
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        try:
            loop.close()
        except Exception:
            pass


def _recognize_with_failover(
    audio_bytes: bytes,
    proxy: str | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[dict, str]:
    """智能通道调度：优先选用未冷却通道，429 时无缝切换另一通道，全部受限时温和退避重试一次。"""
    all_routes = _build_routes(proxy)

    for attempt in range(2):
        # 把当前未在冷却中的通道排前面；若全部在冷却则等冷却最短的那个（最多等 12s）
        ready = [rt for rt in all_routes if _route_cooldown_left(rt[0]) <= 0.0]
        if ready:
            ordered = ready
        else:
            shortest = min(all_routes, key=lambda rt: _route_cooldown_left(rt[0]))
            wait_cd = min(_route_cooldown_left(shortest[0]), 12.0)
            if attempt == 0 and wait_cd > 0:
                _sleep_interruptible(wait_cd, cancel_check=cancel_check)
                ordered = [shortest] + [rt for rt in all_routes if rt[0] != shortest[0]]
            else:
                rem = int(round(_route_cooldown_left(shortest[0])))
                raise RuntimeError(
                    f"Shazam 请求过于频繁（429 限流），所有通道冷却中，建议约 {max(5, rem)} 秒后再试"
                )

        # 对首选通道执行温和节流，避免连点打爆限流
        _acquire_route_slot(ordered[0][0], cancel_check=cancel_check)

        try:
            return _run_coro(_fingerprint_and_post(audio_bytes, ordered))
        except _RateLimitError as exc:
            if attempt == 0:
                # 若刚刚所有通道都触发了 429，稍作退避后做最后一次尝试
                _sleep_interruptible(6.0, cancel_check=cancel_check)
                continue
            raise RuntimeError(
                "Shazam 请求过于频繁（429 限流），直连与代理通道均暂时受限，请稍等 15~30 秒再试"
            ) from exc

    return {}, ""


def load_acr_config(override: dict | None = None) -> dict:
    """从全局 settings 读取 ACRCloud 配置（可被单次请求参数覆盖）。"""
    s = dc_config.load_settings()
    ov = override or {}
    host = str(ov.get("host") if ov.get("host") is not None else s.get("acr_host", DEFAULT_ACR_HOST)).strip()
    if host.startswith("http://") or host.startswith("https://"):
        host = host.split("://", 1)[1].split("/", 1)[0].strip()
    ak = str(ov.get("access_key") if ov.get("access_key") is not None else s.get("acr_access_key", "")).strip()
    sk = str(ov.get("access_secret") if ov.get("access_secret") is not None else s.get("acr_access_secret", "")).strip()
    engine = str(ov.get("engine") if ov.get("engine") is not None else s.get("music_id_engine", "multi_weight")).strip()
    if engine not in VALID_ENGINES:
        engine = "multi_weight"
    return {
        "host": host or DEFAULT_ACR_HOST,
        "access_key": ak,
        "access_secret": sk,
        "engine": engine,
        "configured": bool(host and ak and sk),
    }


def _acrcloud_post_bytes(
    audio_bytes: bytes,
    host: str,
    access_key: str,
    access_secret: str,
    proxy: str | None = None,
    timeout_sec: float = 14.0,
    cancel_check: Callable[[], None] | None = None,
) -> dict:
    """调用 ACRCloud REST API (/v1/identify, data_type=audio, HMAC-SHA1)。"""
    import requests

    host = host.strip()
    if host.startswith("http://") or host.startswith("https://"):
        host = host.split("://", 1)[1].split("/", 1)[0].strip()
    if not host or not access_key or not access_secret:
        raise RuntimeError("未配置 ACRCloud（请先在「设置」中填写 Host、Access Key 和 Access Secret）")

    http_method = "POST"
    http_uri = "/v1/identify"
    data_type = "audio"
    sig_ver = "1"
    url = f"https://{host}{http_uri}"

    proxies: dict[str, str | None] = {"http": None, "https": None}
    px = (proxy or "").strip()
    if px:
        if "://" not in px:
            px = "http://" + px
        proxies = {"http": px, "https": px}

    last_err: Exception | None = None
    for attempt in range(2):
        if cancel_check is not None:
            cancel_check()
        ts = str(int(time.time()))
        s2s = f"{http_method}\n{http_uri}\n{access_key}\n{data_type}\n{sig_ver}\n{ts}"
        sig = base64.b64encode(
            hmac.new(access_secret.encode("ascii"), s2s.encode("ascii"), hashlib.sha1).digest()
        ).decode("ascii")
        try:
            resp = requests.post(
                url,
                files={"sample": ("sample.mp3", audio_bytes, "audio/mpeg")},
                data={
                    "access_key": access_key,
                    "data_type": data_type,
                    "signature_version": sig_ver,
                    "signature": sig,
                    "sample_bytes": str(len(audio_bytes)),
                    "timestamp": ts,
                },
                timeout=timeout_sec,
                proxies=proxies,
            )
            if resp.status_code >= 500 and attempt == 0:
                _sleep_interruptible(1.5, cancel_check=cancel_check)
                continue
            j = json.loads(resp.content.decode("utf-8", errors="replace"))
        except Exception as exc:
            last_err = exc
            if attempt == 0:
                _sleep_interruptible(1.0, cancel_check=cancel_check)
                continue
            raise RuntimeError(f"ACRCloud 网络请求失败：{exc}") from exc

        st = j.get("status") if isinstance(j, dict) else {}
        code = int(st.get("code", -1)) if isinstance(st, dict) else -1
        msg = str(st.get("msg") or "") if isinstance(st, dict) else ""

        if code in (0, 1001):
            return j
        if code == 3015 and attempt == 0:
            # QPS 限流，温和等待后重试一次
            _sleep_interruptible(2.0, cancel_check=cancel_check)
            continue
        if code == 3001:
            raise RuntimeError(
                f"ACRCloud 鉴权失败（3001 {msg}）：请检查「设置」里填写的是识别项目内的 Host / Access Key / Access Secret（不是账号级 API 密钥）"
            )
        if code == 3014:
            raise RuntimeError(f"ACRCloud 签名错误（3014 {msg}）：请核对 Access Secret 是否粘贴完整")
        if code == 3003:
            raise RuntimeError(f"ACRCloud 额度已用尽（3003 {msg}）")
        if code in (2004, 2005):
            # 片段无法生成指纹或服务端超时，视为本片段未命中
            return {"status": st, "metadata": {}}
        raise RuntimeError(f"ACRCloud 返回错误（code={code} {msg}）")

    raise RuntimeError(f"ACRCloud 请求失败：{last_err}")


ACR_MIN_SCORE = 60
ACR_CAND_DELTA = 15

# 常见国内野生搬运/抖音二传垃圾标题特征（仅在无官方厂牌/无外站元数据时生效，不误伤正规发行曲）
_UGC_SPAM_TITLE_RE = re.compile(
    r"(?:抖音热播|抖音热搜|抖音版|抖音神曲|抖音最火|快手热播|网红版|热潮动感版|淹心版|车载\s*DJ|社会摇|蹦迪版|土嗨)",
    re.I,
)


def _release_date_sort_key(rd: str) -> str:
    """较早发行日期排在前面（用于原版优先于后上传的盗传版）；无日期排最后。"""
    s = (rd or "").strip()
    if len(s) >= 4 and s[:4].isdigit():
        return s[:10].ljust(10, "9")
    return "9999-99-99"


def _parse_single_acr_entry(tr: dict, sample_sec: float) -> dict | None:
    if not isinstance(tr, dict):
        return None
    title = clean_song_title(tr.get("title") or "")
    if not title:
        return None
    raw_artists = [str(a.get("name") or "").strip() for a in (tr.get("artists") or []) if isinstance(a, dict) and a.get("name")]
    # 去重重复歌手名（如 "小可 / 小可 / 珊姐" -> "小可 / 珊姐"）
    dedup_artists: list[str] = []
    seen_art: set[str] = set()
    for a in raw_artists:
        ak = a.lower()
        if ak not in seen_art:
            seen_art.add(ak)
            dedup_artists.append(a)
    artist = " / ".join(dedup_artists)
    album = str((tr.get("album") or {}).get("name") or "").strip() if isinstance(tr.get("album"), dict) else ""
    genres = [str(g.get("name") or "").strip() for g in (tr.get("genres") or []) if isinstance(g, dict) and g.get("name")]
    genre = genres[0] if genres else ""
    raw_sc = tr.get("score")
    score = int(raw_sc) if raw_sc is not None else None
    label = str(tr.get("label") or "").strip()
    release_date = str(tr.get("release_date") or "").strip()
    ext_ids = tr.get("external_ids") if isinstance(tr.get("external_ids"), dict) else {}
    ext_meta = tr.get("external_metadata") if isinstance(tr.get("external_metadata"), dict) else {}
    has_official_meta = bool(label or ext_ids or ext_meta)
    is_ugc_spam = (not has_official_meta) and bool(_UGC_SPAM_TITLE_RE.search(title))
    try:
        play_offset_ms = int(tr["play_offset_ms"]) if tr.get("play_offset_ms") is not None else None
    except Exception:
        play_offset_ms = None
    try:
        duration_ms = int(tr["duration_ms"]) if tr.get("duration_ms") is not None else None
    except Exception:
        duration_ms = None
    return {
        "matched": True,
        "provider": "acrcloud",
        "title": title,
        "artist": artist,
        "display_name": title,
        "album": album,
        "genre": genre,
        "score": score,
        "label": label,
        "release_date": release_date,
        "has_official_meta": has_official_meta,
        "is_ugc_spam": is_ugc_spam,
        "play_offset_ms": play_offset_ms,
        "duration_ms": duration_ms,
        "sample_sec": sample_sec,
        "route": f"ACRCloud{f' ({score}分)' if score is not None else ''}",
    }


def _parse_acrcloud_track(raw: dict | None, sample_sec: float) -> dict:
    st = raw.get("status") if isinstance(raw, dict) else None
    if not isinstance(st, dict) or int(st.get("code", -1)) != 0:
        return {"matched": False, "provider": "acrcloud", "sample_sec": sample_sec, "route": "ACRCloud"}
    md = raw.get("metadata") if isinstance(raw, dict) else None
    music_list = (md.get("music") or []) if isinstance(md, dict) else []
    if not music_list:
        return {"matched": False, "provider": "acrcloud", "sample_sec": sample_sec, "route": "ACRCloud"}

    parsed_all = [x for x in (_parse_single_acr_entry(tr, sample_sec) for tr in music_list) if x]
    if not parsed_all:
        return {"matched": False, "provider": "acrcloud", "sample_sec": sample_sec, "route": "ACRCloud"}

    # 过滤低置信度误撞噪声（ACRCloud score < 60 基本不可信）
    high_conf = [x for x in parsed_all if x["score"] is None or x["score"] >= ACR_MIN_SCORE]
    if not high_conf:
        top_low = max(parsed_all, key=lambda x: x["score"] if x["score"] is not None else -1)
        return {
            "matched": False,
            "provider": "acrcloud",
            "sample_sec": sample_sec,
            "route": "ACRCloud",
            "filtered_low": {
                "title": top_low["title"],
                "artist": top_low["artist"],
                "score": top_low["score"],
            },
        }

    top_sc = max((x["score"] for x in high_conf if x["score"] is not None), default=100)
    min_keep = max(ACR_MIN_SCORE, top_sc - ACR_CAND_DELTA)
    kept = [x for x in high_conf if x["score"] is None or x["score"] >= min_keep]

    # 同分并列时，优先有正规厂牌/外部元数据 > 非搬运词 UGC > 搬运词 UGC > 发行更早 > 时长更完整
    def _cand_rank(x: dict):
        sc = x["score"] if x["score"] is not None else 70
        off_flag = 1 if x.get("has_official_meta") else 0
        spam_flag = 1 if x.get("is_ugc_spam") else 0
        rd = _release_date_sort_key(x.get("release_date") or "")
        dur = x.get("duration_ms") or 0
        return (-sc, -off_flag, spam_flag, rd, -dur)

    kept.sort(key=_cand_rank)

    # 单段内按规范歌名去重（最多保留前 5 个并列高分候选），避免同段对同一首歌重复计票
    deduped: list[dict] = []
    seen_keys: set[str] = set()
    for c in kept:
        k = normalize_title_key(c["title"])
        if not k or k in seen_keys:
            continue
        seen_keys.add(k)
        deduped.append(c)
        if len(deduped) >= 5:
            break

    primary = dict(deduped[0])
    primary["candidates"] = deduped
    return primary


def test_acrcloud_connection(
    host: str,
    access_key: str,
    access_secret: str,
    proxy: str | None = None,
) -> dict:
    """用极短静音/测试包验证 ACRCloud Host 与 AK/SK 是否鉴权通过（不依赖本地视频）。"""
    import requests

    host = (host or "").strip()
    if host.startswith("http://") or host.startswith("https://"):
        host = host.split("://", 1)[1].split("/", 1)[0].strip()
    ak = (access_key or "").strip()
    sk = (access_secret or "").strip()
    if not host or not ak or not sk:
        return {"ok": False, "error": "Host、Access Key 和 Access Secret 均不能为空"}

    # 构造 1 秒最小 PCM WAV 头+静音，触发服务端鉴权而不触发音频库误匹配
    pcm_len = 8000 * 2
    wav_header = (
        b"RIFF" + (36 + pcm_len).to_bytes(4, "little") + b"WAVEfmt "
        + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (1).to_bytes(2, "little")
        + (8000).to_bytes(4, "little") + (16000).to_bytes(4, "little")
        + (2).to_bytes(2, "little") + (16).to_bytes(2, "little")
        + b"data" + pcm_len.to_bytes(4, "little")
    )
    sample = wav_header + (b"\x00" * pcm_len)
    ts = str(int(time.time()))
    s2s = f"POST\n/v1/identify\n{ak}\naudio\n1\n{ts}"
    sig = base64.b64encode(hmac.new(sk.encode("ascii"), s2s.encode("ascii"), hashlib.sha1).digest()).decode("ascii")
    proxies: dict[str, str | None] = {"http": None, "https": None}
    px = (proxy or "").strip()
    if px:
        if "://" not in px:
            px = "http://" + px
        proxies = {"http": px, "https": px}
    try:
        r = requests.post(
            f"https://{host}/v1/identify",
            files={"sample": ("probe.wav", sample, "audio/wav")},
            data={
                "access_key": ak,
                "data_type": "audio",
                "signature_version": "1",
                "signature": sig,
                "sample_bytes": str(len(sample)),
                "timestamp": ts,
            },
            timeout=10,
            proxies=proxies,
        )
        j = json.loads(r.content.decode("utf-8", errors="replace"))
    except Exception as exc:
        return {"ok": False, "error": f"无法连接 {host}：{exc}"}

    st = j.get("status") if isinstance(j, dict) else {}
    code = int(st.get("code", -1)) if isinstance(st, dict) else -1
    msg = str(st.get("msg") or "") if isinstance(st, dict) else ""
    if code in (0, 1001, 2004):
        return {"ok": True, "code": code, "message": f"鉴权通过（{host} · code={code}）"}
    if code == 3001:
        return {
            "ok": False,
            "code": code,
            "error": "3001 Missing/Invalid Access Key：该 AK 在此 Host 无效。请确认填的是控制台「音频及视频识别」项目内的 Host / Access Key / Access Secret（不是账号级 API 密钥）。",
        }
    if code == 3014:
        return {"ok": False, "code": code, "error": "3014 Invalid Signature：Access Secret 不匹配，请核对是否复制完整。"}
    return {"ok": False, "code": code, "error": f"ACRCloud 返回 code={code}：{msg}"}


def _extract_snippets_for_video(
    video_path: str | Path,
    cache_dir: str | Path = "",
    duration: float = 0.0,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[list[tuple[float, bytes]], list[float]]:
    src: Path | None = None
    if cache_dir:
        cdir = Path(cache_dir)
        for cand in (cdir / "audio.m4a", cdir / "audio.wav"):
            if cand.is_file() and cand.stat().st_size > 2048:
                src = cand
                break
    vp = Path(video_path)
    if src is None:
        if not vp.is_file():
            raise FileNotFoundError(f"源文件不存在：{vp}")
        src = vp

    offsets = _sample_offsets(duration)
    snippets: list[tuple[float, bytes]] = []
    last_err: Exception | None = None
    for sec in offsets:
        if cancel_check is not None:
            cancel_check()
        try:
            raw_mp3 = _extract_snippet_mp3(src, start_sec=sec, dur_sec=12.0)
            snippets.append((sec, raw_mp3))
        except Exception as exc:
            if sec > 0:
                try:
                    raw_mp3 = _extract_snippet_mp3(vp if vp.is_file() else src, start_sec=0.0, dur_sec=12.0)
                    snippets.append((0.0, raw_mp3))
                except Exception as exc2:
                    last_err = exc2
            else:
                last_err = exc
    if not snippets and last_err is not None:
        raise RuntimeError(f"音频抽取失败：{last_err}") from last_err
    return snippets, offsets


def _initial_sample_offset(duration: float) -> float:
    """第一阶段双引擎并发采样点：避开片头前奏，同时尽量落在 60s 缓存范围内。"""
    dur = float(duration or 0.0)
    if dur <= 16.0:
        return 0.0
    if dur >= 60.0:
        return round(min(45.0, max(12.0, dur * 0.30)), 1)
    return round(max(4.0, min(dur - 12.5, dur * 0.25)), 1)


def _dispersed_three_offsets(duration: float, avoid_sec: float | None = None) -> list[float]:
    """生成尽量分散的 3 段采样起点（开头、中间、结尾），结尾段避开最后 15 秒片尾通用音效。"""
    dur = float(duration or 0.0)
    usable = max(0.0, dur - 12.5)
    if usable <= 6.0:
        return [0.0]
    if usable < 30.0:
        raw = [0.0, round(usable * 0.5, 1), round(usable, 1)]
    else:
        # 开头（避开前 3s 黑屏/淡入）、中间（~52%）、结尾（避开最后 15s 片尾音效，约 82%~88%）
        t_head = min(15.0, max(3.0, usable * 0.08))
        t_mid = usable * 0.52
        t_tail = max(t_mid + 12.0, min(usable, dur - 28.0))
        if t_tail > usable:
            t_tail = usable
        # 若某一点与第一阶段初始点太接近（< 8s），适当错开以获取全新音频信息
        if avoid_sec is not None:
            if abs(t_head - avoid_sec) < 8.0:
                t_head = 2.0 if avoid_sec >= 10.0 else min(usable, avoid_sec + 10.0)
            if abs(t_mid - avoid_sec) < 8.0:
                t_mid = min(max(t_head + 12.0, usable * 0.62), max(t_head + 12.0, t_tail - 12.0))
            if abs(t_tail - avoid_sec) < 8.0:
                t_tail = max(t_mid + 10.0, usable - 6.0)
        raw = [round(max(0.0, min(usable, x)), 1) for x in (t_head, t_mid, t_tail)]

    # 去重并保持时间递增（任意两点至少隔 4 秒）
    out: list[float] = []
    for x in sorted(raw):
        if not out or (x - out[-1]) >= 4.0:
            out.append(x)
    return out or [0.0]


def _extract_snippets_at_offsets(
    video_path: str | Path,
    cache_dir: str | Path,
    offsets: list[float],
    cancel_check: Callable[[], None] | None = None,
) -> list[tuple[float, bytes]]:
    """按指定起点抽取 12s MP3 片段：<=46s 优先复用 60s 缓存音频，中后段直抽原视频。"""
    cached_src: Path | None = None
    if cache_dir:
        cdir = Path(cache_dir)
        for cand in (cdir / "audio.m4a", cdir / "audio.wav"):
            if cand.is_file() and cand.stat().st_size > 2048:
                cached_src = cand
                break
    vp = Path(video_path)
    has_vp = vp.is_file()
    if not has_vp and cached_src is None:
        raise FileNotFoundError(f"源文件不存在：{vp}")

    snippets: list[tuple[float, bytes]] = []
    for sec in offsets:
        if cancel_check is not None:
            cancel_check()
        # 缓存 audio.m4a 仅存前 60s；起点 <= 46s 时优先秒切缓存，否则直切原视频
        use_src = cached_src if (cached_src is not None and sec <= 46.0) else (vp if has_vp else cached_src)
        eff_sec = sec if (use_src == vp or sec <= 46.0) else min(sec, 46.0)
        try:
            raw_mp3 = _extract_snippet_mp3(use_src, start_sec=eff_sec, dur_sec=12.0)
            snippets.append((eff_sec, raw_mp3))
        except Exception:
            if use_src != vp and has_vp:
                try:
                    raw_mp3 = _extract_snippet_mp3(vp, start_sec=sec, dur_sec=12.0)
                    snippets.append((sec, raw_mp3))
                except Exception:
                    pass
    return snippets


def _call_shazam_one(
    raw_mp3: bytes,
    sample_sec: float,
    proxy: str | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[dict | None, str | None]:
    try:
        resp, route_label = _recognize_with_failover(raw_mp3, proxy=proxy, cancel_check=cancel_check)
        parsed = _parse_shazam_track(resp, sample_sec=sample_sec, route_label=route_label)
        return parsed, None
    except Exception as exc:
        if type(exc).__name__ == "TaskCancelled":
            raise
        return None, str(exc)


def _call_acr_one(
    raw_mp3: bytes,
    sample_sec: float,
    cfg: dict,
    proxy: str | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[dict | None, str | None]:
    if not cfg.get("configured"):
        return None, "ACRCloud 未配置"
    try:
        raw = _acrcloud_post_bytes(
            raw_mp3,
            host=cfg["host"],
            access_key=cfg["access_key"],
            access_secret=cfg["access_secret"],
            proxy=proxy,
            cancel_check=cancel_check,
        )
        parsed = _parse_acrcloud_track(raw, sample_sec=sample_sec)
        return parsed, None
    except Exception as exc:
        if type(exc).__name__ == "TaskCancelled":
            raise
        return None, str(exc)


def _fmt_sample_log(provider: str, sec: float, res: dict | None, err: str | None) -> str:
    tag = "ACRCloud" if provider == "acrcloud" else "Shazam"
    if err:
        return f"  · {tag} @ {sec:.1f}s → 失败：{err}"
    if res and res.get("matched"):
        t = res.get("title") or ""
        ar = res.get("artist") or ""
        sc = f" · {res['score']}分" if res.get("score") is not None else ""
        rt = f" · {res['route']}" if (provider == "shazam" and res.get("route")) else ""
        ar_s = f" / {ar}" if ar else ""
        extra = ""
        cands = res.get("candidates")
        if provider == "acrcloud":
            meta_tag = "" if res.get("has_official_meta") else (" [疑似搬运]" if res.get("is_ugc_spam") else " [无官方元数据]")
        else:
            meta_tag = ""
        if provider == "acrcloud" and isinstance(cands, list) and len(cands) > 1:
            other_parts = []
            for c in cands[1:4]:
                ct = c.get("title") or ""
                cs = f"({c['score']}分)" if c.get("score") is not None else ""
                other_parts.append(f"「{ct}」{cs}")
            extra = f"（同段并列：{' / '.join(other_parts)}）"
        return f"  · {tag} @ {sec:.1f}s → 命中「{t}」{ar_s}{sc}{rt}{meta_tag}{extra}"
    if res and isinstance(res.get("filtered_low"), dict):
        fl = res["filtered_low"]
        return f"  · {tag} @ {sec:.1f}s → 未命中（已过滤低置信候选「{fl.get('title') or ''}」{fl.get('score')}分 < {ACR_MIN_SCORE}）"
    return f"  · {tag} @ {sec:.1f}s → 未命中"


def _make_tracer(on_log: Callable[[str], None] | None = None):
    trace: list[str] = []
    lock = threading.Lock()

    def emit(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with lock:
            trace.append(line)
        if on_log is not None:
            try:
                on_log(msg)
            except Exception:
                pass

    return trace, emit


def _merge_weighted_votes(
    samples: list[dict],
    decision: str,
    route_prefix: str,
    emit: Callable[[str], None] | None = None,
) -> dict:
    """多段/双引擎加权合并投票（支持 ACRCloud 同段多高分候选联合投票、时间轴线性一致性与正规元数据加权）。"""
    matched = [s for s in samples if s and s.get("matched") and clean_song_title(s.get("title") or "")]
    votes_detail = []
    for s in samples:
        if not s:
            continue
        item = {
            "provider": s.get("provider", ""),
            "sample_sec": round(float(s.get("sample_sec") or 0.0), 1),
            "title": clean_song_title(s.get("title") or ""),
            "artist": str(s.get("artist") or "").strip(),
            "score": s.get("score"),
            "matched": bool(s.get("matched")),
        }
        if s.get("error"):
            item["error"] = str(s["error"])
        elif isinstance(s.get("filtered_low"), dict):
            fl = s["filtered_low"]
            item["error"] = f"低置信过滤({fl.get('title') or ''} {fl.get('score')}分)"
        if isinstance(s.get("candidates"), list) and len(s["candidates"]) > 1:
            item["alt_in_seg"] = [
                {"title": clean_song_title(c.get("title") or ""), "score": c.get("score")}
                for c in s["candidates"][1:4]
            ]
        votes_detail.append(item)

    if not matched:
        if emit:
            emit(f"权重汇总（{route_prefix}）：0/{len(samples)} 段命中 → 未识别")
        return {
            "matched": False,
            "provider": "multi_weight",
            "title": "",
            "artist": "",
            "display_name": "",
            "decision": decision,
            "route": route_prefix,
            "votes_detail": votes_detail,
            "alt_candidates": [],
        }

    # 展开每个采样段的高分候选：同一采样段内已按 normalize_title_key 去重，确保每段对每首歌最多投 1 票
    buckets: dict[str, list[dict]] = {}
    for seg_idx, s in enumerate(matched):
        cands = s.get("candidates") if (s.get("provider") == "acrcloud" and isinstance(s.get("candidates"), list) and s.get("candidates")) else [s]
        seen_in_seg: set[str] = set()
        for c in cands:
            t_clean = clean_song_title(c.get("title") or "")
            k = normalize_title_key(t_clean)
            if not k or k in seen_in_seg:
                continue
            seen_in_seg.add(k)
            entry = dict(c)
            entry["_seg_idx"] = seg_idx
            buckets.setdefault(k, []).append(entry)

    scored: list[tuple[float, int, int, int, str, int | None, str, list[dict], list[str], set[str]]] = []
    for k, grp in buckets.items():
        w = 0.0
        provs: set[str] = set()
        max_rank_sc = 0
        max_real_sc: int | None = None
        has_official = False
        has_ugc_spam = False
        earliest_rd = "9999-99-99"
        acr_deltas: list[float] = []
        notes: list[str] = []

        for s in grp:
            prov = str(s.get("provider") or "")
            provs.add(prov)
            raw_sc = s.get("score")
            if raw_sc is not None:
                real_sc = int(raw_sc)
                if max_real_sc is None or real_sc > max_real_sc:
                    max_real_sc = real_sc
                sc = real_sc
            else:
                sc = 70
            if sc > max_rank_sc:
                max_rank_sc = sc
            if prov == "acrcloud":
                base_w = 1.0 + 0.6 * (max(0, min(100, sc)) / 100.0)
                is_off = bool(s.get("has_official_meta") or s.get("label"))
                is_spam = bool(s.get("is_ugc_spam"))
                if is_off:
                    has_official = True
                    w += base_w
                elif is_spam:
                    has_ugc_spam = True
                    w += base_w * 0.45
                else:
                    w += base_w * 0.65
                rd_k = _release_date_sort_key(s.get("release_date") or "")
                if rd_k < earliest_rd:
                    earliest_rd = rd_k
                po = s.get("play_offset_ms")
                dm = s.get("duration_ms")
                ssec = float(s.get("sample_sec") or 0.0)
                # 排除顶到曲目结尾（如 120s 盗传截断）的伪偏移
                if po is not None and (dm is None or dm <= 0 or po < dm - 1500):
                    acr_deltas.append(po / 1000.0 - ssec)
            else:
                w += 1.35

        only_unverified_acr = (provs == {"acrcloud"}) and (not has_official)
        if "shazam" in provs and "acrcloud" in provs:
            w += 1.5  # 跨引擎双共识高权重奖励
            notes.append("双引擎")
        if len(grp) > 1:
            w += (0.25 if only_unverified_acr else 0.45) * (len(grp) - 1)  # 多段一致奖励
        if len(acr_deltas) >= 2 and (max(acr_deltas) - min(acr_deltas)) <= 3.0:
            w += 0.20 if only_unverified_acr else 0.35  # 多段时间轴 1:1 线性对齐奖励
            notes.append("时间轴对齐")
        if has_official:
            w += 0.25  # 正规厂牌/发行元数据奖励
            notes.append("正规发行")
        elif only_unverified_acr:
            if earliest_rd != "9999-99-99" and not has_ugc_spam:
                w += 0.10  # 野生曲内部优先保留有发行日期的条目
            notes.append("疑似搬运" if has_ugc_spam else "无官方元数据")

        scored.append((round(w, 2), len(grp), max_rank_sc, 1 if (has_official or "shazam" in provs) else 0, earliest_rd, max_real_sc, k, grp, notes, provs))

    # 排序：权重降序 → 命中段数降序 → 最高分降序 → 正规发行/Shazam 优先 → 发行日期更早优先
    scored.sort(key=lambda x: (-x[0], -x[1], -x[2], -x[3], x[4]))
    best_w, best_cnt, _, _, _, best_real_sc, _, win_grp, _, _ = scored[0]

    # 选出最干净的纯歌名（优先无括号/Remix 后缀、简洁的纯歌名）
    def _title_rank(item: dict) -> tuple[int, int, int]:
        t = clean_song_title(item.get("title") or "")
        has_ver = 1 if (_VERSION_PAREN_RE.search(t) or "(" in t or "（" in t or "[" in t) else 0
        is_acr = 0 if item.get("provider") == "acrcloud" else 1
        return (has_ver, len(t), is_acr)

    best_item = sorted(win_grp, key=_title_rank)[0]
    best_title = clean_song_title(best_item.get("title") or "")
    best_artist = next((str(x.get("artist") or "").strip() for x in win_grp if str(x.get("artist") or "").strip()), "")
    best_album = next((str(x.get("album") or "").strip() for x in win_grp if str(x.get("album") or "").strip()), "")
    best_genre = next((str(x.get("genre") or "").strip() for x in win_grp if str(x.get("genre") or "").strip()), "")
    best_label = next((str(x.get("label") or "").strip() for x in win_grp if str(x.get("label") or "").strip()), "")
    best_release_date = next((str(x.get("release_date") or "").strip() for x in win_grp if str(x.get("release_date") or "").strip()), "")
    best_cover = next((str(x.get("cover_url") or "").strip() for x in win_grp if str(x.get("cover_url") or "").strip()), "")
    best_shazam_url = next((str(x.get("shazam_url") or "").strip() for x in win_grp if str(x.get("shazam_url") or "").strip()), "")

    total_votes = len(samples)
    alt_rows = list(scored[1:4])
    # 确保 Shazam 命中的正规候选不会被 3 条野生搬运曲挤出备选芯片
    if not any("shazam" in r[9] for r in [scored[0], *alt_rows]):
        sh_row = next((r for r in scored[4:] if "shazam" in r[9]), None)
        if sh_row is not None:
            if len(alt_rows) >= 3:
                alt_rows[-1] = sh_row
            else:
                alt_rows.append(sh_row)
    alt_candidates = []
    for w, cnt, _, _, _, real_sc, _, g, _, _ in alt_rows:
        ai = sorted(g, key=_title_rank)[0]
        alt_candidates.append({
            "title": clean_song_title(ai.get("title") or ""),
            "artist": next((str(x.get("artist") or "").strip() for x in g if str(x.get("artist") or "").strip()), ""),
            "album": next((str(x.get("album") or "").strip() for x in g if str(x.get("album") or "").strip()), ""),
            "genre": next((str(x.get("genre") or "").strip() for x in g if str(x.get("genre") or "").strip()), ""),
            "label": next((str(x.get("label") or "").strip() for x in g if str(x.get("label") or "").strip()), ""),
            "release_date": next((str(x.get("release_date") or "").strip() for x in g if str(x.get("release_date") or "").strip()), ""),
            "cover_url": next((str(x.get("cover_url") or "").strip() for x in g if str(x.get("cover_url") or "").strip()), ""),
            "shazam_url": next((str(x.get("shazam_url") or "").strip() for x in g if str(x.get("shazam_url") or "").strip()), ""),
            "weight": w,
            "hits": cnt,
            "total": total_votes,
            "score": real_sc,
        })

    if emit:
        rank_parts = []
        for idx, (w, cnt, _, _, _, _, _, g, nts, _) in enumerate(scored[:4], start=1):
            t0_name = clean_song_title(sorted(g, key=_title_rank)[0].get("title") or "")
            nt_s = f"[{'/'.join(nts)}]" if nts else ""
            rank_parts.append(f"{idx})「{t0_name}」权重 {w:.1f} ({cnt}/{total_votes}段){nt_s}")
        emit(f"权重汇总（{route_prefix}）：{'；'.join(rank_parts)}")
        ar_s = f" ｜ 歌手「{best_artist}」" if best_artist else ""
        emit(f"✓ 最终采用纯歌名：「{best_title}」{ar_s}")

    route_txt = f"{route_prefix}（{best_cnt}/{total_votes}段 · 权重{best_w:.1f}）"
    return {
        "matched": True,
        "provider": "multi_weight",
        "title": best_title,
        "artist": best_artist,
        "display_name": best_title,
        "album": best_album,
        "genre": best_genre,
        "label": best_label,
        "release_date": best_release_date,
        "score": best_real_sc,
        "cover_url": best_cover,
        "shazam_url": best_shazam_url,
        "sample_sec": round(float(best_item.get("sample_sec") or 0.0), 1),
        "decision": decision,
        "weight": best_w,
        "route": route_txt,
        "votes_detail": votes_detail,
        "alt_candidates": alt_candidates,
    }


def _err_sample(provider: str, sample_sec: float, err: str | None) -> dict:
    return {
        "matched": False,
        "provider": provider,
        "sample_sec": round(float(sample_sec), 1),
        "title": "",
        "artist": "",
        "score": None,
        "error": err or "未命中",
    }


def _recognize_multi_weight(
    video_path: str | Path,
    cache_dir: str | Path,
    duration: float,
    cfg: dict,
    proxy: str | None = None,
    cancel_check: Callable[[], None] | None = None,
    emit: Callable[[str], None] | None = None,
) -> dict:
    """多权重并发识曲（严格按 4 分支执行）：
    Stage 1: 并发提交 Shazam + ACRCloud
      1) 两者都命中且歌名一致 -> 直接采用；
      2) 两者都命中但歌名不一致 -> 抽分散 3 段并发提交 ACRCloud，合并多权重投票；
      3) Shazam 失败 -> 抽分散 3 段并发提交 ACRCloud，合并投票；
      4) ACRCloud 失败 -> 再取另外 3 段提交 Shazam，合并比较投票。
    """
    t_begin = time.monotonic()
    t0 = _initial_sample_offset(duration)
    if emit:
        emit(f"启动多权重并发识曲（时长 {float(duration or 0):.1f}s，首段采样 @ {t0:.1f}s）")
    init_snips = _extract_snippets_at_offsets(video_path, cache_dir, [t0], cancel_check=cancel_check)
    if not init_snips:
        if emit:
            emit("✗ 首段音频抽取失败")
        return {"matched": False, "provider": "multi_weight", "title": "", "artist": "", "display_name": "", "route": "抽取音频失败"}
    sec0, raw0 = init_snips[0]

    # Stage 1: 并发提交给 Shazam 与 ACRCloud
    t_s1 = time.monotonic()
    if emit:
        emit(f"Stage 1 并发请求 Shazam + ACRCloud（@ {sec0:.1f}s，12s MP3 {len(raw0)//1024}KB）…")
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_sh = ex.submit(_call_shazam_one, raw0, sec0, proxy, cancel_check)
        f_acr = ex.submit(_call_acr_one, raw0, sec0, cfg, proxy, cancel_check)
        sh0, sh_err = f_sh.result()
        acr0, acr_err = f_acr.result()
    if cancel_check is not None:
        cancel_check()
    if emit:
        emit(_fmt_sample_log("shazam", sec0, sh0, sh_err))
        emit(_fmt_sample_log("acrcloud", sec0, acr0, acr_err))
        emit(f"Stage 1 耗时 {time.monotonic() - t_s1:.2f}s")

    sh_ok = bool(sh0 and sh0.get("matched"))
    acr_ok = bool(acr0 and acr0.get("matched"))

    # 分支 1：Shazam 与 ACRCloud（含同段并列高分候选）歌名一致 -> 直接采用！
    if sh_ok and acr_ok:
        acr_cands = acr0.get("candidates") if isinstance(acr0.get("candidates"), list) else [acr0]
        matched_acr = next((c for c in acr_cands if titles_match(sh0["title"], c.get("title") or "")), None)
        if matched_acr is not None:
            if emit:
                emit(f"→ 命中分支 1（双引擎歌名一致：{normalize_title_key(sh0['title'])}），无需二次分段，总耗时 {time.monotonic() - t_begin:.2f}s")
            return _merge_weighted_votes([sh0, matched_acr], decision="both_agree", route_prefix="双引擎一致", emit=emit)

    # 准备分散 3 段（开头、中间、结尾，避开首段 t0 与片尾音效）
    tri_offsets = _dispersed_three_offsets(duration, avoid_sec=sec0)
    if emit:
        off_str = ", ".join(f"{x:.1f}s" for x in tri_offsets)
        if sh_ok and acr_ok:
            emit(f"→ 命中分支 2（双引擎歌名分歧：「{sh0['title']}」≠「{acr0['title']}」），抽取分散 3 段 [{off_str}] 并发提交 ACRCloud…")
        elif not sh_ok and cfg.get("configured"):
            emit(f"→ 命中分支 3（Shazam 未命中/失败），抽取分散 3 段 [{off_str}] 并发提交 ACRCloud…")
        else:
            emit(f"→ 命中分支 4（ACRCloud 未命中/失败），抽取分散 3 段 [{off_str}] 提交 Shazam 比较…")
    tri_snips = _extract_snippets_at_offsets(video_path, cache_dir, tri_offsets, cancel_check=cancel_check)

    # 分支 2：Shazam 和 ACRCloud 都命中但歌名不一致 -> 分散 3 段并发提交 ACRCloud 并合并投票
    if sh_ok and acr_ok:
        pool: list[dict] = [sh0, acr0]
        acr_stage_hits: list[dict] = [acr0]
        if tri_snips and cfg.get("configured"):
            t_s2 = time.monotonic()
            with ThreadPoolExecutor(max_workers=len(tri_snips)) as ex:
                futs = [(s, ex.submit(_call_acr_one, b, s, cfg, proxy, cancel_check)) for s, b in tri_snips]
                for s, fut in futs:
                    res_i, err_i = fut.result()
                    if emit:
                        emit(_fmt_sample_log("acrcloud", s, res_i, err_i))
                    if res_i and res_i.get("matched"):
                        acr_stage_hits.append(res_i)
                    pool.append(res_i if res_i else _err_sample("acrcloud", s, err_i))
            if emit:
                emit(f"Stage 2 ACRCloud 3 段并发耗时 {time.monotonic() - t_s2:.2f}s")
        if cancel_check is not None:
            cancel_check()

        # 若 ACRCloud 全 4 段没有任何一条含正规发行元数据（全是无厂牌/无外站 ID 的野生搬运曲），
        # 补跑 Shazam 分散 3 段核验正规原曲，避免多段野生搬运曲靠数量压死正规歌曲
        any_acr_official = any(
            bool(c.get("has_official_meta") or c.get("label"))
            for item in acr_stage_hits
            for c in (item.get("candidates") if isinstance(item.get("candidates"), list) else [item])
        )
        if not any_acr_official and tri_snips:
            if emit:
                emit("→ ACRCloud 全段均无正规发行元数据（疑似野生搬运曲），补跑 Shazam 分散 3 段核验正规原曲…")
            t_s2b = time.monotonic()
            with ThreadPoolExecutor(max_workers=len(tri_snips)) as ex:
                futs = [(s, ex.submit(_call_shazam_one, b, s, proxy, cancel_check)) for s, b in tri_snips]
                for s, fut in futs:
                    res_i, err_i = fut.result()
                    if emit:
                        emit(_fmt_sample_log("shazam", s, res_i, err_i))
                    pool.append(res_i if res_i else _err_sample("shazam", s, err_i))
            if emit:
                emit(f"Stage 2b Shazam 3 段核验耗时 {time.monotonic() - t_s2b:.2f}s（总耗时 {time.monotonic() - t_begin:.2f}s）")
            if cancel_check is not None:
                cancel_check()
            return _merge_weighted_votes(pool, decision="conflict_verified_shazam3", route_prefix="Shazam核验·过滤野生搬运", emit=emit)

        if emit:
            emit(f"总耗时 {time.monotonic() - t_begin:.2f}s")
        return _merge_weighted_votes(pool, decision="conflict_resolved_acr3", route_prefix="双引擎分歧·ACR3段仲裁", emit=emit)

    # 分支 3：Shazam 失败，同 ACRCloud 情况 -> 分散 3 段并发提交 ACRCloud 并合并投票
    if not sh_ok and cfg.get("configured"):
        pool = [acr0 if acr0 else _err_sample("acrcloud", sec0, acr_err)]
        if tri_snips:
            t_s2 = time.monotonic()
            with ThreadPoolExecutor(max_workers=len(tri_snips)) as ex:
                futs = [(s, ex.submit(_call_acr_one, b, s, cfg, proxy, cancel_check)) for s, b in tri_snips]
                for s, fut in futs:
                    res_i, err_i = fut.result()
                    if emit:
                        emit(_fmt_sample_log("acrcloud", s, res_i, err_i))
                    pool.append(res_i if res_i else _err_sample("acrcloud", s, err_i))
            if emit:
                emit(f"Stage 2 ACRCloud 3 段并发耗时 {time.monotonic() - t_s2:.2f}s")
        if cancel_check is not None:
            cancel_check()
        res = _merge_weighted_votes(pool, decision="shazam_failed_acr3", route_prefix="ACR多段共识", emit=emit)
        if res["matched"]:
            if emit:
                emit(f"总耗时 {time.monotonic() - t_begin:.2f}s")
            return res
        # 若首段双双未命中且 ACR 全 4 段也未命中、同时 Shazam 本身未报错（非 429），补试 Shazam 3 段提升召回
        if not acr_ok and not sh_err and tri_snips:
            if emit:
                emit("→ ACRCloud 全 4 段均未命中且 Shazam 通道健康，补试 Shazam 分散 3 段…")
            sh_pool: list[dict] = [sh0 if sh0 else _err_sample("shazam", sec0, sh_err)]
            with ThreadPoolExecutor(max_workers=len(tri_snips)) as ex:
                futs = [(s, ex.submit(_call_shazam_one, b, s, proxy, cancel_check)) for s, b in tri_snips]
                for s, fut in futs:
                    res_i, err_i = fut.result()
                    if emit:
                        emit(_fmt_sample_log("shazam", s, res_i, err_i))
                    sh_pool.append(res_i if res_i else _err_sample("shazam", s, err_i))
            if cancel_check is not None:
                cancel_check()
            res_sh = _merge_weighted_votes(sh_pool, decision="both_missed_shazam3", route_prefix="Shazam多段补救", emit=emit)
            if res_sh["matched"]:
                if emit:
                    emit(f"总耗时 {time.monotonic() - t_begin:.2f}s")
                return res_sh
        if not acr_ok and sh_err and acr_err:
            raise RuntimeError(f"Shazam 与 ACRCloud 均失败（Shazam: {sh_err}；ACR: {acr_err}）")
        if emit:
            emit(f"总耗时 {time.monotonic() - t_begin:.2f}s（未命中）")
        return res

    # 分支 4：ACRCloud 失败（未命中/报错/未配置）-> 再取另外 3 段提交 Shazam 并比较投票
    pool = [sh0 if sh0 else _err_sample("shazam", sec0, sh_err)]
    if tri_snips:
        t_s2 = time.monotonic()
        with ThreadPoolExecutor(max_workers=len(tri_snips)) as ex:
            futs = [(s, ex.submit(_call_shazam_one, b, s, proxy, cancel_check)) for s, b in tri_snips]
            for s, fut in futs:
                res_i, err_i = fut.result()
                if emit:
                    emit(_fmt_sample_log("shazam", s, res_i, err_i))
                pool.append(res_i if res_i else _err_sample("shazam", s, err_i))
        if emit:
            emit(f"Stage 2 Shazam 3 段耗时 {time.monotonic() - t_s2:.2f}s")
    if cancel_check is not None:
        cancel_check()
    res = _merge_weighted_votes(pool, decision="acr_failed_shazam3", route_prefix="Shazam多段共识", emit=emit)
    if emit:
        emit(f"总耗时 {time.monotonic() - t_begin:.2f}s")
    if res["matched"]:
        return res
    if sh_err and acr_err:
        raise RuntimeError(f"ACRCloud 与 Shazam 均失败（ACR: {acr_err}；Shazam: {sh_err}）")
    return res


def recognize_video_bgm(
    video_path: str | Path,
    cache_dir: str | Path = "",
    duration: float = 0.0,
    proxy: str | None = None,
    cancel_check: Callable[[], None] | None = None,
    engine: str | None = None,
    acr_cfg: dict | None = None,
    on_log: Callable[[str], None] | None = None,
) -> dict:
    """对单个视频抽取短片段并联网识别纯歌名（默认多权重并发融合：Shazam + ACRCloud + 3段仲裁）。"""
    cfg = load_acr_config(acr_cfg)
    eff_engine = (engine or cfg["engine"] or "multi_weight").strip()
    if eff_engine not in VALID_ENGINES:
        eff_engine = "multi_weight"

    trace, emit = _make_tracer(on_log)
    if eff_engine == "multi_weight":
        try:
            res = _recognize_multi_weight(
                video_path, cache_dir=cache_dir, duration=duration,
                cfg=cfg, proxy=proxy, cancel_check=cancel_check, emit=emit,
            )
            res["trace"] = trace
            return res
        except Exception as exc:
            emit(f"✗ 异常终止：{exc}")
            setattr(exc, "music_id_trace", trace)
            raise

    if eff_engine == "acrcloud":
        plan = ["acrcloud"]
    elif eff_engine == "shazam_then_acr":
        plan = ["shazam", "acrcloud"] if cfg["configured"] else ["shazam"]
    elif eff_engine == "acr_then_shazam":
        plan = ["acrcloud", "shazam"] if cfg["configured"] else ["shazam"]
    else:
        plan = ["shazam"]

    emit(f"启动单引擎识曲（引擎={eff_engine}，时长 {float(duration or 0):.1f}s）")
    snippets, offsets = _extract_snippets_for_video(
        video_path, cache_dir=cache_dir, duration=duration, cancel_check=cancel_check
    )
    if not snippets:
        emit("✗ 音频抽取失败")
        return {"matched": False, "provider": plan[0], "tried_offsets": offsets, "route": "", "trace": trace}

    last_route = ""
    last_err: Exception | None = None
    for eng_idx, prov in enumerate(plan):
        has_fallback = eng_idx < len(plan) - 1
        try:
            for sec, raw_mp3 in snippets:
                if cancel_check is not None:
                    cancel_check()
                if prov == "acrcloud":
                    raw = _acrcloud_post_bytes(
                        raw_mp3,
                        host=cfg["host"],
                        access_key=cfg["access_key"],
                        access_secret=cfg["access_secret"],
                        proxy=proxy,
                        cancel_check=cancel_check,
                    )
                    parsed = _parse_acrcloud_track(raw, sample_sec=sec)
                    last_route = parsed.get("route") or "ACRCloud"
                else:
                    resp, route_label = _recognize_with_failover(
                        raw_mp3, proxy=proxy, cancel_check=cancel_check
                    )
                    parsed = _parse_shazam_track(resp, sample_sec=sec, route_label=route_label)
                    last_route = route_label
                emit(_fmt_sample_log(prov, sec, parsed, None))
                if parsed.get("matched"):
                    if prov == "acrcloud" and isinstance(parsed.get("candidates"), list) and len(parsed["candidates"]) > 1:
                        parsed["alt_candidates"] = [
                            {
                                "title": clean_song_title(c.get("title") or ""),
                                "artist": str(c.get("artist") or "").strip(),
                                "album": str(c.get("album") or "").strip(),
                                "genre": str(c.get("genre") or "").strip(),
                                "label": str(c.get("label") or "").strip(),
                                "release_date": str(c.get("release_date") or "").strip(),
                                "weight": None,
                                "hits": 1,
                                "total": 1,
                                "score": c.get("score"),
                            }
                            for c in parsed["candidates"][1:4]
                        ]
                    parsed["trace"] = trace
                    return parsed
        except Exception as exc:
            emit(f"  · {prov} 异常：{exc}")
            last_err = exc
            if has_fallback:
                continue
            setattr(exc, "music_id_trace", trace)
            raise

    if last_err is not None and len(plan) == 1:
        setattr(last_err, "music_id_trace", trace)
        raise last_err
    return {
        "matched": False,
        "provider": plan[-1],
        "tried_offsets": offsets,
        "route": last_route,
        "trace": trace,
    }


def extract_music_info(res: dict | None, override_title: str | None = None) -> dict:
    """从识曲结果中抽取可持久化绑定到音频分组的结构化音乐元数据。"""
    if not isinstance(res, dict):
        return {}
    title = (override_title if override_title is not None else (res.get("title") or res.get("display_name") or "")).strip()
    info = {
        "title": title,
        "artist": str(res.get("artist") or "").strip(),
        "album": str(res.get("album") or "").strip(),
        "genre": str(res.get("genre") or "").strip(),
        "label": str(res.get("label") or "").strip(),
        "release_date": str(res.get("release_date") or "").strip(),
        "cover_url": str(res.get("cover_url") or "").strip(),
        "shazam_url": str(res.get("shazam_url") or "").strip(),
        "provider": str(res.get("provider") or "").strip(),
        "route": str(res.get("route") or "").strip(),
        "score": res.get("score"),
    }
    return {k: v for k, v in info.items() if v is not None and v != ""}


def pick_group_representative(members: list[dict]) -> dict | None:
    """从音乐组成员中挑选最适合识曲的 1 个代表视频（优先有音轨、文件存在且时长 20s~180s）。"""
    cands = []
    for m in members:
        p = Path(m.get("path") or "")
        cd = Path(m["cache_dir"]) if m.get("cache_dir") else None
        has_cached_audio = bool(cd and ((cd / "audio.m4a").is_file() or (cd / "audio.wav").is_file()))
        if not has_cached_audio and not p.is_file():
            continue
        if m.get("has_audio") == 0 and not has_cached_audio:
            continue
        dur = float(m.get("duration") or 0.0)
        score = (2 if has_cached_audio else 0) + (2 if 20.0 <= dur <= 180.0 else (1 if dur >= 12.0 else 0))
        cands.append((score, dur, m))
    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return cands[0][2]


def recognize_music_group(
    store,
    group_key: int,
    auto_rename: bool = True,
    force_rename: bool = True,
    proxy: str | None = None,
    cancel_check: Callable[[], None] | None = None,
    engine: str | None = None,
    acr_cfg: dict | None = None,
    on_log: Callable[[str], None] | None = None,
) -> dict:
    """对指定音频分组抽 1 个代表视频进行联网识曲，命中后按需更新分组名。"""
    gkey = int(group_key)
    rows = store.conn.execute(
        "SELECT id, path, name, duration, has_audio, cache_dir FROM videos WHERE music_group = ? ORDER BY id",
        (gkey,),
    ).fetchall()
    members = [dict(r) for r in rows]
    if not members:
        raise ValueError(f"音频分组 #{gkey} 内暂无视频")

    rep = pick_group_representative(members)
    if rep is None:
        raise FileNotFoundError(f"音频分组 #{gkey} 没有可用的有声视频或音频缓存")

    head_line = f"分组 #{gkey} 代表视频：{rep['name']}（时长 {float(rep.get('duration') or 0):.1f}s）"
    if on_log is not None:
        try:
            on_log(head_line)
        except Exception:
            pass
    ts_head = f"[{time.strftime('%H:%M:%S')}] {head_line}"

    try:
        res = recognize_video_bgm(
            rep["path"],
            cache_dir=rep.get("cache_dir") or "",
            duration=float(rep.get("duration") or 0.0),
            proxy=proxy,
            cancel_check=cancel_check,
            engine=engine,
            acr_cfg=acr_cfg,
            on_log=on_log,
        )
    except Exception as exc:
        tr = list(getattr(exc, "music_id_trace", []) or [])
        setattr(exc, "music_id_trace", [ts_head, *tr])
        raise

    res["trace"] = [ts_head, *(res.get("trace") or [])]
    res["group_key"] = gkey
    res["rep_video_id"] = int(rep["id"])
    res["rep_video_name"] = rep["name"]
    res["renamed"] = False

    if res.get("matched") and auto_rename and res.get("display_name"):
        cur = store.conn.execute(
            "SELECT renamed FROM groups WHERE group_type = 'music' AND group_key = ?",
            (gkey,),
        ).fetchone()
        already_renamed = bool(cur["renamed"]) if cur is not None else False
        if force_rename or not already_renamed:
            store.rename_group(
                "music",
                gkey,
                res["display_name"],
                music_info=extract_music_info(res),
            )
            res["renamed"] = True

    return res
