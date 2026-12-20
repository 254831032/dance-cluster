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
import datetime
import hashlib
import hmac
import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable

from . import config as dc_config
from . import ffmpeg as dc_ffmpeg

DEFAULT_ACR_HOST = "identify-cn-north-1.acrcloud.cn"
VALID_ENGINES = (
    "shazam",
    "acrcloud",
    "tencent",
    "shazam_then_acr",
    "acr_then_shazam",
    "shazam_then_tencent",
    "acr_then_tencent",
)

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# 按通道（"direct" 或 proxy URL）维护独立节流与 429 冷却时间
_RATE_LOCK = threading.Lock()
_ROUTE_LAST_TS: dict[str, float] = {}
_ROUTE_COOLDOWN_UNTIL: dict[str, float] = {}
_MIN_ROUTE_GAP_SEC = 3.0
_DEFAULT_429_COOLDOWN_SEC = 45.0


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

    title = str(tr.get("title") or "").strip()
    artist = str(tr.get("subtitle") or "").strip()
    display = f"{title} - {artist}" if artist else title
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
    engine = str(ov.get("engine") if ov.get("engine") is not None else s.get("music_id_engine", "shazam")).strip()
    if engine not in VALID_ENGINES:
        engine = "shazam"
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


def _parse_acrcloud_track(raw: dict | None, sample_sec: float) -> dict:
    st = raw.get("status") if isinstance(raw, dict) else None
    if not isinstance(st, dict) or int(st.get("code", -1)) != 0:
        return {"matched": False, "provider": "acrcloud", "sample_sec": sample_sec, "route": "ACRCloud"}
    md = raw.get("metadata") if isinstance(raw, dict) else None
    music_list = (md.get("music") or []) if isinstance(md, dict) else []
    if not music_list:
        return {"matched": False, "provider": "acrcloud", "sample_sec": sample_sec, "route": "ACRCloud"}

    tr = music_list[0]
    title = str(tr.get("title") or "").strip()
    artists = [str(a.get("name") or "").strip() for a in (tr.get("artists") or []) if isinstance(a, dict) and a.get("name")]
    artist = " / ".join(artists)
    display = f"{title} - {artist}" if (title and artist) else (title or artist)
    album = str((tr.get("album") or {}).get("name") or "").strip() if isinstance(tr.get("album"), dict) else ""
    genres = [str(g.get("name") or "").strip() for g in (tr.get("genres") or []) if isinstance(g, dict) and g.get("name")]
    genre = genres[0] if genres else ""
    score = tr.get("score")
    return {
        "matched": bool(title),
        "provider": "acrcloud",
        "title": title,
        "artist": artist,
        "display_name": display,
        "album": album,
        "genre": genre,
        "score": int(score) if score is not None else None,
        "label": str(tr.get("label") or "").strip(),
        "release_date": str(tr.get("release_date") or "").strip(),
        "sample_sec": sample_sec,
        "route": f"ACRCloud{f' ({score}分)' if score is not None else ''}",
    }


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


def load_tencent_config(override: dict | None = None) -> dict:
    """从全局 settings 读取腾讯云 MPS 音乐识别凭据与 COS 临时桶配置。"""
    s = dc_config.load_settings()
    ov = override or {}
    sid = str(ov.get("secret_id") if ov.get("secret_id") is not None else s.get("tc_secret_id", "")).strip()
    skey = str(ov.get("secret_key") if ov.get("secret_key") is not None else s.get("tc_secret_key", "")).strip()
    bucket = str(ov.get("cos_bucket") if ov.get("cos_bucket") is not None else s.get("tc_cos_bucket", "")).strip()
    region = str(ov.get("cos_region") if ov.get("cos_region") is not None else s.get("tc_cos_region", "")).strip()
    return {
        "secret_id": sid,
        "secret_key": skey,
        "cos_bucket": bucket,
        "cos_region": region,
        "configured": bool(sid and skey),
    }


def _make_requests_proxies(proxy: str | None) -> dict[str, str | None]:
    px = (proxy or "").strip()
    if not px:
        return {"http": None, "https": None}
    if "://" not in px:
        px = "http://" + px
    return {"http": px, "https": px}


def _tc3_post(
    secret_id: str,
    secret_key: str,
    service: str,
    host: str,
    action: str,
    version: str,
    payload_dict: dict,
    region: str = "",
    proxy: str | None = None,
    timeout_sec: float = 15.0,
) -> dict:
    """腾讯云 API 3.0（TC3-HMAC-SHA256）纯 Python 请求。"""
    import requests

    ts = int(time.time())
    date = datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime("%Y-%m-%d")
    payload = json.dumps(payload_dict, separators=(",", ":"), ensure_ascii=False)
    ct = "application/json; charset=utf-8"
    canonical_headers = f"content-type:{ct}\nhost:{host}\nx-tc-action:{action.lower()}\n"
    signed_headers = "content-type;host;x-tc-action"
    hashed_payload = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    canonical_req = f"POST\n/\n\n{canonical_headers}\n{signed_headers}\n{hashed_payload}"
    scope = f"{date}/{service}/tc3_request"
    s2s = (
        f"TC3-HMAC-SHA256\n{ts}\n{scope}\n"
        f"{hashlib.sha256(canonical_req.encode('utf-8')).hexdigest()}"
    )

    def _hmac_sha256(k: bytes, m: str) -> bytes:
        return hmac.new(k, m.encode("utf-8"), hashlib.sha256).digest()

    k_date = _hmac_sha256(("TC3" + secret_key).encode("utf-8"), date)
    k_svc = _hmac_sha256(k_date, service)
    k_sig = _hmac_sha256(k_svc, "tc3_request")
    sig = hmac.new(k_sig, s2s.encode("utf-8"), hashlib.sha256).hexdigest()
    auth = f"TC3-HMAC-SHA256 Credential={secret_id}/{scope}, SignedHeaders={signed_headers}, Signature={sig}"

    headers = {
        "Authorization": auth,
        "Content-Type": ct,
        "Host": host,
        "X-TC-Action": action,
        "X-TC-Timestamp": str(ts),
        "X-TC-Version": version,
    }
    if region:
        headers["X-TC-Region"] = region

    r = requests.post(
        f"https://{host}/",
        data=payload.encode("utf-8"),
        headers=headers,
        timeout=timeout_sec,
        proxies=_make_requests_proxies(proxy),
    )
    data = json.loads(r.content.decode("utf-8", errors="replace"))
    resp = data.get("Response") if isinstance(data, dict) else None
    if not isinstance(resp, dict):
        raise RuntimeError(f"腾讯云返回异常响应（HTTP {r.status_code}）")
    if "Error" in resp and isinstance(resp["Error"], dict):
        err = resp["Error"]
        raise RuntimeError(f"腾讯云 API 错误（{err.get('Code', '')}）：{err.get('Message', '')}")
    return resp


def _tc_cos_auth(secret_id: str, secret_key: str, method: str, uri_path: str, host: str) -> str:
    ts = int(time.time())
    key_time = f"{ts - 60};{ts + 600}"
    sign_key = hmac.new(secret_key.encode("utf-8"), key_time.encode("utf-8"), hashlib.sha1).hexdigest()
    http_str = f"{method.lower()}\n{uri_path}\n\nhost={host.lower()}\n"
    str_to_sign = f"sha1\n{key_time}\n{hashlib.sha1(http_str.encode('utf-8')).hexdigest()}\n"
    sig = hmac.new(sign_key.encode("utf-8"), str_to_sign.encode("utf-8"), hashlib.sha1).hexdigest()
    return (
        f"q-sign-algorithm=sha1&q-ak={secret_id}&q-sign-time={key_time}&q-key-time={key_time}"
        f"&q-header-list=host&q-url-param-list=&q-signature={sig}"
    )


def _tc_cos_list_buckets(secret_id: str, secret_key: str, proxy: str | None = None) -> list[tuple[str, str]]:
    import requests

    host = "service.cos.myqcloud.com"
    auth = _tc_cos_auth(secret_id, secret_key, "GET", "/", host)
    r = requests.get(
        f"https://{host}/",
        headers={"Host": host, "Authorization": auth},
        timeout=10,
        proxies=_make_requests_proxies(proxy),
    )
    if r.status_code != 200:
        raise RuntimeError(f"查询 COS 存储桶失败（HTTP {r.status_code}）")
    root = ET.fromstring(r.content)
    out = []
    for b in root.findall(".//Bucket"):
        name = (b.findtext("Name") or "").strip()
        loc = (b.findtext("Location") or "").strip()
        if name and loc:
            out.append((name, loc))
    return out


def _tc_cos_put_bytes(
    secret_id: str,
    secret_key: str,
    bucket: str,
    region: str,
    obj_key: str,
    raw: bytes,
    proxy: str | None = None,
) -> None:
    import requests

    key = obj_key if obj_key.startswith("/") else "/" + obj_key
    host = f"{bucket}.cos.{region}.myqcloud.com"
    auth = _tc_cos_auth(secret_id, secret_key, "PUT", key, host)
    r = requests.put(
        f"https://{host}{key}",
        data=raw,
        headers={"Host": host, "Authorization": auth, "Content-Type": "audio/mpeg"},
        timeout=15,
        proxies=_make_requests_proxies(proxy),
    )
    if r.status_code not in (200, 201, 204):
        raise RuntimeError(f"上传临时音频到 COS 失败（HTTP {r.status_code}）：{r.text[:160]}")


def _tc_cos_delete_object(
    secret_id: str,
    secret_key: str,
    bucket: str,
    region: str,
    obj_key: str,
    proxy: str | None = None,
) -> None:
    import requests

    key = obj_key if obj_key.startswith("/") else "/" + obj_key
    host = f"{bucket}.cos.{region}.myqcloud.com"
    auth = _tc_cos_auth(secret_id, secret_key, "DELETE", key, host)
    try:
        requests.delete(
            f"https://{host}{key}",
            headers={"Host": host, "Authorization": auth},
            timeout=10,
            proxies=_make_requests_proxies(proxy),
        )
    except Exception:
        pass


def _parse_tencent_tag_item(item: dict, sample_sec: float) -> dict:
    """解析腾讯云 MPS 模板 21（音乐识别）TagSet 条目。"""
    tag_txt = str(item.get("Tag") or "").strip()
    conf = item.get("Confidence")
    spec_raw = str(item.get("SpecialInfo") or "").strip()

    title = ""
    artist = ""
    album = ""
    if spec_raw.startswith("{") or spec_raw.startswith("["):
        try:
            sp = json.loads(spec_raw)
            if isinstance(sp, list) and sp and isinstance(sp[0], dict):
                sp = sp[0]
            if isinstance(sp, dict):
                title = str(
                    sp.get("song_name") or sp.get("SongName") or sp.get("title") or sp.get("name") or ""
                ).strip()
                ar = sp.get("singer_name") or sp.get("SingerName") or sp.get("singer") or sp.get("artist") or sp.get("artists") or ""
                if isinstance(ar, list):
                    artist = " / ".join(str(x.get("name") if isinstance(x, dict) else x).strip() for x in ar if x)
                else:
                    artist = str(ar).strip()
                al = sp.get("album_name") or sp.get("AlbumName") or sp.get("album") or ""
                album = str(al.get("name") if isinstance(al, dict) else al).strip()
        except Exception:
            pass

    if not title:
        title = tag_txt
    if not artist and spec_raw and not (spec_raw.startswith("{") or spec_raw.startswith("[")):
        artist = spec_raw

    display = f"{title} - {artist}" if (title and artist and artist not in title) else (title or artist)
    score = int(round(float(conf))) if conf is not None else None
    return {
        "matched": bool(display),
        "provider": "tencent",
        "title": title,
        "artist": artist,
        "display_name": display,
        "album": album,
        "genre": "",
        "score": score,
        "sample_sec": sample_sec,
        "route": f"腾讯云MPS{f' ({score}分)' if score is not None else ''}",
    }


def _tencent_mps_recognize_bytes(
    audio_bytes: bytes,
    secret_id: str,
    secret_key: str,
    cos_bucket: str = "",
    cos_region: str = "",
    sample_sec: float = 0.0,
    proxy: str | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> dict:
    """临时上传 12s MP3 到腾讯云 COS → 提交 MPS 模板 21 音乐识别 → 轮询结果 → 立刻删除 COS 临时文件。"""
    import requests

    if not secret_id or not secret_key:
        raise RuntimeError("未配置腾讯云 SecretId / SecretKey，请先在「设置」中填写")

    bucket = (cos_bucket or "").strip()
    region = (cos_region or "").strip()
    if not bucket or not region:
        buckets = _tc_cos_list_buckets(secret_id, secret_key, proxy=proxy)
        if not buckets:
            raise RuntimeError(
                "腾讯云 MPS 音乐识别需要一个 COS 存储桶用于临时中转 12 秒音频（用完即删）。"
                "检测到你的账号下暂无 COS 桶，请先到腾讯云 COS 控制台新建一个私有桶，再点识别或填到「设置」中。"
            )
        bucket, region = buckets[0]

    obj_key = f"/_dc_music_id_tmp/{uuid.uuid4().hex}.mp3"
    _tc_cos_put_bytes(secret_id, secret_key, bucket, region, obj_key, audio_bytes, proxy=proxy)
    try:
        submit_payload = {
            "InputInfo": {
                "Type": "COS",
                "CosInputInfo": {
                    "Bucket": bucket,
                    "Region": region,
                    "Object": obj_key,
                },
            },
            "AiAnalysisTask": {
                "Definition": 21,
                "ExtendedParameter": json.dumps({"tag": {"process_type": "1102"}}),
            },
        }
        sub = _tc3_post(
            secret_id, secret_key,
            service="mps", host="mps.tencentcloudapi.com",
            action="ProcessMedia", version="2019-06-12",
            payload_dict=submit_payload, region=region, proxy=proxy,
        )
        task_id = str(sub.get("TaskId") or "").strip()
        if not task_id:
            raise RuntimeError("腾讯云 MPS 未返回 TaskId")

        deadline = time.monotonic() + 50.0
        detail_resp: dict = {}
        while True:
            _sleep_interruptible(1.5, cancel_check=cancel_check)
            detail_resp = _tc3_post(
                secret_id, secret_key,
                service="mps", host="mps.tencentcloudapi.com",
                action="DescribeTaskDetail", version="2019-06-12",
                payload_dict={"TaskId": task_id}, region=region, proxy=proxy,
            )
            status = str(detail_resp.get("Status") or "").upper()
            if status == "FINISH":
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"腾讯云 MPS 任务超时（TaskId={task_id}）")

        wf = detail_resp.get("WorkflowTask") if isinstance(detail_resp.get("WorkflowTask"), dict) else detail_resp
        res_set = wf.get("AiAnalysisResultSet") or []
        tag_items = []
        for entry in res_set:
            if not isinstance(entry, dict):
                continue
            tag_task = entry.get("TagTask") if isinstance(entry.get("TagTask"), dict) else None
            if not tag_task:
                continue
            if str(tag_task.get("Status") or "").upper() == "FAIL":
                raise RuntimeError(f"腾讯云 MPS 识曲失败：{tag_task.get('Message') or tag_task.get('ErrCodeExt') or ''}")
            out = tag_task.get("Output") if isinstance(tag_task.get("Output"), dict) else {}
            ts_list = out.get("TagSet") or []
            if not ts_list and out.get("TagSetFileUrl"):
                try:
                    fr = requests.get(out["TagSetFileUrl"], timeout=10, proxies=_make_requests_proxies(proxy))
                    fjson = json.loads(fr.content.decode("utf-8", errors="replace"))
                    if isinstance(fjson, list):
                        ts_list = fjson
                    elif isinstance(fjson, dict):
                        ts_list = fjson.get("TagSet") or []
                except Exception:
                    pass
            tag_items.extend([x for x in ts_list if isinstance(x, dict)])

        if not tag_items:
            return {"matched": False, "provider": "tencent", "sample_sec": sample_sec, "route": "腾讯云MPS"}

        tag_items.sort(key=lambda x: float(x.get("Confidence") or 0.0), reverse=True)
        return _parse_tencent_tag_item(tag_items[0], sample_sec=sample_sec)
    finally:
        _tc_cos_delete_object(secret_id, secret_key, bucket, region, obj_key, proxy=proxy)


def test_tencent_connection(
    secret_id: str,
    secret_key: str,
    cos_bucket: str = "",
    cos_region: str = "",
    proxy: str | None = None,
) -> dict:
    """零费用校验腾讯云 MPS 模板 21 权限与 COS 存储桶状态。"""
    sid = (secret_id or "").strip()
    skey = (secret_key or "").strip()
    if not sid or not skey:
        return {"ok": False, "error": "SecretId 和 SecretKey 不能为空"}
    try:
        mps_resp = _tc3_post(
            sid, skey,
            service="mps", host="mps.tencentcloudapi.com",
            action="DescribeAIAnalysisTemplates", version="2019-06-12",
            payload_dict={"Definitions": [21]}, proxy=proxy,
        )
    except Exception as exc:
        return {"ok": False, "error": f"MPS 鉴权失败：{exc}"}

    tpls = mps_resp.get("AIAnalysisTemplateSet") or []
    tpl_ok = bool(tpls)
    try:
        buckets = _tc_cos_list_buckets(sid, skey, proxy=proxy)
    except Exception as exc:
        return {"ok": False, "error": f"MPS 模板 21 可用，但查询 COS 存储桶失败：{exc}"}

    b_in = (cos_bucket or "").strip()
    r_in = (cos_region or "").strip()
    if b_in and r_in:
        return {
            "ok": True,
            "mps_ok": tpl_ok,
            "buckets": [{"bucket": b, "region": r} for b, r in buckets],
            "message": f"MPS 音乐识别模板 21 已就绪 · 使用桶 {b_in} ({r_in})",
        }
    if buckets:
        b0, r0 = buckets[0]
        return {
            "ok": True,
            "mps_ok": tpl_ok,
            "buckets": [{"bucket": b, "region": r} for b, r in buckets],
            "detected_bucket": b0,
            "detected_region": r0,
            "message": f"鉴权通过！已自动发现 COS 桶：{b0} ({r0})",
        }
    return {
        "ok": False,
        "mps_ok": tpl_ok,
        "buckets": [],
        "error": "MPS 鉴权已通过（模板 21 可用），但账号下暂无 COS 存储桶。请先在腾讯云 COS 控制台新建一个私有桶（中转 12 秒临时音频用完即删），建好后再点测试即可自动识别。",
    }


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


def recognize_video_bgm(
    video_path: str | Path,
    cache_dir: str | Path = "",
    duration: float = 0.0,
    proxy: str | None = None,
    cancel_check: Callable[[], None] | None = None,
    engine: str | None = None,
    acr_cfg: dict | None = None,
    tc_cfg: dict | None = None,
) -> dict:
    """对单个视频抽取短片段并联网识别 BGM 歌名（支持 Shazam / ACRCloud / 腾讯云 MPS / 双引擎补漏）。"""
    cfg = load_acr_config(acr_cfg)
    tcfg = load_tencent_config(tc_cfg)
    eff_engine = (engine or cfg["engine"] or "shazam").strip()
    if eff_engine not in VALID_ENGINES:
        eff_engine = "shazam"

    if eff_engine == "acrcloud":
        plan = ["acrcloud"]
    elif eff_engine == "tencent":
        plan = ["tencent"]
    elif eff_engine == "shazam_then_acr":
        plan = ["shazam", "acrcloud"] if cfg["configured"] else ["shazam"]
    elif eff_engine == "acr_then_shazam":
        plan = ["acrcloud", "shazam"] if cfg["configured"] else ["shazam"]
    elif eff_engine == "shazam_then_tencent":
        plan = ["shazam", "tencent"] if tcfg["configured"] else ["shazam"]
    elif eff_engine == "acr_then_tencent":
        plan = []
        if cfg["configured"]:
            plan.append("acrcloud")
        if tcfg["configured"]:
            plan.append("tencent")
        if not plan:
            plan = ["shazam"]
    else:
        plan = ["shazam"]

    snippets, offsets = _extract_snippets_for_video(
        video_path, cache_dir=cache_dir, duration=duration, cancel_check=cancel_check
    )
    if not snippets:
        return {"matched": False, "provider": plan[0], "tried_offsets": offsets, "route": ""}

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
                elif prov == "tencent":
                    parsed = _tencent_mps_recognize_bytes(
                        raw_mp3,
                        secret_id=tcfg["secret_id"],
                        secret_key=tcfg["secret_key"],
                        cos_bucket=tcfg["cos_bucket"],
                        cos_region=tcfg["cos_region"],
                        sample_sec=sec,
                        proxy=proxy,
                        cancel_check=cancel_check,
                    )
                    last_route = parsed.get("route") or "腾讯云MPS"
                else:
                    resp, route_label = _recognize_with_failover(
                        raw_mp3, proxy=proxy, cancel_check=cancel_check
                    )
                    parsed = _parse_shazam_track(resp, sample_sec=sec, route_label=route_label)
                    last_route = route_label
                if parsed.get("matched"):
                    return parsed
        except Exception as exc:
            last_err = exc
            if has_fallback:
                continue
            raise

    if last_err is not None and len(plan) == 1:
        raise last_err
    return {
        "matched": False,
        "provider": plan[-1],
        "tried_offsets": offsets,
        "route": last_route,
    }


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

    res = recognize_video_bgm(
        rep["path"],
        cache_dir=rep.get("cache_dir") or "",
        duration=float(rep.get("duration") or 0.0),
        proxy=proxy,
        cancel_check=cancel_check,
        engine=engine,
        acr_cfg=acr_cfg,
    )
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
            store.rename_group("music", gkey, res["display_name"])
            res["renamed"] = True

    return res
