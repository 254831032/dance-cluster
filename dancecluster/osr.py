"""OSR2 / SR6 / TCodeESP32 硬件连接与运动控制引擎。

支持全部主流连接方式：
  - Wi-Fi：UDP（默认 8000）、WebSocket（ws://host[:80]/ws）、TCP（host:port）
  - USB 串口 / 蓝牙 SPP：pyserial 自动扫描 COM 口（默认 115200 波特率）
  - 蓝牙 BLE：bleak 扫描并依次探测 NUS / FFE0 / 机械纪元自定义 GATT 特征

协议遵循 TCode v0.3（SR6 固件实测验证）：
  - <轴><数值 0000..9999>I<毫秒> ...\\n（可选 legacy 3 位 000..999）
  - 轴定义：L0 上下(Stroke) · L1 前后(Surge) · L2 左右(Sway) ·
            R0 扭转(Twist)  · R1 侧倾(Roll)  · R2 俯仰(Pitch)
  - 固件辅助指令：D0(设备ID) / D1(版本) / DSTOP(急停) / #ME-ZERO-GET
  - Wi-Fi HTTP 接口：/systemInfo /settings /zeroPreview/<key>/<us>
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import collections
import hashlib
import json
import math
import os
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from . import config

SR6_AXES = ("L0", "L1", "L2", "R0", "R1", "R2")
AUX_AXES = ("V0", "V1", "A0", "A1", "A2", "A3")
ALL_AXES = SR6_AXES + AUX_AXES

SERVO_ZERO_KEYS = (
    "RightServo_ZERO",
    "LeftServo_ZERO",
    "RightUpperServo_ZERO",
    "LeftUpperServo_ZERO",
    "PitchLeftServo_ZERO",
    "PitchRightServo_ZERO",
    "TwistServo_ZERO",
    "ValveServo_ZERO",
)

DEFAULT_UDP_PORT = 8000
DEFAULT_HTTP_PORT = 80
DEFAULT_BAUD = 115200
DISCOVERY_TOKEN = b"MECHERA_ENHANCER_DISCOVER_V1"

# 蓝牙 BLE GATT 探测顺序（按机械纪元/标准 TCode BLE 优先级）
BLE_PROFILES = (
    (
        "Nordic UART (NUS)",
        "6e400001-b5a3-f393-e0a9-e50e24dcca9e",
        "6e400002-b5a3-f393-e0a9-e50e24dcca9e",
        "6e400003-b5a3-f393-e0a9-e50e24dcca9e",
    ),
    (
        "FFE0 Serial",
        "0000ffe0-0000-1000-8000-00805f9b34fb",
        "0000ffe1-0000-1000-8000-00805f9b34fb",
        "0000ffe1-0000-1000-8000-00805f9b34fb",
    ),
    (
        "机械纪元 BLE",
        "4fafc201-1fb5-459e-8fcc-c5c9c331914b",
        "beb5483e-36e1-4688-b7f5-ea07361b26a8",
        "beb5483e-36e1-4688-b7f5-ea07361b26a8",
    ),
)
BLE_KNOWN_SERVICE_UUIDS = {p[1].lower() for p in BLE_PROFILES}
BLE_PRIORITY_TOKENS = (
    "机械纪元", "mechera", "sr6", "osr", "tcode", "t-code",
    "esp32", "enhancer", "ssr1", "hm-10", "bt05", "ble-uart", "ble uart",
)
BLE_ESPRESSIF_COMPANY_ID = 0x02E5
# 明显非控制器的消费电子厂商 Bluetooth SIG Company ID（Apple/MS/Samsung/Google/Xiaomi/Huawei/Logitech/Sony/Bose 等）
BLE_EXCLUDE_COMPANY_IDS = {
    0x004C,  # Apple (iPhone/Mac/AirPods/Watch/FindMy)
    0x0006,  # Microsoft (Windows/Xbox/SwiftPair)
    0x0075,  # Samsung
    0x00E0,  # Google (FastPair/Android)
    0x038F,  # Xiaomi
    0x027D,  # Huawei
    0x0157,  # Huami / Amazfit
    0x012D,  # Sony
    0x009E,  # Bose
    0x01DA,  # Logitech
    0x00C4,  # LG
    0x0065,  # HP
    0x0087,  # Garmin
    0x0002,  # Intel
}
# 明显非串口透传的 BLE 标准服务前缀（HID键鼠、音频耳机、心率手环、Google/Apple广播等）
BLE_EXCLUDE_SERVICE_PREFIXES = (
    "00001812-",  # HID (键盘/鼠标/手柄)
    "0000180d-",  # Heart Rate (手环/手表)
    "00001814-",  # Running Speed
    "00001816-",  # Cycling Speed
    "0000184e-",  # Audio Stream Control
    "00001850-",  # Published Audio Capabilities
    "0000fe2c-",  # Google Fast Pair
    "0000fd6f-",  # Exposure Notification
    "0000fcb2-",  # Apple / Find My
    "0000fe9f-",  # Google Nearby
    "0000feed-",  # Tile
    "0000febe-",  # Bose
)
BLE_EXCLUDE_NAME_TOKENS = (
    "iphone", "ipad", "macbook", "imac", "airpods", "airtag", "apple", "watch",
    "mi band", "xiaomi", "redmi", "huawei", "honor", "oppo", "vivo", "oneplus",
    "galaxy", "samsung", "pixel", "bravia", "mouse", "keyboard", "headset",
    "headphone", "earbud", "buds", "speaker", "soundbar", "printer", "xbox",
    "playstation", "dualshock", "dualsense", "nintendo", "joy-con", "logitech",
    "razer", "jbl", "bose", "sony", "edifier", "anker", "soundcore", "marshall",
    "beats", "garmin", "amazfit", "fitbit", "tv", "耳机", "音响", "音箱", "键盘",
    "鼠标", "手环", "手表", "电视", "打印机", "手机",
)


# ===================================================================== TCode 编解码
def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def tcode_value(percent: float, legacy: bool = False) -> str:
    """0..100 百分比 -> TCode 数值（默认 4 位 0000..9999，legacy 3 位 000..999）。"""
    p = clamp(float(percent), 0.0, 100.0)
    if legacy:
        return f"{int(round(p * 9.99)):03d}"
    return f"{int(round(p * 99.99)):04d}"


def build_axis_cmd(axis: str, percent: float, interval_ms: int = 100, legacy: bool = False) -> str:
    ms = max(0, int(round(interval_ms)))
    if ms > 0:
        return f"{axis}{tcode_value(percent, legacy)}I{ms}"
    return f"{axis}{tcode_value(percent, legacy)}"


def build_frame(
    values: dict[str, float],
    interval_ms: int = 20,
    axes: tuple[str, ...] | list[str] | None = None,
    legacy: bool = False,
) -> str:
    use = axes or list(values.keys())
    parts = [build_axis_cmd(a, values[a], interval_ms, legacy) for a in use if a in values]
    return " ".join(parts)


# ===================================================================== 传输链路
class BaseLink:
    kind = "base"

    def __init__(self) -> None:
        self.label = ""
        self._closed = False

    @property
    def is_open(self) -> bool:
        return not self._closed

    def send(self, line: str) -> None:
        raise NotImplementedError

    def recv(self, timeout: float = 0.0) -> str:
        return ""

    def close(self) -> None:
        self._closed = True


class UdpLink(BaseLink):
    kind = "udp"

    def __init__(self, host: str, port: int = DEFAULT_UDP_PORT, timeout: float = 0.25):
        super().__init__()
        self.host = host.strip()
        self.port = int(port)
        self.addr = (self.host, self.port)
        self.label = f"UDP {self.host}:{self.port}"
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(timeout)

    def send(self, line: str) -> None:
        if self._closed:
            raise ConnectionError("UDP 连接已关闭")
        data = (line.rstrip("\r\n") + "\n").encode("ascii", "replace")
        self.sock.sendto(data, self.addr)

    def recv(self, timeout: float = 0.0) -> str:
        if self._closed:
            return ""
        self.sock.settimeout(max(0.01, timeout) if timeout > 0 else 0.005)
        try:
            data, _ = self.sock.recvfrom(8192)
            return data.decode("utf-8", "replace").strip()
        except (socket.timeout, OSError):
            return ""

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self.sock.close()
            except Exception:
                pass


class TcpLink(BaseLink):
    kind = "tcp"

    def __init__(self, host: str, port: int = DEFAULT_UDP_PORT, timeout: float = 3.0):
        super().__init__()
        self.host = host.strip()
        self.port = int(port)
        self.label = f"TCP {self.host}:{self.port}"
        self.sock = socket.create_connection((self.host, self.port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(0.1)
        self._buf = b""

    def send(self, line: str) -> None:
        if self._closed:
            raise ConnectionError("TCP 连接已关闭")
        data = (line.rstrip("\r\n") + "\n").encode("ascii", "replace")
        self.sock.sendall(data)

    def recv(self, timeout: float = 0.0) -> str:
        if self._closed:
            return ""
        self.sock.settimeout(max(0.01, timeout) if timeout > 0 else 0.005)
        try:
            chunk = self.sock.recv(8192)
        except (socket.timeout, OSError):
            return ""
        if not chunk:
            return ""
        self._buf += chunk
        if b"\n" in self._buf:
            *lines, self._buf = self._buf.split(b"\n")
            return "\n".join(x.decode("utf-8", "replace").strip() for x in lines if x.strip())
        return ""

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self.sock.close()
            except Exception:
                pass


class WsLink(BaseLink):
    """精简 RFC6455 WebSocket 客户端（零外部依赖，兼容 TCodeESP32 /ws）。"""

    kind = "ws"

    def __init__(self, host: str, port: int = DEFAULT_HTTP_PORT, path: str = "/ws", timeout: float = 3.5):
        super().__init__()
        h = host.strip()
        p = int(port)
        ws_path = path or "/ws"
        # 允许用户直接输入 ws://192.168.1.100:80/ws
        if h.lower().startswith("ws://"):
            rest = h[5:]
            if "/" in rest:
                hp, tail = rest.split("/", 1)
                ws_path = "/" + tail
            else:
                hp = rest
            if ":" in hp:
                h, ps = hp.rsplit(":", 1)
                p = int(ps)
            else:
                h = hp
        if not ws_path.startswith("/"):
            ws_path = "/" + ws_path

        self.host = h
        self.port = p
        self.path = ws_path
        self.label = f"WS ws://{self.host}:{self.port}{self.path}"
        self.sock = socket.create_connection((self.host, self.port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(timeout)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_hdr = f"{self.host}:{self.port}" if self.port != 80 else self.host
        req = (
            f"GET {self.path} HTTP/1.1\r\n"
            f"Host: {host_hdr}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(4096)
            if not chunk:
                self.sock.close()
                raise ConnectionError("WebSocket 握手中断")
            head += chunk
            if len(head) > 16384:
                self.sock.close()
                raise ConnectionError("WebSocket 握手头异常")
        status = head.split(b"\r\n", 1)[0]
        if b"101" not in status:
            self.sock.close()
            raise ConnectionError(f"WebSocket 握手失败：{status.decode('utf-8', 'replace')}")
        expect = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        )
        if expect not in head:
            self.sock.close()
            raise ConnectionError("WebSocket Accept 校验不匹配")
        self._pending = head.split(b"\r\n\r\n", 1)[1]
        self.sock.settimeout(0.05)

    def _send_frame(self, payload: bytes, opcode: int = 0x1) -> None:
        mask = os.urandom(4)
        n = len(payload)
        header = bytearray([0x80 | opcode])
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", n)
        header += mask
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def send(self, line: str) -> None:
        if self._closed:
            raise ConnectionError("WebSocket 已关闭")
        data = (line.rstrip("\r\n") + "\n").encode("ascii", "replace")
        self._send_frame(data, opcode=0x1)

    def recv(self, timeout: float = 0.0) -> str:
        if self._closed:
            return ""
        self.sock.settimeout(max(0.01, timeout) if timeout > 0 else 0.005)
        try:
            buf = self._pending
            self._pending = b""
            if len(buf) < 2:
                buf += self.sock.recv(8192)
            if len(buf) < 2:
                return ""
            opcode = buf[0] & 0x0F
            length = buf[1] & 0x7F
            pos = 2
            if length == 126:
                while len(buf) < 4:
                    buf += self.sock.recv(8192)
                length = struct.unpack(">H", buf[2:4])[0]
                pos = 4
            elif length == 127:
                while len(buf) < 10:
                    buf += self.sock.recv(8192)
                length = struct.unpack(">Q", buf[2:10])[0]
                pos = 10
            while len(buf) < pos + length:
                chunk = self.sock.recv(8192)
                if not chunk:
                    break
                buf += chunk
            payload = buf[pos:pos + length]
            self._pending = buf[pos + length:]
            if opcode == 0x8:
                self.close()
                return ""
            if opcode == 0x9:
                # Ping -> Pong
                try:
                    self._send_frame(payload, opcode=0xA)
                except Exception:
                    pass
                return ""
            return payload.decode("utf-8", "replace").strip()
        except (socket.timeout, OSError):
            return ""

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._send_frame(b"", opcode=0x8)
            except Exception:
                pass
            try:
                self.sock.close()
            except Exception:
                pass


class SerialLink(BaseLink):
    kind = "serial"

    def __init__(self, port: str, baud: int = DEFAULT_BAUD):
        super().__init__()
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("缺少 pyserial 依赖，请执行 pip install pyserial") from exc
        self.port = port.strip()
        self.baud = int(baud)
        self.label = f"USB串口 {self.port} @ {self.baud}"
        self.ser = serial.Serial(
            port=self.port,
            baudrate=self.baud,
            timeout=0.05,
            write_timeout=0.5,
        )
        time.sleep(0.15)
        try:
            self.ser.reset_input_buffer()
        except Exception:
            pass

    def send(self, line: str) -> None:
        if self._closed or not self.ser.is_open:
            raise ConnectionError("串口已关闭")
        data = (line.rstrip("\r\n") + "\n").encode("ascii", "replace")
        self.ser.write(data)
        self.ser.flush()

    def recv(self, timeout: float = 0.0) -> str:
        if self._closed or not self.ser.is_open:
            return ""
        try:
            if timeout <= 0 and self.ser.in_waiting == 0:
                return ""
            old_t = self.ser.timeout
            if timeout > 0:
                self.ser.timeout = timeout
            try:
                lines = []
                first = self.ser.readline()
                if first:
                    lines.append(first.decode("utf-8", "replace").strip())
                while self.ser.in_waiting > 0 and len(lines) < 16:
                    ln = self.ser.readline()
                    if ln:
                        lines.append(ln.decode("utf-8", "replace").strip())
                return "\n".join(x for x in lines if x)
            finally:
                if timeout > 0:
                    self.ser.timeout = old_t
        except Exception:
            return ""

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self.ser.close()
            except Exception:
                pass


class BleLink(BaseLink):
    """基于 bleak 的异步蓝牙 BLE 链路（独立 asyncio 线程 + 最新帧覆盖队列，防 GATT 堆积延迟）。"""

    kind = "ble"

    def __init__(self, address: str, name: str = "", timeout: float = 10.0):
        super().__init__()
        try:
            import bleak  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("缺少 bleak 依赖，请执行 pip install bleak") from exc
        self.address = address.strip()
        self.name = name.strip()
        self.profile_name = ""
        self.write_uuid = ""
        self.notify_uuid = ""
        self._write_without_resp = False
        self.label = f"BLE {self.name or self.address}"

        self._loop = asyncio.new_event_loop()
        self._rx_queue: collections.deque[str] = collections.deque(maxlen=64)
        self._client = None
        self._ready_evt = threading.Event()
        self._connect_err: Exception | None = None
        self._disconnect_reason: str = ""
        self._can_write_with_resp: bool = False
        self._pending_lock = threading.Lock()
        self._pending_line: str | None = None
        self._send_evt: asyncio.Event | None = None
        self._stop_evt: asyncio.Event | None = None

        self._thread = threading.Thread(target=self._run_loop, args=(timeout,), daemon=True)
        self._thread.start()
        if not self._ready_evt.wait(timeout=timeout + 3.0):
            self.close()
            raise TimeoutError("蓝牙 BLE 连接超时")
        if self._connect_err is not None:
            err = self._connect_err
            self.close()
            raise err

    @property
    def is_open(self) -> bool:
        if self._closed or self._client is None:
            return False
        try:
            return bool(self._client.is_connected)
        except Exception:
            return False

    def _on_disconnected(self, _client: Any) -> None:
        """WinRT / 系统蓝牙栈在设备关机、断电或超出范围时触发的底层断连回调。"""
        if not self._disconnect_reason:
            self._disconnect_reason = "蓝牙设备已关机或断开连接"
        self._closed = True
        if not self._loop.is_closed():
            try:
                if self._stop_evt is not None:
                    self._loop.call_soon_threadsafe(self._stop_evt.set)
                if self._send_evt is not None:
                    self._loop.call_soon_threadsafe(self._send_evt.set)
            except Exception:
                pass

    def _on_notify(self, _sender: Any, data: bytearray) -> None:
        try:
            txt = bytes(data).decode("utf-8", "replace").strip()
            if txt:
                self._rx_queue.append(txt)
        except Exception:
            pass

    async def _async_main(self, timeout: float) -> None:
        from bleak import BleakClient

        self._send_evt = asyncio.Event()
        self._stop_evt = asyncio.Event()
        client = BleakClient(
            self.address,
            timeout=timeout,
            disconnected_callback=self._on_disconnected,
        )
        try:
            await client.connect()
            services = client.services
            chosen_profile = None
            chosen_write = None
            chosen_notify = None

            # 1. 按优先级匹配三套标准/机械纪元 GATT 特征
            for prof_name, svc_uuid, w_uuid, n_uuid in BLE_PROFILES:
                svc = services.get_service(svc_uuid)
                if svc is None:
                    continue
                w_char = svc.get_characteristic(w_uuid)
                if w_char is None:
                    continue
                chosen_profile = prof_name
                chosen_write = w_char
                chosen_notify = svc.get_characteristic(n_uuid)
                break

            # 2. 兜底：若未知自定义 BLE 服务，取第一个可写特征
            if chosen_write is None:
                for svc in services:
                    for ch in svc.characteristics:
                        props = set(ch.properties or [])
                        if "write-without-response" in props or "write" in props:
                            chosen_profile = f"Custom ({svc.uuid[:8]})"
                            chosen_write = ch
                            if "notify" in props:
                                chosen_notify = ch
                            break
                    if chosen_write is not None:
                        break

            if chosen_write is None:
                await client.disconnect()
                raise RuntimeError("该蓝牙设备未暴露可写的 TCode GATT 特征")

            self._client = client
            self.profile_name = chosen_profile or "BLE"
            self.write_uuid = chosen_write.uuid
            props = set(chosen_write.properties or [])
            self._can_write_with_resp = "write" in props
            self._write_without_resp = "write-without-response" in props
            self.label = f"BLE {self.name or self.address} ({self.profile_name})"

            if chosen_notify is not None and "notify" in set(chosen_notify.properties or []):
                try:
                    self.notify_uuid = chosen_notify.uuid
                    await client.start_notify(chosen_notify, self._on_notify)
                except Exception:
                    pass

            self._ready_evt.set()

            # 发送循环：每次始终取最新一帧，按 BLE 安全分片 20 字节写入（兼容标准 23B ATT MTU）；
            # 空闲时周期检查连接态并在支持带响应写入时发轻量 D0 探活，设备关机后数秒内立即感知断开。
            chunk_size = 20
            last_io_ok = time.monotonic()
            consecutive_err = 0
            while not self._stop_evt.is_set() and not self._closed and client.is_connected:
                timed_out = False
                try:
                    await asyncio.wait_for(self._send_evt.wait(), timeout=1.2)
                except asyncio.TimeoutError:
                    timed_out = True
                self._send_evt.clear()
                if self._stop_evt.is_set() or self._closed or not client.is_connected:
                    break

                if timed_out:
                    # 空闲超过 3.5s：若特征支持 write-with-response，发一次无动作探活 D0 确认远端是否关机
                    if self._can_write_with_resp and (time.monotonic() - last_io_ok >= 3.5):
                        try:
                            await asyncio.wait_for(
                                client.write_gatt_char(self.write_uuid, b"D0\n", response=True),
                                timeout=2.5,
                            )
                            last_io_ok = time.monotonic()
                            consecutive_err = 0
                        except Exception as exc:
                            self._disconnect_reason = f"蓝牙心跳超时（设备已关机或断开）：{exc}"
                            self._closed = True
                            break
                    continue

                with self._pending_lock:
                    line = self._pending_line
                    self._pending_line = None
                if not line:
                    continue
                payload = (line.rstrip("\r\n") + "\n").encode("ascii", "replace")
                chunks = [payload[i:i + chunk_size] for i in range(0, len(payload), chunk_size)]
                try:
                    for idx, part in enumerate(chunks):
                        await asyncio.wait_for(
                            client.write_gatt_char(
                                self.write_uuid,
                                part,
                                response=not self._write_without_resp,
                            ),
                            timeout=2.5,
                        )
                        if idx + 1 < len(chunks):
                            await asyncio.sleep(0.001)
                    last_io_ok = time.monotonic()
                    consecutive_err = 0
                except Exception as exc:
                    if not client.is_connected or self._closed:
                        self._disconnect_reason = "蓝牙设备已断开"
                        self._closed = True
                        break
                    # 部分设备不支持 write-without-response，仅首次自动切回 response=True 重试
                    if self._write_without_resp and self._can_write_with_resp:
                        self._write_without_resp = False
                        try:
                            for idx, part in enumerate(chunks):
                                await asyncio.wait_for(
                                    client.write_gatt_char(self.write_uuid, part, response=True),
                                    timeout=2.5,
                                )
                                if idx + 1 < len(chunks):
                                    await asyncio.sleep(0.001)
                            last_io_ok = time.monotonic()
                            consecutive_err = 0
                            continue
                        except Exception as exc2:
                            exc = exc2
                    consecutive_err += 1
                    if not client.is_connected or consecutive_err >= 2:
                        self._disconnect_reason = f"蓝牙写入失败（设备已关机或断连）：{exc}"
                        self._closed = True
                        break
        except Exception as exc:
            self._connect_err = exc
            self._ready_evt.set()
        finally:
            self._closed = True
            try:
                if client.is_connected:
                    await asyncio.wait_for(client.disconnect(), timeout=2.0)
            except Exception:
                pass

    def _run_loop(self, timeout: float) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._async_main(timeout))
        finally:
            try:
                self._loop.close()
            except Exception:
                pass

    def send(self, line: str) -> None:
        if not self.is_open:
            raise ConnectionError(self._disconnect_reason or "蓝牙 BLE 未连接")
        with self._pending_lock:
            self._pending_line = line
        if self._send_evt is not None and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._send_evt.set)
            except Exception as exc:
                self._closed = True
                raise ConnectionError(f"蓝牙发送通道已关闭：{exc}") from exc

    def recv(self, timeout: float = 0.0) -> str:
        if timeout > 0 and not self._rx_queue:
            end = time.time() + timeout
            while time.time() < end and not self._rx_queue and not self._closed:
                time.sleep(0.015)
        items = []
        while self._rx_queue:
            items.append(self._rx_queue.popleft())
        return "\n".join(items)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._stop_evt is not None and not self._loop.is_closed():
                try:
                    self._loop.call_soon_threadsafe(self._stop_evt.set)
                    if self._send_evt is not None:
                        self._loop.call_soon_threadsafe(self._send_evt.set)
                except Exception:
                    pass
            if self._thread.is_alive() and threading.current_thread() is not self._thread:
                self._thread.join(timeout=2.0)


# ===================================================================== 设备扫描与 HTTP 探测
def list_serial_ports() -> list[dict]:
    """枚举本机可用 COM 口，自动标记疑似 ESP32 / CH340 / CP210x / 蓝牙 SPP 设备。"""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    out = []
    for p in list_ports.comports():
        desc = str(p.description or "")
        hwid = str(p.hwid or "")
        mfr = str(getattr(p, "manufacturer", "") or "")
        low = f"{desc} {hwid} {mfr}".lower()
        likely = any(
            k in low
            for k in ("ch340", "cp210", "ftdi", "esp32", "silicon labs", "wch", "usb serial", "usb 串行", "bluetooth", "蓝牙", "jtag", "cdc")
        )
        out.append({
            "port": p.device,
            "description": desc,
            "hwid": hwid,
            "vid": f"0x{p.vid:04X}" if p.vid is not None else "",
            "pid": f"0x{p.pid:04X}" if p.pid is not None else "",
            "likely": likely,
        })
    out.sort(key=lambda x: (not x["likely"], x["port"]))
    return out


def probe_http_device(host: str, http_port: int = DEFAULT_HTTP_PORT, timeout: float = 1.6) -> dict:
    """探测 TCodeESP32 / SR6 固件自带 HTTP 接口（/systemInfo 与 /settings）。"""
    base = f"http://{host.strip()}:{int(http_port)}"

    def _get(path: str):
        req = urllib.request.Request(base + path, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        return json.loads(raw.decode("utf-8", "replace")) if raw.strip() else {}

    res: dict[str, Any] = {"ok": False, "host": host.strip(), "http_port": int(http_port)}
    try:
        info = _get("/systemInfo")
        res["system_info"] = info
        res["ok"] = True
    except Exception as exc:
        res["info_error"] = str(exc)
    try:
        settings = _get("/settings")
        res["settings"] = settings
        res["ok"] = True
        res["friendly_name"] = settings.get("friendlyName") or ""
        res["udp_port"] = int(settings.get("udpServerPort") or DEFAULT_UDP_PORT)
        res["web_port"] = int(settings.get("webServerPort") or DEFAULT_HTTP_PORT)
        res["tcode_version"] = settings.get("TCodeVersion") or ""
        res["zero"] = {k: settings[k] for k in SERVO_ZERO_KEYS if k in settings}
    except Exception as exc:
        res["settings_error"] = str(exc)
    return res


def discover_wifi_devices(timeout_s: float = 1.4, port: int = DEFAULT_UDP_PORT) -> list[dict]:
    """局域网扫描 OSR/SR6/增强器：UDP 广播发现 + mDNS 主机名解析 + HTTP 探测。"""
    found: dict[str, dict] = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.settimeout(0.18)
    targets = [
        ("255.255.255.255", int(port)),
        ("192.168.69.1", int(port)),
        ("192.168.1.1", int(port)),
        ("192.168.4.1", int(port)),
    ]
    deadline = time.time() + clamp(timeout_s, 0.4, 3.0)
    try:
        while time.time() < deadline:
            for addr in targets:
                for payload in (DISCOVERY_TOKEN, b"D0\n"):
                    try:
                        sock.sendto(payload, addr)
                    except OSError:
                        pass
            try:
                data, peer = sock.recvfrom(2048)
            except (socket.timeout, OSError):
                continue
            if data:
                ip, rport = peer[0], int(peer[1])
                reply = data.decode("utf-8", "replace").strip()[:120]
                found[ip] = {"host": ip, "port": rport, "reply": reply, "source": "udp"}
    finally:
        sock.close()

    # 补充 mDNS 常见域名探测（SR6 固件启用了 ESPmDNS）
    for mdns_host in ("tcode.local", "sr6.local", "osr.local"):
        try:
            ip = socket.gethostbyname(mdns_host)
            if ip and ip not in found:
                found[ip] = {"host": ip, "port": int(port), "reply": mdns_host, "source": "mdns"}
        except OSError:
            pass

    # 对发现的 IP 快速补抓 /settings 友好名称
    out = []
    for ip, item in sorted(found.items()):
        probe = probe_http_device(ip, DEFAULT_HTTP_PORT, timeout=0.6)
        if probe.get("ok"):
            item["friendly_name"] = probe.get("friendly_name") or item.get("reply") or ""
            item["udp_port"] = probe.get("udp_port") or item["port"]
            item["tcode_version"] = probe.get("tcode_version") or ""
        out.append(item)
    return out


def scan_ble_devices(timeout_s: float = 4.0, show_all: bool = False) -> dict:
    """扫描周边蓝牙 BLE 设备，智能过滤手机/耳机/键鼠/手表等无关广播。

    默认（show_all=False）仅保留命中 GATT 服务 UUID、设备名关键词或 ESP32 厂商 ID 的设备；
    show_all=True 时返回全部具名设备（仍按匹配优先级排序，消费电子排在末尾）。
    """
    try:
        from bleak import BleakScanner
    except ImportError as exc:
        raise RuntimeError("缺少 bleak 依赖，请执行 pip install bleak") from exc

    async def _scan():
        return await BleakScanner.discover(timeout=clamp(timeout_s, 1.5, 10.0), return_adv=True)

    # 在独立线程中运行 WinRT BLE 扫描，避免主线程/STA COM 套件冲突
    result_box: dict[str, Any] = {}

    def _runner():
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            result_box["data"] = loop.run_until_complete(_scan())
        except Exception as exc:
            result_box["error"] = exc
        finally:
            loop.close()

    t = threading.Thread(target=_runner, name="osr-ble-scan", daemon=True)
    t.start()
    t.join(timeout=clamp(timeout_s, 1.5, 10.0) + 6.0)
    if "error" in result_box:
        raise result_box["error"]
    if "data" not in result_box:
        raise TimeoutError("蓝牙 BLE 扫描超时")
    discovered = result_box["data"]

    items = []
    filtered_out = 0
    for addr, pair in discovered.items():
        dev, adv = pair
        name = str(dev.name or getattr(adv, "local_name", "") or "").strip()
        rssi = getattr(adv, "rssi", None)
        uuids = [str(u).lower() for u in (getattr(adv, "service_uuids", None) or [])]
        mfr_ids = set((getattr(adv, "manufacturer_data", None) or {}).keys())
        low = name.lower()

        uuid_hit = any(u in BLE_KNOWN_SERVICE_UUIDS for u in uuids)
        name_hit = any(tok in low for tok in BLE_PRIORITY_TOKENS)
        esp_hit = BLE_ESPRESSIF_COMPANY_ID in mfr_ids

        is_excluded = (
            (not uuid_hit and not name_hit)
            and (
                bool(mfr_ids & BLE_EXCLUDE_COMPANY_IDS)
                or any(u.startswith(BLE_EXCLUDE_SERVICE_PREFIXES) for u in uuids)
                or (bool(low) and any(tok in low for tok in BLE_EXCLUDE_NAME_TOKENS))
            )
        )

        is_match = (uuid_hit or name_hit or esp_hit) and not is_excluded
        reasons = []
        if uuid_hit:
            reasons.append("TCode/串口UUID")
        if name_hit:
            reasons.append("名称匹配")
        if esp_hit:
            reasons.append("ESP32")

        if not show_all:
            if not is_match:
                filtered_out += 1
                continue
        else:
            # 全部模式也跳过完全没名字且无串口 UUID 的随机隐私广播包（如附近大量 iPhone 随机 MAC）
            if not name and not is_match:
                filtered_out += 1
                continue

        items.append({
            "address": str(dev.address or addr),
            "name": name or "(未命名设备)",
            "rssi": int(rssi) if rssi is not None else -999,
            "matched": is_match,
            "excluded": is_excluded,
            "reason": " · ".join(reasons),
            "service_uuids": uuids[:4],
        })

    items.sort(
        key=lambda x: (
            not x["matched"],
            x["excluded"],
            -(x["rssi"] if x["rssi"] > -999 else -999),
            x["name"],
        )
    )
    return {
        "devices": items,
        "total_scanned": len(discovered),
        "filtered_out": filtered_out,
    }


# ===================================================================== 运动控制管理器
def _default_axis_cfg() -> dict[str, dict]:
    return {
        a: {
            "enabled": True,
            "invert": False,
            "min": 0.0,
            "max": 100.0,
            "scale": 100.0,
            "max_speed": 0.0,  # 单轴独立限速（%/秒，0 表示跟随全局限速）
        }
        for a in SR6_AXES
    }


def _default_osr_config() -> dict:
    return {
        "transport": "udp",          # udp | ws | tcp | serial | ble
        "host": "192.168.1.1",
        "port": DEFAULT_UDP_PORT,
        "http_port": DEFAULT_HTTP_PORT,
        "ws_path": "/ws",
        "serial_port": "",
        "baud": DEFAULT_BAUD,
        "ble_address": "",
        "ble_name": "",
        "legacy": False,             # False=4位 0000..9999 (SR6/TCode0.3), True=3位 000..999 (旧OSR2)
        "interval_ms": 15,           # 发送周期 ms (10..50)
        "global_scale": 100.0,       # 全局行程缩放 0..150 (%)
        "limit_mode": "map",         # map=按[下限,上限]等比映射保留波形层次 | clamp=硬截断
        "rate_limit": True,          # 机械纪元风格软件速率限幅（默认开启，防猛冲护舵机）
        "max_strokes_per_sec": 4.0,  # 限速开启时的最大往返速度（次/秒，1次往返≈200%行程）
        "workspace_guard": True,     # 机械工作空间护栏（L0 极限端平滑收束 R1/R2 倾角，防舵机撞限位）
        "soft_ramp_sec": 1.0,        # 起播/恢复/跳转时的安全缓启时长（秒，0=关闭，默认 1.0s）
        "axes": _default_axis_cfg(),
    }


class OsrManager:
    """单例 OSR 硬件连接与 60~100Hz 后台运动驱动器。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._link: BaseLink | None = None
        self._cfg: dict = self._load_cfg()
        self._target: dict[str, float] = {a: 50.0 for a in SR6_AXES}
        self._current: dict[str, float] = {a: 50.0 for a in SR6_AXES}
        self._last_sent_vals: dict[str, float] = {a: -999.0 for a in SR6_AXES}
        self._mode: str = "idle"     # idle | tracking | pattern
        self._source: str = ""       # editor | player | detail | compare | test | manual | pattern
        self._last_target_at: float = 0.0
        self._last_full_at: float = 0.0
        self._ramp_active: bool = False
        self._ramp_start_at: float = 0.0
        self._ramp_start_pos: dict[str, float] = {a: 50.0 for a in SR6_AXES}
        self._pattern: dict | None = None
        self._sent_frames: int = 0
        self._last_cmd: str = ""
        self._last_error: str = ""
        self._device_info: dict = {}
        self._logs: collections.deque[str] = collections.deque(maxlen=80)
        self._stop_worker = threading.Event()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    # ---------- 配置持久化 ----------
    def _load_cfg(self) -> dict:
        base = _default_osr_config()
        saved = config.load_settings().get("osr")
        if isinstance(saved, dict):
            for k, v in saved.items():
                if k == "axes" and isinstance(v, dict):
                    for ax in SR6_AXES:
                        if isinstance(v.get(ax), dict):
                            base["axes"][ax].update(v[ax])
                elif k in base:
                    base[k] = v
        return base

    def _save_cfg(self) -> None:
        try:
            s = config.load_settings()
            s["osr"] = self._cfg
            config.save_settings(s)
        except Exception:
            pass

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self._logs.append(f"[{ts}] {msg}")

    def _check_link_alive_locked(self) -> bool:
        """检查底层链路是否依然存活；若远端已关机/掉线，立即清理状态并记录日志。"""
        if self._link is None:
            return False
        if self._link.is_open:
            return True
        old = self._link
        reason = getattr(old, "_disconnect_reason", "") or "设备已关机或连接中断"
        self._link = None
        self._mode = "idle"
        self._source = ""
        self._pattern = None
        self._last_error = reason
        try:
            old.close()
        except Exception:
            pass
        self._log(f"连接已自动断开：{old.label}（{reason}）")
        return False

    # ---------- 状态与配置 ----------
    def status(self) -> dict:
        with self._lock:
            connected = self._check_link_alive_locked()
            return {
                "ok": True,
                "connected": connected,
                "transport": self._link.kind if connected and self._link else self._cfg["transport"],
                "label": self._link.label if connected and self._link else "",
                "mode": self._mode if connected else "disconnected",
                "source": self._source if connected else "",
                "axes": {a: round(self._current[a], 2) for a in SR6_AXES},
                "target": {a: round(self._target[a], 2) for a in SR6_AXES},
                "sent_frames": self._sent_frames,
                "last_cmd": self._last_cmd,
                "last_error": self._last_error,
                "device_info": self._device_info,
                "config": self._cfg,
                "logs": list(self._logs),
            }

    def update_config(self, patch: dict) -> dict:
        with self._lock:
            if not isinstance(patch, dict):
                return self.status()
            for k in (
                "transport", "host", "ws_path", "serial_port", "ble_address", "ble_name",
            ):
                if k in patch:
                    self._cfg[k] = str(patch[k] or "").strip()
            for k, lo, hi in (
                ("port", 1, 65535),
                ("http_port", 1, 65535),
                ("baud", 9600, 2000000),
                ("interval_ms", 10, 100),
            ):
                if k in patch:
                    try:
                        self._cfg[k] = int(clamp(int(patch[k]), lo, hi))
                    except Exception:
                        pass
            if "legacy" in patch:
                self._cfg["legacy"] = bool(patch["legacy"])
            if "rate_limit" in patch:
                self._cfg["rate_limit"] = bool(patch["rate_limit"])
            if "limit_mode" in patch:
                lm = str(patch["limit_mode"] or "map").strip().lower()
                if lm in ("map", "clamp"):
                    self._cfg["limit_mode"] = lm
            if "global_scale" in patch:
                try:
                    self._cfg["global_scale"] = float(clamp(float(patch["global_scale"]), 0.0, 150.0))
                except Exception:
                    pass
            if "max_strokes_per_sec" in patch:
                try:
                    self._cfg["max_strokes_per_sec"] = float(clamp(float(patch["max_strokes_per_sec"]), 0.1, 10.0))
                except Exception:
                    pass
            if "workspace_guard" in patch:
                self._cfg["workspace_guard"] = bool(patch["workspace_guard"])
            if "soft_ramp_sec" in patch:
                try:
                    self._cfg["soft_ramp_sec"] = float(clamp(float(patch["soft_ramp_sec"]), 0.0, 3.0))
                except Exception:
                    pass
            if isinstance(patch.get("axes"), dict):
                for ax in SR6_AXES:
                    ac = patch["axes"].get(ax)
                    if not isinstance(ac, dict):
                        continue
                    dst = self._cfg["axes"][ax]
                    if "enabled" in ac:
                        dst["enabled"] = bool(ac["enabled"])
                    if "invert" in ac:
                        dst["invert"] = bool(ac["invert"])
                    if "min" in ac:
                        dst["min"] = float(clamp(float(ac["min"]), 0.0, 100.0))
                    if "max" in ac:
                        dst["max"] = float(clamp(float(ac["max"]), 0.0, 100.0))
                    if dst["min"] > dst["max"]:
                        dst["min"], dst["max"] = dst["max"], dst["min"]
                    if "scale" in ac:
                        dst["scale"] = float(clamp(float(ac["scale"]), 0.0, 200.0))
                    if "max_speed" in ac:
                        try:
                            dst["max_speed"] = float(clamp(float(ac["max_speed"]), 0.0, 1000.0))
                        except Exception:
                            pass
            self._save_cfg()
            return self.status()

    # ---------- 连接与断开 ----------
    def connect(self, params: dict | None = None) -> dict:
        if params:
            self.update_config(params)
        self.disconnect(silent=True)

        with self._lock:
            cfg = dict(self._cfg)
            transport = (cfg.get("transport") or "udp").lower()

        try:
            if transport == "udp":
                host = cfg.get("host") or ""
                if not host:
                    raise ValueError("请输入设备 IP 或主机名")
                link: BaseLink = UdpLink(host, int(cfg.get("port") or DEFAULT_UDP_PORT))
            elif transport == "tcp":
                host = cfg.get("host") or ""
                if not host:
                    raise ValueError("请输入设备 IP 或主机名")
                link = TcpLink(host, int(cfg.get("port") or DEFAULT_UDP_PORT))
            elif transport == "ws":
                host = cfg.get("host") or ""
                if not host:
                    raise ValueError("请输入设备 IP 或 ws:// 地址")
                link = WsLink(host, int(cfg.get("http_port") or DEFAULT_HTTP_PORT), cfg.get("ws_path") or "/ws")
            elif transport == "serial":
                port = cfg.get("serial_port") or ""
                if not port:
                    raise ValueError("请选择串口 COM 口")
                link = SerialLink(port, int(cfg.get("baud") or DEFAULT_BAUD))
            elif transport == "ble":
                addr = cfg.get("ble_address") or ""
                if not addr:
                    raise ValueError("请先扫描并选择蓝牙设备")
                link = BleLink(addr, cfg.get("ble_name") or "")
            else:
                raise ValueError(f"不支持的连接类型：{transport}")
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
                self._log(f"连接失败：{exc}")
            return {"ok": False, "error": str(exc), **self.status()}

        # 连接后探测设备标识并发送安全中位保持（避免上电猛冲）
        info: dict = {}
        try:
            link.send("D1")
            reply = link.recv(0.25)
            if reply:
                info["tcode_reply"] = reply
        except Exception:
            pass

        if transport in ("udp", "tcp", "ws") and cfg.get("host"):
            hp = probe_http_device(cfg["host"], int(cfg.get("http_port") or DEFAULT_HTTP_PORT), timeout=0.9)
            if hp.get("ok"):
                info.update({
                    "friendly_name": hp.get("friendly_name", ""),
                    "tcode_version": hp.get("tcode_version", ""),
                    "udp_port": hp.get("udp_port"),
                    "zero": hp.get("zero", {}),
                })

        with self._lock:
            self._link = link
            self._last_error = ""
            self._device_info = info
            self._sent_frames = 0
            self._mode = "idle"
            self._source = ""
            self._pattern = None
            self._ramp_active = False
            for a in SR6_AXES:
                self._target[a] = 50.0
                self._current[a] = 50.0
                self._last_sent_vals[a] = -999.0
            self._log(f"已连接：{link.label}")
            if info.get("tcode_reply"):
                self._log(f"设备响应：{info['tcode_reply']}")
            if info.get("friendly_name"):
                self._log(f"固件信息：{info['friendly_name']} ({info.get('tcode_version', '')})")
        return self.status()

    def disconnect(self, silent: bool = False) -> dict:
        with self._lock:
            link = self._link
            self._link = None
            self._mode = "idle"
            self._source = ""
            self._pattern = None
            self._ramp_active = False
        if link is not None:
            try:
                cmd = build_frame(self._current, 60, SR6_AXES, bool(self._cfg.get("legacy")))
                if cmd:
                    link.send(cmd)
            except Exception:
                pass
            try:
                link.close()
            except Exception:
                pass
            if not silent:
                with self._lock:
                    self._log(f"已断开：{link.label}")
        return self.status()

    # ---------- 运动指令 ----------
    def _axis_max_pos_per_sec(self, axis: str) -> float:
        """返回某轴允许的最大变化速率（%/秒）。0 或未开启限速返回极大值。"""
        ac = self._cfg["axes"].get(axis) or {}
        per_ax = float(ac.get("max_speed") or 0.0)
        rate_limit = bool(self._cfg.get("rate_limit", True))
        # 与机械纪元控制终端一致：1 次往返 ≈ 200% 行程（也可按每轴单独设置更低的 %/秒 上限）
        global_cap = float(self._cfg.get("max_strokes_per_sec", 4.0)) * 200.0 if rate_limit else 0.0
        if per_ax > 0.0 and global_cap > 0.0:
            return min(per_ax, global_cap)
        if per_ax > 0.0:
            return per_ax
        if global_cap > 0.0:
            return global_cap
        return 1e9

    def _transform_axis(self, axis: str, raw_percent: float) -> float:
        ac = self._cfg["axes"].get(axis)
        if not ac:
            return clamp(float(raw_percent), 0.0, 100.0)
        lo = float(ac.get("min", 0.0))
        hi = float(ac.get("max", 100.0))
        if lo > hi:
            lo, hi = hi, lo
        if not ac.get("enabled", True):
            return clamp(50.0, lo, hi)
        p = clamp(float(raw_percent), 0.0, 100.0)
        if ac.get("invert", False):
            p = 100.0 - p
        scale = float(ac.get("scale", 100.0)) / 100.0
        gscale = float(self._cfg.get("global_scale", 100.0)) / 100.0
        p = clamp(50.0 + (p - 50.0) * scale * gscale, 0.0, 100.0)
        if str(self._cfg.get("limit_mode", "map")) == "map":
            # 机械纪元风格区间映射：把 [0, 100] 完整等比映射到安全限位 [lo, hi]，保留全部波峰波谷层次
            return clamp(lo + (hi - lo) * (p / 100.0), lo, hi)
        return clamp(p, lo, hi)

    def _apply_workspace_guard(self, vals: dict[str, float]) -> dict[str, float]:
        """机械工作空间护栏（参考 deep-osr-v1 Section 7.8）：
        L0 处于中间区间 [25, 75] 时 R1/R2 保留 100% 倾角；
        当 L0 靠近顶/底极限（<25 或 >75）时，按平滑余弦包络同比收束 (R1, R2) 合成倾角半径（最低 45%），
        防止大行程叠加极限俯仰/侧倾导致舵机连杆顶死或打齿。
        """
        if not bool(self._cfg.get("workspace_guard", True)):
            return vals
        l0 = float(vals.get("L0", 50.0))
        l0_norm = abs(l0 - 50.0) / 50.0
        if l0_norm <= 0.50:
            return vals
        u = min(1.0, (l0_norm - 0.50) / 0.50)
        budget = 0.45 + 0.55 * 0.5 * (1.0 + math.cos(math.pi * u))
        d_r1 = float(vals.get("R1", 50.0)) - 50.0
        d_r2 = float(vals.get("R2", 50.0)) - 50.0
        rad = math.hypot(d_r1, d_r2)
        max_rad = 50.0 * budget
        if rad > max_rad and rad > 1e-6:
            k = max_rad / rad
            out = dict(vals)
            out["R1"] = clamp(50.0 + d_r1 * k, 0.0, 100.0)
            out["R2"] = clamp(50.0 + d_r2 * k, 0.0, 100.0)
            return out
        return vals

    def _arm_soft_ramp_locked(self, now: float) -> None:
        ramp_sec = float(self._cfg.get("soft_ramp_sec", 1.0) or 0.0)
        if ramp_sec > 0.01:
            self._ramp_active = True
            self._ramp_start_at = now
            self._ramp_start_pos = dict(self._current)
        else:
            self._ramp_active = False

    def set_axes(
        self,
        values: dict[str, float],
        source: str = "manual",
        interval_ms: int | None = None,
        immediate: bool = False,
    ) -> dict:
        """设置目标 6 轴百分比（0..100），由后台驱动线程按限速与周期平滑下发。"""
        with self._lock:
            if not self._check_link_alive_locked():
                return {"ok": False, "connected": False, "error": self._last_error or "设备未连接"}
            now = time.monotonic()
            prev_mode = self._mode
            prev_source = self._source
            prev_at = self._last_target_at
            self._pattern = None
            self._mode = "tracking"
            self._source = source
            self._last_target_at = now
            # 非手动拖动且从空闲/暂停/切源/超 350ms 停顿恢复时，自动触发安全缓启（防突然猛抽）
            if not immediate and source != "manual":
                if prev_mode != "tracking" or prev_source != source or (now - prev_at) > 0.35:
                    self._arm_soft_ramp_locked(now)
            else:
                self._ramp_active = False
            for k, v in values.items():
                ak = str(k).upper()
                if ak in self._target:
                    try:
                        self._target[ak] = clamp(float(v), 0.0, 100.0)
                    except (TypeError, ValueError):
                        pass
            if immediate:
                base_ms = int(interval_ms if interval_ms is not None else max(35, int(self._cfg.get("interval_ms", 15)) + 5))
                raw_out = {a: self._transform_axis(a, self._target[a]) for a in SR6_AXES}
                guarded = self._apply_workspace_guard(raw_out)
                out = {}
                safe_ms = base_ms
                for a in SR6_AXES:
                    val = guarded[a]
                    cap = self._axis_max_pos_per_sec(a)
                    if cap < 1e8:
                        need_ms = int(math.ceil(abs(val - self._current[a]) / max(cap, 10.0) * 1000.0))
                        safe_ms = max(safe_ms, min(2000, need_ms))
                    self._current[a] = val
                    self._last_sent_vals[a] = val
                    out[a] = val
                self._emit_locked(build_frame(out, safe_ms, SR6_AXES, bool(self._cfg.get("legacy"))))
                self._last_full_at = now
            return {"ok": True, "connected": True}

    def send_raw(self, command: str) -> dict:
        cmd = str(command or "").strip()
        if not cmd:
            return {"ok": False, "error": "指令不能为空"}
        with self._lock:
            if not self._check_link_alive_locked():
                return {"ok": False, "error": self._last_error or "设备未连接"}
            try:
                assert self._link is not None
                self._link.send(cmd)
                self._sent_frames += 1
                self._last_cmd = cmd
                self._log(f"TX: {cmd}")
                reply = self._link.recv(0.25)
                if reply:
                    self._log(f"RX: {reply}")
                return {"ok": True, "command": cmd, "reply": reply}
            except Exception as exc:
                self._last_error = str(exc)
                self._log(f"发送失败：{exc}")
                self._check_link_alive_locked()
                return {"ok": False, "error": str(exc)}

    def hold(self) -> dict:
        """立即停止跟踪/测试模式，保持在当前位置。"""
        with self._lock:
            self._pattern = None
            self._mode = "idle"
            self._source = ""
            self._ramp_active = False
            if self._check_link_alive_locked():
                cmd = build_frame(self._current, 35, SR6_AXES, bool(self._cfg.get("legacy")))
                self._emit_locked(cmd)
            return self.status()

    def emergency_stop(self) -> dict:
        """急停：发送固件 DSTOP + 当前位置保持，并中止所有自动运动。"""
        with self._lock:
            self._pattern = None
            self._mode = "idle"
            self._source = ""
            self._ramp_active = False
            if self._check_link_alive_locked():
                try:
                    assert self._link is not None
                    self._link.send("DSTOP")
                    self._log("TX: DSTOP (急停)")
                except Exception as exc:
                    self._last_error = str(exc)
                cmd = build_frame(self._current, 35, SR6_AXES, bool(self._cfg.get("legacy")))
                self._emit_locked(cmd)
            return self.status()

    def center(self, duration_ms: int = 600) -> dict:
        """平滑归中（全轴回到各自限位区间内的中位，遵守限位与限速）。"""
        with self._lock:
            self._pattern = None
            self._mode = "idle"
            self._source = "center"
            self._ramp_active = False
            safe_ms = int(clamp(duration_ms, 100, 3000))
            for a in SR6_AXES:
                self._target[a] = 50.0
                mid_val = self._transform_axis(a, 50.0)
                cap = self._axis_max_pos_per_sec(a)
                if cap < 1e8:
                    need_ms = int(math.ceil(abs(mid_val - self._current[a]) / max(cap, 10.0) * 1000.0))
                    safe_ms = max(safe_ms, min(3000, need_ms))
                self._current[a] = mid_val
                self._last_sent_vals[a] = mid_val
            if self._check_link_alive_locked():
                cmd = build_frame(self._current, safe_ms, SR6_AXES, bool(self._cfg.get("legacy")))
                self._emit_locked(cmd)
                self._log(f"平滑归中 ({safe_ms}ms)")
            return self.status()

    def start_pattern(
        self,
        kind: str = "sine",
        axis: str = "L0",
        low: float = 15.0,
        high: float = 85.0,
        hz: float = 0.6,
        seconds: float = 8.0,
    ) -> dict:
        """启动内置平滑测试动作（sine 正弦 / stroke 往返 / circle 环绕）。"""
        with self._lock:
            if not self._check_link_alive_locked():
                return {"ok": False, "error": self._last_error or "设备未连接"}
            ax = str(axis or "L0").upper()
            if ax not in SR6_AXES:
                ax = "L0"
            lo = clamp(float(low), 0.0, 100.0)
            hi = clamp(float(high), 0.0, 100.0)
            if lo > hi:
                lo, hi = hi, lo
            now = time.monotonic()
            self._pattern = {
                "kind": kind if kind in ("sine", "stroke", "circle") else "sine",
                "axis": ax,
                "low": lo,
                "high": hi,
                "hz": clamp(float(hz), 0.1, 4.0),
                "start": now,
                "end": now + clamp(float(seconds), 1.0, 120.0),
            }
            self._mode = "pattern"
            self._source = f"pattern:{self._pattern['kind']}"
            self._arm_soft_ramp_locked(now)
            self._log(f"启动测试动作：{self._pattern['kind']} ({ax} {lo:.0f}~{hi:.0f}% @ {self._pattern['hz']:.1f}Hz)")
            return self.status()

    # ---------- 后台 60~100Hz 驱动线程 ----------
    def _emit_locked(self, cmd: str) -> None:
        if not cmd or self._link is None or not self._link.is_open:
            return
        try:
            self._link.send(cmd)
            self._sent_frames += 1
            self._last_cmd = cmd
        except Exception as exc:
            self._last_error = str(exc)
            self._log(f"发送异常：{exc}")
            # 串口/TCP/WS 断线时自动标记断开，防刷屏
            if self._link.kind in ("serial", "tcp", "ws", "ble"):
                try:
                    self._link.close()
                except Exception:
                    pass
                self._link = None
                self._mode = "idle"
                self._pattern = None
                self._ramp_active = False

    def _loop(self) -> None:
        while not self._stop_worker.is_set():
            t0 = time.monotonic()
            with self._lock:
                interval_ms = int(self._cfg.get("interval_ms") or 15)
                if self._link is not None and self._link.kind == "ble":
                    interval_ms = max(20, interval_ms)
                dt = interval_ms / 1000.0

                if self._check_link_alive_locked():
                    if self._mode == "pattern" and self._pattern is not None:
                        p = self._pattern
                        if t0 >= p["end"]:
                            self._pattern = None
                            self._mode = "idle"
                            self._source = ""
                            cmd = build_frame(self._current, 35, SR6_AXES, bool(self._cfg.get("legacy")))
                            self._emit_locked(cmd)
                        else:
                            elapsed = t0 - p["start"]
                            mid = (p["low"] + p["high"]) * 0.5
                            amp = (p["high"] - p["low"]) * 0.5
                            phase = 2.0 * math.pi * p["hz"] * elapsed
                            if p["kind"] == "sine":
                                self._target[p["axis"]] = mid + amp * math.sin(phase)
                            elif p["kind"] == "stroke":
                                # 三角波往返（比方波更护舵机）
                                tri = (2.0 / math.pi) * math.asin(math.sin(phase))
                                self._target[p["axis"]] = mid + amp * tri
                            elif p["kind"] == "circle":
                                self._target["L0"] = mid + amp * math.sin(phase)
                                self._target["L1"] = 50.0 + amp * 0.55 * math.cos(phase)
                                self._target["L2"] = 50.0 + amp * 0.55 * math.sin(phase)
                                self._target["R1"] = 50.0 + amp * 0.45 * math.cos(phase)
                                self._target["R2"] = 50.0 + amp * 0.45 * math.sin(phase)
                            self._step_and_send_locked(t0, dt, interval_ms)

                    elif self._mode == "tracking":
                        # 超过 600ms 未收到新目标帧 → 自动发保持帧回到空闲，防页面卡死后误动
                        if t0 - self._last_target_at > 0.6:
                            self._mode = "idle"
                            self._source = ""
                            self._ramp_active = False
                            cmd = build_frame(self._current, 35, SR6_AXES, bool(self._cfg.get("legacy")))
                            self._emit_locked(cmd)
                        else:
                            self._step_and_send_locked(t0, dt, interval_ms)
            elapsed_loop = time.monotonic() - t0
            sleep_s = max(0.004, (interval_ms / 1000.0) - elapsed_loop)
            self._stop_worker.wait(sleep_s)

    def _step_and_send_locked(self, now: float, dt: float, interval_ms: int) -> None:
        legacy = bool(self._cfg.get("legacy", False))
        full_refresh = (now - self._last_full_at) >= 0.25

        # 1. 逐轴缩放与限位映射 + 机械工作空间护栏（防 L0 极限端叠加大幅 R1/R2 撞舵机限位）
        desired_map = self._apply_workspace_guard(
            {a: self._transform_axis(a, self._target[a]) for a in SR6_AXES}
        )

        # 2. 1 秒安全缓启（Smoothstep C1 平滑渐入，起播/恢复/切源时防猛抽）
        if self._ramp_active:
            ramp_sec = float(self._cfg.get("soft_ramp_sec", 1.0) or 0.0)
            elapsed_ramp = now - self._ramp_start_at
            if ramp_sec <= 0.01 or elapsed_ramp >= ramp_sec:
                self._ramp_active = False
            else:
                u = clamp(elapsed_ramp / ramp_sec, 0.0, 1.0)
                alpha = u * u * (3.0 - 2.0 * u)
                for a in SR6_AXES:
                    s0 = self._ramp_start_pos.get(a, 50.0)
                    desired_map[a] = s0 + alpha * (desired_map[a] - s0)

        changed: dict[str, float] = {}
        for a in SR6_AXES:
            desired = desired_map[a]
            cur = self._current[a]
            diff = desired - cur
            cap = self._axis_max_pos_per_sec(a)
            max_delta = cap * dt if cap < 1e8 else 999.0
            if abs(diff) > max_delta:
                nxt = cur + (max_delta if diff > 0 else -max_delta)
            else:
                nxt = desired
            self._current[a] = nxt
            if full_refresh or abs(nxt - self._last_sent_vals[a]) >= 0.05:
                changed[a] = nxt
                self._last_sent_vals[a] = nxt

        if changed:
            axes = SR6_AXES if full_refresh else [a for a in SR6_AXES if a in changed]
            payload_vals = self._current if full_refresh else changed
            self._emit_locked(build_frame(payload_vals, interval_ms + 2, axes, legacy))
            if full_refresh:
                self._last_full_at = now

    def shutdown(self) -> None:
        self._stop_worker.set()
        try:
            self.disconnect(silent=True)
        except Exception:
            pass


_manager: OsrManager | None = None
_manager_guard = threading.Lock()


def get_manager() -> OsrManager:
    global _manager
    if _manager is None:
        with _manager_guard:
            if _manager is None:
                _manager = OsrManager()
                atexit.register(_manager.shutdown)
    return _manager
