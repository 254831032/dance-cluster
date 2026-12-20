"""原生窗口模式（pywebview 无边框暗黑自定义标题栏）+ Windows 托盘图标。

- Windows：
  - 彻底接管原生窗口标题栏（frameless=True），前端渲染暗黑一体化标题栏；
  - 支持原生 Win32 拖拽移动、四边/四角缩放、双击标题栏最大化/还原（严格贴合 WorkingArea 不遮任务栏）；
  - 支持真正无边框全屏（覆盖整块物理屏幕含任务栏，F11 / 按钮 / 视频全屏自动同步）；
  - 关闭窗口 = 最小化到托盘，任务后台继续；托盘菜单「显示窗口 / 退出」。
- macOS：保留系统窗口栏，关闭窗口时若任务在跑弹确认防误关。
"""

from __future__ import annotations

import os
import sys
import threading
import time

import webview

from . import config, webui

_VK_LBUTTON = 0x01
_SWP_NOSIZE = 0x0001
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_SWP_FRAMECHANGED = 0x0020
_SWP_SHOWWINDOW = 0x0040
_DRAG_SEQ = {"v": 0}


def _setup_tray(window, quitting: dict):
    """Windows 托盘图标（pystray），返回 icon 对象。"""
    import pystray
    from PIL import Image, ImageDraw

    def _icon_image():
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((4, 4, 60, 60), fill=(91, 140, 255, 255))
        d.ellipse((22, 22, 42, 42), fill=(255, 255, 255, 255))
        return img

    def _show(icon, item):
        try:
            window.show()
            window.restore()
        except Exception:
            pass

    def _quit(icon, item):
        quitting["v"] = True
        try:
            icon.stop()
        except Exception:
            pass
        try:
            window.destroy()
        except Exception:
            pass
        os._exit(0)

    icon = pystray.Icon(
        "DanceCluster",
        _icon_image(),
        "DanceCluster · 舞蹈视频自动分组",
        menu=pystray.Menu(
            pystray.MenuItem("显示窗口", _show, default=True),
            pystray.MenuItem("退出", _quit),
        ),
    )
    threading.Thread(target=icon.run, daemon=True).start()
    return icon


def _win32_get_form(window):
    try:
        from webview.platforms import winforms

        return winforms.BrowserView.instances.get(window.uid)
    except Exception:
        return None


def _win32_invoke(form, fn):
    from webview.platforms import winforms

    if form.InvokeRequired:
        form.Invoke(winforms.Func[winforms.Type](fn))
    else:
        fn()


def _win32_style_dwm(hwnd: int, rounded: bool) -> None:
    try:
        from webview.platforms import winforms

        # 33 = DWMWA_WINDOW_CORNER_PREFERENCE (2=Round, 1=DoNotRound)
        winforms.DwmSetWindowAttribute(hwnd, 33, 2 if rounded else 1)
        # 34 = DWMWA_BORDER_COLOR (BGR: #262c38 -> 0x00382C26; 0xFFFFFFFE = None)
        winforms.DwmSetWindowAttribute(hwnd, 34, 0x00382C26 if rounded else 0xFFFFFFFE)
    except Exception:
        pass


def get_window_state(window) -> dict:
    frameless = sys.platform == "win32"
    if sys.platform == "win32":
        form = _win32_get_form(window)
        if form is not None:
            return {
                "desktop": True,
                "frameless": frameless,
                "fullscreen": bool(getattr(form, "is_fullscreen", False)),
                "maximized": bool(getattr(form, "_dc_maximized", False)),
            }
    return {
        "desktop": True,
        "frameless": frameless,
        "fullscreen": bool(getattr(window, "_dc_is_fullscreen", False)),
        "maximized": bool(getattr(window, "_dc_maximized", False)),
    }


def is_window_fullscreen(window) -> bool:
    return bool(get_window_state(window)["fullscreen"])


def set_window_maximized(window, target: bool | None = None) -> dict:
    """无边框窗口最大化/还原：贴合显示器 WorkingArea，绝不遮挡 Windows 任务栏。"""
    if sys.platform == "win32":
        form = _win32_get_form(window)
        if form is not None:
            from ctypes import windll
            from webview.platforms import winforms

            WinForms = winforms.WinForms

            def _apply():
                if getattr(form, "is_fullscreen", False):
                    # 先退出真全屏
                    form.is_fullscreen = False
                cur = bool(getattr(form, "_dc_maximized", False))
                want = (not cur) if target is None else bool(target)
                hwnd = form.Handle.ToInt32()
                if want:
                    if not cur:
                        form._dc_normal_bounds = form.Bounds
                        form._dc_normal_screen = WinForms.Screen.FromControl(form)
                    scr = WinForms.Screen.FromControl(form).WorkingArea
                    form.WindowState = WinForms.FormWindowState.Normal
                    form.Bounds = scr
                    windll.user32.SetWindowPos(hwnd, 0, scr.X, scr.Y, scr.Width, scr.Height, 0x0060)
                    _win32_style_dwm(hwnd, rounded=False)
                    form._dc_maximized = True
                else:
                    old_b = getattr(form, "_dc_normal_bounds", None)
                    old_s = getattr(form, "_dc_normal_screen", None)
                    form.WindowState = WinForms.FormWindowState.Normal
                    if old_b is not None:
                        valid = old_s is not None and any(s == old_s for s in WinForms.Screen.AllScreens)
                        if valid:
                            form.Bounds = old_b
                        else:
                            form.Size = old_b.Size
                            form.CenterToScreen()
                    _win32_style_dwm(hwnd, rounded=True)
                    form._dc_maximized = False

            _win32_invoke(form, _apply)
            return get_window_state(window)

    try:
        cur = bool(getattr(window, "_dc_maximized", False))
        want = (not cur) if target is None else bool(target)
        if want:
            window.maximize()
        else:
            window.restore()
        setattr(window, "_dc_maximized", want)
    except Exception:
        pass
    return get_window_state(window)


def set_window_fullscreen(window, target: bool | None = None) -> bool:
    """跨平台真全屏控制：无边框铺满整块物理屏幕（盖住任务栏），退出时精准还原最大化或窗口态。"""
    if sys.platform == "win32":
        form = _win32_get_form(window)
        if form is not None:
            from ctypes import windll
            from webview.platforms import winforms

            WinForms = winforms.WinForms

            def _apply():
                cur = bool(getattr(form, "is_fullscreen", False))
                want = (not cur) if target is None else bool(target)
                if want == cur:
                    return
                hwnd = form.Handle.ToInt32()
                if want:
                    was_max = bool(getattr(form, "_dc_maximized", False)) or (
                        form.WindowState == WinForms.FormWindowState.Maximized
                    )
                    form._dc_fs_was_max = was_max
                    if not was_max:
                        form._dc_normal_bounds = form.Bounds
                        form._dc_normal_screen = WinForms.Screen.FromControl(form)
                    if form.WindowState == WinForms.FormWindowState.Maximized:
                        form.WindowState = WinForms.FormWindowState.Normal
                    form.FormBorderStyle = getattr(WinForms.FormBorderStyle, "None")
                    scr = WinForms.Screen.FromControl(form).Bounds
                    form.Bounds = scr
                    windll.user32.SetWindowPos(hwnd, 0, scr.X, scr.Y, scr.Width, scr.Height, 0x0060)
                    _win32_style_dwm(hwnd, rounded=False)
                    form.is_fullscreen = True
                else:
                    form.is_fullscreen = False
                    was_max = bool(getattr(form, "_dc_fs_was_max", False))
                    form.WindowState = WinForms.FormWindowState.Normal
                    if was_max:
                        scr = WinForms.Screen.FromControl(form).WorkingArea
                        form.Bounds = scr
                        windll.user32.SetWindowPos(hwnd, 0, scr.X, scr.Y, scr.Width, scr.Height, 0x0060)
                        _win32_style_dwm(hwnd, rounded=False)
                        form._dc_maximized = True
                    else:
                        old_b = getattr(form, "_dc_normal_bounds", None)
                        old_s = getattr(form, "_dc_normal_screen", None)
                        if old_b is not None:
                            valid = old_s is not None and any(s == old_s for s in WinForms.Screen.AllScreens)
                            if valid:
                                form.Bounds = old_b
                            else:
                                form.Size = old_b.Size
                                form.CenterToScreen()
                        _win32_style_dwm(hwnd, rounded=True)
                        form._dc_maximized = False

            _win32_invoke(form, _apply)
            return is_window_fullscreen(window)

    cur = bool(getattr(window, "_dc_is_fullscreen", False))
    want = (not cur) if target is None else bool(target)
    if want != cur:
        try:
            window.toggle_fullscreen()
            setattr(window, "_dc_is_fullscreen", want)
        except Exception:
            pass
    return bool(getattr(window, "_dc_is_fullscreen", False))


def minimize_window(window) -> None:
    if sys.platform == "win32":
        form = _win32_get_form(window)
        if form is not None:
            from webview.platforms import winforms

            def _min():
                form.WindowState = winforms.WinForms.FormWindowState.Minimized

            _win32_invoke(form, _min)
            return
    try:
        window.minimize()
    except Exception:
        pass


def close_window(window, tray_active: bool) -> None:
    if sys.platform == "win32" and tray_active:
        try:
            window.hide()
            return
        except Exception:
            pass
    try:
        window.destroy()
    except Exception:
        pass


def _win32_cursor_and_rect(hwnd: int):
    from ctypes import byref, windll, wintypes

    pt = wintypes.POINT()
    rc = wintypes.RECT()
    windll.user32.GetCursorPos(byref(pt))
    windll.user32.GetWindowRect(hwnd, byref(rc))
    return (int(pt.x), int(pt.y)), (int(rc.left), int(rc.top), int(rc.right), int(rc.bottom))


def start_window_drag(window) -> None:
    """原生 240Hz Win32 指针跟随拖拽（绕开 WebView2 跨进程鼠标捕获冲突，全 DPI 零抖动）。"""
    if sys.platform != "win32":
        return
    form = _win32_get_form(window)
    if form is None or getattr(form, "is_fullscreen", False):
        return
    from ctypes import byref, windll, wintypes

    hwnd = int(form.Handle.ToInt32())
    if not (windll.user32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000):
        return

    _DRAG_SEQ["v"] += 1
    my_seq = _DRAG_SEQ["v"]
    (cx0, cy0), (l0, t0, r0, b0) = _win32_cursor_and_rect(hwnd)
    was_max = bool(getattr(form, "_dc_maximized", False))

    def _loop():
        nonlocal cx0, cy0, l0, t0, r0, b0, was_max
        pt = wintypes.POINT()
        last_x, last_y = cx0, cy0
        detached = not was_max
        while _DRAG_SEQ["v"] == my_seq and (windll.user32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000):
            windll.user32.GetCursorPos(byref(pt))
            cx, cy = int(pt.x), int(pt.y)
            if cx == last_x and cy == last_y:
                time.sleep(0.004)
                continue
            last_x, last_y = cx, cy
            if not detached:
                # 移动超过 4px 才脱离最大化，保证双击标题栏还原不被误抢
                if abs(cx - cx0) < 4 and abs(cy - cy0) < 4:
                    time.sleep(0.004)
                    continue
                try:
                    from webview.platforms import winforms

                    def _detach():
                        work = winforms.WinForms.Screen.FromControl(form).WorkingArea
                        ratio_x = max(0.1, min(0.9, (cx - work.X) / max(1.0, float(work.Width))))
                        old_b = getattr(form, "_dc_normal_bounds", None)
                        w = int(old_b.Width) if old_b is not None else 1280
                        h = int(old_b.Height) if old_b is not None else 840
                        nx = int(cx - w * ratio_x)
                        ny = max(int(work.Y), int(cy - 16))
                        form._dc_maximized = False
                        _win32_style_dwm(hwnd, rounded=True)
                        windll.user32.SetWindowPos(hwnd, 0, nx, ny, w, h, _SWP_NOZORDER | _SWP_NOACTIVATE)

                    _win32_invoke(form, _detach)
                    (cx0, cy0), (l0, t0, r0, b0) = _win32_cursor_and_rect(hwnd)
                except Exception:
                    pass
                detached = True
                continue

            nx = l0 + (cx - cx0)
            ny = t0 + (cy - cy0)
            windll.user32.SetWindowPos(hwnd, 0, nx, ny, 0, 0, _SWP_NOSIZE | _SWP_NOZORDER | _SWP_NOACTIVATE)
            time.sleep(0.004)

    threading.Thread(target=_loop, daemon=True).start()


def start_window_resize(window, edge: str) -> None:
    """原生 240Hz Win32 无边框四边/四角平滑缩放（严格遵守最小尺寸 920x640）。"""
    if sys.platform != "win32":
        return
    e = str(edge or "").lower()
    if e not in ("l", "r", "t", "b", "tl", "tr", "bl", "br"):
        return
    form = _win32_get_form(window)
    if form is None or getattr(form, "is_fullscreen", False) or getattr(form, "_dc_maximized", False):
        return
    from ctypes import byref, windll, wintypes

    hwnd = int(form.Handle.ToInt32())
    if not (windll.user32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000):
        return

    _DRAG_SEQ["v"] += 1
    my_seq = _DRAG_SEQ["v"]
    (cx0, cy0), (l0, t0, r0, b0) = _win32_cursor_and_rect(hwnd)
    min_w, min_h = 920, 640
    has_l = "l" in e
    has_r = "r" in e
    has_t = "t" in e
    has_b = "b" in e

    def _loop():
        pt = wintypes.POINT()
        last_x, last_y = cx0, cy0
        while _DRAG_SEQ["v"] == my_seq and (windll.user32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000):
            windll.user32.GetCursorPos(byref(pt))
            cx, cy = int(pt.x), int(pt.y)
            if cx == last_x and cy == last_y:
                time.sleep(0.004)
                continue
            last_x, last_y = cx, cy
            dx, dy = cx - cx0, cy - cy0
            nl, nt, nr, nb = l0, t0, r0, b0
            if has_l:
                nl = min(r0 - min_w, l0 + dx)
            if has_r:
                nr = max(l0 + min_w, r0 + dx)
            if has_t:
                nt = min(b0 - min_h, t0 + dy)
            if has_b:
                nb = max(t0 + min_h, b0 + dy)
            windll.user32.SetWindowPos(hwnd, 0, nl, nt, nr - nl, nb - nt, _SWP_NOZORDER | _SWP_NOACTIVATE)
            time.sleep(0.004)

    threading.Thread(target=_loop, daemon=True).start()


def _init_win32_frameless(window) -> None:
    """窗口加载后初始化 Win11 圆角/暗黑细边框并挂接 WebView2 全屏事件。"""
    if sys.platform != "win32":
        return
    form = _win32_get_form(window)
    if form is None:
        return
    try:
        def _setup():
            try:
                hwnd = form.Handle.ToInt32()
                _win32_style_dwm(hwnd, rounded=True)
                browser = getattr(form, "browser", None)
                wv = getattr(browser, "webview", None)
                core = getattr(wv, "CoreWebView2", None)
                if core is not None and not getattr(form, "_dc_wv2_fs_hooked", False):
                    form._dc_wv2_fs_hooked = True

                    def _on_fs_changed(sender, args):
                        try:
                            want = bool(sender.ContainsFullScreenElement)
                            if want:
                                form._dc_fs_before_el = is_window_fullscreen(window)
                                set_window_fullscreen(window, True)
                            elif not getattr(form, "_dc_fs_before_el", False):
                                set_window_fullscreen(window, False)
                        except Exception:
                            pass

                    core.ContainsFullScreenElementChanged += _on_fs_changed
            except Exception:
                pass

        _win32_invoke(form, _setup)
    except Exception:
        pass


class _DesktopJsApi:
    """通过 pywebview 原生 IPC 提供零延迟拖拽与缩放（毫秒级响应，不走 HTTP）。"""

    def __init__(self, window_ref: dict, tray_ref: dict):
        self._w = window_ref
        self._tray = tray_ref

    def start_drag(self):
        w = self._w.get("v")
        if w is not None:
            start_window_drag(w)

    def start_resize(self, edge: str):
        w = self._w.get("v")
        if w is not None:
            start_window_resize(w, edge)

    def minimize(self):
        w = self._w.get("v")
        if w is not None:
            minimize_window(w)

    def toggle_maximize(self):
        w = self._w.get("v")
        return set_window_maximized(w, None) if w is not None else {}

    def toggle_fullscreen(self):
        w = self._w.get("v")
        return set_window_fullscreen(w, None) if w is not None else False

    def close(self):
        w = self._w.get("v")
        if w is not None:
            close_window(w, self._tray.get("v") is not None)


def main() -> int:
    if not config.acquire_instance_lock():
        print("DanceCluster 已在运行，请勿重复启动。", file=sys.stderr)
        return 0
    port = webui._free_port()
    url = f"http://127.0.0.1:{port}"
    print(f"DanceCluster 桌面模式：{url}", flush=True)

    threading.Thread(
        target=lambda: webui.serve("127.0.0.1", port),
        daemon=True,
    ).start()

    win_ref: dict = {"v": None}
    tray_ref: dict = {"v": None}
    js_api = _DesktopJsApi(win_ref, tray_ref)

    use_frameless = sys.platform == "win32"
    webui._ui["desktop"] = True
    webui._ui["frameless"] = use_frameless
    window = webview.create_window(
        "DanceCluster · 舞蹈视频自动分组",
        url,
        width=1280,
        height=840,
        min_size=(920, 640),
        frameless=use_frameless,
        easy_drag=False,
        background_color="#0e1116",
        js_api=js_api,
    )
    win_ref["v"] = window
    webui._ui["window"] = window
    webui._ui["window_state"] = lambda: get_window_state(window)
    webui._ui["set_fullscreen"] = lambda target=None: set_window_fullscreen(window, target)
    webui._ui["is_fullscreen"] = lambda: is_window_fullscreen(window)
    webui._ui["set_maximized"] = lambda target=None: set_window_maximized(window, target)
    webui._ui["minimize"] = lambda: minimize_window(window)
    webui._ui["start_drag"] = lambda: start_window_drag(window)
    webui._ui["start_resize"] = lambda edge: start_window_resize(window, edge)

    quitting = {"v": False}
    tray = None
    if sys.platform == "win32":
        try:
            tray = _setup_tray(window, quitting)
        except Exception:
            tray = None
    tray_ref["v"] = tray
    webui._ui["close_window"] = lambda: close_window(window, tray is not None)

    def _on_closing():
        if quitting["v"]:
            return True
        if sys.platform == "win32" and tray is not None:
            try:
                window.hide()
            except Exception:
                pass
            return False
        if webui._is_running():
            try:
                return bool(
                    window.create_confirmation_dialog(
                        "退出确认",
                        "有任务正在运行，退出会中断任务。\n确定要退出吗？",
                    )
                )
            except Exception:
                return True
        return True

    window.events.closing += _on_closing
    window.events.loaded += lambda: _init_win32_frameless(window)
    webview.start()

    if tray is not None:
        try:
            tray.stop()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
