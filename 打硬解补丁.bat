@echo off
chcp 65001 >nul
setlocal
set "F=E:\dance-native\.venv\Lib\site-packages\webview\platforms\edgechromium.py"
set "FLAGS=--ignore-gpu-blocklist --enable-accelerated-video-decode --enable-zero-copy"
findstr /C:"ignore-gpu-blocklist" "%F%" >nul 2>&1
if %errorlevel%==0 (
  echo [跳过] 硬解补丁已存在
) else (
  powershell -NoProfile -Command "$c=Get-Content '%F%' -Raw; $c=$c.Replace(\"props.AdditionalBrowserArguments = '--disable-features=ElasticOverscroll'\",\"props.AdditionalBrowserArguments = '--disable-features=ElasticOverscroll %FLAGS%'\"); Set-Content '%F%' -Value $c -Encoding UTF8"
  echo [完成] 已给 WebView2 加硬解参数
)
endlocal
pause
