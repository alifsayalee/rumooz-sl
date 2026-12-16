@echo off
rem Shares the running Rumooz app with a public link (Cloudflare Quick Tunnel). Run start_rumooz.bat first.
rem Close this window to stop sharing.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0share_rumooz.ps1"
