# Shares the running Rumooz app with a public link (Cloudflare Quick Tunnel: free, no account needed).
# Start start_rumooz.bat first. Anyone with the link can use the app while this window stays open and
# the laptop is awake. Close this window to stop sharing; every run makes a new link.
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$linksFile = Join-Path $root 'learn-to-sign\data\share_links.json'
$script:tunnels = @()

function Test-Port([int]$port) {
  try { $c = New-Object Net.Sockets.TcpClient; $c.Connect('127.0.0.1', $port); $c.Close(); return $true } catch { return $false }
}
function Stop-Here([string]$msg) {
  $script:tunnels | Stop-Process -Force -ErrorAction SilentlyContinue
  Write-Host $msg -ForegroundColor Yellow
  Read-Host 'Press Enter to close'
  exit 1
}

if (-not (Test-Port 8765)) { Stop-Here 'The app is not running. Start start_rumooz.bat first, then run share_rumooz.bat again.' }

# cloudflared: Cloudflare's tunnel program, one file, kept in tools\ (not in git)
$found = Get-Command cloudflared -ErrorAction SilentlyContinue
if ($found) { $cf = $found.Source } else {
  $cf = Join-Path $root 'tools\cloudflared.exe'
  if (-not (Test-Path $cf)) {
    New-Item -ItemType Directory -Force (Join-Path $root 'tools') | Out-Null
    Write-Host 'Downloading cloudflared from github.com/cloudflare/cloudflared (one time only) ...'
    & curl.exe -L --fail -o $cf 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe'
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $cf)) { Stop-Here 'Could not download cloudflared. Check the internet connection.' }
  }
}

# Starts one quick tunnel to a local port and returns its https://....trycloudflare.com link (or $null).
function Open-Tunnel([int]$port, [string[]]$extra) {
  $log = Join-Path $env:TEMP "rumooz_tunnel_$port.log"
  Remove-Item "$log*" -Force -ErrorAction SilentlyContinue
  # Start-Process joins the arguments with spaces, so a path with a space in it needs its own quotes
  # http2 over TCP (port 7844): many home and university networks drop the default QUIC (UDP), and then
  # cloudflared prints a link that never goes live
  $argList = @('tunnel', '--no-autoupdate', '--protocol', 'http2', '--logfile', ('"' + $log + '"'),
               '--url', "http://localhost:$port") + $extra
  $p = Start-Process -FilePath $cf -ArgumentList $argList -NoNewWindow -PassThru `
         -RedirectStandardError "$log.err" -RedirectStandardOutput "$log.out"
  $script:tunnels += $p
  $url = $null
  for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 1
    if ($p.HasExited) { break }
    foreach ($f in @($log, "$log.err")) {
      if (-not $url) {
        # the link, not Cloudflare's own address (https://api.trycloudflare.com), which shows up in error lines
        $m = Select-String -Path $f -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' -AllMatches -ErrorAction SilentlyContinue |
               ForEach-Object { $_.Matches } | Where-Object { $_.Value -ne 'https://api.trycloudflare.com' } | Select-Object -First 1
        if ($m) { $url = $m.Value; Write-Host "  got $url, waiting until Cloudflare connects it ..." }
      }
      # the link only works once a connection is registered; before that it does not exist on the internet
      if ($url -and (Select-String -Path $f -Pattern 'Registered tunnel connection|registered with protocol' -Quiet -ErrorAction SilentlyContinue)) {
        return $url
      }
    }
  }
  Write-Host "  Cloudflare did not connect the link for port $port. Last lines of its log:" -ForegroundColor Yellow
  foreach ($f in @($log, "$log.err")) { Get-Content $f -Tail 6 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "    $_" } }
  return $null
}

Write-Host 'Making the public links (this can take up to a minute) ...'
New-Item -ItemType Directory -Force (Split-Path $linksFile) | Out-Null
Remove-Item $linksFile -Force -ErrorAction SilentlyContinue

if (Test-Port 5173) {
  # Waleed's page (Vite) only answers requests addressed to localhost, so the tunnel says that it is
  $t2s = Open-Tunnel 5173 @('--http-host-header', 'localhost:5173')
  if ($t2s) { ('{"text_to_sign": "' + $t2s + '/"}') | Set-Content -Path $linksFile -Encoding UTF8 }
  else { Write-Host 'Text to sign could not be shared; the rest still will be.' -ForegroundColor Yellow }
} else {
  Write-Host 'Text to sign is not running, so its card will say "Not shared right now".' -ForegroundColor Yellow
}

$main = Open-Tunnel 8765 @()
if (-not $main) { Stop-Here 'No working link. This network may block Cloudflare (port 7844): connect the laptop to a phone hotspot and run share_rumooz.bat again.' }

try { Set-Clipboard -Value $main } catch { }
Write-Host ''
Write-Host "  Rumooz link (copied): $main" -ForegroundColor Green
Write-Host ''
Write-Host 'Send this link. It works while this window and the two start_rumooz windows stay open and the laptop is awake.'
Write-Host 'Anyone who has the link can use the app. Close this window to stop sharing.'
Start-Sleep -Seconds 5          # a new link takes a few seconds to reach every DNS server
Start-Process $main

try { Wait-Process -Id $script:tunnels[-1].Id }
finally {
  $script:tunnels | Stop-Process -Force -ErrorAction SilentlyContinue
  Remove-Item $linksFile -Force -ErrorAction SilentlyContinue
}
