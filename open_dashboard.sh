#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-8000}"
URL="http://localhost:${PORT}"

# Wait until the dashboard is reachable (max ~30s)
for _ in $(seq 1 60); do
  if command -v curl >/dev/null 2>&1; then
    if curl -fsS "$URL/state" >/dev/null 2>&1; then
      break
    fi
  elif command -v python3 >/dev/null 2>&1; then
    if python3 - <<PY >/dev/null 2>&1
import urllib.request
urllib.request.urlopen("$URL/state", timeout=0.5).read()
PY
    then
      break
    fi
  else
    # No checker available; just wait a bit and try to open.
    sleep 2
    break
  fi
  sleep 0.5
done

# Open browser (Linux/macOS/WSL fallback)
if command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$URL" >/dev/null 2>&1 &
elif command -v gio >/dev/null 2>&1; then
  gio open "$URL" >/dev/null 2>&1 &
elif command -v open >/dev/null 2>&1; then
  open "$URL" >/dev/null 2>&1 &
elif command -v python3 >/dev/null 2>&1; then
  python3 -m webbrowser "$URL" >/dev/null 2>&1 &
else
  echo "Dashboard: $URL"
fi
