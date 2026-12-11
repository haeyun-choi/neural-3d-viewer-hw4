#!/usr/bin/env bash
# Install the local app and run both loopback services. Ctrl+C stops them.
set -euo pipefail
cd "$(dirname "$0")/.."
port=${HW4_PORT:-5173}
api_port=${HW4_API_PORT:-8000}

if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12 .venv
fi
py="$PWD/.venv/bin/python"
torch_index=https://pypi.org/simple
if [[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]]; then
    torch_index=https://download.pytorch.org/whl/cpu
fi
uv pip install --python "$py" --index-url "$torch_index" 'torch==2.5.1'
uv pip install --python "$py" --index-url https://pypi.org/simple -r backend/requirements.in
(cd frontend && npm ci --no-audit --no-fund)
"$py" - "$port" "$api_port" <<'PY'
import socket, sys
ports = list(map(int, sys.argv[1:]))
if len(set(ports)) != 2:
    sys.exit("The frontend and API need distinct ports.")
for number in ports:
    with socket.socket() as check:
        try:
            check.bind(("127.0.0.1", number))
        except OSError as exc:
            sys.exit(f"Port {number} is unavailable ({exc}). Set HW4_PORT and HW4_API_PORT to free ports.")
PY

export HW1_API_URL="http://127.0.0.1:$api_port"
"$py" -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port "$api_port" &
api_pid=$!
web_pid=''
stop_servers() {
    [[ -z "$web_pid" ]] || kill "$web_pid" 2>/dev/null || true
    kill "$api_pid" 2>/dev/null || true
}
trap stop_servers EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for ((attempt=0; attempt<60; attempt++)); do
    kill -0 "$api_pid" 2>/dev/null || { wait "$api_pid"; exit 1; }
    if curl -fsS "$HW1_API_URL/api/health" >/dev/null 2>&1; then break; fi
    sleep 1
done
curl -fsS "$HW1_API_URL/api/health" >/dev/null
(cd frontend && exec ./node_modules/.bin/vite --host 127.0.0.1 --port "$port" --strictPort) &
web_pid=$!
echo "Open the saved chair: http://127.0.0.1:$port/?demo=chair#asset-studio"
wait "$web_pid"
