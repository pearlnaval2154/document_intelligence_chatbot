#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_NO_CLOUD=1
folio_port="${FOLIO_PORT:-8501}"
chat_url="${FOLIO_CHAT_URL:-http://127.0.0.1:11436}"
ollama_pid=""
model_pid=""
session_dir=""

stop_services() {
    for pid in "$model_pid" "$ollama_pid"; do
        if [[ -n "$pid" ]]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    # A fresh session's PDFs and chats are discarded when Folio stops.
    if [[ -n "$session_dir" ]]; then
        rm -rf -- "$session_dir"
    fi
}
trap stop_services EXIT

if [[ ! -x .venv/bin/python ]]; then
    echo "Create the Python environment using the README setup commands."
    exit 1
fi

if ! curl -fsS --noproxy '*' --max-time 2 http://127.0.0.1:11434/api/version >/dev/null; then
    if [[ -x .models/ollama-runtime/ollama ]]; then
        ollama=.models/ollama-runtime/ollama
        export OLLAMA_MODELS="$PWD/.models/ollama"
    elif command -v ollama >/dev/null; then
        ollama=ollama
    elif [[ -x /Applications/Ollama.app/Contents/Resources/ollama ]]; then
        ollama=/Applications/Ollama.app/Contents/Resources/ollama
    else
        echo "Install Ollama using the README setup instructions."
        exit 1
    fi

    mkdir -p .models
    "$ollama" serve > .models/ollama.log 2>&1 &
    ollama_pid=$!
    for ((attempt = 0; attempt < 30; attempt++)); do
        if curl -fsS --noproxy '*' --max-time 2 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done
    if ! curl -fsS --noproxy '*' --max-time 2 http://127.0.0.1:11434/api/version >/dev/null; then
        echo "Ollama could not start. See .models/ollama.log."
        exit 1
    fi
fi

# Folio's answer model runs in llama.cpp's server, which can save each PDF's reading to disk (see model_server.py).
if ! curl -fsS --noproxy '*' --max-time 2 "$chat_url/health" >/dev/null 2>&1; then
    echo "Starting Folio's model server..."
    .venv/bin/python model_server.py > .models/model-server.log 2>&1 &
    model_pid=$!
    for ((attempt = 0; attempt < 120; attempt++)); do
        if curl -fsS --noproxy '*' --max-time 2 "$chat_url/health" >/dev/null 2>&1; then
            break
        fi
        if ! kill -0 "$model_pid" 2>/dev/null; then
            echo "Folio's model server could not start. See .models/model-server.log."
            exit 1
        fi
        sleep 1
    done
fi

# Every launch starts in a fresh, empty state: no PDFs and no chats. The session lives in a temporary folder that is
# removed when Folio stops. FOLIO_KEEP_LIBRARY=1 keeps the Library and chats between runs instead
# (.local-data/workspaces.sqlite3); PDF_CHATBOT_DATABASE points Folio at any other database.
if [[ -z "${PDF_CHATBOT_DATABASE:-}" && "${FOLIO_KEEP_LIBRARY:-0}" != "1" ]]; then
    session_dir="$(mktemp -d "${TMPDIR:-/tmp}/folio-session.XXXXXX")"
    export PDF_CHATBOT_DATABASE="$session_dir/folio.sqlite3"
    echo "Starting with an empty Library (set FOLIO_KEEP_LIBRARY=1 to keep PDFs and chats between runs)."
fi

echo "Open Folio at http://127.0.0.1:$folio_port"
.venv/bin/python -m uvicorn folio_api:app --host 127.0.0.1 --port "$folio_port" --no-proxy-headers --no-access-log
