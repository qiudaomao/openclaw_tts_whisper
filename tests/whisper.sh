#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
API_URL="${API_URL:-http://127.0.0.1:8000}"
API_KEY="${API_KEY:-hello}"
AUDIO_FILE="${AUDIO_FILE:-${SCRIPT_DIR}/speech.wav}"
MODE="${MODE:-transcriptions}"
LANGUAGE="${LANGUAGE:-zh}"

curl "${API_URL}/v1/audio/${MODE}" \
  -H "Authorization: Bearer ${API_KEY}" \
  -F "file=@${AUDIO_FILE}" \
  -F 'model=whisper-1' \
  -F "language=${LANGUAGE}" \
  -F 'response_format=json'
