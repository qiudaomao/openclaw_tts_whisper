curl http://127.0.0.1:8000/v1/audio/translations \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer hello' \
  -F file=@speech.wav \
  -F model=whisper-1 \
  -F response_format=json
