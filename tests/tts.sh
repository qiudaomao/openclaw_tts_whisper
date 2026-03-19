curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer hello' \
  -d '{
    "model": "tts-1",
    "input": "如果你最近已经听到我正常发声，那当前配置就是通的",
    "voice": "alloy",
    "response_format": "wav"
  }' \
  --output speech.wav
