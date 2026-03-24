curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer hello' \
  -d '{
    "model": "tts-1",
    "input": "hello, 我再试试吧，看你的发声是不是还那么随机化",
    "voice": "alloy",
    "response_format": "wav"
  }' \
  --output speech.wav
