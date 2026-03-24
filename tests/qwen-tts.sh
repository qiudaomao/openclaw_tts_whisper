curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer hello' \
  -d '{
    "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "input": "今天我们 test 一下 mixed language speech",
    "instruct": "温柔、清晰、偏成熟的女声，语速自然，适合播客开场",
    "use_ref": false,
    "response_format": "wav"
  }' \
  --output speech.wav
