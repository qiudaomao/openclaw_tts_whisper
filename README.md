# OpenClaw Audio Service

这个项目提供一个面向 `openclaw` 的 Python 音频服务进程，使用以下 MLX 模型并暴露 OpenAI 兼容接口：

- TTS: `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16`
- ASR: `mlx-community/whisper-large-v3-mlx`

当前提供的兼容接口：

- `POST /v1/audio/speech`
- `POST /v1/audio/transcriptions`
- `POST /v1/audio/translations`
- `GET /healthz`

## 安装

建议在 Apple Silicon + Python 3.11/3.12 的 `venv` 环境使用。

注意：你当前机器如果默认是 Python 3.14，建议不要直接用它安装 MLX 依赖。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

也可以直接运行仓库里的脚本：

```bash
./scripts/bootstrap_venv.sh
```

## `.env` 配置

服务启动时会自动加载仓库根目录下的 `.env` 文件。

```bash
cp .env.example .env
```

然后按需修改：

```bash
OPENCLAW_AUDIO_API_KEY=your-token
OPENCLAW_AUDIO_PORT=8000
OPENCLAW_TTS_MODEL=mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16
OPENCLAW_WHISPER_MODEL=mlx-community/whisper-large-v3-mlx
OPENCLAW_TTS_VOICE=alloy
OPENCLAW_TTS_LANG_CODE=zh
OPENCLAW_TTS_REF_AUDIO=/absolute/path/to/ref.wav
OPENCLAW_TTS_REF_TEXT=
```

之后直接启动即可，无需额外 `export`。

如果你当前环境没有 `mlx-audio` 或 `mlx-whisper`，服务仍然能启动，但在真正调用推理接口时会返回 `503` 并提示缺少依赖。

## 启动

```bash
openclaw-audio-service
```

或者：

```bash
uvicorn openclaw_audio_service.app:app --host 0.0.0.0 --port 8000
```

## 环境变量

```bash
export OPENCLAW_AUDIO_HOST=0.0.0.0
export OPENCLAW_AUDIO_PORT=8000
export OPENCLAW_AUDIO_API_KEY=your-token
export OPENCLAW_TTS_MODEL=mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16
export OPENCLAW_WHISPER_MODEL=mlx-community/whisper-large-v3-mlx
export OPENCLAW_TTS_RESPONSE_FORMAT=wav
```

设置了 `OPENCLAW_AUDIO_API_KEY` 后，请使用：

```bash
Authorization: Bearer your-token
```

## 接口示例

### 1. TTS

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "tts-1",
    "input": "你好，这是一段测试语音。",
    "voice": "alloy",
    "response_format": "wav"
  }' \
  --output speech.wav
```

说明：

- `model` 字段为兼容字段，服务内部仍会路由到 `OPENCLAW_TTS_MODEL`
- 当前稳定支持 `wav`、`flac`、`ogg`、`pcm`
- `voice`/`speed` 会被接收并保留兼容性，其中 `Qwen3-TTS Base` 暂未映射到多个预置音色
- `OPENCLAW_TTS_LANG_CODE` 可以固定底层生成语言提示，中文建议 `zh`
- 如果设置了 `OPENCLAW_TTS_REF_AUDIO` 且文件存在，服务会自动把它作为默认参考音频传给 TTS 模型
- 如果同时设置了 `OPENCLAW_TTS_REF_TEXT`，会直接使用这段参考文本；否则底层可能会尝试用 Whisper 转写参考音频
- 如果请求里传了真正的模型名，例如 `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit`，服务会优先使用该模型而不是 `.env` 里的默认模型
- 对 `VoiceDesign` 模型，默认不会附带 `ref_audio/ref_text`；请改用 `instruct` 描述音色与风格，必要时也可以显式传 `use_ref=true`

`VoiceDesign` 示例：

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit",
    "input": "你好，欢迎来到今天的节目。",
    "instruct": "温柔、清晰、偏成熟的女声，语速自然，适合播客开场",
    "use_ref": false,
    "response_format": "wav"
  }' \
  --output speech.wav
```

### 2. Whisper 转写

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@sample.wav \
  -F model=whisper-1 \
  -F response_format=verbose_json \
  -F timestamp_granularities=word
```

支持：

- `response_format`: `json`、`text`、`verbose_json`、`srt`、`vtt`
- `language`
- `prompt`
- `temperature`
- `timestamp_granularities=word`

### 3. Whisper 翻译

```bash
curl http://127.0.0.1:8000/v1/audio/translations \
  -F file=@sample.wav \
  -F model=whisper-1 \
  -F response_format=json
```

## 与 OpenClaw 集成

如果 `openclaw` 支持配置 OpenAI 兼容 Base URL，可以直接指向：

```text
http://127.0.0.1:8000/v1
```

典型映射方式：

- TTS 使用 `/audio/speech`
- Whisper 使用 `/audio/transcriptions`

如果你想让 OpenClaw 走本地 `whisper-cli` 风格调用，也可以使用包装脚本 [openclaw_whisper_cli.py](/Users/zfu/proj/tts_whisper/scripts/openclaw_whisper_cli.py)。

示例：

```bash
source .venv/bin/activate
python scripts/openclaw_whisper_cli.py tests/speech.wav
```

支持的常用参数：

```bash
python scripts/openclaw_whisper_cli.py \
  --api-url http://127.0.0.1:8000 \
  --api-key hello \
  --language zh \
  tests/speech.wav
```

翻译到英文：

```bash
python scripts/openclaw_whisper_cli.py --translate tests/speech.wav
```

## 已知限制

- 这个实现优先兼容 API 形状，不强依赖 OpenAI 的模型名语义
- `Qwen3-TTS-12Hz-1.7B-Base-bf16` 的 `voice` 参数当前只是兼容占位，没有做多音色切换
- `speed` 参数当前尚未映射到底层推理参数
- `mp3`/`aac`/`opus` 没有默认启用，因为当前实现只依赖 Python + `soundfile`
