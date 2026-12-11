# Chatterbox plugin for LiveKit Agents

Text-to-speech for [LiveKit Agents](https://github.com/livekit/agents) using
[Chatterbox](https://github.com/resemble-ai/chatterbox), the open-weight TTS model from
Resemble AI, running on your own GPU through the
[Chatterbox TTS API](https://github.com/travisvn/chatterbox-tts-api) server.

No audio leaves your network, and there's no per-character bill.

> Looking for Resemble's **hosted** Chatterbox? Use the official
> [`livekit-plugins-resemble`](https://pypi.org/project/livekit-plugins-resemble/) instead.
> This plugin is for the self-hosted server.

## Installation

```bash
pip install livekit-plugins-chatterbox
```

## Prerequisites

A running Chatterbox TTS API server, version 2.x. With Docker and an NVIDIA GPU:

```bash
git clone https://github.com/travisvn/chatterbox-tts-api
cd chatterbox-tts-api
docker compose -f docker/docker-compose.gpu.yml up -d
curl http://localhost:4123/health
```

See that project's README for CPU and other setups.

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import chatterbox, silero

session = AgentSession(
    vad=silero.VAD.load(),
    tts=chatterbox.TTS(
        base_url="http://localhost:4123",
        voice="my-voice",  # a voice uploaded to the server's library; omit for the default
        exaggeration=0.5,  # emotion intensity
        chunk_chars=50,  # smaller chunks, earlier first audio
    ),
    # stt=..., llm=...
)
```

`chatterbox.TTS` is a non-streaming TTS. `AgentSession` wraps it in a
`tts.StreamAdapter`, which feeds it one sentence at a time while the LLM is still
writing. Audio for each sentence streams back as the server produces it.

### Options

| Option | Default | What it does |
|---|---|---|
| `base_url` | `http://localhost:4123` | Server root URL |
| `voice` | server default | Voice name from the server's voice library |
| `exaggeration` | server default | Emotion intensity |
| `cfg_weight` | server default | Pace and guidance weight |
| `temperature` | server default | Sampling temperature |
| `chunk_chars` | `50` | Target characters per synthesis chunk, split on word boundaries. `None` uses the server's settings |
| `http_client` | new client | An `httpx.AsyncClient` to share |

Change options mid-session with `tts.update_options(voice="other")`.

### Latency

Chatterbox generates each chunk whole before sending it, so first-audio time tracks
chunk length. On one RTX 5090, splitting at about 50 characters cut first audio on
a 90-character sentence from about 1.3 s to about 0.85 s. Measure on your own hardware.

## Development

```bash
uv sync
uv run pytest          # hermetic: no server needed
uv run ruff check . && uv run ruff format --check . && uv run mypy -p livekit.plugins.chatterbox
uv run python examples/say.py "Hello from Chatterbox."   # needs a running server
```

## Status

Built while exploring LiveKit Agents for [The Orb](https://github.com/makeratl/livekit-voice-demo),
a voice agent on a fully self-hosted stack. It works and is tested, but it isn't actively
maintained: fork it freely. Unofficial; not affiliated with LiveKit or Resemble AI.
Tested against livekit-agents 1.9 and Chatterbox TTS API 2.1.

## License

Apache-2.0
